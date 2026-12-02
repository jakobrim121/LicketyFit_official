"""Differentiate receiver-rate covariance with respect to track pose and bends."""

from pathlib import Path
import ctypes
import numpy as np
from licketyfit.physics.cherenkov.primary_backend import primary_call
from licketyfit.trajectory.path_factory import PathFactory

def execute(kernel, field, fixed, path, weights, geometry):
    count = len(field.position)
    unused = np.empty(1)
    sp, settings = field.spectrum, field.settings
    inputs = [
        field.position, field.normal, path["s"], *geometry, *weights[:2], path["beta"], path["cos_cherenkov"],
        path["particle_time_ns"],
        PathFactory.covariance_on_path(fixed, path), fixed["e1"], fixed["e2"], weights[2]
    ]
    inputs = [np.ascontiguousarray(x, dtype=np.float64) for x in inputs]
    outputs = [
        np.empty(count), unused, unused, unused, unused,
        np.empty((len(path["s"]), 3, count)),
        np.empty((len(path["s"]), 3, count)),
        np.empty((2, 3, count)), unused
    ]
    status = primary_call(
        kernel, (count, len(path["s"]), 1), inputs, settings, sp, field.module_type, field.relative_efficiency,
        field.backend.acceptance, outputs
    )
    assert status == 0, status
    return outputs[0], outputs[5], outputs[6], outputs[7]

def bend_pose_hvp(objective, state, weights, model):
    from .path_reverse import prepare, paths, reverse_path
    from licketyfit.inference import pose_derivatives
    from licketyfit.trajectory.transverse_frame import stable_frame

    fixed, path, field, mask = prepare(model, objective.factor_paths, state[7:31])
    rows = model.primary_indices[mask]
    if not len(rows):
        return np.zeros(29)
    selected = weights[rows]
    scale = float(np.max(abs(selected)))
    if scale == 0:
        return np.zeros(29)
    normalized = selected / scale
    _, basis, _, _ = objective.calculate(state)
    _, receiver = pose_derivatives.extend(
        basis.light, objective.base.chart, state, model.path(state[7:31], derivatives=True)
    )
    chart = objective.base.chart
    frame = np.column_stack([fixed[k] for k in ("direction", "e1", "e2")])
    fd = np.empty((3, 3, 2))
    for k in range(2):
        hi, lo = state[3:5].copy(), state[3:5].copy()
        hi[k] += 1e-5
        lo[k] -= 1e-5
        fd[:, :, k] = (
            np.column_stack(stable_frame(chart.direction(*hi))) - np.column_stack(stable_frame(chart.direction(*lo)))
        ) / (2e-5)
    if not np.isfinite(fd).all() or np.linalg.norm(fd) > 100:
        raise ValueError("Covariance pose crosses the transverse-frame chart boundary")
    directory = Path(__file__).parent / "kernels"
    library = objective.fitter.optics.compiler.load(directory / "weighted_primary_reverse.cpp")
    if library is None:
        raise RuntimeError("Weighted covariance reverse unavailable")
    kernel = library.weighted_primary_reverse
    kernel.argtypes = field.backend.kernels[True].argtypes
    kernel.restype = ctypes.c_int
    optical_weights = [
        np.ones(len(rows)),
        np.zeros((len(field.spectrum.phase_index), len(rows))),
        np.zeros((len(field.spectrum.phase_index), len(rows)))
    ]
    values = []
    epsilon = 0.01
    for sign in (1.0, -1.0):
        geometry, coordinates = paths(fixed, state[7:31], normalized, sign * epsilon)
        _, gp, gt, gframe = execute(kernel, field, fixed, path, optical_weights, geometry)
        bends = reverse_path(fixed, gp, gt, coordinates)
        relative = geometry[0] - fixed["start"][None, :, None]
        body_position = np.einsum("lcn,cj->ljn", relative, frame)
        body_tangent = np.einsum("lcn,cj->ljn", geometry[1], frame)
        frame_score = np.einsum("lcn,ljn->cj", gp, body_position) + np.einsum("lcn,ljn->cj", gt, body_tangent)
        frame_score[:, 1:] += gframe.sum(2).T
        pose = np.r_[gp.sum((0, 2)), np.einsum("cj,cjk->k", frame_score, fd)]
        pose -= np.einsum("cn,nck->k", gp.sum(0), receiver[rows])
        values.append(np.r_[bends, pose])
    return (values[0] - values[1]) * scale / (2 * epsilon)
