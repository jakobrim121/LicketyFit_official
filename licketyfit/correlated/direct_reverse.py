"""Scalar physical pullback through primary and electron source coordinates.

The navigation Jacobian and unsupported boundary branches retain the reference implementation. Non-navigation evaluation
reverses the same optical calculation before mapping to the 29 track coordinates.
"""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import ctypes
import numpy as np
from .electron_reverse import electron_score
from licketyfit.correlated.covariance_reverse import execute
from licketyfit.trajectory.path_factory import PathFactory
from licketyfit.optics.receiver_support import receiver_mask
from licketyfit.inference import (bending_derivatives as reference, pose_derivatives, final_objective)

def primary_score(light, path, receiver, gradient, optical):
    model = light.model
    rows = model.primary_indices
    active = model.active
    # Reuse the scored spectral field and evaluate only the small primary aggregate required by its exact normalization
    # pullback.
    primary = model.direct(light.path)[0]
    spectrum = light.path["primary_spectrum"]
    raw, raw_time = spectrum["mu"], spectrum["time_ns"]
    count = len(light.raw_charge)
    lookup = np.full(count, -1, int)
    lookup[rows] = np.arange(len(rows))
    slot = lookup[active]
    live = slot >= 0
    gm, gt = np.zeros_like(raw), np.zeros_like(raw)
    gm[:, slot[live]] = (optical["mu"][:light.start, live] + gradient["totals"][0, live][None, :])
    gt[:, slot[live]] = optical["times"][:light.start, live]
    total = raw.sum(0)
    average = np.divide((gm * raw).sum(0), total, out=np.zeros_like(total), where=total > 0)
    scale = np.divide(primary[rows], total, out=np.zeros_like(total), where=total > 0)
    w0 = gradient["raw_charge"][rows] + average
    wm = scale[None, :] * (gm - average)
    wt = np.divide(gt, raw, out=np.zeros_like(gt), where=raw > 0)
    wm -= np.where(np.isfinite(raw_time), raw_time, 0.0) * wt
    wm[raw <= 0] = 0.0
    wt[raw <= 0] = 0.0
    field = model.primary
    sp, settings = field.spectrum, field.settings
    covariance = PathFactory.covariance_on_path(model.fixed, path)
    cone = np.array([
        1.0 / (path["beta"].max() * sp.phase_index.max()), 1.0 / (path["beta"].min() * sp.phase_index.min())
    ])
    mask = receiver_mask(
        field.position, path["s"], path["position"], path["tangent"], path["beta"], cone, covariance,
        settings.aperture_mm, settings.chromatic_cosine_variance
    )
    selected = field.selected(mask)
    n = int(np.sum(mask))
    columns = path["position_derivative"].shape[-1]
    if not n:
        return np.zeros(columns)
    import licketyfit.correlated.covariance_reverse as backend

    directory = Path(backend.__file__).parent / "kernels"
    library = light.wall.optics.compiler.load(directory / "weighted_primary_reverse.cpp")
    if library is None:
        raise RuntimeError("Weighted physical primary reverse unavailable")
    kernel = library.weighted_primary_reverse
    kernel.argtypes = field.backend.kernels[True].argtypes
    kernel.restype = ctypes.c_int
    geometry = [
        np.ascontiguousarray(np.broadcast_to(path[k][:, :, None], (*path[k].shape, n)))
        for k in ("position", "tangent")
    ]
    weights = [np.ascontiguousarray(x) for x in (w0[mask], wm[:, mask], wt[:, mask])]
    charge, gp, gt, gframe = execute(kernel, selected, model.fixed, path, weights, geometry)
    if np.max(abs(charge - primary[rows[mask]])) > 1e-10 * max(1.0, float(charge.max())):
        raise ValueError("Weighted primary derivative center mismatch")
    result = np.einsum("lc,lck->k", gp.sum(2), path["position_derivative"]
                       ) + np.einsum("lc,lck->k", gt.sum(2), path["tangent_derivative_coeff"])
    if "frame_derivative" in path:
        result += np.einsum("ac,ack->k", gframe.sum(2), path["frame_derivative"])
    if receiver is not None:
        result[-5:] -= np.einsum("cn,nck->k", gp.sum(0), receiver[rows[mask]])
    return result

def derivatives(basis, gradient, optical, amplitude=None, pose=None, allow_partial_pose=False):
    light = basis.light
    if amplitude is not None or not light.fields.statistics.fast_iwcd:
        return reference.derivatives(basis, gradient, optical, amplitude, pose, allow_partial_pose)
    model = light.model
    path = model.path(light.bends, derivatives=True)
    if path.get("clipped", False) or path["s"][-1] < model.fixed["s"][-1] - 1e-7:
        raise ValueError("Boundary-clipped bending derivative")
    if getattr(light, "boundary_optical_probes", False):
        from licketyfit.physics.secondary_electrons.electron_cells import requires_boundary_difference

        if requires_boundary_difference(path, model.cells, light.cells):
            raise ValueError("Moving electron-cell boundary derivative")
    receiver = None
    if pose is not None:
        path, receiver = pose_derivatives.extend(light, *pose, path)
    result = primary_score(light, path, receiver, gradient, optical)
    electron, geometry = electron_score(light, path, gradient, optical)
    result += electron
    frozen = getattr(light, "frozen_background", False)
    if not frozen:
        wall, _ = reference.primary_wall_tangents(light, path, gradient, optical, navigation=False)
        result += wall + reference.electron_wall_pullback(light, geometry, gradient, optical)
    if (not frozen and pose is not None and getattr(light.wall.optics, "complete_molecular_pose", False)):
        from licketyfit.inference.molecular_pose_derivatives import (derivatives as molecular_pose)

        try:
            mq, mm, mt = molecular_pose(light, *pose)
            if optical["mu"][light.direct_stop:].shape != mm.shape[:2]:
                raise ValueError("Molecular pose rows disagree with the scored measure")
            result[-5:] += np.einsum("ik,i->k", mq, gradient["raw_charge"])
            result[-5:] += np.einsum(
                "spk,sp->k", mm, optical["mu"][light.direct_stop:] + gradient["totals"][0][None, :]
            )
            result[-5:] += np.einsum("spk,sp->k", mt, optical["times"][light.direct_stop:])
        except ValueError as error:
            if not allow_partial_pose:
                raise
            basis.partial_pose_error = str(error)
            return result[:-5], None
    return result, None

@contextmanager
def installed():
    with patch.object(final_objective, "bending_derivatives", derivatives):
        yield
