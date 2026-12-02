"""Charge pullback through the unchanged unclipped primary path.

Reverse the optical interval calculation once, then the trapezoidal path integral and slope parameterization. All 56
omitted modes remain. Clipped paths retain the original kernel. Covariance bend derivatives use symmetric mixed
derivatives with fixed factor adjoints, not frozen covariance.
"""

from pathlib import Path
import ctypes
import numpy as np
from licketyfit.physics.cherenkov.primary_backend import primary_call
from licketyfit.trajectory.path_factory import PathFactory
from licketyfit.optics.receiver_support import receiver_mask
from licketyfit.correlated.operators.scattering_rate_factors import direct_factors as reference_factors

def prepare(model, factory, bends):
    if model.paths.modes != 12 or factory.modes != 40:
        raise ValueError("Unsupported path mode layout")
    fixed = factory.fixed_state(model.track)
    fixed = dict(fixed, residual_covariance=model.paths.fixed_state(model.track)["residual_covariance"])
    coefficients = np.zeros((2, 40))
    coefficients[:, :12] = np.asarray(bends).reshape(2, 12)
    path = factory.path(fixed, coefficients.ravel(), model.boundary, derivatives=False)
    if path["clipped"]:
        raise ValueError("Clipped path requires the reference derivative")
    field = model.primary
    spectrum, settings = field.spectrum, field.settings
    covariance = PathFactory.covariance_on_path(fixed, path)
    cone = np.array([
        1.0 / (path["beta"].max() * spectrum.phase_index.max()),
        1.0 / (path["beta"].min() * spectrum.phase_index.min())
    ])
    mask = receiver_mask(
        field.position, path["s"], path["position"], path["tangent"], path["beta"], cone, covariance,
        settings.aperture_mm, settings.chromatic_cosine_variance
    )
    return fixed, path, field.selected(mask), mask

def paths(fixed, bends, weights, epsilon):
    slope = fixed["slope"]
    q1 = (slope[:, :12] @ bends[:12])[:, None] + epsilon * (slope[:, 12:40] @ weights[:, :28].T)
    q2 = (slope[:, :12] @ bends[12:])[:, None] + epsilon * (slope[:, 12:40] @ weights[:, 28:].T)
    squared = 1 - q1 * q1 - q2 * q2
    if np.min(squared) <= 0:
        raise ValueError("Covariance probe leaves physical slope domain")
    longitudinal = np.sqrt(squared)
    d, e1, e2 = [fixed[k] for k in ("direction", "e1", "e2")]
    tangent = (
        longitudinal[:, None, :] * d[None, :, None] + q1[:, None, :] * e1[None, :, None] +
        q2[:, None, :] * e2[None, :, None]
    )
    position = np.empty_like(tangent)
    position[0] = fixed["start"][:, None]
    ds = np.diff(fixed["s"])
    position[1:] = position[0] + np.cumsum(0.5 * (tangent[1:] + tangent[:-1]) * ds[:, None, None], axis=0)
    return [np.ascontiguousarray(position), np.ascontiguousarray(tangent)], (q1, q2, longitudinal)

def reverse_path(fixed, gp, gt, coordinates, columns=None):
    suffix = np.cumsum(gp[:0:-1], axis=0)[::-1]
    carry = 0.5 * np.diff(fixed["s"])[:, None, None] * suffix
    total = gt.copy()
    total[:-1] += carry
    total[1:] += carry
    q1, q2, longitudinal = coordinates
    d, e1, e2 = [fixed[k] for k in ("direction", "e1", "e2")]
    along = np.einsum("lcn,c->ln", total, d)
    first = np.einsum("lcn,c->ln", total, e1) - along * q1 / longitudinal
    second = np.einsum("lcn,c->ln", total, e2) - along * q2 / longitudinal
    if columns is None:
        return np.r_[first.sum(1) @ fixed["slope"][:, :12], second.sum(1) @ fixed["slope"][:, :12]]
    return np.column_stack((first.T @ fixed["slope"][:, columns], second.T @ fixed["slope"][:, columns]))

def call(compiler, field, fixed, path, arrays):
    directory = Path(__file__).parent / "kernels"
    library = compiler.load(directory / "receiver_path_reverse.cpp")
    if library is None:
        raise RuntimeError("Primary path reverse kernel unavailable")
    kernel = library.receiver_path_reverse
    kernel.argtypes = field.backend.kernels[True].argtypes
    kernel.restype = ctypes.c_int
    count = len(field.position)
    sp, settings = field.spectrum, field.settings
    unused = np.empty(1)
    inputs = [
        field.position, field.normal, path["s"], *arrays, unused, unused, path["beta"], path["cos_cherenkov"],
        path["particle_time_ns"],
        PathFactory.covariance_on_path(fixed, path), fixed["e1"], fixed["e2"],
        np.zeros((2, 3, 1))
    ]
    inputs = [np.ascontiguousarray(x, dtype=np.float64) for x in inputs]
    outputs = [
        np.empty(count), unused, unused, unused, unused,
        np.empty((len(path["s"]), 3, count)),
        np.empty((len(path["s"]), 3, count)), unused, unused
    ]
    status = primary_call(
        kernel, (count, len(path["s"]), 1), inputs, settings, sp, field.module_type, field.relative_efficiency,
        field.backend.acceptance, outputs
    )
    if status:
        raise RuntimeError(f"Primary path reverse failed: {status}")
    return outputs[0], outputs[5], outputs[6]

def direct_factors(light, *, averaged=False, factory=None):
    if not averaged or factory is None:
        return reference_factors(light, averaged=averaged, factory=factory)
    try:
        fixed, path, field, mask = prepare(light.model, factory, light.bends)
    except ValueError:
        return reference_factors(light, averaged=averaged, factory=factory)
    mean = np.zeros(len(light.model.event.charge))
    factors = np.zeros((len(mean), 56))
    if len(field.position):
        arrays, coordinates = paths(fixed, light.bends, np.zeros((len(field.position), 56)), 0.0)
        charge, gp, gt = call(light.wall.optics.compiler, field, fixed, path, arrays)
        rows = light.model.primary_indices[mask]
        mean[rows] = charge
        factors[rows] = reverse_path(fixed, gp, gt, coordinates, np.arange(12, 40))
    return mean, factors

def bend_hvp(objective, state, weights, model):
    fixed, path, field, mask = prepare(model, objective.factor_paths, state[7:31])
    if not len(field.position):
        return np.zeros(24)
    selected = weights[model.primary_indices][mask]
    scale = float(np.max(abs(selected)))
    if scale == 0:
        return np.zeros(24)
    normalized = selected / scale
    epsilon = 0.01
    values = []
    for sign in (1.0, -1.0):
        arrays, coordinates = paths(fixed, state[7:31], normalized, sign * epsilon)
        _, gp, gt = call(objective.fitter.optics.compiler, field, fixed, path, arrays)
        values.append(reverse_path(fixed, gp, gt, coordinates))
    return (values[0] - values[1]) * scale / (2 * epsilon)
