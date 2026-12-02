"""Differentiate the integrated charge and first-arrival likelihood.

The marginal score is the posterior-weighted conditional score. Its inputs are charge, direct/reflected occupancy, and
the packed chronological atoms. This reverse pass avoids rebuilding a likelihood for each source coordinate.
"""

import numpy as np
from ..physics.secondary_electrons.electron_backend import pointer
from .gaussian_timing import GAUSSIAN_SHAPE

def pullback(basis):
    amplitudes, probability = basis.quadrature
    amplitudes, probability = (np.ascontiguousarray(a) for a in (amplitudes, probability))
    workspace = basis.event.charge_workspace
    gradient = dict(
        packed=np.zeros((6, basis.packed.shape[1])), totals=np.zeros((2, basis.na)),
        reflected=np.zeros_like(basis.reflected), raw_charge=np.zeros_like(basis.raw_charge),
        delta=np.zeros_like(basis.delta)
    )
    conditional, branches = np.empty(len(amplitudes)), np.zeros(3, np.int64)
    arrays = (
        amplitudes, probability, basis.offsets, basis.totals, basis.packed, basis.response, basis.charge_bounds,
        basis.reflected, basis.raw_charge, basis.delta, workspace.packed, workspace.charge_bounds, workspace.bounds
    )
    settings = basis.event.settings
    status = basis.kernels.pullback(
        len(amplitudes), basis.na, len(basis.raw_charge), workspace.count_cap, basis.packed.shape[1],
        *map(pointer, arrays), basis.norm, basis.model.charge_floor, basis.event.prompt_lower, basis.event.prompt_upper,
        settings.direct_support_pe, int(settings.reflection_occupancy_mixture),
        *map(pointer, (conditional, *gradient.values(), branches))
    )
    if status or not all(np.isfinite(g).all() for g in gradient.values()):
        raise ValueError(f"Marginal likelihood pullback failed: {status}")
    return gradient, conditional

def time_pullback(basis, gradient):
    times = basis.packed[7]
    receiver = np.repeat(np.arange(basis.na), np.diff(basis.offsets))
    inverse_sigma = basis.relocation[1, receiver] * np.sqrt(2 * np.pi)
    observed = basis.event.times[basis.model.active][receiver]
    z = (observed - times) * inverse_sigma
    absolute = abs(z)
    slope = np.zeros_like(z)
    middle = (absolute >= 8.0) & (absolute < 38.5)
    slope[middle] = -z[middle] * np.exp(-0.5 * z[middle]**2)
    small = absolute < 8.0
    factor = (len(GAUSSIAN_SHAPE) - 1) / 8.0
    index = (absolute[small] * factor).astype(int)
    slope[small] = (np.sign(z[small]) * factor * (GAUSSIAN_SHAPE[index + 1] - GAUSSIAN_SHAPE[index]))
    density_derivative = -slope * inverse_sigma**2 / np.sqrt(2 * np.pi)
    lower = (basis.event.prompt_lower - times) * inverse_sigma
    upper = (basis.event.prompt_upper - times) * inverse_sigma
    acceptance_derivative = (inverse_sigma / np.sqrt(2 * np.pi) * (np.exp(-0.5 * lower**2) - np.exp(-0.5 * upper**2)))
    acceptance_derivative[(lower <= -9.0) & (upper >= 9.0)] = 0.0
    collapsed = basis.packed[8] < 0.0
    density_derivative[collapsed] = acceptance_derivative[collapsed] = 0.0
    return (gradient["packed"][4] * density_derivative + gradient["packed"][5] * acceptance_derivative)
