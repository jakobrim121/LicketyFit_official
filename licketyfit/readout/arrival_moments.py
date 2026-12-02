"""Charge-conditioned first-arrival moments for optimizer scaling.

These moments use direct and molecular sources followed by an untimed pool of reflected photons. This approximation
chooses search directions only; every trial is accepted with the complete reflected-time likelihood.
"""

import numpy as np
from ..physics.secondary_electrons.electron_backend import pointer

def inputs(basis, amplitude):
    light = basis.light
    rows = np.r_[np.arange(light.direct_stop), np.arange(light.stop, len(light.mu))]
    mass = light.mu[rows].copy()
    mass[light.start:light.direct_stop] *= amplitude
    total = basis.totals[0] + amplitude * basis.totals[1]
    inverse_sigma = basis.relocation[1] * np.sqrt(2 * np.pi)
    return [
        np.ascontiguousarray(a)
        for a in (mass, light.times[rows], total, basis.response, basis.charge_bounds, inverse_sigma)
    ]

def moments(basis, amplitude):
    arrays = inputs(basis, amplitude)
    mean, variance, probability = (np.empty(basis.na) for _ in range(3))
    status = basis.kernels.moments(
        len(arrays[0]), basis.na, basis.response.shape[1] - 1, *map(pointer, arrays), basis.norm,
        basis.event.prompt_lower, basis.event.prompt_upper, *map(pointer, (mean, variance, probability))
    )
    if status or not np.isfinite([mean, variance, probability]).all():
        raise ValueError(f"First-arrival navigation moments failed: {status}")
    return mean, variance, probability

def mean_derivative_legacy(basis, amplitude, mass_derivative, time_derivative, total_derivative):
    arrays = inputs(basis, amplitude)
    columns = mass_derivative.shape[-1]
    if mass_derivative.shape != (*arrays[0].shape, columns) or time_derivative.shape != mass_derivative.shape:
        raise ValueError("Navigation derivatives must cover every source row")
    mean, jacobian = np.empty(basis.na), np.empty((basis.na, columns))
    derivatives = [np.ascontiguousarray(x) for x in (mass_derivative, time_derivative, total_derivative)]
    status = basis.kernels.mean_derivative(
        len(arrays[0]), basis.na, basis.response.shape[1] - 1, columns, *map(pointer, arrays), basis.norm,
        basis.event.prompt_lower, basis.event.prompt_upper, *map(pointer, (*derivatives, mean, jacobian))
    )
    if status or not np.isfinite(jacobian).all():
        raise ValueError(f"First-arrival navigation derivative failed: {status}")
    return jacobian

def mean_derivative(basis, amplitude, mass_derivative, time_derivative, total_derivative, *, source_rows=None):
    """Contract a cached first-arrival adjoint in the original summation order.

    The basis owns immutable light and response arrays. Changing amplitude rebuilds this cache; no approximation or
    state interpolation is introduced.
    """
    # Use the sparse contraction whenever the optical derivatives provide a row map.
    # The numerical strategy is independent of the PMT timing calibration.
    if source_rows is None and not basis.light.fields.statistics.fast_iwcd:
        return mean_derivative_legacy(basis, amplitude, mass_derivative, time_derivative, total_derivative)
    cached = getattr(basis, "_navigation_adjoint", None)
    if cached is None or cached[0] != amplitude:
        arrays = inputs(basis, amplitude)
        mean = np.empty(basis.na)
        gmu, gtime = np.empty_like(arrays[0]), np.empty_like(arrays[0])
        gtotal, order = np.empty(basis.na), np.empty(arrays[0].shape, dtype=np.int64)
        status = basis.kernels.navigation_prepare(
            len(arrays[0]), basis.na, basis.response.shape[1] - 1, *map(pointer, arrays), basis.norm,
            basis.event.prompt_lower, basis.event.prompt_upper, *map(pointer, (mean, gmu, gtime, gtotal, order))
        )
        if status or not all(np.isfinite(a).all() for a in (mean, gmu, gtime, gtotal)):
            raise ValueError(f"First-arrival navigation preparation failed: {status}")
        cached = (amplitude, mean, gmu, gtime, gtotal, order)
        basis._navigation_adjoint = cached
    _, mean, gmu, gtime, gtotal, order = cached
    derivatives = [np.ascontiguousarray(a) for a in (mass_derivative, time_derivative, total_derivative)]
    row_map = None
    if source_rows is not None:
        row_map = np.full(len(gmu), -1, dtype=np.int64)
        row_map[np.asarray(source_rows)] = np.arange(len(source_rows))
    columns = derivatives[0].shape[-1]
    jacobian = np.empty((basis.na, columns))
    status = basis.kernels.navigation_contract(
        len(gmu), basis.na, columns, *map(pointer, (order, gmu, gtime, gtotal, *derivatives)),
        None if row_map is None else pointer(row_map), pointer(jacobian)
    )
    if status or not np.isfinite(jacobian).all():
        raise ValueError(f"First-arrival navigation contraction failed: {status}")
    return jacobian
