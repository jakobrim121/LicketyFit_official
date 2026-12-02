"""Prepare a frozen primary-wall timing measure once per inner problem.

Reuse the ordinary native packer with no direct sources and no tail pooling. The cached photons then enter later calls
as fixed source atoms. Only their common event-clock shift changes; no wall histogram needs rebuilding.
"""

import numpy as np
from ..physics.secondary_electrons.electron_backend import pointer
from .gaussian_timing import GAUSSIAN_SHAPE

def primary_arrivals(basis, active, observed, inverse_sigma):
    reference = basis.light.background
    cached = getattr(reference, "_primary_arrivals", None)
    if cached is not None:
        return cached
    _, total, incident, keep, omitted, static = reference.primary_wall
    indices = np.ascontiguousarray(np.flatnonzero(keep), dtype=np.int64)
    channels, bins = basis.na, reference.primary_timing_bins
    capacity = channels * (2 * len(indices) + 2 * bins + 3)
    packed, offsets = np.empty((9, capacity)), np.empty(channels + 1, np.int64)
    totals = np.empty((5, channels))
    used, statistics = np.zeros(1, np.int64), np.zeros(3, np.int64)
    bin_state = np.zeros((9, channels, bins))
    empty, positive = np.empty((0, channels)), np.ones(channels)
    arrays = (
        empty, empty, total, np.ascontiguousarray(incident), static["transfer"], static["delay"], active, indices,
        np.ascontiguousarray(omitted[active]), positive, observed, inverse_sigma, positive
    )
    status = basis.kernels.prepare(
        0, channels, len(total), len(indices), 0, 0, bins, *map(pointer, arrays), basis.event.prompt_lower,
        basis.event.prompt_upper, 0.0, reference.t0, pointer(GAUSSIAN_SHAPE), len(GAUSSIAN_SHAPE), pointer(offsets),
        pointer(totals), pointer(packed), capacity, pointer(used), pointer(statistics), pointer(bin_state)
    )
    if status:
        raise ValueError(f"Frozen wall timing preparation failed: {status}")
    rows = int(np.max(np.diff(offsets), initial=0))
    mass = np.zeros((rows, channels))
    time = np.full_like(mass, np.inf)
    for i in range(channels):
        begin, end = offsets[i:i + 2]
        count = end - begin
        mass[:count, i] = packed[0, begin:end]
        time[:count, i] = packed[7, begin:end]
    reference._primary_arrivals = (mass, time)
    return mass, time
