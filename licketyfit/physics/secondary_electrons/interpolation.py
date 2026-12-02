"""Piecewise-linear interpolation with shared brackets and unchanged arithmetic."""

import numpy as np
from numba import njit

@njit(cache=True)
def _interpolate(x, xp, values):
    out = np.empty((len(x), values.shape[1]))
    for i in range(len(x)):
        v = x[i]
        if v <= xp[0]:
            out[i] = values[0]
        elif v >= xp[-1]:
            out[i] = values[-1]
        else:
            j = np.searchsorted(xp, v, side="right") - 1
            for k in range(values.shape[1]):
                # Match numpy.interp's slope-first arithmetic, including knots.
                out[i, k] = ((values[j + 1, k] - values[j, k]) / (xp[j + 1] - xp[j])) * (v - xp[j]) + values[j, k]
    return out

def interpolate(x, xp, values):
    x = np.asarray(x, dtype=float)
    return _interpolate(x.ravel(), np.ascontiguousarray(xp, dtype=float),
                        np.ascontiguousarray(values, dtype=float)).reshape(x.shape + (values.shape[1], ))

@njit(cache=True)
def weighted_spectrum(transfer, rate, energy, marks):
    """Sum linearly interpolated spectra without a station/transfer/band tensor."""
    if transfer.shape != rate.shape:
        raise ValueError("Transfer and collision-rate arrays have different shapes")
    result = np.zeros((len(transfer), marks.shape[1]))
    for station in range(len(transfer)):
        for collision in range(transfer.shape[1]):
            value = transfer[station, collision]
            if value < energy[0] or value > energy[-1]:
                raise ValueError("Native spectral support exceeded")
            lower = min(max(np.searchsorted(energy, value, side="right") - 1, 0), len(energy) - 2)
            fraction = (value - energy[lower]) / (energy[lower + 1] - energy[lower])
            for band in range(marks.shape[1]):
                mark = (1.0 - fraction) * marks[lower, band] + fraction * marks[lower + 1, band]
                result[station, band] += rate[station, collision] * mark
    return result
