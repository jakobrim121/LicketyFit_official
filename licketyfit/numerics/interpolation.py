"""Allocation-free scalar interpolation with the supplied fitter's rounding.

The lower-end formula and exact-grid checks match NumPy/Numba interpolation. Changing an algebraically equivalent
expression here can change a finite difference and therefore the optimizer's path; keep the arithmetic order.
"""

import numpy as np
from numba import njit

@njit(cache=True, inline="always")
def interpolate_scalar(value, coordinates, samples):
    """Linearly interpolate on an increasing grid, clamping at either end.

    Grid validation belongs to the table loader. Repeating it for every photon or optimizer evaluation would cost more
    than the interpolation itself.
    """
    if len(coordinates) == 0:
        raise ValueError("array of sample points is empty")
    if len(coordinates) != len(samples):
        raise ValueError("fp and xp have different lengths")
    if len(coordinates) == 1:
        return samples[0]
    if np.isnan(value):
        return value
    if value < coordinates[0]:
        return samples[0]
    if value >= coordinates[-1]:
        return samples[-1]

    lower, upper = 0, len(coordinates) - 1
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if coordinates[middle] <= value:
            lower = middle
        else:
            upper = middle
    if coordinates[lower] == value:
        return samples[lower]

    slope = (samples[lower + 1] - samples[lower]) / (coordinates[lower + 1] - coordinates[lower])
    result = slope * (value - coordinates[lower]) + samples[lower]
    if np.isnan(result):
        # This second expression preserves NumPy's behavior with infinities.
        result = slope * (value - coordinates[lower + 1]) + samples[lower + 1]
        if np.isnan(result) and samples[lower] == samples[lower + 1]:
            result = samples[lower]
    return result

@njit(cache=True, inline="always")
def corrected_bracket(grid, value, guess):
    """Keep the original arithmetic at knots; correct nonuniform grid guesses."""
    guess = max(0, min(guess, len(grid) - 2))
    if grid[guess] <= value <= grid[guess + 1]:
        return guess
    return max(0, min(np.searchsorted(grid, value, side="right") - 1, len(grid) - 2))
