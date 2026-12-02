"""Time-bin compression used only by the frozen straight-track seed model.

The refined likelihood keeps an exact sorted reflection measure. The seed likelihood instead groups illuminated wall
patches into 24 time bins. Keep that approximation here so its role cannot be confused with final fitting.
"""

import math
from numba import njit

@njit(cache=True, inline="always")
def reflection_time_bounds(patch_mass, patch_time, minimum_delay, maximum_delay, bins):
    if bins != 24:
        raise ValueError("The frozen seed model uses exactly 24 reflection bins")
    lower, upper = 1e300, -1e300
    for patch in range(patch_mass.size):
        if float(patch_mass[patch]) <= 0.0:
            continue
        lo = float(patch_time[patch]) + float(minimum_delay[patch])
        hi = float(patch_time[patch]) + float(maximum_delay[patch])
        if lo < lower:
            lower = lo
        if hi > upper:
            upper = hi
    return lower, upper

@njit(cache=True, inline="always")
def add_reflection(mass_bins, moment_bins, mass, time, lower, inverse_bin_width):
    """Preserve intensity and its first time moment while compressing patches."""
    index = min(max(int((time - lower) * inverse_bin_width), 0), mass_bins.size - 1)
    mass_bins[index] += mass
    moment_bins[index] += mass * time

@njit(cache=True, inline="always")
def sort_sources(mass, time, column, sorted_mass, sorted_time):
    """Stable insertion sort; equal-time sources retain their original order."""
    count = 0
    for source in range(mass.shape[0]):
        weight, arrival = float(mass[source, column]), float(time[source, column])
        if weight <= 0.0 or not math.isfinite(weight) or not math.isfinite(arrival):
            continue
        position = count
        while position > 0 and arrival < float(sorted_time[position - 1]):
            sorted_time[position] = sorted_time[position - 1]
            sorted_mass[position] = sorted_mass[position - 1]
            position -= 1
        sorted_time[position], sorted_mass[position] = arrival, weight
        count += 1
    return count

@njit(cache=True, inline="always")
def compress_reflections(
    patch_mass, patch_time, transfer, delay, column, mass_bins, moment_bins, lower, inverse_bin_width
):
    for index in range(mass_bins.size):
        mass_bins[index], moment_bins[index] = 0.0, 0.0
    total = 0.0
    for patch in range(patch_mass.size):
        weight = float(patch_mass[patch]) * float(transfer[column, patch])
        if weight <= 0.0:
            continue
        arrival = float(patch_time[patch]) + float(delay[column, patch])
        add_reflection(mass_bins, moment_bins, weight, arrival, lower, inverse_bin_width)
        total += weight
    return total
