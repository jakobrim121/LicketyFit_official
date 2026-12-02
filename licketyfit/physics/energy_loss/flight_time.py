"""Primary-particle flight time along a slowing trajectory.

This is the particle clock. Optical photon group delay is calculated by the light transport model and is added
separately; phase and group indices have different roles and must not be interchanged.
"""

import numpy as np
from numba import njit
from ...numerics.interpolation import interpolate_scalar

@njit(cache=True)
def integrated_flight_time(arclength_mm, range_grid_mm, clock_grid_ns, initial_range_mm, coordinate_scale):
    """Evaluate a cached clock antiderivative without temporary arrays.

    ``coordinate_scale`` maps physical arclength to the mean-loss coordinate. It is nominally one for the supplied
    mean-range model; material-table interpolation can leave a few final-bit differences. Clamping after threshold
    retains the supplied model's defined support behavior.
    """
    times = np.empty(len(arclength_mm), dtype=np.float64)
    initial_clock = interpolate_scalar(initial_range_mm, range_grid_mm, clock_grid_ns)
    for index in range(len(arclength_mm)):
        distance = arclength_mm[index]
        if distance < 0.0:
            distance = 0.0
        remaining_range = initial_range_mm - coordinate_scale * distance
        if remaining_range < 0.0:
            remaining_range = 0.0
        time = (initial_clock - interpolate_scalar(remaining_range, range_grid_mm, clock_grid_ns)) / coordinate_scale
        if time < 0.0:
            time = 0.0
        times[index] = time
    return times
