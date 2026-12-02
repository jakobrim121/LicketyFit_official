"""Incident primary light at blacksheet macro-patches.

The cone root fixes the emission point. The intensity includes the primary geometric Jacobian, projected surface area
and incident-leg absorption. Particle flight time and photon group propagation are separate contributions.
"""

from functools import lru_cache
import math
import numpy as np
from numba import njit

@njit(cache=True, fastmath=True)
def interpolate_reflection(x, grid_x, grid_y):
    n = grid_x.size
    if n == 0:
        return 0.0
    if x <= grid_x[0]:
        return grid_y[0]
    if x >= grid_x[n - 1]:
        return grid_y[n - 1]
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if grid_x[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    x0 = grid_x[lo - 1]
    x1 = grid_x[lo]
    y0 = grid_y[lo - 1]
    y1 = grid_y[lo]
    if x1 <= x0:
        return y0
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)

@lru_cache(maxsize=2)
def make_illumination(*, double_precision):
    """Straight seeds retain float32 sources; curved refinement uses float64."""
    output_dtype = np.float64 if double_precision else np.float32

    @njit(cache=True, fastmath=True)
    def illuminate(
        position_mm, outward_normal, area_mm2, start, direction, length, scale, source_distance_mm, energy_mev,
        intensity, primary_normalization, primary_radius_mm, phase_index, mass_mev, stopping_energy_mev, stopping_power,
        clock_range_mm, clock_antiderivative_ns, initial_range_mm, start_time_ns, time_per_mm, absorption_length_mm
    ):
        """Build reflected source amplitude and base time in one compiled pass.

        This is the same analytic incident-flux expression used by the vectorized implementation: cone-root position,
        analytic N_geo, projected blacksheet incidence, Beer--Lambert loss on the source-to-surface leg, integrated
        particle flight time, and photon group propagation.  The compilation only removes temporary arrays and Python
        dispatch; it does not alter the model.
        """
        patch_count = position_mm.shape[0]
        incident_charge = np.zeros(patch_count, dtype=output_dtype)
        incident_time_ns = np.zeros(patch_count, dtype=output_dtype)
        tx = direction[0]
        ty = direction[1]
        tz = direction[2]
        a0 = interpolate_reflection(initial_range_mm, clock_range_mm, clock_antiderivative_ns)
        for i in range(patch_count):
            ss = source_distance_mm[i]
            if ss < 0.0:
                ss = 0.0
            elif ss > length:
                ss = length
            ex = start[0] + ss * tx
            ey = start[1] + ss * ty
            ez = start[2] + ss * tz
            dx = position_mm[i, 0] - ex
            dy = position_mm[i, 1] - ey
            dz = position_mm[i, 2] - ez
            r2 = dx * dx + dy * dy + dz * dz
            r = math.sqrt(max(r2, 1e-30))
            invr = 1.0 / r
            cos_inc = (dx * outward_normal[i, 0] + dy * outward_normal[i, 1] + dz * outward_normal[i, 2]) * invr
            inc = 0.0
            E = energy_mev[i]
            amp = scale[i]
            if cos_inc > 0.0 and amp > 0.0 and (E > 0.0):
                gamma = 1.0 + E / mass_mev
                beta2 = 1.0 - 1.0 / max(gamma * gamma, 1e-30)
                if beta2 > 0.0:
                    beta = math.sqrt(beta2)
                    if phase_index * beta > 1.0:
                        cos_tc = 1.0 / (phase_index * beta)
                        sin2 = max(1.0 - cos_tc * cos_tc, 0.0)
                        dedx = interpolate_reflection(E, stopping_energy_mev, stopping_power)
                        dc_ds = dedx / (phase_index * mass_mev * beta**3 * gamma**3)
                        reff = math.sqrt(r * r + primary_radius_mm * primary_radius_mm)
                        denom = reff * sin2 + reff * reff * dc_ds
                        if denom > 0.0 and math.isfinite(denom):
                            inc = (
                                intensity * primary_normalization * (1.0 / denom) * amp * cos_inc * area_mm2[i] *
                                math.exp(-r / absorption_length_mm)
                            )
            if inc > 0.0 and math.isfinite(inc):
                incident_charge[i] = inc
            rem = initial_range_mm - ss
            if rem < 0.0:
                rem = 0.0
            arem = interpolate_reflection(rem, clock_range_mm, clock_antiderivative_ns)
            tof = a0 - arem
            if tof < 0.0:
                tof = 0.0
            incident_time_ns[i] = start_time_ns + tof + r * time_per_mm
        return (incident_charge, incident_time_ns)

    return illuminate
