"""Finite PMT-disk overlap with a straight track's Cherenkov-root endpoint.

The root's derivative projects the photocathode aperture into source-distance space. The overlap weights seed charge; it
does not move the chosen root.
"""

import math
from numba import njit

@njit(cache=True)
def disk_coordinate_cdf(z):
    """CDF of one coordinate for a uniformly filled unit disk."""
    if z <= -1.0:
        return 0.0
    if z >= 1.0:
        return 1.0
    zz = z
    root = math.sqrt(max(0.0, 1.0 - zz * zz))
    return 0.5 + (math.asin(zz) + zz * root) / math.pi

@njit(cache=True)
def disk_first_moment(zlo, zhi):
    """Integral of z * p_disk(z) dz over zlo..zhi for a unit disk coordinate."""
    if zlo < -1.0:
        zlo = -1.0
    elif zlo > 1.0:
        zlo = 1.0
    if zhi < -1.0:
        zhi = -1.0
    elif zhi > 1.0:
        zhi = 1.0
    if zhi <= zlo:
        return 0.0
    a_lo = max(0.0, 1.0 - zlo * zlo)
    a_hi = max(0.0, 1.0 - zhi * zhi)
    return 2.0 / (3.0 * math.pi) * (a_lo**1.5 - a_hi**1.5)

@njit(cache=True)
def endpoint_overlap(s_center, track_length, h, scope_code):
    """Finite-aperture overlap fraction and mean source coordinate.

    scope_code: 0 start edge only, 1 end edge only, 2 full finite interval.
    """
    L = track_length
    if L < 0.0:
        L = 0.0
    if not math.isfinite(s_center) or not math.isfinite(L):
        return (0.0, 0.0)
    if not math.isfinite(h) or h <= 1e-12:
        inside = False
        if scope_code == 0:
            inside = s_center >= 0.0
        elif scope_code == 1:
            inside = s_center <= L
        else:
            inside = s_center >= 0.0 and s_center <= L
        if inside:
            sm = s_center
            if sm < 0.0:
                sm = 0.0
            elif sm > L:
                sm = L
            return (1.0, sm)
        return (0.0, 0.0)
    if scope_code == 0:
        zlo_raw = -s_center / h
        zhi_raw = 1.0
    elif scope_code == 1:
        zlo_raw = -1.0
        zhi_raw = (L - s_center) / h
    else:
        zlo_raw = -s_center / h
        zhi_raw = (L - s_center) / h
    w = disk_coordinate_cdf(zhi_raw) - disk_coordinate_cdf(zlo_raw)
    if not math.isfinite(w) or w <= 0.0:
        return (0.0, 0.0)
    zlo = zlo_raw
    if zlo < -1.0:
        zlo = -1.0
    elif zlo > 1.0:
        zlo = 1.0
    zhi = zhi_raw
    if zhi < -1.0:
        zhi = -1.0
    elif zhi > 1.0:
        zhi = 1.0
    moment_z = disk_first_moment(zlo, zhi)
    s_mean = s_center + h * moment_z / w
    if s_mean < 0.0:
        s_mean = 0.0
    elif s_mean > L:
        s_mean = L
    return (w, s_mean)

@njit(cache=True)
def interpolate_stopping_power(E, stopping_energy_grid, stopping_power_grid):
    """np.interp equivalent for the stopping-power table, scalar/numba."""
    n = stopping_energy_grid.shape[0]
    if n <= 0:
        return 0.0
    if E <= stopping_energy_grid[0]:
        return stopping_power_grid[0]
    if E >= stopping_energy_grid[n - 1]:
        return stopping_power_grid[n - 1]
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if stopping_energy_grid[mid] < E:
            lo = mid + 1
        else:
            hi = mid
    x0 = stopping_energy_grid[lo - 1]
    x1 = stopping_energy_grid[lo]
    y0 = stopping_power_grid[lo - 1]
    y1 = stopping_power_grid[lo]
    if x1 <= x0:
        return y0
    return y0 + (E - x0) / (x1 - x0) * (y1 - y0)
