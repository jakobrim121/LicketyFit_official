"""Receiver-atlas interpolation for the original point-node fallback.

The seven entries are the scalar acceptance and its six symmetric second moments in photon direction. Three coefficients
expand the outgoing water survival around the atlas reference attenuation. Distances are millimetres.
"""

import numpy as np
from numba import njit

@njit(cache=True, inline="always")
def grid_cell(coordinate, grid):
    # Clamp to the outermost cell: the atlas has no cells beyond its grid.
    if coordinate <= grid[0]:
        return (0, 0.0)
    if coordinate >= grid[grid.size - 1]:
        return (grid.size - 2, 1.0)
    lo = 0
    hi = grid.size
    while lo < hi:
        mid = (lo + hi) // 2
        if grid[mid] < coordinate:
            lo = mid + 1
        else:
            hi = mid
    index = lo - 1
    return (index, (coordinate - grid[index]) / (grid[index + 1] - grid[index]))

@njit(cache=True, fastmath=True)
def point_node_total(
    position, polarization, phase_a, phase_b, outgoing_attenuation, channel, x_grid, y_grid, z_grid, moments,
    reference_attenuation
):
    total = 0.0
    rayleigh = 0.0
    raman = 0.0
    # Trilinear spatial interpolation, then a quadratic attenuation correction.
    for node in range(position.shape[0]):
        ix, tx = grid_cell(position[node, 0], x_grid)
        iy, ty = grid_cell(position[node, 1], y_grid)
        iz, tz = grid_cell(position[node, 2], z_grid)
        moment = np.zeros(7, dtype=np.float64)
        attenuation_delta = outgoing_attenuation[node] - reference_attenuation
        for ax in range(2):
            wx = 1.0 - tx if ax == 0 else tx
            for ay in range(2):
                wy = 1.0 - ty if ay == 0 else ty
                for az in range(2):
                    wz = 1.0 - tz if az == 0 else tz
                    corner_weight = wx * wy * wz
                    for component in range(7):
                        m0 = float(moments[ix + ax, iy + ay, iz + az, 0, component])
                        m1 = float(moments[ix + ax, iy + ay, iz + az, 1, component])
                        m2 = float(moments[ix + ax, iy + ay, iz + az, 2, component])
                        moment[component] += corner_weight * (
                            m0 - attenuation_delta * m1 + 0.5 * attenuation_delta * attenuation_delta * m2
                        )
        ex = polarization[node, 0]
        ey = polarization[node, 1]
        ez = polarization[node, 2]
        polarized_projection = (
            moment[1] * ex * ex + moment[2] * ey * ey + moment[3] * ez * ez + 2.0 * moment[4] * ex * ey +
            2.0 * moment[5] * ex * ez + 2.0 * moment[6] * ey * ez
        )
        charge = (phase_a[node] * (moment[0] - polarized_projection) + phase_b[node] * moment[0])
        if charge < 0.0 and charge > -1e-10:
            charge = 0.0
        total += charge
        if channel[node] == 0:
            rayleigh += charge
        else:
            raman += charge
    return (total, rayleigh, raman)
