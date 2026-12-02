"""Cell-wise molecular-light integral through the detector receiver atlas.

This is the supplied fast fitter's corrected unhit-PMT charge integral. The four-point positive water-distance rule and
all reduction orders are retained. The point-node approximation remains the compatibility fallback.
"""

import math
import numpy as np
from numba import njit

from .receiver_moments import grid_cell

@njit(cache=True)
def integrate_cells(rays, x_grid, y_grid, z_grid, moments, reference_attenuation, quadrature_nodes, quadrature_weights):
    (
        source, direction, polarization, extent, polarized_weight, isotropic_weight, incident_attenuation,
        outgoing_attenuation, incident_group, outgoing_group, emission_time, channel
    ) = rays
    result = 0.0
    rayleigh = 0.0
    raman = 0.0
    mass_error = 0.0
    segments = 0
    fallbacks = 0
    # Split each incident ray at every crossed atlas plane. This makes the trilinear basis polynomial inside each
    # integration interval.
    for ray_index in range(len(extent)):
        edges = np.empty(len(x_grid) + len(y_grid) + len(z_grid) + 2)
        edges[0] = 0.0
        edges[1] = extent[ray_index]
        count = 2
        for axis in range(3):
            grid = x_grid if axis == 0 else y_grid if axis == 1 else z_grid
            if abs(direction[ray_index, axis]) > 1e-14:
                for plane in grid:
                    distance = (plane - source[ray_index, axis]) / direction[ray_index, axis]
                    if 0 < distance < extent[ray_index]:
                        edges[count] = distance
                        count += 1
        edges = np.sort(edges[:count])
        mass = 0.0
        ray_charge = 0.0
        segments += count - 1
        ex, ey, ez = polarization[ray_index]
        projection = np.array([
            polarized_weight[ray_index] + isotropic_weight[ray_index], -polarized_weight[ray_index] * ex * ex,
            -polarized_weight[ray_index] * ey * ey, -polarized_weight[ray_index] * ez * ez,
            -2 * polarized_weight[ray_index] * ex * ey, -2 * polarized_weight[ray_index] * ex * ez,
            -2 * polarized_weight[ray_index] * ey * ez
        ])
        attenuation_delta = outgoing_attenuation[ray_index] - reference_attenuation
        for cell_index in range(count - 1):
            half = 0.5 * (edges[cell_index + 1] - edges[cell_index])
            mid = 0.5 * (edges[cell_index + 1] + edges[cell_index])
            position = source[ray_index] + mid * direction[ray_index]
            ix, tx = grid_cell(position[0], x_grid)
            iy, ty = grid_cell(position[1], y_grid)
            iz, tz = grid_cell(position[2], z_grid)
            corner = np.empty(8)
            negative = False
            corner_index = 0
            for ax in range(2):
                for ay in range(2):
                    for az in range(2):
                        value = 0.0
                        for component in range(7):
                            value += projection[component] * (
                                float(moments[ix + ax, iy + ay, iz + az, 0, component]) - attenuation_delta *
                                float(moments[ix + ax, iy + ay, iz + az, 1, component]) + 0.5 * attenuation_delta *
                                attenuation_delta * float(moments[ix + ax, iy + ay, iz + az, 2, component])
                            )
                        corner[corner_index] = value
                        corner_index += 1
                        negative = negative or value < 0
            # A negative corner uses the original point interpolation. Never discard a corner or replace it by an
            # arbitrary positive weight.
            if negative:
                fallbacks += 1
            # Integrate the eight nonnegative corner basis functions against incident survival, then apply the projected
            # receiver moments.
            measure = np.zeros(8)
            cell = 0.0
            for sample in range(len(quadrature_nodes)):
                distance = mid + half * quadrature_nodes[sample]
                sample_position = source[ray_index] + distance * direction[ray_index]
                tx = min(1.0, max(0.0, (sample_position[0] - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix])))
                ty = min(1.0, max(0.0, (sample_position[1] - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy])))
                tz = min(1.0, max(0.0, (sample_position[2] - z_grid[iz]) / (z_grid[iz + 1] - z_grid[iz])))
                survival_measure = (
                    half * quadrature_weights[sample] * math.exp(-incident_attenuation[ray_index] * distance)
                )
                mass += survival_measure
                corner_index = 0
                if negative:
                    moment = np.zeros(7)
                for ax in range(2):
                    wx = 1 - tx if ax == 0 else tx
                    for ay in range(2):
                        wy = 1 - ty if ay == 0 else ty
                        for az in range(2):
                            wz = 1 - tz if az == 0 else tz
                            weight = wx * wy * wz
                            if negative:
                                for component in range(7):
                                    moment[component] += weight * (
                                        float(moments[ix + ax, iy + ay, iz + az, 0, component]) -
                                        attenuation_delta * float(moments[ix + ax, iy + ay, iz + az, 1, component]) +
                                        0.5 * attenuation_delta * attenuation_delta *
                                        float(moments[ix + ax, iy + ay, iz + az, 2, component])
                                    )
                            else:
                                measure[corner_index] += survival_measure * weight
                            corner_index += 1
                if negative:
                    polarized_projection = (
                        moment[1] * ex * ex + moment[2] * ey * ey + moment[3] * ez * ez + 2 * moment[4] * ex * ey +
                        2 * moment[5] * ex * ez + 2 * moment[6] * ey * ez
                    )
                    value = (
                        polarized_weight[ray_index] * (moment[0] - polarized_projection) +
                        isotropic_weight[ray_index] * moment[0]
                    )
                    if value < 0 and value > -1e-10:
                        value = 0.0
                    assert value >= 0 and math.isfinite(value)
                    cell += survival_measure * value
            if not negative:
                cell = measure @ corner
            assert cell >= 0 and math.isfinite(cell)
            ray_charge += cell
        expected = (
            -math.expm1(-incident_attenuation[ray_index] * extent[ray_index]) /
            incident_attenuation[ray_index] if incident_attenuation[ray_index] > 0 else extent[ray_index]
        )
        mass_error = max(mass_error, abs(mass - expected) / expected)
        result += ray_charge
        if channel[ray_index] == 0:
            rayleigh += ray_charge
        else:
            raman += ray_charge
    return (result, rayleigh, raman, mass_error, segments, fallbacks)
