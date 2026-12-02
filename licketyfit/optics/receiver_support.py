"""Conservative receiver exclusion before the primary-light integration.

Retain exact selected-PMT light and distribute the remaining atlas total.

The uniform inactive-PMT field is a supplied model approximation. It preserves the total contribution to the unhit
charge likelihood. An incompatible atlas is rejected so the caller can evaluate every PMT explicitly.
"""

import math
import numpy as np
from numba import njit

def fill_inactive(channel_count, selected, selected_rayleigh, selected_raman, total_rayleigh, total_raman):
    rayleigh, raman = np.zeros(channel_count, dtype=np.float64), np.zeros(channel_count, dtype=np.float64)
    rayleigh[selected], raman[selected] = selected_rayleigh, selected_raman
    inactive = np.ones(channel_count, dtype=bool)
    inactive[selected] = False
    count = int(np.count_nonzero(inactive))
    missing_rayleigh = float(total_rayleigh) - float(np.sum(selected_rayleigh))
    missing_raman = float(total_raman) - float(np.sum(selected_raman))
    if count <= 0 or missing_rayleigh < -1e-8 or missing_raman < -1e-8:
        return None
    if missing_rayleigh > 0.0:
        rayleigh[inactive] = missing_rayleigh / count
    if missing_raman > 0.0:
        raman[inactive] = missing_raman / count
    return rayleigh + raman, rayleigh, raman

@njit(cache=True)
def receiver_mask(
    receivers, distance, position, tangent, beta, cone_cosine, covariance, aperture_mm, chromatic_variance=0.0
):
    """Keep every PMT that may intersect an existing eight-sigma cone interval.

    Enclose the curved path around its initial straight direction. The maximum displacement and direction changes bound
    its cone residual at every node. This only removes receivers that the full kernel would assign zero light; the
    eight-sigma optical-support approximation itself is unchanged.
    """
    direction = tangent[0] / math.sqrt(np.dot(tangent[0], tangent[0]))
    length = distance[-1] - distance[0]
    displacement_bound = direction_bound = longest_interval = 0.0
    position_variance = cross_covariance = slope_variance = 0.0
    for node in range(len(distance)):
        displacement = position[node] - (position[0] + direction * (distance[node] - distance[0]))
        displacement_bound = max(displacement_bound, math.sqrt(np.dot(displacement, displacement)))
        difference = tangent[node] - direction
        direction_bound = max(direction_bound, math.sqrt(np.dot(difference, difference)))
        position_variance = max(position_variance, covariance[node, 0, 0])
        cross_covariance = max(cross_covariance, abs(covariance[node, 0, 1]))
        slope_variance = max(slope_variance, covariance[node, 1, 1])
        if node:
            longest_interval = max(longest_interval, distance[node] - distance[node - 1])
    cosine_min, cosine_max, beta_min = (np.min(cone_cosine), np.max(cone_cosine), np.min(beta))
    keep = np.ones(len(receivers), np.bool_)
    if beta_min <= 0.0 or not np.isfinite(
        displacement_bound + direction_bound + position_variance + cross_covariance + slope_variance
    ):
        return keep
    for receiver in range(len(receivers)):
        x = receivers[receiver, 0] - position[0, 0]
        y = receivers[receiver, 1] - position[0, 1]
        z = receivers[receiver, 2] - position[0, 2]
        end_x, end_y, end_z = (x - direction[0] * length, y - direction[1] * length, z - direction[2] * length)
        radius_start = math.sqrt(x * x + y * y + z * z)
        radius_end = math.sqrt(end_x * end_x + end_y * end_y + end_z * end_z)
        if radius_start < 1e-10 or radius_end < 1e-10:
            continue
        projection = max(0.0, min(length, x * direction[0] + y * direction[1] + z * direction[2]))
        offset_x, offset_y, offset_z = (
            x - direction[0] * projection, y - direction[1] * projection, z - direction[2] * projection
        )
        clearance = math.sqrt(offset_x * offset_x + offset_y * offset_y + offset_z * offset_z)
        if clearance < 1e-10:
            continue
        minimum = max(clearance - displacement_bound - longest_interval, 1.0)
        width_bound = 8.0 * math.sqrt(
            max(
                slope_variance + 2.0 * cross_covariance / minimum +
                (position_variance + 0.25 * aperture_mm * aperture_mm) / (minimum * minimum) + chromatic_variance /
                (beta_min * beta_min), 1e-14
            )
        )
        perturbation = direction_bound + 2.0 * displacement_bound / clearance + 1e-10
        upper = ((direction[0] * x + direction[1] * y + direction[2] * z) / radius_start - cosine_min + perturbation)
        lower = ((direction[0] * end_x + direction[1] * end_y + direction[2] * end_z) / radius_end - cosine_max -
                 perturbation)
        if upper < -width_bound or lower > width_bound:
            keep[receiver] = False
    return keep
