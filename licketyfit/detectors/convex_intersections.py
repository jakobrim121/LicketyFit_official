"""Fast half-space containment and lazy construction of the first surface hit.

Only the winning intersection needs a normalized surface normal and metadata. Near a floating-point containment tie,
retain the original NumPy reduction.
"""

import math
import numpy as np
from numba import njit

@njit(cache=True)
def contains_planes(point, lower, upper, locations, normals, margin, tolerance):
    """Return 0 outside, 1 inside, or 2 when reduction rounding can decide."""
    for axis in range(3):
        if not math.isfinite(point[axis]):
            return 0
        if (point[axis] < lower[axis] + margin - tolerance or point[axis] > upper[axis] - margin + tolerance):
            return 0
    threshold = margin - tolerance
    for plane in range(len(locations)):
        a = (point[0] - locations[plane, 0]) * normals[plane, 0]
        b = (point[1] - locations[plane, 1]) * normals[plane, 1]
        c = (point[2] - locations[plane, 2]) * normals[plane, 2]
        distance = (a + b) + c
        uncertainty = 3.552713678800501e-15 * (abs(a) + abs(b) + abs(c) + abs(threshold) + 1.0)
        if not math.isfinite(distance) or abs(distance - threshold) <= uncertainty:
            return 2
        if distance < threshold:
            return 0
    return 1

def first_convex_exit(volume, point, direction, *, extra_margin_mm=0.0, tolerance_mm=1e-8, assume_inside=False):
    from .volume import BoundarySurfaceHit

    point = np.asarray(point, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if (
        point.shape != (3, ) or direction.shape != (3, )
        or not (np.all(np.isfinite(point)) and np.all(np.isfinite(direction)))
    ):
        return None
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        return None
    direction = np.ascontiguousarray(direction / norm, dtype=np.float64)
    margin = volume._effective_margin(extra_margin_mm)
    if not assume_inside and not volume.contains(point, tolerance_mm=tolerance_mm, extra_margin_mm=extra_margin_mm):
        return None
    lower, upper = volume.axis_lo + margin, volume.axis_hi - margin
    count = len(volume.locations)
    distance = np.full(3 + count, np.inf)
    for axis in range(3):
        if direction[axis] > 1e-15:
            distance[axis] = (upper[axis] - point[axis]) / direction[axis]
        elif direction[axis] < -1e-15:
            distance[axis] = (lower[axis] - point[axis]) / direction[axis]
    if count:
        current = np.einsum("ij,ij->i", point[None, :] - volume.locations, volume.inward_axes)
        velocity = volume.inward_axes @ direction
        active = np.flatnonzero(velocity < -1e-15)
        distance[3 + active] = (current[active] - margin) / (-velocity[active])
    valid = np.isfinite(distance) & (distance >= -float(tolerance_mm))
    distance = np.maximum(distance, 0.0)
    indices = np.flatnonzero(valid)
    # Plane surfaces precede Cartesian-box surfaces at an exact tie; retain the original index as the final tie breaker.
    ordered = indices[np.lexsort((indices, np.where(indices < 3, 30, 10), distance[indices]))]
    probe = max(1e-5, 10.0 * float(tolerance_mm))
    probe_tolerance = max(1e-10, 0.1 * float(tolerance_mm))
    for index in ordered:
        length = float(distance[index])
        if index < 3:
            normal = np.zeros(3, dtype=np.float64)
            normal[index] = 1.0 if direction[index] > 0.0 else -1.0
            piece = f"axis_{index}_{'max' if direction[index]>0. else 'min'}"
            surface_index = int(index)
        else:
            normal = -volume.inward_axes[index - 3]
            piece = "convex_mpmt_plane"
            surface_index = int(index - 3)
        normal_norm = float(np.linalg.norm(normal))
        if not np.all(np.isfinite(normal)) or normal_norm <= 0.0:
            continue
        normal = np.ascontiguousarray(normal / normal_norm, dtype=np.float64)
        after = point + (length + probe) * direction
        if volume.contains(after, tolerance_mm=probe_tolerance, extra_margin_mm=extra_margin_mm):
            continue
        return BoundarySurfaceHit(
            length, np.ascontiguousarray(point + length * direction), normal, "detector_outer", piece, None,
            surface_index
        )
    return None
