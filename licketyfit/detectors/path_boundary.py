"""First exit of a sampled curved muon path from the detector's active water.

IWCD uses linear half-space crossings. WCTE uses its prism and exact spherical cap exclusions, including a segment that
enters and leaves a dome between two in-water nodes. Only optical support is shortened; the fitted initial energy and
full material range do not change.
"""

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from ..trajectory.curved_path import PhysicalDomainError

@njit(cache=True)
def _convex_distances(points, lower, upper, locations, axes, margin):
    result = np.empty((len(points), 6 + len(locations)))
    for row in range(len(points)):
        for coordinate in range(3):
            result[row, coordinate] = (points[row, coordinate] - lower[coordinate] - margin)
            result[row, coordinate + 3] = (upper[coordinate] - points[row, coordinate] - margin)
        for plane in range(len(locations)):
            x = (points[row, 0] - locations[plane, 0]) * axes[plane, 0]
            y = (points[row, 1] - locations[plane, 1]) * axes[plane, 1]
            z = (points[row, 2] - locations[plane, 2]) * axes[plane, 2]
            result[row, 6 + plane] = (x + y) + z - margin
    return result

@dataclass(frozen=True)
class PathBoundary:
    volume: object

    @property
    def uses_only_planes(self):
        return (self.volume.boundary_model != "wcte_prism" and not self.volume.exclusion_centres_mm.size)

    def signed_distances(self, points):
        """Return positive-inside constraints in mm for each sampled position.

        For a cap exclusion, max(distance-to-sphere, distance-below-cap-plane) is nonnegative outside the cap and
        negative inside it. It is a signed constraint, not the exact shortest distance to the combined surface.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError("Path positions must end in three spatial coordinates")
        volume = self.volume
        margin = float(volume._effective_margin(0.0))
        if self.uses_only_planes:
            result = _convex_distances(
                points.reshape(-1, 3), volume.axis_lo, volume.axis_hi, volume.locations, volume.inward_axes, margin
            )
            return result.reshape((*points.shape[:-1], result.shape[-1]))
        box = np.concatenate((points - volume.axis_lo - margin, volume.axis_hi - points - margin), axis=-1)
        if volume.boundary_model == "wcte_prism":
            normals = np.array([[
                math.cos(2.0 * math.pi * j / volume.prism_n_sides), 0.0,
                math.sin(2.0 * math.pi * j / volume.prism_n_sides)
            ] for j in range(volume.prism_n_sides)])
            planes = volume.prism_apothem_mm - margin - points @ normals.T
        else:
            planes = (np.einsum("...pj,pj->...p", points[..., None, :] - volume.locations, volume.inward_axes) - margin)
        result = np.concatenate((box, planes), axis=-1)
        if volume.exclusion_centres_mm.size:
            relative = points[..., None, :] - volume.exclusion_centres_mm
            radial = (np.sqrt(np.sum(relative * relative, axis=-1)) - volume.exclusion_radius_mm)
            axial = np.einsum("...pj,pj->...p", relative, volume.exclusion_axes)
            outside_caps = np.maximum(radial, volume.exclusion_cap_cut_mm - axial)
            result = np.concatenate((result, outside_caps), axis=-1)
        return result

    def first_crossing(self, positions, distances=None):
        """Return (segment index, fraction) for the first exit, or None."""
        positions = np.asarray(positions, dtype=np.float64)
        distances = self.signed_distances(positions) if distances is None else distances
        if np.any(distances[0] < -1e-8):
            raise PhysicalDomainError("Muon starts outside active water")
        if self.uses_only_planes:
            outside = np.flatnonzero(np.any(distances < -1e-8, axis=1))
            if not len(outside):
                return None
            stop = int(outside[0])
            if stop == 0:
                raise PhysicalDomainError("Muon has no in-water support")
            before, after = distances[stop - 1], distances[stop]
            crossed = after < 0.0
            fraction = float(np.clip(np.min(before[crossed] / (before[crossed] - after[crossed])), 0.0, 1.0))
            return stop - 1, fraction
        # Endpoint containment alone is insufficient for a non-convex volume. Each constraint is 1-Lipschitz, so a start
        # clearance larger than the whole chord safely avoids an otherwise unnecessary intersection call.
        for segment, delta in enumerate(np.diff(positions, axis=0)):
            length = float(np.linalg.norm(delta))
            if length <= 0.0 or float(np.min(distances[segment])) > length + 1e-8:
                continue
            hit = self.volume.ray_exit_hit(positions[segment], delta / length)
            if hit is not None and (
                hit.distance_mm < length - 1e-8 or
                (hit.distance_mm <= length + 1e-8 and np.any(distances[segment + 1] < -1e-8))
            ):
                return segment, float(np.clip(hit.distance_mm / length, 0.0, 1.0))
        return None

    def first_exit_segment(self, positions):
        crossing = self.first_crossing(positions)
        return None if crossing is None else crossing[0]

    def clip(self, path, full_range_mm):
        """Keep and interpolate the path prefix ending at the first water exit.

        Every per-node field uses the same endpoint fraction. Optical response derivatives at a moving exit require
        complete physical differences; interpolating an interior Jacobian alone does not differentiate the changing
        support.
        """
        if "clipped" in path:
            return path
        distances = self.signed_distances(path["position"])
        crossing = self.first_crossing(path["position"], distances)
        result = dict(path)
        result.update(
            original_s=path["s"], clipped=crossing is not None, full_range_mm=float(full_range_mm),
            minimum_boundary_distance_mm=float(distances.min())
        )
        if crossing is None:
            return result
        segment, fraction = crossing
        stop = segment + 1
        for name, array in path.items():
            if (isinstance(array, np.ndarray) and array.ndim and len(array) == len(path["s"])):
                endpoint = array[stop - 1] + fraction * (array[stop] - array[stop - 1])
                result[name] = np.ascontiguousarray(
                    array[:stop] if fraction <= 1e-12 else np.concatenate((array[:stop], endpoint[None]), axis=0)
                )
        if len(result["s"]) < 2 or result["s"][-1] <= 0.0:
            raise PhysicalDomainError("Muon has no positive in-water path interval")
        result.update(exit_segment=segment, exit_fraction=fraction, visible_length_mm=float(result["s"][-1]))
        return result
