"""Clip finite simulation step chords to the WCTE active-water volume."""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from ..path_boundary import PathBoundary

class ActiveWaterSegments:
    """Find passages through the fitter's prism with its mPMT dome caps removed."""
    def __init__(self, water):
        self.water = water
        self.outer = PathBoundary(
            replace(
                water, exclusion_centres_mm=water.exclusion_centres_mm[:0], exclusion_axes=water.exclusion_axes[:0],
                exclusion_slots=water.exclusion_slots[:0]
            )
        )
        self.domes = cKDTree(water.exclusion_centres_mm) if len(water.exclusion_centres_mm) else None

    def _excluded_intervals(self, start, delta, length, low, high):
        water = self.water
        relative = start - water.exclusion_centres_mm
        direction = delta / length
        # Intersect the sphere chord with the half-space above the dome's cap plane.
        closest = -(relative @ direction)
        perpendicular = relative + closest[:, None] * direction
        half_sq = water.exclusion_radius_mm**2 - np.einsum("ij,ij->i", perpendicular, perpendicular)
        half = np.sqrt(np.maximum(0.0, half_sq))
        axial = np.einsum("ij,ij->i", relative, water.exclusion_axes) - water.exclusion_cap_cut_mm
        slope = water.exclusion_axes @ delta
        plane = np.divide(-axial, slope, out=np.zeros_like(slope), where=slope != 0)
        low = np.maximum(np.maximum(low, (closest - half) / length), np.where(slope > 0, plane, -np.inf))
        high = np.minimum(np.minimum(high, (closest + half) / length), np.where(slope < 0, plane, np.inf))
        valid = (half_sq > 0) & ((slope != 0) | (axial > 0)) & (high > low)
        return sorted(zip(low[valid], high[valid]))

    def _water_intervals(self, starts, stops, deltas, lengths):
        # Clip each stored straight step to all outer half-spaces at once.
        pre, post = self.outer.signed_distances(np.stack((starts, stops)))
        before, after = pre < 0, post < 0
        fraction = np.divide(pre, pre - post, out=np.zeros_like(pre), where=before ^ after)
        lower = np.max(np.where(before, fraction, 0.0), axis=1)
        upper = np.min(np.where(after, fraction, 1.0), axis=1)
        candidates = np.flatnonzero((lengths > 0) & (upper > lower) & ~np.any(before & after, axis=1))
        near_dome = np.zeros(len(candidates), dtype=bool)
        if self.domes is not None:
            # A finite step cannot reach a dome whose sphere is farther away than its length.
            near_dome = self.domes.query_ball_point(
                starts[candidates], self.water.exclusion_radius_mm + lengths[candidates], return_length=True
            ) > 0
        for i, near in zip(candidates, near_dome):
            low, high = lower[i], upper[i]
            if near:
                for begin, end in self._excluded_intervals(starts[i], deltas[i], lengths[i], low, high):
                    if begin > low:
                        yield int(i), float(low), float(begin)
                    low = max(low, end)
            if high > low:
                yield int(i), float(low), float(high)

    def first_passage(self, starts, stops):
        """Return (entry, exit, length_mm) for the first continuous passage, or None.

        A boundary is represented by (step index, fraction). A primary born in the water
        has no entry, and a track ending in water has no exit. Later reentries are separate.
        """
        deltas = stops - starts
        lengths = np.linalg.norm(deltas, axis=1)
        # Spatial tolerance for a boundary shared by adjacent steps and zero-motion steps.
        tolerance = 1e-7
        passage = None
        length_mm = 0.0
        for i, low, high in self._water_intervals(starts, stops, deltas, lengths):
            if (high - low) * lengths[i] <= tolerance:
                continue
            if passage is None:
                starts_inside = lengths[:i].sum() + low * lengths[i] <= tolerance
                entry = None if starts_inside else (i, low)
            elif low * lengths[i] + lengths[passage[0] + 1:i].sum() > tolerance:
                break
            length_mm += (high - low) * lengths[i]
            passage = i, high
            if (1.0 - high) * lengths[i] > tolerance:
                break
        if passage is None:
            return None
        previous, end = passage
        ends_inside = (1.0 - end) * lengths[previous] + lengths[previous + 1:].sum() <= tolerance
        return entry, None if ends_inside else passage, float(length_mm)
