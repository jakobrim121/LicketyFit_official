"""Separate the fitted threshold range from the visible detector chord.

An exiting particle can have a longer full water-equivalent range than the segment seen by the PMTs. Boundary clipping
changes emitting support without changing the initial energy represented by that range.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
from ..detectors.volume import BoundarySurfaceHit, ConvexDetectorVolume

@dataclass(frozen=True)
class BoundaryClippedTrack:
    """Canonical detector chord for a through-going line hypothesis.

    ``reference`` is any interior point on the fitted line.  Translation of that point along the line does not change
    the physical chord; the returned entry/exit points therefore remove the otherwise exact longitudinal/t0 degeneracy
    of a through-going track.
    """

    reference: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    direction: np.ndarray
    visible_length_mm: float
    backward_distance_mm: float
    forward_distance_mm: float
    inset_mm: float
    entry_hit: BoundarySurfaceHit
    exit_hit: BoundarySurfaceHit

def resolve_boundary_clipped_track(
    detector: ConvexDetectorVolume, reference: Sequence[float], direction: Sequence[float], *, inset_mm: float = 0.5,
    tolerance_mm: float = 1.0e-6
) -> BoundaryClippedTrack | None:
    """Clip an infinite oriented line to a convex detector volume.

    The source point is placed a small distance inside the upstream boundary and the endpoint the same distance inside
    the downstream boundary.  The inset avoids floating-point rejection at a half-space boundary while being negligible
    compared with detector/PMT scales.  The returned direction keeps its supplied orientation, so swapping ``d`` for
    ``-d`` swaps entry and exit.
    """
    point = np.asarray(reference, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    if point.shape != (3, ) or d.shape != (3, ):
        return None
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(d))):
        return None
    norm = float(np.linalg.norm(d))
    if norm <= 0.0:
        return None
    d = np.ascontiguousarray(d / norm, dtype=np.float64)
    # The first ray call performs the same start containment test internally; the forward call can then safely assume
    # the point is in active water.
    backward_hit = detector.ray_exit_hit(point, -d, tolerance_mm=tolerance_mm, _assume_inside=False)
    forward_hit = detector.ray_exit_hit(point, d, tolerance_mm=tolerance_mm, _assume_inside=True)
    if backward_hit is None or forward_hit is None:
        return None
    backward = float(backward_hit.distance_mm)
    forward = float(forward_hit.distance_mm)
    if not (math.isfinite(backward) and math.isfinite(forward)):
        return None
    chord = backward + forward
    if chord <= 0.0:
        return None
    inset = max(0.0, float(inset_mm))
    # Leave a positive modeled segment even for a pathological grazing line.
    inset = min(inset, max(0.0, 0.5 * chord - 1.0e-6))
    length = chord - 2.0 * inset
    if not math.isfinite(length) or length <= 0.0:
        return None
    entry = point - (backward - inset) * d
    exit_point = point + (forward - inset) * d
    # The two points are inset from the first boundary reached in each direction.  Every point between them is therefore
    # in the same connected active-water interval; re-testing both endpoints is redundant.
    return BoundaryClippedTrack(
        reference=np.ascontiguousarray(point, dtype=np.float64), entry=np.ascontiguousarray(entry, dtype=np.float64),
        exit=np.ascontiguousarray(exit_point, dtype=np.float64), direction=d, visible_length_mm=float(length),
        backward_distance_mm=float(backward), forward_distance_mm=float(forward), inset_mm=float(inset),
        entry_hit=backward_hit, exit_hit=forward_hit
    )

@dataclass(frozen=True)
class RangeClippedTrack:
    """Finite-range track clipped to the active detector volume.

    ``full_range_mm`` is the fitted water-equivalent CSDA range remaining to Cherenkov threshold at ``start``.
    ``visible_length_mm`` is only the part of that range that lies in the active detector.  The construction therefore
    never predicts light outside the detector, while the in-detector light yield, Cherenkov angle and particle timing
    still depend on the fitted entry/start energy.
    """

    reference: np.ndarray
    start: np.ndarray
    endpoint: np.ndarray
    boundary_exit: np.ndarray
    direction: np.ndarray
    full_range_mm: float
    visible_length_mm: float
    distance_to_boundary_mm: float
    starts_at_boundary: bool
    exits_detector: bool
    topology: str
    inset_mm: float
    backward_distance_mm: float
    start_boundary_hit: BoundarySurfaceHit | None
    exit_boundary_hit: BoundarySurfaceHit

def resolve_range_clipped_track(
    detector: ConvexDetectorVolume, reference: Sequence[float], direction: Sequence[float], full_range_mm: float, *,
    starts_at_boundary: bool, inset_mm: float = 0.5, tolerance_mm: float = 1.0e-6
) -> RangeClippedTrack | None:
    """Resolve any start/stop versus boundary-crossing topology.

    For an internal-start hypothesis, ``reference`` is the physical light-onset point.  For a boundary-entry hypothesis
    it is any interior point on the oriented line; the canonical upstream water entry is derived by clipping the
    infinite line.  In both cases the fitted range is independent of the visible detector segment.
    """
    point = np.asarray(reference, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    full_range = float(full_range_mm)
    if point.shape != (3, ) or d.shape != (3, ):
        return None
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(d))):
        return None
    if not math.isfinite(full_range) or full_range <= 0.0:
        return None
    norm = float(np.linalg.norm(d))
    if norm <= 0.0:
        return None
    d = np.ascontiguousarray(d / norm, dtype=np.float64)
    inset = max(0.0, float(inset_mm))

    backward_distance = 0.0
    start_boundary_hit: BoundarySurfaceHit | None = None
    if bool(starts_at_boundary):
        chord = resolve_boundary_clipped_track(detector, point, d, inset_mm=inset, tolerance_mm=tolerance_mm)
        if chord is None:
            return None
        start = chord.entry
        boundary_exit = chord.exit
        distance_to_boundary = float(chord.visible_length_mm)
        backward_distance = float(chord.backward_distance_mm - chord.inset_mm)
        inset = float(chord.inset_mm)
        start_boundary_hit = chord.entry_hit
        exit_boundary_hit = chord.exit_hit
    else:
        start = np.ascontiguousarray(point, dtype=np.float64)
        forward_hit = detector.ray_exit_hit(start, d, tolerance_mm=tolerance_mm, _assume_inside=False)
        if forward_hit is None:
            return None
        forward = float(forward_hit.distance_mm)
        if not math.isfinite(forward) or forward <= 0.0:
            return None
        # Keep the emitted endpoint infinitesimally inside the convex volume.
        effective_inset = min(inset, max(0.0, forward - 1.0e-6))
        distance_to_boundary = float(forward - effective_inset)
        if distance_to_boundary <= 0.0:
            return None
        boundary_exit = start + distance_to_boundary * d
        inset = float(effective_inset)
        exit_boundary_hit = forward_hit

    # A range that reaches the inset downstream surface is an exiting track. The tolerance prevents unstable topology
    # flips from roundoff at equality.
    exits = bool(full_range >= distance_to_boundary - max(tolerance_mm, 1.0e-9))
    visible = float(distance_to_boundary if exits else full_range)
    endpoint = start + visible * d
    if visible <= 0.0 or not math.isfinite(visible):
        return None
    # ``boundary_exit`` is the first forward boundary and ``endpoint`` lies on
    # the active-water segment before it.  The start was validated by the ray
    # intersection used above.  Additional contains() calls here repeat the
    # same exact geometry without adding a physical constraint.

    if bool(starts_at_boundary):
        topology = ("boundary_entry_boundary_exit" if exits else "boundary_entry_internal_stop")
    else:
        topology = ("internal_start_boundary_exit" if exits else "internal_start_internal_stop")
    return RangeClippedTrack(
        reference=np.ascontiguousarray(point, dtype=np.float64), start=np.ascontiguousarray(start, dtype=np.float64),
        endpoint=np.ascontiguousarray(endpoint, dtype=np.float64),
        boundary_exit=np.ascontiguousarray(boundary_exit,
                                           dtype=np.float64), direction=d, full_range_mm=float(full_range),
        visible_length_mm=float(visible), distance_to_boundary_mm=float(distance_to_boundary),
        starts_at_boundary=bool(starts_at_boundary), exits_detector=bool(exits), topology=str(topology),
        inset_mm=float(inset), backward_distance_mm=float(backward_distance), start_boundary_hit=start_boundary_hit,
        exit_boundary_hit=exit_boundary_hit
    )
