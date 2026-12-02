"""Active-water containment, first boundary crossings, and constrained steps.

IWCD uses its validated inward half-space planes. WCTE dispatches to the compiled prism/dome routine. No optical yield
or PMT charge model lives here.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Sequence
import numpy as np
from .wcte.intersections import (_contains_wcte_active_water_numba, _ray_exit_hit_wcte_numba)
from .convex_intersections import contains_planes, first_convex_exit

@dataclass(frozen=True)
class BoundarySurfaceHit:
    """First intersection of an interior ray with the active-water boundary.

    ``surface_kind`` describes the *interface* crossed by the ray.  For a WCTE mPMT dome, ``slot`` is the
    geometry-package module slot and ``surface_piece`` is either ``"sphere"`` or ``"cap_plane"``.  Ordinary prism/cap
    boundaries leave ``slot`` as ``None``.  The normal points out of the active-water region, so it is aligned with an
    exiting ray at a clean surface and points into the non-water mPMT exclusion at a dome surface.

    The track endpoint retains the surface identity as diagnostic metadata.
    """

    distance_mm: float
    point_mm: np.ndarray
    normal: np.ndarray
    surface_kind: str
    surface_piece: str
    slot: int | None = None
    surface_index: int | None = None

    def metadata(self) -> dict[str, object]:
        return {
            "distance_mm": float(self.distance_mm),
            "point_mm": np.asarray(self.point_mm, dtype=np.float64).tolist(),
            "normal": np.asarray(self.normal, dtype=np.float64).tolist(),
            "surface_kind": str(self.surface_kind),
            "surface_piece": str(self.surface_piece),
            "slot": None if self.slot is None else int(self.slot),
            "surface_index": (None if self.surface_index is None else int(self.surface_index))
        }

@dataclass(frozen=True)
class ConvexDetectorVolume:
    """Detector active-water interior and ray-exit model.

    The outer boundary is convex. Optional boundary-attached cap exclusions make the active optical water region locally
    non-convex while preserving a single connected water interval for ordinary detector-crossing lines.

    Two boundary representations are supported:

    ``convex_mpmt_planes``
        A detector-generic intersection of inward-facing mPMT base planes and
        the geometry bounding box.  This is suitable for a convex IWCD layout
        and is deliberately independent of any WCTE dimensions.

    ``wcte_prism``
        The exact 16-sided WCTE inner-water prism used by the optical transport.
        This keeps the track containment and photon boundary mathematically
        consistent instead of approximating WCTE with the mPMT base planes.
    """

    locations: np.ndarray
    inward_axes: np.ndarray
    axis_lo: np.ndarray
    axis_hi: np.ndarray
    margin_mm: float = 0.0
    reference_center: np.ndarray | None = None
    normal_flips: int = 0
    boundary_model: str = "convex_mpmt_planes"
    prism_n_sides: int = 0
    prism_apothem_mm: float = math.nan
    prism_y_min_mm: float = math.nan
    prism_y_max_mm: float = math.nan
    # Optional boundary-attached non-water spherical caps. WCTE mPMT domes
    # are the first use. Each exclusion is the interior of a sphere intersected
    # with (x-centre).axis >= cap_cut.
    exclusion_centres_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    exclusion_axes: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    exclusion_slots: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    exclusion_radius_mm: float = math.nan
    exclusion_cap_cut_mm: float = math.nan

    def __post_init__(self):
        if self.boundary_model not in {"convex_mpmt_planes", "wcte_prism"}:
            raise ValueError("Unknown active-water boundary model")
        if (self.boundary_model == "convex_mpmt_planes" and self.exclusion_centres_mm.size):
            raise ValueError("Cap exclusions are supported by the WCTE prism kernel")

    def _effective_margin(self, extra_margin_mm: float) -> float:
        return max(float(self.margin_mm) + float(extra_margin_mm), 0.0)

    def contains(self, point: Sequence[float], *, tolerance_mm: float = 1.0e-8, extra_margin_mm: float = 0.0) -> bool:
        x = np.asarray(point, dtype=np.float64)
        if x.shape != (3, ) or not np.all(np.isfinite(x)):
            return False
        margin = self._effective_margin(extra_margin_mm)
        if (self.boundary_model == "convex_mpmt_planes" and self.exclusion_centres_mm.size == 0):
            result = contains_planes(
                x, self.axis_lo, self.axis_hi, self.locations, self.inward_axes, margin, float(tolerance_mm)
            )
            if result != 2:
                return bool(result)
        if self.boundary_model == "wcte_prism":
            # The compiled kernel already performs the axis, prism and mPMT exclusion tests.  Avoid duplicating the axis
            # test and repeatedly wrapping detector-static contiguous arrays in the Python hot path.
            return bool(
                _contains_wcte_active_water_numba(
                    x, self.axis_lo, self.axis_hi, float(margin), int(self.prism_n_sides), float(self.prism_apothem_mm),
                    self.exclusion_centres_mm, self.exclusion_axes, float(self.exclusion_radius_mm),
                    float(self.exclusion_cap_cut_mm), float(tolerance_mm)
                )
            )
        if np.any(x < self.axis_lo + margin - tolerance_mm) or np.any(x > self.axis_hi - margin + tolerance_mm):
            return False
        if self.locations.size:
            distances = np.einsum("ij,ij->i", x[None, :] - self.locations, self.inward_axes)
            if float(np.min(distances)) < margin - tolerance_mm:
                return False
        return True

    def ray_exit_hit(
        self, point: Sequence[float], direction: Sequence[float], *, extra_margin_mm: float = 0.0,
        tolerance_mm: float = 1.0e-8, _assume_inside: bool = False
    ) -> BoundarySurfaceHit | None:
        """Return the first forward active-water boundary intersection.

        The input point must lie inside the requested shrunken volume. ``None`` is returned for invalid inputs or for a
        mathematically unbounded ray.

        Each detector's kernel finds its earliest valid outward crossing.
        """
        if (self.boundary_model == "convex_mpmt_planes" and self.exclusion_centres_mm.size == 0):
            return first_convex_exit(
                self, point, direction, extra_margin_mm=extra_margin_mm, tolerance_mm=tolerance_mm,
                assume_inside=_assume_inside
            )
        x = np.asarray(point, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        if x.shape != (3, ) or d.shape != (3, ):
            return None
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(d))):
            return None
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return None
        d = np.ascontiguousarray(d / norm, dtype=np.float64)
        margin = self._effective_margin(extra_margin_mm)
        if self.boundary_model == "wcte_prism":
            result = _ray_exit_hit_wcte_numba(
                x, d, self.axis_lo, self.axis_hi, float(margin), int(self.prism_n_sides), float(self.prism_apothem_mm),
                self.exclusion_centres_mm, self.exclusion_axes, self.exclusion_slots, float(self.exclusion_radius_mm),
                float(self.exclusion_cap_cut_mm), float(tolerance_mm), bool(not _assume_inside)
            )
            valid, distance, kind_code, piece_code, slot, index, nx, ny, nz = result
            if not valid:
                return None
            kind = "mpmt_dome" if int(kind_code) == 0 else "detector_outer"
            pieces = ("sphere", "cap_plane", "y_max", "y_min", "prism_face")
            piece = pieces[int(piece_code)]
            return BoundarySurfaceHit(
                distance_mm=float(distance), point_mm=np.ascontiguousarray(x + float(distance) * d, dtype=np.float64),
                normal=np.ascontiguousarray([nx, ny, nz], dtype=np.float64), surface_kind=kind, surface_piece=piece,
                slot=None if int(slot) < 0 else int(slot), surface_index=None if int(index) < 0 else int(index)
            )
        raise ValueError("Unsupported water boundary")

    def ray_exit_distance(
        self, point: Sequence[float], direction: Sequence[float], *, extra_margin_mm: float = 0.0,
        tolerance_mm: float = 1.0e-8
    ) -> float:
        """Return the forward distance to the first detector boundary [mm].

        This preserves the historical scalar API.  Invalid inputs return NaN; a valid but unbounded ray returns
        infinity.
        """
        x = np.asarray(point, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        if x.shape != (3, ) or d.shape != (3, ):
            return math.nan
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(d))):
            return math.nan
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return math.nan
        if not self.contains(x, tolerance_mm=tolerance_mm, extra_margin_mm=extra_margin_mm):
            return math.nan
        hit = self.ray_exit_hit(
            x, d / norm, extra_margin_mm=extra_margin_mm, tolerance_mm=tolerance_mm, _assume_inside=True
        )
        return math.inf if hit is None else float(hit.distance_mm)

    def segment_contained(
        self, point: Sequence[float], direction: Sequence[float], length_mm: float, *, extra_margin_mm: float = 0.0,
        tolerance_mm: float = 1.0e-6
    ) -> bool:
        length = float(length_mm)
        if not math.isfinite(length) or length < 0.0:
            return False
        exit_distance = self.ray_exit_distance(
            point, direction, extra_margin_mm=extra_margin_mm, tolerance_mm=tolerance_mm
        )
        return bool(math.isfinite(exit_distance) and length <= exit_distance + float(tolerance_mm))

    def project_step(self, point: Sequence[float], delta: Sequence[float]) -> np.ndarray:
        """Shorten a vertex step to the first detector boundary.

        This keeps finite-difference stencil points physical without clipping each Cartesian component independently,
        which would rotate the intended track-aligned step near a wall.
        """
        x = np.asarray(point, dtype=np.float64)
        dx = np.asarray(delta, dtype=np.float64)
        if x.shape != (3, ) or dx.shape != (3, ):
            raise ValueError("point and delta must be 3-vectors")
        norm = float(np.linalg.norm(dx))
        if norm <= 0.0:
            return np.ascontiguousarray(x, dtype=np.float64)
        distance = self.ray_exit_distance(x, dx / norm)
        if not math.isfinite(distance):
            raise ValueError("cannot project a step from a point outside the detector")
        alpha = min(1.0, max(0.0, distance / norm))
        if alpha < 1.0:
            alpha *= 1.0 - 1.0e-10
        out = x + alpha * dx
        return np.ascontiguousarray(out, dtype=np.float64)
