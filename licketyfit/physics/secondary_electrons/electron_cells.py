"""Keep the electron-light emission cells inside the visible water path."""

from licketyfit import NATIVE_INITIALIZER

from dataclasses import dataclass
import numpy as np
from ...trajectory.path_interpolation import sample_positions

@dataclass(frozen=True)
class EmissionCells:
    """Electron-production quadrature along the muon path.

    Centres are in mm; widths are in cm because the electron-yield integral uses stopping power per centimetre. The
    geometrical half-width is thus ``5 * width_cm`` in mm. Rows remain fixed in number during a fit so timing sources
    retain a stable identity through nearby parameter variations.
    """

    centre_mm: np.ndarray
    width_cm: np.ndarray
    energy_mev: np.ndarray
    valid: bool = True

    def arrays(self):
        return self.centre_mm, self.width_cm, self.energy_mev, self.valid

def make_cells(cherenkov_length_mm, energy_at_distance, *, tail_length_mm=120.0, primary_cells=4):
    """Four above-threshold midpoint cells and a 20 mm subthreshold tail grid.

    Tail energy decreases linearly from the energy at the threshold endpoint. This is the supplied electron-production
    quadrature approximation. Water clipping is a separate operation so energy and cell identity stay explicit. A seed
    that uses an abrupt endpoint requests ``tail_length_mm=0``.
    """
    length = max(float(cherenkov_length_mm), 0.0)
    tail = max(float(tail_length_mm), 0.0)
    edges = (
        np.linspace(0.0, length,
                    ((5) if NATIVE_INITIALIZER else
                     (int(primary_cells) + 1)), dtype=np.float64) if length > 0.0 else np.array([0.0], dtype=np.float64)
    )
    if tail > 0.0:
        count = max(3, int(np.ceil(tail / 20.0)))
        edges = np.concatenate((edges, length + np.linspace(0.0, tail, count + 1)[1:]))
    centres = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges) / 10.0
    energy = np.zeros_like(centres, dtype=np.float64)
    primary = centres <= length
    if np.any(primary):
        energy[primary] = energy_at_distance(centres[primary])
    if np.any(~primary):
        threshold_energy = energy_at_distance(np.array([length], dtype=np.float64))[0]
        fraction = np.clip((centres[~primary] - length) / max(tail, 1e-12), 0.0, 1.0)
        energy[~primary] = threshold_energy * (1.0 - fraction)
    energy = np.maximum(energy, 0.0)
    keep = np.isfinite(energy) & (energy > 0.0) & np.isfinite(widths) & (widths > 0.0)
    arrays = [np.ascontiguousarray(a[keep], dtype=np.float64) for a in (centres, widths, energy)]
    return EmissionCells(*arrays, bool(np.any(keep)))

def constrain_cells(cells, path, boundary, energy_at_distance):
    """Restrict source support while retaining the supplied quadrature rule.

    A muon that exits water redistributes the same number of cells uniformly over its visible prefix. A contained muon
    keeps the threshold/tail grid; only cells whose extrapolated subthreshold tail leaves water are shortened. The
    contained-tail branch retains the original cell energy samples, as in the supplied model. This is one of its
    quadrature approximations.
    """
    if not cells.valid:
        return cells
    centres = np.asarray(cells.centre_mm, dtype=float)
    widths = np.asarray(cells.width_cm, dtype=float)
    if path.get("clipped", False):
        edges = np.linspace(0.0, float(path["s"][-1]), len(centres) + 1)
        centres = (edges[1:] + edges[:-1]) / 2
        widths = np.diff(edges) / 10.0
        energy = energy_at_distance(centres)
        return EmissionCells(
            np.ascontiguousarray(centres), np.ascontiguousarray(widths), np.ascontiguousarray(energy), True
        )

    last_position = np.asarray(path["position"][-1])
    last_tangent = np.asarray(path["tangent"][-1])
    last_distance = float(path["s"][-1])
    lower, upper = centres - 5 * widths, centres + 5 * widths
    start, end = sample_positions(path, lower), sample_positions(path, upper)
    for distance, position in ((lower, start), (upper, end)):
        tail = distance > last_distance
        position[tail] = (last_position + (distance[tail] - last_distance)[:, None] * last_tangent)
    start_clearance = boundary.signed_distances(start)
    end_clearance = boundary.signed_distances(end)
    fraction = np.ones(len(centres))
    starts_outside = np.any(start_clearance < -1e-8, axis=1)
    fraction[starts_outside] = 0.0
    if boundary.uses_only_planes:
        crossing = (end_clearance < 0.0) & (start_clearance >= 0.0)
        ratios = np.ones_like(start_clearance)
        np.divide(start_clearance, start_clearance - end_clearance, out=ratios, where=crossing)
        fraction = np.minimum(fraction, ratios.min(axis=1))
    else:
        # Dome exclusions are not convex water boundaries: two in-water endpoints can bracket an excluded segment. Use
        # the exact first exit.
        for cell in np.flatnonzero(~starts_outside):
            crossing = boundary.first_crossing(np.stack((start[cell], end[cell])))
            if crossing is not None:
                fraction[cell] = crossing[1]
    if np.all(fraction == 1.0):
        # Returning the unchanged arrays matters: rebuilding them can create rounding differences that falsely trigger a
        # moving-boundary stencil.
        return cells
    upper = lower + (upper - lower) * np.clip(fraction, 0.0, 1.0)
    return EmissionCells(
        np.ascontiguousarray((lower + upper) / 2), np.ascontiguousarray((upper - lower) / 10),
        np.asarray(cells.energy_mev), cells.valid
    )

def requires_boundary_difference(path, original_cells=None, visible_cells=None):
    """Use complete physical differences when support can move with the path."""
    if (path.get("clipped", False) or path.get("minimum_boundary_distance_mm", np.inf) < 2.0):
        return True
    if original_cells is not None and visible_cells is not None:
        return any(not np.array_equal(a, b) for a, b in zip(original_cells.arrays()[:3], visible_cells.arrays()[:3]))
    return False
