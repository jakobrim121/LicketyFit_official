"""Initial WCTE poses for the selectable track model."""

from itertools import product
import numpy as np

from .point_source import fit_point_multilateration

def poses(layout, response, *, beam, timing):
    """Return starts, directions, and clocks without restricting the final fit."""
    water = layout.water
    if beam:
        # The beam pipe enters WCTE from negative z. These are water-side proposals.
        for depth, offset in product((40.0, 140.0, 330.0), ((0, 0), (80, 0), (-80, 0), (0, 80), (0, -80))):
            yield np.array([*offset, -1350.0 + depth]), np.array([0.0, 0.0, 1.0]), 0.0
        return

    centre = water.reference_center
    if timing:
        try:
            point = fit_point_multilateration(water, layout.position_mm, response.charge, response.times)
        except (ValueError, RuntimeError):
            pass
        else:
            for direction in (point.mean_direction, point.weak_axis, -point.weak_axis):
                yield point.safe_reference_mm, direction, point.emission_time_ns
    half_span = 0.32 * (water.axis_hi - water.axis_lo)
    for offset in product((-1.0, 0.0, 1.0), repeat=3):
        vertex = centre + half_span * np.array(offset)
        rays = layout.position_mm - vertex
        direction = response.charge @ (rays / np.maximum(np.linalg.norm(rays, axis=1)[:, None], 1e-9))
        if np.linalg.norm(direction) > 1e-9:
            yield vertex, direction, 0.0
    yield centre, np.array([0.0, 0.0, 1.0]), 0.0
