"""Joint range/vertex proposals around the observed point-timing solution.

A charge-shape energy screen at the detector center can choose a long track for light emitted near a wall. Move the
vertex with range instead: the timed point anchors the emitting track, while measured charge and time rank each
proposal. No total-yield information is added in event-normalized mode.
"""

import numpy as np
from ..trajectory.direction import TangentDirectionChart
from .physical_refinement import causal_time

ENERGIES_MEV = (80.0, 120.0, 180.0, 260.0, 380.0, 550.0, 800.0)
FRACTIONS = (0.5, 0.75, 1.0, 1.25)

def candidates(search, charge, times, point):
    from .analytic import Candidate

    anchor = np.asarray(point["safe_reference_mm"])
    mean, weak = np.asarray(point["mean_direction"]), np.asarray(point["weak_axis"])
    directions = []
    for direction in (mean, weak, -mean, -weak):
        if not any(direction @ old > 0.999 for old in directions):
            directions.append(direction)
    charts = [TangentDirectionChart.from_direction(d) for d in directions]
    charge_laws = [search.objective(c, charge_only=True) for c in charts]
    timed_laws = [search.objective(c, charge_only=False) for c in charts]
    ranked = []
    for energy in ENERGIES_MEV:
        length = float(search.material.energy_to_range_mm(energy))
        proposals = []
        for j, direction in enumerate(directions):
            for fraction in FRACTIONS:
                vertex = anchor - fraction * length * direction
                if not search.detector.contains(vertex):
                    continue
                values = dict(zip(("x0", "y0", "z0"), map(float, vertex)))
                values.update(dir_u=0.0, dir_v=0.0, length=length, t0=0.0)
                value = float(charge_laws[j](values))
                if np.isfinite(value):
                    proposals.append((value, j, values))
        # Keep representation from each range before using timing. A broad charge-shape minimum must not erase the
        # short-track alternatives.
        for _, j, values in sorted(proposals, key=lambda p: p[0])[:2]:
            causal = causal_time(search, charge, times, values, charts[j])
            if causal is None:
                continue
            values = dict(values, t0=float(np.clip(causal.t0_ns, *search.time_limits)))
            value = float(timed_laws[j](values))
            if np.isfinite(value):
                ranked.append(Candidate(value, values, charts[j], "point_energy_grid"))
    ranked.sort(key=lambda c: c.score)
    return ranked
