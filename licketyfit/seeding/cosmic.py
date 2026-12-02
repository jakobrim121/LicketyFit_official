"""Causal WCTE line proposals from digit times and calibrated receiver positions."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..trajectory.direction import TangentDirectionChart
from ..trajectory.straight_extent import resolve_boundary_clipped_track

LIGHT_SPEED_MM_NS = 299.792458

@dataclass(frozen=True)
class LineSeed:
    reference_mm: np.ndarray
    direction: np.ndarray
    entry_clock_ns: float
    score: float

def _sphere(count):
    i = np.arange(count) + 0.5
    z = 1 - 2 * i / count
    azimuth = np.pi * (3 - np.sqrt(5)) * i
    radius = np.sqrt(1 - z**2)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))

def _arrival(positions, start, direction, length_mm, refractive_index):
    # Minimize emission time plus photon flight time on the finite line segment.
    displacement = positions - start
    along = displacement @ direction
    radial = np.sqrt(np.maximum(np.einsum("ij,ij->i", displacement, displacement) - along**2, 0))
    emission = np.clip(along - radial / np.sqrt(refractive_index**2 - 1), 0, length_mm)
    distance = np.hypot(radial, along - emission)
    return (emission + refractive_index * distance) / LIGHT_SPEED_MM_NS

def line_seeds(water, receivers, charge, times, *, refractive_index=1.344, direction=None):
    """Rank line proposals with a clock-profiled robust direct-light score."""
    good = np.flatnonzero((charge > 0) & np.isfinite(times))
    if len(good) < 8:
        return []
    early = good[np.argsort(times[good], kind="stable")[:96]]
    bright = good[np.argsort(-charge[good], kind="stable")[:224]]
    take = np.unique(np.r_[early, bright])
    positions, observed, pe = receivers[take], times[take], charge[take]
    weights = np.clip(np.sqrt(pe), 0.35, 4.0)
    sigma = 0.45 + 1.2 / np.sqrt(np.maximum(pe, 1e-6))
    keep_count = max(8, int(0.78 * len(take)))
    center = water.reference_center
    centroids = [
        np.average(receivers[indices], axis=0, weights=np.sqrt(charge[indices])) for indices in (early[:32], bright)
    ]
    span = 0.19 * np.min(water.axis_hi - water.axis_lo)

    def score(point, axis):
        chord = resolve_boundary_clipped_track(water, point, axis)
        if chord is None:
            return None
        delay = _arrival(positions, chord.entry, axis, chord.visible_length_mm, refractive_index)
        residual = observed - delay
        order = np.argsort(residual)
        cumulative = np.cumsum(weights[order])
        clock = residual[order[np.searchsorted(cumulative, 0.5 * cumulative[-1])]]
        z = np.abs(residual - clock) / sigma
        loss = np.where(z < 2.5, 0.5 * z**2, 2.5 * (z - 1.25))
        keep = np.argpartition(loss, keep_count - 1)[:keep_count]
        return LineSeed(point, axis, float(clock), float(np.average(loss[keep], weights=weights[keep])))

    grid = _sphere(96) if direction is None else [direction]
    candidates = []
    for axis in grid:
        chart = TangentDirectionChart.from_direction(axis)
        transverse = [p - center - (p - center) @ axis * axis for p in centroids]
        offsets = [
            np.zeros(3), *(0.55 * x for x in transverse), *(0.9 * x for x in transverse), span * chart.e1,
            -span * chart.e1, span * chart.e2, -span * chart.e2
        ]
        seeds = [score(center + 0.998 * (water.project_step(center, dx) - center), axis) for dx in offsets]
        fits = [seed for seed in seeds if seed is not None]
        if fits:
            candidates.append(min(fits, key=lambda seed: seed.score))

    refined = []
    for seed in sorted(candidates, key=lambda item: item.score)[:6]:
        chart = TangentDirectionChart.from_direction(seed.direction)
        best = seed

        def objective(values):
            nonlocal best
            point = seed.reference_mm + 120 * (values[0] * chart.e1 + values[1] * chart.e2)
            axis = chart.direction(*(0.12 * values[2:])) if direction is None else chart.anchor
            result = score(point, axis)
            if result is None:
                return 1e6
            if result.score < best.score:
                best = result
            return result.score

        minimize(
            objective, np.zeros(4 if direction is None else 2), method="Powell", options={
                "maxfev": 180,
                "xtol": 0.04,
                "ftol": 0.002
            }
        )
        refined.append(best)
    return sorted(refined, key=lambda item: item.score)
