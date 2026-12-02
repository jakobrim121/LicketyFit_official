"""A robust event-time starting point from finite straight-track geometry.

This inexpensive navigation score uses beta=1 by default and a single index of refraction. It is only a seed heuristic.
The fit itself uses the full optical prediction and PMT likelihood, including slowing and scattered light.
"""

from dataclasses import dataclass
import math
import numpy as np
from ..trajectory.direction import normalize_direction

@dataclass(frozen=True)
class CausalTimingScore:
    score: float
    t0_ns: float
    n_hits: int
    n_inliers: int
    segment_start_mm: np.ndarray
    direction: np.ndarray
    segment_length_mm: float

def earliest_arrival(
    positions, start, direction, length, *, refractive_index=1.344, beta=1.0, light_speed_mm_per_ns=299.792458
):
    """Minimum particle-flight plus photon-flight time, before event t0.

    The unconstrained emission coordinate lies on the Cherenkov cone. Clamp it to the finite segment, so the start or
    end can be the earliest source.
    """
    positions = np.asarray(positions, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    direction = normalize_direction(direction)
    length, index, beta, speed = map(float, (length, refractive_index, beta, light_speed_mm_per_ns))
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("PMT positions must have shape (N,3)")
    if start.shape != (3, ) or not np.all(np.isfinite(start)):
        raise ValueError("Track start must be a finite three-vector")
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Track length must be finite and positive")
    if not (math.isfinite(index) and math.isfinite(beta) and index > 0 and beta > 0):
        raise ValueError("Refractive index and beta must be finite and positive")
    cone_factor_squared = index * index * beta * beta - 1.0
    if cone_factor_squared <= 0:
        raise ValueError("Track is below Cherenkov threshold")
    displacement = positions - start[None, :]
    longitudinal = displacement @ direction
    radial_squared = np.maximum(np.einsum("ij,ij->i", displacement, displacement) - longitudinal * longitudinal, 0.0)
    emission_s = np.clip(longitudinal - np.sqrt(radial_squared) / math.sqrt(cone_factor_squared), 0.0, length)
    photon_vector = displacement - emission_s[:, None] * direction[None, :]
    photon_distance = np.sqrt(np.einsum("ij,ij->i", photon_vector, photon_vector))
    return np.ascontiguousarray(emission_s / (beta * speed) + index * photon_distance / speed, dtype=np.float64)

def weighted_median(values, weights):
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return math.nan
    values, weights = values[valid], weights[valid]
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    return float(values[int(np.searchsorted(cumulative, 0.5 * cumulative[-1], side="left"))])

def robust_causal_timing_score(
    positions, charge, times, start, direction, length, *, refractive_index=1.344, beta=1.0, huber_transition_sigma=2.5,
    trim_fraction=0.22, base_sigma_ns=0.45, charge_sigma_ns=1.20, max_weight=4.0, minimum_hits=8
):
    """Return a trimmed Huber score and weighted-median estimate of t0.

    Bounded square-root charge weights prevent a bright PMT from dominating navigation. Trimming limits contamination by
    late scattered/reflected light. Neither operation is applied to the final charge/time likelihood.
    """
    positions = np.asarray(positions, dtype=np.float64)
    charge, times = np.asarray(charge, dtype=np.float64), np.asarray(times, dtype=np.float64)
    if positions.shape != (charge.size, 3) or times.shape != charge.shape:
        raise ValueError("PMT positions, charge and times must be aligned")
    valid = (np.isfinite(charge) & (charge > 0.0) & np.isfinite(times) & np.all(np.isfinite(positions), axis=1))
    if int(np.count_nonzero(valid)) < int(minimum_hits):
        return None
    selected_charge = charge[valid]
    try:
        predicted = earliest_arrival(
            positions[valid], start, direction, length, refractive_index=float(refractive_index), beta=float(beta)
        )
    except (ValueError, FloatingPointError):
        return None
    residual = times[valid] - predicted
    weights = np.clip(np.sqrt(np.maximum(selected_charge, 1e-12)), 0.35, float(max_weight))
    t0 = weighted_median(residual, weights)
    if not math.isfinite(t0):
        return None
    sigma = float(base_sigma_ns) + float(charge_sigma_ns) / np.sqrt(np.maximum(selected_charge, 1e-6))
    standardized = (residual - t0) / sigma
    absolute = np.abs(standardized)
    transition = max(float(huber_transition_sigma), 1e-6)
    loss = np.where(
        absolute <= transition, 0.5 * standardized * standardized, transition * (absolute - 0.5 * transition)
    )
    count = int(loss.size)
    retained = max(int(minimum_hits), int(math.ceil((1.0 - float(trim_fraction)) * count)))
    retained = min(max(1, retained), count)
    order = np.argsort(loss, kind="mergesort")[:retained]
    denominator = float(np.sum(weights[order]))
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    score = float(np.sum(weights[order] * loss[order]) / denominator)
    if not math.isfinite(score):
        return None
    return CausalTimingScore(
        score, float(t0), count, int(retained), np.ascontiguousarray(start, dtype=np.float64),
        np.ascontiguousarray(normalize_direction(direction), dtype=np.float64), float(length)
    )
