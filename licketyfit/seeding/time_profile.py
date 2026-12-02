"""Profile the event clock while reusing one optical prediction.

A sparse global scan prevents a local timing seed from restricting the search. A denser scan around the earliest modeled
photons and two bracket refinements then locate the minimum. Every candidate uses the seed likelihood itself.
"""

from dataclasses import dataclass
import math
import time
import numpy as np

@dataclass(frozen=True)
class TimeProfile:
    values: dict
    fval: float
    error_ns: float
    nll_evaluations: int
    optical_evaluations: int
    sampled_points: tuple
    wall_s: float

def weighted_median(values, weights):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 0.0:
        return None
    index = int(np.searchsorted(cumulative, 0.5 * total, side="left"))
    return float(values[min(index, values.size - 1)])

def prediction_time_seed(prediction, charge, times, limits):
    """Charge-robust clock estimate from each PMT's earliest supported node."""
    valid = (prediction.base_mass > 0.0) & np.isfinite(prediction.base_time)
    earliest = np.min(np.where(valid, prediction.base_time, np.inf), axis=0)
    # The supplied accelerated seed takes its clock anchor from these base sources only: its PMT-major reflection arrays
    # did not enter the older patch-major navigation helper. Keep that starting-point convention explicit. Reflected
    # photons still enter every timing likelihood value.
    selected_charge, selected_time = charge[prediction.active], times[prediction.active]
    mask = ((selected_charge > 0.0)
            & np.isfinite(selected_charge)
            & np.isfinite(selected_time)
            & np.isfinite(earliest)
            & (np.abs(earliest) < 1e6))
    if not np.any(mask):
        return None
    estimate = weighted_median(selected_time[mask] - earliest[mask], np.sqrt(np.maximum(selected_charge[mask], 1e-12)))
    return None if estimate is None else float(np.clip(estimate, *limits))

def profile_time(
    objective, values, *, limits, coarse_step_ns=0.25, refine_levels=2, refine_factor=5.0, max_global_points=9,
    seed_half_width_ns=2.0, use_prediction_seed=True
):
    begin = time.perf_counter()
    lower, upper = map(float, limits)
    step, factor = float(coarse_step_ns), float(refine_factor)
    if not (
        math.isfinite(lower) and math.isfinite(upper) and upper >= lower and math.isfinite(step) and step > 0.0
        and math.isfinite(factor) and factor > 1.0
    ):
        raise ValueError("Invalid time-profile bounds or step sizes")
    global_points = max(0, int(max_global_points))
    half_width = max(0.0, float(seed_half_width_ns))
    initial_calls, initial_optical = (objective.evaluations, objective.optical_evaluations)
    base, samples = {key: float(value) for key, value in values.items()}, {}

    def evaluate(clock):
        clock = float(np.clip(clock, lower, upper))
        key = round(clock, 12)
        if key not in samples:
            samples[key] = float(objective(dict(base, t0=clock)))
        return samples[key]

    def evaluate_many(points):
        requested, keys = [], []
        for point in points:
            clock = float(np.clip(float(point), lower, upper))
            key = round(clock, 12)
            if key not in samples and key not in keys:
                requested.append(clock)
                keys.append(key)
        if requested:
            scores = objective.evaluate_t0_many(base, requested)
            for key, score in zip(keys, scores, strict=True):
                samples[key] = float(score)

    evaluate(float(np.clip(base.get("t0", 0.0), lower, upper)))
    timing_seed = (objective.timing_seed(base, limits) if use_prediction_seed and upper > lower else None)
    if upper > lower:
        count = int(math.ceil((upper - lower) / step)) + 1
        if global_points > 0:
            if count <= global_points:
                evaluate_many(np.linspace(lower, upper, count))
            elif global_points == 1:
                evaluate(0.5 * (lower + upper))
            else:
                evaluate_many(np.linspace(lower, upper, global_points))
        if timing_seed is not None:
            local_lower, local_upper = max(lower, timing_seed - half_width), min(upper, timing_seed + half_width)
            if local_upper > local_lower:
                count = max(1, int(math.ceil((local_upper - local_lower) / step)))
                evaluate_many(np.linspace(local_lower, local_upper, count + 1))
            else:
                evaluate(timing_seed)
        for _ in range(max(0, int(refine_levels))):
            finite = sorted((float(clock), float(score)) for clock, score in samples.items() if math.isfinite(score))
            if not finite:
                break
            best = min(range(len(finite)), key=lambda index: finite[index][1])
            clock = finite[best][0]
            gap_left = finite[1][0] - clock if len(finite) > 1 else step
            gap_right = clock - finite[-2][0] if len(finite) > 1 else step
            bracket_lower = (finite[best - 1][0] if best > 0 else max(lower, clock - max(gap_left, step)))
            bracket_upper = (
                finite[best + 1][0] if best + 1 < len(finite) else min(upper, clock + max(gap_right, step))
            )
            if bracket_upper <= bracket_lower + 1e-15:
                break
            evaluate_many(np.linspace(bracket_lower, bracket_upper, max(4, int(math.ceil(2.0 * factor))) + 1))

    finite = [(clock, score) for clock, score in samples.items() if math.isfinite(score)]
    if not finite:
        raise RuntimeError("Every event-time profile point has a nonfinite likelihood")
    best_clock, best_score = min(finite, key=lambda row: row[1])
    left = max((row for row in finite if row[0] < best_clock), default=None, key=lambda row: row[0])
    right = min((row for row in finite if row[0] > best_clock), default=None, key=lambda row: row[0])
    error = math.nan
    if left is not None and right is not None:
        hl, hr = best_clock - left[0], right[0] - best_clock
        if hl > 0.0 and hr > 0.0:
            curvature = 2.0 * (left[1] / (hl * (hl + hr)) - best_score / (hl * hr) + right[1] / (hr * (hl + hr)))
            if math.isfinite(curvature) and curvature > 0.0:
                error = 1.0 / math.sqrt(curvature)
    return TimeProfile(
        dict(base, t0=float(best_clock)), float(best_score), float(error), objective.evaluations - initial_calls,
        objective.optical_evaluations - initial_optical,
        tuple(sorted((float(clock), float(score)) for clock, score in samples.items())),
        time.perf_counter() - begin
    )
