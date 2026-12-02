"""Damped physical-gradient polishing and bounded recovery refinement.

The full NLL gradient supplies the direction; the positive Fisher metric supplies its scale. A trial is accepted only if
the full posterior improves by more than 1e-6. Unlike the block search, each line search accepts the first improving
length. That distinction is part of the supplied fitter's behavior.
"""

from licketyfit import NATIVE_INITIALIZER

import time
import numpy as np
from .curved_search import SearchResult
from .posterior import (PhysicalPosterior, checked_state, checked_initial_value, parameter_scales)
from .search_metric import initial_metric

def polish_curved_track(
    model_at, initial_state, *, timing_mean, prediction_mean, domain_error, charge_mode="absolute", model_error=None,
    max_iterations=12, adaptive_refinement=True, global_size=7, fixed_coordinates=()
):
    """Refine the initializer, polish a block search, or extend recovery.

    The controller chooses four initializer updates for IWCD, two polish updates after WCTE navigation, or the larger
    recovery budget below.

    With the default twelve-iteration recovery budget, allow eight extra iterations only when the last three improved
    the posterior by over six. Save the pre-extension bend/time values so this extra descent cannot silently change
    whether another seed is considered for recovery.
    """
    if ((max_iterations < 1) if NATIVE_INITIALIZER else (max_iterations < 0)):
        if NATIVE_INITIALIZER:
            raise ValueError("At least one polish iteration is required")
        else:
            raise ValueError("The polish iteration budget must be nonnegative")
    state = checked_state(initial_state, charge_mode, global_size)
    steps = parameter_scales(len(state) - global_size, global_size)
    if not NATIVE_INITIALIZER:
        free = (np.setdiff1d(np.arange(len(state)), fixed_coordinates) if fixed_coordinates else None)
        active_globals = [i for i in range(global_size) if i not in fixed_coordinates]
    scalar = PhysicalPosterior(model_at, global_size)
    current = checked_initial_value(scalar, state, model_error)
    initial, damping, done = current, 0.03, False
    extra_budget = 8 if adaptive_refinement and max_iterations == 12 else 0
    extension = dict(
        enabled=bool(extra_budget), triggered=False, extra_budget=extra_budget, progress_window=3,
        minimum_recent_improvement=6.0
    )
    trace = []
    for iteration in range(max_iterations + extra_budget):
        if iteration == max_iterations:
            recent = sum(item["improvement"] for item in trace[-3:])
            extension["recent_improvement"] = float(recent)
            if recent <= 6.0:
                break
            extension.update(
                triggered=True, pre_extension_bend_norm_squared=float(state[global_size:] @ state[global_size:]),
                pre_extension_t0_ns=float(state[6])
            )
        started = time.monotonic()
        metric, gradient = ((
            initial_metric(
                model_at, scalar, state, steps, current, timing_mean=timing_mean, prediction_mean=prediction_mean,
                domain_error=domain_error, charge_mode=charge_mode, diagnostics=scalar.diagnostics, full_gradient=True,
                iteration=iteration, global_size=global_size
            )
        ) if NATIVE_INITIALIZER else (
            initial_metric(
                model_at, scalar, state, steps, current, timing_mean=timing_mean, prediction_mean=prediction_mean,
                domain_error=domain_error, charge_mode=charge_mode, diagnostics=scalar.diagnostics, full_gradient=True,
                iteration=iteration, global_size=global_size,
                global_coordinates=active_globals if free is not None else None
            )
        ))
        accepted, before = False, current
        for attempt in range(5):
            regularized = metric + np.diag(np.maximum(np.diag(metric), 1.0) * damping)
            if NATIVE_INITIALIZER:
                direction = -np.linalg.solve(regularized, gradient)
            else:
                if free is None:
                    direction = -np.linalg.solve(regularized, gradient)
                else:
                    direction = np.zeros(len(state))
                    direction[free] = -np.linalg.solve(regularized[np.ix_(free, free)], gradient[free])
            direction *= min(1.0, 3.0 / max(np.linalg.norm(direction), 1e-10))
            for fraction in (1.0, 0.5, 0.25, 0.125):
                proposal = state + fraction * steps * direction
                value = scalar(proposal)
                if value < current - 1e-6:
                    state, current, accepted = proposal, value, True
                    damping = max(damping * 0.5, 1e-5)
                    break
            if accepted:
                break
            damping *= 10.0
        trace.append(
            dict(
                iteration=iteration, nll=current, improvement=before - current, gradient_max=float(max(abs(gradient))),
                accepted=accepted, lm=damping, wall_s=time.monotonic() - started
            )
        )
        if not accepted or (before - current < 1e-3 and np.max(abs(gradient)) < 0.1):
            done = bool(max(abs(gradient)) < 0.1)
            break
    if not np.isfinite(current) or current >= 1e29:
        raise RuntimeError("No finite curved muon hypothesis")
    return SearchResult(state, current, initial, trace, scalar.diagnostics, scalar.calls, done, extension)
