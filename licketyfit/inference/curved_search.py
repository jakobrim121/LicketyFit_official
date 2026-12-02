"""Bounded search over pose, range, clock and standardized scattering bends.

The optical evaluator is passed in explicitly. It owns detector-specific geometry and response. This module sees
predictions and likelihoods only; neither detector identity nor simulation truth can alter the search.
"""

from dataclasses import dataclass
import numpy as np
from .finite_difference import feasible_difference
from .search_metric import initial_metric, refresh_metric
from .schur_search import refreshed_search
from .posterior import (PhysicalPosterior, checked_state, checked_initial_value, parameter_scales)

@dataclass
class SearchResult:
    state: np.ndarray
    posterior_nll: float
    initial_posterior_nll: float
    trace: list
    domain_diagnostics: dict
    scalar_calls: int
    stopping_criterion_met: bool = False
    extension: dict | None = None

def clock_bend_gradient(model, state):
    """Differentiate t0 numerically and the bends through the optical response."""
    response = model.charge_time_response_and_gradient(state[7:], t0=state[6], evaluate_centre_nll=False)
    prior = 0.5 * float(state[7:] @ state[7:])
    centre = float(model.data_nll(state[7:], t0=state[6]) + prior)

    def shifted_clock(delta):
        value = float(model.data_nll(state[7:], t0=state[6] + delta) + prior)
        return np.array([value]) if np.isfinite(value) and value < 1e29 else None

    derivative, stencil = feasible_difference(shifted_clock, np.array([centre]), 0.00025)
    gradient = np.r_[derivative[0], np.asarray(response[3]) + state[7:]]
    if not np.all(np.isfinite(gradient)):
        raise ValueError("Nonfinite clock/curvature gradient")
    return gradient, dict(clock_stencil=stencil, latent_virtual_likelihood_passes=16, latent_step=1e-5)

def search_curved_track(
    model_at, initial_state, *, timing_mean, prediction_mean, domain_error, nuisance_gradient, charge_mode="absolute",
    model_error=None, pose_budget=30
):
    """Refine a physically valid seed with the supplied bounded search schedule.

    A finite accepted estimate is not a stationarity certificate. The returned trace records the budgets, accepted
    improvements and boundary stencils. ``model_at`` returns None for a hypothesis outside its physical domain.
    """
    state = checked_state(initial_state, charge_mode)
    steps = parameter_scales(len(state) - 7)
    scalar = PhysicalPosterior(model_at)
    current = checked_initial_value(scalar, state, model_error)
    initial = current
    metric_options = dict(
        timing_mean=timing_mean, prediction_mean=prediction_mean, domain_error=domain_error, charge_mode=charge_mode
    )
    metric = initial_metric(model_at, scalar, state, steps, current, diagnostics=scalar.diagnostics, **metric_options)
    trace = []
    state, current = refreshed_search(
        state, scalar, steps, metric, current, trace,
        lambda proposal: nuisance_gradient(model_at(proposal[:7]), proposal),
        lambda proposal, value: refresh_metric(model_at, scalar, proposal, steps, value, **metric_options),
        pose_budget=pose_budget
    )
    if not np.isfinite(current) or current >= 1e29:
        raise RuntimeError("No finite curved muon hypothesis")
    return SearchResult(state, current, initial, trace, scalar.diagnostics, scalar.calls)
