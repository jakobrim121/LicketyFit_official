"""Species and absorption fits using the common optical and MCS likelihood.

The new joint stopping/source fluctuation law was derived for complete muon tracks. Other species, and abrupt endpoints,
retain the supplied mean-loss hypothesis. They still fit the same physical Fermi–Eyges bending process. No muon-specific
loss density is silently applied to a pion, kaon or proton.
"""

import numpy as np
from ..io.fit_result import convert_seed_range, curved_estimates, seed_range
from ..trajectory.direction import TangentDirectionChart
from ..trajectory.curved_path import PhysicalDomainError
from .curved_evaluator import CurvedEvaluator
from .fit_stage import refine_stage, navigate_and_polish
from .physical_polish import polish_curved_track
from .posterior import PhysicalPosterior
from .search_metric import source_mean_time
from .recovery import restart_straight

def fit(fitter, response, search, *, robust_search):
    """Initialize from measured digits, then refine the requested hypothesis.

    Full-length species tracks reuse the seven-coordinate navigation. In absorption mode an eighth coordinate is the
    abrupt endpoint in mm, with 0 < endpoint <= range. A small straight-track bank separates energy and endpoint before
    the common gradient polish moves all eight coordinates and all 24 standardized bending coefficients together.
    """
    optics = fitter.optics
    raw = fitter._seed(search)
    seed = convert_seed_range(raw, optics.seed_material, optics.material)
    if fitter.interaction_mode == "full_length":

        def refine(start, **options):
            return refine_stage(optics, response, fitter.derivatives, start, time_limits=fitter.time_limits, **options)

        result = navigate_and_polish(refine, seed)
        if robust_search:
            result = restart_straight(result, refine)
        result["global_size"] = 7
    else:
        result = fit_absorption(fitter, response, seed)
    result.update(
        seed_diagnostic=raw, source_model="species_mean_loss",
        score_scope="charge_time_likelihood_plus_gaussian_bend_prior",
        recovery=dict(triggered=False, method="mean_loss_hypothesis_search")
    )
    result["estimates"]["energy_reference"] = "initial_particle_at_fitted_vertex"
    return result

def fit_absorption(fitter, response, seed):
    """Joint endpoint/energy optimization with the shared feasible metric."""
    optics, estimate = fitter.optics, seed["estimates"]
    chart = TangentDirectionChart.from_direction([estimate["c" + a] for a in "xyz"])
    maximum = float(optics.material.visible_range_mm[-1])
    evaluator = CurvedEvaluator(
        optics, response, chart, fitter.derivatives, time_limits=fitter.time_limits, range_limits=(0.0, maximum)
    )

    def model_at(parameters):
        return evaluator.model(parameters[:7], endpoint_mm=parameters[7])

    initial_range = seed_range(estimate, optics.material.energy_to_range_mm)
    initial = np.r_[[estimate[a + "0"] for a in "xyz"], 0.0, 0.0, initial_range, estimate["t0"],
                    min(estimate["length"], initial_range),
                    np.zeros(2 * optics.paths.modes)]
    scalar = PhysicalPosterior(model_at, global_size=8)
    bank = []
    # Local endpoint factors and a detector-independent range grid retain alternatives when the full-length seed
    # confuses brightness with energy.
    ranges = np.unique(
        np.clip(
            np.r_[initial_range * np.array([0.7, 1.0, 1.5, 2.5]), maximum * np.array([0.2, 0.5, 0.9])], 1.0, maximum
        )
    )
    for full_range in ranges:
        for fraction in (0.35, 0.65, 1.0):
            state = initial.copy()
            state[5] = full_range
            state[7] = min(initial[7] * fraction, full_range)
            value = scalar(state)
            if np.isfinite(value) and value < 1e29:
                bank.append((value, state))
    if not bank:
        raise RuntimeError("No physical absorption seed survived the endpoint/range screen")
    _, initial = min(bank, key=lambda item: item[0])
    result = polish_curved_track(
        model_at, initial, global_size=8, max_iterations=12, adaptive_refinement=True,
        timing_mean=lambda model, bends: model.timing_mean(bends), prediction_mean=lambda prediction, active:
        source_mean_time(prediction.arrivals.base_mass, prediction.arrivals.base_time),
        domain_error=PhysicalDomainError, model_error=lambda: evaluator.last_model_build_error
    )
    state = result.state
    path = model_at(state[:8]).prediction(state[8:]).path
    estimates = curved_estimates(
        state[:7], chart, path, optics.material.range_mm_to_energy, optics.material.mass_mev, evaluator.range_limits
    )
    estimates.update(
        absorption_length_mm=float(state[7]), absorption_at_range_boundary=bool(state[5] - state[7] < 1.0),
        track_topology=("internal_exit" if path.get("clipped", False) else "internal_absorption"),
        visible_range_definition="curve arclength to first water exit or abrupt endpoint"
    )
    return dict(
        estimates=estimates, state=state.tolist(), global_size=8, coefficients_mean=state[8:].tolist(),
        seed_direction=chart.anchor.tolist(), posterior_nll=result.posterior_nll,
        initial_posterior_nll=result.initial_posterior_nll, trace=result.trace,
        domain_diagnostics=result.domain_diagnostics, endpoint_seed_count=len(bank),
        optimizer_stopping_criterion_met=result.stopping_criterion_met
    )
