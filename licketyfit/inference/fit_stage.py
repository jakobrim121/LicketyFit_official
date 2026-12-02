"""Run one curved search stage and report its physical result.

The same likelihood serves initial navigation, final polish and recovery. Recovery can reset the bend coefficients to
revisit the search from a straight trajectory; it does not alter the wavelength-resolved light law.
"""

from licketyfit import NATIVE_INITIALIZER

import time
import numpy as np
from ..trajectory.direction import TangentDirectionChart
from ..trajectory.curved_path import PhysicalDomainError
from ..io.fit_result import seed_range, curved_estimates
from .curved_evaluator import CurvedEvaluator
from .curved_search import search_curved_track
from .physical_polish import polish_curved_track
from .search_metric import source_mean_time

# This inherited audit threshold belongs to the original two-block search. The refreshed main search records its actual,
# smaller budgets in its trace.
NATIVE_BUDGET = 136

def refine_stage(
    optics, response, derivative_backend, seed, *, polish=False, max_iterations=12, adaptive_refinement=True,
    time_limits=(-10.0, 15.0), direction_anchor=None, fixed_pose=False, initializer_readout="selected"
):
    begin = time.monotonic()
    if not NATIVE_INITIALIZER:
        if initializer_readout != "selected":
            if not ((optics.profile.name == "WCTE" and fixed_pose) or
                    (optics.profile.name == "IWCD" and initializer_readout == "integer")):
                raise ValueError("Auxiliary readout is restricted to WCTE bend initialization")
            from ..readout.event_response import EventResponse
            from ..io.hits import PromptSelection

            charge, times = response.charge.copy(), response.times.copy()
            bounds = (response.prompt_lower, response.prompt_upper)
            workspace = response.charge_workspace
            if initializer_readout == "prompt":
                upper = min(PromptSelection().bounds(times[np.isfinite(times)])[1], bounds[1])
                keep = np.isfinite(times) & (times > bounds[0]) & (times < upper)
                charge[~keep], times[~keep] = 0.0, np.nan
                bounds, workspace = (bounds[0], upper), None
            elif initializer_readout != "integer":
                raise ValueError("Unknown auxiliary readout")
            # This response chooses only a bend/clock starting point. The final controller still receives every digit
            # and the complete selected law.
            response = EventResponse(
                charge, times, bounds, response.settings, optics.compiler, charge_workspace=workspace
            )
    estimate = seed["estimates"]
    chart = TangentDirectionChart.from_direction([estimate["c" + axis]
                                                  for axis in "xyz"] if direction_anchor is None else direction_anchor)
    direction = chart.coordinates([estimate["c" + a] for a in "xyz"])
    if direction is None:
        raise ValueError("Auxiliary seed lies outside the incumbent direction chart")
    track = np.array([
        *[estimate[axis + "0"] for axis in "xyz"], *(np.zeros(2) if direction_anchor is None else direction),
        seed_range(estimate, optics.material.energy_to_range_mm), estimate["t0"]
    ])
    modes = 2 * optics.paths.modes
    bends = np.asarray(seed.get("coefficients_mean", np.zeros(modes)), dtype=np.float64)
    if bends.shape != (modes, ) or np.any(~np.isfinite(bends)):
        raise ValueError("Seed bends must be finite and match the path mode count")
    evaluator = CurvedEvaluator(
        optics, response, chart, derivative_backend, range_limits=(0.0, float(optics.material.visible_range_mm[-1])),
        time_limits=time_limits
    )
    algorithm = polish_curved_track if polish else search_curved_track
    options = (
        dict(max_iterations=max_iterations, adaptive_refinement=adaptive_refinement) if polish else dict(
            nuisance_gradient=lambda model, state: model.nuisance_gradient(state),
            pose_budget=20 if optics.compiler.fused_arithmetic else 30
        )
    )
    if not NATIVE_INITIALIZER:
        # A bend-only warm-up reuses one reference model. The clock still varies in the posterior, while vertex,
        # direction and range keep the seed values.
        def fixed_model(parameters):
            pose = track.copy()
            pose[6] = parameters[6]
            return evaluator.model(pose)

        model_at = fixed_model if fixed_pose else evaluator.model
        if fixed_pose:
            if not polish:
                raise ValueError("Fixed-pose initialization requires physical polishing")
            options["fixed_coordinates"] = tuple(range(6))
    result = algorithm((evaluator.model if NATIVE_INITIALIZER else model_at), np.r_[track, bends],
                       timing_mean=lambda model, coefficients: model.timing_mean(coefficients),
                       prediction_mean=lambda prediction, active:
                       source_mean_time(prediction.arrivals.base_mass, prediction.arrivals.base_time),
                       domain_error=PhysicalDomainError, model_error=lambda: evaluator.last_model_build_error,
                       **options)
    state, posterior = result.state, result.posterior_nll
    if not NATIVE_INITIALIZER:
        if fixed_pose and not np.array_equal(state[:6], track[:6]):
            raise ValueError("Bend-only initialization changed its fixed pose")
    model = evaluator.model(state[:7])
    path = model.prediction(state[7:]).path
    estimates = curved_estimates(
        state[:7], chart, path, optics.material.range_mm_to_energy, optics.material.mass_mev, evaluator.range_limits
    )
    elapsed = time.monotonic() - begin
    seed_seconds = float(seed.get("wall_s", 0.0))
    if NATIVE_INITIALIZER:
        return dict(
            estimates=estimates, state=state.tolist(), seed_direction=chart.anchor.tolist(),
            coefficients_mean=state[7:].tolist(), statistics=dict(
                model="resolved_curved_track", fit_accepted=True, minimum_valid=False,
                full_stationarity_certified=False, optimizer_stopping_criterion_met=result.stopping_criterion_met,
                fval=posterior - 0.5 * float(state[7:] @ state[7:]), posterior_nll=posterior,
                reason="bounded curved estimate; full stationarity not certified"
            ), initial_posterior_nll=result.initial_posterior_nll, posterior_nll=posterior, refinement_wall_s=elapsed,
            wall_s=elapsed + seed_seconds, seed_wall_s=seed_seconds, trace=result.trace, modes=modes,
            grid=optics.paths.grid, max_iterations=max_iterations, refinement_extension=result.extension or dict(
                enabled=False, triggered=False, extra_budget=0, progress_window=3, minimum_recent_improvement=6.0,
                optimizer="Schur-block BOBYQA", maximum_objective_evaluations=NATIVE_BUDGET
            ), charge_mode="absolute", calibration_scale=optics.profile.refined_light_scale, truth_used_for_fit=False,
            seed_recovery=[], seed_estimates=dict(seed["estimates"]), domain_diagnostics=result.domain_diagnostics
        )
    else:
        return dict(
            estimates=estimates, state=state.tolist(), seed_direction=chart.anchor.tolist(),
            coefficients_mean=state[7:].tolist(), statistics=dict(
                model="resolved_curved_track", fit_accepted=True, minimum_valid=False,
                full_stationarity_certified=False, optimizer_stopping_criterion_met=result.stopping_criterion_met,
                fval=posterior - 0.5 * float(state[7:] @ state[7:]), posterior_nll=posterior,
                reason="bounded curved estimate; full stationarity not certified"
            ), initial_posterior_nll=result.initial_posterior_nll, posterior_nll=posterior, refinement_wall_s=elapsed,
            wall_s=elapsed + seed_seconds, seed_wall_s=seed_seconds, trace=result.trace, modes=modes,
            grid=optics.paths.grid, max_iterations=max_iterations, refinement_extension=result.extension or dict(
                enabled=False, triggered=False, extra_budget=0, progress_window=3, minimum_recent_improvement=6.0,
                optimizer="Schur-block BOBYQA", maximum_objective_evaluations=NATIVE_BUDGET
            ), charge_mode="absolute", calibration_scale=optics.profile.refined_light_scale,
            initializer_readout=initializer_readout, truth_used_for_fit=False, seed_recovery=[],
            seed_estimates=dict(seed["estimates"]), domain_diagnostics=result.domain_diagnostics
        )

def navigate_and_polish(refine, seed):
    """Use the supplied native search, then at most two physical polish steps."""
    begin = time.monotonic()
    first = refine(seed)
    proposal = dict(estimates=first["estimates"], coefficients_mean=first["coefficients_mean"], wall_s=0.0)
    last = refine(proposal, polish=True, max_iterations=2, adaptive_refinement=False)
    result = dict(last if last["posterior_nll"] < first["posterior_nll"] else first)
    recent = sum(row["improvement"] for row in first["trace"][-2:])
    final_progress = last["trace"][-1]["improvement"] if last["trace"] else 0.0
    calls = first["trace"][-1].get("objective_evaluations", 0) if first["trace"] else 0
    exhausted = (first["trace"][-1].get("budget_exhausted", calls >= NATIVE_BUDGET) if first["trace"] else False)
    unfinished = bool(
        exhausted and recent > 6.0 and (final_progress > 1.0 or (last["trace"] and not last["trace"][-1]["accepted"]))
    )
    result["native_polish"] = dict(
        native_budget=NATIVE_BUDGET, native_trace=first["trace"], polish_trace=last["trace"],
        native_posterior_nll=first["posterior_nll"], polish_posterior_nll=last["posterior_nll"],
        native_recent_improvement=recent, unfinished_descent=unfinished
    )
    result["refinement_extension"] = dict(
        enabled=False, triggered=False,
        pre_extension_bend_norm_squared=sum(value * value for value in first["coefficients_mean"]),
        pre_extension_t0_ns=first["estimates"]["t0"], reason="Preserve recovery trigger before final physical polish"
    )
    result["refinement_wall_s"] = time.monotonic() - begin
    result["seed_wall_s"] = float(seed.get("wall_s", 0.0))
    result["wall_s"] = result["seed_wall_s"] + result["refinement_wall_s"]
    return result
