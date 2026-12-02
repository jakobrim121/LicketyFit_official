"""Score and fit WCTE tracks with user-selected transport and readout terms."""

from dataclasses import asdict
import time

import numpy as np
from licketyfit._vendor import nlopt
from licketyfit.inference.curved_evaluator import CurvedEvaluator
from licketyfit.inference.posterior import parameter_scales
from licketyfit.io.fit_result import curved_estimates, finish
from licketyfit.readout.event_response import EventResponse
from licketyfit.seeding.wcte import poses
from licketyfit.trajectory.direction import TangentDirectionChart

def fixed_coordinates(options, material):
    """Map physical settings onto the evaluator's chart coordinates."""
    fixed = options.fixed
    result = {i: fixed[key] for i, key in enumerate(("x0_mm", "y0_mm", "z0_mm")) if key in fixed}
    if "direction" in fixed:
        result.update({3: 0.0, 4: 0.0})
    for key in ("length_mm", "full_range_mm"):
        if key in fixed:
            result[5] = fixed[key]
    if "kinetic_energy_mev" in fixed:
        energy = fixed["kinetic_energy_mev"]
        if not material.threshold_mev < energy <= material.kinetic_energy_mev[-1]:
            raise ValueError("Fixed kinetic energy is outside the emitting material table")
        result[5] = material.energy_to_range_mm(energy)
    if "t0_ns" in fixed or options.likelihood == "charge_only":
        result[6] = fixed.get("t0_ns", 0.0)
    if "visible_length_mm" in fixed:
        result[7] = fixed["visible_length_mm"]
    return result

def likelihood_terms(response, prediction, clock, likelihood):
    """Select NLL terms. Timing still conditions on measured PE for the count law."""
    charge = response.charge_nll(prediction.expected_pe) if likelihood != "timing_only" else 0.0
    timing = response.timing_nll(prediction.arrivals, time_shift=clock) if likelihood != "charge_only" else 0.0
    return charge, timing

def prediction_at(evaluator, state, size, *, required_visible=None):
    endpoint = state[7] if size == 8 else None
    model = evaluator.model(state[:7], endpoint_mm=endpoint)
    if model is None:
        return None
    value = model.prediction(state[size:])
    if required_visible is not None and abs(value.path["s"][-1] - required_visible) > 1e-6:
        return None
    return value

def fit(fitter, charge, times, bounds, options, *, uncertainties=False):
    cpu, wall = time.process_time(), time.perf_counter()
    optics = fitter.optics
    material = optics.material
    response = EventResponse(charge, times, bounds, fitter.profile.response, fitter.compiler)
    timing = options.likelihood != "charge_only"
    if not np.any(response.charge > 0) or (timing and not np.any((response.charge > 0) & np.isfinite(response.times))):
        raise ValueError("The selected likelihood has no prompt observations")
    absorption = options.interaction == "absorption"
    size, bends = 7 + absorption, 2 * optics.paths.modes
    fixed = fixed_coordinates(options, material)
    maximum = float(material.visible_range_mm[-1])
    limits = (0.0, maximum)
    if fixed.get(5, maximum) > maximum or fixed.get(5, maximum) < fixed.get(7, 0.0):
        raise ValueError("Fixed full range is outside the material table or shorter than the fixed endpoint")
    direction = options.fixed.get("direction")
    if direction is not None:
        direction = np.array(direction) / max(map(abs, direction))
    if options.cosmic:
        from .cosmic_fit import fit as fit_cosmic

        return fit_cosmic(
            fitter, response, bounds, options, fixed, maximum, direction, cpu, wall, uncertainties=uncertainties
        )
    if 6 in fixed and not fitter.time_limits[0] <= fixed[6] <= fitter.time_limits[1]:
        raise ValueError("Fixed event time is outside the fit window")
    required_visible = fixed.get(7, fixed.get(5) if options.seeding == "beam" and not absorption else None)

    def score(evaluator, state):
        try:
            optical = prediction_at(evaluator, state, size, required_visible=required_visible)
            if optical is not None:
                terms = likelihood_terms(response, optical, state[6], options.likelihood)
                return sum(terms) + 0.5 * float(state[size:] @ state[size:])
        except (ValueError, FloatingPointError, RuntimeError):
            pass
        return 1e30

    best = (1e29, None, None)
    # Scan stopping ranges by speed so the same bank covers all four particle masses.
    energy = np.array([140.0, 280.0, 520.0]) * material.mass_mev / 105.6583755
    ranges = np.unique(np.clip(material.energy_to_range_mm(energy), 1.0, maximum))
    if 5 in fixed:
        ranges = [fixed[5]]
    elif 7 in fixed:
        ranges = np.unique(np.maximum(ranges, fixed[7]))
    seen = set()
    for vertex, axis, clock in poses(optics.layout, response, beam=options.seeding == "beam", timing=timing):
        chart = TangentDirectionChart.from_direction(axis if direction is None else direction)
        evaluator = CurvedEvaluator(
            optics, response, chart, fitter.derivatives, range_limits=limits, time_limits=fitter.time_limits,
            angular_order=2, model_cache_size=4
        )
        for full_range in ranges:
            for fraction in ((0.5, 0.85) if absorption else (1.0, )):
                # Project user coordinates into every proposal before any likelihood is evaluated.
                globals_ = [*vertex, 0.0, 0.0, full_range, np.clip(clock, *fitter.time_limits)]
                state = np.r_[globals_, [fraction * full_range] if absorption else [], np.zeros(bends)]
                for i, value in fixed.items():
                    state[i] = value
                key = (*chart.anchor, *state[:size])
                if key in seen:
                    continue
                seen.add(key)
                value = score(evaluator, state)
                if value < best[0]:
                    best = (value, state, evaluator)
    initial, start, evaluator = best
    if start is None:
        raise RuntimeError("No valid WCTE seed for the chosen geometry and constraints")

    # Optimize only free coordinates. Fixed values therefore survive every trial exactly.
    free = np.array([i for i in range(len(start)) if i not in fixed], dtype=int)
    scales = parameter_scales(bends, size)[free]
    best_value, state = initial, start.copy()
    evaluations = 0
    if len(free):

        def objective(offsets, unused_gradient):
            nonlocal best_value, state, evaluations
            evaluations += 1
            trial = start.copy()
            trial[free] += offsets * scales
            value = score(evaluator, trial)
            if value < best_value:
                best_value, state = value, trial
            return value

        search = nlopt.opt(nlopt.LN_BOBYQA, len(free))
        search.set_initial_step(np.ones(len(free)))
        search.set_xtol_abs(np.full(len(free), 0.02))
        search.set_maxeval(max(80, 7 * len(free)))
        search.set_min_objective(objective)
        try:
            search.optimize(np.zeros(len(free)))
        except nlopt.RoundoffLimited:
            pass

    optical = prediction_at(evaluator, state, size, required_visible=required_visible)
    estimates = curved_estimates(
        state[:7], evaluator.chart, optical.path, material.range_mm_to_energy, material.mass_mev, limits
    )
    estimates["energy_reference"] = "initial_particle_at_fitted_vertex"
    if absorption:
        estimates["absorption_length_mm"] = float(state[7])
        estimates["track_topology"] = "internal_exit" if estimates["exits_detector"] else "internal_absorption"
        estimates["visible_range_definition"] = "curve arclength to first water exit or abrupt endpoint"
    q, t = likelihood_terms(response, optical, state[6], options.likelihood)
    result = dict(
        estimates=estimates, global_size=size, state=state.tolist(), seed_direction=evaluator.chart.anchor.tolist(),
        posterior_nll=best_value, initial_posterior_nll=initial, charge_nll=q, timing_nll=t,
        optimizer=dict(method="BOBYQA", objective_evaluations=evaluations),
        score_scope=f"{options.likelihood}_likelihood_plus_gaussian_bend_prior", source_model="species_mean_loss",
        fit_options=asdict(options)
    )
    if uncertainties:
        from licketyfit.inference.wcte_information import report

        def predict(trial):
            return prediction_at(evaluator, trial, size, required_visible=required_visible)

        result["uncertainty"] = report(evaluator, state, estimates, free, size, options.likelihood, optical, predict)
    return finish(fitter, result, response, bounds, dict(triggered=False), cpu, wall)
