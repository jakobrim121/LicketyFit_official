"""Fit cosmic start, range, and module hypotheses with LF's current optics."""

from dataclasses import asdict
from functools import partial

import numpy as np

from licketyfit.inference.curved_evaluator import CurvedEvaluator
from licketyfit.io.fit_result import curved_estimates, finish, straight_estimates
from licketyfit.seeding.cosmic import LIGHT_SPEED_MM_NS, line_seeds
from licketyfit.seeding.wcte import poses
from licketyfit.trajectory.direction import TangentDirectionChart, normalize_direction
from licketyfit.trajectory.straight_extent import resolve_boundary_clipped_track

from .cosmic import CrossingFit, _exit, challenge
from .cosmic_search import profile_bends, refine
from .hypothesis import likelihood_terms, prediction_at

def _clock_limits(fitter, response, use_timing):
    if not use_timing or response.settings.charge_model != "gaussian_censored":
        return fitter.time_limits
    water = fitter.optics.layout.water
    # Allow one detector diagonal each for particle and photon flight in the measured event's clock.
    flight_ns = 2.0 * np.linalg.norm(water.axis_hi - water.axis_lo) * 1.40 / LIGHT_SPEED_MM_NS
    return response.prompt_lower - flight_ns, response.prompt_upper

def _profiles(fitter, response, fixed, direction, maximum, time_limits, use_timing):
    optics = fitter.optics
    water, layout = optics.layout.water, optics.layout
    if direction is not None:
        direction = normalize_direction(direction)
    causal = (
        line_seeds(water, optics.wcte_primary_receiver.center, response.charge, response.times, direction=direction)
        if use_timing else []
    )
    proposals = [(line.reference_mm, line.direction, line.entry_clock_ns, True) for line in causal[:3]]
    measured_poses = poses(layout, response, beam=False, timing=use_timing)
    for i, (point, axis, clock) in enumerate(measured_poses):
        axis = normalize_direction(axis) if direction is None else direction
        proposals.append((point, axis, clock, False))
        if i >= (2 if causal else 26):
            break
    for point, axis, clock, at_entry in proposals:
        chord = resolve_boundary_clipped_track(water, point, axis)
        if chord is None:
            continue
        before = chord.backward_distance_mm - chord.inset_mm
        chart = TangentDirectionChart.from_direction(axis)
        for boundary in (True, False):
            evaluator = CurvedEvaluator(
                optics, response, chart, fitter.derivatives, starts_at_boundary=boundary, range_limits=(0.0, maximum),
                time_limits=time_limits, angular_order=2, model_cache_size=3
            )
            if boundary:
                length, vertex, flight = chord.visible_length_mm, chord.reference, -before
            elif at_entry:
                margin = 0.1 * chord.visible_length_mm
                length, vertex, flight = chord.visible_length_mm - margin, chord.entry + margin * axis, margin - before
            else:
                length, vertex, flight = chord.forward_distance_mm - chord.inset_mm, chord.reference, 0.0
            if length <= 0:
                continue
            origin = clock + (flight + (before if at_entry else 0.0)) / LIGHT_SPEED_MM_NS
            ranges = [fixed[5]] if 5 in fixed else np.unique(
                np.minimum(maximum, length * np.array([0.45, 0.8, 1.015, 1.18, 1.48]))
            )
            for full_range in ranges:
                state = np.r_[vertex, 0.0, 0.0, full_range,
                              fixed.get(6, np.clip(origin, *time_limits)),
                              np.zeros(2 * evaluator.paths.modes)]
                yield evaluator, state, full_range >= length

def _water_fit(response, evaluator, state, likelihood, *, profile_clock=False):
    try:
        optical = prediction_at(evaluator, state, 7)
        if optical is None:
            return None
        if profile_clock:
            shifts = np.unique(np.clip(state[6] + np.array([-2.4, -1.2, 0.0, 1.2, 2.4]), *evaluator.time_limits))
            values = response.time_scan(optical.arrivals, shifts)
            state = state.copy()
            state[6] = shifts[np.argmin(values)]
        charge, timing = likelihood_terms(response, optical, state[6], likelihood)
        return CrossingFit(
            state, evaluator, optical,
            evaluator.resolve(state[:7]).start_boundary_hit, _exit(evaluator.optics.layout.water, optical.path), charge,
            timing, charge, {}
        )
    except (ValueError, FloatingPointError, RuntimeError):
        return None

def _refine(initial, evaluate, fixed, optimizer):
    """Optimize the entry line in two transverse coordinates to remove its gauge."""
    start, chart = initial.state, initial.evaluator.chart
    basis = np.column_stack((chart.e1, chart.e2)) if initial.evaluator.starts_at_boundary else np.eye(3)
    axes = np.array([i for i in range(3, 7) if i not in fixed], dtype=int)
    scales = np.array([0.045, 0.045, max(60.0, 0.055 * start[5]), 0.45])[axes - 3]
    return refine(initial, evaluate, axes, scales, 95, optimizer=optimizer, position=(basis, 38), tolerance=0.035)

def fit(fitter, response, bounds, options, fixed, maximum, direction, cpu, wall, *, uncertainties):
    """Compare stop/exit candidates for both starts, then profile hardware and bends."""
    water, material = fitter.optics.layout.water, fitter.optics.material
    pairs = {}
    likelihood = options.likelihood
    use_timing = likelihood == "charge_time"
    time_limits = _clock_limits(fitter, response, use_timing)
    if 6 in fixed and not time_limits[0] <= fixed[6] <= time_limits[1]:
        raise ValueError("Fixed event time is outside the fit window")
    for evaluator, state, exits in _profiles(fitter, response, fixed, direction, maximum, time_limits, use_timing):
        candidate = _water_fit(response, evaluator, state, likelihood, profile_clock=6 not in fixed)
        family = evaluator.starts_at_boundary, exits
        if candidate is not None and (family not in pairs or candidate.score < pairs[family].score):
            pairs[family] = candidate
    if not pairs:
        raise RuntimeError("No valid native WCTE cosmic seed")

    initial = min(pairs.values(), key=lambda item: item.score).score
    # Refine each start and endpoint family before picking the water incumbent.
    optimizer = dict(method="BOBYQA", objective_evaluations=0)
    refined = {
        family:
        _refine(candidate, partial(_water_fit, response, candidate.evaluator, likelihood=likelihood), fixed, optimizer)
        for family, candidate in pairs.items()
    }
    water_fit = min(refined.values(), key=lambda item: item.score)
    selected, cosmic = challenge(
        fitter, response, water_fit.evaluator, water_fit.optical, water_fit.state, fixed, options, optimizer
    )
    chosen = selected or water_fit
    update = chosen.evaluate if selected is not None else partial(
        _water_fit, response, chosen.evaluator, likelihood=likelihood
    )
    if options.processes.mcs:
        chosen = profile_bends(chosen, update, fixed, optimizer)
    if selected is not None:
        cosmic["hardware_pe"] = chosen.hardware_pe
    cosmic.update(
        chosen.crossing_points(), start_hypothesis="boundary_entry" if chosen.entry else "internal_start",
        mcs_status="applied" if np.any(chosen.state[7:]) else ("straight" if options.processes.mcs else "disabled"),
        water_hypotheses={("boundary" if a else "internal") + ("_exit" if b else "_stop"): value.score
                          for (a, b), value in refined.items()}
    )

    state, evaluator, path = chosen.state, chosen.evaluator, chosen.optical.path
    estimates = straight_estimates(
        dict(zip(("x0", "y0", "z0", "dir_u", "dir_v", "length", "t0"), state[:7])), evaluator.chart, water, material,
        starts_at_boundary=evaluator.starts_at_boundary
    )
    physical_state = state[:7].copy()
    physical_state[:3] = path["position"][0]
    estimates.update(
        curved_estimates(
            physical_state, evaluator.chart, path, material.range_mm_to_energy, material.mass_mev,
            evaluator.range_limits
        )
    )
    if chosen.entry is not None:
        estimates.update(zip(("x0", "y0", "z0"), chosen.entry.point_mm))
        estimates.update(
            energy_reference="water_entry",
            track_topology="boundary_to_boundary" if path["clipped"] else "boundary_to_threshold"
        )

    result = dict(
        estimates=estimates, global_size=7, state=state.tolist(), seed_direction=evaluator.chart.anchor.tolist(),
        posterior_nll=chosen.score, initial_posterior_nll=initial, charge_nll=chosen.charge_nll,
        timing_nll=chosen.timing_nll, optimizer=optimizer,
        score_scope=f"{likelihood}_with_module_crossing_and_gaussian_bend_prior"
        if selected is not None else f"{likelihood}_likelihood_plus_gaussian_bend_prior",
        source_model="native_wcte_cosmic", fit_options=asdict(options), cosmic=cosmic
    )
    if uncertainties:
        from .cosmic_uncertainty import conditional_report

        result["uncertainty"] = conditional_report(chosen, update, estimates, fixed, likelihood)
    return finish(fitter, result, response, bounds, dict(triggered=False), cpu, wall)
