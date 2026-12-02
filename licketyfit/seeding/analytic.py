"""Observed-data seed search for non-ML initialization and recovery.

Point timing supplies two direction axes. A small spatial grid supplies independent alternatives. Charge ranks these
hypotheses before local joint charge/time refinement. Sparse light and suspicious fitted times trigger bounded extra
searches; they do not alter the likelihood or impose priors.
"""

from licketyfit import NATIVE_INITIALIZER

from dataclasses import dataclass
import time
import numpy as np
from ..trajectory.direction import TangentDirectionChart
from .block_search import optimize_blocks
from .time_profile import profile_time

from .point_source import fit_point_multilateration
from .physical_refinement import causal_time, refine_charge_seed

@dataclass
class Candidate:
    score: float
    values: dict
    chart: object
    family: str

def estimate_energy(search, charge, times, direction):
    """Interpolate total observed charge in a seven-energy centre-track grid."""
    trials = []
    shape_trials = []
    energies = np.array([80.0, 120.0, 180.0, 260.0, 380.0, 550.0, 800.0])
    if search.optics.material.particle != "muon":
        # Equal K/m means equal speed: the same seven proposals then span physically emitting energies for every
        # supported massive particle.
        energies = np.minimum(energies * search.material.mass_mev / 105.6583755, search.material.kinetic_energy_mev[-1])
    for energy in energies:
        expected = search.energy_screen(direction, energy)
        if expected is not None:
            trials.append((float(np.sum(expected)), energy))
            if search.profile.charge_normalization == "event_mean":
                shape_trials.append((search.response.charge_nll(expected), energy))
    if not trials:
        raise RuntimeError("No physically valid energy-screening hypothesis")
    if search.profile.charge_normalization == "event_mean":
        # With event-normalized light, total charge cannot estimate energy. Rank the same detector-only hypotheses by
        # normalized charge shape.
        return float(min(shape_trials)[1])
    trials = np.array(sorted(trials))
    return float(np.interp(charge.sum(), trials[:, 0], trials[:, 1]))

def candidate_bank(search, charge, times, point, energy, span_fraction):
    """Build central-grid, outer-grid and point-timing proposal families."""
    mean, weak = np.asarray(point["mean_direction"]), np.asarray(point["weak_axis"])
    if np.dot(mean, weak) < 0:
        weak = -weak
    directions = []
    for direction in [mean, weak, -mean, -weak]:
        if not any(direction @ previous > 0.999 for previous in directions):
            directions.append(direction)
    anchors = [np.asarray(point["safe_reference_mm"])]
    if not point["point_inside_active_water"]:
        anchors.append(np.asarray(search.detector.reference_center))
    centre = np.asarray(search.detector.reference_center)
    half = span_fraction * (np.asarray(search.detector.axis_hi) - np.asarray(search.detector.axis_lo))
    main, outer, point_candidates = [], [], []
    grid = []
    for x in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        for y in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            for z in [-1.0, -0.5, 0.0, 0.5, 1.0]:
                anchor = centre + half * np.array([x, y, z])
                displacement = search.layout.position_mm - anchor
                unit = displacement / np.maximum(np.linalg.norm(displacement, axis=1)[:, None], 1e-9)
                direction = np.sum(unit * charge[:, None], axis=0)
                direction /= np.linalg.norm(direction)
                grid.append((anchor, direction))

    def score_candidate(anchor, direction, fraction, chart, objective, family):
        length = float(search.material.energy_to_range_mm(energy))
        vertex = anchor - fraction * length * direction
        if not search.detector.contains(vertex) or (
            search.profile.name == "IWCD" and not search.detector.segment_contained(vertex, direction, length)
        ):
            return None
        values = dict(zip(["x0", "y0", "z0"], map(float, vertex)))
        values.update(dir_u=0.0, dir_v=0.0, length=length, t0=0.0)
        score = objective(values)
        return (Candidate(float(score), values, chart, family) if np.isfinite(score) and score < 1e29 else None)

    for anchor, direction in grid:
        chart = TangentDirectionChart.from_direction(direction)
        objective = search.objective(chart, charge_only=True)
        family = ("central_grid" if np.all(np.abs(anchor - centre) <= half * 0.5 + 1e-8) else "extended_grid")
        candidate = score_candidate(anchor, direction, 0.5, chart, objective, family)
        if candidate is not None:
            (main if family == "central_grid" else outer).append(candidate)
    for direction in directions:
        chart = TangentDirectionChart.from_direction(direction)
        objective = search.objective(chart, charge_only=True)
        for fraction in [0.0, 0.5, 1.0, 1.5, 2.0]:
            for anchor in anchors:
                candidate = score_candidate(anchor, direction, fraction, chart, objective, "point_navigation")
                if candidate is not None:
                    main.append(candidate)
                    point_candidates.append(candidate)
    main.sort(key=lambda candidate: candidate.score)
    return main, outer, point_candidates

def choose_diverse_candidates(candidates, charge, adaptive, *, candidate_count=2):
    selected = candidates[:2]
    target = max(int(candidate_count), 4 if adaptive and charge.sum() < 500.0 else 2)
    if target > 2:
        for candidate in candidates[2:]:
            values, chart = candidate.values, candidate.chart
            direction = chart.direction(values["dir_u"], values["dir_v"])
            if all(
                np.linalg.norm(np.array([values[axis + "0"] - old.values[axis + "0"] for axis in "xyz"])) > 200.0
                or np.dot(direction, old.chart.direction(old.values["dir_u"], old.values["dir_v"])) < np.cos(0.05) or
                (candidate_count > 2 and abs(values["length"] - old.values["length"]) > 250.0) for old in selected
            ):
                selected.append(candidate)
            if len(selected) >= target:
                break
    return selected

def profile_candidate(search, charge, times, candidate):
    """Use causal timing to place the small exact event-time profile."""
    values, chart = dict(candidate.values), candidate.chart
    causal = causal_time(search, charge, times, values, chart)
    if causal is None:
        return None
    values["t0"] = float(np.clip(causal.t0_ns, *search.time_limits))
    joint = search.objective(chart, charge_only=False)
    timed = profile_time(
        joint, values, limits=search.time_limits, coarse_step_ns=0.5, refine_levels=2, refine_factor=4,
        max_global_points=9, seed_half_width_ns=3.0
    )
    return float(timed.fval), timed.values, chart, joint

def refine_timing_candidate(search, charge, times, screened, family, sweeps=5):
    """Five broad and five fine joint sweeps, with a chart reset between them."""
    _, values, chart, joint = screened
    broad = optimize_blocks(
        joint, values, fixed_params={}, sweeps=sweeps, initial_steps=search.broad_steps,
        length_limits=search.range_limits(), full_cross_sweeps=1, project_vertex_steps=True
    )
    values, chart = broad.reanchored()
    joint = search.objective(chart, charge_only=False)
    fine = optimize_blocks(
        joint, values, fixed_params={}, sweeps=sweeps, initial_steps=search.exact_steps,
        length_limits=search.range_limits(), full_cross_sweeps=1, project_vertex_steps=True
    )
    values, chart = fine.reanchored()
    return (float(fine.fval), values, chart, dict(family=family, objective_evaluations=int(broad.nfcn + fine.nfcn)))

def fit_analytic_seed(
    search, charge, times, scale, *, adaptive_seeds=True, seed_time_reference_ns=0.0, grid_span_fraction=0.32,
    force_expanded_refinement=False, candidate_count=2, sweeps=5, freeze_molecular=False
):
    """Run the bounded analytic search using detector-supplied configuration."""
    start = time.monotonic()
    point = fit_point_multilateration(
        search.detector, search.layout.position_mm, charge, times, group_refractive_index=1.373
    ).metadata()
    if NATIVE_INITIALIZER:
        energy = estimate_energy(search, charge, times, np.asarray(point["mean_direction"]))
    span_fraction = float(grid_span_fraction)
    if not 0.0 < span_fraction < 0.5:
        raise ValueError("Grid span fraction must lie between zero and one half")
    if NATIVE_INITIALIZER:
        candidates, outer, point_candidates = candidate_bank(search, charge, times, point, energy, span_fraction)
    else:
        use_point_grid = (
            search.profile.name == "WCTE" and search.optics.material.particle == "muon"
            and point["point_inside_active_water"] and point["chi2_per_dof"] < 5.0
            and point["spatial_information_condition"] < 100.0
        )
        candidates = []
        if use_point_grid:
            from .point_energy_bank import candidates as point_bank

            candidates = point_bank(search, charge, times, point)
        if candidates:
            outer, point_candidates = [], list(candidates)
            energy = float(search.material.range_mm_to_energy(candidates[0].values["length"]))
        else:
            use_point_grid = False
            energy = estimate_energy(search, charge, times, np.asarray(point["mean_direction"]))
            candidates, outer, point_candidates = candidate_bank(search, charge, times, point, energy, span_fraction)
    seed_seconds = time.monotonic() - start
    if not candidates:
        raise RuntimeError("No valid contained seed")
    if int(candidate_count) != candidate_count or not 2 <= candidate_count <= 32:
        raise ValueError("Analytic candidate count must be an integer from 2 to 32")
    selected = choose_diverse_candidates(candidates, charge, adaptive_seeds, candidate_count=candidate_count)
    coarse_seeds = [((
        dict(
            family=c.family, charge_nll=c.score, values=dict(c.values), direction=c.chart.direction(0.0, 0.0).tolist()
        )
    ) if NATIVE_INITIALIZER else (
        dict(
            family=c.family, ranking_score=c.score, score_kind="joint" if use_point_grid else "charge",
            values=dict(c.values), direction=c.chart.direction(0.0, 0.0).tolist()
        )
    )) for c in selected]

    def refine(candidate):
        charge_fit, joint_fit = ((
            refine_charge_seed(search, charge, times, candidate.values, candidate.chart, sweeps=sweeps)
        ) if NATIVE_INITIALIZER else (
            refine_charge_seed(
                search, charge, times, candidate.values, candidate.chart, sweeps=sweeps,
                freeze_molecular=freeze_molecular
            )
        ))
        values, chart = joint_fit.reanchored()
        return (
            float(joint_fit.fval), values, chart,
            dict(charge_nll=float(charge_fit.fval), objective_evaluations=int(charge_fit.nfcn + joint_fit.nfcn))
        )

    solutions = [refine(candidate) for candidate in selected]
    incumbent = min(solution[0] for solution in solutions)
    expanded_guard = dict(screened=0, refined=False, selected=False)
    screened = []
    for candidate in sorted(outer, key=lambda candidate: candidate.score)[:4]:
        result = profile_candidate(search, charge, times, candidate)
        if result is None:
            continue
        expanded_guard["screened"] += 1
        if np.isfinite(result[0]) and result[0] < incumbent:
            screened.append(result)
    incumbent_values = min(solutions, key=lambda solution: solution[0])[1]
    time_reference = float(point["emission_time_ns"] if seed_time_reference_ns is None else seed_time_reference_ns)
    if not np.isfinite(time_reference):
        raise ValueError("seed_time_reference_ns must be finite")
    time_span = float(search.time_limits[1]) - float(search.time_limits[0])
    time_search = abs(incumbent_values["t0"] - time_reference) > 0.15 * time_span
    expanded_guard.update(
        time_search_triggered=bool(time_search), time_reference_ns=time_reference,
        time_limits_ns=list(map(float, search.time_limits))
    )
    if outer and (screened or time_search or force_expanded_refinement):
        extra = sorted(outer, key=lambda candidate: candidate.score)[:4 if charge.sum() < 500.0 else 2]
        additions = [refine(candidate) for candidate in extra]
        best_extra = min(solution[0] for solution in additions)
        expanded_guard.update(
            refined=True, selected=bool(best_extra < incumbent), incumbent_joint_nll=incumbent,
            initial_joint_nll=min((r[0] for r in screened),
                                  default=None), final_joint_nll=float(best_extra), refined_candidates=len(additions)
        )
        solutions.extend(additions)

    timing_guard = dict(screened=0, refined=False, selected=False)
    if adaptive_seeds and charge.sum() < 100.0:
        incumbent = min(solution[0] for solution in solutions)
        timed_bank = []
        for candidate in point_candidates:
            result = profile_candidate(search, charge, times, candidate)
            if result is None:
                continue
            timing_guard["screened"] += 1
            if np.isfinite(result[0]) and result[0] < 1e29:
                timed_bank.append(result)
        if timed_bank:
            initial, values, chart, joint = min(timed_bank, key=lambda result: result[0])
            # The supplied sparse-light branch profiles twice. Preserve that extra local time refinement because its
            # centre can have moved.
            timed = profile_time(
                joint, values, limits=search.time_limits, coarse_step_ns=0.5, refine_levels=2, refine_factor=4,
                max_global_points=9, seed_half_width_ns=3.0
            )
            result = refine_timing_candidate(
                search, charge, times, (initial, timed.values, chart, joint), "timing_guard", sweeps=sweeps
            )
            timing_guard.update(
                refined=True, initial_joint_nll=initial, incumbent_joint_nll=incumbent, final_joint_nll=result[0],
                selected=bool(result[0] < incumbent)
            )
            solutions.append(result)

    score, values, chart, diagnostic = min(solutions, key=lambda solution: solution[0])
    lower, upper = map(float, search.time_limits)
    boundary_search = dict(triggered=False, screened=0, selected=False)
    if adaptive_seeds and min(values["t0"] - lower, upper - values["t0"]) < 0.15 * (upper - lower):
        boundary_search.update(triggered=True, incumbent_t0_ns=float(values["t0"]), incumbent_joint_nll=float(score))
        timed_bank = []
        for candidate in candidates + outer:
            result = profile_candidate(search, charge, times, candidate)
            if result is None:
                continue
            boundary_search["screened"] += 1
            if np.isfinite(result[0]) and result[0] < 1e29:
                timed_bank.append(result)
        if timed_bank:
            chosen = min(timed_bank, key=lambda result: result[0])
            result = refine_timing_candidate(search, charge, times, chosen, "time_boundary_search", sweeps=sweeps)
            boundary_search.update(
                initial_joint_nll=chosen[0], final_joint_nll=result[0], selected=bool(result[0] < score)
            )
            solutions.append(result)
            score, values, chart, diagnostic = min(solutions, key=lambda solution: solution[0])
    estimates = search.estimates(values, chart)
    estimates["initial_kinetic_energy_mev"] = float(search.material.range_mm_to_energy(values["length"]))
    if NATIVE_INITIALIZER:
        return dict(
            estimates=estimates, statistics=dict(
                minimum_valid=False, fit_accepted=True, model="straight_track",
                reason="bounded fast estimate; coherent path and full stationarity not certified", fval=score
            ), seed=point, seed_energy_mev=energy, seed_wall_s=seed_seconds, wall_s=time.monotonic() - start,
            diagnostic=diagnostic, calibration_scale=scale, truth_used_for_fit=False, seed_solutions=[
                dict(
                    fval=float(value), energy_mev=float(search.material.range_mm_to_energy(v["length"])), values=v,
                    direction=c.direction(v["dir_u"], v["dir_v"]).tolist()
                ) for value, v, c, _ in solutions
            ], adaptive_seeds=adaptive_seeds, seed_grid=dict(
                axis_fractions=[-1.0, -0.5, 0.0, 0.5, 1.0], detector_span_fraction=span_fraction,
                coarse_candidates=len(candidates), selected_coarse_seeds=coarse_seeds
            ), timing_guard=timing_guard, time_boundary_search=boundary_search, expanded_guard=expanded_guard
        )
    else:
        return dict(
            estimates=estimates, statistics=dict(
                minimum_valid=False, fit_accepted=True, model="straight_track",
                reason="bounded fast estimate; coherent path and full stationarity not certified", fval=score
            ), seed=point, seed_energy_mev=energy, seed_wall_s=seed_seconds, wall_s=time.monotonic() - start,
            diagnostic=diagnostic, calibration_scale=scale, truth_used_for_fit=False, seed_solutions=[
                dict(
                    fval=float(value), energy_mev=float(search.material.range_mm_to_energy(v["length"])), values=v,
                    direction=c.direction(v["dir_u"], v["dir_v"]).tolist()
                ) for value, v, c, _ in solutions
            ], adaptive_seeds=adaptive_seeds, seed_grid=dict(
                proposal_rule="point_energy_grid" if use_point_grid else "spatial_grid",
                axis_fractions=[-1.0, -0.5, 0.0, 0.5, 1.0], detector_span_fraction=span_fraction,
                coarse_candidates=len(candidates), selected_coarse_seeds=coarse_seeds
            ), timing_guard=timing_guard, time_boundary_search=boundary_search, expanded_guard=expanded_guard
        )
