"""Challenge the water-only fit with explicit WCTE module crossings."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import minimize

from licketyfit.inference.curved_evaluator import CurvedEvaluator
from licketyfit.inference.posterior import parameter_scales
from licketyfit.physics.module_crossing.geometry import ModuleGeometry
from licketyfit.physics.module_crossing.light import charge_modes
from licketyfit.trajectory.direction import normalize_direction
from licketyfit.trajectory.straight_extent import resolve_boundary_clipped_track

from .cosmic_search import refine

MAX_HARDWARE_FRACTION = 0.35
MAX_LIGHT_MULTIPLIER = 4.0

@dataclass
class CrossingFit:
    state: np.ndarray
    evaluator: CurvedEvaluator
    optical: object
    entry: object
    exit: object
    charge_nll: float
    timing_nll: float
    water_charge_nll: float
    hardware_pe: dict
    evaluate: Callable | None = None

    def crossing_points(self):
        """Report the reconstructed crossings in the fitted event clock."""
        path = self.optical.path
        mass = self.evaluator.optics.material.mass_mev

        def point(hit, index):
            if hit is None:
                return None
            energy = float(path["energy"][index])
            return dict(
                hit.metadata(), direction=normalize_direction(path["tangent"][index]).tolist(),
                kinetic_energy_mev=energy, momentum_mev_c=math.sqrt(energy * (energy + 2 * mass)),
                time_ns=float(self.state[6] + path["particle_time_ns"][index])
            )

        return {"water_entry": point(self.entry, 0), "water_exit": point(self.exit, -1)}

    @property
    def score(self):
        return self.charge_nll + self.timing_nll + 0.5 * float(self.state[7:] @ self.state[7:])

def _nominations(layout, hit, observed, expected):
    """Rank at most two nearby slots by localized positive charge deviance."""
    excess = np.maximum(observed - expected, 0)
    positive = excess > 0
    deviance = np.zeros_like(excess)
    deviance[positive] = observed[positive] * np.log(observed[positive] / expected[positive]) - excess[positive]
    water = layout.water
    ranked = []
    for centre, axis, slot in zip(water.exclusion_centres_mm, water.exclusion_axes, water.exclusion_slots):
        indices = np.flatnonzero(layout.module_slot == slot)
        if not len(indices):
            continue
        rel = hit.point_mm - centre
        # A lower bound on clearance from the finite dome, including its cut plane.
        clearance = max(0.0, np.linalg.norm(rel) - water.exclusion_radius_mm, water.exclusion_cap_cut_mm - rel @ axis)
        local = deviance[indices]
        direct = hit.surface_kind == "mpmt_dome" and hit.slot == slot
        if direct or clearance <= 140 or (clearance <= 260 and local.sum() >= 8 and excess[indices].sum() >= 4):
            score = local.sum() + 0.15 * local.max() - 0.01 * clearance
            ranked.append((not direct, -score, int(slot)))
    return [slot for _, _, slot in sorted(ranked)[:2]]

def _exit(water, path):
    """Get the physical first exit of the fitted curved track, if it left water."""
    if not path["clipped"]:
        return None
    previous, last = path["position"][-2:]
    step = last - previous
    length = np.linalg.norm(step)
    if length <= 1e-8:
        return None
    hit = water.ray_exit_hit(previous, step / length)
    return hit if hit is not None and abs(hit.distance_mm - length) <= 1e-3 else None

def _profile_charge(response, optical, components, *, relative_yield):
    """Profile positive mode amplitudes with a physical and a total charge cap."""
    water = optical.expected_pe
    total = float(water.sum())
    labels = [name for name, value in components.items() if value.sum() > 0]
    if not labels:
        return water, {}
    modes = np.stack([components[name] for name in labels])
    nominal = modes.sum(axis=1) * optical.pe_scale
    fractions = modes / modes.sum(axis=1, keepdims=True)
    cap = MAX_HARDWARE_FRACTION if relative_yield else MAX_HARDWARE_FRACTION / (1 - MAX_HARDWARE_FRACTION)
    bounds = [(0, min(cap, MAX_LIGHT_MULTIPLIER * pe / total)) for pe in nominal]
    changes = fractions * total - (water if relative_yield else 0)
    base = response.charge_nll(water)
    best = (0.0, np.zeros(len(labels)))

    def loss(fraction):
        nonlocal best
        raw = water + fraction @ changes
        value, score = response.charge_nll_with_score(np.maximum(raw, 1e-4))
        delta = float(value - base)
        if delta < best[0] and fraction.sum() <= cap + 1e-9:
            best = delta, fraction.copy()
        return delta, changes @ np.where(raw > 1e-4, score, 0)

    minimize(
        loss, best[1], method="SLSQP", jac=True, bounds=bounds, constraints=({
            "type": "ineq",
            "fun": lambda x: cap - x.sum(),
            "jac": lambda x: -np.ones_like(x)
        }, ), options={
            "maxiter": 18,
            "ftol": 1e-4
        }
    )
    fraction = best[1]
    return np.maximum(water + fraction @ changes, 1e-4), dict(zip(labels, map(float, total * fraction)))

def _outside_module(arrivals, excluded, water_scale=1.0):
    """Mask module timing while retaining all its PMTs in the charge fit."""
    keep = ~np.isin(arrivals.active, excluded)

    def rows(values):
        return None if values is None else np.ascontiguousarray(values[keep])

    return replace(
        arrivals, active=arrivals.active[keep], base_mass=np.ascontiguousarray(arrivals.base_mass[:, keep]),
        base_time=np.ascontiguousarray(arrivals.base_time[:, keep]), pe_scale=arrivals.pe_scale * water_scale,
        reflection_transfer=rows(arrivals.reflection_transfer
                                 ), reflection_flight_time=rows(arrivals.reflection_flight_time),
        reflection_minimum_delay=rows(arrivals.reflection_minimum_delay),
        reflection_maximum_delay=rows(arrivals.reflection_maximum_delay)
    )

def _seeds(water, chord, state, water_start, layout, modules, spec, residual, fixed, evaluator):
    """Translate the line toward residual PMTs and carry its water range and clock upstream."""
    axis = chord.direction
    yield _boundary_seed(chord, state, water_start, spec, fixed, evaluator)
    edges = {"entry": chord.entry_hit, "exit": chord.exit_hit}
    for side, slot in spec:
        module = modules[slot]
        indices = module.indices
        order = np.argsort(-residual[indices], kind="stable")
        targets = [module.centre + module.outer_radius * module.axis, *layout.position_mm[indices[order[:2]]]]
        for target in targets:
            offset = target - edges[side].point_mm
            reference = (chord.entry + chord.exit) / 2 + offset - (offset @ axis) * axis
            line = resolve_boundary_clipped_track(water, reference, axis, inset_mm=0)
            if line is not None:
                yield _boundary_seed(line, state, water_start, spec, fixed, evaluator)

def _boundary_seed(line, state, water_start, spec, fixed, evaluator):
    trial = state.copy()
    trial[:3] = line.reference
    upstream = (water_start - line.entry) @ line.direction
    if 5 not in fixed:
        full_range = state[5] + upstream
        if any(side == "exit" for side, _ in spec):
            full_range = max(full_range, line.visible_length_mm + 350.0)
        trial[5] = np.clip(full_range, 1.0, evaluator.range_limits[1])
    if 6 not in fixed:
        trial[6] = np.clip(state[6] - upstream / 299.792458, *evaluator.time_limits)
    return trial

def _search(evaluate, seeds, evaluator, fixed, optimizer):
    """Refine the best physical seed in two transverse line and two direction coordinates."""
    best = None
    for seed in seeds:
        proposed = evaluate(seed)
        if proposed is not None and (best is None or proposed.score < best.score):
            best = proposed
    if best is None:
        return None

    basis = np.column_stack([evaluator.chart.e1, evaluator.chart.e2])
    axes = np.array([i for i in range(3, 7) if i not in fixed], dtype=int)
    scales = parameter_scales(len(best.state) - 7)[axes]
    return refine(best, evaluate, axes, scales, 46, optimizer=optimizer, position=(basis, 24))

def challenge(fitter, response, baseline, optical, state, fixed, options, optimizer):
    """Return a selected crossing and diagnostics, or keep the ordinary water fit."""
    optics = fitter.optics
    layout, material = optics.layout, optics.material
    water = layout.water
    direction = baseline.chart.direction(*state[3:5])
    chord = resolve_boundary_clipped_track(water, state[:3], direction, inset_mm=0)
    info = {"enabled": True, "selected": False, "hypotheses": []}
    if chord is None:
        return None, info

    expected = optical.expected_pe
    water_start = baseline.resolve(state[:7]).start
    hits = {"entry": chord.entry_hit, "exit": _exit(water, optical.path) or chord.exit_hit}
    slots = {side: _nominations(layout, hit, response.charge, expected) for side, hit in hits.items()}
    modules = {slot: ModuleGeometry.from_layout(layout, slot) for slot in set(slots["entry"] + slots["exit"])}
    slots = {side: [slot for slot in values if modules[slot] is not None] for side, values in slots.items()}
    trials = [((side, slot), ) for side, values in slots.items() for slot in values]
    if slots["entry"] and slots["exit"] and slots["entry"][0] != slots["exit"][0]:
        trials.append((("entry", slots["entry"][0]), ("exit", slots["exit"][0])))
    if not trials:
        return None, info

    evaluator = CurvedEvaluator(
        optics, response, baseline.chart, fitter.derivatives, starts_at_boundary=True,
        range_limits=baseline.range_limits, time_limits=baseline.time_limits, angular_order=2, model_cache_size=4
    )
    relative_yield = optics.profile.charge_normalization == "event_mean"
    use_timing = options.likelihood == "charge_time"
    # Same water spectral weight and Frank–Tamm convention as the primary PE field.
    normalization = (
        2 * optics.seed_material.primary_normalization * optics.spectrum.yield_weight.sum() / (1 - 1 / 1.344**2)
    )
    base_charge = response.charge_nll(expected)
    best, best_gain = None, 0.0
    viable = {}
    for spec in trials:
        excluded = np.concatenate([modules[slot].indices for _, slot in spec])
        required_slots = dict(spec)
        base_timing = (
            response.timing_nll(_outside_module(optical.arrivals, excluded), time_shift=state[6]) if use_timing else 0.0
        )

        def evaluate(candidate, *, required_slots=required_slots, spec=spec, excluded=excluded):
            try:
                track = evaluator.resolve(candidate[:7])
                if track is None:
                    return None
                entry = track.start_boundary_hit
                if "entry" in required_slots and (
                    entry.surface_kind != "mpmt_dome" or entry.slot != required_slots["entry"]
                ):
                    return None
                # Without bends the straight intersection can reject invalid exits before optical transport.
                if "exit" in required_slots and not np.any(candidate[7:]):
                    hit = track.exit_boundary_hit
                    if not track.exits_detector or hit.surface_kind != "mpmt_dome" or hit.slot != required_slots["exit"]:
                        return None
                model = evaluator.model(candidate[:7])
                if model is None:
                    return None
                water_only = model.prediction(candidate[7:])
                path = water_only.path
                exit_hit = _exit(water, path)
                if "exit" in required_slots and (
                    exit_hit is None or exit_hit.surface_kind != "mpmt_dome" or exit_hit.slot != required_slots["exit"]
                ):
                    return None
                components = {}
                for side, slot in spec:
                    at_entry = side == "entry"
                    hit = entry if at_entry else exit_hit
                    tangent = track.direction if at_entry else normalize_direction(path["tangent"][-1])
                    module = modules[slot]
                    modes = charge_modes(
                        module, hit.point_mm, tangent, entry=at_entry,
                        kinetic_energy=path["energy"][0 if at_entry else -1], mass=material.mass_mev,
                        light_per_mm=normalization, acceptance=optics.profile.acceptance
                    )
                    for name, values in zip(("wcpmt", "shell"), modes):
                        component = np.zeros_like(expected)
                        component[module.indices] = values
                        components[f"{side}_{slot}_{name}"] = component
                prediction, hardware = _profile_charge(response, water_only, components, relative_yield=relative_yield)
                if not hardware:
                    return None
                water_scale = 1 - sum(hardware.values()) / water_only.expected_pe.sum() if relative_yield else 1.0
                arrivals = _outside_module(water_only.arrivals, excluded, water_scale)
                timing = response.timing_nll(arrivals, time_shift=candidate[6]) if use_timing else 0.0
                fitted = water_only._replace(expected_pe=prediction, arrivals=arrivals, pe_scale=arrivals.pe_scale)
                return CrossingFit(
                    candidate, evaluator, fitted, entry, exit_hit, response.charge_nll(prediction), timing,
                    response.charge_nll(water_only.expected_pe), hardware
                )
            except (ValueError, RuntimeError, FloatingPointError):
                return None

        seeds = list(
            _seeds(
                water, chord, state, water_start, layout, modules, spec, response.charge - expected, fixed, evaluator
            )
        )
        for side in spec:
            if len(spec) == 2 and side in viable:
                seeds.append(viable[side].state.copy())
        crossing = _search(evaluate, seeds, evaluator, fixed, optimizer)
        diagnostics = {"interfaces": dict(spec), "accepted": False}
        info["hypotheses"].append(diagnostics)
        if crossing is None:
            diagnostics["reason"] = "no_valid_emitting_crossing"
            continue
        crossing.evaluate = evaluate
        if len(spec) == 1:
            viable[spec[0]] = crossing
        hardware_pe = sum(crossing.hardware_pe.values())
        modes = sum(value > 0.01 for value in crossing.hardware_pe.values())
        penalty = 0.5 * modes * math.log(len(expected)) + math.log(len(trials))
        gain = base_charge - crossing.charge_nll - penalty
        timing_gain = base_timing - crossing.timing_nll
        own_gain = crossing.water_charge_nll - crossing.charge_nll
        emits_on_each_side = all(
            any(name.startswith(f"{side}_") and pe > 0.05 for name, pe in crossing.hardware_pe.items())
            for side, _ in spec
        )
        accepted = (
            emits_on_each_side and hardware_pe >= max(8.0, 0.002 * expected.sum()) and gain > 0 and own_gain > penalty
            and gain + timing_gain > 0
        )
        diagnostics.update(
            accepted=bool(accepted), hardware_pe=crossing.hardware_pe, penalized_charge_gain_nll=float(gain),
            hardware_only_charge_gain_nll=float(own_gain), matched_timing_gain_nll=float(timing_gain),
            selection_penalty_nll=float(penalty)
        )
        if accepted and gain > best_gain:
            best, best_gain = crossing, gain
            info.update(
                selected=True, interfaces=dict(spec), hardware_pe=crossing.hardware_pe,
                penalized_charge_gain_nll=float(gain), timing_masked_pmt_count=len(excluded) if use_timing else 0
            )
    return best, info
