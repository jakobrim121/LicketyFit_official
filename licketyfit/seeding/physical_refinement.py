"""Rank IWCD network proposals and refine them with the straight-track model.

This is initialization for the curved physical fit. The network decides which three points to try; charge and timing
likelihoods decide which one to keep. The seed model and its light calibration are deliberately frozen separately from
the final curved model so this rewrite preserves basin selection.
"""

import time
from dataclasses import replace
import numpy as np
from ..trajectory.direction import TangentDirectionChart
from .block_search import optimize_blocks
from .time_profile import profile_time

from .causal_time import robust_causal_timing_score
from .iwcd.network import AUGMENTED_WEIGHTS_SHA256
from .projection import project_ml_vertex

def track_coordinates(search, vertex, direction, kinetic_energy_mev):
    """Create zero-offset tangent coordinates at the proposed direction."""
    length = float(search.material.energy_to_range_mm(np.clip(kinetic_energy_mev, 60.0, 1200.0)))
    chart = TangentDirectionChart.from_direction(direction)
    values = dict(zip(["x0", "y0", "z0"], map(float, vertex)))
    values.update(dir_u=0.0, dir_v=0.0, length=length, t0=0.0)
    return values, chart

def causal_time(search, charge, times, values, chart):
    return robust_causal_timing_score(
        search.layout.position_mm, charge, times, [values[axis + "0"] for axis in "xyz"],
        chart.direction(values["dir_u"], values["dir_v"]), values["length"], refractive_index=1.344
    )

def rank_proposals(search, charge, times, network, selection="ranked"):
    """Prefer the best finite joint score; preserve deterministic tie order."""
    if selection not in {"ranked", "original", "augmented", "ensemble"}:
        raise ValueError("Unknown ML proposal selection")
    candidates, scores = [], []
    proposals = network.proposals(charge, search.layout.inward_normal, search.detector.reference_center)
    for proposal in proposals:
        vertex, direction, energy = (proposal.vertex_mm, proposal.direction, proposal.kinetic_energy_mev)
        if (not np.all(np.isfinite(np.r_[vertex, direction, energy])) or np.linalg.norm(direction) < 0.5):
            scores.append(dict(name=proposal.name, valid=False, reason="nonfinite ML proposal"))
            continue
        raw_vertex = vertex.copy()
        vertex, projected = project_ml_vertex(vertex, search.detector)
        values, chart = track_coordinates(search, vertex, direction, energy)
        charge_objective = search.objective(chart, charge_only=True)
        charge_nll = float(charge_objective(values))
        valid = np.isfinite(charge_nll)
        row = dict(
            name=proposal.name, valid=bool(valid), charge_nll=charge_nll if valid else None, vertex_projected=projected,
            raw_vertex_mm=raw_vertex.tolist(), full_range_mm=values["length"]
        )
        joint_nll = None
        if valid:
            # Ranking uses the original proposed direction, before re-anchoring.
            causal = robust_causal_timing_score(
                search.layout.position_mm, charge, times, vertex, direction, values["length"], refractive_index=1.344
            )
            if causal is not None:
                values["t0"] = float(np.clip(causal.t0_ns, *search.time_limits))
                joint = search.objective(chart, charge_only=False)
                value = float(joint(values))
                if np.isfinite(value):
                    joint_nll = value
                row.update(causal_t0_ns=float(causal.t0_ns), causal_score=float(causal.score), joint_nll=joint_nll)
            candidates.append(
                dict(
                    order=len(candidates), name=proposal.name, v=vertex, d=direction, en=energy, charge_nll=charge_nll,
                    joint_nll=joint_nll
                )
            )
        scores.append(row)
    if not candidates:
        raise RuntimeError("No valid ML proposal under the physical likelihood: " + str(scores))
    if selection != "ranked":
        candidates = [candidate for candidate in candidates if candidate["name"] == selection]
        if not candidates:
            raise RuntimeError("Requested ML proposal is physically invalid: " + selection)
    timed = [candidate for candidate in candidates if candidate["joint_nll"] is not None]
    score_key = "joint_nll" if timed else "charge_nll"
    best = min(timed or candidates, key=lambda row: (row[score_key], row["order"]))
    return (
        best["v"], best["d"], best["en"],
        dict(strategy="physical_joint_rank", selected=best["name"], score_used=score_key, scores=scores)
    )

def frozen_search(objective, values, **options):
    """Reuse molecular light during a seed search, then check its endpoint."""
    initial = dict(values, **options.get("fixed_params", {}))
    before = float(objective(initial))
    objective.clear_caches()
    objective.frozen_molecular = {}
    try:
        proposal = optimize_blocks(objective, initial, **options)
    finally:
        objective.frozen_molecular = None
        objective.clear_caches()
    endpoint = float(objective(proposal.values))
    accepted = np.isfinite(endpoint) and endpoint <= before
    return replace(
        proposal, values=dict(proposal.values) if accepted else initial, fval=endpoint if accepted else before
    )

def refine_charge_seed(search, charge, times, values, chart, *, sweeps=5, freeze_molecular=False):
    """Five charge sweeps, a time profile, then five joint sweeps."""
    optimize = frozen_search if freeze_molecular else optimize_blocks
    objective = search.objective(chart, charge_only=True)
    charge_fit = optimize(
        objective, values, fixed_params={"t0": 0.0}, sweeps=sweeps, initial_steps=search.broad_steps,
        length_limits=search.range_limits(), full_cross_sweeps=1, project_vertex_steps=True
    )
    values, chart = charge_fit.reanchored()
    joint = search.objective(chart, charge_only=False)
    causal = causal_time(search, charge, times, values, chart)
    if causal is not None:
        values["t0"] = float(causal.t0_ns)
    timed = profile_time(
        joint, values, limits=search.time_limits, coarse_step_ns=0.5, refine_levels=2, refine_factor=4,
        max_global_points=9, seed_half_width_ns=3.0
    )
    joint_fit = optimize(
        joint, timed.values, fixed_params={}, sweeps=sweeps, initial_steps=search.exact_steps,
        length_limits=search.range_limits(), full_cross_sweeps=1, project_vertex_steps=True
    )
    return charge_fit, joint_fit

def fit_ml_seed(search, charge, times, scale, network, *, selection="ranked"):
    """Return the physically refined IWCD starting point and its provenance."""
    charge, times = (np.asarray(charge, dtype=np.float64), np.asarray(times, dtype=np.float64))
    if (charge.ndim != 1 or times.shape != charge.shape or not np.all(np.isfinite(charge)) or np.any(charge < 0)):
        raise ValueError("Expected finite nonnegative charge and matching timestamps")
    begin = time.monotonic()
    geometry_report = network.validate(
        detector_name=search.profile.name, positions=search.layout.position_mm, normals=search.layout.inward_normal,
        geometry_sha256=search.layout.metadata.get("geometry_id_sha256"),
        reference_center_mm=search.detector.reference_center, seed_light_scale=scale,
        charge_gain=search.profile.response.gain_pe
    )
    vertex, direction, energy, ranking = rank_proposals(search, charge, times, network, selection)
    if (
        not np.all(np.isfinite(np.r_[vertex, direction, energy])) or np.linalg.norm(direction) < 0.5
        or not search.detector.contains(vertex)
    ):
        raise RuntimeError("Required IWCD ML initialization produced an invalid start")
    values, chart = track_coordinates(search, vertex, direction, energy)
    initial = dict(values)
    charge_fit, joint_fit = refine_charge_seed(search, charge, times, values, chart, freeze_molecular=True)
    values, chart = joint_fit.reanchored()
    estimates = search.estimates(values, chart)
    estimates["initial_kinetic_energy_mev"] = float(search.material.range_mm_to_energy(values["length"]))
    return dict(
        estimates=estimates, statistics=dict(
            minimum_valid=False, fit_accepted=True, model="straight_track",
            reason="synthetic starting point and physical refinement", fval=float(joint_fit.fval)
        ), seed_energy_mev=energy, wall_s=time.monotonic() - begin, seed_wall_s=0.0, diagnostic=dict(
            objective_evaluations=int(charge_fit.nfcn + joint_fit.nfcn), proposal_initial=initial,
            synthetic_proposal_weights_sha256=AUGMENTED_WEIGHTS_SHA256, proposal_ranking=ranking,
            selected_raw_ml=dict(vertex_mm=vertex.tolist(), direction=direction.tolist(), kinetic_energy_mev=energy)
        ), synthetic_initialization=dict(
            used=True, required=True, weights_sha256=AUGMENTED_WEIGHTS_SHA256, proposal_strategy=ranking["strategy"],
            selected=ranking["selected"], geometry_verification=geometry_report
        ), calibration_scale=scale, truth_used_for_fit=False
    )
