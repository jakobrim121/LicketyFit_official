"""Translate internal fit coordinates into physical quantities for output."""

import time
import numpy as np

def convert_seed_range(seed, original_material, fitted_material):
    """Keep seed energy fixed when switching to the final material curve.

    Only the two full-range fields change. The original straight seed's visible length and geometry remain diagnostic
    records of initialization. Later polish and recovery seeds already use the final range coordinate.
    """
    original_range = seed_range(seed["estimates"], original_material.energy_to_range_mm)
    energy = original_material.range_mm_to_energy(original_range)
    fitted_range = fitted_material.energy_to_range_mm(energy)
    result = dict(seed, estimates=dict(seed["estimates"]))
    result["estimates"].update(full_range=fitted_range, fit_full_range_parameter_mm=fitted_range)
    return result

def seed_range(estimates, energy_to_range):
    """Read the full threshold range, including historical result schemas.

    Visible length alone cannot determine the energy of an exiting muon. Prefer the independently fitted full range
    whenever it is available.
    """
    for name in ("full_range", "fit_full_range_parameter_mm"):
        if name in estimates:
            value = float(estimates[name])
            break
    else:
        if "initial_kinetic_energy_mev" in estimates:
            value = float(energy_to_range(estimates["initial_kinetic_energy_mev"]))
        elif estimates.get("exits_detector", False):
            raise ValueError("An exiting seed needs full range or initial kinetic energy")
        else:
            value = float(estimates["length"])
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("Muon full range must be positive and finite")
    return value

def curved_estimates(parameters, chart, path, range_to_energy, mass_mev, range_limits=None):
    """Report initial kinematics and the curved path's first water exit.

    ``parameters`` is ``[x, y, z, direction_u, direction_v, full_range, t0]``. Historical ``length`` remains an alias of
    visible arclength. Momentum comes from the initial energy associated with the independent full range.
    """
    parameters = np.asarray(parameters, dtype=float)
    energy = float(range_to_energy(parameters[5]))
    mass = float(mass_mev)
    direction = chart.direction(parameters[3], parameters[4])
    visible = float(path["s"][-1])
    exits = bool(path.get("clipped", False))
    estimates = {axis + "0": float(parameters[index]) for index, axis in enumerate("xyz")}
    estimates.update({"c" + axis: float(direction[index]) for index, axis in enumerate("xyz")})
    estimates.update(
        length=visible, visible_length=visible, full_range=float(parameters[5]),
        fit_full_range_parameter_mm=float(parameters[5]), initial_kinetic_energy_mev=energy,
        initial_total_energy_mev=energy + mass, initial_momentum_mev_c=float(np.sqrt(energy * (energy + 2 * mass))),
        energy_reference="initial_muon_at_fitted_vertex", t0=float(parameters[6]), exits_detector=exits,
        track_topology="internal_exit" if exits else "internal_threshold", endpoint_x=float(path["position"][-1, 0]),
        endpoint_y=float(path["position"][-1, 1]), endpoint_z=float(path["position"][-1, 2]),
        visible_end_kinetic_energy_mev=float(path["energy"][-1]),
        visible_range_definition="curve arclength to first ID exit or Cherenkov threshold"
    )
    if range_limits is not None:
        lower, upper = map(float, range_limits)
        estimates.update(
            full_range_limits_mm=[lower, upper], full_range_at_lower_bound=bool(parameters[5] - lower < 1.0),
            full_range_at_upper_bound=bool(upper - parameters[5] < 1.0)
        )
    return estimates

def straight_estimates(values, chart, detector, material, *, starts_at_boundary=False, inset_mm=0.5):
    """Report a straight seed without confusing full range and visible chord.

    The complete oriented line chord is also reported. For an internal start, its upstream extension is geometric
    bookkeeping, not an inferred incoming particle. These historical fields let existing event displays read results.
    """
    import math
    from ..trajectory.direction import attach_direction_components, normalize_direction
    from ..trajectory.straight_extent import (resolve_range_clipped_track, resolve_boundary_clipped_track)

    result = attach_direction_components(values, chart=chart)
    reference = np.array([result[axis + "0"] for axis in "xyz"])
    direction = normalize_direction([result["c" + axis] for axis in "xyz"])
    full_range = float(result["length"])
    track = resolve_range_clipped_track(
        detector, reference, direction, full_range, starts_at_boundary=starts_at_boundary, inset_mm=inset_mm
    )
    chord = resolve_boundary_clipped_track(detector, reference, direction, inset_mm=inset_mm)
    if track is None or chord is None:
        raise ValueError("Accepted seed no longer defines a physical water segment")
    if starts_at_boundary:
        result.update({f"line_reference_{axis}0": float(reference[i]) for i, axis in enumerate("xyz")})
    for prefix, vector in [("endpoint_", track.endpoint), ("boundary_exit_", track.boundary_exit),
                           ("line_water_entry_", chord.entry), ("line_water_exit_", chord.exit)]:
        result.update({prefix + axis: float(vector[i]) for i, axis in enumerate("xyz")})
    result.update({axis + "0": float(track.start[i]) for i, axis in enumerate("xyz")})
    upstream = max(0.0, float(np.dot(track.start - chord.entry, direction)))
    upstream_range = float(full_range + upstream)
    within_table = upstream_range <= float(material.visible_range_mm[-1])
    energy = float(material.range_mm_to_energy(full_range))
    result.update(
        fit_full_range_parameter_mm=full_range, full_range=full_range, visible_length=float(track.visible_length_mm),
        length=float(track.visible_length_mm), distance_to_boundary_mm=float(track.distance_to_boundary_mm),
        starts_at_boundary=bool(track.starts_at_boundary), exits_detector=bool(track.exits_detector),
        boundary_clip_inset_mm=float(track.inset_mm),
        track_start_hypothesis=("boundary_entry" if starts_at_boundary else "internal_start"),
        track_topology=track.topology, topology_boundary_margin_mm=float(full_range - track.distance_to_boundary_mm),
        fit_onset_ke_mev=energy, water_entry_ke_mev=energy if starts_at_boundary else math.nan,
        reported_start_is_water_entry=bool(starts_at_boundary),
        line_water_chord_length_mm=float(chord.visible_length_mm), upstream_line_extrapolation_mm=upstream,
        line_extrapolated_entry_full_range_mm=upstream_range, line_extrapolated_entry_ke_mev=(
            float(material.range_mm_to_energy(upstream_range)) if within_table else math.nan
        ), line_extrapolated_entry_range_in_table=bool(within_table)
    )
    for label, hit in [("track_start_boundary", track.start_boundary_hit),
                       ("track_exit_boundary", track.exit_boundary_hit), ("line_water_entry", chord.entry_hit),
                       ("line_water_exit", chord.exit_hit)]:
        result[label + "_surface_kind"] = ("none" if hit is None else str(hit.surface_kind))
        result[label + "_surface_piece"] = ("none" if hit is None else str(hit.surface_piece))
        result[label + "_surface_slot"] = (-1 if hit is None or hit.slot is None else int(hit.slot))
        result[label + "_surface_index"] = (-1 if hit is None or hit.surface_index is None else int(hit.surface_index))
    return result

def finish(fitter, result, response, prompt_bounds, alarm, cpu, wall):
    """Attach common provenance and timing to every particle/mode result."""
    first_bend = result.get("global_size", 7)
    result.update(
        detector=fitter.profile.name, particle=fitter.particle, interaction_mode=fitter.interaction_mode,
        geometry_sha256=fitter.layout.metadata["sha256"], charge_normalization=fitter.profile.charge_normalization,
        absolute_light_used=fitter.profile.charge_normalization == "global_scale",
        prompt_bounds_ns=list(map(float, prompt_bounds)), recovery=alarm, posterior_score_scope=result["score_scope"],
        truth_used_for_fit=False, coefficients_mean=result["state"][first_bend:first_bend + 24], statistics=dict(
            fit_accepted=True, minimum_valid=False, full_stationarity_certified=False,
            posterior_nll=result["posterior_nll"], reason="bounded physical fit; stationarity not certified"
        ), cpu_s=time.process_time() - cpu, wall_s=time.perf_counter() - wall
    )
    if fitter.profile.prompt_charge_selection:
        result["prompt_charge_selection"] = dict(response.selection_checks)
    if fitter.source_statistics is not None:
        result["source_closure_evaluation"] = (
            "physical grid with direct fallback"
            if fitter.source_statistics.physical_grid is not None else "direct physical solve"
        )
    return result
