"""Differentiate molecular transport as global pose changes.

The curved model holds this straight reference fixed over local bends, but rebuilds it for every vertex/direction
hypothesis. Its global derivatives must therefore include the same rebuilding. Only the small molecular field is probed;
direct light, source statistics and wall transport are reused.
"""

from licketyfit import NATIVE_INITIALIZER

from licketyfit.trajectory.straight_extent import resolve_range_clipped_track
import time
import numpy as np
from ..physics.rayleigh.molecular_nodes import build_nodes
from .optical_adjoint import time_difference

def derivatives(light, chart, state, *, clip_to_water=False):
    model = light.model
    if hasattr(model, "complete_molecular_pose_tangents"):
        return model.complete_molecular_pose_tangents
    reference = model.molecular_reference_model
    center = model.molecular["field"]
    count = len(light.raw_charge)
    active = model.active
    base_mass = center.timing_node_charge
    if base_mass is None:
        raise ValueError("Molecular timing measure is unavailable")
    charge, mass = np.zeros((count, 5)), np.zeros((*base_mass.shape, 5))
    clock = np.zeros_like(mass)
    track = model.track
    started = time.process_time()
    for axis in range(5):
        step = 1e-3 if axis < 3 else 6.25e-8
        start = np.array(track.start_mm, copy=True)
        direction = np.array(track.direction, copy=True)
        if axis < 3:
            start[axis] += step
        else:
            coordinates = np.array(state[3:5], copy=True)
            coordinates[axis - 3] += step
            direction = chart.direction(*coordinates)
        visible_length = track.visible_length_mm
        if clip_to_water:
            resolved = resolve_range_clipped_track(
                light.wall.optics.layout.water, start, direction, float(state[5]), starts_at_boundary=False,
                inset_mm=0.5, tolerance_mm=1e-6
            )
            if resolved is None:
                raise ValueError("Molecular pose probe has no valid water segment")
            visible_length = resolved.visible_length_mm
        emission = build_nodes(
            start_position_mm=start, direction=direction.copy(), visible_length_mm=visible_length,
            beta_at_distance=track.beta_at_distance, flight_time_at_distance=track.flight_time,
            intensity=track.intensity, primary_normalization=reference.primary_normalization,
            start_time_ns=track.start_time_ns, quadrature=reference.quadrature,
            spectral_settings=reference.spectral_settings, quantum_efficiency=reference.quantum_efficiency,
            boundary=reference.boundary, spectral_table=reference.spectral_table, retain_emission=True,
            angular_order=model.molecular_angular_order
        )
        trial = reference.molecular.predict(emission, active, refined=True, timing=True)
        if (trial.timing_node_charge is None or trial.timing_node_charge.shape != base_mass.shape):
            raise ValueError("Molecular pose changed its timing layout")
        if clip_to_water or not NATIVE_INITIALIZER:
            trial_mass, trial_time = trial.timing_node_charge, trial.timing_node_time_ns
            if (light.wall.optics.profile.name in ("WCTE", "IWCD") and reference.molecular.two_node_timing):
                from .molecular_tangent_alignment import align

                trial_mass, trial_time, merged = align(base_mass, center.timing_node_time_ns, trial_mass, trial_time)
                model.molecular_pose_alignment_count = (getattr(model, "molecular_pose_alignment_count", 0) + merged)
        charge[:, axis] = (trial.charge - center.charge) / step
        mass[:, :, axis] = ((trial.timing_node_charge if NATIVE_INITIALIZER and not clip_to_water else trial_mass) -
                            base_mass) / step
        clock[:, :, axis] = (
            time_difference(
                center.timing_node_time_ns,
                (trial.timing_node_time_ns if NATIVE_INITIALIZER and not clip_to_water else trial_time), base_mass,
                (trial.timing_node_charge if NATIVE_INITIALIZER and not clip_to_water else trial_mass)
            ) / step
        )
    model.complete_molecular_pose_cpu_s = time.process_time() - started
    result = (charge, mass, clock)
    model.complete_molecular_pose_tangents = result
    return result

# Stable implementation binding for scoped derivative policies.
physical_derivatives = derivatives
