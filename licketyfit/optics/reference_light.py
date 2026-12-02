"""The straight reference used by seeding and each global curved hypothesis.

This is the one place where the four optical components are combined. Within a local bend fit the molecular and
reflected fields stay fixed. The curved model replaces primary light and transfers electron-light changes relative to
its zero-bend field; see ``component_mixture.py``.
"""

import numpy as np
from ..readout.arrival_prediction import ArrivalPrediction
from .component_mixture import ReferenceLight, MolecularReference
from ..physics.rayleigh.molecular_nodes import build_nodes
from ..physics.cherenkov.seed_primary import make_seed_primary
from ..physics.cherenkov.seed_primary import prepare_paths
from ..physics.reflections.reflection_model import ReflectedLight

class ReferenceLightModel:
    def __init__(
        self, receivers, acceptance, cone_scan, electrons, molecular, reflection, survival, photon_boundary, quadrature,
        spectral_settings, quantum_efficiency, spectral_table, *, primary_normalization, endpoint_aperture_mm, refined,
        reflection_in_charge=True
    ):
        self.receivers, self.cone_scan = receivers, cone_scan
        self.primary = make_seed_primary(acceptance)
        self.electrons, self.molecular, self.reflection = (electrons, molecular, reflection)
        self.survival, self.boundary = survival, photon_boundary
        self.quadrature, self.spectral_settings = quadrature, spectral_settings
        self.quantum_efficiency, self.spectral_table = (quantum_efficiency, spectral_table)
        self.primary_normalization = float(primary_normalization)
        self.endpoint_aperture_mm = float(endpoint_aperture_mm)
        self.refined = bool(refined)
        self.reflection_in_charge = reflection_in_charge

    def predict(
        self, track, cells, active, *, pe_scale, coordinate_scale=None, need_times=True, angular_order=None,
        frozen_molecular=None, molecular_only=False
    ):
        """Evaluate geometry at t0=0; the likelihood profiles a common time shift.

        ``active`` is the event's observed charge support. It limits source timing work, while every PMT contributes to
        the charge likelihood. Cells have already been clipped to the visible straight water path.
        """
        receivers, material = self.receivers, track.material
        if coordinate_scale is None:
            coordinate_scale = track.range_coordinate_scale
        position, normal = receivers.position, receivers.normal
        direction = np.asarray(track.direction, dtype=np.float64).copy()
        direction /= np.linalg.norm(direction)
        raw_roots = track.raw_cone_roots(position)
        weights, roots, energy = (np.zeros(len(position)) for _ in range(3))
        selected = np.flatnonzero(raw_roots > -200.0)
        if selected.size:
            weights[selected], roots[selected], energy[selected] = (
                self.cone_scan.locate(
                    position[selected], track.start_mm, direction, track.visible_length_mm, track.energy_range_mm,
                    coordinate_scale=coordinate_scale, loss_coordinate=track.loss_coordinate
                )
            )
        primary, _ = self.primary(
            position, normal, raw_roots, weights, roots, energy, np.ascontiguousarray(track.start_mm, dtype=np.float64),
            direction, receivers.module_type, receivers.relative_efficiency, *track.stopping_table,
            self.primary_normalization, 60.0, 0, self.endpoint_aperture_mm, track.visible_length_mm, track.phase_index,
            material.mass_mev, track.intensity, track.start_time_ns, track.velocity_mm_ns, 299.792458, False, 0.02, True
        )
        if not molecular_only:
            electron, electron_mass, electron_time = self.electrons.straight(
                track, cells, active, need_times=need_times
            )
        beta, photon_distance, source_distance = prepare_paths(
            position, track.start_mm, direction, raw_roots, weights, roots, energy, track.visible_length_mm,
            material.mass_mev, track.initial_beta
        )
        survival, group_index = self.survival(beta, photon_distance)
        primary = primary * survival
        scattered = None
        if self.molecular is None:
            total = primary + electron
        elif frozen_molecular is not None and "field" in frozen_molecular:
            scattered = frozen_molecular["field"]
        else:
            emission = build_nodes(
                start_position_mm=track.start_mm, direction=direction.copy(), visible_length_mm=track.visible_length_mm,
                beta_at_distance=track.beta_at_distance, flight_time_at_distance=track.flight_time,
                intensity=track.intensity, primary_normalization=self.primary_normalization,
                start_time_ns=track.start_time_ns, quadrature=self.quadrature, spectral_settings=self.spectral_settings,
                quantum_efficiency=self.quantum_efficiency, boundary=self.boundary, spectral_table=self.spectral_table,
                retain_emission=True, angular_order=angular_order
            )
            scattered = self.molecular.predict(emission, active, refined=self.refined, timing=need_times)
            if frozen_molecular is not None:
                frozen_molecular["field"] = scattered
        if molecular_only:
            return MolecularReference(primary, active, scattered)
        if scattered is not None:
            total = primary + electron + scattered.charge
        reflected = (
            self.reflection.predict(track, active, coordinate_scale=coordinate_scale)
            if self.reflection is not None else ReflectedLight(
                np.zeros_like(primary), np.empty(0), np.empty(0), np.empty((len(active), 0), dtype=np.float32),
                np.empty((len(active),
                          0), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            )
        )
        timing_total = total + reflected.charge
        total = timing_total if self.reflection_in_charge else total
        if np.any(~np.isfinite(total)) or np.any(total < 0.0):
            raise FloatingPointError("Nonphysical straight optical prediction")
        if not need_times:
            return ReferenceLight(total, timing_total, primary, electron, None)

        direct_time = (
            track.start_time_ns + track.flight_time(source_distance[active]) +
            group_index[active] * photon_distance[active] / 299.792458
        )
        # Preserve the original column-normalization arithmetic. A source decomposition must carry the same aggregate
        # used by charge.
        summed = np.sum(electron_mass, axis=0)
        factor = np.divide(electron[active], summed, out=np.zeros_like(summed), where=summed > 0.0)
        electron_mass *= factor[None, :]
        electron_time = np.where(electron_mass > 0.0, electron_time, np.inf)
        masses = [primary[active][None, :], electron_mass]
        times = [direct_time[None, :], electron_time]
        if scattered is not None and scattered.timing_node_charge is not None:
            mass = np.asarray(scattered.timing_node_charge, dtype=np.float64)
            mass = np.where(np.isfinite(mass) & (mass > 0.0), mass, 0.0)
            time = np.where(mass > 0.0, scattered.timing_node_time_ns, np.inf)
            masses.append(mass)
            times.append(time)
        # The frozen seed stores all source rows at single precision. The final model deliberately retains double
        # precision. Promotion in the seed response must occur after this historical storage rounding.
        precision = np.float64 if self.refined else np.float32
        arrivals = ArrivalPrediction(
            np.ascontiguousarray(active, dtype=np.int32), np.ascontiguousarray(np.vstack(masses), dtype=precision),
            np.ascontiguousarray(np.vstack(times),
                                 dtype=precision), float(pe_scale), reflected.incident_mass, reflected.incident_time_ns,
            reflected.transfer, reflected.flight_time_ns, reflected.minimum_delay_ns, reflected.maximum_delay_ns
        )
        return ReferenceLight(total, timing_total, primary, electron, arrivals, reflected.charge)
