"""Positive optical components for the final energy/source fit.

The remaining electron amplitude is linear: fixed light + amplitude times electron light. Keeping that split allows
accurate one-dimensional numerical integration over brightness, instead of adding another fitted parameter.
"""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from ..physics.cherenkov.source_normalization import normalize_sources
from ..physics.cherenkov.primary_spectrum import primary_timing_sources
from .component_mixture import MolecularReference

class PhysicalLight:
    def __init__(
        self, model, bends, loss, azimuth, source_coordinates, anchor, fields, wall, *, t0=0.0, literal=False,
        electron_timing_bins=None, primary_timing_bins=None, retain_all_wall=False, source_parameters=None,
        pack_electron_timing=True, background=None
    ):
        self.model, self.event = model, model.event
        if not NATIVE_INITIALIZER:
            self.frozen_background = background is not None
            self.background = background
        self.bends = np.asarray(bends)
        self.loss, self.azimuth, self.source_coordinates = (loss, azimuth, source_coordinates)
        self.anchor, self.fields, self.wall = anchor, fields, wall
        self.source_parameters = source_parameters
        self.t0, self.literal = float(t0), bool(literal)
        default_bins = 64 if fields.statistics.fast_iwcd else 128
        self.primary_timing_bins = ((0 if literal else default_bins)
                                    if primary_timing_bins is None else primary_timing_bins)
        self.norm = model.pe_scale
        self.path = model.path(bends)
        primary, primary_time, _, _ = model.direct(self.path)
        electron, nodes, times, cells = model.electron_prediction(bends, self.path)
        self.cells = cells
        source, _ = model.electrons.source_geometry(model.track, cells, self.path)
        self.sources = source
        # Resolve every PMT for the angular field; retain the already normalized active timing columns, matching their
        # independently integrated total.
        key = tuple(np.round(bends, 10))
        raw_nodes = model.electron_nodes.get(key)
        if raw_nodes is None:
            raw_nodes, _ = model.electrons.backend.sources(
                model.electrons.receivers, source, model.electrons.table, model.electrons.settings,
                model.electrons.absorption
            )
        raw_nodes = normalize_sources(raw_nodes, electron)
        raw_nodes[:, model.active] = nodes
        receiver = model.electrons.receivers.position
        cosine, x, y, _, _ = fields.ray_coordinates(source.position, source.tangent, receiver, anchor)
        range_mm = model.track.energy_range_mm
        change_weight = (
            np.expm1(fields.azimuth_log_weight(range_mm, loss, azimuth, cosine, x, y))
            if np.any(azimuth) else np.zeros_like(raw_nodes)
        )
        longitudinal = fields.statistics.longitudinal_weights(range_mm, loss, model.cells.arrays(), cells.arrays())
        change_weight = longitudinal[:, None] * change_weight + (longitudinal[:, None] - 1.0)
        change_weight = fields.apply(
            change_weight, cosine, cells.centre_mm, range_mm, loss, source_coordinates, offset=True,
            parameters=source_parameters
        )
        self.direct_nodes = raw_nodes
        self.direct_weight = 1.0 + change_weight
        self.direct_geometry = (cosine, x, y)
        self.direct_light = raw_nodes * self.direct_weight
        difference = raw_nodes * change_weight
        change = difference.sum(0)
        self.delta = np.array(electron, copy=True) + change
        nodes = nodes + difference[:, model.active]
        reference = model.reference
        if isinstance(reference, MolecularReference):
            self.raw_charge = primary + electron + change + reference.scattered.charge
            self.raw_timing = self.raw_charge.copy()
            reference_wall = 0.
            scattered_mass = reference.scattered.timing_node_charge
            if scattered_mass is None:
                scattered_mass = np.empty((0, len(model.active)))
                scattered_time = scattered_mass
            else:
                scattered_mass = np.where(np.isfinite(scattered_mass) & (scattered_mass > 0.), scattered_mass, 0.)
                scattered_time = np.where(scattered_mass > 0., reference.scattered.timing_node_time_ns, np.inf)
        else:
            primary_change = primary - reference.primary_charge
            self.raw_charge = reference.charge - reference.electron_charge + primary_change + electron
            self.raw_charge += change
            self.raw_timing = reference.timing_charge - reference.electron_charge + primary_change + electron
            self.raw_timing += change
            reference_wall = reference.reflection_charge
            indirect_start = 1 + len(nodes)
            scattered_mass = reference.arrivals.base_mass[indirect_start:]
            scattered_time = reference.arrivals.base_time[indirect_start:]
        spectral = self.path["primary_spectrum"]
        primary_nodes, primary_times = primary_timing_sources(
            spectral["mu"], spectral["time_ns"], model.primary_indices, model.active, len(primary),
            primary[model.active]
        )
        self.start = len(primary_nodes)
        self.stop = self.start + len(nodes)
        self.mu = np.ascontiguousarray(np.concatenate((primary_nodes, nodes, scattered_mass)))
        self.times = np.ascontiguousarray(np.concatenate((primary_times, times, scattered_time))) + self.t0
        frozen = not NATIVE_INITIALIZER and background is not None
        self.primary_wall = (
            background.primary_wall if frozen else wall.primary(
                model, self.path, factor=2 if literal else 1, subdivisions=4 if literal else 2,
                sigma_cut=40.0 if literal else 12.0, tail_fraction=0.0 if retain_all_wall else 1e-18
            )
        )
        wall_charge = self.primary_wall[0]
        self.raw_charge += wall_charge - reference_wall
        self.raw_timing += wall_charge - reference_wall
        electron_charge, illumination, incident = ((
            background.electron_wall_charge, background.electron_wall_illumination, background.electron_wall_incident
        ) if frozen else self.electron_wall(longitudinal))
        self.electron_wall_charge = electron_charge
        self.electron_wall_illumination, self.electron_wall_incident = (illumination, incident)
        if electron_timing_bins is None:
            electron_timing_bins = 0 if literal else default_bins
        self.electron_timing_bins = electron_timing_bins
        self.raw_charge += electron_charge
        self.raw_timing += electron_charge
        self.delta += electron_charge
        self.direct_stop = self.stop
        self.electron_timing_packed = bool(pack_electron_timing)
        if not NATIVE_INITIALIZER:
            self.electron_wall_moments = None
        # Range/loss derivative probes consume uncompressed wall illumination and its receiving operator. Their
        # navigation metric also uses the reflected pool directly, so packing these discarded timing atoms would
        # duplicate work. Every scored likelihood keeps them.
        if pack_electron_timing:
            # The inner model keeps weak-light fields at its anchor. Clock shifts still move every photon; the outer
            # model rebuilds them.
            if frozen:
                rows = slice(background.direct_stop, background.stop)
                wall_nodes = background.mu[rows]
                wall_times = background.times[rows] - background.t0 + self.t0
            elif NATIVE_INITIALIZER:
                wall_nodes, wall_times = wall.electron_timing(
                    illumination, incident + self.t0, model.active, bins=electron_timing_bins
                )
            else:
                cache = getattr(self.event, "requires_all_source_channels",
                                False) or getattr(self.event, "fast_return_timing", False)
                result = wall.electron_timing(
                    illumination, incident + self.t0, model.active, bins=electron_timing_bins, cache_moments=cache,
                    readout=self.event if cache else None
                )
                wall_nodes, wall_times = result[:2]
                if cache:
                    self.electron_wall_moments = result[2]
            self.mu = np.ascontiguousarray(np.concatenate((self.mu[:self.stop], wall_nodes, self.mu[self.stop:])))
            self.times = np.ascontiguousarray(
                np.concatenate((self.times[:self.stop], wall_times, self.times[self.stop:]))
            )
            self.stop += len(wall_nodes)
        if model.event_total_pe is not None:
            # Navigation uses this approximate scale. The selected likelihood separately solves the expected selected
            # analog charge at every integrated amplitude, including its implicit derivative.
            self.norm = self.event.charge.sum() / max(self.raw_charge.sum(), 1e-30)
        if min(self.raw_charge.min(), self.delta.min()) < -1e-10:
            raise ValueError("Negative physical optical component")

    def electron_wall(self, longitudinal):
        """Transport the same weighted electron source toward grouped wall patches."""
        model, source = self.model, self.sources
        grouped = getattr(self.wall, "electron_grouped", self.wall.grouped)
        if not NATIVE_INITIALIZER:
            rows = getattr(self.wall, "electron_geometry_rows", slice(None))
        cosine, x, y, distance, ray = self.fields.ray_coordinates(
            source.position, source.tangent, ((grouped.position_mm) if NATIVE_INITIALIZER else
                                              (grouped.position_mm[rows])), self.anchor
        )
        signed = np.einsum(
            "spi,pi->sp", ray, ((grouped.outward_normal) if NATIVE_INITIALIZER else (grouped.outward_normal[rows]))
        )
        incidence = (
            self.wall.electron_incidence(signed)[0]
            if hasattr(self.wall, "electron_incidence") else np.maximum(signed, 0.0)
        )
        table = model.electrons.table
        kinetic, mu, values = table.energy_mev, table.cosine, table.yield_density
        energy = source.energy_mev
        lower_energy = np.clip(np.searchsorted(kinetic, energy) - 1, 0, len(kinetic) - 2)
        energy_weight = (np.clip(energy, kinetic[0], kinetic[-1]) -
                         kinetic[lower_energy]) / np.diff(kinetic)[lower_energy]
        clipped = np.clip(cosine, mu[0], mu[-1])
        lower_angle = np.clip(np.searchsorted(mu, clipped) - 1, 0, len(mu) - 2)
        angle_weight = (clipped - mu[lower_angle]) / np.diff(mu)[lower_angle]
        row = lower_energy[:, None]
        density = (1 - energy_weight[:, None]) * ((1 - angle_weight) * values[row, lower_angle] +
                                                  angle_weight * values[row, lower_angle + 1])
        density += energy_weight[:, None] * ((1 - angle_weight) * values[row + 1, lower_angle] +
                                             angle_weight * values[row + 1, lower_angle + 1])
        range_mm = model.track.energy_range_mm
        if np.any(self.azimuth):
            density *= np.exp(self.fields.azimuth_log_weight(range_mm, self.loss, self.azimuth, cosine, x, y))
        density = self.fields.apply(
            density, cosine, self.cells.centre_mm, range_mm, self.loss, self.source_coordinates,
            parameters=self.source_parameters
        )
        settings = model.electrons.settings
        radius, reference = settings.aperture_mm, settings.reference_radius_mm
        solid_angle = 1 - reference / np.sqrt(reference * reference + radius * radius)
        far_field = (radius * radius / (2 * solid_angle * np.maximum(distance * distance, 1e-30)))
        weight = settings.intensity * settings.yield_scale * source.width_cm[:, None]
        weight *= longitudinal[:, None]
        illumination = (
            weight * density * far_field * incidence * grouped.area_mm2[((None) if NATIVE_INITIALIZER else
                                                                         (None, rows))]
        )
        if not NATIVE_INITIALIZER:
            expand = getattr(self.wall, "electron_geometry_expand", slice(None))
            illumination, distance, incidence = (illumination[:, expand], distance[:, expand], incidence[:, expand])
            if getattr(self.wall, "albedo_table", None) is not None:
                returned = grouped.surface_code == 3
                illumination[:, returned] *= self.wall.incidence_response(incidence[:, returned])[0]
        illumination *= np.exp(-distance / self.wall.optics.profile.reflection_optics.absorption_length_mm)
        incident = source.time_ns[:, None] + distance * grouped.group_time_per_mm
        charge = illumination.sum(0) @ grouped.transfer
        return charge, illumination, incident

    def charge_mean(self, amplitude):
        return np.maximum(
            np.maximum(self.raw_charge + (amplitude - 1) * self.delta, 0.0) * self.norm, self.model.charge_floor
        )
