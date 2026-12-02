"""Build and cache global track hypotheses for one observed event."""

from licketyfit import NATIVE_INITIALIZER

from collections import OrderedDict
from copy import copy
from dataclasses import replace
import numpy as np
from ..trajectory.straight_extent import resolve_range_clipped_track
from ..trajectory.path_factory import PathFactory
from ..physics.secondary_electrons.electron_backend import ElectronYieldTable
from ..physics.rayleigh.molecular_nodes import InteractionQuadrature
from .curved_objective import CurvedObjective

class CurvedEvaluator:
    def __init__(
        self, optics, event, chart, derivative_backend, *, starts_at_boundary=False, range_limits=None,
        time_limits=(-10.0, 15.0), model_cache_size=18, source_statistics=None, angular_order=None, modes_per_plane=None
    ):
        self.optics, self.event, self.chart = optics, event, chart
        self.derivative_backend = derivative_backend
        self.starts_at_boundary = bool(starts_at_boundary)
        self.range_limits, self.time_limits = range_limits, time_limits
        self.maximum_models = int(model_cache_size)
        self.models = OrderedDict()
        self.molecular_override = None
        self.molecular_reference_only = False
        self.active = np.flatnonzero(event.charge > 0.0).astype(np.int32)
        if getattr(event, "requires_all_source_channels", False):
            self.active = np.arange(len(event.charge), dtype=np.int32)
        self.last_model_build_error = None
        self.last_pose, self.last_model = None, None
        self.interior_rayleigh = None
        self.source_statistics, self.angular_order = source_statistics, angular_order
        self.paths = (
            optics.paths if modes_per_plane is None else PathFactory(
                modes_per_plane=modes_per_plane, grid_points=optics.paths.grid, mcs_enabled=optics.paths.mcs_enabled
            )
        )

    def probe(self, molecular):
        """Give a derivative probe its own cache and a fixed molecular field.

        Such a probe must never enter the complete likelihood's model cache. Every accepted-trial score continues to
        rebuild molecular transport.
        """
        probe = copy(self)
        probe.models = OrderedDict()
        probe.last_pose, probe.last_model = None, None
        probe.molecular_override = molecular
        return probe

    def resolve(self, parameters):
        """Resolve initial range independently of visible in-water length."""
        values = np.asarray(parameters, dtype=np.float64).reshape(7)
        if np.any(~np.isfinite(values)) or values[5] <= 0.0:
            return None
        direction = self.chart.direction(values[3], values[4])
        if direction is None or not self.optics.layout.water.contains(values[:3], tolerance_mm=1e-5):
            return None
        if (self.range_limits is not None and not self.range_limits[0] <= values[5] <= self.range_limits[1]):
            return None
        if (self.time_limits is not None and not self.time_limits[0] <= values[6] <= self.time_limits[1]):
            return None
        return resolve_range_clipped_track(
            self.optics.layout.water, values[:3], direction, values[5], starts_at_boundary=self.starts_at_boundary,
            inset_mm=0.5, tolerance_mm=1e-6
        )

    def model(self, parameters, loss_coordinate=None, *, endpoint_mm=None):
        """A clock change reuses optics; every other coordinate remains exact."""
        values = np.asarray(parameters, dtype=np.float64).reshape(7)
        if endpoint_mm is not None:
            if not np.isfinite(endpoint_mm) or not 0 < endpoint_mm <= values[5]:
                return None
            if loss_coordinate is not None:
                raise ValueError("The muon stopping-fluctuation law does not describe absorption")
        # Bend and clock searches often request the same global pose in a row. Its geometry has already passed
        # resolve(), so only the independent clock bounds need checking. The key uses exact coordinates, not bins.
        clock = values[6]
        if not np.isfinite(clock):
            return None
        if (self.time_limits is not None and not self.time_limits[0] <= clock <= self.time_limits[1]):
            return None
        pose = tuple(values[:6]) + (loss_coordinate, endpoint_mm)
        if pose == self.last_pose:
            return self.last_model
        track = self.resolve(parameters)
        if track is None:
            return None
        if endpoint_mm is not None:
            visible = min(track.visible_length_mm, endpoint_mm)
            track = replace(track, visible_length_mm=visible, endpoint=track.start + visible * track.direction)
        energy = self.optics.material.range_mm_to_energy(track.full_range_mm)
        key = tuple(
            map(float, np.r_[track.start, track.direction, track.visible_length_mm, track.full_range_mm, energy])
        ) + (loss_coordinate, endpoint_mm)
        cached = self.models.pop(key, None)
        if (cached is None):
            try:
                track = self.optics.track(track, refined=True)
                if endpoint_mm is not None:
                    track = replace(track, endpoint_mm=float(endpoint_mm))
                reference_model = self.optics.reference[True]
                if (self.optics.profile.name == "IWCD" and self.angular_order is not None and self.angular_order >= 8):
                    reference_model = copy(reference_model)
                    reference_model.molecular = copy(reference_model.molecular)
                    reference_model.molecular.timing_bins = 256
                    reference_model.molecular.two_node_timing = False
                if (
                    self.angular_order is None and self.source_statistics is not None
                    and self.source_statistics.fast_iwcd
                ):
                    reference_model = copy(reference_model)
                    reference_model.quadrature = InteractionQuadrature(3, 24, 4)
                if self.angular_order == 2:
                    reference_model = copy(reference_model)
                    reference_model.quadrature = InteractionQuadrature(3, 6, 4)
                if loss_coordinate is not None:
                    track = replace(track, loss_coordinate=float(loss_coordinate))
                    if self.source_statistics is None:
                        raise ValueError("A loss coordinate requires the shared source law")
                    reference_model = copy(reference_model)
                    reference_model.electrons = copy(reference_model.electrons)
                    table = self.source_statistics.polar.fields(track.energy_range_mm, float(loss_coordinate))[0]
                    reference_model.electrons.table = ElectronYieldTable(*table)
                    if hasattr(self.source_statistics.polar, "conditional_absorption"):
                        reference_model.electrons.absorption = (
                            self.source_statistics.polar.conditional_absorption(
                                track.energy_range_mm, float(loss_coordinate)
                            )
                        )
                transport_order = self.angular_order
                if NATIVE_INITIALIZER and transport_order is None and getattr(
                    self.optics, "interior_rayleigh_proposal", False
                ):
                    if self.interior_rayleigh is None:
                        water, length = self.optics.layout.water, track.visible_length_mm
                        margin = 2. * self.paths.radiation_length
                        ending = track.start_mm + length * track.direction
                        self.interior_rayleigh = (
                            water.contains(track.start_mm, extra_margin_mm=margin)
                            and water.contains(ending, extra_margin_mm=margin)
                        )
                    if self.interior_rayleigh:
                        # Both quadratures split at the same acrylic and wall
                        # intersections. Only the order inside a panel changes.
                        transport_order = 2
                scale = self.optics.profile.refined_light_scale
                molecular = ({} if self.molecular_override is None else self.molecular_override)
                reference_cells = None if self.molecular_reference_only else self.optics.cells(
                    track, refined=True, straight=True
                )
                reference = reference_model.predict(
                    track, reference_cells, self.active, pe_scale=scale, angular_order=transport_order,
                    frozen_molecular=molecular, molecular_only=self.molecular_reference_only
                )
                fixed = self.paths.fixed_state(track)
                cached = CurvedObjective(
                    track, fixed, reference, self.optics.cells(track, refined=True), self.optics.primary(fixed),
                    reference_model.electrons, self.paths, self.optics.boundary, self.optics.neighbors, self.event,
                    self.derivative_backend, pe_scale=scale,
                    event_mean=self.optics.profile.charge_normalization == "event_mean"
                )
                cached.fast_full_gradient = ((self.optics.compiler.fused_arithmetic) if NATIVE_INITIALIZER else (
                    self.optics.compiler.fused_arithmetic
                    and not getattr(self.event, "requires_all_source_channels", False)
                ))
                cached.molecular = molecular
                cached.molecular_reference_model = reference_model
                cached.molecular_angular_order = transport_order
            except (ValueError, FloatingPointError) as error:
                self.last_model_build_error = f"{type(error).__name__}: {error}"
                return None
            if len(self.models) >= self.maximum_models:
                self.models.popitem(last=False)
        self.models[key] = cached
        # This entry is now the most recently used model. Repeated returns above preserve the existing eviction order
        # and all numerical values.
        self.last_pose, self.last_model = pose, cached
        return cached
