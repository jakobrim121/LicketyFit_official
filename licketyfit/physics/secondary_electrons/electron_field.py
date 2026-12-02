"""Connect electron-production quadrature to the common optical backend.

The path supplies source positions and directions; the yield table supplies the light per muon path length. Detector
receivers and water absorption are separate inputs. This module introduces no extra fitted electron amplitude.
"""

from dataclasses import replace
import numpy as np
from ..energy_loss.material import LIGHT_SPEED_MM_PER_NS
from ...trajectory.path_interpolation import (
    sample_positions, sample_state, sample_position_derivatives, sample_state_derivatives
)
from .electron_backend import (ElectronSources, ElectronSourceDerivatives, StraightElectronClock)
from .electron_cells import constrain_cells
from ..cherenkov.source_normalization import normalize_sources

class ElectronField:
    def __init__(
        self, backend, receivers, table, settings, absorption, acceptance_table, *,
        straight_time_per_mm=1.384730463081079 / LIGHT_SPEED_MM_PER_NS
    ):
        self.backend, self.receivers = backend, receivers
        self.table, self.settings, self.absorption = table, settings, absorption
        self.acceptance_table = acceptance_table
        self.straight_time_per_mm = float(straight_time_per_mm)

    def selected_receivers(self, indices):
        r = self.receivers
        return replace(
            r, position=np.ascontiguousarray(r.position[indices]), normal=np.ascontiguousarray(r.normal[indices]),
            module_type=np.ascontiguousarray(r.module_type[indices])
        )

    def selected(self, indices):
        return ElectronField(
            self.backend, self.selected_receivers(indices), self.table, self.settings, self.absorption,
            self.acceptance_table, straight_time_per_mm=self.straight_time_per_mm
        )

    def straight(self, track, cells, active, *, need_times=True):
        """Direct electron charge and its source-resolved arrival measure."""
        if self.backend is None:
            return self.empty(active)
        centres, widths, energy, _ = cells.arrays()
        columns = np.full(len(self.receivers.position), -1, dtype=np.int32)
        columns[active] = np.arange(len(active), dtype=np.int32)
        lower = track.start_mm + (centres - 5 * widths)[:, None] * track.direction
        upper = track.start_mm + (centres + 5 * widths)[:, None] * track.direction
        clock = StraightElectronClock(
            track.start_time_ns, track.velocity_mm_ns, 0.0, track.phase_index, LIGHT_SPEED_MM_PER_NS, False, columns,
            len(active), bool(need_times), track.flight_time(centres), self.straight_time_per_mm, bool(need_times)
        )
        charge, _, mass, times = self.backend.straight(
            self.receivers, centres, widths, energy, track.start_mm, track.direction, np.ascontiguousarray(lower),
            np.ascontiguousarray(upper), self.table, self.settings, self.absorption, clock, self.acceptance_table
        )
        return charge, mass, times

    @staticmethod
    def source_geometry(track, cells, path, *, derivatives=False):
        """The same cell labels serve the charge and first-arrival models.

        Derivative interpolation deliberately retains its weighted-endpoint arithmetic. It can round differently from
        the value-only interpolator; changing that arithmetic would change the supplied optimizer's scores.
        """
        centres, widths, energy, _ = cells.arrays()
        lower_distance, upper_distance = centres - 5 * widths, centres + 5 * widths
        if derivatives:
            position, tangent, dp, dt = sample_state_derivatives(path, centres)
            lower, dl = sample_position_derivatives(path, lower_distance)
            upper, du = sample_position_derivatives(path, upper_distance)
            jacobian = ElectronSourceDerivatives(dp, dt, dl, du)
        else:
            position, tangent = sample_state(path, centres)
            lower, upper = sample_positions(path, lower_distance), sample_positions(path, upper_distance)
            jacobian = None
        sources = ElectronSources(
            position, tangent, lower, upper, np.ascontiguousarray(track.start_time_ns + track.flight_time(centres)),
            widths, energy
        )
        return sources, jacobian

    def curved(self, track, original_cells, path, boundary, active):
        """Evaluate a water-clipped path and match timing rows to its charge."""
        if self.backend is None:
            return (*self.empty(active), original_cells)
        cells = constrain_cells(original_cells, path, boundary, track.energy_at_distance)
        sources, _ = self.source_geometry(track, cells, path)
        if self.backend.native_sources:
            charge, raw, arrival = self.backend.resolved(
                self.receivers, sources, self.table, self.settings, self.absorption
            )
            self.last_source_rows = (path, raw)
            mass, times = raw[:, active], arrival[:, active]
        else:
            charge, _ = self.backend.curved(
                self.receivers, sources, self.table, self.settings, self.absorption, compute_time=False
            )
            mass, times = self.backend.sources(
                self.selected_receivers(active), sources, self.table, self.settings, self.absorption
            )
        mass = normalize_sources(mass, charge[active])
        times = np.ascontiguousarray(np.where(mass > 0.0, times, np.inf))
        return charge, mass, times, cells

    def empty(self, active):
        """An absent source has zero charge and no arrival rows."""
        return np.zeros(len(self.receivers.position)), np.empty((0, len(active))), np.empty((0, len(active)))

    def gradient(self, track, cells, path, active, *, resolved=False):
        """Interior path derivative; moving boundaries use full differences."""
        sources, derivatives = self.source_geometry(track, cells, path, derivatives=True)
        receivers = self.selected_receivers(active) if resolved else self.receivers
        return self.backend.gradient(
            receivers, sources, derivatives, self.table, self.settings, self.absorption, resolved=resolved
        )
