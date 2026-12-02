"""One-bounce blacksheet light with detector geometry prepared once.

Only illumination changes with the muon. The receiver transfer contains the surface openings, PMT aperture, angular
response and outgoing water loss. Keeping these two legs separate avoids rebuilding a detector-sized matrix during
minimization.
"""

from dataclasses import dataclass
import numpy as np
from .reflection_source import make_illumination
from .reflection_charge import ReflectionCharge

@dataclass(frozen=True)
class ReflectedLight:
    charge: np.ndarray
    incident_mass: np.ndarray
    incident_time_ns: np.ndarray
    transfer: np.ndarray
    flight_time_ns: np.ndarray
    minimum_delay_ns: np.ndarray
    maximum_delay_ns: np.ndarray

class ReflectionModel:
    def __init__(
        self, transfer, cone_scan, *, primary_normalization, absorption_length_mm, double_precision,
        primary_radius_mm=60.0
    ):
        self.transfer = transfer
        self.cone_scan = cone_scan
        self.normalization = float(primary_normalization)
        self.absorption_length_mm = float(absorption_length_mm)
        self.primary_radius_mm = float(primary_radius_mm)
        self.illuminate = make_illumination(double_precision=double_precision)
        self.charge = ReflectionCharge(transfer)

    def predict(self, track, active, *, coordinate_scale=None):
        """Return all-PMT charge and compact timing on observed PMTs.

        A patch is dropped only when its incident light is zero. This leaves the likelihood unchanged while avoiding a
        dense source-time expansion. Seed sources retain their original float32 rounding before promotion to float64 for
        accumulation.
        """
        transfer, material = self.transfer, track.material
        if coordinate_scale is None:
            coordinate_scale = track.range_coordinate_scale
        direction = np.asarray(track.direction, dtype=np.float64).copy()
        direction /= max(float(np.linalg.norm(direction)), 1e-30)
        weight, source, energy = self.cone_scan.locate(
            transfer.position_mm, track.start_mm, direction, track.visible_length_mm, track.energy_range_mm,
            coordinate_scale=coordinate_scale, loss_coordinate=track.loss_coordinate
        )
        clock_range, clock = track.clock_table
        incident, time = self.illuminate(
            transfer.position_mm, transfer.outward_normal, transfer.area_mm2,
            np.ascontiguousarray(track.start_mm,
                                 dtype=np.float64), direction, float(track.visible_length_mm), weight, source, energy,
            float(track.intensity), self.normalization, self.primary_radius_mm, float(track.phase_index),
            float(material.mass_mev), *track.stopping_table, clock_range, clock, float(track.energy_range_mm),
            float(track.start_time_ns), transfer.group_time_per_mm, self.absorption_length_mm
        )
        incident = np.ascontiguousarray(incident, dtype=np.float64)
        time = np.ascontiguousarray(time, dtype=np.float64)
        charge, _ = self.charge(incident, time)
        patches = np.flatnonzero(np.isfinite(incident) & (incident > 0.0))
        selected_transfer, selected_delay = transfer.selected(active, patches)
        return ReflectedLight(
            charge, incident[patches], time[patches], selected_transfer, selected_delay,
            np.ascontiguousarray(transfer.minimum_delay_ns[patches], dtype=np.float32),
            np.ascontiguousarray(transfer.maximum_delay_ns[patches], dtype=np.float32)
        )
