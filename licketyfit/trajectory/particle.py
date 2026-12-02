"""Physical state shared by muon, pion, kaon and proton hypotheses.

``full_range_mm`` sets initial energy. ``visible_length_mm`` is the portion before the first water exit, or the full
Cherenkov range for a contained track. ``endpoint_mm`` is independent of the energy-setting range in absorption mode. No
light or scattering is extrapolated beyond that abrupt endpoint. A fitted muon loss coordinate uses the separately
calibrated muon fluctuation law.
"""

from dataclasses import dataclass
import numpy as np
from ..physics.energy_loss.flight_time import integrated_flight_time
from ..physics.energy_loss.material import LIGHT_SPEED_MM_PER_NS
from ..physics.energy_loss.energy_fluctuations import energy_profile

@dataclass(frozen=True)
class ParticleTrack:
    start_mm: np.ndarray
    direction: np.ndarray
    visible_length_mm: float
    full_range_mm: float
    initial_energy_mev: float
    material: object
    start_time_ns: float = 0.0
    phase_index: float = 1.344
    intensity: float = 18.0
    mean_range_mm: float | None = None
    range_coordinate_scale: float = 1.0
    loss_coordinate: float | None = None
    endpoint_mm: float | None = None

    @property
    def path_length_mm(self):
        """Scattering support, before the detector's separate water clipping."""
        return self.full_range_mm if self.endpoint_mm is None else self.endpoint_mm

    @property
    def energy_range_mm(self):
        """Mean loss coordinate, including the original inverse-table rounding.

        The final model maps its realized range to this mean range. They are nominally equal here, but a KE/range
        interpolation round trip can differ by a few ulps; retaining both preserves numerical behavior.
        """
        return self.full_range_mm if self.mean_range_mm is None else self.mean_range_mm

    @property
    def initial_beta(self):
        """The seed's original initial-speed expression, in its original order."""
        mass = self.material.mass_mev
        return np.sqrt(1.0 - (mass / (self.initial_energy_mev + mass))**2)

    @property
    def velocity_mm_ns(self):
        return self.initial_beta * LIGHT_SPEED_MM_PER_NS

    def energy_at_distance(self, distance_mm):
        if self.loss_coordinate is not None:
            distance, kinetic, _, _, _ = self.loss_profile
            return np.interp(
                np.asarray(distance_mm, dtype=float), distance, kinetic, left=kinetic[0], right=kinetic[-1]
            )
        distance = (np.asarray(distance_mm, dtype=np.float64) * self.range_coordinate_scale)
        remaining = np.maximum(self.energy_range_mm - distance, 0.0)
        return np.interp(remaining, self.material.visible_range_mm, self.material.kinetic_energy_mev)

    def beta_at_distance(self, distance_mm):
        energy = np.asarray(self.energy_at_distance(distance_mm), dtype=np.float64)
        gamma = 1.0 + energy / self.material.mass_mev
        return np.sqrt(np.clip(1.0 - 1.0 / np.maximum(gamma * gamma, 1.0), 1e-15, 1.0))

    def flight_time(self, distance_mm):
        clock_range, clock = self.clock_table
        return integrated_flight_time(
            np.asarray(distance_mm, dtype=np.float64), clock_range, clock, float(self.energy_range_mm),
            float(self.range_coordinate_scale)
        )

    @property
    def loss_profile(self):
        return energy_profile(float(self.energy_range_mm), float(self.loss_coordinate))

    @property
    def clock_table(self):
        if self.loss_coordinate is not None:
            return self.loss_profile[2:4]
        return (getattr(self.material, "clock_range_mm", self.material.visible_range_mm), self.material.clock_ns)

    @property
    def stopping_table(self):
        if self.loss_coordinate is not None:
            _, kinetic, _, _, stopping = self.loss_profile
            return kinetic[::-1], stopping[::-1]
        return self.material.kinetic_energy_mev, self.material.stopping_mev_per_mm

    def raw_cone_roots(self, receivers):
        """Constant-initial-angle roots used to select the cone-scan support."""
        cosine = np.clip(1.0 / (self.initial_beta * self.phase_index), -1.0, 1.0)
        sine = np.sqrt(max(1e-15, 1.0 - cosine**2))
        cotangent = cosine / sine
        receivers = np.asarray(receivers, dtype=np.float64)
        dx, dy, dz = (receivers[:, axis] - self.start_mm[axis] for axis in range(3))
        parallel = (self.direction[0] * dx + self.direction[1] * dy + self.direction[2] * dz)
        squared = dx * dx + dy * dy + dz * dz
        roots = np.empty(len(receivers), dtype=np.float64)
        off_axis = squared > parallel * parallel
        roots[off_axis
              ] = parallel[off_axis] - cotangent * np.sqrt(squared[off_axis] - parallel[off_axis] * parallel[off_axis])
        roots[~off_axis] = parallel[~off_axis]
        return roots
