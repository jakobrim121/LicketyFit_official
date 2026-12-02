"""Build a particle's stochastic path from shared material-dependent arrays.

Range changes rebuild the loss/scattering state. Pose changes only attach a world frame. The cached state never contains
a detector pose, measured event or mutable optical result.
"""

from collections import OrderedDict
import numpy as np
from ..physics.multiple_scattering.scattering_basis import build_scattering_basis
from .kinematics import path_kinematics
from ..physics.multiple_scattering.residual_scattering import residual_covariance
from .curved_path import path_from_state, add_coefficient_derivatives
from .transverse_frame import checked_frame

class PathFactory:
    def __init__(self, *, modes_per_plane=4, grid_points=41, radiation_length_mm=360.8, mcs_enabled=True):
        self.modes = int(modes_per_plane)
        self.grid = int(grid_points)
        self.radiation_length = float(radiation_length_mm)
        self.mcs_enabled = mcs_enabled
        self.kinematic_cache = OrderedDict()

    def fixed_state(self, track, *, transverse_axes=(None, None)):
        """Attach vertex and transverse frame to an exact-range cache entry."""
        material = track.material
        key = (
            id(material), float(track.full_range_mm), float(track.energy_range_mm), float(track.range_coordinate_scale),
            float(track.phase_index), track.loss_coordinate, track.endpoint_mm
        )
        cached = self.kinematic_cache.pop(key, None)
        if cached is None:
            if self.modes and self.mcs_enabled:
                basis = build_scattering_basis(
                    track.path_length_mm, track.energy_at_distance, mass_mev=material.mass_mev,
                    phase_index=track.phase_index, radiation_length_mm=self.radiation_length,
                    modes_per_plane=self.modes, grid_points=self.grid
                ).arrays()
            else:
                # Keep the IWCD state coordinates while making all bends and residual displacements zero.
                distance = np.linspace(0.0, track.path_length_mm, self.grid)
                zeros = np.zeros((len(distance), self.modes))
                basis = (distance, zeros, zeros, zeros, np.zeros(self.modes))
            distance = basis[0]
            stopping = (
                -np.gradient(track.energy_at_distance(distance), distance, edge_order=2)
                if track.loss_coordinate is not None else None
            )
            state = path_kinematics(
                basis, track.energy_at_distance, lambda energy: (
                    stopping if stopping is not None else np.
                    interp(energy, material.kinetic_energy_mev, material.stopping_mev_per_mm)
                ), track.flight_time, mass_mev=material.mass_mev, phase_index=track.phase_index
            )
            state["residual_covariance"] = (
                residual_covariance(
                    state["s"], state["energy"], state["slope"][:, :self.modes], mass_mev=material.mass_mev,
                    radiation_length_mm=self.radiation_length
                ) if self.modes and self.mcs_enabled else np.zeros((len(distance), 2, 2))
            )
            # Retain the material object as well as its id, preventing reuse of an id while its kinematic arrays are
            # still cached.
            cached = material, state
            while len(self.kinematic_cache) >= 64:
                self.kinematic_cache.popitem(last=False)
        self.kinematic_cache[key] = cached
        direction, first, second = checked_frame(track.direction, *transverse_axes)
        state = dict(cached[1])
        state.update(
            start=np.ascontiguousarray(track.start_mm, dtype=np.float64), direction=np.ascontiguousarray(direction),
            e1=np.ascontiguousarray(first), e2=np.ascontiguousarray(second)
        )
        return state

    @staticmethod
    def path(fixed, coefficients, boundary, *, derivatives=False):
        """Sample the full-range process, then retain its first in-water prefix."""
        raw = path_from_state(
            fixed, coefficients, boundary_distances=boundary.signed_distances,
            first_exit_segment=(None if boundary.uses_only_planes else boundary.first_exit_segment)
        )
        visible = boundary.clip(raw, fixed["s"][-1])
        if derivatives:
            # Form derivatives on the original grid. Clip all fields with the same endpoint fraction; moving-boundary
            # scores use full finite differences in the objective instead of this interior Jacobian.
            raw = add_coefficient_derivatives(raw, fixed, coefficients, visible_end_mm=visible["s"][-1])
            visible = boundary.clip(raw, fixed["s"][-1])
        return visible

    @staticmethod
    def covariance_on_path(fixed, path):
        covariance = fixed["residual_covariance"]
        if np.array_equal(fixed["s"], path["s"]):
            return covariance
        return np.ascontiguousarray(
            np.stack([np.interp(path["s"], fixed["s"], covariance[:, i, j]) for i in range(2) for j in range(2)],
                     axis=-1).reshape(len(path["s"]), 2, 2)
        )
