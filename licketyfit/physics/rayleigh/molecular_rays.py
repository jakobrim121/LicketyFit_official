"""Continuous photon rays underlying the positive first-interaction rule."""

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

class ContinuousRays(NamedTuple):
    source_mm: np.ndarray
    direction: np.ndarray
    polarization: np.ndarray
    extent_mm: np.ndarray
    polarized_weight: np.ndarray
    isotropic_weight: np.ndarray
    incident_attenuation: np.ndarray
    outgoing_attenuation: np.ndarray
    incident_group_index: np.ndarray
    outgoing_group_index: np.ndarray
    clock_ns: np.ndarray
    channel: np.ndarray

@dataclass(frozen=True)
class MolecularEmission:
    """Discrete receiver nodes and the source information needed by the atlas.

    Keeping these together replaces the old implicit capture of arguments from whichever photon-source function happened
    to be installed at the time.
    """

    nodes: object
    start_mm: np.ndarray
    direction: np.ndarray
    source_distance_mm: np.ndarray
    particle_time_ns: np.ndarray
    interaction_nodes: np.ndarray
    interaction_weights: np.ndarray
    incident_attenuation: np.ndarray
    incident_group_index: np.ndarray
    start_time_ns: float

    def continuous_rays(self):
        """Recover the same ray density represented by the quadrature nodes.

        Each ray has the same number of positive Gauss nodes. Undo the first node's quadrature weight and survival,
        preserving the supplied model's arithmetic. Computing density independently would round differently.
        """
        nodes = self.nodes
        order = len(self.interaction_nodes)
        count = len(nodes.charge_weight)
        if count == 0 or count % order:
            raise ValueError("Continuous ray reconstruction needs complete nonempty rays")
        indices = np.arange(0, count, order)
        source_index = np.searchsorted(self.source_distance_mm, nodes.source_coordinate_mm[indices])
        channel = nodes.channel[indices].astype(int)
        if not np.array_equal(self.source_distance_mm[source_index], nodes.source_coordinate_mm[indices]):
            raise ValueError("Photon nodes do not match the source quadrature")
        distance = nodes.incident_path_mm[indices]
        extent = 2 * distance / (1 + self.interaction_nodes[0])
        attenuation = self.incident_attenuation[source_index, channel]
        density = (
            nodes.charge_weight[indices] * np.exp(attenuation * distance) /
            (0.5 * extent * self.interaction_weights[0])
        )
        depolarization = nodes.depolarization_ratio[indices]
        isotropic_fraction = 3 * depolarization / (2 + depolarization)
        source = (self.start_mm[None, :] + self.source_distance_mm[source_index, None] * self.direction[None, :])
        arrays = (
            source, nodes.incident_direction[indices], nodes.polarization[indices], extent,
            density * (1 - isotropic_fraction) * 3 / (8 * np.pi), density * isotropic_fraction / (4 * np.pi),
            attenuation, nodes.outgoing_scattering_coefficient_mm_inv[indices], self.incident_group_index[source_index,
                                                                                                          channel],
            nodes.outgoing_group_index[indices], self.start_time_ns + self.particle_time_ns[source_index], channel
        )
        return ContinuousRays(*(np.ascontiguousarray(array) for array in arrays))
