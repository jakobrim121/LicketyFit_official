"""Build quadrature nodes for Rayleigh and Raman first interactions.

There are three integrations: position along the muon, azimuth around each Cherenkov cone, and distance from emission to
the first detector boundary. The wavelength dependence is represented by the supplied spectral moments.
"""

from dataclasses import dataclass
from typing import NamedTuple
import math
import numpy as np
from .molecular_quadrature import integrate_interactions
from .molecular_spectrum import PARAMETER_NAMES, legendre_rule, channel_parameters
from .molecular_rays import MolecularEmission

@dataclass(frozen=True)
class InteractionQuadrature:
    track_nodes: int = 5
    azimuth_nodes: int = 12
    interaction_nodes: int = 4

class MolecularNodes(NamedTuple):
    position_mm: np.ndarray
    incident_direction: np.ndarray
    polarization: np.ndarray
    charge_weight: np.ndarray
    channel: np.ndarray
    outgoing_scattering_coefficient_mm_inv: np.ndarray
    depolarization_ratio: np.ndarray
    outgoing_group_index: np.ndarray
    base_time_ns: np.ndarray
    wavelength_in_nm: np.ndarray
    wavelength_out_nm: np.ndarray
    source_coordinate_mm: np.ndarray
    incident_path_mm: np.ndarray

def empty_nodes():
    xyz, scalar = np.empty((0, 3)), np.empty(0)
    return MolecularNodes(
        xyz, xyz.copy(), xyz.copy(), scalar, np.empty(0, dtype=np.int8), scalar.copy(), scalar.copy(), scalar.copy(),
        scalar.copy(), scalar.copy(), scalar.copy(), scalar.copy(), scalar.copy()
    )

def emission_frame(direction):
    """Reproduce the reference frame and its normalization order."""
    axis = np.asarray(direction, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-300)
    reference = (np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
    first = np.cross(axis, reference)
    first /= max(float(np.linalg.norm(first)), 1e-300)
    second = np.cross(axis, first)
    second /= max(float(np.linalg.norm(second)), 1e-300)
    return first, second

def relative_cherenkov_yield(beta, index=1.344):
    if beta <= 0.0 or index * beta <= 1.0:
        return 0.0
    return max((1.0 - 1.0 / (index * index * beta * beta)) / (1.0 - 1.0 / (index * index)), 0.0)

def build_nodes(
    *, start_position_mm, direction, visible_length_mm, beta_at_distance, flight_time_at_distance, intensity,
    primary_normalization, start_time_ns, quadrature, spectral_settings, quantum_efficiency, boundary,
    spectral_table=None, integrator=integrate_interactions, retain_emission=False, angular_order=None
):
    """Return positive Rayleigh/Raman sources inside the photon water boundary.

    Each retained row is one quadrature interaction, with position, incident direction, polarization, weight and
    propagation clock. When requested, the return value also retains the emission-ray quadrature for integrating the
    charge atlas continuously along each incident ray.
    """
    length = float(visible_length_mm)
    if length <= 0.0:
        if retain_emission:
            return MolecularEmission(
                empty_nodes(), np.asarray(start_position_mm), np.asarray(direction), np.empty(0), np.empty(0),
                np.empty(0), np.empty(0), np.empty((0, 2)), np.empty((0, 2)), start_time_ns
            )
        return empty_nodes()
    if (min(quadrature.track_nodes, quadrature.azimuth_nodes, quadrature.interaction_nodes) < 1):
        raise ValueError("Interaction quadratures must be nonempty")
    start = np.asarray(start_position_mm, dtype=np.float64)
    axis = np.asarray(direction, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-300)
    first, second = emission_frame(axis)
    track_x, track_w = legendre_rule(quadrature.track_nodes)
    distance, weight = 0.5 * length * (track_x + 1.0), 0.5 * length * track_w
    beta = np.asarray(beta_at_distance(distance), dtype=np.float64)
    flight_time = np.asarray(flight_time_at_distance(distance), dtype=np.float64)
    interaction_x, interaction_w = legendre_rule(quadrature.interaction_nodes)
    azimuth = ((np.arange(quadrature.azimuth_nodes, dtype=np.float64) + 0.5) * 2.0 * math.pi / quadrature.azimuth_nodes)
    count = distance.size
    parameters = np.zeros((count, 2, 9), dtype=np.float64)
    parameters[:, :, 3:6] = 1.0
    valid, emission = np.zeros((count, 2), dtype=np.uint8), np.zeros(count, dtype=np.float64)
    if spectral_table is not None:
        valid_values, parameters = spectral_table.interpolate_channels(beta)
        valid[:] = valid_values.astype(np.uint8)
        for i, b in enumerate(beta):
            if 0.0 < float(b) <= 1.0:
                emission[i] = relative_cherenkov_yield(float(b))
    else:
        for i, b in enumerate(beta):
            if not 0.0 < float(b) <= 1.0:
                continue
            emission[i] = relative_cherenkov_yield(float(b))
            channels = channel_parameters(float(b), spectral_settings, quantum_efficiency)
            for channel, values in channels.items():
                valid[i, channel] = 1
                for k, name in enumerate(PARAMETER_NAMES):
                    parameters[i, channel, k] = values[name]
    # Dome shadows need geometry-aware panels; default to order 4 and preserve explicit orders.
    if boundary.include_domes:
        from ..cherenkov.cone_panels import angular_arrays

        geometry = dict(
            direction=axis, e1=first, e2=second, start=start, sn=distance, betas=beta, n_phase=parameters[:, :, 3],
            valid_channel=valid, dome_centres=boundary.dome_centres_mm, dome_axes=boundary.dome_axes,
            dome_radius_mm=boundary.dome_radius_mm, dome_cap_cut_mm=boundary.dome_cap_cut_mm
        )
        azimuth, azimuth_weight, _ = angular_arrays(geometry, order=4 if angular_order is None else angular_order)
    else:
        azimuth = np.broadcast_to(azimuth, (count, 2, len(azimuth))).copy()
        azimuth_weight = np.full_like(azimuth, 2.0 * math.pi / quadrature.azimuth_nodes)
    # Each column becomes contiguous before entering the compiled loop; its shape is (track nodes, two channels),
    # matching the original quadrature.
    arguments = [
        np.ascontiguousarray(a, dtype=np.float64) for a in (
            start, axis, first, second, distance, weight, beta, flight_time, emission, azimuth, azimuth_weight,
            interaction_x, interaction_w
        )
    ]
    channels = [np.ascontiguousarray(parameters[:, :, k]) for k in range(9)]
    result = integrator(
        *arguments, np.ascontiguousarray(valid), *channels, float(intensity), float(primary_normalization),
        float(start_time_ns), *boundary.kernel_arguments()
    )
    populated = int(result[-1])
    nodes = (
        empty_nodes()
        if populated <= 0 else MolecularNodes(*(np.ascontiguousarray(a[:populated]) for a in result[:-1]))
    )
    if retain_emission:
        return MolecularEmission(
            nodes, start, axis, distance, flight_time, interaction_x, interaction_w, channels[1], channels[4],
            start_time_ns
        )
    return nodes
