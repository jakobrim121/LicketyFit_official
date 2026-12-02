"""Fermi–Eyges covariance and its retained Karhunen–Loève trajectory modes.

The initial vertex and direction are fitted physical parameters. Therefore the stochastic displacement and slope both
start at zero; no best-fit line is subtracted from the covariance. Independent unit-normal coefficients in the two
transverse planes multiply the same deterministic mode shapes.

The caller supplies the energy-loss law and material constants. Geometry, PMT type, calibration and observed charge have
no role in this calculation.
"""

from dataclasses import dataclass
import math
import numpy as np

from ..cherenkov.emission import frank_tamm_weight

@dataclass(frozen=True)
class ScatteringBasis:
    distance_mm: np.ndarray
    displacement_mm: np.ndarray
    slope: np.ndarray
    curvature_per_mm: np.ndarray
    cumulative_variance_fraction: np.ndarray

    def arrays(self):
        return (
            self.distance_mm, self.displacement_mm, self.slope, self.curvature_per_mm, self.cumulative_variance_fraction
        )

def build_scattering_basis(
    length_mm, energy_at_distance, *, mass_mev, phase_index=1.344, radiation_length_mm=360.8, charge_number=1.0,
    modes_per_plane=4, grid_points=41
):
    """Discretize the loss-dependent scattering power and retain leading modes.

    ``energy_at_distance(s)`` returns kinetic energy in MeV at distance s in mm. The caller caches this result by its
    complete material/range state. The launcher's single-thread BLAS policy applies to the small eigensolve.
    """
    modes = max(1, min(int(modes_per_plane), max(1, int(grid_points) - 2)))
    grid_points = max(17, min(int(grid_points), 401))
    length = max(float(length_mm), 0.0)
    radiation_length = max(float(radiation_length_mm), 1e-30)
    charge_number = abs(float(charge_number))
    if length <= 0.0:
        distance = np.asarray([0.0], dtype=np.float64)
        shape = np.zeros((1, modes), dtype=np.float64)
        slope, curvature, fraction = (np.zeros_like(shape), np.zeros_like(shape), np.zeros(modes))
    else:
        distance = np.linspace(0.0, length, grid_points, dtype=np.float64)
        energy = np.asarray(energy_at_distance(distance), dtype=np.float64)
        mass = float(mass_mev)
        gamma = 1.0 + energy / mass
        beta_squared = np.maximum(1.0 - 1.0 / np.maximum(gamma * gamma, 1.0), 1e-15)
        beta = np.sqrt(beta_squared)
        momentum = np.sqrt(np.maximum(energy * (energy + 2.0 * mass), 1e-30))
        scattering_power = (13.6 * charge_number / np.maximum(beta * momentum, 1e-30))**2 / radiation_length

        # C(s,t) = integral_0^min(s,t) (s-u)(t-u) T(u) du. Three cumulative
        # moments give every covariance entry without repeating integration.
        moment0, moment1, moment2 = (np.zeros_like(distance), np.zeros_like(distance), np.zeros_like(distance))
        spacing = np.diff(distance)
        moment0[1:] = np.cumsum(0.5 * (scattering_power[1:] + scattering_power[:-1]) * spacing)
        moment1[1:] = np.cumsum(
            0.5 * (distance[1:] * scattering_power[1:] + distance[:-1] * scattering_power[:-1]) * spacing
        )
        moment2[1:] = np.cumsum(
            0.5 * (distance[1:]**2 * scattering_power[1:] + distance[:-1]**2 * scattering_power[:-1]) * spacing
        )
        minimum_index = np.minimum.outer(np.arange(distance.size), np.arange(distance.size))
        covariance = (
            np.outer(distance, distance) * moment0[minimum_index] -
            (distance[:, None] + distance[None, :]) * moment1[minimum_index] + moment2[minimum_index]
        )

        # The KL inner product weights distance by the local visible-light yield. The physical covariance itself is not
        # fitted or rescaled.
        light_weight = np.asarray(frank_tamm_weight(energy, mass, float(phase_index)), dtype=np.float64)
        quadrature = np.ones_like(distance)
        quadrature[[0, -1]] = 0.5
        quadrature *= length / max(distance.size - 1, 1)
        weight = light_weight * quadrature
        active = np.flatnonzero(weight > 1e-14)
        if active.size < 3:
            shape = np.zeros((distance.size, modes), dtype=np.float64)
            slope, curvature, fraction = (np.zeros_like(shape), np.zeros_like(shape), np.zeros(modes))
        else:
            active_weight, active_covariance = (weight[active], covariance[np.ix_(active, active)])
            sqrt_weight = np.sqrt(active_weight)
            weighted = (sqrt_weight[:, None] * active_covariance) * sqrt_weight[None, :]
            symmetric = 0.5 * (weighted + weighted.T)
            eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues, eigenvectors = (np.maximum(eigenvalues[order], 0.0), eigenvectors[:, order])
            total = max(float(np.sum(eigenvalues)), 1e-300)
            retained = min(modes, int(np.count_nonzero(eigenvalues > 1e-18 * eigenvalues[0])))
            shape = np.zeros((distance.size, modes), dtype=np.float64)
            for mode in range(retained):
                value, vector = float(eigenvalues[mode]), eigenvectors[:, mode]
                shape[:, mode] = (covariance[:, active] @ (sqrt_weight * vector) / math.sqrt(max(value, 1e-300)))
                # Fix eigenvector sign deterministically so a coefficient has the same physical meaning after rebuilding
                # a nearby model.
                largest = int(np.argmax(np.abs(shape[:, mode])))
                if shape[largest, mode] < 0.0:
                    shape[:, mode] *= -1.0
            shape[0, :] = 0.0
            slope = np.gradient(shape, distance, axis=0, edge_order=2)
            slope[0, :] = 0.0
            curvature = np.gradient(slope, distance, axis=0, edge_order=2)
            fraction = np.cumsum(eigenvalues[:modes]) / total
    arrays = tuple(
        np.ascontiguousarray(value, dtype=np.float64) for value in (distance, shape, slope, curvature, fraction)
    )
    return ScatteringBasis(*arrays)
