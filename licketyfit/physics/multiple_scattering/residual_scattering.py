"""Scattering left after the explicitly fitted trajectory modes are removed."""

import numpy as np

def residual_covariance(distance, energy, retained_slope, *, mass_mev, radiation_length_mm=360.8):
    """Return the joint displacement/slope covariance in one transverse plane.

    The full Fermi–Eyges process is integrated from its scattering power. Fitted KL modes already describe part of that
    process, so their covariance is subtracted before broadening the optical cone. The returned axes are ``(path node,
    [displacement, slope], [displacement, slope])``.
    """
    momentum = np.sqrt(energy * (energy + 2 * mass_mev))
    beta = momentum / (energy + mass_mev)
    power = (13.6 / (beta * momentum))**2 / radiation_length_mm

    # Three-point Gaussian quadrature integrates each piecewise-linear power
    # times s**k exactly for k = 0, 1, 2. These three moments give all entries.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    fraction = (nodes + 1) / 2
    weights = weights / 2
    sample_distance = distance[:-1, None] + np.diff(distance)[:, None] * fraction
    sample_power = power[:-1, None] * (1 - fraction) + power[1:, None] * fraction
    moments = [
        np.r_[0,
              np.cumsum(np.sum(sample_power * sample_distance**order * weights[None, :], axis=1) * np.diff(distance))]
        for order in range(3)
    ]
    slope_variance = moments[0]
    cross_covariance = distance * moments[0] - moments[1]
    position_variance = (distance * distance * moments[0] - 2 * distance * moments[1] + moments[2])

    displacement = np.zeros_like(retained_slope)
    displacement[1:] = np.cumsum(0.5 * (retained_slope[1:] + retained_slope[:-1]) * np.diff(distance)[:, None], axis=0)
    covariance = np.empty((len(distance), 2, 2))
    covariance[:, 0, 0] = position_variance - np.sum(displacement**2, axis=1)
    covariance[:, 1, 1] = slope_variance - np.sum(retained_slope**2, axis=1)
    covariance[:, 0, 1] = covariance[:, 1, 0] = cross_covariance - np.sum(displacement * retained_slope, axis=1)

    # Discrete differentiation of KL modes may leave negative eigenvalues. Project onto positive semidefinite matrices
    # in dimensionless units; projecting millimetres and angles directly would bias the result.
    units = np.array([max(float(distance[-1]), 1.0), 1.0])
    scaled = covariance / units[None, :, None] / units[None, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(scaled)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    covariance = np.einsum("sik,sk,sjk->sij", eigenvectors, eigenvalues, eigenvectors)
    covariance = covariance * units[None, :, None] * units[None, None, :]
    return np.ascontiguousarray(covariance)
