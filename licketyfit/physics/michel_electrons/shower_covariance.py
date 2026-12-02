"""Propagate multiple scattering and radiative conversion into an electron stop measurement."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from .cascade_wavefront import (
    ELECTRON_RADIUS_CM, WATER_ATTENUATION, WATER_ELECTRONS_PER_CM3, WATER_ENERGY_MEV, X0_WATER_MM
)
from .measurement import M_E, electron_light_centroid

def track_moments(energy):
    kinetic = np.linspace(float(energy), .27, 120)
    s = cumulative_trapezoid(1. / (.204 + kinetic / X0_WATER_MM), -kinetic, initial=0.)
    momentum = np.sqrt(kinetic * (kinetic + 2. * M_E))
    beta = momentum / (kinetic + M_E)
    power = (13.6 / (beta * momentum))**2 / X0_WATER_MM
    width = cumulative_trapezoid(power, s, initial=0.)
    light = np.maximum(1. - 1. / (1.344 * beta)**2, 0.)
    return kinetic, s, power, width, light

class ShowerCovariance:
    def __init__(self, late):
        self.energies = np.linspace(5., 52.83, 49)
        self.scattering = np.array([self.variance(E, late) for E in self.energies])

    @staticmethod
    def variance(energy, late):
        K, s, power, V, light = track_moments(energy)
        light_integral = trapezoid(light, s)
        support = -cumulative_trapezoid(light[::-1], s[::-1], initial=0.)[::-1] / light_integral
        moment = -cumulative_trapezoid((light * s)[::-1], s[::-1], initial=0.)[::-1] / light_integral
        response = moment - s * support
        # Integrate the first and second order position fluctuations of the
        # underlying two-dimensional Fermi process against the light yield.
        lateral = trapezoid(power * response**2, s)
        cov_theta = np.minimum.outer(V, V)
        angular_residual = np.exp(-V) * support
        along = trapezoid(trapezoid(cov_theta**2 * np.outer(angular_residual, angular_residual), s, axis=1), s)

        # The hard radiative component is a compound Poisson path. The
        # conversion flight in water is exponential at each photon energy.
        # Weight its raw second displacement moment by the square of the
        # family's fraction of all detected Cherenkov emission.
        z, weights = np.polynomial.legendre.leggauss(24)
        upper = np.log(np.maximum(K, .5) / .5)
        fraction = np.exp(-.5 * (1. + z)[None, :] * upper[:, None])
        gamma_E = K[:, None] * fraction
        rate = .9982 * np.interp(gamma_E, WATER_ENERGY_MEV, WATER_ATTENUATION)
        high = gamma_E > 20.
        rate[high] += (7. / (9. * (X0_WATER_MM / 10.)) - rate[high]) * (1. - 20. / gamma_E[high])**2
        length = 10. / rate
        local = late.yield_table
        full_yield = np.interp(energy, late.energy, local)
        convolved = 1. / (1. + gamma_E[:, :, None] * (1. - z) / M_E)
        scatter = weights * convolved**2 * (convolved + 1. / convolved - (1. - z**2))
        scatter *= WATER_ELECTRONS_PER_CM3 * np.pi * ELECTRON_RADIUS_CM**2
        compton = gamma_E[:, :, None] * (1. - convolved)
        y_compton = np.interp(compton, late.energy, local, left=0.)
        second_mass = np.sum(scatter * (y_compton / np.maximum(full_yield + y_compton, 1.e-20))**2, axis=2) / rate
        pair_energy = np.maximum(gamma_E - 2. * M_E, 0.)
        pair_fraction = .5 * (1. + z)
        pair_weight = weights * (1. - 4. / 3. * pair_fraction * (1. - pair_fraction))
        y_pair = np.interp(pair_energy[:, :, None] * pair_fraction, late.energy, local, left=0.)
        y_pair += np.interp(pair_energy[:, :, None] * (1. - pair_fraction), late.energy, local, left=0.)
        prob_pair = np.maximum(1. - scatter.sum(2) / rate, 0.) * (gamma_E > 2. * M_E)
        second_mass += prob_pair * (((y_pair / np.maximum(full_yield + y_pair, 1.e-20))**2)
                                    @ pair_weight) / pair_weight.sum()
        hazard = .5 * upper[:, None] * weights * (4. / 3. - 4. / 3. * fraction + fraction**2) / X0_WATER_MM
        per_arc = np.sum(hazard * second_mass * 2. * length**2, axis=1)
        longitudinal_probability = (1. + 2. * np.exp(-3. * V)) / 3.
        lateral += .5 * trapezoid(per_arc * (1. - longitudinal_probability), s)
        along += trapezoid(per_arc * longitudinal_probability, s)
        return lateral, along

    def evaluate(self, measurement):
        E = float(measurement['electron_kinetic_mev'])
        direction = np.asarray(measurement['electron_direction'])
        d = np.outer(direction, direction)
        centroid = electron_light_centroid(E)
        fidelity = np.clip(measurement['adjustment_mm'] / max(centroid, 1.e-12), 0., 1.)
        base = np.asarray(measurement['wave_covariance'])
        baseline_intrinsic = max(18., .40 * centroid)**2 + (1. - fidelity) * centroid**2 / 3.
        intrinsic = np.array([np.interp(E, self.energies, v) for v in self.scattering.T])
        lateral = intrinsic[0] + (1. - fidelity) * centroid**2 / 2.
        along = intrinsic[1] + (1. - fidelity)**2 * centroid**2
        result = base + (lateral - baseline_intrinsic) * np.eye(3) + (along - lateral) * d
        return result, d
