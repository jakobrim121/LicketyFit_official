"""Photon arrival moments for a slowing electron with rotational scattering."""

from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from .measurement import M_E
from licketyfit.physics.secondary_electrons.angular_bins import bin_basis
from licketyfit.physics.secondary_electrons.positive_rotation import multipliers

def transported_profile(kinetic, modes):
    """Angular rate, flight time and projected emission position moments.

    The scattering heat kernel propagates each Legendre mode independently.
    A factor of the tangent projection at an intermediate distance raises or
    lowers the corresponding Legendre degree by one.
    """
    k = np.linspace(float(kinetic), .27, 72)
    momentum = np.sqrt(k * (k + 2. * M_E))
    beta = momentum / (k + M_E)
    ds = 1. / (.204 + k / 360.8)
    s = cumulative_trapezoid(ds, -k, initial=0.)
    V = cumulative_trapezoid((13.6 / (momentum * beta))**2 / 360.8, s, initial=0.)
    tau = cumulative_trapezoid(1. / (299.792458 * beta), s, initial=0.)
    degree = np.arange(modes)
    laplace = .5 * degree * (degree + 1)
    light = np.maximum(1. - 1. / (1.344 * beta)**2, 0.)
    opening = np.minimum(1. / (1.344 * beta), 1.)
    # Resolve the angular width of the visible Cherenkov cone from the
    # water dispersion and the finite receiver aperture.
    cone = np.polynomial.legendre.legvander(opening, modes - 1) * (.5 * (2. * degree + 1)) * np.exp(-laplace * .028**2)
    heat = np.exp(-V[:, None] * laplace)
    angular = light[:, None] * cone * heat
    projected = np.zeros_like(angular)
    for j in range(1, len(s)):
        future = cone[j] * np.exp(-(V[j] - V[:j + 1, None]) * laplace)
        intermediate = np.zeros_like(future)
        intermediate[:, 1:] += future[:, :-1] * degree[1:] / (2. * degree[1:] - 1.)
        intermediate[:, :-1] += future[:, 1:] * degree[1:] / (2. * degree[1:] + 1.)
        projected[j] = light[j] * trapezoid(intermediate * heat[:j + 1], s[:j + 1], axis=0)
    return s, V, angular, tau[:, None] * angular, projected

def transported_moments(kinetic, modes):
    s, _, *pieces = transported_profile(kinetic, modes)
    return tuple(trapezoid(piece, s, axis=0) for piece in pieces)

class ElectronAngularResponse:
    """The native electron angular spectrum and shared interpolation methods."""
    def __init__(self, native_source):
        n = 512
        self.native_angle = -1. + (np.arange(n) + .5) * 2. / n
        with np.load(Path(native_source)) as data:
            self.native_energy = data['kinetic_energy_mev']
            c = data['coefficients'][:129].T
            density = (c * multipliers(128)) @ bin_basis(n, 128)
        self.lobe = np.maximum(density, 0.) / np.maximum(density.mean(axis=1, keepdims=True), 1.e-20)

    @staticmethod
    def interpolate(energy, axis, table):
        i = int(np.clip(np.searchsorted(axis, energy), 1, len(axis) - 1))
        lam = (energy - axis[i - 1]) / (axis[i] - axis[i - 1])
        return (1. - lam) * table[i - 1] + lam * table[i]

    def evaluate(self, energy, cosine):
        t = self.interpolate(energy, self.energies, self.delay)
        j = self.interpolate(energy, self.energies, self.slope)
        lobe = self.interpolate(energy, self.native_energy, self.lobe)
        return (
            np.interp(cosine, self.angle, t), np.interp(cosine, self.angle,
                                                        j), np.interp(cosine, self.native_angle, lobe)
        )
