"""Add first-generation bremsstrahlung and conversion to the electron clock."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from .measurement import M_E, SLOWNESS
from .electron_wavefront import ElectronAngularResponse, transported_moments

X0_WATER_MM = 360.8
C_LIGHT = 299.792458
ELECTRON_RADIUS_CM = 2.8179403262e-13
WATER_ELECTRONS_PER_CM3 = .9982 * 6.02214076e23 * 10. / 18.01528
# NIST liquid-water photon mass attenuation, in cm^2/g. The high-energy
# continuation approaches the pair-production interaction length in water.
WATER_ENERGY_MEV = np.array([.5, .8, 1., 1.25, 1.5, 2., 3., 4., 5., 6., 8., 10., 15., 20.])
WATER_ATTENUATION = np.array([
    .09687, .07865, .07072, .06323, .05754, .04942, .03969, .03403, .03031, .02770, .02429, .02219, .01941, .01813
])

def cosine_product(coefficients):
    degree = np.arange(coefficients.shape[-1])
    result = np.zeros_like(coefficients)
    result[..., 1:] += coefficients[..., :-1] * degree[1:] / (2. * degree[1:] - 1.)
    result[..., :-1] += coefficients[..., 1:] * degree[1:] / (2. * degree[1:] + 1.)
    return result

def interpolated(grid, value, table):
    value = np.asarray(value)
    upper = np.clip(np.searchsorted(grid, value), 1, len(grid) - 1)
    fraction = np.clip((value - grid[upper - 1]) / (grid[upper] - grid[upper - 1]), 0., 1.)
    return (1. - fraction[..., None, None]) * table[upper - 1] + fraction[..., None, None] * table[upper]

def gamma_family(energy, grid, table):
    modes = table.shape[-1]
    points, weight = np.polynomial.legendre.leggauss(20)
    scattered = 1. / (1. + energy * (1. - points) / M_E)
    shape = scattered**2 * (scattered + 1. / scattered - (1. - points**2))
    strength = weight * shape * WATER_ELECTRONS_PER_CM3 * np.pi * ELECTRON_RADIUS_CM**2
    kinetic = energy * (1. - scattered)
    momentum = np.sqrt(kinetic * (kinetic + 2. * M_E))
    angle = np.clip(energy * (1. - scattered * points) / np.maximum(momentum, 1.e-12), -1., 1.)
    expansion = np.polynomial.legendre.legvander(angle, modes - 1)
    compton = np.einsum('i,ijk,ik->jk', strength, interpolated(grid, kinetic, table), expansion)
    rate = .9982 * np.interp(energy, WATER_ENERGY_MEV, WATER_ATTENUATION)
    if energy > 20.:
        asymptote = 7. / (9. * (X0_WATER_MM / 10.))
        rate += (asymptote - rate) * (1. - 20. / energy)**2
    rate = max(float(rate), float(sum(strength)))
    pair = np.zeros_like(compton)
    if energy > 2. * M_E:
        fraction = .5 * (1. + points)
        transfer = fraction * (energy - 2. * M_E)
        angle = (transfer + M_E) / np.hypot(transfer + M_E, M_E)
        orientation = np.polynomial.legendre.legvander(angle, modes - 1)
        weights = weight * (1. - 4. / 3. * fraction * (1. - fraction))
        pair = 2. * np.einsum('i,ijk,ik->jk', weights / weights.sum(), interpolated(grid, transfer, table), orientation)
        pair *= max(rate - float(sum(strength)), 0.)
    converted = (compton + pair) / rate
    mean_path = 10. / rate
    converted[1] += mean_path / C_LIGHT * converted[0]
    converted[2] += mean_path * cosine_product(converted[0])
    return converted

def gamma_contribution(kinetic, modes, grid, converted):
    k = np.linspace(kinetic, .5, 39)
    momentum = np.sqrt(k * (k + 2. * M_E))
    beta = momentum / (k + M_E)
    s = cumulative_trapezoid(1. / (.204 + k / X0_WATER_MM), -k, initial=0.)
    V = cumulative_trapezoid((13.6 / (momentum * beta))**2 / X0_WATER_MM, s, initial=0.)
    tau = cumulative_trapezoid(1. / (C_LIGHT * beta), s, initial=0.)
    power = .5 * np.arange(modes) * (1. + np.arange(modes))
    heat = np.exp(-V[:, None] * power)
    y, w = np.polynomial.legendre.leggauss(12)
    lower = np.log(.5 / k)
    fraction = np.exp(.5 * (1. - y)[None, :] * lower[:, None])
    hazard = -.5 * lower[:, None] * w[None, :] * (4. / 3. - 4. / 3. * fraction + fraction**2) / X0_WATER_MM
    family = interpolated(grid, k[:, None] * fraction, converted)
    opening = M_E / (k + M_E)
    forward = np.exp(-opening[:, None]**2 * power)
    source = np.einsum('sy,syij->sij', hazard, family) * forward[:, None, :]
    yield_by_arc = heat * source[:, 0]
    time = heat * source[:, 1] + tau[:, None] * yield_by_arc
    projection = heat * source[:, 2]
    for j in range(1, len(s)):
        later = source[j, 0] * np.exp(-(V[j] - V[:j + 1, None]) * power)
        projection[j] += trapezoid(cosine_product(later) * heat[:j + 1], s[:j + 1], axis=0)
    return np.array([trapezoid(m, s, axis=0) for m in (yield_by_arc, time, projection)])

class CascadeWavefront(ElectronAngularResponse):
    def __init__(self, native_source, *, slowness=SLOWNESS):
        super().__init__(native_source)
        self.energies = np.linspace(5., 52.83, 49)
        self.angle = np.linspace(-1., 1., 513)
        modes = 80
        grid = np.r_[.27, np.linspace(.7, 53., 64)]
        primary = np.array([transported_moments(k, modes) for k in grid])
        converted = np.array([gamma_family(k, grid, primary) for k in grid])
        origin = interpolated(grid, self.energies, primary)
        cascade = np.array([gamma_contribution(k, modes, grid, converted) for k in self.energies])
        moments = origin + cascade
        basis = np.polynomial.legendre.legvander(self.angle, modes - 1)
        rate, time, projection = (moments[:, j] @ basis.T for j in range(3))
        denom = rate + .025 * moments[:, 0, :1]
        self.delay = np.divide(time - slowness * projection, denom, out=np.zeros_like(rate), where=denom > 0.)
        self.delay = np.clip(self.delay, -1.65, 1.65)
        self.slope = np.gradient(self.delay, self.angle, axis=1)
