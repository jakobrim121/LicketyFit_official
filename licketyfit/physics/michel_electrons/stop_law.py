"""Subthreshold muon displacement for a selection conditioned on full containment."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import CubicHermiteSpline
from scipy.special import log_ndtr

from licketyfit.physics.energy_loss.collision_process import collisions, MUON_MASS
from licketyfit.correlated.operators.correlated_navigation import navigation
from licketyfit.inference.final_fit import estimates

def tail_law(kinetic, *, mcs_enabled=True):
    # PDG liquid water at 1 g/cm^3. Each tabulated range and reciprocal
    # stopping power give the Hermite value and slope in mm and mm/MeV.
    energy = [0., 10., 14., 20., 30., 40., 80.]
    ranges = 10. * np.array([0., .6998, 1.279, 2.392, 4.782, 7.696, 22.61])
    derivative = np.r_[0., 10. / np.array([7.902, 6.166, 4.817, 3.738, 3.192, 2.398])]
    csda = CubicHermiteSpline(energy, ranges, derivative)
    grid = np.linspace(kinetic, .05, 256)
    remaining = csda(grid)
    s = remaining[0] - remaining
    momentum = np.sqrt(grid * (grid + 2. * MUON_MASS))
    beta = momentum / (grid + MUON_MASS)
    power = (13.6 / (momentum * beta))**2 / 360.8 if mcs_enabled else np.zeros_like(grid)
    depth = cumulative_trapezoid(power, s, initial=0.)
    direction_mean = trapezoid(np.exp(-depth), s)
    lateral_variance = trapezoid(power * remaining**2, s)
    rate, _, _, transfer = collisions(grid, low=.001)
    range_jump = remaining[:, None] - csda(np.maximum(grid[:, None] - transfer, 0.))
    longitudinal_variance = trapezoid((rate * range_jump**2).sum(1) / 10., s)
    return float(direction_mean), float(lateral_variance), float(longitudinal_variance)

class StopBoundary:
    def __init__(self, layout, threshold_energy, *, mcs_enabled=True):
        prism = layout.reflection_prism
        phi = prism.rotation_rad + 2. * np.pi * np.arange(prism.sides) / prism.sides
        self.normals = np.vstack(
            (np.column_stack((np.sin(phi), np.zeros_like(phi), np.cos(phi))), [0., 1., 0.], [0., -1., 0.])
        )
        self.offset = np.r_[np.full(prism.sides, prism.apothem_mm), prism.height_mm / 2. + prism.y_centre_mm,
                            prism.height_mm / 2. - prism.y_centre_mm]
        module = layout.geometry_id % 100 == 0
        self.axis = layout.inward_normal[module]
        self.center = (layout.position_mm - 274. * layout.inward_normal).reshape(-1, 19, 3).mean(1)
        self.cut = np.sqrt(342.**2 - 254.**2)
        if self.axis.shape != self.center.shape:
            raise ValueError('Unexpected IWCD module geometry')
        self.tail_length, self.lateral_variance, self.longitudinal_variance = tail_law(
            threshold_energy, mcs_enabled=mcs_enabled
        )

    def constraints(self, point):
        displacement = point - self.center
        radius = np.linalg.norm(displacement, axis=1)
        along = np.einsum('ij,ij->i', displacement, self.axis)
        # The acrylic cap and its 38 mm lower cylinder are disjoint.
        cap = np.maximum(radius - 342., self.cut - along)
        transverse = displacement - along[:, None] * self.axis
        radial = np.linalg.norm(transverse, axis=1)
        cylinder = np.maximum.reduce((radial - 254., along - self.cut, self.cut - 38. - along))
        return np.r_[self.offset - self.normals @ point, cap, cylinder]

    def mean_and_noise(self, path, covariance):
        direction = path['tangent'][-1]
        mean = path['position'][-1] + self.tail_length * direction
        x, t = np.array([1., self.tail_length]), direction
        perp = self.lateral_variance + max(x @ covariance @ x, 0.)
        noise = perp * (np.eye(3) - np.outer(t, t)) + self.longitudinal_variance * np.outer(t, t)
        return mean, noise

    def correction(self, objective, state, saved):
        endpoint = np.array([saved['endpoint_' + axis] for axis in 'xyz'])
        initial_clearance = float(self.constraints(endpoint).min())
        if initial_clearance > self.tail_length + 130.:
            return dict(estimates=saved, status='far')
        construct = objective.base.evaluator.model
        model = construct(state[:7], state[31])
        path = model.path(state[7:31])
        if path['clipped']:
            return dict(estimates=saved, status='visible_crossing')
        mean, noise = self.mean_and_noise(path, model.fixed['residual_covariance'][-1])
        clearance = self.constraints(mean)
        j = int(np.argmin(clearance))
        if clearance[j] > 130.:
            return dict(estimates=saved, status='far', clearance_mm=float(clearance[j]))
        axes = np.eye(3) * .005
        face = np.array([(self.constraints(mean + dx)[j] - self.constraints(mean - dx)[j]) / .01 for dx in axes])
        if np.linalg.norm(face) < .5:
            raise ValueError('Undefined nearest containment surface')
        path = model.path(state[7:31], derivatives=True)
        J = np.zeros((3, len(state)))
        J[:, :3] = np.eye(3)
        J[:, 7:31] = path['position_derivative'][-1] + self.tail_length * path['tangent_derivative_coeff'][-1]
        # The two chart coordinates and the energy-dependent trajectory basis
        # are cheap to probe without doing optical transport.
        for i, h in ((3, 1.e-5), (4, 1.e-5), (5, .01), (31, 1.e-4)):
            shifts = []
            for sign in (-1., 1.):
                trial = state.copy()
                trial[i] += sign * h
                alternative = construct(trial[:7], trial[31])
                if alternative is None:
                    return dict(estimates=saved, status='singular')
                curve = alternative.path(trial[7:31])
                if curve['clipped']:
                    return dict(estimates=saved, status='singular')
                shifts.append(curve['position'][-1] + self.tail_length * curve['tangent'][-1])
            J[:, i] = (shifts[1] - shifts[0]) / (2. * h)
        _, response, center, precision, _ = objective.gradient(state, 0, navigation=True)
        root = navigation(objective, state, np.arange(len(state)), response, center, precision, shared_covariance=True)
        g = face @ J
        q = root.T @ g
        deviation = np.sqrt(q @ q + face @ noise @ face)
        z = clearance[j] / deviation
        ratio = np.exp(-.5 * z * z - .5 * np.log(2. * np.pi) - log_ndtr(z))
        update = state + root @ q * (ratio / deviation)
        try:
            corrected = estimates(objective, update)
        except ValueError:
            return dict(estimates=saved, status='infeasible_correction', clearance_mm=float(clearance[j]))
        if corrected['exits_detector']:
            return dict(estimates=saved, status='infeasible_correction', clearance_mm=float(clearance[j]))
        return dict(
            estimates=corrected, status='adjusted', clearance_mm=float(clearance[j]), deviation_mm=float(deviation),
            delta_range_mm=float(update[5] - state[5]), wall_type='prism' if j < len(self.offset) else 'acrylic'
        )
