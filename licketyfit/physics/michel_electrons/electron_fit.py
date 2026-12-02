"""Fit the position and direction of a delayed electron to charge and time."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from licketyfit.detectors.transit_time import sigma_ns
from licketyfit.optics.native_spectrum import integration_rule, native_relative_qe

from .finite_shower_geometry import receiving
from .late_photoelectron_order import LatePhotoelectronOrder
from .measurement import electron_light_centroid

class ElectronFit:
    """A six-coordinate fit of the delayed shower at a fixed charge-based energy proxy."""
    def __init__(self, late, wavefront, physics, *, quantum_efficiency=None, photon_scattering=True):
        self.late, self.wavefront = late, wavefront
        # Wavelength-dependent group velocity and direct-light survival give the time and width at each distance.
        medium = json.loads((Path(physics) / 'wcsim_water_optics.json').read_text())
        wavelength, spectral = integration_rule(
            medium, order=4, response_knots=getattr(quantum_efficiency, "wavelength_nm", None)
        )
        qe = native_relative_qe if quantum_efficiency is None else quantum_efficiency
        spectral *= qe(wavelength) / wavelength**2
        water = medium['water']
        group = medium['group_velocity_g4_10_7_2']
        energy = 1239.841984332 / wavelength
        inverse_speed = 1. / np.interp(energy, group['energy_eV'], group['velocity_mm_per_ns'])
        removal = 1. / np.interp(energy, water['energy_eV'], water['absorption_length_mm'])
        if photon_scattering:
            removal += 1. / np.interp(energy, water['energy_eV'], water['rayleigh_length_mm'])
        r = np.arange(0., 12001., 40.)
        remaining = np.exp(-r[:, None] * removal) * spectral
        self.survival = remaining.sum(1) / spectral.sum()
        mean = (remaining @ inverse_speed) / remaining.sum(1)
        var = (remaining @ inverse_speed**2) / remaining.sum(1) - mean**2
        self.transit = r * mean
        self.transit_slope = np.gradient(self.transit, r)
        self.dispersion = r * np.sqrt(np.maximum(var, 0.))
        self.r = r

    @staticmethod
    def linear(value, x, y):
        i = np.clip(np.searchsorted(x, value) - 1, 0, len(x) - 2)
        derivative = np.diff(y)[i] / np.diff(x)[i]
        return np.interp(value, x, y), np.where((value > x[0]) & (value < x[-1]), derivative, 0.)

    def predict(self, x, u, du, energy, lobe, rows, q, time, sigma, dark, ordered):
        qsum = q.sum()
        offset = np.array([80., 80., 80., 1., .30, .30])
        displacement = self.late.position - x[:3]
        distance = np.linalg.norm(displacement, axis=1)
        ray = displacement / np.maximum(distance[:, None], 1.e-8)
        mu = ray @ u
        d_mu = np.column_stack(((mu[:, None] * ray - u) / distance[:, None], np.zeros(len(ray)), ray @ du))
        direct, d_direct, optical, d_optical = receiving(self, x, u, du, energy, lobe, rows, distance, ray, mu, d_mu)
        # Fit the pattern of charge with the common exposure profiled out.
        diffuse = .27 * direct.sum() / len(direct)
        diffuse_jac = .27 * d_direct.sum(0) / len(direct)
        probability = direct + diffuse + dark * direct.sum() / len(direct)
        d_prob = d_direct + diffuse_jac + dark * d_direct.sum(0) / len(direct)
        p = np.maximum(probability[rows], 1.e-22)
        total = probability.sum()
        charge_nll = qsum * np.log(total) - q @ np.log(p)
        charge_jac = (qsum / total) * d_prob.sum(0) - (q / p) @ d_prob[rows]
        charge_metric = d_prob[rows] / p[:, None] - d_prob.sum(0) / total

        frac = direct[rows] / p
        frac_jac = (d_direct[rows] - frac[:, None] * d_prob[rows]) / p[:, None]
        r = distance[rows]
        propagation = np.interp(r, self.r, self.transit)
        slope = np.interp(r, self.r, self.transit_slope)
        chromatic, dchromatic = self.linear(r, self.r, self.dispersion)
        wave, d_wave, _ = self.wavefront.evaluate(energy, mu[rows])

        # Integrate the first-photoelectron time over the count distribution conditioned on the observed charge.
        first = x[3] + propagation + optical + wave
        width = np.hypot(chromatic, .15)
        mean = np.maximum(ordered.total_pe * p / total, 1.e-20)
        charge_information = charge_metric.T @ (q[:, None] * charge_metric)
        value, partials, weight = ordered.score(time - first, sigma, width, frac, mean)
        jac = d_wave[:, None] * d_mu[rows]
        jac[:, :3] -= slope[:, None] * ray[rows]
        jac += d_optical
        jac[:, 3] = 1.
        dr, dw, df, dl = partials
        score = -dr @ jac + df @ frac_jac + dl @ charge_metric
        score[:3] -= (dw * chromatic * dchromatic / width) @ ray[rows]
        precision = jac.T @ (weight[:, None] * jac) + charge_information
        return charge_nll + value, (charge_jac + score) * offset, precision

    def estimate(self, seed, selected, initial):
        rows, q, timing, _ = selected
        if len(rows) < 35 or initial['angular_strength'] < .25:
            return None
        chart = np.asarray(initial['electron_direction'])
        a = np.eye(3)[np.argmin(abs(chart))]
        a -= (a @ chart) * chart
        a /= np.linalg.norm(a)
        axes = np.column_stack((a, np.cross(chart, a)))
        sigma = sigma_ns(q, self.late.output_factor, self.late.timing_model)
        energy = initial['electron_kinetic_mev']
        lobe = self.wavefront.interpolate(energy, self.wavefront.native_energy, self.wavefront.lobe)
        origin = np.r_[initial.get('wave_point', initial['corrected']),
                       initial.get('wave_t_ns', initial['t_ns']), 0., 0.]
        scale = np.array([80., 80., 80., 1., .30, .30])
        bounds = [(-7.5, 7.5)] * 3 + [(-3., 3.)] + [(-2., 2.)] * 2
        dark = max(.5 / q.sum(), .003)
        ordered = LatePhotoelectronOrder(q, response_settings=self.late.electronics)

        def derivatives(delta):
            value = origin + scale * delta
            u = chart + axes @ value[4:6]
            length = np.linalg.norm(u)
            u /= length
            du = (axes - u[:, None] * (u @ axes)) / length
            return self.predict(value, u, du, energy, lobe, rows, q, timing, sigma, dark, ordered)

        result = minimize(
            lambda v: derivatives(v)[:2], np.zeros(len(origin)), method='L-BFGS-B', jac=True, bounds=bounds,
            options=dict(maxiter=15, ftol=2.e-6, gtol=1.e-2, maxls=10)
        )
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            return None
        state = origin + scale * result.x
        if np.linalg.norm(state[:3] - seed) > 1250.:
            return None
        _, _, precision = derivatives(result.x)
        if np.linalg.cond(precision) > 1.e12:
            return None
        covariance = np.linalg.inv(precision)[:3, :3]
        centroid = electron_light_centroid(energy)
        direction = chart + axes @ state[4:6]
        direction /= np.linalg.norm(direction)
        covariance += self.intrinsic_covariance(centroid, direction)
        return dict(
            joint_point=state[:3], joint_t_ns=float(state[3]), joint_covariance=covariance, joint_direction=direction,
            joint_fit_evaluations=int(result.nfev), joint_kinetic_mev=float(energy)
        )

    @staticmethod
    def intrinsic_covariance(centroid, direction):
        return np.eye(3) * max(18., .40 * centroid)**2 + np.outer(direction, direction) * (.45 * centroid)**2
