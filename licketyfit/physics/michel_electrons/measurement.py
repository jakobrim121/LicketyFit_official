"""Localize a delayed Cherenkov burst from recorded IWCD digits."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.special import log_ndtr

from licketyfit.detectors.layout import DetectorLayout
from licketyfit.detectors.transit_time import sigma_ns

SLOWNESS = 1.384730463081079 / 299.792458
M_E = .51099895

def electron_light_centroid(energy):
    """CSDA range with collisional loss and the radiation-length term."""
    kinetic = np.linspace(float(energy), .27, 64)
    pressure = kinetic + M_E
    momentum = np.sqrt(kinetic * (kinetic + 2. * M_E))
    beta = momentum / pressure
    stopping = .20 + kinetic / 360.8
    path = cumulative_trapezoid(1. / stopping, -kinetic, initial=0.)
    theta = cumulative_trapezoid((13.6 / (momentum * beta))**2 / 360.8, path, initial=0.)
    projected = cumulative_trapezoid(np.exp(-theta), path, initial=0.)
    weight = np.maximum(1. - 1. / (1.344 * beta)**2, 0.)
    return float(trapezoid(projected * weight, path) / max(trapezoid(weight, path), 1.e-30))

class LateBurst:
    def __init__(
        self, assets, aperture, electron_source, *, physical_spe_mean=False, layout=None, channel_mapping=None,
        response_settings=None, slowness=SLOWNESS
    ):
        from licketyfit.io.hits import ChannelMapping

        assets = Path(assets)
        self.layout = DetectorLayout.load(
            assets / 'detectors/iwcd_simulation.npz', detector='IWCD'
        ) if layout is None else layout
        self.position = self.layout.position_mm
        self.normal = self.layout.inward_normal
        ids = tuple(self.layout.geometry_id)
        self.channels = (
            ChannelMapping.from_wcsim_file(assets / 'detectors/iwcd_mapping.txt', ids)
            if channel_mapping is None else channel_mapping
        )
        if self.channels.active_geometry_ids != ids:
            raise ValueError('Delayed PMT mapping differs from the active IWCD geometry')
        self.electronics = response_settings
        self.slowness = float(slowness)
        self.output_factor = .985 if response_settings is None else response_settings.digitizer_output_factor
        self.timing_model = 'iwcd_r12199' if response_settings is None else response_settings.timing_model
        table = json.loads(Path(aperture).read_text())
        index = table['wavelength_nm'].index(400.)
        self.pupil_cos = np.cos(np.deg2rad(table['angle_deg']))[::-1].copy()
        values = np.asarray(table['area_x_t'])[index]
        self.area = values[::-1, 0].copy()
        self.pupil_shift = (values[:, 2] / np.maximum(values[:, 0], 1.e-15))[::-1].copy()
        self.mean_digit_per_pe = 1.
        if response_settings is not None and response_settings.charge_model == 'gaussian_censored':
            self.mean_digit_per_pe = response_settings.gain_pe
        elif physical_spe_mean:
            from licketyfit.readout.spe_moments import charge_cumulants

            self.mean_digit_per_pe = .985 * charge_cumulants('wcsim_r12199_ski')[0]
        with np.load(electron_source) as release:
            self.energy = release['kinetic_energy_mev']
            # The zeroth moment integrates the native QE-weighted light
            # over the electron's entire angular distribution.
            self.yield_table = release['coefficients'][0] * ((1. / 137.035999139) / (197.3269804e-7)) * 4. / (3. * .73)

    def cluster(self, seed, raw_id, charge, time):
        usable = (charge > 0.) & (time >= 115.) & (time <= 18000.)
        mapping = self.channels.raw_to_channel
        identifiers = raw_id[usable]
        pmt = np.fromiter((mapping.get(int(raw) + self.channels.id_offset, -1) for raw in identifiers), dtype=np.int64,
                          count=len(identifiers))
        q, t = charge[usable], time[usable]
        accepted = pmt >= 0
        pmt, q, t = pmt[accepted], q[accepted], t[accepted]
        if len(pmt) < 18:
            return None
        corrected = t - self.slowness * np.linalg.norm(self.position[pmt] - seed, axis=1)
        order = np.argsort(corrected, kind='stable')
        pmt, q, t, corrected = (x[order] for x in (pmt, q, t, corrected))
        end = np.searchsorted(corrected, corrected + 7., side='right')
        peak = np.argmax(end - np.arange(len(end)))
        if end[peak] - peak < 15:
            return None
        time_center = float(np.median(corrected[peak:end[peak]]))
        live = np.flatnonzero((corrected >= time_center - 7.) & (corrected <= time_center + 32.))
        _, first = np.unique(pmt[live], return_index=True)
        pick = live[first]
        return pmt[pick], q[pick], t[pick], time_center

    def point_fit(self, seed, selected, *, wavefront=None, direction=None, energy=None):
        rows, q, measured, clock = selected
        receivers, normal = self.position[rows], self.normal[rows]
        instrument = np.hypot(sigma_ns(q, self.output_factor, self.timing_model), .25)
        point = np.r_[np.asarray(seed, float), clock]
        tau = 6.
        signal = .76
        normal_const = -.5 * np.log(2. * np.pi)

        def predict(value):
            difference = value[:3] - receivers
            distance = np.linalg.norm(difference, axis=1)
            unit = difference / np.maximum(distance[:, None], 1.e-8)
            facing = np.einsum('ij,ij->i', unit, normal)
            delay = np.interp(facing, self.pupil_cos, self.pupil_shift)
            j = np.clip(np.searchsorted(self.pupil_cos, facing) - 1, 0, len(self.pupil_cos) - 2)
            slope = np.diff(self.pupil_shift)[j] / np.diff(self.pupil_cos)[j]
            slope[(facing <= self.pupil_cos[0]) | (facing >= self.pupil_cos[-1])] = 0.
            derivative = self.slowness * unit + slope[:, None] * (normal - facing[:, None] *
                                                                  unit) / np.maximum(distance[:, None], 1.e-8)
            core_probability = signal
            width = instrument
            if wavefront is not None:
                cosine = -unit @ direction
                if hasattr(wavefront, 'first_arrival'):
                    offset, sensitivity, lobe, spread = wavefront.first_arrival(energy, cosine, q)
                    width = np.hypot(instrument, spread)
                else:
                    offset, sensitivity, lobe = wavefront.evaluate(energy, cosine)
                delay += offset
                derivative += sensitivity[:, None] * (-direction - cosine[:, None] * unit) / distance[:, None]
                core_probability = np.clip(lobe / (lobe + .25), .05, .97)
            residual = measured - (value[3] + self.slowness * distance + delay)
            z = residual / width
            log_core = np.log(core_probability) - np.log(width) + normal_const - .5 * z * z
            log_tail = np.log((.99 - core_probability) / tau
                              ) + .5 * (width / tau)**2 - residual / tau + log_ndtr(z - width / tau)
            log_data = np.logaddexp(np.logaddexp(log_core, log_tail), np.log(.01 / 40.))
            weighted = np.exp(log_core - log_data) / width**2
            J = np.column_stack((derivative, np.ones(len(rows))))
            return -float(log_data.sum()), residual, J, weighted, width

        for _ in range(8):
            nll, residual, J, w, _ = predict(point)
            information = J.T @ (w[:, None] * J)
            if np.linalg.cond(information) > 1.e11 or w.sum() < 7.:
                return None
            change = np.linalg.solve(information, J.T @ (w * residual))
            scale = min(1., 250. / max(np.linalg.norm(change[:3]), 1.e-20))
            for _ in range(4):
                if predict(point + scale * change)[0] <= nll:
                    point += scale * change
                    break
                scale *= .5
            if np.linalg.norm(scale * change[:3]) < 1.:
                break
        nll, residual, J, w, width = predict(point)
        info = J.T @ (w[:, None] * J)
        if np.linalg.cond(info) > 1.e11 or not np.isfinite(point).all():
            return None
        covariance = np.linalg.inv(info)[:3, :3]
        if np.linalg.norm(point[:3] - seed) > 1800.:
            return None
        return point, covariance, float((w * width**2).sum())

    def estimate(self, seed, raw_id, charge, time, *, wavefront=None):
        selected = self.cluster(seed, np.asarray(raw_id, int), np.asarray(charge, float), np.asarray(time, float))
        if selected is None:
            return None
        solution = self.point_fit(seed, selected)
        if solution is None:
            return None
        rows, q, _, _ = selected
        point, covariance, effective = solution
        position = point[:3]

        ray = self.position - position
        distance = np.linalg.norm(ray, axis=1)
        outgoing = ray / np.maximum(distance[:, None], 1.e-6)
        cosine = -np.einsum('ij,ij->i', outgoing, self.normal)
        area = np.interp(cosine, self.pupil_cos, self.area, left=0.)
        exposure = area * np.exp(-distance / 90000.) / (4. * np.pi * (distance**2 + 60.**2))
        exposure /= max(exposure.sum(), 1.e-30)
        total_charge = float(q.sum())
        photoelectrons = total_charge / self.mean_digit_per_pe
        centre = exposure @ outgoing
        contrast = outgoing - centre
        moments = contrast.T @ (exposure[:, None] * contrast)
        observed = q @ contrast[rows] / max(total_charge, 1.e-30)
        direct = np.linalg.solve(moments + np.eye(3) * .015, observed)
        strength = float(np.linalg.norm(direct))
        variance = float(np.trace(np.linalg.inv(moments + np.eye(3) * .015))) / max(photoelectrons, 1.)
        fidelity = strength**2 / max(strength**2 + variance, 1.e-30)
        effective_area = np.sum(
            area * np.exp(-distance / 90000.) / (4. * np.pi * (distance**2 + 60.**2)) * (1. + outgoing @ direct)
        )
        energy = float(np.interp(photoelectrons / max(effective_area, 1.e-6), self.yield_table, self.energy))
        energy = np.clip(energy, 5., 52.83)
        centroid = electron_light_centroid(energy)
        direction = direct / max(strength, 1.e-20)
        optical = centroid * fidelity * direction
        shower = max(18., .40 * centroid)
        point_error = covariance + np.eye(3) * (shower**2 + centroid**2 / 3.)
        vertex_error = covariance + np.eye(3) * (shower**2 + (1. - fidelity) * centroid**2 / 3.)
        result = dict(
            point=position, corrected=position - optical, covariance=point_error, corrected_covariance=vertex_error,
            t_ns=float(point[3]), n_channels=len(rows), charge_pe=total_charge, electron_kinetic_mev=energy,
            electron_direction=direction, angular_strength=strength, adjustment_mm=float(np.linalg.norm(optical)),
            core_effective=effective
        )
        if wavefront is not None and effective >= 20. and strength > .25:
            anchor = position - optical
            model = self.point_fit(
                anchor, (rows, q, selected[2], float(point[3])), wavefront=wavefront, direction=direction, energy=energy
            )
            if model is not None:
                flash, new_covariance, new_support = model
                # Intrinsic dispersion after averaging over the unknown
                # electron path and its inferred initial direction.
                intrinsic = shower**2 + (1. - fidelity) * centroid**2 / 3.
                result.update(
                    wave_point=flash[:3], wave_t_ns=float(flash[3]),
                    wave_covariance=new_covariance + np.eye(3) * intrinsic, wave_effective=new_support
                )
        return result
