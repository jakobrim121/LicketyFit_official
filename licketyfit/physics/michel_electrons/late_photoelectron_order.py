"""First-photon timing with a compound SPE charge measurement.

The raw timestamp is the first detected photon, with one PMT transit-time
smear applied after that minimum. Before smearing, the two transport families
are a Gaussian direct pulse and a delayed exponential return.
"""

from dataclasses import replace

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, log_ndtr, logsumexp, ndtr, ndtri_exp

from licketyfit.readout.spe_moments import charge_cumulants
from licketyfit.readout.wcsim_charge import compound_response

LOG_NORM = -.5 * np.log(2. * np.pi)
RETURN_NS = 6.
OUTLIER_DENSITY = .01 / 40.
MODEL = 'wcsim_r12199_ski'

class LatePhotoelectronOrder:
    def __init__(self, charge, *, order=10, response_settings=None):
        gaussian = response_settings is not None and response_settings.charge_model == 'gaussian_censored'
        if gaussian:
            gain, variance = response_settings.gain_pe, response_settings.spe_width_pe**2
            digit_gain = gain
        else:
            model = MODEL if response_settings is None else response_settings.charge_model
            gain, variance, *_ = charge_cumulants(model)
            digit_gain = (.985 if response_settings is None else response_settings.digitizer_output_factor) * gain
        count = charge.max() / digit_gain
        cap = max(14, int(np.ceil(count + 9. * np.sqrt((count + 1.) * variance) / gain + 4.)))
        if response_settings is None:
            response, _ = compound_response(charge, n_cap=cap, response_model=MODEL)
        else:
            settings = replace(response_settings, count_cap=cap)
            response, _ = settings.charge_response(charge)
        n = np.arange(1., cap + 1.)
        with np.errstate(divide='ignore'):
            self.base = np.log(response[:, 1:]) - gammaln(1. + n)
        self.counts = n
        self.total_pe = float(charge.sum() / digit_gain)
        nodes, weight = hermgauss(order)
        self.normal = np.sqrt(2.) * nodes
        self.normal_weight = weight / np.sqrt(np.pi)
        nodes, weight = leggauss(order)
        self.log_tail_probability = np.log(.5 * (1. - nodes))
        self.return_weight = .5 * weight

    def count_distribution(self, mean):
        log_weight = self.base + np.log(mean)[:, None] * self.counts
        return np.exp(log_weight - logsumexp(log_weight, axis=1, keepdims=True))

    def polynomial(self, fraction, width, time, probability):
        """Average n times the (n−1)-photon survival and its derivatives."""
        z = time / width
        gaussian = ndtr(-z)
        returns = np.exp(-np.maximum(time, 0.) / RETURN_NS)
        survival = np.clip(fraction * gaussian + (1. - fraction) * returns, 0., 1.)
        powers = survival[:, :, None]**(self.counts[None, None, :] - 1.)
        n_probability = probability * self.counts
        value = np.einsum('ijk,ik->ij', powers, n_probability)
        gradient_s = np.einsum('ijk,ik->ij', powers[:, :, :-1], n_probability[:, 1:] * (self.counts[1:] - 1.))
        mean_count = probability @ self.counts
        gradient_pe = np.einsum('ijk,ik->ij', powers, n_probability * (self.counts - mean_count[:, None]))
        gaussian_density = np.exp(LOG_NORM - .5 * z * z) / width
        return (
            value, -gradient_s * (fraction * gaussian_density + (1. - fraction) * returns * (time > 0.) / RETURN_NS),
            gradient_s * fraction * z * gaussian_density, gradient_s * (gaussian - returns), gradient_pe
        )

    def score(self, residual, instrumental, width, fraction, mean):
        raw_variance = width**2
        tts_variance = instrumental**2
        direct_variance = raw_variance + tts_variance
        direct_ratio = raw_variance / direct_variance
        direct_blur = instrumental * width / np.sqrt(direct_variance)
        direct_time = (residual * direct_ratio)[:, None] + direct_blur[:, None] * self.normal
        direct_dr = direct_ratio[:, None]
        direct_dw = ((2. * residual * width * tts_variance / direct_variance**2)[:, None] +
                     (tts_variance / direct_variance)[:, None]**1.5 * self.normal)
        direct_log = LOG_NORM - .5 * (np.log(direct_variance) + residual**2 / direct_variance)
        direct_raw = np.exp(direct_log)
        direct_score_r = -residual / direct_variance
        direct_score_w = width * (residual**2 - direct_variance) / direct_variance**2

        return_mean = residual - tts_variance / RETURN_NS
        z = return_mean / instrumental
        log_return_probability = log_ndtr(z)
        tail_quantile = ndtri_exp(log_return_probability[:, None] + self.log_tail_probability)
        return_time = return_mean[:, None] - instrumental[:, None] * tail_quantile
        return_dr = 1. - np.exp(.5 * (tail_quantile**2 - z[:, None]**2) + self.log_tail_probability)
        return_raw = np.exp(
            -np.log(RETURN_NS) + .5 * tts_variance / RETURN_NS**2 - residual / RETURN_NS + log_return_probability
        )
        return_score_r = -1. / RETURN_NS + np.exp(LOG_NORM - .5 * z * z - log_return_probability) / instrumental

        f = fraction[:, None]
        probability = self.count_distribution(mean)
        points = np.column_stack((direct_time, return_time))
        parts = self.polynomial(f, width[:, None], points, probability)
        (d, h), (dt, ht), (dw, hw), (df, hf), (dl, hl) = [np.split(term, 2, axis=1) for term in parts]
        dwgt, rwgt = self.normal_weight, self.return_weight
        early_amplitude = .99 * direct_raw * fraction
        late_amplitude = .99 * return_raw * (1. - fraction)
        early = early_amplitude * (d @ dwgt)
        late = late_amplitude * (h @ rwgt)
        density = early + late + OUTLIER_DENSITY
        dr = early * direct_score_r + late * return_score_r + early_amplitude * (
            (dt * direct_dr) @ dwgt
        ) + late_amplitude * ((ht * return_dr) @ rwgt)
        dwidth = early * direct_score_w + early_amplitude * ((dw + dt * direct_dw)
                                                             @ dwgt) + late_amplitude * (hw @ rwgt)
        dfraction = .99 * (direct_raw * (d @ dwgt) - return_raw *
                           (h @ rwgt)) + early_amplitude * (df @ dwgt) + late_amplitude * (hf @ rwgt)
        dmean = early_amplitude * (dl @ dwgt) + late_amplitude * (hl @ rwgt)
        derivatives = -np.vstack((dr, dwidth, dfraction, dmean)) / density
        return -float(np.log(density).sum()), derivatives, early / (density * direct_variance)
