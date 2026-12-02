"""Expected PE-rate information under the existing analog digit response."""

from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from licketyfit.readout import gaussian_charge
from licketyfit.readout.spe_moments import charge_cumulants
from licketyfit.readout.wcsim_charge import compound_response

@lru_cache(maxsize=4)
def information_table(model, exact_count_max=24, subbins=16, gaussian_settings=None):
    rate = np.geomspace(.0001, 48., 321)
    charge_step = .02 if gaussian_settings is None else .02 * gaussian_settings[0]
    charge = np.r_[0., (np.arange(7250) + .5) * charge_step]
    counts = np.arange(145, dtype=float)
    if gaussian_settings is None:
        response, _ = compound_response(
            charge, response_model=model, n_cap=len(counts) - 1, exact_n_max=exact_count_max, subbins=subbins
        )
        mean, variance, _, _ = charge_cumulants(model)
    else:
        mean, spread, threshold = gaussian_settings
        response, _ = gaussian_charge.compound_response(charge, mean, spread, threshold, len(counts) - 1)
        variance = spread**2
    response = response.T
    response[:, 1:] *= charge_step
    response /= response.sum(axis=1, keepdims=True)
    node = rate[:, None]
    probability = np.exp(counts * np.log(node) - node - gammaln(counts + 1.))
    marginal = probability @ response
    # The observed-charge score is (E[N | Q] - lambda)/lambda. Sum its
    # squared expectation with separate treatment of the zero-digit atom.
    score_mass = (probability * (counts - node)) @ response
    score = np.divide(score_mass**2, marginal, out=np.zeros_like(marginal), where=marginal > 0.)
    efficiency = np.clip(score.sum(axis=1) / rate, 0., 1.)
    asymptotic = mean**2 / (mean**2 + variance)
    return np.log(rate), efficiency, asymptotic

def charge_information(mean, settings):
    rate = np.maximum(np.asarray(mean), .015)
    gaussian = ((settings.gain_pe, settings.spe_width_pe,
                 settings.threshold_pe) if settings.charge_model == 'gaussian_censored' else None)
    rate_grid, efficiency, asymptotic = information_table(
        settings.charge_model, settings.exact_count_max, settings.charge_subbins, gaussian
    )
    relative = np.interp(np.log(rate), rate_grid, efficiency)
    upper = np.exp(rate_grid[-1])
    relative = np.where(rate > upper, asymptotic + (efficiency[-1] - asymptotic) * upper / rate, relative)
    return relative / rate
