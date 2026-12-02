"""Threshold-censored Gaussian single-photoelectron charge response.

This is the independently calibrated real-WCTE response. WCSim uses the tabulated SPE response in ``wcsim_charge``
instead. Charge is measured in PE; the response for N photoelectrons has mean N*gain and width sqrt(N)*sigma.
"""

import numpy as np
from scipy.special import log_ndtr

def compound_response(observed_charge, gain, spe_sigma, threshold, count_cap):
    """Return P(Q | N) for every channel and a conservative count cutoff.

    Q=0 records a censored channel: integrate the density below threshold. Q>0 records a density at the measured charge.
    Neither calculation uses the track prediction, so these arrays are prepared once per event.
    """
    observed = np.asarray(observed_charge, dtype=np.float64)
    count_cap = int(count_cap)
    counts = np.arange(count_cap + 1, dtype=np.float64)[1:]
    sqrt_counts = np.sqrt(counts)
    response = np.zeros((observed.size, count_cap + 1), dtype=np.float64)

    censored = observed <= 0.0
    response[censored, 0] = 1.0
    if np.any(censored):
        z = (float(threshold) - counts * float(gain)) / (float(spe_sigma) * sqrt_counts)
        response[censored, 1:] = np.exp(log_ndtr(z))[None, :]
    positive = ~censored
    if np.any(positive):
        sigma = float(spe_sigma) * sqrt_counts
        z = (observed[positive, None] - counts[None, :] * float(gain)) / sigma[None, :]
        response[positive, 1:] = np.exp(-0.5 * z * z - np.log(sigma)[None, :] - 0.5 * np.log(2.0 * np.pi))

    charge_in_counts = np.maximum(observed, 0.0) / float(gain)
    relative_width = float(spe_sigma) / float(gain)
    count_bound = np.ceil(charge_in_counts + 12.0 * relative_width * np.sqrt(charge_in_counts + 1.0) +
                          12.0).astype(np.int64)
    count_bound = np.minimum(count_bound, count_cap)
    return np.ascontiguousarray(response), np.ascontiguousarray(count_bound)
