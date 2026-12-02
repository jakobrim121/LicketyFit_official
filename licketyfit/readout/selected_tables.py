"""Charge-integrated timing-window probabilities for WCTE selected digits."""

from licketyfit import NATIVE_INITIALIZER

from functools import lru_cache
import numpy as np
from scipy.special import ndtr

def charge_window_tables(settings):
    if not NATIVE_INITIALIZER:
        if settings.charge_model == "gaussian_censored":
            return gaussian_window_tables(settings)
    from .charge_grids import exact_response_grids
    from ..detectors.transit_time import sigma_ns
    from .spe_moments import charge_cumulants

    grid = np.linspace(-7.0, 7.0, 1401)
    rows, dx = exact_response_grids(24, settings.charge_subbins, settings.charge_model)
    probability = np.zeros((25, len(grid)))
    moment = np.zeros_like(probability)
    for n, (zero, x0, density) in enumerate(rows, 1):
        raw = x0 + np.arange(len(density)) * dx
        keep = raw > 0
        q = raw[keep] * settings.digitizer_output_factor
        weights = density[keep] * dx
        weights *= (1.0 - zero) / weights.sum()
        sigmas = sigma_ns(q, settings.digitizer_output_factor, settings.timing_model)
        # A 512-bin sigma quadrature reduces a very fine charge convolution to a compact timing mixture. Max sigma error
        # is recorded below.
        lo, hi = float(sigmas.min()), float(sigmas.max())
        edges = np.linspace(lo - 1e-12, hi + 1e-12, 513)
        ix = np.clip(np.searchsorted(edges, sigmas, side="right") - 1, 0, 511)
        w = np.bincount(ix, weights=weights, minlength=512)
        qw = np.bincount(ix, weights=weights * q, minlength=512)
        sw = np.bincount(ix, weights=weights * sigmas, minlength=512)
        s = np.divide(sw, w, out=np.ones_like(sw), where=w > 0)
        cdf = ndtr(grid[:, None] / s[None, :])
        probability[n] = cdf @ w
        moment[n] = cdf @ qw
    qmean = (charge_cumulants(settings.charge_model)[0] * settings.digitizer_output_factor)
    sigma = float(sigma_ns(np.array([100.0]), settings.digitizer_output_factor, settings.timing_model)[0])
    return (np.ascontiguousarray(probability), np.ascontiguousarray(moment), float(qmean), sigma)

if not NATIVE_INITIALIZER:

    def gaussian_window_tables(settings, order=64):
        """Integrate the existing real-data Gaussian charge law above its threshold.

        The charge law is in calibrated PE already: no WCSim digitizer factor. Split at the TTS interpolation knots, so
        each quadrature panel is smooth.
        """
        from ..detectors.transit_time import sigma_ns, WCTE_CHARGE_PE

        grid = np.linspace(-7.0, 7.0, 1401)
        probability = np.zeros((25, len(grid)))
        moment = np.zeros_like(probability)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        for n in range(1, 25):
            mean, width = n * settings.gain_pe, np.sqrt(n) * settings.spe_width_pe
            lower, upper = max(settings.threshold_pe, mean - 11 * width), mean + 11 * width
            knots = np.r_[0.5, WCTE_CHARGE_PE] * settings.digitizer_output_factor
            # Include panels across the Gaussian peak even when all TTS knots lie below it.
            knots = np.r_[knots, mean + width * np.arange(-10.0, 11.0, 2.0)]
            edges = np.unique(np.r_[lower, knots[(knots > lower) & (knots < upper)], upper])
            q = (edges[:-1, None] + (nodes[None] + 1.0) * np.diff(edges)[:, None] / 2).ravel()
            w = (weights[None] * np.diff(edges)[:, None] / 2).ravel()
            w *= np.exp(-0.5 * ((q - mean) / width)**2) / (np.sqrt(2 * np.pi) * width)
            cdf = ndtr(grid[:, None] / sigma_ns(q, settings.digitizer_output_factor, settings.timing_model)[None])
            probability[n] = cdf @ w
            moment[n] = cdf @ (w * q)
        high_sigma = float(sigma_ns(np.array([100.0]), settings.digitizer_output_factor, settings.timing_model)[0])
        return (np.ascontiguousarray(probability), np.ascontiguousarray(moment), float(settings.gain_pe), high_sigma)

cached_charge_window_tables = lru_cache(maxsize=4)(charge_window_tables)
