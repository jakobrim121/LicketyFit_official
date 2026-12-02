"""Threshold-censored compound-SPE response for a recorded event.

Low photon counts use tabulated convolutions. Above 24 photons the supplied model uses a fourth-order Edgeworth density;
this approximation is preserved. Zero charge means no positive prompt digit and includes threshold rejection. Positive
charge entries are probability densities, not discrete masses.
"""

from __future__ import annotations

import math
import numpy as np
from ..detectors.pmt_tables import DIGITIZER_NOISE_SIGMA_PE, DIGITIZER_CHARGE_FACTOR

from .spe_moments import charge_cumulants
from .charge_grids import exact_response_grids

def edgeworth_density(raw_charge: np.ndarray, npe: np.ndarray, response_model: str = "wcsim_r14374_ski") -> np.ndarray:
    """Vectorized high-occupancy densities for many latent PE counts.

    Rows index latent integer counts; columns index observed PMT charges. Broadcasting shares charge powers across
    counts without changing the supplied arithmetic order.
    """
    charge = np.asarray(raw_charge, dtype=np.float64)[None, :]
    counts = np.asarray(npe, dtype=np.float64)[:, None]
    qmean, qvar, qc3, qc4 = charge_cumulants(response_model)
    mean = counts * qmean
    variance = counts * qvar + DIGITIZER_NOISE_SIGMA_PE**2
    sigma = np.sqrt(variance)
    z = (charge - mean) / sigma
    gaussian = np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sigma)
    standardized3 = counts * qc3 / variance**1.5
    standardized4 = counts * qc4 / variance**2
    z2 = z * z
    z3 = z2 * z
    z4 = z2 * z2
    z6 = z3 * z3
    h3 = z3 - 3.0 * z
    h4 = z4 - 6.0 * z2 + 3.0
    h6 = z6 - 15.0 * z4 + 45.0 * z2 - 15.0
    correction = (1.0 + standardized3 * h3 / 6.0 + standardized4 * h4 / 24.0 + standardized3**2 * h6 / 72.0)
    return np.maximum(gaussian * correction, 1.0e-300)

def compound_response(
    observed_charge: np.ndarray, *, n_cap: int, exact_n_max: int = 24, subbins: int = 16,
    response_model: str = "wcsim_r14374_ski"
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute ``p(observed digit | N true PE)`` for one event.

    A zero array entry means no positive prompt digit.  It includes both the stochastic SK-I threshold rejection and the
    negligible accepted-but-negative electronics tail.  A positive entry is an analog charge density.
    """
    observed = np.asarray(observed_charge, dtype=np.float64)
    if observed.ndim != 1 or np.any(~np.isfinite(observed)) or np.any(observed < 0.0):
        raise ValueError("observed_charge must be a finite nonnegative vector")
    n_cap = int(n_cap)
    exact_n_max = min(int(exact_n_max), n_cap)
    if n_cap < 1 or exact_n_max < 1:
        raise ValueError("n_cap and exact_n_max must be positive")

    grids, dx = exact_response_grids(exact_n_max, int(subbins), response_model)
    response = np.zeros((observed.size, n_cap + 1), dtype=np.float64)
    zero = observed <= 0.0
    positive = ~zero
    response[zero, 0] = 1.0
    raw_observed = observed[positive] / DIGITIZER_CHARGE_FACTOR

    for npe, (zero_mass, x0, density) in enumerate(grids, start=1):
        if np.any(zero):
            response[zero, npe] = zero_mass
        if np.any(positive):
            coordinate = (raw_observed - x0) / dx
            lower = np.floor(coordinate).astype(np.int64)
            fraction = coordinate - lower
            valid = (lower >= 0) & (lower + 1 < density.size)
            values = np.zeros(raw_observed.size, dtype=np.float64)
            if np.any(valid):
                indices = lower[valid]
                values[valid] = ((1.0 - fraction[valid]) * density[indices] +
                                 fraction[valid] * density[indices + 1]) / DIGITIZER_CHARGE_FACTOR
            response[positive, npe] = values

    if np.any(positive) and exact_n_max < n_cap:
        high_counts = np.arange(exact_n_max + 1, n_cap + 1, dtype=np.float64)
        response[positive, exact_n_max +
                 1:] = (edgeworth_density(raw_observed, high_counts, response_model).T / DIGITIZER_CHARGE_FACTOR)

    # The likelihood's Poisson truncation needs to reach the response support implied by charge, even when a trial
    # lambda is initially very small.
    qmean, qvar, _qc3, _qc4 = charge_cumulants(response_model)
    effective_count = np.maximum(observed / (DIGITIZER_CHARGE_FACTOR * qmean), 0.0)
    count_spread = (math.sqrt(qvar) / qmean) * np.sqrt(effective_count + 1.0)
    n_from_charge = np.ceil(effective_count + 12.0 * count_spread + 12.0).astype(np.int64)
    n_from_charge = np.minimum(n_from_charge, n_cap)
    return np.ascontiguousarray(response), np.ascontiguousarray(n_from_charge)
