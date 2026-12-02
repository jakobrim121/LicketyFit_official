"""Exact low-count convolution grids for WCSim's charge response.

Each row stores (probability of no positive digit, grid origin, density). Direct convolution retains rare positive
charge tails that FFT roundoff can contaminate. Construction is cached and is outside the event-fit hot loop.
"""

from __future__ import annotations

import math
import numpy as np
from ..detectors.pmt_tables import (qpe_cdf, BIN_DENOMINATOR, INDEX_OFFSET, DIGITIZER_NOISE_SIGMA_PE)

from functools import lru_cache
from scipy.special import ndtr
from .spe_moments import ski_threshold_acceptance

def first_charge_bin(response_model: str) -> int:
    probability = np.diff(np.r_[0.0, qpe_cdf(response_model)])
    return min(INDEX_OFFSET, int(np.flatnonzero(probability > 0.0)[0]))

def single_pe_mass_grid(subbins: int, response_model: str = "wcsim_r14374_ski") -> tuple[np.ndarray, float]:
    subbins = int(subbins)
    if subbins < 2:
        raise ValueError("subbins must be at least two")
    cdf = qpe_cdf(response_model)
    probabilities = np.diff(np.concatenate(([0.0], cdf)))
    first = first_charge_bin(response_model)
    active = probabilities[first:]
    mass = np.repeat(active / float(subbins), subbins)
    mass /= float(np.sum(mass))
    dx = 1.0 / (BIN_DENOMINATOR * float(subbins))
    return np.ascontiguousarray(mass), dx

@lru_cache(maxsize=8)
def exact_response_grids(
    exact_n_max: int, subbins: int, response_model: str = "wcsim_r14374_ski"
) -> tuple[tuple[tuple[float, float, np.ndarray], ...], float]:
    """Build response grids as ``(zero_mass, x0, positive_density)``."""
    exact_n_max = int(exact_n_max)
    subbins = int(subbins)
    if exact_n_max < 1:
        raise ValueError("exact_n_max must be positive")
    single, dx = single_pe_mass_grid(subbins, response_model)
    origin = (first_charge_bin(response_model) - INDEX_OFFSET) / BIN_DENOMINATOR
    noise_sigma = DIGITIZER_NOISE_SIGMA_PE
    pad = int(math.ceil(8.0 * noise_sigma / dx))
    offsets = np.arange(-pad, pad + 1, dtype=np.float64) * dx
    gaussian_density = np.exp(-0.5 * (offsets / noise_sigma)**2) / (math.sqrt(2.0 * math.pi) * noise_sigma)
    gaussian_density /= float(np.sum(gaussian_density) * dx)

    current = single
    output: list[tuple[float, float, np.ndarray]] = []
    for npe in range(1, exact_n_max + 1):
        raw_x0 = float(npe) * origin + 0.5 * float(npe) * dx
        raw_x = raw_x0 + np.arange(current.size, dtype=np.float64) * dx
        acceptance = ski_threshold_acceptance(raw_x)
        accepted_mass = current * acceptance
        rejected_mass = float(np.sum(current * (1.0 - acceptance)))
        negative_after_smear = float(np.sum(accepted_mass * ndtr(-raw_x / noise_sigma)))
        zero_mass = min(max(rejected_mass + negative_after_smear, 0.0), 1.0)
        # Both operands are nonnegative.  Direct convolution preserves relative accuracy in rare charge tails.  FFT
        # absolute roundoff (~1e-17) can otherwise dominate the Poisson mixture at low trial PE mean and assign high
        # observed charge to spuriously low latent counts. Grids are built once, cached, and shared before event
        # fitting.
        density = np.convolve(accepted_mass, gaussian_density, mode="full")
        density = np.maximum(np.asarray(density, dtype=np.float64), 0.0)
        smeared_x0 = raw_x0 - float(pad) * dx
        density = np.frombuffer(np.ascontiguousarray(density).tobytes(order="C"), dtype=np.float64)
        output.append((zero_mass, smeared_x0, density))
        if npe != exact_n_max:
            current = np.convolve(current, single, mode="full")
            current = np.maximum(np.asarray(current, dtype=np.float64), 0.0)
            current /= float(np.sum(current))
    return tuple(output), dx
