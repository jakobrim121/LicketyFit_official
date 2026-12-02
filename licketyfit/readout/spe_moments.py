"""SPE charge cumulants and the SK-I threshold acceptance probability.

These are detector-response properties. No predicted track, truth information, or event-dependent charge normalization
enters their calculation.
"""

from __future__ import annotations

import numpy as np
from ..detectors.pmt_tables import qpe_cdf, BIN_DENOMINATOR, INDEX_OFFSET

def charge_cumulants(response_model: str = "wcsim_r14374_ski") -> tuple[float, float, float, float]:
    """Return mean, variance, third cumulant and fourth cumulant."""
    cdf = qpe_cdf(response_model)
    probability = np.diff(np.concatenate(([0.0], cdf)))
    indices = np.arange(cdf.size, dtype=np.float64)
    low = (indices - INDEX_OFFSET) / BIN_DENOMINATOR
    high = low + 1.0 / BIN_DENOMINATOR
    raw = []
    for order in range(1, 5):
        moment = (high**(order + 1) - low**(order + 1)) / ((order + 1) * (high - low))
        raw.append(float(probability @ moment))
    mean = raw[0]
    variance = raw[1] - mean * mean
    central3 = raw[2] - 3.0 * mean * raw[1] + 2.0 * mean**3
    central4 = raw[3] - 4.0 * mean * raw[2] + 6.0 * mean * mean * raw[1] - 3.0 * mean**4
    cumulant4 = central4 - 3.0 * variance * variance
    return mean, variance, central3, cumulant4

def ski_threshold_acceptance(raw_charge_pe: np.ndarray | float) -> np.ndarray:
    """Return the SK-I digit-acceptance probability used by WCSim."""
    raw = np.asarray(raw_charge_pe, dtype=np.float64)
    x = raw + 0.1
    polynomial = -0.06374 + x * (
        3.748 + x * (
            -63.23 + x * (
                452.0 + x *
                (-1449.0 + x * (2513.0 + x * (-2529.0 + x * (1472.0 + x * (-452.2 + x * (51.34 + x * 2.370))))))
            )
        )
    )
    # Keep a probability in [0, 1], including the IWCD negative-charge tail.
    return np.where(x < 1.1, np.clip(polynomial, 0.0, 1.0), 1.0)
