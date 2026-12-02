"""Same empty-channel polynomial, with immutable response reuse and fused assembly."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import math
import numpy as np
from numba import njit

@lru_cache(maxsize=16)
def coefficients(key, degree):
    zero = np.frombuffer(key, dtype=np.float64)
    s = np.zeros(degree + 1)
    s[0] = 1.0
    for k in range(1, min(len(zero), degree + 1)):
        s[k] = zero[k] / math.factorial(k)
    log_s = np.zeros(degree + 1)
    for k in range(1, degree + 1):
        log_s[k] = s[k] - sum(j * log_s[j] * s[k - j] for j in range(1, k)) / k
    coeff = -log_s
    coeff[1] += 1.0
    coeff.flags.writeable = False
    return coeff

def identical_rows(workspace, zero):
    key = zero.tobytes()
    saved = getattr(workspace, "_exact_empty_row_mask", None)
    if saved is None or saved[0] is not workspace.response or saved[1] != key:
        saved = (workspace.response, key, np.all(workspace.response == zero, axis=1))
        workspace._exact_empty_row_mask = saved
    return saved[2]

@njit(cache=True)
def assemble(base, electron, products):
    degree = products.shape[0] - 1
    n = base.shape[1]
    out = np.zeros((n, degree + 1))
    for start in range(0, n, 64):
        for j in range(degree + 1):
            for k in range(j, degree + 1):
                for i in range(start, min(start + 64, n)):
                    out[i, j] += (products[j, k] * base[k - j, i]) * electron[j, i]
    return out

def matrix(coeff, bb, dd):
    degree = len(coeff) - 1
    base = np.array([bb**k for k in range(degree + 1)])
    electron = np.array([dd**k for k in range(degree + 1)])
    products = np.zeros((degree + 1, degree + 1))
    for j in range(degree + 1):
        for k in range(j, degree + 1):
            products[j, k] = coeff[k] * math.comb(k, j)
    return assemble(base, electron, products)

@contextmanager
def installed():
    from licketyfit.readout import empty_charge_sum as module
    from licketyfit_fast.runtime_iwcd.empty_charge_workspace import initialize

    with patch.object(module.ZeroChargeMoments, "__init__", initialize):
        yield
