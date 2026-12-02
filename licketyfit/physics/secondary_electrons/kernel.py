"""Positive Gaussian-field second moments and exact coefficient derivatives.

The native loop evaluates exp(f(x).f(y)-shift). The largest squared field norm bounds every exponent. Matrix
contractions integrate that kernel against the source quadrature and its observable controls. Symmetry halves the loop
work.
"""

import ctypes
from licketyfit.numerics.native import array_address
import numpy as np

def field_values(coefficients, basis):
    """Upper-triangular field coefficients remove arbitrary latent rotations."""
    r = basis.shape[1] - 1
    pairs = [(k, j) for k in range(r) for j in range(r + 1) if j == 0 or j > k]
    B = np.zeros((r, r + 1))
    for value, (k, j) in zip(coefficients, pairs):
        B[k, j] = value
    return basis @ B.T, pairs

def covariance_moments(kernel, F, pairs, q, H, basis, jacobian, shift):
    """Integrate the same positive kernel against observable controls H."""
    r = F.shape[1]
    measure = q[:, None] * H
    G = measure.T @ kernel @ measure
    if not jacobian:
        return G, None, shift
    M = (kernel @ (measure[:, :, None] * F[:, None, :]).reshape(len(q), -1)).reshape(len(q), H.shape[1], r)
    left = [measure * basis[:, j, None] for j in range(r + 1)]
    derivatives = []
    for k, j in pairs:
        half = left[j].T @ M[:, :, k]
        derivatives.append(half + half.T)
    # The common exp(-shift) derivative cancels in each G_ij/G_00 ratio.
    return G, np.asarray(derivatives), shift

class CovarianceKernel:
    def __init__(self, compiler):
        self.function = compiler.function(
            "source_covariance.cpp", [ctypes.c_int] * 2 + [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p],
            symbol="lf_source_covariance"
        )

    def matrix(self, coefficients, basis):
        """Build one scaled kernel; its derivatives reuse the same matrix."""
        F, pairs = field_values(coefficients, basis)
        r = F.shape[1]
        # Cauchy-Schwarz makes the largest diagonal the maximum Gram entry.
        diagonal = np.sum(F * F, axis=1)
        shift = float(diagonal.max())
        if not np.isfinite(shift):
            raise ValueError("Nonfinite source kernel exponent")
        fields = np.ascontiguousarray(F.T)
        kernel = np.empty((len(F), len(F)))
        status = self.function(len(F), r, array_address(fields), shift, array_address(kernel))
        if status:
            raise RuntimeError(("Source covariance kernel failed", status))
        return kernel, F, pairs, shift

    def scaled_kernel(self, coefficients, q, H, basis, jacobian=True):
        kernel, fields, pairs, shift = self.matrix(coefficients, basis)
        return covariance_moments(kernel, fields, pairs, q, H, basis, jacobian, shift)

    __call__ = scaled_kernel

def scaled_kernel(coefficients, q, H, basis, jacobian=True):
    F, pairs = field_values(coefficients, basis)
    exponent = F @ F.T
    shift = float(exponent.max())
    if not np.isfinite(shift):
        raise ValueError("Nonfinite source kernel exponent")
    kernel = np.exp(exponent - shift)
    return covariance_moments(kernel, F, pairs, q, H, basis, jacobian, shift)
