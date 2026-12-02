"""Exact cached empty-charge initializer, formerly assembled from source text.

The polynomial degree, low-charge support and certified remainder are inherited from the active engine. Arithmetic and
reduction order match the qualified code.
"""

import numpy as np
from licketyfit.readout.empty_charge_sum import DEGREE, LIMIT, MAX_AMPLITUDE
from licketyfit_fast.runtime_iwcd.empty_charge_polynomial import (
    coefficients as _coefficients, identical_rows as _identical_rows, matrix as _matrix
)

def initialize(self, basis):
    self.basis = basis
    self.valid = False
    response = basis.event.charge_workspace.response
    ncharge = basis.event.charge_workspace.charge_bounds
    b = (basis.raw_charge - basis.delta) * basis.norm
    d = basis.delta * basis.norm
    floor = float(basis.model.charge_floor)
    selected = ((basis.event.charge == 0) & (b >= 0) & (d >= 0) & (b + MAX_AMPLITUDE * d <= LIMIT))
    indices = np.flatnonzero(selected)
    self.count = len(indices)
    if self.count < 64 or floor > LIMIT:
        return
    zero = response[indices[0]]
    if (
        zero[0] != 1.0 or not np.all((zero >= 0) & (zero <= 1.0))
        or not np.all(_identical_rows(basis.event.charge_workspace, zero)[indices])
    ):
        return
    degree = DEGREE
    coeff = _coefficients(zero.tobytes(), degree)
    bb = b[indices]
    dd = d[indices]
    crossing = np.divide(floor - bb, dd, out=np.where(bb > floor, -np.inf, np.inf), where=dd > 0)
    order = np.argsort(crossing, kind="stable")
    self.crossing = crossing[order]
    bb = bb[order]
    dd = dd[order]
    self.floor_value = float(np.polynomial.polynomial.polyval(floor, coeff))
    matrix = _matrix(coeff, bb, dd)
    self.prefix = np.vstack((np.zeros((1, degree + 1)), np.cumsum(matrix, axis=0)))
    keep = ~selected
    remaining = response[keep]
    n = len(remaining)
    cap = remaining.shape[1] - 1
    padded = np.zeros((((n + 7) // 8) * 8, cap + 1))
    padded[:n] = remaining
    self.response = np.ascontiguousarray(padded.reshape(-1, 8, cap + 1).transpose(0, 2, 1))
    self.ncharge = np.ascontiguousarray(ncharge[keep], dtype=np.int64)
    self.bounds = np.ascontiguousarray(basis.event.charge_workspace.bounds[keep])
    self.raw = np.ascontiguousarray(basis.raw_charge[keep])
    self.delta = np.ascontiguousarray(basis.delta[keep])
    rho = 0.5
    M = -np.log(2 - np.exp(rho))
    ratio = LIMIT / rho
    self.remainder_bound = float(self.count * M * ratio**(degree + 1) / (1 - ratio))
    self.valid = self.remainder_bound < 1e-9
