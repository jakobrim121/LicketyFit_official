"""Bounded polynomial sum for empty PMTs with very small expected charge.

At means up to 0.05 PE, a degree-14 expansion has a uniform analytic remainder bound. Floor crossings remain explicit
breakpoints in amplitude. All other PMTs and amplitudes above eight use the full calibrated charge likelihood.
"""

import math
import numpy as np
from ..physics.secondary_electrons.electron_backend import pointer
from .charge_mixture import response_upper_bounds

DEGREE = 14
LIMIT = 0.05
MAX_AMPLITUDE = 8.0

class ZeroChargeMoments:
    def __init__(self, basis):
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
        if (zero[0] != 1.0 or not np.all((zero >= 0) & (zero <= 1.0)) or not np.all(response[indices] == zero)):
            return
        degree = DEGREE
        s = np.zeros(degree + 1)
        s[0] = 1.0
        for k in range(1, min(len(zero), degree + 1)):
            s[k] = zero[k] / math.factorial(k)
        log_s = np.zeros(degree + 1)
        for k in range(1, degree + 1):
            log_s[k] = s[k] - sum(j * log_s[j] * s[k - j] for j in range(1, k)) / k
        coeff = -log_s
        coeff[1] += 1.0
        bb = b[indices]
        dd = d[indices]
        crossing = np.divide(floor - bb, dd, out=np.where(bb > floor, -np.inf, np.inf), where=dd > 0)
        order = np.argsort(crossing, kind="stable")
        self.crossing = crossing[order]
        bb = bb[order]
        dd = dd[order]
        self.floor_value = float(np.polynomial.polynomial.polyval(floor, coeff))
        matrix = np.zeros((len(indices), degree + 1))
        powers_base = [bb**k for k in range(degree + 1)]
        powers_electron = [dd**k for k in range(degree + 1)]
        for j in range(degree + 1):
            for k in range(j, degree + 1):
                matrix[:, j] += (coeff[k] * math.comb(k, j) * powers_base[k - j] * powers_electron[j])
        self.prefix = np.vstack((np.zeros((1, degree + 1)), np.cumsum(matrix, axis=0)))
        keep = ~selected
        remaining = response[keep]
        n = len(remaining)
        cap = remaining.shape[1] - 1
        padded = np.zeros((((n + 7) // 8) * 8, cap + 1))
        padded[:n] = remaining
        self.response = np.ascontiguousarray(padded.reshape(-1, 8, cap + 1).transpose(0, 2, 1))
        self.ncharge = np.ascontiguousarray(ncharge[keep], dtype=np.int64)
        self.bounds = np.ascontiguousarray(response_upper_bounds(remaining))
        self.raw = np.ascontiguousarray(basis.raw_charge[keep])
        self.delta = np.ascontiguousarray(basis.delta[keep])
        rho = 0.5
        M = -np.log(2 - np.exp(rho))
        ratio = LIMIT / rho
        self.remainder_bound = float(self.count * M * ratio**(degree + 1) / (1 - ratio))
        self.valid = self.remainder_bound < 1e-9

    def evaluate(self, amplitudes):
        a = np.ascontiguousarray(amplitudes, dtype=float).reshape(-1)
        if not self.valid:
            return self.basis.charge_many_direct(a)
        supported = (a >= 0) & (a <= MAX_AMPLITUDE) & np.isfinite(a)
        result = np.empty(len(a))
        aa = np.ascontiguousarray(a[supported])
        out = np.empty(len(aa))
        if len(aa):
            rc = self.basis.kernels.charge(
                len(aa), len(self.raw), self.basis.event.charge_workspace.count_cap,
                *map(pointer, [aa, self.raw, self.delta]), self.basis.norm, self.basis.model.charge_floor,
                *map(pointer, [self.response, self.ncharge, self.bounds, out])
            )
            if rc:
                return self.basis.charge_many_direct(a)
            active = np.searchsorted(self.crossing, aa, side="right")
            c = self.prefix[active]
            small = c[:, -1].copy()
            for j in range(DEGREE - 1, -1, -1):
                small = small * aa + c[:, j]
            small += (self.count - active) * self.floor_value
            result[supported] = out + small
        if np.any(~supported):
            result[~supported] = self.basis.charge_many_direct(np.ascontiguousarray(a[~supported]))
        return result
