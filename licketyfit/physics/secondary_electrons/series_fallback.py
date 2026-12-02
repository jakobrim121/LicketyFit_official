"""Positive three-field closure for brightness, birth position, P1 and P4.

Field shapes use physical cross-covariances with all P1..P4 moments, rather than making a P4-only fluctuation whose
lower moments are uncontrolled. Polynomial products use Legendre, not monomial, angular coefficients to avoid large
cancellations. Source means and the retained covariance are exact to the independently checked exponential-series
tolerance.
"""

from functools import lru_cache
import math
import numpy as np
from numba import njit
from scipy.optimize import root, least_squares
from .controls import define_basis

def gaunt_dense(order):
    angular = 4 * order + 9
    out = np.zeros((9, angular, 17))
    for ell in range(9):
        for j in range(angular):
            co = np.polynomial.legendre.legmul(np.r_[np.zeros(ell), 1.0], np.r_[np.zeros(j), 1.0])
            for k in range(max(0, j - ell), min(len(co), j + ell + 1)):
                if abs(co[k]) > 1e-15:
                    out[ell, j, k - j + 8] = co[k]
    return out

@njit(cache=False)
def multiply(poly, field, gaunt):
    n, m = poly.shape
    out = np.zeros_like(poly)
    for i in range(n):
        for j in range(m):
            value = poly[i, j]
            if value == 0:
                continue
            if i + 1 < n:
                out[i + 1, j] += value * field[1, 0]
            for ell in range(5):
                f = value * field[0, ell]
                if f == 0:
                    continue
                for delta in range(-ell, ell + 1, 2):
                    k = j + delta
                    if 0 <= k < m:
                        out[i, k] += f * gaunt[ell, j, delta + 8]
    return out

@njit(cache=False)
def shifted_raw(raw, poly, gaunt, n, m):
    """Integral of a basis polynomial times each source monomial S^i P_j."""
    out = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            for a in range(poly.shape[0]):
                for ell in range(poly.shape[1]):
                    value = poly[a, ell]
                    if value == 0:
                        continue
                    for delta in range(-ell, ell + 1, 2):
                        k = j + delta
                        if 0 <= k < raw.shape[1]:
                            out[i, j] += value * gaunt[ell, j, delta + 8] * raw[i + a, k]
    return out

def product_small(a, b):
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1))
    for i, row in enumerate(a):
        for j, column in enumerate(b):
            product = np.polynomial.legendre.legmul(row, column)
            out[i + j, :len(product)] += product
    return out

@njit(cache=False)
def series(coefficients, basis, raw_controls, raw_cross, gaunt, indices, neighbors, factors, order, jacobian=True):
    """Integrate exponential field products with a finite polynomial series.

    coefficients parameterize the Gaussian fields. raw_controls and raw_cross contain source-weighted polynomial
    moments; gaunt multiplies Legendre polynomials. The optional Jacobian differentiates the same finite series.
    """
    r = basis.shape[0] - 1
    n = order + 1
    m = 4 * order + 1
    count = len(indices)
    fields = np.zeros((r, 2, 5))
    parameter_k = []
    parameter_j = []
    at = 0
    for k in range(r):
        for j in range(r + 1):
            if j and j <= k:
                continue
            fields[k] += coefficients[at] * basis[j]
            parameter_k.append(k)
            parameter_j.append(j)
            at += 1
    d = raw_controls.shape[1]
    # Stream polynomial blocks instead of retaining every polynomial. At order 50 this reduces temporary storage from
    # ~1.9 GiB to ~5 MiB.
    assert r == 3
    combined = (np.concatenate((raw_controls, raw_cross), axis=1) if jacobian else raw_controls)
    moments = np.empty((count, combined.shape[1]))
    block = np.empty((64, n * m))
    first = np.zeros((n, m))
    first[0, 0] = 1.0
    at = 0
    filled = 0
    for k in range(n):
        if k:
            first = multiply(first, fields[0], gaunt)
        second = first.copy()
        for second_order in range(n - k):
            if second_order:
                second = multiply(second, fields[1], gaunt)
            third = second.copy()
            for z in range(n - k - second_order):
                if z:
                    third = multiply(third, fields[2], gaunt)
                block[filled] = third.ravel()
                filled += 1
                if filled == 64:
                    moments[at:at + filled] = block @ combined
                    at += filled
                    filled = 0
    if filled:
        moments[at:at + filled] = block[:filled] @ combined
    vectors = moments[:, :d].copy()
    cross = (moments[:, d:].copy().reshape(count, d, r + 1) if jacobian else np.empty((0, d, r + 1)))
    # Mean includes the unmodified tail. All centered control means are zero.
    vectors[0, :] = 0.0
    vectors[0, 0] = 1.0
    G = np.zeros((d, d))
    D = np.zeros((len(coefficients), d, d))
    for a in range(count):
        v = vectors[a]
        G += factors[a] * np.outer(v, v)
        if jacobian:
            for p in range(len(coefficients)):
                k = parameter_k[p]
                j = parameter_j[p]
                exponent = indices[a, k]
                if exponent:
                    derivative = exponent * cross[neighbors[a, k], :, j]
                    D[p] += factors[a] * (np.outer(derivative, v) + np.outer(v, derivative))
    return G, D

def prepare_series(joint, s, mu, controls, basis, order, jacobian=True):

    n = order + 1
    m = 4 * order + 1
    gaunt = cached_gaunt(order)
    xp = np.asarray([s**i for i in range(n + 2)]).T
    yp = np.polynomial.legendre.legvander(mu, m + 7)
    raw = xp.T @ joint @ yp
    control_raw = np.asarray([shifted_raw(raw, c, gaunt, n, m).ravel() for c in controls]).T.copy()
    cross_raw = (
        np.asarray([shifted_raw(raw, product_small(c, b), gaunt, n, m).ravel() for c in controls
                    for b in basis]).T.copy() if jacobian else np.empty((n * m, 0))
    )
    indices, neighbors, factors = cached_indices(order, len(basis) - 1)
    return (basis, control_raw, cross_raw, gaunt, indices, neighbors, factors, order, jacobian)

cached_gaunt = lru_cache(maxsize=8)(gaunt_dense)

@lru_cache(maxsize=8)
def cached_indices(order, r):
    import itertools

    values = [v for v in itertools.product(range(order + 1), repeat=r) if sum(v) <= order]
    lookup = {v: i for i, v in enumerate(values)}
    neighbors = np.full((len(values), r), -1, dtype=np.int64)
    for i, v in enumerate(values):
        for k in range(r):
            if v[k]:
                w = list(v)
                w[k] -= 1
                neighbors[i, k] = lookup[tuple(w)]
    factors = np.array([1 / math.prod(math.factorial(x) for x in v) for v in values])
    return np.array(values, dtype=np.int64), neighbors, factors

def solve(
    joint, s, mu, physical_covariance, visible_mean, tail_mean, tail_variance=0.0, zero_atom=0.0, order=14,
    initial_coefficients=None, _prepared=None
):
    """Solve retained source-covariance equations using series integration.

    This independent numerical route seeds the dense quadrature solver when its initial root is difficult. Higher series
    order checks the result; a failed check triggers a higher-order solve rather than silent acceptance.
    """
    total = float(visible_mean + tail_mean)
    joint = np.asarray(joint, float)
    s = np.asarray(s, float)
    mu = np.asarray(mu, float)
    assert abs(joint.sum() - visible_mean) < 1e-8 * max(1.0, visible_mean)
    if _prepared is None:
        controls, basis, target, means = define_basis(joint, s, mu, np.asarray(physical_covariance))
        target *= visible_mean**2 / total**2
        target[0, 0] += tail_variance / total**2
        prepared = controls, basis, target, means
    else:
        prepared = _prepared
        controls, basis, target, means = prepared
    centered_s = s - means[1]
    data = prepare_series(joint / total, centered_s, mu, controls, basis, order)
    # E[centered observable_i * centered field_basis_j].
    cross = data[2][0].reshape(4, 4)[1:, 1:]
    gamma_second = 1 + target[0, 0]
    L = np.linalg.cholesky(target[1:, 1:] / gamma_second)
    B = np.linalg.solve(cross, L).T
    # Orthogonal rotation makes the field coefficients upper triangular.
    Q, R = np.linalg.qr(B)
    B = R
    signs = np.sign(np.diag(B))
    B *= signs[:, None]
    latent = cross @ B.T
    intercept = np.linalg.solve(latent, target[1:, 0] / (gamma_second * (visible_mean / total)))
    initial = np.r_[intercept[0], B[0], intercept[1], B[1, 1:], intercept[2], B[2, 2]]
    if initial_coefficients is not None:
        initial = np.asarray(initial_coefficients)
    pairs = [(i, j) for i in range(4) for j in range(i, 4) if (i, j) != (0, 0)]
    scales = np.sqrt(np.outer(np.diag(target), np.diag(target)))
    last = {}

    def calculate(c):
        if "x" in last and np.array_equal(c, last["x"]):
            residual, jac, multiplier, G = last["result"]
            return residual.copy(), jac.copy(), multiplier, G.copy()
        G, D = series(c, *data)
        multiplier = (1 + target[0, 0]) / G[0, 0]
        residual = np.array([(multiplier * G[i, j] - target[i, j]) / scales[i, j] for i, j in pairs])
        jac = np.array([multiplier * (D[:, i, j] - G[i, j] * D[:, 0, 0] / G[0, 0]) / scales[i, j] for i, j in pairs])
        last["x"] = np.array(c, copy=True)
        last["result"] = (residual.copy(), jac.copy(), multiplier, G.copy())
        return residual, jac, multiplier, G

    answer = root(lambda c: calculate(c)[:2], initial, jac=True, tol=1e-10, options={"factor": 0.25})
    if max(abs(calculate(answer.x)[0])) > 1e-7 or calculate(answer.x)[2] <= 1 / (1 - zero_atom):
        lower = np.full(9, -np.inf)
        lower[[1, 5, 8]] = 1e-12
        answer = least_squares(
            lambda c: calculate(c)[0], initial, jac=lambda c: calculate(c)[1], bounds=(lower, np.full(9, np.inf)),
            x_scale=np.maximum(abs(initial), 0.1), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100
        )
    coefficients = np.asarray(answer.x)
    for lo, hi, diagonal in [(0, 4, 1), (4, 7, 5), (7, 9, 8)]:
        if coefficients[diagonal] < 0:
            coefficients[lo:hi] *= -1
    residual, _, gamma_second, G = calculate(coefficients)
    if max(abs(residual)) > 1e-7 or gamma_second <= 1 / (1 - zero_atom):
        if initial_coefficients is None and tail_mean > 0:
            seed = solve(joint, s, mu, physical_covariance, visible_mean, 0.0, zero_atom=0.0, order=order)
            return solve(
                joint, s, mu, physical_covariance, visible_mean, tail_mean, tail_variance, zero_atom, order, seed,
                prepared
            )
        raise ValueError((
            "No positive three-mode closure", coefficients.tolist(), residual.tolist(), float(gamma_second),
            float(zero_atom)
        ))
    refined_data = prepare_series(joint / total, centered_s, mu, controls, basis, order + 6, jacobian=False)
    refined, _ = series(coefficients, *refined_data)
    refinement = float(np.max(abs(gamma_second * (refined - G)) / scales))
    if refinement > 1e-8:
        if order >= 50:
            raise ValueError(("Three-mode series did not converge", order, refinement))
        return solve(
            joint, s, mu, physical_covariance, visible_mean, tail_mean, tail_variance, zero_atom, order + 6,
            coefficients, prepared
        )
    # The dense covariance solver needs only this verified starting point.
    return coefficients
