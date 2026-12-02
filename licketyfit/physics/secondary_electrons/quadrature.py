"""Positive source quadrature with its prescribed spatial/angular moments.

Lanczos constructs a small Gauss rule for a discrete positive measure. Two reorthogonalization passes limit loss of
orthogonality. The final density tilt restores all requested Legendre moments after interpolation/compression.

Positive density with specified moments, solved in exponential coordinates.

Rows are independent source locations. Columns are angular/quadrature nodes. features[node, moment] defines the
observable and target[row, moment] its required mean. Newton steps minimize the convex log-normalization dual;
backtracking keeps each accepted step inside its numerical descent domain.
"""

import numpy as np
from numba import njit
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import PchipInterpolator
from scipy.special import eval_legendre

def positive_closure(reference, features, target):
    """Fit normalized positive weights to the target moments of each source row."""
    reference = np.asarray(reference, float)
    assert np.all(reference >= 0) and np.all(reference.sum(1) > 0)
    reference = reference / reference.sum(1)[:, None]
    logarithm = np.full(reference.shape, -np.inf)
    np.log(reference, out=logarithm, where=reference > 0)
    coefficient = np.zeros((len(reference), features.shape[1]))

    def fields(c):
        logp = logarithm + c @ features.T
        shift = logp.max(1)
        weight = np.exp(logp - shift[:, None])
        norm = weight.sum(1)
        probability = weight / norm[:, None]
        mean = probability @ features
        dual = shift + np.log(norm) - np.sum(c * target, axis=1)
        return probability, mean, dual

    for iteration in range(80):
        probability, mean, dual = fields(coefficient)
        error = mean - target
        remaining = np.max(abs(error), axis=1) > 2e-10
        if not remaining.any():
            return probability, coefficient, iteration, float(np.max(abs(error)))
        idx = np.flatnonzero(remaining)
        centered = features[None, :, :] - mean[idx, None, :]
        if features.shape[1] >= 8:
            covariance = np.swapaxes(centered, 1, 2) @ (probability[idx, :, None] * centered)
        else:
            covariance = np.einsum("nu,nui,nuj->nij", probability[idx], centered, centered)
        step = np.linalg.solve(covariance, error[idx, :, None])[:, :, 0]
        decrement = np.sum(step * error[idx], axis=1)
        assert np.all(decrement >= 0)
        fraction, accepted = np.ones(len(idx)), np.zeros(len(idx), bool)
        for _ in range(32):
            trial = coefficient.copy()
            trial[idx] -= fraction[:, None] * step
            pp, mm, value = fields(trial)
            good = value[idx] <= dual[idx] - 1e-4 * fraction * decrement + 1e-14
            good |= np.max(abs(mm[idx] - target[idx]), axis=1) < 2e-10
            accepted |= good
            if accepted.all():
                coefficient[idx] = trial[idx]
                break
            fraction[~accepted] *= 0.5
        else:
            raise ValueError("Positive angular moment solve stalled")
    raise ValueError("Positive angular moments did not converge")

@njit(cache=True, fastmath=False)
def lanczos(x, weight, n):
    total = weight.sum()
    v = np.sqrt(weight / total)
    basis = np.empty((n, len(x)))
    alpha, beta = np.empty(n), np.empty(n - 1)
    previous, b = np.zeros_like(v), 0.0
    for i in range(n):
        basis[i] = v
        a = np.dot(v, x * v)
        alpha[i] = a
        if i == n - 1:
            break
        r = (x - a) * v - b * previous
        matrix = basis[:i + 1]
        for _ in range(2):
            r -= matrix.T @ (matrix @ r)
        b = np.linalg.norm(r)
        assert b > 0
        beta[i] = b
        previous, v = v, r / b
    return total, alpha, beta

def discrete_gauss(x, weight, n):
    x, weight = np.asarray(x, float), np.asarray(weight, float)
    keep = weight > 0
    x, weight = x[keep], weight[keep]
    assert np.all(weight > 0) and len(x) >= n
    total, alpha, beta = lanczos(x, weight, n)
    nodes, vectors = eigh_tridiagonal(alpha, beta)
    weights = total * vectors[0]**2
    assert np.all(weights > 0)
    return nodes, weights

def compress(joint, s, mu, ns=16, na=32, moment_order=1):
    joint = np.asarray(joint, float)
    mass = joint.sum(1)
    total = mass.sum()
    probability = joint / mass[:, None]
    sx, sw = discrete_gauss(s, mass, ns)
    density = PchipInterpolator(s, probability, axis=0)(sx)
    assert np.min(density) > -1e-13
    density = np.maximum(density, 0.0)
    density /= density.sum(1)[:, None]
    positions = np.repeat(sx, na)
    cosines, weights = np.empty(ns * na), np.empty(ns * na)
    for i, (_, wi, q) in enumerate(zip(sx, sw, density)):
        x, w = discrete_gauss(mu, q, na)
        assert len(x) == na
        cosines[i * na:(i + 1) * na] = x
        weights[i * na:(i + 1) * na] = wi * w
    pairs = [(a, ell) for a in range(moment_order + 1) for ell in range(4 * (moment_order - a) + 1) if a or ell]
    spatial = [eval_legendre(a, 2 * positions - 1) for a in range(moment_order + 1)]
    angular = [eval_legendre(ell, cosines) for ell in range(4 * moment_order + 1)]
    features = np.column_stack([spatial[a] * angular[ell] for a, ell in pairs])
    raw = (
        np.polynomial.legendre.legvander(2 * s - 1, moment_order).T @ joint
        @ np.polynomial.legendre.legvander(mu, 4 * moment_order) / total
    )
    target = np.array([raw[a, ell] for a, ell in pairs])
    before = weights / total @ features
    p, _, _, error = positive_closure(weights[None, :], features, target[None, :])
    return (
        positions, cosines, total * p[0],
        dict(
            ns=ns, na=na, nodes=len(weights), moment_order=moment_order, matched_moments=len(pairs),
            before_mean_error=float(np.max(abs(before - target))), after_mean_error=error,
            weight_relative_change=float(np.max(abs(total * p[0] / weights - 1)))
        )
    )
