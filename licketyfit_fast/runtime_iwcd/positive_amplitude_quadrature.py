"""Positive Gaussian quadrature for the electron-amplitude posterior.

Twice-reorthogonalized Lanczos matches polynomial moments of the positive measure. The zero-amplitude atom is retained
separately.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

def compress(nodes, probability, order):
    positive = nodes > 0.0
    x = nodes[positive]
    w = probability[positive]
    live = w > 0.0
    x = x[live]
    w = w[live]
    if len(x) <= order:
        return nodes.copy(), probability.copy()
    mass = w.sum()
    # Input quadrature need not be ordered by amplitude.
    middle = 0.5 * (x.min() + x.max())
    span = 0.5 * (x.max() - x.min())
    if span <= 0.0:
        return nodes.copy(), probability.copy()
    z = (x - middle) / span
    q = np.sqrt(w / mass)
    basis = []
    diagonal = []
    offdiagonal = []
    old = np.zeros_like(q)
    beta = 0.0
    for k in range(order):
        basis.append(q)
        alpha = float(q @ (z * q))
        diagonal.append(alpha)
        residual = z * q - alpha * q - beta * old
        # Twice reorthogonalized symmetric Lanczos avoids ghost nodes for highly concentrated measures while preserving
        # positive weights.
        block = np.asarray(basis)
        for repeat in range(2):
            residual -= block.T @ (block @ residual)
        b = float(np.linalg.norm(residual))
        if k == order - 1 or b < 1e-14:
            break
        offdiagonal.append(b)
        old, q = q, residual / b
        beta = b
    values, vectors = eigh_tridiagonal(np.asarray(diagonal), np.asarray(offdiagonal))
    reduced = middle + span * values
    weights = mass * vectors[0]**2
    if (np.any(reduced <= 0.0) or np.any(weights < 0.0) or not np.isfinite(weights).all()):
        raise ValueError("Invalid posterior quadrature")
    atom = probability[~positive].sum()
    if atom > 0.0:
        reduced = np.r_[0.0, reduced]
        weights = np.r_[atom, weights]
    weights /= weights.sum()
    return reduced, weights
