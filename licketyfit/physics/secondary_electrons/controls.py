"""Convert raw birth-position/angular moments to centered controls.

The controls are total light, birth position and Legendre P1 through P4. Subtracting their means makes covariance
distinct from changes in mean yield.
"""

import numpy as np
from scipy.special import eval_legendre
from .quadrature import compress

def prepare(joint, s, mu, covariance, visible, tail, tail_variance, ns, na, moment_order):
    ss, mm, q, audit = compress(joint, s, mu, ns, na, moment_order)
    total = visible + tail
    q /= total
    means = np.r_[joint.sum(1) @ s / visible, *[joint.sum(0) @ eval_legendre(ell, mu) / visible for ell in range(1, 5)]]
    H = np.column_stack([
        np.ones(len(ss)), ss - means[0], *[eval_legendre(ell, mm) - means[ell] for ell in range(1, 5)]
    ])
    fields = H.copy()
    if tail:
        q = np.r_[q, tail / total]
        H = np.vstack([H, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        fields = np.vstack([fields, np.zeros(6)])
    C = np.eye(6)
    C[1:, 0] = -means
    target = C @ covariance @ C.T / total**2
    target[0, 0] += tail_variance / total**2
    return q, H, fields, target, audit

def define_basis(joint, s, mu, covariance):
    total = joint.sum()
    mean = np.r_[1.0, joint.sum(1) @ s / total, *[joint.sum(0) @ eval_legendre(ell, mu) / total for ell in range(1, 5)]]
    obs = np.stack([
        np.broadcast_to(s[:, None], joint.shape),
        *[np.broadcast_to(eval_legendre(ell, mu)[None, :], joint.shape) for ell in range(1, 5)]
    ])
    h = obs - mean[1:, None, None]
    gram = np.einsum("aij,bij,ij->ab", h, h, joint / total)
    center = np.eye(6)
    center[1:, 0] = -mean[1:]
    cc = center @ covariance @ center.T / total**2
    selected = np.array([0, 1, 4])
    controls = np.zeros((4, 2, 5))
    controls[0, 0, 0] = 1.0
    controls[1, 1, 0] = 1.0
    controls[2, 0, 1] = 1.0
    controls[2, 0, 0] = -mean[2]
    controls[3, 0, 4] = 1.0
    controls[3, 0, 0] = -mean[5]
    # Best linear prediction of every moment from the retained moments, represented by the minimum-norm mean-source
    # field. No data regression.
    direction = np.linalg.solve(gram, cc[1:, 1:][:, selected]) @ np.linalg.inv(cc[1:, 1:][np.ix_(selected, selected)])
    # Blend the cross-covariance prediction with the retained moment directions.
    direction = (0.75 * direction @ gram[np.ix_(selected, selected)] + 0.25 * np.eye(5)[:, selected])
    basis = np.zeros_like(controls)
    basis[0, 0, 0] = 1.0
    for j in range(3):
        v = direction[:, j]
        basis[j + 1, 0, 0] = -v[1:] @ mean[2:]
        basis[j + 1, 1, 0] = v[0]
        basis[j + 1, 0, 1:] = v[1:]
        bound = float(np.max(abs(np.einsum("a,aij->ij", v, h))))
        basis[j + 1] /= bound
    target = cc[np.ix_([0, 1, 2, 5], [0, 1, 2, 5])]
    return controls, basis, target, mean
