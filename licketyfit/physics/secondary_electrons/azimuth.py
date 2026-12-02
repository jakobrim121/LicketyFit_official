"""Two normal coordinates for coherent electron-source azimuth fluctuations.

Six associated-Legendre harmonics match the physical azimuth covariances. A normalized exponential field stays positive
and has unit azimuthal mean. This approximation omits electron transverse displacement and branching.
"""

import numpy as np
from scipy.special import eval_legendre, i0e, i1e, roots_laguerre
from scipy.optimize import root

def harmonics(mu):
    return np.array([
        np.sqrt(np.maximum(1 - mu * mu, 0)) *
        np.polynomial.legendre.legval(mu, np.polynomial.legendre.legder(np.eye(7)[ell])) for ell in range(1, 7)
    ])

def physical_covariance(
    law, u, source_energy, source_coefficients, transfer, muon_mass=105.6583755, electron_mass=0.51099895, *,
    source_mean_mass=None
):
    T = transfer
    k = law["k"][:, None]
    recoil = (T * (k + muon_mass + electron_mass) / np.sqrt(k * (k + 2 * muon_mass) * T * (T + 2 * electron_mass)))
    recoil = np.clip(recoil, -1, 1)
    from ..energy_loss.energy_fluctuations import palm_weight

    tilted = palm_weight(law, u)
    covariance = []
    if source_mean_mass is not None:
        from .cascade_interpolation import prepare

        value = prepare(T, source_energy, source_mean_mass)
        coefficients = value(source_coefficients, 2)
    for ell in range(1, 7):
        first = (
            np.interp(T, source_energy, source_coefficients[:, ell - 1,
                                                            0]) if source_mean_mass is None else coefficients[...,
                                                                                                              ell - 1,
                                                                                                              0]
        )
        second = (
            np.interp(T, source_energy, source_coefficients[:, ell - 1,
                                                            1]) if source_mean_mass is None else coefficients[...,
                                                                                                              ell - 1,
                                                                                                              1]
        )
        v = first * eval_legendre(ell - 1, recoil) - second * eval_legendre(ell + 1, recoil)
        covariance.append(float(np.sum(law["intensity"] * tilted * v)))
    return np.array(covariance)

def response(c, q, H, r, w, gradient=False):
    k = r[:, None] * (c @ H)[None, :]
    ratio = i1e(k) / i0e(k)
    h = (ratio * q) @ H.T
    cov = 0.5 * np.einsum("r,r,rl->l", w, h[:, 0], h)
    if not gradient:
        return cov, h
    d = np.where(abs(k) > 1e-7, 1 - np.divide(ratio, k, out=np.full_like(k, 0.5), where=k != 0) - ratio * ratio, 0.5)
    j = np.einsum("ru,lu,mu->rlm", d * r[:, None] * q, H, H)
    jac = 0.5 * np.einsum("r,rm,rl->lm", w, j[:, 0, :], h) + 0.5 * np.einsum("r,r,rlm->lm", w, h[:, 0], j)
    return cov, jac

def solve(target, q, mu, initial=None):
    H = harmonics(mu)
    x, w = roots_laguerre(32)
    r = np.sqrt(2 * x)
    if initial is None:
        initial = np.linalg.solve(0.5 * (H * q) @ H.T, target / np.sqrt(target[0]))
    result = root(
        lambda c: (response(c, q, H, r, w, True)[0] - target) / target[0], initial,
        jac=lambda c: response(c, q, H, r, w, True)[1] / target[0], tol=1e-10
    )
    residual = float(np.max(abs(response(result.x, q, H, r, w)[0] - target)) / target[0])
    if residual > 1e-7:
        raise ValueError("Infeasible azimuthal covariance closure " + str(residual))
    return result.x, residual
