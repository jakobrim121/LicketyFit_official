"""Conditional covariance of light, birth location and angular moments.

Each electron is a correlated family of photons. The second-moment table retains correlations within that family.
Fourier convolution accounts for independent electron births, conditioned on the muon's loss coordinate u. The bounded
cache holds four collision laws, not fitted event results.
"""

from collections import OrderedDict
import numpy as np
from scipy.special import eval_legendre
from .interpolation import interpolate
from ..energy_loss.energy_fluctuations import collisions, MUON_MASS, ELECTRON_MASS

_cache = OrderedDict()

def moments(law, u, table, family):
    """Return the six source-control means and their 6 × 6 covariance.

    Controls are light, light-weighted birth fraction, and four light-weighted Legendre angular moments. u fixes the
    loss coordinate. The family table supplies within-electron correlations; independent births add by Fourier
    convolution. Subtracting outer(mean, mean) converts raw second moments.
    """
    key = (id(law), id(table), id(family))
    cached = _cache.get(key)
    if cached is None:
        transfer = collisions(law["k"])[3]
        kinetic = law["k"][:, None]
        recoil = np.clip(
            transfer * (kinetic + MUON_MASS + ELECTRON_MASS) /
            np.sqrt(kinetic * (kinetic + 2 * MUON_MASS) * transfer * (transfer + 2 * ELECTRON_MASS)), -1.0, 1.0
        )
        # These energy brackets and recoil polynomials are common to all family moments. Reuse them without changing
        # knots or quadrature.
        polynomial = [eval_legendre(ell, recoil) for ell in range(9)]
        interpolated_marks = interpolate(transfer, table["kinetic_energy_mev"], table["moments"][:, :5])
        marks = np.stack([interpolated_marks[:, :, ell] * polynomial[ell] for ell in range(5)], axis=-1)
        ranks = [(ell, m) for ell in range(5) for m in range(ell, 5)]
        columns = [(ell, m, k) for ell, m in ranks for k in range(ell + m + 1)]
        coefficients = np.column_stack([family["angular_second_coefficients"][:, ell, m, k] for ell, m, k in columns])
        if "source_mean_mass" in family:
            from .cascade_interpolation import prepare

            interpolated = prepare(transfer, family["kinetic_energy_mev"], family["source_mean_mass"])(coefficients, 2)
        else:
            interpolated = interpolate(transfer, family["kinetic_energy_mev"], coefficients)
        second_by_rank = {}
        column = 0
        for ell, m in ranks:
            second_by_rank[ell, m] = sum(interpolated[:, :, column + k] * polynomial[k] for k in range(ell + m + 1))
            column += ell + m + 1
        fraction = np.broadcast_to((law["s"] / law["R"])[:, None], transfer.shape)
        rank = [0, 0, 1, 2, 3, 4]
        vector = np.concatenate([marks[:, :, :1], (marks[:, :, 0] * fraction)[:, :, None], marks[:, :, 1:]],
                                axis=-1).reshape(-1, 6)
        n = len(law["u"])
        dx = law["u"][1] - law["u"][0]
        jump = law["hard_jump"].ravel()
        weight = law["intensity"].ravel()
        low = np.floor(jump / dx).astype(int)
        f = jump / dx - low
        assert low.min() >= 0 and low.max() + 1 < n // 2

        def transform(value):
            return np.fft.fft(
                np.bincount(low, weights=weight * (1 - f) * value, minlength=n) +
                np.bincount(low + 1, weights=weight * f * value, minlength=n)
            )

        first = np.stack([transform(vector[:, j]) for j in range(6)])
        all_fields = list(first)
        pairs = []
        for i in range(6):
            for j in range(i, 6):
                ell, m = rank[i], rank[j]
                # Birth-fraction factors are applied to a private copy so the common angular family moment remains
                # immutable.
                second = second_by_rank[ell, m].copy()
                if i == 1:
                    second *= fraction
                if j == 1:
                    second *= fraction
                all_fields.append(first[i] * first[j] + transform(second.ravel()))
                pairs.append((i, j))
        characteristic = np.fft.fft(np.fft.ifftshift(law["pdf"])) * dx
        numerators = (
            np.fft.fftshift(np.fft.ifft(characteristic[None, :] * np.asarray(all_fields), axis=-1).real, axes=-1) / dx
        )
        cached = (law, table, family, numerators, pairs, marks)
        _cache[key] = cached
        if len(_cache) > 4:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    numerators, pairs, marks = cached[3:]
    probability = float(np.interp(u, law["u"], law["pdf"]))
    assert probability > 0
    value = np.array([np.interp(u, law["u"], row) for row in numerators]) / probability
    mean = value[:6]
    covariance = np.empty((6, 6))
    for second, (i, j) in zip(value[6:], pairs):
        covariance[i, j] = covariance[j, i] = second - mean[i] * mean[j]
    assert np.linalg.eigvalsh(covariance)[0] > 0
    return mean, covariance
