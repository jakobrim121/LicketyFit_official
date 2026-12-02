"""Marginal for correlated, positive photon-rate fluctuations.

The Gaussian coordinates represent omitted trajectory modes. Rates are
lognormal, with the original mean and the Jacobian's diagonal variance:
    rate_i = mean_i * exp(A_i @ eta - ||A_i||^2/2), eta ~ N(0,I).
The readout conditional on a rate is the original selected-charge law.
Only its photon-count mean changes; source timing fractions stay fixed.

Laplace integration is an approximation to this normalized probability model. Offline importance-integration checks are
kept with the qualification tools.
"""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

@njit(cache=True)
def charge_coefficients(offsets, packed, response, observed, windows, base, index, edge):
    """P(observed selected charge | photon count), including empty channels."""
    channels, width = response.shape
    coefficients = np.zeros((channels, width))
    totals = np.zeros(channels)
    for c in range(channels):
        begin, end = offsets[c], offsets[c + 1]
        if observed[c] <= 0.0:
            coefficients[c, 0] = 1.0
        if begin == end:
            continue
        total = packed[0, begin] + packed[2, begin]
        totals[c] = total
        if total <= 0.0:
            raise ValueError("Nonpositive source total")
        if observed[c] > 0.0:
            for j in range(begin, end):
                accept = packed[5, j]
                if accept <= 0.0:
                    continue
                a, b = (packed[2, j] + packed[0, j]) / total, packed[2, j] / total
                pa, pb = 1.0, 1.0
                for n in range(1, width):
                    pa *= a
                    pb *= b
                    coefficients[c, n] += max(pa - pb, 0.0) * accept
            coefficients[c] *= response[c]
        else:
            # Combine atoms with identical, clamped gate CDFs at low counts.
            j = begin
            while j < end:
                where = index[2, j]
                following = index[1, j] if where else j + 1
                later = packed[2, following - 1]
                mass = packed[0, j] + packed[2, j] - later
                a, b = (later + mass) / total, later / total
                pa, pb = 1.0, 1.0
                for n in range(1, min(25, width)):
                    pa *= a
                    pb *= b
                    accept = (edge[n] if where == 2 else (0.0 if where else windows[0, index[0, j], n - 1]))
                    coefficients[c, n] += max(pa - pb, 0.0) * max(1.0 - accept, 0.0)
                j = following
            for j in range(begin, end):
                outside = max(1.0 - base[0, j], 0.0)
                if outside <= 0.0:
                    continue
                a, b = (packed[2, j] + packed[0, j]) / total, packed[2, j] / total
                pa, pb = a**24, b**24
                for n in range(25, width):
                    pa *= a
                    pb *= b
                    coefficients[c, n] += max(pa - pb, 0.0) * outside
    return totals, coefficients

@njit(cache=True)
def conditional_rows(log_rate, coefficients):
    """Readout NLL, score and curvature for every log photon rate.

    For Poisson mean mu, dNLL/dlog(mu) = mu-E[N|digit]. The second derivative
    is mu-Var[N|digit]. Selection is already inside the count coefficients.
    The upper-count tail is checked relative to the vacuum probability.
    """
    channels, width = coefficients.shape
    values, gradient, hessian = (np.empty(channels), np.empty(channels), np.empty(channels))
    for c in range(channels):
        mu = np.exp(log_rate[c])
        vacuum = np.exp(-mu)
        probability, count, square = vacuum * coefficients[c, 0], 0.0, 0.0
        p = vacuum
        for n in range(1, width):
            p *= mu / n
            term = p * coefficients[c, n]
            probability += term
            count += n * term
            square += n * n * term
        ratio = mu / width
        bound = p * ratio / max(1.0 - mu / (width + 1.0), 1e-300)
        if mu >= width or bound > 1e-12 * max(vacuum, 1e-300):
            raise ValueError("Insufficient count support for correlated rate")
        if probability <= 0.0 or not np.isfinite(probability):
            raise ValueError("Unsupported selected digit")
        mean = count / probability
        values[c] = -np.log(probability)
        gradient[c] = mu - mean
        hessian[c] = mu - (square / probability - mean * mean)
    return values, gradient, hessian

def lognormal_factors(mean, rate_jacobian):
    """Preserve the original mean and the calculated per-PMT rate variance."""
    assert np.isfinite(mean).all() and mean.min() >= 0.0
    assert np.all(rate_jacobian[mean == 0.0] == 0.0)
    relative = np.divide(rate_jacobian, mean[:, None], out=np.zeros_like(rate_jacobian), where=mean[:, None] > 0.0)
    variance = np.sum(relative**2, axis=1)
    multiplier = np.sqrt(np.divide(np.log1p(variance), variance, out=np.ones_like(variance), where=variance > 0.0))
    return relative * multiplier[:, None]

class CorrelatedCharge:
    def __init__(self, mean, coefficients, factors):
        self.mean = np.asarray(mean, dtype=float)
        self.coefficients = np.ascontiguousarray(coefficients)
        self.factors = np.ascontiguousarray(factors)
        assert self.factors.shape[0] == len(mean) == coefficients.shape[0]
        assert np.isfinite(coefficients).all() and coefficients.min() >= 0.0
        self.variance = np.sum(self.factors**2, axis=1)
        self.log_mean = np.full(len(mean), -np.inf)
        np.log(self.mean, out=self.log_mean, where=self.mean > 0.0)

    def poisson(self):
        return float(conditional_rows(self.log_mean, self.coefficients)[0].sum())

    def posterior(self, coordinates):
        log_rate = self.log_mean + self.factors @ coordinates - 0.5 * self.variance
        values, gradient, curvature = conditional_rows(log_rate, self.coefficients)
        value = float(values.sum() + 0.5 * (coordinates @ coordinates))
        score = coordinates + self.factors.T @ gradient
        hessian = np.eye(len(coordinates)) + (self.factors.T * curvature) @ self.factors
        return value, score, hessian

    def _reference_laplace(self):
        """Integrate the shared coordinates, retaining stationarity and SPD gates."""
        dimension = self.factors.shape[1]
        initial = np.zeros(dimension)
        result = minimize(
            lambda z: self.posterior(z)[:2], initial, jac=True, method="L-BFGS-B",
            options=dict(maxiter=200, maxls=30, gtol=1e-9, ftol=1e-14)
        )
        state = result.x
        # Newton polishing makes the deterministic marginal stable under small physical-parameter finite differences.
        # Never repair a negative Hessian.
        for _ in range(8):
            value, gradient, hessian = self.posterior(state)
            factor = cho_factor(hessian, lower=True)
            if np.max(abs(gradient)) < 1e-8:
                break
            step = -cho_solve(factor, gradient)
            for power in range(16):
                trial = state + step * 2.0**(-power)
                if (self.posterior(trial)[0] <= value + 1e-4 * 2.0**(-power) * (gradient @ step) + 1e-12):
                    state = trial
                    break
            else:
                raise ValueError("Correlated latent polishing failed")
        value, gradient, hessian = self.posterior(state)
        factor = np.linalg.cholesky(hessian)
        error = float(np.max(abs(gradient)))
        if error > 2e-7:
            raise ValueError(f"Nonstationary correlated latent integral: {error}")
        nll = float(value + np.log(np.diag(factor)).sum())
        return dict(
            nll=nll, state=state, cholesky=factor, minimum_nll=value, gradient_max=error, iterations=int(result.nit),
            minimum_hessian_eigenvalue=float(np.linalg.eigvalsh(hessian)[0])
        )

    def laplace(self, initial=None):
        """Damped Newton latent integration, with a stationary L-BFGS fallback."""
        state = (np.zeros(self.factors.shape[1]) if initial is None else np.array(initial, dtype=float, copy=True))
        if state.shape != (self.factors.shape[1], ) or not np.isfinite(state).all():
            raise ValueError("Invalid latent continuation state")
        evaluations = 0
        try:
            for iteration in range(16):
                value, gradient, hessian = self.posterior(state)
                evaluations += 1
                factor = cho_factor(hessian, lower=True)
                if np.max(abs(gradient)) < 1e-9:
                    root = np.tril(factor[0])
                    result = dict(
                        nll=float(value + np.log(np.diag(root)).sum()), state=state, cholesky=root, minimum_nll=value,
                        gradient_max=float(np.max(abs(gradient))), iterations=iteration, solver="damped_newton",
                        reference_fallback=False, posterior_evaluations=evaluations
                    )
                    result["hessian_positive_definite"] = True
                    return result
                step = -cho_solve(factor, gradient)
                for power in range(16):
                    trial = state + step * 2.0**(-power)
                    log_rate = self.log_mean + self.factors @ trial - 0.5 * self.variance
                    trial_value = float(conditional_rows(log_rate, self.coefficients)[0].sum() + 0.5 * (trial @ trial))
                    if (trial_value <= value + 1e-4 * 2.0**(-power) * (gradient @ step) + 1e-12):
                        state = trial
                        break
                else:
                    break
        except (ValueError, np.linalg.LinAlgError):
            pass
        result = CorrelatedCharge._reference_laplace(self)
        result.update(solver="reference_fallback", reference_fallback=True, posterior_evaluations=evaluations)
        return result
