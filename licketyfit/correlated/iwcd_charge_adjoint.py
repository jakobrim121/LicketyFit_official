"""IWCD Laplace adjoint for fixed count coefficients; unchanged correlated law."""

import numpy as np
from numba import njit
from scipy.linalg import cho_solve

@njit(cache=True)
def count_moments(rates, coefficients):
    channels, width = coefficients.shape
    means = np.empty(channels)
    variances = np.empty(channels)
    thirds = np.empty(channels)
    for c in range(channels):
        mu = rates[c]
        vacuum = np.exp(-mu)
        p = vacuum
        probability = p * coefficients[c, 0]
        count = 0.0
        for n in range(1, width):
            p *= mu / n
            term = p * coefficients[c, n]
            probability += term
            count += n * term
        bound = p * (mu / width) / max(1.0 - mu / (width + 1.0), 1e-300)
        if mu >= width or bound > 1e-12 * max(vacuum, 1e-300):
            raise ValueError("Insufficient count support for correlated rate")
        if probability <= 0.0 or not np.isfinite(probability):
            raise ValueError("Unsupported selected digit")
        mean = count / probability
        p = vacuum
        variance = 0.0
        third = 0.0
        for n in range(width):
            if n:
                p *= mu / n
            weight = p * coefficients[c, n] / probability
            delta = n - mean
            variance += weight * delta * delta
            third += weight * delta * delta * delta
        means[c] = mean
        variances[c] = variance
        thirds[c] = third
    return means, variances, thirds

def derivatives(model, approximation):
    if approximation["gradient_max"] > 2e-7:
        raise ValueError("The latent optimum must be stationary first.")
    latent = np.asarray(approximation["state"])
    factors = model.factors
    rates = model.mean * np.exp(factors @ latent - 0.5 * model.variance)
    mean, variance, third = count_moments(rates, model.coefficients)
    score, curvature, curvature_slope = rates - mean, rates - variance, rates - third
    inverse_times_factors = cho_solve((approximation["cholesky"], True), factors.T).T
    leverage = np.sum(factors * inverse_times_factors, axis=1)
    correction = cho_solve((approximation["cholesky"], True), 0.5 * factors.T @ (leverage * curvature_slope))
    projected = factors @ correction
    log_mean = score + 0.5 * leverage * curvature_slope - projected * curvature
    factor_score = (
        log_mean[:, None] * (latent[None, :] - factors) + curvature[:, None] * inverse_times_factors -
        score[:, None] * correction
    )
    return dict(log_mean=log_mean, factors=factor_score, mode_response=latent - correction)
