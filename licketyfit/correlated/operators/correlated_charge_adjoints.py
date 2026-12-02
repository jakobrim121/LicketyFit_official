"""Differentiate the Laplace marginal of shared positive photon rates.

Retain the latent-stationarity and log-Hessian-normalization derivatives. The resulting scores act on mean rates, count
coefficients and rate factors.
"""

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import gammaln, logsumexp, xlogy

def derivatives(model, approximation):
    """Return derivatives for log mean, count coefficients, and rate factors.

    Each coefficient is P(observed charge and selection | photon count). The caller must also differentiate these three
    optical inputs with respect to physical parameters. No frozen-covariance shortcut is used.
    """
    latent = np.asarray(approximation["state"])
    if approximation["gradient_max"] > 2e-7:
        raise ValueError("The latent optimum must be stationary first.")
    factors = model.factors
    rates = model.mean * np.exp(factors @ latent - 0.5 * model.variance)
    count = np.arange(model.coefficients.shape[1])
    log_poisson = (xlogy(count[None, :], rates[:, None]) - rates[:, None] - gammaln(count + 1))
    log_coefficient = np.full_like(model.coefficients, -np.inf)
    np.log(model.coefficients, out=log_coefficient, where=model.coefficients > 0.0)
    log_probability = logsumexp(log_poisson + log_coefficient, axis=1)
    probability = np.exp(log_poisson + log_coefficient - log_probability[:, None])
    mean = probability @ count
    deviation = count[None, :] - mean[:, None]
    variance = np.sum(probability * deviation**2, axis=1)
    third = np.sum(probability * deviation**3, axis=1)

    # First three log-rate derivatives of the conditional negative log density.
    score, curvature, curvature_slope = rates - mean, rates - variance, rates - third
    inverse_times_factors = cho_solve((approximation["cholesky"], True), factors.T).T
    leverage = np.sum(factors * inverse_times_factors, axis=1)
    latent_correction = cho_solve((approximation["cholesky"], True), 0.5 * factors.T @ (leverage * curvature_slope))
    projected_correction = factors @ latent_correction
    log_mean_score = (score + 0.5 * leverage * curvature_slope - projected_correction * curvature)

    coefficient_score = -np.exp(log_poisson - log_probability[:, None]) * (
        1.0 + 0.5 * leverage[:, None] * (deviation**2 - variance[:, None]) - projected_correction[:, None] * deviation
    )
    factor_score = (
        log_mean_score[:, None] * (latent[None, :] - factors) + curvature[:, None] * inverse_times_factors -
        score[:, None] * latent_correction
    )
    return dict(log_mean=log_mean_score, coefficients=coefficient_score, factors=factor_score)
