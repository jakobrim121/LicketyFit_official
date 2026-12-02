"""Grow photoelectron-count support with conservative moment-tail bounds.

Reuse the selected-charge coefficients. Increase count support whenever omitted probability or count moments could
affect the latent-rate solve. The complete reference support remains available as a fallback.
"""

import numpy as np
from scipy.special import gammaln

from licketyfit.correlated.operators.correlated_charge import CorrelatedCharge, charge_coefficients, conditional_rows, lognormal_factors

class BoundedCharge(CorrelatedCharge):
    moment_tolerance = 1e-14

    def __init__(self, basis, amplitude, rate_jacobian, cache, record=None):
        assert basis.norm == basis.event.fixed_light_scale
        packed = basis.packed.copy()
        packed[0] += amplitude * packed[1]
        packed[2] += amplitude * packed[3]
        packed[[1, 3]] = 0.0
        self.inputs = (basis.offsets, packed, basis.response, basis.event.charge, cache, basis.tables[0][:, -1])
        self.full_width = basis.response.shape[1]
        # Count coefficients are probabilities, or a probability times the measured-charge response density. Bound both
        # cases conservatively.
        self.log_coefficient_bound = np.log(np.maximum(1.0, basis.response.max(axis=1)) * (1.0 + 1e-10))
        self.prefix_builds, self.record = 0, record
        self.readout_scale = float(basis.norm)
        total, coefficients = self.prefix(min(64, self.full_width))
        mean = total * self.readout_scale
        super().__init__(mean, coefficients, lognormal_factors(mean, rate_jacobian * self.readout_scale))

    def prefix(self, width):
        offsets, packed, response, observed, cache, edge = self.inputs
        self.prefix_builds += 1
        return charge_coefficients(offsets, packed, response[:, :width], observed, *cache, edge)

    def grow(self):
        width = min(2 * self.coefficients.shape[1], self.full_width)
        total, self.coefficients = self.prefix(width)
        assert np.array_equal(total * self.readout_scale, self.mean)

    def rows(self, log_rate):
        while True:
            width = self.coefficients.shape[1]
            try:
                result = conditional_rows(log_rate, self.coefficients)
            except ValueError:
                if width == self.full_width:
                    raise
                self.grow()
                continue
            if width == self.full_width:
                return result  # Exactly the original finite-count target.
            mean = np.exp(log_rate)
            # The existing kernel already requires mean < width. Bound the remaining Poisson series by its first term
            # and a geometric sum.
            log_tail = (width * log_rate - mean - gammaln(width + 1) - np.log1p(-mean / (width + 1)))
            # Within the reference support, n^2 <= full_width^2. Thus one
            # bound controls probability and both count moments relative to
            # the observed digit probability exp(-result[0]).
            log_error = (log_tail + self.log_coefficient_bound + 2 * np.log(self.full_width) + result[0])
            if np.all(log_error <= np.log(self.moment_tolerance)):
                return result
            self.grow()

    def poisson(self):
        return float(self.rows(self.log_mean)[0].sum())

    def posterior(self, coordinates):
        log_rate = self.log_mean + self.factors @ coordinates - 0.5 * self.variance
        values, gradient, curvature = self.rows(log_rate)
        return (
            float(values.sum() + 0.5 * (coordinates @ coordinates)), coordinates + self.factors.T @ gradient,
            np.eye(len(coordinates)) + (self.factors.T * curvature) @ self.factors
        )

    def laplace(self):
        result = super().laplace()
        if self.record is not None:
            self.record(
                dict(
                    prefix_width=self.coefficients.shape[1], full_width=self.full_width,
                    prefix_builds=self.prefix_builds, reference_fallback=result["reference_fallback"]
                )
            )
        return result
