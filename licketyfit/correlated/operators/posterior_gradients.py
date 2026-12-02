"""Posterior-weighted derivatives of the selected-digit likelihood.

Reuse the optical reverse and add the correlated-charge reverse. Moving finite-quadrature nodes make some navigation
derivatives approximate; complete scalar scores still decide proposal acceptance. Unsupported physical branches retain
feasible complete-score differences.
"""

from unittest.mock import patch
import numpy as np

import licketyfit.correlated.operators.selected_correlated_posterior as correlated
from licketyfit.inference.final_objective import SCALES

def scale_score(basis, gradient):
    """A common log brightness multiplies every photon-mass component."""
    return float(
        np.sum(gradient["packed"][:4] * basis.packed[:4]) + np.sum(gradient["totals"] * basis.totals[2:4]) +
        np.sum(gradient["reflected"] * basis.reflected)
    )

class PosteriorGradient(correlated.SharedRatePosterior):
    def gradient(self, state, iteration, *, navigation):
        _, basis, _, _ = self.calculate(state)
        data = self.prepared[tuple(state), 32]
        packed, timing, factor_score, brightness = self.charge_reverse(basis, data)
        original = basis.pullback
        self.brightness_gradient = None

        def pullback():
            gradient, clock, conditional = original()
            self.brightness_gradient = brightness + scale_score(basis, gradient)
            gradient["packed"] += packed
            return gradient, clock + timing, conditional

        with patch.object(basis, "quadrature",
                          (data["nodes"],
                           data["probability"])), patch.object(basis, "replay",
                                                               None), patch.object(basis, "pullback", pullback):
            result = list(self.base.gradient(state, iteration, navigation=navigation))
        if not getattr(self, "fixed_rate_response", False):
            for axis in list(range(6)) + list(range(7, 32)):
                step = SCALES[axis] * 1e-5
                high, low = state.copy(), state.copy()
                high[axis] += step
                low[axis] -= step
                model = basis.model if 7 <= axis < 31 else None
                change = self.rate_factors(high, model) - self.rate_factors(low, model)
                result[0][axis] += np.sum(factor_score * change) / (2 * step)
        # A parent fallback differentiates its ordinary charge law. On an unsupported optical branch, use this model's
        # complete score instead.
        missing = set(range(38)) - set(result[4].get("analytic_axes", []))
        for axis in sorted(missing):
            step = SCALES[axis] * 1e-5
            high, low = state.copy(), state.copy()
            high[axis] += step
            low[axis] -= step
            plus, minus = self.scalar(high), self.scalar(low)
            if max(plus, minus) < 1e29:
                result[0][axis] = (plus - minus) / (2 * step)
            elif min(plus, minus) < 1e29:
                value = self.scalar(state)
                result[0][axis] = ((plus - value) / step if plus < 1e29 else (value - minus) / step)
            else:
                raise ValueError(f"No feasible shared-light derivative on axis {axis}.")
        result[4] = dict(
            result[4], analytic_navigation=True, finite_quadrature_derivative_exact=False, covariance_derivatives=(
                "fixed in surrogate" if getattr(self, "fixed_rate_response", False) else "retained in complete model"
            ), complete_score_fallback_axes=sorted(missing)
        )
        return tuple(result)
