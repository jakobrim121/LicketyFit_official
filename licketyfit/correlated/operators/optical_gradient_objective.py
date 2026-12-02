"""Use physical range, clock and brightness derivatives for the same score.

Two small optical probes supply a symmetric range derivative. Their light changes are contracted with the existing
likelihood adjoint, avoiding two new amplitude/rate integrations. Priors and the rate-covariance derivative are
retained. Complete scalar differences remain the validation reference.
"""

from unittest.mock import patch
from contextlib import nullcontext

import numpy as np
from scipy.special import digamma

from licketyfit.correlated.operators.posterior_gradients import PosteriorGradient
from licketyfit.correlated.operators.rate_covariance_gradient import gradient as covariance_gradient
from licketyfit.correlated.operators.contracted_rate_response import rate_contract
from licketyfit.correlated.operators.brightness_transport_cache import BrightnessTransportCache
from licketyfit.inference import final_objective
from licketyfit.inference.final_objective import SCALES
from licketyfit.inference.optical_adjoint import optical_difference, contract
from licketyfit.physics.energy_loss.energy_fluctuations import prior as loss_prior

class TransportGradient(PosteriorGradient):
    def gradient(self, state, iteration, *, navigation):
        saved = {}
        original_adjoint = final_objective.adjoint
        original_charge = self.charge_reverse

        def remember_adjoint(basis, gradient, timing):
            optical = original_adjoint(basis, gradient, timing)
            saved.update(basis=basis, gradient=gradient, optical=optical)
            return optical

        def remember_charge(*args):
            result = original_charge(*args)
            saved["factor_score"] = result[2]
            return result

        # The complete range derivative below replaces the parent's value. Preserve the parent's navigation column, but
        # defer its scalar work.
        deferred = (
            patch.object(self.base, "deferred_physical_axes", frozenset({5}), create=True)
            if getattr(self, "defer_range_gradient", False) else nullcontext()
        )
        with deferred, patch.object(final_objective, "adjoint",
                                    remember_adjoint), patch.object(self, "charge_reverse", remember_charge):
            result = list(covariance_gradient(self, state, iteration, navigation=navigation))
        result[0] = result[0].copy()
        step = SCALES[5] * 1e-5
        high, low = state.copy(), state.copy()
        high[5] += step
        low[5] -= step
        try:
            basis = saved["basis"]
            plus, minus = (self.base.thin_basis(z, basis) for z in (high, low))
            first, second = optical_difference(basis, plus), optical_difference(basis, minus)
            tangents = {name: ((first[name] - second[name]) / (2 * step))[..., None] for name in first}
            score = float(contract(tangents, saved["gradient"], saved["optical"])[0])
            _, (shape, scale, atom), _ = self.amplitude_prior(state)
            prepared = self.prepared[tuple(state), 32]
            amplitude, weight = prepared["nodes"], prepared["probability"]
            live = amplitude > 0.0
            a, w = amplitude[live], weight[live]
            prior_score = np.array([
                w @ (digamma(shape) + np.log(scale) - np.log(a)), w @ (shape / scale - a / scale**2),
                w.sum() / (1 - atom)
            ])
            if np.any(~live):
                prior_score[2] -= weight[~live].sum() / atom
            values_plus = self.amplitude_prior(high, plus.source_parameters)[1]
            values_minus = self.amplitude_prior(low, minus.source_parameters)[1]
            score += float(prior_score @ (values_plus - values_minus)) / (2 * step)
            score += (loss_prior(high[5], high[31]) - loss_prior(low[5], low[31])) / (2 * step)
            score += (
                rate_contract(self, high, saved["factor_score"]) - rate_contract(self, low, saved["factor_score"])
            ) / (2 * step)
            result[0][5] = score
            fallback = None
        except (ValueError, RuntimeError, FloatingPointError, KeyError) as error:
            result[0][5] = (self.scalar(high) - self.scalar(low)) / (2 * step)
            fallback = str(error)
        # The clock moves uncompressed physical photons. Its reverse must include their redistribution between the fixed
        # arrival-time bins.
        optical = saved.get("optical", {})
        names = ("times", "primary_time", "electron_time")
        clock_available = all(name in optical for name in names)
        if clock_available:
            result[0][6] = sum(float(optical[name].sum()) for name in names)
        else:
            high, low = state.copy(), state.copy()
            high[6] += SCALES[6] * 1e-5
            low[6] -= SCALES[6] * 1e-5
            result[0][6] = (self.scalar(high) - self.scalar(low)) / (2 * SCALES[6] * 1e-5)
        result[4] = dict(
            result[4], central_optical_range=True, range_fallback=fallback, physical_clock_reverse=clock_available
        )
        return tuple(result)

class FreeBrightnessTransport(BrightnessTransportCache):
    """The same posterior with a free, unpenalized event brightness."""

    posterior_type = TransportGradient

def objective(parent, fitter, event, chart, *, free):
    assert fitter.profile.name == "WCTE"
    assert np.array_equal(parent.projected(np.ones(38))[32:], np.zeros(6))
    constructor = FreeBrightnessTransport if free else TransportGradient
    return constructor(parent, fitter, event, chart, law="correlated")
