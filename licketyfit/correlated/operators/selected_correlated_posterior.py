"""Marginalize shared primary-rate fluctuations at each electron amplitude.

The base posterior supplies source priors, photon transport and conditional timing. Its amplitude weights are reweighted
by the correlated-charge ratio. The low-rank response describes direct primary photons only; unresolved return-light and
timing fluctuations are separate model limitations.
"""

from .batched_charge_reverse import reverse as batched_count_reverse
from types import SimpleNamespace
import numpy as np
from scipy.special import gammaln, logsumexp, xlogy

from licketyfit.trajectory.path_factory import PathFactory
from licketyfit.correlated.operators.bounded_charge_readout import BoundedCharge
from licketyfit.correlated.operators.correlated_amplitude_readout import window_cache
from licketyfit.correlated.operators.correlated_charge import conditional_rows
from licketyfit.correlated.operators.correlated_charge_adjoints import derivatives
from licketyfit.correlated.operators.correlated_charge_pullback import factor_pullback
from licketyfit.correlated.operators.scattering_rate_factors import direct_factors

class SharedRatePosterior:
    """Marginalize shared photon-rate fluctuations and electron amplitude."""
    def __init__(self, parent, fitter, event, chart, *, law="correlated"):
        assert law == "correlated"
        assert fitter.profile.name in ("WCTE", "IWCD")
        assert fitter.optics.material.particle == "muon"
        assert hasattr(event, "fixed_light_scale")
        self.base = parent(fitter, event, chart)
        self.law = law
        paths = self.base.evaluator.paths
        self.factor_paths = PathFactory(
            modes_per_plane=40, grid_points=paths.grid, radiation_length_mm=paths.radiation_length,
            mcs_enabled=paths.mcs_enabled
        )
        self.corrected, self.details, self.invalid = {}, {}, []
        self.calls = 0
        self.prepared = {}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def scalar(self, state):
        try:
            value = self.calculate(state)[0]
            if np.isfinite(value):
                return float(value)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            self.invalid.append(str(error))
        return 1e30

    def calculate(self, state, *, order=32):
        key = tuple(state), order
        if key not in self.corrected:
            value, basis, amplitude, detail = self.base.calculate(state, order=order)
            nodes, probability = basis.quadrature
            live = probability > 0.0
            nodes, probability = nodes[live], probability[live]
            _, factors = direct_factors(basis.light, averaged=True, factory=self.factor_paths)
            cache = window_cache(basis)
            entries, changes = [], []
            for node in nodes:
                model = BoundedCharge(basis, float(node), factors, cache)
                ordinary = model.poisson()
                marginal = model.laplace()
                changes.append(marginal["nll"] - ordinary)
                entries.append((model, marginal))
            logs = np.log(probability) - changes
            correction = -float(logsumexp(logs))
            posterior = np.exp(logs + correction)
            self.corrected[key] = value + correction, basis, amplitude, detail
            self.prepared[key] = dict(nodes=nodes, probability=posterior, entries=entries, factors=factors, cache=cache)
            while len(self.corrected) > 4:
                expired = next(iter(self.corrected))
                self.corrected.pop(expired)
                self.prepared.pop(expired)
        return self.corrected[key]

    def charge_reverse(self, basis, data):
        coefficient_scores, total_scores = [], []
        factor_score = np.zeros_like(data["factors"])
        brightness_score = 0.0
        for weight, (model, marginal) in zip(data["probability"], data["entries"]):
            scores = derivatives(model, marginal)
            values, original_score, _ = conditional_rows(model.log_mean, model.coefficients)
            count = np.arange(model.coefficients.shape[1])
            logs = (xlogy(count[None, :], model.mean[:, None]) - model.mean[:, None] - gammaln(count + 1))
            coefficient_scores.append(scores["coefficients"] + np.exp(logs + values[:, None]))
            mean_score = scores["log_mean"] - original_score
            total = model.mean / model.readout_scale
            gt, gj = factor_pullback(total, data["factors"], scores["factors"])
            gt += np.divide(mean_score, total, out=np.zeros_like(total), where=total > 0.0)
            total_scores.append(gt)
            factor_score += weight * gj
            brightness_score += weight * float(mean_score.sum())
        packed, timing = batched_count_reverse(
            basis, data, coefficient_scores, total_scores, self.fitter.optics.compiler
        )
        return packed, timing, factor_score, brightness_score

    def rate_factors(self, state, model=None):
        if model is None:
            model = self.base.evaluator.model(state[:7], float(state[31]))
        if model is None:
            raise ValueError("Invalid primary rate-Jacobian derivative.")
        light = SimpleNamespace(model=model, bends=state[7:31])
        return direct_factors(light, averaged=True, factory=self.factor_paths)[1]
