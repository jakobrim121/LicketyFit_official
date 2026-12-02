"""Shared MCS rate fluctuations with IWCD's native compound-charge readout.

IWCD combines selected digit charges and charge-weighted times over a gate that can exceed its 64 ns digit integration
group. The WCTE single-group selected-digit law is therefore inapplicable. This adapter preserves the IWCD observed-data
law and replaces only its independent charge marginal. The conditional timing term, amplitude prior, and physical loss
prior remain.
"""

from copy import copy
from functools import partial
from weakref import proxy
import numpy as np
from scipy.special import logsumexp

from licketyfit.correlated.operators.correlated_charge import CorrelatedCharge, conditional_rows, lognormal_factors
from .iwcd_charge_adjoint import derivatives
from licketyfit.correlated.operators.correlated_charge_pullback import factor_pullback
from .path_reverse import direct_factors
from licketyfit.correlated.operators.optical_gradient_objective import TransportGradient
from licketyfit.readout.amplitude_pullback import pullback, time_pullback

def native_reverse(basis):
    from licketyfit.inference.optical_adjoint import adjoint

    replay = getattr(basis, "iwcd_literal_replay", None)
    if replay is None:
        gradient, conditional = pullback(basis)
        timing = time_pullback(basis, gradient)
    else:
        nodes, probability = basis.quadrature
        # The inherited analytic wrapper hides replay to prevent an unsafe whole-basis switch. Restore it only after
        # that switch point, so the guard and this reverse use the exact per-node forward choice.
        basis.replay = replay
        forward = basis.nll_many(nodes)
        bad = (basis.last_error > basis.tolerance) | ~np.isfinite(basis.last_error)
        conditional = np.empty(len(nodes))
        pieces = []
        for mask, source in ((~bad, basis), (bad, replay)):
            if not np.any(mask):
                continue
            part = copy(source)
            part.quadrature = nodes[mask], probability[mask]
            g, value = pullback(part)
            if np.max(abs(value - forward[mask])) > 2e-8:
                raise ValueError("IWCD split reverse does not reproduce its scored nodes")
            t = time_pullback(part, g)
            optical = adjoint(part, g, t)
            conditional[mask] = value
            pieces.append((g, t, optical))
        gradient = dict(
            packed=np.zeros((6, basis.packed.shape[1])), totals=np.zeros((2, basis.na)),
            reflected=np.zeros_like(basis.reflected), raw_charge=np.zeros_like(basis.raw_charge),
            delta=np.zeros_like(basis.delta)
        )
        combined = {name: np.zeros_like(value) for name, value in pieces[0][2].items()}
        clock = 0.0
        for g, t, optical in pieces:
            for name in ("totals", "reflected", "raw_charge", "delta"):
                gradient[name] += g[name]
            for name in combined:
                if combined[name].shape != optical[name].shape:
                    raise ValueError("IWCD mixed timing adjoints have different physical layouts")
                combined[name] += optical[name]
            clock += float(t.sum())
        # All packed sensitivities have already been mapped to common physical photon fields. Do not map the two
        # different atom layouts together.
        gradient["_iwcd_physical_adjoint"] = combined
        timing = np.zeros(basis.packed.shape[1])
        if len(timing):
            timing[0] = clock
        elif clock != 0.0:
            raise ValueError("Nonzero clock derivative without timing atoms")
    correction = getattr(basis, "iwcd_charge_correction", None)
    if correction is not None:
        gradient["raw_charge"] += correction[0]
        gradient["delta"] += correction[1]
    return gradient, timing, conditional

def native_parent(parent):
    class IWCDParent(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.boundary_optical_probes = True

        def calculate(self, state, *, order=32):
            result = super().calculate(state, order=order)
            basis = result[1]
            basis.light.boundary_optical_probes = True
            if not hasattr(basis, "pullback"):
                basis.pullback = partial(native_reverse, proxy(basis))
            if basis.replay is not None:
                basis.iwcd_literal_replay = basis.replay
            return result

    return IWCDParent

class IWCDShared(TransportGradient):
    latent_continuation = True
    defer_range_gradient = True
    reverse_covariance_bends = True
    reverse_covariance_pose = True

    def calculate(self, state, *, order=32):
        key = tuple(state), order
        if key not in self.corrected:
            value, basis, amplitude, detail = self.base.calculate(state, order=order)
            nodes, probability = basis.quadrature
            live = probability > 0.0
            nodes, probability = nodes[live], probability[live]
            _, factors = direct_factors(basis.light, averaged=True, factory=self.factor_paths)
            coefficients = basis.event.charge_workspace.response
            active = np.flatnonzero(np.any(factors != 0.0, axis=1))
            # Exact factorization: zero-response PMTs have their ordinary charge law and cancel from the correlated
            # correction.
            selected_factors = factors[active]
            selected_coefficients = np.ascontiguousarray(coefficients[active])
            entries, changes = [None] * len(nodes), np.zeros(len(nodes))
            previous = None
            sequence = (np.argsort(nodes, kind="stable") if self.latent_continuation else range(len(nodes)))
            for node_index in sequence:
                node = nodes[node_index]
                if len(active) == 0:
                    entries[node_index] = (None, None)
                    continue
                mean = basis.light.charge_mean(float(node))[active]
                model = CorrelatedCharge(
                    mean, selected_coefficients, lognormal_factors(mean, basis.norm * selected_factors)
                )
                model.readout_scale = basis.norm
                ordinary = model.poisson()
                marginal = (model.laplace(initial=previous) if self.latent_continuation else model.laplace())
                previous = marginal["state"]
                changes[node_index] = marginal["nll"] - ordinary
                entries[node_index] = (model, marginal)
            logs = np.log(probability) - changes
            correction = -float(logsumexp(logs))
            posterior = np.exp(logs + correction)
            mean = float(posterior @ nodes)
            detail = dict(
                detail, mean_amplitude=mean,
                sd_amplitude=float(np.sqrt(max(0.0, posterior @ (nodes * nodes) - mean * mean))),
                posterior_scope="IWCD correlated charge and conditional timing"
            )
            self.corrected[key] = value + correction, basis, amplitude, detail
            self.prepared[key] = dict(
                nodes=nodes, probability=posterior, entries=entries, factors=factors, active=active
            )
            while len(self.corrected) > 4:
                expired = next(iter(self.corrected))
                self.corrected.pop(expired)
                self.prepared.pop(expired)
        return self.corrected[key]

    def charge_reverse(self, basis, data):
        raw, delta = np.zeros_like(basis.raw_charge), np.zeros_like(basis.delta)
        factor_score = np.zeros_like(data["factors"])
        active = data["active"]
        if len(active) == 0:
            basis.iwcd_charge_correction = raw, delta
            return (np.zeros((6, basis.packed.shape[1])), np.zeros(basis.packed.shape[1]), factor_score, 0.0)
        inactive = np.ones(len(raw), dtype=bool)
        inactive[active] = False
        zero_rows = np.flatnonzero(inactive)
        zero_coefficients = np.ascontiguousarray(basis.event.charge_workspace.response[inactive])
        selected_factors = data["factors"][active]
        brightness = 0.0
        zero_scores, mode_responses = [], []
        for node, weight, (model, marginal) in zip(data["nodes"], data["probability"], data["entries"]):
            scores = derivatives(model, marginal)
            original_score = conditional_rows(model.log_mean, model.coefficients)[1]
            mean_score = scores["log_mean"] - original_score
            total = model.mean / basis.norm
            gt, gj = factor_pullback(total, selected_factors, scores["factors"])
            gt += np.divide(mean_score, total, out=np.zeros_like(total), where=total > 0.0)
            physical = (basis.raw_charge[active] + (float(node) - 1.0) * basis.delta[active]) * basis.norm
            gt = np.where(physical > basis.model.charge_floor, gt, 0.0)
            raw[active] += weight * gt
            delta[active] += weight * (float(node) - 1.0) * gt
            factor_score[active] += weight * gj
            brightness += weight * float(mean_score.sum())
            if len(zero_rows):
                zero_mean = basis.light.charge_mean(float(node))[inactive]
                zero_log = np.full_like(zero_mean, -np.inf)
                np.log(zero_mean, out=zero_log, where=zero_mean > 0.0)
                ordinary = conditional_rows(zero_log, zero_coefficients)[1]
                total_zero = zero_mean / basis.norm
                zero_scores.append(
                    weight * np.divide(ordinary, total_zero, out=np.zeros_like(ordinary), where=total_zero > 0.0)
                )
                mode_responses.append(scores["mode_response"])
        if zero_scores:
            # Do retain sensitivities at currently zero factors. A geometry derivative may create a factor there.
            # Contract amplitude nodes together to avoid allocating a dense PMT x mode array per node.
            factor_score[zero_rows] = np.asarray(zero_scores).T @ np.asarray(mode_responses)
        basis.iwcd_charge_correction = raw, delta
        return (np.zeros((6, basis.packed.shape[1])), np.zeros(basis.packed.shape[1]), factor_score, brightness)

def objective(parent, fitter, event, chart, *, free):
    if free:
        raise ValueError("The IWCD correlated adapter currently requires absolute light yield.")
    return IWCDShared(native_parent(parent), fitter, event, chart, law="correlated")
