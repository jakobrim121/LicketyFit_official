"""Compress only within amplitude intervals with unchanged charge-floor branches.

Keep the complete native measure for ordinary charge, timing, priors and their gradients. No posterior mass or zero atom
is dropped.
"""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from scipy.special import logsumexp
from scipy.interpolate import BarycentricInterpolator
from licketyfit_fast.runtime_iwcd.positive_amplitude_quadrature import compress

def partition(basis, nodes, probability, order):
    lower, upper = nodes.min(), nodes.max()
    slope = basis.delta * basis.norm
    intercept = (basis.raw_charge - basis.delta) * basis.norm
    moving = slope != 0
    cuts = (basis.model.charge_floor - intercept[moving]) / slope[moving]
    cuts = np.unique(cuts[(cuts > max(lower, 0.0)) & (cuts < upper)])
    groups = np.searchsorted(cuts, nodes, side="right")
    reduced, weights = [], []
    for group in np.unique(groups):
        selected = (groups == group) & (nodes > 0) & (probability > 0)
        if not np.any(selected):
            continue
        mass = probability[selected].sum()
        x, w = compress(nodes[selected], probability[selected], order)
        reduced.extend(x.tolist())
        weights.extend((w / w.sum() * mass).tolist())
    atom = probability[nodes == 0].sum()
    if atom > 0:
        reduced.insert(0, 0.0)
        weights.insert(0, float(atom))
    return np.asarray(reduced), np.asarray(weights), cuts

def ordinary_measure(basis, order):
    """Keep native weights separate from the correlated posterior and rule.

    A finer rule can reuse photon arrays through a shallow copy. It must capture its newly integrated weights rather
    than inherit the old rule.
    """
    saved = getattr(basis, "ordinary_amplitude_measure", None)
    if saved is None or saved[0] != order:
        saved = (order, *(x.copy() for x in basis.quadrature))
        basis.ordinary_amplitude_measure = saved
    return saved[1:]

@contextmanager
def installed(order):
    from licketyfit.correlated.iwcd_posterior import IWCDShared

    original = IWCDShared.calculate
    reverse = IWCDShared.charge_reverse
    requested = int(order)

    def calculate(self, state, *, order=32):
        key = tuple(state), order
        if key in self.corrected:
            return self.corrected[key]
        base_calculate = self.base.calculate
        saved = {}

        def reduced(*args, **kwargs):
            value, basis, amplitude, detail = base_calculate(*args, **kwargs)
            nodes, probability = ordinary_measure(basis, order)
            saved["native"] = nodes, probability
            small, weight, cuts = partition(basis, nodes, probability, requested)
            saved["cuts"] = cuts
            basis.quadrature = small, weight
            return value, basis, amplitude, detail

        with patch.object(self.base, "calculate", reduced):
            result = original(self, state, order=order)
        value, basis, amplitude, detail = result
        data = self.prepared[key]
        nodes, probability = saved["native"]
        live = probability > 0
        nodes, probability = nodes[live], probability[live]
        small = data["nodes"]
        small_probability = data["probability"]
        corrections = np.array([
            m["nll"] - model.poisson() if model is not None else 0.0 for model, m in data["entries"]
        ])
        cuts = saved["cuts"]
        full_groups = np.searchsorted(cuts, nodes, side="right")
        small_groups = np.searchsorted(cuts, small, side="right")
        change = np.zeros_like(nodes)
        for group in np.unique(full_groups):
            use = (full_groups == group) & (nodes > 0)
            select = (small_groups == group) & (small > 0)
            if not np.any(use):
                continue
            x, y = small[select], corrections[select]
            if not len(x):
                raise ValueError("Missing amplitude interval")
            if len(x) == 1:
                change[use] = y[0]
            else:
                middle = 0.5 * (x.min() + x.max())
                span = 0.5 * (x.max() - x.min())
                polynomial = BarycentricInterpolator((x - middle) / span, y, random_state=20261030)
                change[use] = polynomial((nodes[use] - middle) / span)
        if np.any(nodes == 0):
            change[nodes == 0] = corrections[small == 0][0]
        if not np.isfinite(change).all():
            raise ValueError("Nonfinite amplitude interval correction")
        logs = np.log(probability) - change
        correction = -float(logsumexp(logs))
        full_probability = np.exp(logs + correction)
        data.update(
            latent_nodes=small, latent_probability=small_probability, nodes=nodes, probability=full_probability,
            charge_floor_intervals=len(cuts) + 1
        )
        basis.quadrature = nodes, full_probability
        mean = float(full_probability @ nodes)
        detail = dict(
            detail, mean_amplitude=mean,
            sd_amplitude=float(np.sqrt(max(0.0, full_probability @ (nodes * nodes) - mean * mean))),
            native_amplitude_nodes=len(nodes), latent_amplitude_nodes=len(small), charge_floor_intervals=len(cuts) + 1
        )
        result = (float(base_calculate(state, order=order)[0] + correction), basis, amplitude, detail)
        self.corrected[key] = result
        return result

    def charge_reverse(self, basis, data):
        if "latent_nodes" in data:
            data = dict(data, nodes=data["latent_nodes"], probability=data["latent_probability"])
        return reverse(self, basis, data)

    with patch.object(IWCDShared, "calculate", calculate), patch.object(IWCDShared, "charge_reverse", charge_reverse):
        yield
