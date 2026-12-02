"""Positive integration over the unobserved electron brightness amplitude.

The likelihood is integrated, not minimized, over its conditional Gamma law and possible zero-light atom. Log-amplitude
coordinates cover a wide dynamic range. Charge-floor crossings split panels where the integrand has a kink. The adaptive
fallback checks posterior tails and numerical integration error.
"""

from licketyfit import NATIVE_INITIALIZER

from functools import lru_cache
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import (gammaln, gammaincinv, logsumexp, roots_legendre, roots_hermitenorm)

def parameters(law):
    """Gamma shape/scale and zero atom from already-conditioned scalar moments.

    ``mean`` and ``variance`` include the zero atom. First remove that atom, then measure the positive Gamma amplitude
    in units of ``reference_mean``.
    """
    mean, variance, atom = law["mean"], law["variance"], law["zero_probability"]
    if not (mean > 0 and variance > 0 and 0 <= atom < 1):
        raise ValueError("Invalid moments")
    pm = mean / (1 - atom)
    pv = (variance + mean * mean) / (1 - atom) - pm * pm
    shape = pm * pm / pv
    scale = pv / pm / law["reference_mean"]
    return shape, scale, atom

@lru_cache(maxsize=12)
def hermite(n):
    x, w = roots_hermitenorm(n)
    return x, np.log(w) - 0.5 * np.log(2 * np.pi)

def proposal_mode(basis, shape, scale, potential, steps=2):
    """Locate a proposal for integration; this does not optimize the track."""
    x = float(np.log(shape * scale))
    # A cheap observed-count approximation starts the numerical proposal. It has no role in the final likelihood or
    # prior.
    if hasattr(basis, "raw_charge"):
        d = np.maximum(basis.delta * basis.norm, 0.0)
        b = np.maximum((basis.raw_charge - basis.delta) * basis.norm, 1e-10)
        q = np.maximum(basis.event.charge, 0.0)
        for _ in range(8):
            a = np.exp(x)
            mu = b + a * d
            g = a * np.sum(d * (1 - q / mu)) + a / scale - shape
            h = (a * a * np.sum(q * (d / mu)**2) + a * np.sum(d * (1 - q / mu)) + a / scale)
            x -= float(np.clip(g / max(h, shape * 0.1), -0.5, 0.5))
    curvature = max(shape, 1e-3)
    for _ in range(steps):
        h = 0.035
        left, centre, right = potential(x + np.array([-h, 0.0, h]))
        gradient = (right - left) / (2 * h)
        curvature = max((left + right - 2 * centre) / (h * h), shape * 0.1, 1e-3)
        x -= float(np.clip(gradient / curvature, -0.6, 0.6))
    return x, curvature

def posterior_bounds(potential, x, sigma, tail):
    """Expand until sampled endpoint densities fall below exp(-tail) of the peak."""
    pivot = float(potential(x)[0])
    bounds, gaps = [], []
    for sign in [-1.0, 1.0]:
        distance = 4.0
        for _ in range(10):
            end = x + sign * sigma * distance
            if not -700.0 < end < 700.0:
                break
            gap = float(potential(end)[0]) - pivot
            if gap >= tail:
                bounds.append(end)
                gaps.append(gap)
                break
            distance *= 1.4
    return bounds, gaps

def finish_quadrature(basis, amplitudes, logterms, atom):
    """Add the zero-light atom and normalize positive posterior weights.

    Every integration rule uses this same last step. The retained nodes and probabilities also weight the physical
    likelihood's reverse derivatives.
    """
    extra = int(atom > 1e-14)
    if extra:
        amplitudes = np.r_[0.0, amplitudes]
        logterms = np.r_[np.log(atom) - basis.nll(0.0), logterms]
    value = -float(logsumexp(logterms))
    probability = np.exp(logterms + value)
    basis.quadrature = (amplitudes.copy(), probability.copy())
    mean = float(probability @ amplitudes)
    variance = max(0.0, probability @ (amplitudes * amplitudes) - mean**2)
    return (value, dict(mean_amplitude=mean, sd_amplitude=float(np.sqrt(variance))), extra)

def importance(basis, law, n=12, proposal_steps=2):
    shape, scale, atom = parameters(law)
    calls = 0

    def posterior_x(xx):
        nonlocal calls
        xx = np.asarray(xx)
        aa = np.exp(xx)
        calls += aa.size
        vv = basis.nll_many(aa)
        return (vv + aa / scale - shape * xx + gammaln(shape) + shape * np.log(scale) - np.log1p(-atom))

    x, curvature = proposal_mode(basis, shape, scale, posterior_x, proposal_steps)
    sigma = 1.15 / np.sqrt(curvature)
    nodes, logw = hermite(n)
    xx = x + sigma * nodes
    vv = posterior_x(xx)
    logq = -0.5 * nodes**2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    logterms = logw - vv - logq
    amps = np.exp(xx)
    result, summary, extra = finish_quadrature(basis, amps, logterms, atom)
    calls += extra
    return result, dict(
        **summary, nodes=n, amplitude_evaluations=int(calls), proposal_log_mode=x, proposal_log_sd=float(sigma),
        gamma_shape=float(shape)
    )

def floor_knots(basis):
    if getattr(basis.event, "requires_all_source_channels", False):
        return np.empty(0)  # Selected digits have no artificial charge floor.
    d = np.asarray(basis.delta)
    knots = np.divide(
        basis.model.charge_floor / basis.norm - basis.raw_charge + d, d, out=np.full_like(d, np.nan), where=d != 0.0
    )
    return np.unique(knots[np.isfinite(knots) & (knots > 0.0)])

@lru_cache(maxsize=8)
def legendre(n):
    return roots_legendre(n)

def prepare(basis, law):
    shape, scale, atom = parameters(law)
    constant = gammaln(shape) + shape * np.log(scale) - np.log1p(-atom)
    evaluations = [0]

    def potential(x):
        x = np.atleast_1d(x).astype(float)
        evaluations[0] += len(x)
        a = np.exp(x)
        return basis.nll_many(a) + a / scale - shape * x + constant

    bounds = np.log(gammaincinv(shape, [1e-15, 1.0 - 1e-15]) * scale)
    grid = np.linspace(bounds[0], bounds[1], 65)
    values = potential(grid)
    best = int(np.argmin(values))
    if best in [0, len(grid) - 1]:
        raise ValueError("Posterior mode outside prior-tail search interval")
    opt = minimize_scalar(
        lambda x: float(potential(x)[0]), bounds=tuple(grid[[best - 1, best + 1]]), method="bounded",
        options={"xatol": 1e-9}
    )
    mode = float(opt.x)
    pivot = float(opt.fun)
    # Demand suppressed posterior density at both boundaries; expose the boundary checks in the receipt instead of
    # treating a rule as exact.
    for side in [0, 1]:
        direction = -1.0 if side == 0 else 1.0
        for _ in range(20):
            if float(potential(bounds[side])[0]) - pivot > 42.0:
                break
            bounds[side] += direction
        else:
            raise ValueError("Posterior tail did not close")
    knots = floor_knots(basis)
    cuts = np.log(knots[(knots > np.exp(bounds[0])) & (knots < np.exp(bounds[1]))])
    # Include regular panels so high-order rules do not span a narrow peak.
    h = 0.025
    vv = potential(mode + np.array([-h, 0, h]))
    sigma = 1.0 / np.sqrt(max((vv[0] + vv[2] - 2 * vv[1]) / h**2, 1e-4))
    regular = mode + sigma * np.arange(-12.0, 12.1, 2.0)
    cuts = np.unique(np.r_[bounds, cuts, regular[(regular > bounds[0]) & (regular < bounds[1])]])
    return dict(
        shape=shape, scale=scale, atom=atom, potential=potential, evaluations=evaluations, mode=mode, pivot=pivot,
        cuts=cuts, floor_knots=knots, bounds=bounds, tail_log_density_relative=(potential(bounds) - pivot).tolist()
    )

def integrate_prepared(basis, prepared, order=None, epsrel=2e-10):
    p = prepared
    potential = p["potential"]
    pivot = p["pivot"]
    cuts = p["cuts"]
    before = p["evaluations"][0]
    if order is None:
        components = []
        error = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            value, err = quad(
                lambda x: float(np.exp(pivot - potential(x)[0])), lo, hi, epsabs=1e-12, epsrel=epsrel, limit=100
            )
            components.append(value)
            error += err
        continuous = float(np.sum(components))
        log_cont = np.log(continuous) - pivot
    else:
        x, w = legendre(order)
        widths = (cuts[1:] - cuts[:-1]) / 2
        xx = (cuts[1:] + cuts[:-1])[:, None] / 2 + widths[:, None] * x
        logw = np.log(widths[:, None] * w)
        log_cont = float(logsumexp(logw.ravel() - potential(xx.ravel())))
        error = None
    terms = [log_cont]
    if p["atom"] > 0.0:
        terms.append(np.log(p["atom"]) - basis.nll(0.0))
    result = -float(logsumexp(terms))
    return result, dict(
        method="split_adaptive_log_gamma" if order is None else "split_legendre", order=order, panels=len(cuts) - 1,
        gamma_shape=p["shape"], gamma_scale=p["scale"], zero_atom=p["atom"], floor_knots=len(p["floor_knots"]),
        log_mode=p["mode"], log_bounds=p["bounds"].tolist(), tail_log_density_relative=p["tail_log_density_relative"],
        quadrature_relative_error=None if error is None else error / continuous,
        amplitude_evaluations=p["evaluations"][0] - before
    )

def reference_split(basis, law, order=8, tail=38.0, knot_sigma=4.0):
    shape, scale, atom = parameters(law)
    constant = gammaln(shape) + shape * np.log(scale) - np.log1p(-atom)
    calls = 0

    def potential(x):
        nonlocal calls
        x = np.atleast_1d(x).astype(float)
        a = np.exp(x)
        calls += len(x)
        return basis.nll_many(a) + a / scale - shape * x + constant

    x, curvature = proposal_mode(basis, shape, scale, potential)
    sigma = 1.0 / np.sqrt(curvature)
    bounds, gaps = posterior_bounds(potential, x, sigma, tail)
    if len(bounds) != 2:
        value, detail = integrate_prepared(basis, prepare(basis, law))
        detail["integration_method"] = "adaptive_bound_fallback"
        return value, detail
    knots = floor_knots(basis)
    lo, hi = bounds
    logk = np.log(knots)
    inside = logk[(logk > lo) & (logk < hi) & (np.abs(logk - x) < knot_sigma * sigma)]
    regular = x + sigma * np.arange(np.floor((lo - x) / sigma / 2) * 2, np.ceil((hi - x) / sigma / 2) * 2 + 1, 2.0)
    cuts = np.unique(np.r_[bounds, inside, regular[(regular > lo) & (regular < hi)]])
    widths = (cuts[1:] - cuts[:-1]) / 2
    centers = (cuts[1:] + cuts[:-1]) / 2
    relative = 2 * widths / sigma
    orders = np.where(relative <= 0.25, 3, np.where(relative <= 0.5, 4, np.where(relative <= 1.0, 6, 8)))
    if order >= 12:
        orders = np.minimum(12, orders + 4)
    xs = []
    ws = []
    for n in np.unique(orders):
        choose = orders == n
        nodes, weights = legendre(int(n))
        xs.append((centers[choose, None] + widths[choose, None] * nodes).ravel())
        ws.append(np.log(widths[choose, None] * weights).ravel())
    xx = np.concatenate(xs)
    amps = np.exp(xx)
    logterms = np.concatenate(ws) - potential(xx)
    result, summary, extra = finish_quadrature(basis, amps, logterms, atom)
    calls += extra
    return result, dict(
        integration_method="positive_split_log_gamma", nodes=len(basis.quadrature[0]), panels=len(cuts) - 1,
        used_floor_knots=len(inside), all_floor_knots=len(knots), order=order, amplitude_evaluations=calls, **summary,
        gamma_shape=float(shape), log_bounds=bounds, tail_log_density_relative=gaps
    )

def split(basis, law, order=8, tail=38.0, knot_sigma=4.0):
    """Integrate a positive amplitude density while resolving charge-floor kinks.

    Sparse kinks use explicit fixed panels; many empty-PMT kinks use adaptive panels. Splitting changes the integration
    rule, never the likelihood.
    """
    raw_knots = np.divide(
        basis.model.charge_floor / basis.norm - basis.raw_charge + basis.delta, basis.delta,
        out=np.full_like(basis.delta, np.nan), where=basis.delta != 0.0
    )
    valid = np.isfinite(raw_knots) & (raw_knots > 0.0)
    # The original rule is efficient when there are few charge-floor kinks. This count selects an algorithm, never
    # changes the physical likelihood.
    if np.count_nonzero(valid & (basis.event.charge == 0.0)) < 128:
        return reference_split(basis, law, order=order, tail=tail, knot_sigma=knot_sigma)
    shape, scale, atom = parameters(law)
    constant = gammaln(shape) + shape * np.log(scale) - np.log1p(-atom)
    calls = 0

    def potential(xx):
        nonlocal calls
        xx = np.atleast_1d(xx).astype(float)
        aa = np.exp(xx)
        calls += len(xx)
        return basis.nll_many(aa) + aa / scale - shape * xx + constant

    x, curvature = proposal_mode(basis, shape, scale, potential)
    sigma = 1.0 / np.sqrt(curvature)
    bounds, gaps = posterior_bounds(potential, x, sigma, tail)
    if len(bounds) != 2:
        value, detail = integrate_prepared(basis, prepare(basis, law))
        detail["integration_method"] = "adaptive_bound_fallback"
        return value, detail
    pivot = float(potential(x)[0])
    q = np.maximum(basis.event.charge, 0.0)
    lo, hi = bounds
    hit_knots = np.log(raw_knots[valid & (q > 0.0)])
    hit_knots = hit_knots[(hit_knots > lo) & (hit_knots < hi)]
    empty_knots = np.unique(np.log(raw_knots[valid & (q == 0.0)]))
    empty_knots = empty_knots[(empty_knots > lo) & (empty_knots < hi)]
    regular = x + sigma * np.arange(np.floor((lo - x) / sigma / 2) * 2, np.ceil((hi - x) / sigma / 2) * 2 + 1, 2.0)
    cuts = np.unique(np.r_[bounds, hit_knots, regular[(regular > lo) & (regular < hi)]])
    pending = np.column_stack([cuts[:-1], cuts[1:]])
    accepted = []
    refinements = 0
    # Target estimated relative integration error: 1e-7 for search and
    # 1e-9 for final scoring. Successive rules estimate, not bound, the error.
    tolerance = 1e-8 if order >= 12 else 1e-6
    total_scale = max(sigma * np.sqrt(2 * np.pi), 1e-10)
    total_error = 0.0
    for depth in range(20):
        centre = pending.mean(axis=1)
        widths = (pending[:, 1] - pending[:, 0]) / 2
        estimates = []
        fine_data = None
        for n in [8, 16]:
            nodes, weights = legendre(n)
            xx = centre[:, None] + widths[:, None] * nodes
            logweights = (np.log(widths[:, None] * weights) + pivot - potential(xx.ravel()).reshape(xx.shape))
            terms = np.exp(logweights)
            estimates.append(terms.sum(axis=1))
            if n == 16:
                fine_data = (xx, logweights)
        errors = abs(estimates[1] - estimates[0])
        allowances = tolerance * total_scale * (2 * widths) / (hi - lo) / 10.0
        good = errors <= allowances
        for j in np.flatnonzero(good):
            accepted.append((fine_data[0][j], fine_data[1][j]))
            total_error += float(errors[j])
        bad = pending[~good]
        if not len(bad):
            break
        next_panels = []
        for a, b in bad:
            knots = empty_knots[(empty_knots > a) & (empty_knots < b)]
            midpoint = float(knots[len(knots) // 2]) if len(knots) else 0.5 * (a + b)
            next_panels.extend([(a, midpoint), (midpoint, b)])
        refinements += len(bad)
        pending = np.asarray(next_panels)
    else:
        value, detail = integrate_prepared(basis, prepare(basis, law))
        detail["integration_method"] = "panel_convergence_fallback"
        return value, detail
    xx = np.concatenate([v[0] for v in accepted])
    logterms = np.concatenate([v[1] for v in accepted]) - pivot
    amps = np.exp(xx)
    result, summary, extra = finish_quadrature(basis, amps, logterms, atom)
    calls += extra
    relative_error = total_error / max(np.exp(pivot - result), 1e-300)
    if not np.isfinite(relative_error) or relative_error > tolerance / 10.0:
        value, detail = integrate_prepared(basis, prepare(basis, law))
        detail["integration_method"] = "panel_relative_error_fallback"
        return value, detail
    return result, dict(
        integration_method="adaptive_observed_floor_panels", nodes=len(basis.quadrature[0]), panels=len(accepted),
        refinements=refinements, hit_floor_knots=len(hit_knots), empty_floor_knots=len(empty_knots),
        estimated_relative_error=relative_error, amplitude_evaluations=calls, **summary, gamma_shape=float(shape),
        log_bounds=bounds, tail_log_density_relative=gaps
    )

def evaluate(basis, law, n=32):
    shape, scale, atom = parameters(law)
    if (n >= 64 and shape >= 5.0 and getattr(basis.event, "requires_all_source_channels", False)):
        # WCTE has no artificial charge floor, so its amplitude integral is smooth. Check successive positive Gaussian
        # rules before resorting to the much more expensive panel integral. Full photon fields and selected-charge
        # normalization are evaluated at every node.
        previous, _ = importance(basis, law, 16)
        for order in (32, 64, 128):
            value, detail = importance(basis, law, order)
            error = abs(value - previous)
            if error < 1e-9:
                detail.update(integration_method="converged_positive_log_amplitude", successive_order_nll_error=error)
                return value, detail
            previous = value
    bounds = gammaincinv(shape, np.array([1e-12, 1.0 - 1e-12])) * scale
    knots = floor_knots(basis)
    nonsmooth = bool(np.any((knots > bounds[0]) & (knots < bounds[1])))
    if shape < 5.0 or nonsmooth or n >= 64:
        return split(
            basis, law, order=12 if n >= 64 else 8, tail=42.0 if n >= 64 else 38.0, knot_sigma=8.0 if n >= 64 else 4.0
        )
    if not NATIVE_INITIALIZER:
        selected = getattr(basis.event, "requires_all_source_channels", False)
        order = getattr(basis, "search_amplitude_nodes", 8) if selected else 16
        steps = getattr(basis, "search_proposal_steps", 2) if selected else 2
    value, detail = ((importance(basis, law, 16)) if NATIVE_INITIALIZER else
                     (importance(basis, law, order, proposal_steps=steps)))
    detail["integration_method"] = (("positive_log_amplitude_importance16") if NATIVE_INITIALIZER else
                                    (f"positive_log_amplitude_importance{order}"))
    return value, detail
