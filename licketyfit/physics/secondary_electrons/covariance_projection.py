"""Fit a positive source representation to physical covariance moments.

This optimization uses the collision law, never detector observations or event truth. It first matches selected moments,
then minimizes the weighted error over the full covariance matrix while keeping a positive residual amplitude variance.
The independent series integration is a numerical fallback.
"""

import numpy as np
from scipy.optimize import root, least_squares, minimize
from .controls import prepare, define_basis
from .kernel import scaled_kernel

def prepared(joint, s, mu, covariance, visible, tail, tail_variance, ns, na, moment_order):
    q, H, full_basis, target, audit = prepare(
        joint, s, mu, covariance, visible, tail, tail_variance, ns, na, moment_order
    )
    _, polys, _, means = define_basis(joint, s, mu, covariance)
    direction = np.column_stack([np.r_[poly[1, 0], poly[0, 1:]] for poly in polys[1:]])
    basis = np.column_stack([full_basis[:, 0], full_basis[:, 1:] @ direction])
    return q, H, basis, target, audit, polys, means

def solve(
    joint, s, mu, covariance, visible, tail=0.0, tail_variance=0.0, zero_atom=0.0, *, ns=16, na=32, moment_order=6,
    initial=None, baseline_initial=None, maxiter=150, kernel=scaled_kernel, preparation=None
):
    """Represent physical light covariance using three positive Gaussian fields.

    joint is light mass on birth fraction s × angular cosine mu. First solve the retained moment equations, then reduce
    the full scaled covariance error subject to a positive residual Gamma-amplitude variance. This is a physics-only
    closure solve; no PMT observations are involved.
    """
    if preparation is None:
        preparation = prepared(joint, s, mu, covariance, visible, tail, tail_variance, ns, na, moment_order)
    q, H, basis, target, audit, polys, means = preparation
    selected = [0, 1, 2, 5]
    C = target[np.ix_(selected, selected)]
    controls = H[:, selected]
    second = 1 + target[0, 0]
    scale = np.sqrt(np.outer(target.diagonal(), target.diagonal()))
    minimum_gamma = (1 + 1e-6) / (1 - zero_atom)
    cross = controls[:, 1:].T @ (q[:, None] * basis[:, 1:])
    L = np.linalg.cholesky(C[1:, 1:] / second)
    B = np.linalg.solve(cross, L).T
    _, B = np.linalg.qr(B)
    B *= np.sign(np.diag(B))[:, None]
    intercept = np.linalg.solve(cross @ B.T, C[1:, 0] / (second * visible / (visible + tail)))
    parameters = np.r_[intercept[0], B[0], intercept[1], B[1, 1:], intercept[2], B[2, 2]]
    if baseline_initial is not None:
        parameters = np.asarray(baseline_initial)
    retained_pairs = [(i, j) for i in selected for j in selected if j >= i and (i or j)]
    all_pairs = [(i, j) for i in range(6) for j in range(i, 6) if i or j]
    factors = np.array([1.0 if i == j else np.sqrt(2.0) for i, j in all_pairs])
    calls = 0
    cache = {}

    def calculate(x):
        nonlocal calls
        if "x" in cache and np.array_equal(x, cache["x"]):
            return cache["value"]
        G, D, shift = kernel(x, q, H, basis)
        calls += 1
        multiplier = second / G[0, 0]
        gamma = float(np.exp(np.log(second) - shift - np.log(G[0, 0])))
        raw = multiplier * G
        jac = multiplier * (D - G[None, :, :] * D[:, 0, 0, None, None] / G[0, 0])
        value = (raw, jac, gamma, -D[:, 0, 0] / G[0, 0])
        cache.update(x=np.array(x), value=value)
        return value

    def retained(x):
        raw, jac, _, _ = calculate(x)
        return np.array([(raw[i, j] - target[i, j]) / scale[i, j]
                         for i, j in retained_pairs]), np.array([jac[:, i, j] / scale[i, j] for i, j in retained_pairs])

    baseline = root(lambda x: retained(x), parameters, jac=True, tol=1e-10, options={"factor": 0.25})
    if max(abs(retained(baseline.x)[0])) > 1e-7:
        lower = np.full(9, -np.inf)
        lower[[1, 5, 8]] = 1e-10
        baseline = least_squares(
            lambda x: retained(x)[0], parameters, jac=lambda x: retained(x)[1], bounds=(lower, np.full(9, np.inf)),
            x_scale=np.maximum(abs(parameters), 0.1), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100
        )
    baseline_series_fallback = False
    if max(abs(retained(baseline.x)[0])) > 1e-7 or calculate(baseline.x)[2] <= 1 / (1 - zero_atom):
        # Same retained-covariance equations, independently integrated with a Legendre series. This only initializes the
        # identical dense root.
        from .series_fallback import solve as retained_series

        seed = retained_series(joint, s, mu, covariance, visible, tail, tail_variance, zero_atom, order=8)
        baseline = root(lambda x: retained(x), seed, jac=True, tol=1e-10, options={"factor": 0.25})
        baseline_series_fallback = True
    base = np.asarray(baseline.x).copy()
    for lo, hi, diagonal in [(0, 4, 1), (4, 7, 5), (7, 9, 8)]:
        if base[diagonal] < 0:
            base[lo:hi] *= -1
    baseline_error = float(max(abs(retained(base)[0])))
    assert baseline_error < 1e-7 and calculate(base)[2] > 1 / (1 - zero_atom), (
        baseline_error, calculate(base)[2], zero_atom
    )

    def fg(x):
        raw, jac, _, _ = calculate(x)
        residual = factors * np.array([(raw[i, j] - target[i, j]) / scale[i, j] for i, j in all_pairs])
        J = factors[:, None] * np.array([jac[:, i, j] / scale[i, j] for i, j in all_pairs])
        return 0.5 * float(residual @ residual), J.T @ residual

    before = fg(base)[0]
    constraint = dict(type="ineq", fun=lambda x: np.log(calculate(x)[2] / minimum_gamma), jac=lambda x: calculate(x)[3])
    answer = minimize(
        fg, base if initial is None else np.asarray(initial), method="SLSQP", jac=True,
        bounds=[(1e-10, None) if i in [1, 5, 8] else (None, None) for i in range(9)], constraints=[constraint],
        options=dict(maxiter=maxiter, ftol=1e-13)
    )
    loss, _ = fg(answer.x)
    raw, _, gamma, _ = calculate(answer.x)
    fields = np.zeros((3, 2, 5))
    at = 0
    for k in range(3):
        for j in range(4):
            if j and j <= k:
                continue
            fields[k] += answer.x[at] * polys[j]
            at += 1
    fields[:, 0, 0] -= means[1] * fields[:, 1, 0]
    positive_mean = 1 / (1 - zero_atom)
    positive_variance = gamma / (1 - zero_atom) - positive_mean**2
    total = visible + tail
    represented = (raw - np.diag([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])) * total**2
    return dict(
        converged=bool(answer.success), positive_amplitude=bool(positive_variance > 0), loss=float(loss),
        baseline_loss=float(before), no_worse_covariance_loss=bool(loss <= before + 1e-8
                                                                   ), coefficients=answer.x.tolist(),
        field_coefficients=fields.tolist(), source_mean=float(total), zero_atom=float(zero_atom),
        residual_amplitude_variance=float(gamma - 1), residual_Gamma_shape=float(positive_mean**2 / positive_variance),
        residual_Gamma_scale=float(positive_variance / positive_mean
                                   ), physical_centered_covariance=(target * total**2).tolist(),
        represented_centered_covariance=represented.tolist(), calls=calls, iterations=int(answer.nit),
        solver_message=str(answer.message), quadrature=audit, baseline_covariance_error=baseline_error,
        baseline_coefficients=base.tolist(), baseline_series_fallback=baseline_series_fallback, approximation=
        "Physical full covariance projection in the existing three-field family; mean and brightness variance exact, remaining covariance approximate."
    )
