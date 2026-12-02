"""Couple visible and subthreshold electron fields with their second moments.

V and T are log second moments of visible and tail light. A common Gamma amplitude contributes g=V*T/(V+T); the fourth
normal field has loadings a=-V/sqrt(V+T), b=T/sqrt(V+T). Thus g+a²=V, g+b²=T and g+a*b=0. The visible/tail covariance
vanishes while both variances are preserved. Higher-order independence and separate zero atoms remain approximations.
"""

import numpy as np
from . import covariance_projection as visible_core
from .kernel import scaled_kernel

def visible_solution(J, s, mu, C, visible, zero_atom, kernel=scaled_kernel):
    result = visible_core.solve(J, s, mu, C, visible, zero_atom=zero_atom, kernel=kernel)
    levels = []
    for ns, na, order in [(24, 48, 8), (32, 64, 10), (40, 80, 12), (48, 96, 14), (56, 112, 16), (64, 128, 18)]:
        assert (result["converged"] and result["positive_amplitude"]
                and result["no_worse_covariance_loss"]), result["solver_message"]
        preparation = visible_core.prepared(J, s, mu, C, visible, 0.0, 0.0, ns, na, order)
        q, H, basis, target, *_ = preparation
        G, _, shift = kernel(result["coefficients"], q, H, basis, False)
        R = ((1 + result["residual_amplitude_variance"]) * np.exp(shift) * G -
             np.diag(np.r_[1.0, np.zeros(5)])) * visible**2
        scale = np.sqrt(np.outer(target.diagonal(), target.diagonal())) * visible**2
        error = float(np.max(abs(R - result["represented_centered_covariance"]) / scale))
        levels.append(dict(ns=ns, na=na, scaled_covariance_change=error))
        if error < 1e-8:
            break
        if ns == 64:
            raise ValueError(("Visible projected source quadrature did not converge", levels))
        result = visible_core.solve(
            J, s, mu, C, visible, zero_atom=zero_atom, ns=ns, na=na, moment_order=order, initial=result["coefficients"],
            baseline_initial=result["baseline_coefficients"], kernel=kernel, preparation=preparation
        )
    result.update(quadrature_refinements=levels, maximum_quadrature_error=error)
    return result

def verified_solve(J, s, mu, C, visible, tail, tail_variance=0.0, zero_atom=0.0, kernel=scaled_kernel):
    """Append a fourth field for subthreshold light and check its covariance.

    J is visible light mass on birth fraction s × angular cosine mu; C is the six-control raw covariance. visible and
    tail are their source yields. The shared Gamma amplitude and opposite field loadings cancel the visible–tail
    covariance while retaining each component's variance.
    """
    assert tail > 0 and tail_variance > 0
    core = visible_solution(J, s, mu, C, visible, zero_atom, kernel)
    V = float(np.log1p(core["residual_amplitude_variance"]))
    T = float(np.log1p(tail_variance / tail**2))
    assert V > 0 and T > 0
    root = np.sqrt(V + T)
    a = -V / root
    b = T / root
    g = V * T / (V + T)
    gamma = float(np.exp(g))
    algebra = max(abs(g + a * a - V), abs(g + b * b - T), abs(g + a * b))
    assert algebra < 1e-12 * max(1.0, V, T)
    positive_mean = 1 / (1 - zero_atom)
    positive_variance = gamma / (1 - zero_atom) - positive_mean**2
    if positive_variance <= 0:
        raise ValueError(("Shared Gamma incompatible with zero-atom probability", gamma, zero_atom))
    # Convert the visible three-field representation to the existing four-field triangular basis, so all optical routes
    # can share the same implementation.
    fraction = tail / (visible + tail)
    normalizer = max(fraction, 1 - fraction)
    B3 = np.zeros((3, 4))
    mapping3 = [(k, j) for k in range(3) for j in range(4) if j == 0 or j > k]
    for value, (k, j) in zip(core["coefficients"], mapping3):
        B3[k, j] = value
    B4 = np.zeros((4, 5))
    B4[:3, 1:4] = B3[:, 1:]
    B4[:3, 0] = (1 - fraction) * B3[:, 0]
    B4[:3, 4] = -normalizer * B3[:, 0]
    B4[3, 0] = (1 - fraction) * a + fraction * b
    B4[3, 4] = normalizer * (b - a)
    mapping4 = [(k, j) for k in range(4) for j in range(5) if j == 0 or j > k]
    coefficients = np.array([B4[k, j] for k, j in mapping4])
    fields = np.zeros((4, 2, 5))
    fields[:3] = core["field_coefficients"]
    fields[3, 0, 0] = a
    tail_fields = np.r_[np.zeros(3), b]
    # Transform the known visible covariance to raw moments, append an independent tail covariance, then express the
    # joint centered controls.
    total = visible + tail
    means = np.r_[J.sum(1) @ s / visible,
                  *[J.sum(0) @ np.polynomial.legendre.legval(mu,
                                                             np.eye(5)[ell]) / visible for ell in range(1, 5)]]
    uncenter = np.eye(6)
    uncenter[1:, 0] = means
    raw = np.zeros((7, 7))
    raw[:6, :6] = (uncenter @ np.asarray(core["represented_centered_covariance"]) @ uncenter.T)
    raw[6, 6] = tail_variance
    transform = np.eye(7)
    transform[0, 6] = 1.0
    transform[1:6, 0] = -means
    transform[6, 0] = -fraction
    transform[6, 6] = 1 - fraction
    represented = transform @ raw @ transform.T
    physical_raw = np.zeros((7, 7))
    physical_raw[:6, :6] = C
    physical_raw[6, 6] = tail_variance
    target = transform @ physical_raw @ transform.T
    scale = np.sqrt(np.outer(target.diagonal(), target.diagonal()))
    pairs = [(i, j) for i in range(7) for j in range(i, 7) if i or j]
    loss = 0.5 * sum((1 if i == j else 2) * ((represented[i, j] - target[i, j]) / scale[i, j])**2 for i, j in pairs)
    return dict(
        converged=True, positive_amplitude=True, coefficients=coefficients.tolist(), field_coefficients=fields.tolist(),
        tail_field_values=tail_fields.tolist(), source_mean=float(total), zero_atom=float(zero_atom),
        residual_amplitude_variance=float(gamma - 1), residual_Gamma_shape=float(positive_mean**2 / positive_variance),
        residual_Gamma_scale=float(positive_variance / positive_mean), loss=float(loss),
        baseline_loss=core["baseline_loss"], visible_projection_loss=core["loss"],
        visible_baseline_projection_loss=core["baseline_loss"], physical_centered_covariance=target.tolist(),
        represented_centered_covariance=represented.tolist(), represented_raw_covariance=raw.tolist(),
        tail_constraint_error=float(algebra), maximum_closure_error=core["maximum_quadrature_error"],
        maximum_quadrature_error=core["maximum_quadrature_error"],
        quadrature_refinements=core["quadrature_refinements"], series_order=0, visible_core=core,
        analytic_coupling=dict(V=V, T=T, g=g, visible_loading=float(a), tail_loading=float(b)), approximation=
        "Projected visible covariance, exact visible/total/tail variance and all visible-tail covariances. Higher-order tail independence and separate zero atoms remain approximate."
    )
