"""Differentiate the physical covariance optimum with its local KKT system.

The scored source law is unchanged. Neighboring physical distributions and quadratures are evaluated, but their
nonlinear optimizations are replaced by implicit differentiation at the exactly solved center. No event data or truth
enters these equations. Qualification is required before activation.
"""

import time
import numpy as np
from licketyfit.physics.secondary_electrons.local_response import LocalResponse, pack, SCALES
from licketyfit.physics.energy_loss.energy_fluctuations import law, conditional_view, light_moments
from licketyfit.physics.secondary_electrons.conditional_moments import moments
from licketyfit.physics.secondary_electrons.covariance_projection import prepared

def source_inputs(statistics, radius, loss):
    distribution = law(float(radius))
    stable, location = conditional_view(distribution, float(loss))
    mean, covariance = moments(stable, location, statistics.polar.marks, statistics.family)
    fraction, mass, density = statistics.polar.covariance_fields(float(radius), float(loss))
    joint = mass[:, None] * density
    joint *= mean[0] / joint.sum()
    diagnostics = distribution["diagnostics"]
    return dict(
        J=joint, s=fraction, mu=statistics.polar.cosine, C=covariance, visible=float(mean[0]),
        tail=diagnostics["tail_mean_source"], tail_variance=diagnostics["tail_variance_source"],
        zero=light_moments(distribution, float(loss))[2]
    )

class Equations:
    def __init__(self, physical, quadrature, kernel):
        self.physical = physical
        self.kernel = kernel
        p = physical
        self.preparation = prepared(
            p["J"], p["s"], p["mu"], p["C"], p["visible"], 0.0, 0.0, quadrature["ns"], quadrature["na"],
            quadrature["moment_order"]
        )
        self.q, self.H, self.basis, self.target, self.audit, self.polys, self.means = (self.preparation)
        self.pairs = [(i, j) for i in range(6) for j in range(i, 6) if i or j]
        self.factors = np.array([1.0 if i == j else np.sqrt(2.0) for i, j in self.pairs])
        self.scale = np.sqrt(np.outer(self.target.diagonal(), self.target.diagonal()))
        self.cache = {}

    def calculate(self, x):
        if "x" in self.cache and np.array_equal(x, self.cache["x"]):
            return self.cache["value"]
        G, D, shift = self.kernel(x, self.q, self.H, self.basis)
        second = 1 + self.target[0, 0]
        multiplier = second / G[0, 0]
        gamma = float(np.exp(np.log(second) - shift - np.log(G[0, 0])))
        raw = multiplier * G
        jac = multiplier * (D - G[None] * D[:, 0, 0, None, None] / G[0, 0])
        residual = self.factors * np.array([(raw[i, j] - self.target[i, j]) / self.scale[i, j] for i, j in self.pairs])
        J = self.factors[:, None] * np.array([jac[:, i, j] / self.scale[i, j] for i, j in self.pairs])
        gradient = J.T @ residual
        c = np.log(gamma / ((1 + 1e-6) / (1 - self.physical["zero"])))
        gc = -D[:, 0, 0] / G[0, 0]
        value = (gradient, float(c), gc, gamma)
        self.cache = dict(x=np.array(x), value=value)
        return value

    def output(self, x):
        gamma = self.calculate(x)[3]
        p = self.physical
        fields = np.zeros((4, 2, 5))
        at = 0
        for k in range(3):
            for j in range(4):
                if j and j <= k:
                    continue
                fields[k] += x[at] * self.polys[j]
                at += 1
        fields[:3, 0, 0] -= self.means[1] * fields[:3, 1, 0]
        V = np.log(gamma)
        T = np.log1p(p["tail_variance"] / p["tail"]**2)
        root = np.sqrt(V + T)
        fields[3, 0, 0] = -V / root
        tail = np.r_[np.zeros(3), T / root]
        residual = np.exp(V * T / (V + T)) - 1
        assert V > 0 and T > 0 and residual > 0
        return np.r_[fields.ravel(), tail, residual]

def derivative(statistics, x, center, hessian_step=1e-4, axes=(0, 1)):
    core = center["visible_core"]
    coefficient = np.asarray(core["coefficients"])
    quad = core["quadrature"]
    eq = Equations(source_inputs(statistics, *x), quad, statistics.kernel)
    parity = float(max(abs(eq.output(coefficient) - pack(center))))
    if parity > 1e-10:
        raise ValueError(("Implicit center reconstruction mismatch", parity))
    gradient, constraint, gc, _ = eq.calculate(coefficient)
    active = constraint < 1e-6
    multiplier = max(0.0, float(gradient @ gc / (gc @ gc))) if active else 0.0
    if np.min(coefficient[[1, 5, 8]]) < 1e-8:
        raise ValueError("Coefficient bound requires an extended active set")
    H = np.empty((9, 9))
    for j in range(9):
        h = hessian_step * max(1.0, abs(coefficient[j]))
        plus = coefficient.copy()
        minus = coefficient.copy()
        plus[j] += h
        minus[j] -= h
        gp, _, cp, _ = eq.calculate(plus)
        gm, _, cm, _ = eq.calculate(minus)
        H[:, j] = (gp - multiplier * cp - gm + multiplier * cm) / (2 * h)
    symmetry = float(np.linalg.norm(H - H.T) / max(1e-30, np.linalg.norm(H)))
    if symmetry > 1e-4:
        raise ValueError(("Unresolved covariance Hessian", symmetry))
    H = (H + H.T) / 2
    matrix = (np.block([[H, -gc[:, None]], [gc[None, :], np.zeros((1, 1))]]) if active else H)
    condition = float(np.linalg.cond(matrix))
    if condition > 1e12:
        raise ValueError(("Ill-conditioned covariance derivative", condition))
    jacobian = np.zeros((45, 2))
    for axis in axes:
        step = [0.001, 1e-5][axis]
        plus = x.copy()
        minus = x.copy()
        plus[axis] += step
        minus[axis] -= step
        ep = Equations(source_inputs(statistics, *plus), quad, statistics.kernel)
        em = Equations(source_inputs(statistics, *minus), quad, statistics.kernel)
        gp, cp, gcp, _ = ep.calculate(coefficient)
        gm, cm, gcm, _ = em.calculate(coefficient)
        scale = step / SCALES[axis]
        rhs = -(gp - multiplier * gcp - gm + multiplier * gcm) / (2 * scale)
        if active:
            rhs = np.r_[rhs, -(cp - cm) / (2 * scale)]
        tangent = np.linalg.solve(matrix, rhs)[:9]
        jacobian[:, axis] = (ep.output(coefficient + scale * tangent) -
                             em.output(coefficient - scale * tangent)) / (2 * scale)
    return jacobian, dict(
        center_parity=parity, active_gamma_constraint=active, KKT_multiplier=multiplier,
        KKT_stationarity=float(np.linalg.norm(gradient - multiplier * gc)), Hessian_symmetry_error=symmetry,
        condition=condition, quadrature=quad, scored_source_law_changed=False
    )

class ImplicitLocalResponse(LocalResponse):
    def update(self, range_mm, loss):
        x = np.array([range_mm, loss], float)
        if self.calls and np.array_equal(x, self.x):
            return
        started = time.process_time()
        center = self.statistics.parameters(*x)
        value = pack(center)
        try:
            jacobian, detail = derivative(self.statistics, x, center)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            jacobian = np.empty((len(value), 2))
            for axis, step in enumerate([0.001, 1e-5]):
                plus = x.copy()
                minus = x.copy()
                plus[axis] += step
                minus[axis] -= step
                jacobian[:,
                         axis] = (pack(self.statistics.parameters(*plus)) -
                                  pack(self.statistics.parameters(*minus))) / (2 * step / SCALES[axis])
            detail = dict(fallback="exact central source solves", reason=str(error))
        self.x, self.center, self.value, self.jacobian = x, center, value, jacobian
        self.calls += 1
        self.implicit_detail = detail
        self.source_slope_CPU_s = (getattr(self, "source_slope_CPU_s", 0.0) + time.process_time() - started)
