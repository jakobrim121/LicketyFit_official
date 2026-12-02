"""Small deterministic searches in coordinates aligned with a straight track.

The seed search alternates three coupled pairs: longitudinal position/range, then transverse position/direction in each
tangent plane. Event time is a one-dimensional block. Each block samples the likelihood, proposes a local quadratic
minimum, and keeps only an actually evaluated improvement.

This is navigation, not an uncertainty calculation. The reported curvature errors only describe the optimizer's last
local stencil.
"""

from dataclasses import dataclass
import math
import time
import numpy as np
from ..trajectory.direction import reanchor_values

@dataclass(frozen=True)
class StepSizes:
    longitudinal_mm: float = 60.0
    transverse_mm: float = 60.0
    direction_tangent: float = 0.035
    length_mm: float = 100.0
    t0_ns: float = 0.10

    def for_dimension(self, name):
        return {
            "longitudinal": self.longitudinal_mm,
            "transverse_1": self.transverse_mm,
            "transverse_2": self.transverse_mm,
            "dir_u": self.direction_tangent,
            "dir_v": self.direction_tangent,
            "length": self.length_mm,
            "t0": self.t0_ns
        }[name]

MINIMUM_STEPS = StepSizes(0.5, 0.5, 2e-4, 1.0, 1e-3)

@dataclass
class BlockResult:
    values: dict
    fval: float
    errors: dict
    nfcn: int
    history: list
    chart: object
    wall_s: float
    invalid_evaluations: int
    quadratic_skips: int

    def reanchored(self):
        return reanchor_values(self.values, self.chart)

def vertex_basis(chart, fixed):
    """Orthonormal track axes projected into the unfixed Cartesian subspace."""
    free = np.array([name not in fixed for name in ("x0", "y0", "z0")], dtype=float)
    basis = {}
    for name, axis in zip(("longitudinal", "transverse_1", "transverse_2"), (chart.anchor, chart.e1, chart.e2)):
        vector = np.asarray(axis, dtype=float) * free
        for previous in basis.values():
            vector = vector - float(np.dot(vector, previous)) * previous
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            basis[name] = np.ascontiguousarray(vector / norm)
    return basis

def active_blocks(basis, fixed, charge_only):
    pairs = [("longitudinal", "length"), ("transverse_1", "dir_u"), ("transverse_2", "dir_v")]
    blocks = []
    for pair in pairs:
        dimensions = tuple(
            name for name in pair if (name in basis or name in ("length", "dir_u", "dir_v")) and name not in fixed
            and not (name.startswith("dir_") and "direction" in fixed)
        )
        if dimensions:
            blocks.append(dimensions)
    if not charge_only and "t0" not in fixed:
        blocks.append(("t0", ))
    return blocks

def apply_updates(values, changes, basis, detector, fixed, length_limits, project):
    trial = {name: float(value) for name, value in values.items()}
    vertex = np.array([trial[name] for name in ("x0", "y0", "z0")])
    displacement = np.zeros(3)
    for name in ("longitudinal", "transverse_1", "transverse_2"):
        if name in changes and name in basis:
            displacement += float(changes[name]) * basis[name]
    if np.any(displacement):
        vertex = (detector.project_step(vertex, displacement) if project else vertex + displacement)
    for index, name in enumerate(("x0", "y0", "z0")):
        trial[name] = float(fixed.get(name, vertex[index]))
    for name in ("dir_u", "dir_v", "t0"):
        if name in changes:
            trial[name] = float(trial.get(name, 0.0) + float(changes[name]))
    if "direction" in fixed:
        trial["dir_u"] = trial["dir_v"] = 0.0
    if "length" in changes:
        trial["length"] = float(np.clip(trial["length"] + float(changes["length"]), *length_limits))
    if "length" in fixed:
        trial["length"] = float(fixed["length"])
    return trial

def quadratic_pair(samples, value, h1, h2, full_cross):
    """Return a bounded Newton proposal and local covariance, or no proposal.

    A positive eigenvalue floor makes an indefinite sampled Hessian usable for navigation. The resulting point must
    still beat the exact sampled NLL. Arithmetic order is retained from the supplied fitter.
    """
    if not all(math.isfinite(sample[0]) for sample in samples.values()):
        return None
    fm1, fp1 = samples[-1, 0][0], samples[1, 0][0]
    fm2, fp2 = samples[0, -1][0], samples[0, 1][0]
    gradient = np.array([(fp1 - fm1) / (2.0 * h1), (fp2 - fm2) / (2.0 * h2)])
    h11 = (fp1 - 2.0 * value + fm1) / (h1 * h1)
    h22 = (fp2 - 2.0 * value + fm2) / (h2 * h2)
    if full_cross:
        cross = (samples[1, 1][0] - samples[1, -1][0] - samples[-1, 1][0] + samples[-1, -1][0]) / (4.0 * h1 * h2)
    else:
        cross = (0.5 * (samples[1, 1][0] + samples[-1, -1][0]) - value - 0.5 *
                 (h11 * h1 * h1 + h22 * h2 * h2)) / (h1 * h2)
    hessian = np.array([[h11, cross], [cross, h22]])
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
        return None
    scale = np.diag([h1, h2])
    scaled_hessian, scaled_gradient = scale @ hessian @ scale, scale @ gradient
    if not np.all(np.isfinite(scaled_hessian)) or not np.all(np.isfinite(scaled_gradient)):
        return None
    try:
        eigenvalue, eigenvector = np.linalg.eigh(0.5 * (scaled_hessian + scaled_hessian.T))
        if not np.all(np.isfinite(eigenvalue)) or not np.all(np.isfinite(eigenvector)):
            return None
        regularized = np.maximum(eigenvalue, max(1e-3, 0.05 * float(np.max(np.abs(eigenvalue)))))
        scaled_delta = -eigenvector @ ((eigenvector.T @ scaled_gradient) / regularized)
        delta = np.clip(scale @ scaled_delta, [-2.0 * h1, -2.0 * h2], [2.0 * h1, 2.0 * h2])
        covariance = (scale @ eigenvector @ np.diag(1.0 / regularized) @ eigenvector.T @ scale)
        return delta, covariance
    except np.linalg.LinAlgError:
        return None

def optimize_blocks(
    objective, start_values, *, fixed_params=None, sweeps=3, initial_steps=StepSizes(), min_steps=MINIMUM_STEPS,
    length_limits=(0.0, 3000.0), min_improvement=1e-3, full_cross_sweeps=1, project_vertex_steps=False
):
    """Run deterministic block sweeps in the seed's current direction chart.

    ``start_values`` uses Cartesian vertex, tangent direction, range and time coordinates. Each block tests axis points
    and diagonal points, optionally tries a quadratic proposal, and keeps the best evaluated state. Shrinking steps and
    finite budgets are search rules, not likelihood approximations.
    """
    begin = time.perf_counter()
    fixed = ({} if fixed_params is None else {name: float(value) for name, value in fixed_params.items()})
    values = {name: float(value) for name, value in start_values.items()}
    for name in ("dir_u", "dir_v", "t0"):
        values.setdefault(name, 0.0)
    values.update({name: value for name, value in fixed.items() if name in values})
    if not objective.detector.contains([values["x0"], values["y0"], values["z0"]]):
        raise ValueError("Seed-search start vertex is outside active water")
    basis = vertex_basis(objective.chart, fixed)
    blocks = active_blocks(basis, fixed, objective.objective_mode == "charge_only")
    steps = {name: initial_steps.for_dimension(name) for pair in blocks for name in pair}
    initial_calls, initial_invalid = (objective.evaluations, objective.invalid_evaluations)
    score = float(objective(values))
    if not math.isfinite(score):
        raise ValueError("Seed-search start has a nonfinite likelihood")
    cache, history = {}, []
    errors = {name: math.nan for name in ("x0", "y0", "z0", "dir_u", "dir_v", "length", "t0")}
    skips = 0
    key_names = ("x0", "y0", "z0", "dir_u", "dir_v", "length", "t0")

    def trial_state(current, changes):
        trial = apply_updates(current, changes, basis, objective.detector, fixed, length_limits, project_vertex_steps)
        return trial, tuple(round(float(trial.get(name, 0.0)), 12) for name in key_names)

    def evaluate(current, changes):
        trial, key = trial_state(current, changes)
        if key not in cache:
            cache[key] = float(objective(trial)), trial
        return cache[key]

    def time_pair(current, h):
        rows = [trial_state(current, {"t0": delta}) for delta in (-h, h)]
        missing = [(trial, key) for trial, key in rows if key not in cache]
        if missing:
            scores = objective.evaluate_t0_many(current, [trial["t0"] for trial, _ in missing])
            for (trial, key), value in zip(missing, scores, strict=True):
                cache[key] = float(value), trial
        return [cache[key] for _, key in rows]

    def movement(name, old, new):
        if name not in basis:
            return abs(new[name] - old[name])
        displacement = np.array([new[axis] - old[axis] for axis in ("x0", "y0", "z0")])
        return abs(float(np.dot(displacement, basis[name])))

    for sweep in range(max(1, int(sweeps))):
        sweep_start = score
        for dimensions in blocks:
            if len(dimensions) == 1:
                name = dimensions[0]
                h = float(steps[name])
                signed = (
                    time_pair(values, h)
                    if name == "t0" else [evaluate(values, {name: sign * h}) for sign in (-1.0, 1.0)]
                )
                candidates = [(score, dict(values), 0.0)]
                candidates += [(value, trial, sign * h) for sign, (value, trial) in zip((-1.0, 1.0), signed)]
                fm, fp = candidates[1][0], candidates[2][0]
                if math.isfinite(fm) and math.isfinite(fp):
                    curvature = fm - 2.0 * score + fp
                    if math.isfinite(curvature) and curvature > 1e-10:
                        delta = float(np.clip(0.5 * h * (fm - fp) / curvature, -2.0 * h, 2.0 * h))
                        value, trial = evaluate(values, {name: delta})
                        candidates.append((value, trial, delta))
                        errors[name] = float(h / math.sqrt(max(curvature, 1e-30)))
                best = min((row for row in candidates if math.isfinite(row[0])), key=lambda row: row[0])
                factor = 0.5
                if best[0] < score - 1e-10:
                    score, values = float(best[0]), dict(best[1])
                    factor = 1.20 if abs(float(best[2])) > 0.7 * h else 0.70
                steps[name] = max(min_steps.for_dimension(name), h * factor)
                continue
            first, second = dimensions
            h1, h2 = float(steps[first]), float(steps[second])
            points = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)]
            full_cross = sweep < int(full_cross_sweeps)
            if full_cross:
                points.extend([(-1, 1), (1, -1)])
            samples = {pair: evaluate(values, {first: pair[0] * h1, second: pair[1] * h2}) for pair in points}
            candidates = [(score, dict(values)), *samples.values()]
            proposal = quadratic_pair(samples, score, h1, h2, full_cross)
            if proposal is None:
                skips += 1
            else:
                delta, covariance = proposal
                candidates.append(evaluate(values, {first: float(delta[0]), second: float(delta[1])}))
                errors[first] = float(math.sqrt(max(covariance[0, 0], 0.0)))
                errors[second] = float(math.sqrt(max(covariance[1, 1], 0.0)))
            best = min((row for row in candidates if math.isfinite(row[0])), key=lambda row: row[0])
            old = dict(values)
            improved = best[0] < score - 1e-10
            if improved:
                score, values = float(best[0]), dict(best[1])
            for name, h in ((first, h1), (second, h2)):
                factor = ((1.20 if movement(name, old, values) > 0.7 * h else 0.70) if improved else 0.5)
                steps[name] = max(min_steps.for_dimension(name), h * factor)
        history.append(
            dict(
                sweep=sweep, sweep_start_fval=sweep_start, sweep_gain=sweep_start - score, fval=score,
                nfcn=objective.evaluations - initial_calls,
                invalid_evaluations=objective.invalid_evaluations - initial_invalid, values=dict(values),
                steps=dict(steps)
            )
        )
        if sweep >= 1 and sweep_start - score < min_improvement:
            break

    # Convert local diagnostic curvatures into Cartesian summaries.
    finite_modes = [name for name in basis if np.isfinite(errors.get(name, math.nan))]
    if finite_modes:
        matrix = np.column_stack([basis[name] for name in finite_modes])
        covariance = (matrix @ np.diag([errors[name]**2 for name in finite_modes]) @ matrix.T)
        for index, name in enumerate(("x0", "y0", "z0")):
            errors[name] = float(math.sqrt(max(covariance[index, index], 0.0)))
    local = np.array([errors["dir_u"], errors["dir_v"]])
    if np.all(np.isfinite(local)):
        jacobian = objective.chart.direction_jacobian(values["dir_u"], values["dir_v"])
        covariance = jacobian @ np.diag(local**2) @ jacobian.T
        for index, name in enumerate(("cx", "cy", "cz")):
            errors[name] = float(math.sqrt(max(covariance[index, index], 0.0)))
    return BlockResult(
        values, score, errors, objective.evaluations - initial_calls, history, objective.chart,
        time.perf_counter() - begin, objective.invalid_evaluations - initial_invalid, skips
    )
