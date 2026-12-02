"""Bounded pose/range search coupled to a cheaper clock/curvature search.

The state is [vertex(3), tangent direction(2), full range, time, bends]. Moving its first six coordinates rebuilds
optical geometry. Moving only time and bends can reuse that geometry. A block-triangular Schur transform keeps those
cheap moves exactly fixed in physical pose and range.

The positive Fisher matrix sets search directions and scales. It is neither the likelihood Hessian nor a reported
covariance. Every accepted state must improve the complete physical posterior supplied by ``evaluate_posterior``.
"""

import numpy as np

def inverse_root(matrix):
    """Eigenvector whitening with the supplied positive eigenvalue floor."""
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    values = np.maximum(values, max(0.01, float(np.max(values)) * 1e-5))
    return vectors / np.sqrt(values)[None, :], (vectors / values[None, :]) @ vectors.T

def search_transform(metric, scales):
    """Whiten nuisance motion, then whiten its profiled global complement."""
    nuisance, geometry = np.arange(6, len(scales)), np.arange(6)
    root, inverse = inverse_root(metric[np.ix_(nuisance, nuisance)])
    conditional = -inverse @ metric[np.ix_(nuisance, geometry)]
    global_root, _ = inverse_root(metric[np.ix_(geometry, geometry)] + metric[np.ix_(geometry, nuisance)] @ conditional)
    transform = np.zeros_like(metric)
    transform[np.ix_(geometry, geometry)] = global_root
    transform[np.ix_(nuisance, geometry)] = conditional @ global_root
    transform[np.ix_(nuisance, nuisance)] = root
    transform *= scales[:, None]
    return transform

def refreshed_search(
    state, evaluate_posterior, scales, metric, current, trace, nuisance_gradient, refresh_metric, *, pose_budget=30
):
    """One 30-call pose search followed by four clock/bend gradient steps."""
    from licketyfit._vendor import nlopt

    nuisance, geometry = np.arange(6, len(state)), np.arange(6)
    transform = search_transform(metric, scales)
    origin = state.copy()
    best_coordinates, best_state = np.zeros(len(state)), state.copy()
    best, count, block_start = float(current), 0, float(current)
    phases, gradient_records = [], []

    def record_progress():
        nonlocal block_start
        trace.append(
            dict(
                iteration=len(trace), nll=best, improvement=block_start - best, accepted=best < block_start,
                objective_evaluations=count, optimizer="BOBYQA pose/range and gradient clock/curvature"
            )
        )
        block_start = best

    def evaluate(coordinates):
        nonlocal best, best_coordinates, best_state, count
        trial = origin + transform @ coordinates
        count += 1
        value = evaluate_posterior(trial)
        if np.isfinite(value) and value < best:
            best, best_state, best_coordinates = (float(value), trial.copy(), coordinates.copy())
        if count % 15 == 0:
            record_progress()
        # BOBYQA requires finite values even outside the physical domain. This numerical rejection score can never
        # become the best fit.
        return (value if np.isfinite(value) and value < 1e29 else 1e12 + float(coordinates @ coordinates))

    for cycle in range(1):
        fixed, before, start_count = best_coordinates.copy(), best, count
        optimizer = nlopt.opt(nlopt.LN_BOBYQA, 6)

        def objective(values, unused_gradient):
            coordinates = fixed.copy()
            coordinates[geometry] = values
            return evaluate(coordinates)

        budget = pose_budget
        optimizer.set_initial_step(np.full(6, 2.0))
        optimizer.set_xtol_abs(np.full(6, 0.01))
        optimizer.set_ftol_abs(1e-5)
        optimizer.set_maxeval(budget)
        optimizer.set_min_objective(objective)
        try:
            optimizer.optimize(best_coordinates[geometry])
        except nlopt.RoundoffLimited:
            pass
        phases.append(
            dict(
                cycle=cycle, block="pose_range", evaluations=count - start_count, improvement=before - best,
                status=int(optimizer.last_optimize_result()), budget=budget
            )
        )

        before, start_count = best, count
        inverse = np.eye(len(nuisance))
        previous_values, previous_gradient = None, None
        pose, accepted_steps = best_state[:6].copy(), 0
        for iteration in range(4):
            values = best_coordinates[nuisance].copy()
            physical_gradient, info = nuisance_gradient(best_state)
            gradient = transform[np.ix_(nuisance, nuisance)].T @ physical_gradient
            gradient_records.append(
                dict(cycle=cycle, iteration=iteration, **info, gradient_max=float(np.max(abs(gradient))))
            )
            if previous_values is not None:
                displacement = values - previous_values
                change = gradient - previous_gradient
                curvature = float(displacement @ change)
                if curvature > 1e-8 * max(float(np.linalg.norm(displacement) * np.linalg.norm(change)), 1.0):
                    reciprocal = 1 / curvature
                    update = np.eye(len(nuisance)) - reciprocal * np.outer(displacement, change)
                    inverse = update @ inverse @ update.T + reciprocal * np.outer(displacement, displacement)
                    inverse = 0.5 * (inverse + inverse.T)
                else:
                    inverse = np.eye(len(nuisance))
            direction = -inverse @ gradient
            norm = float(np.linalg.norm(direction))
            if not np.isfinite(norm) or norm == 0:
                break
            if norm > 2.0:
                direction *= 2 / norm
            if gradient @ direction >= 0:
                direction = -gradient / max(np.linalg.norm(gradient) / 2, 1.0)
            fixed, step_before = best_coordinates.copy(), best
            previous_values, previous_gradient = values, gradient
            slope = float(gradient @ direction)
            fractions = []

            def trial(fraction):
                coordinates = fixed.copy()
                coordinates[nuisance] = values + fraction * direction
                fractions.append(fraction)
                return evaluate(coordinates)

            full = trial(1.0)
            curvature = full - step_before - slope
            if np.isfinite(curvature) and curvature > 0.0:
                fraction = float(np.clip(-slope / (2 * curvature), 0.125, 1.0))
                if fraction < 0.999:
                    trial(fraction)
            if best >= step_before:
                for fraction in (0.5, 0.25, 0.125):
                    if all(abs(fraction - old) > 1e-6 for old in fractions):
                        trial(fraction)
                    if best < step_before:
                        break
            assert np.array_equal(best_state[:6], pose)
            if best < step_before:
                accepted_steps += 1
            else:
                break
        phases.append(
            dict(
                cycle=cycle, block="clock_curvature_gradient", evaluations=count - start_count,
                improvement=before - best, status="bounded_4_gradient_steps", gradient_budget=4,
                accepted_steps=accepted_steps
            )
        )
    if not trace or trace[-1]["objective_evaluations"] != count:
        record_progress()
    trace[-1].update(
        phases=phases,
        budget_exhausted=any(phase.get("status") == 5 for phase in phases
                             if phase["block"] == "pose_range"), nuisance_gradient_records=gradient_records,
        expensive_global_scalar_budget=pose_budget, maximum_nuisance_scalar_line_trials=20
    )
    assert count <= pose_budget + 20, count
    return best_state, best
