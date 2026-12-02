"""Local optimization of cosmic poses in physical track coordinates."""

import numpy as np

def refine(initial, evaluate, axes, scales, budget, *, optimizer, position=None, tolerance=0.04):
    """Keep the best feasible trial when the bounded search runs out of steps."""
    from licketyfit._vendor import nlopt

    start, best = initial.state, initial
    width = 0 if position is None else position[0].shape[1]
    dimension = width + len(axes)

    def score(offset, unused_gradient):
        nonlocal best
        optimizer["objective_evaluations"] += 1
        trial = start.copy()
        if position is not None:
            basis, step_mm = position
            trial[:3] += step_mm * (basis @ offset[:width])
        trial[axes] += scales * offset[width:]
        candidate = evaluate(trial)
        if candidate is None:
            return 1e30
        if candidate.score < best.score:
            best = candidate
        return candidate.score

    search = nlopt.opt(nlopt.LN_BOBYQA, dimension)
    search.set_initial_step(np.ones(dimension))
    search.set_xtol_abs(np.full(dimension, tolerance))
    search.set_maxeval(budget)
    search.set_min_objective(score)
    try:
        search.optimize(np.zeros(dimension))
    except nlopt.RoundoffLimited:
        pass
    return best

def profile_bends(initial, evaluate, fixed, optimizer):
    """Profile the native coherent path, full range and clock at the selected line."""
    start = initial.state
    if len(start) == 7:
        return initial
    axes = np.array([i for i in range(5, len(start)) if i not in fixed], dtype=int)
    steps = np.r_[max(60.0, 0.04 * start[5]), 0.30, np.full(len(start) - 7, 0.28)]
    return refine(initial, evaluate, axes, steps[axes - 5], max(70, 10 * len(axes)), optimizer=optimizer)
