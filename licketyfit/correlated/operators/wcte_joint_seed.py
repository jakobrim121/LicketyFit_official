"""Refine a point-timing proposal directly with the joint seed likelihood."""

from contextlib import contextmanager
from dataclasses import replace
import time
from unittest.mock import patch
import numpy as np
from licketyfit._vendor import nlopt
from licketyfit.seeding.block_search import BlockResult

def refine(search, charge, times, values, chart, budget):
    names = ("x0", "y0", "z0", "dir_u", "dir_v", "length", "t0")
    origin = np.array([values[name] for name in names])
    transform = np.diag([150.0, 100.0, 100.0, 0.05, 0.05, 150.0, 0.2])
    transform[:3, :3] = np.column_stack((150.0 * chart.anchor, 100.0 * chart.e1, 100.0 * chart.e2))
    objective = search.objective(chart, charge_only=False)
    before = float(objective(values))
    best = dict(value=before, values=dict(values))
    cpu = time.perf_counter()
    objective.clear_caches()
    objective.frozen_molecular = {}

    def scalar(coordinates, unused_gradient):
        trial = dict(zip(names, origin + transform @ coordinates))
        value = float(objective(trial))
        if np.isfinite(value) and value < best["value"]:
            best.update(value=value, values=trial)
        return value if np.isfinite(value) else 1e12 + float(coordinates @ coordinates)

    optimizer = nlopt.opt(nlopt.LN_BOBYQA, 7)
    optimizer.set_initial_step(np.ones(7))
    optimizer.set_xtol_abs(np.full(7, 0.002))
    optimizer.set_ftol_abs(0.001)
    optimizer.set_maxeval(int(budget))
    optimizer.set_min_objective(scalar)
    try:
        optimizer.optimize(np.zeros(7))
    except nlopt.RoundoffLimited:
        pass
    finally:
        objective.frozen_molecular = None
        objective.clear_caches()
    endpoint = float(objective(best["values"]))
    if not np.isfinite(endpoint) or endpoint >= before:
        endpoint, best["values"] = before, dict(values)
    result = BlockResult(
        best["values"], endpoint, {}, objective.evaluations,
        [dict(optimizer="joint BOBYQA seed", budget=int(budget), status=int(optimizer.last_optimize_result()))], chart,
        time.perf_counter() - cpu, objective.invalid_evaluations, 0
    )
    charge_objective = search.objective(chart, charge_only=True)
    charge_value = float(charge_objective(result.values))
    return replace(result, fval=charge_value, nfcn=charge_objective.evaluations), result

@contextmanager
def installed():
    """Scope the seed experiment to WCTE muons in the current worker."""
    from licketyfit.seeding import analytic

    original = analytic.refine_charge_seed

    def bounded(search, charge, times, values, chart, **kwargs):
        if search.profile.name == "WCTE" and search.optics.material.particle == "muon":
            return refine(search, charge, times, values, chart, 60)
        return original(search, charge, times, values, chart, **kwargs)

    with patch.object(analytic, "refine_charge_seed", bounded):
        yield
