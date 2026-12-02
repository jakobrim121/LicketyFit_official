"""Finite differences that respect the physical domain of a track model."""

import numpy as np

def feasible_difference(evaluate, center, step, *, plus=None, minus=None, initial_evaluated=False, maximum_halvings=8):
    """Differentiate a scalar or vector; ``None`` denotes an invalid trial.

    Use a central stencil when both sides exist. At a boundary, use two feasible points on one side when possible,
    otherwise one point. Halve the step only when neither side exists. A missing derivative raises an error rather than
    falsely declaring a zero gradient or stationarity.
    """
    step = float(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Finite-difference step must be finite and positive")
    for halving in range(maximum_halvings + 1):
        if not initial_evaluated or halving:
            plus, minus = evaluate(step), evaluate(-step)
        if plus is not None and minus is not None:
            return (plus - minus) / (2 * step), dict(stencil="central", halvings=halving, step=step)
        if plus is not None or minus is not None:
            sign = 1.0 if plus is not None else -1.0
            first = plus if plus is not None else minus
            second = evaluate(2 * sign * step)
            if second is not None:
                derivative = sign * (-3 * center + 4 * first - second) / (2 * step)
                kind = "one_sided_second_order"
            else:
                derivative = sign * (first - center) / step
                kind = "one_sided_first_order"
            return derivative, dict(stencil=kind, side=int(sign), halvings=halving, step=step)
        step *= 0.5
    raise RuntimeError("No feasible finite-difference stencil after bounded step reduction")
