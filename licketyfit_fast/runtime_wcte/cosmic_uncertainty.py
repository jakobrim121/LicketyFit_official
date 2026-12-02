"""Estimate momentum and clock errors conditional on the fitted cosmic line."""

import numpy as np

from licketyfit.inference.uncertainty import PARAMETERS, estimate
from licketyfit.inference.wcte_information import information

def conditional_report(chosen, evaluate, estimates, fixed, likelihood):
    """Propagate local information with the geometry and crossing choice held fixed."""
    state, evaluator = chosen.state, chosen.evaluator
    axes = np.array([i for i in range(5, len(state)) if i not in fixed], dtype=int)

    def prediction(trial):
        fit = evaluate(trial)
        return None if fit is None else fit.optical

    result = estimate(
        state, estimates, evaluator.chart, evaluator.optics.material,
        lambda: information(evaluator, state, axes, 7, likelihood, chosen.optical, prediction, numerical_bends=True),
        method="conditional_wcte_light_response_information", evaluation="accepted_native_wcte_cosmic", mean_loss=True
    )
    if result["status"] == "approximate_uncalibrated":
        # Position and direction were conditioned on, so zero entries are not error estimates for them.
        result["conditional_covariance"] = np.array(result["covariance"])[5:7, 5:7].tolist()
        result["covariance"] = None
        result["status"] = "partial"
        result["conditional_parameters"] = list(PARAMETERS[5:])
        result["fixed_parameters"] = [name for i, name in enumerate(PARAMETERS) if i in fixed]
        for name in PARAMETERS[:5]:
            result["standard_errors"][name] = None
        result["values"].update({name: estimates[name] for name in PARAMETERS[:3]})
    return result
