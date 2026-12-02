"""Construct a positive navigation metric for the complete posterior.

The Schur complement accounts for shared primary-rate fluctuations and the remaining electron-amplitude variance. The
metric guides steps; acceptance uses the complete scored posterior.
"""

import numpy as np
from licketyfit.inference.final_objective import SCALES
from licketyfit.readout.compound_charge_information import charge_information
from licketyfit.inference.schur_search import inverse_root

def data_objective(objective, state):
    if len(state) == 39:
        return objective.at_brightness(state)
    return objective, state

def navigation(
    objective, state, axes, jacobian, center, timing_precision, *, shared_covariance=True, analog_charge=False,
    return_information=False
):
    data, physical = data_objective(objective, state)
    _, basis, amplitude, _ = data.calculate(physical)
    count = len(basis.raw_charge)
    charge_precision = (
        charge_information(center[:count], basis.event.settings) if analog_charge else 1.0 /
        np.maximum(center[:count], 0.015)
    )
    weight = np.r_[charge_precision, timing_precision]
    latent = []
    if shared_covariance and data.law == "correlated":
        factors = data.prepared[tuple(physical), 32]["factors"]
        response = np.zeros((len(center), factors.shape[1]))
        response[:count] = basis.norm * factors
        latent.append(response)
    _, (shape, scale, atom), _ = data.amplitude_prior(physical)
    mean = (1.0 - atom) * shape * scale
    variance = (1.0 - atom) * shape * (shape + 1.0) * scale**2 - mean**2
    step = min(0.001 * max(amplitude, 0.1), 0.25 * amplitude)
    if step > 0.0:
        plus, _ = data.features(basis, amplitude + step)
        minus, _ = data.features(basis, amplitude - step)
        latent.append(((plus - minus) * np.sqrt(max(variance, 0.0)) / (2 * step))[:, None])
    information = jacobian.T @ (weight[:, None] * jacobian)
    if latent:
        response = np.column_stack(latent)
        cross = response.T @ (weight[:, None] * jacobian)
        conditional = np.eye(response.shape[1]) + response.T @ (weight[:, None] * response)
        information -= cross.T @ np.linalg.solve(conditional, cross)
    # The physical Gaussian coordinates have their original priors. The appended overall brightness has no prior in the
    # no-yield model.
    information[7:38, 7:38] += np.eye(31)
    active_information = information[np.ix_(axes, axes)]
    root, _ = inverse_root(active_information)
    scales = np.r_[SCALES, 1.0] if len(state) == 39 else SCALES
    transform = np.zeros((len(state), len(axes)))
    transform[axes] = scales[axes, None] * root
    return (transform, active_information) if return_information else transform
