"""Use independent late-light geometry to reseed concentrated IWCD light."""

import time

import numpy as np
from scipy.special import logsumexp

from licketyfit.trajectory.direction import TangentDirectionChart

def effective_modules(charge, slot):
    detected = np.bincount(slot, weights=charge)
    return float(detected.sum()**2 / max(detected @ detected, 1.e-20))

def hypothesis(estimates, search):
    direction = [estimates["c" + a] for a in "xyz"]
    chart = TangentDirectionChart.from_direction(direction)
    start = {a + "0": estimates[a + "0"] for a in "xyz"}
    parameters = dict(start, dir_u=0., dir_v=0., length=estimates["full_range"], t0=estimates["t0"])
    return parameters, chart

def stop_score(values, chart, observation, search):
    stop, covariance, tail = observation
    direction = chart.direction(*[values[k] for k in ("dir_u", "dir_v")])
    point = np.array([values[a + "0"] for a in "xyz"])
    range_ = values["length"]
    kinetic = search.material.range_mm_to_energy(range_ / 2.)
    mass = search.material.mass_mev
    momentum = np.sqrt(kinetic * (kinetic + 2. * mass))
    beta = momentum / (kinetic + mass)
    spread = (13.6 / (beta * momentum))**2 * range_**3 / (3. * 360.8) if search.profile.processes.mcs else 0.
    combined = covariance + spread * (np.eye(3) - np.outer(direction, direction))
    displacement = stop - point - (range_ + tail) * direction
    likelihood = []
    for width, weight in ((0., .82), (250., .18)):
        C = combined + np.eye(3) * width**2
        likelihood.append(
            np.log(weight) - .5 * (np.linalg.slogdet(C)[1] + displacement @ np.linalg.solve(C, displacement))
        )
    return -float(logsumexp(likelihood))

def reseed(search, seed, event, clock, tools, tail, slot, late_stop):
    from .wavefront_seed import proposals, refine_state

    start = time.process_time()
    effective = effective_modules(search.charge, slot)
    info = dict(effective_modules=effective, attempted=False, selected=False)
    if effective > 8.:
        return dict(seed, concentrated_seed=info)
    values, chart = hypothesis(seed["estimates"], search)
    try:
        observation = late_stop(tools, tail, event, clock, values, chart)
        if observation is None:
            return dict(seed, concentrated_seed=info)
        info["attempted"] = True
        candidates = proposals(search, observation)
        if not candidates:
            return dict(seed, concentrated_seed=info)
        _, alternative, coordinate = refine_state(search, min(candidates, key=lambda x: x[0]))
        before = search.objective(chart, charge_only=False)(values) + stop_score(values, chart, observation, search)
        after = (
            search.objective(coordinate, charge_only=False)(alternative) +
            stop_score(alternative, coordinate, observation, search)
        )
        info["cpu_s"] = time.process_time() - start
        if np.isfinite([before, after]).all():
            info["prompt_and_stop_NLL_change"] = float(after - before)
        if np.isfinite(after) and after < before:
            estimate = search.estimates(alternative, coordinate)
            estimate["initial_kinetic_energy_mev"] = estimate["fit_onset_ke_mev"]
            info["selected"] = True
            return dict(seed, estimates=estimate, concentrated_seed=info)
    except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        info["failed"] = True
    return dict(seed, concentrated_seed=info)
