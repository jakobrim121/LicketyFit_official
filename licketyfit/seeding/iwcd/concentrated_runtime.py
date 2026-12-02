"""Offer an additional prompt-track seed when a few IWCD modules collect most of the light."""

import numpy as np

from licketyfit.detectors.iwcd.event_clock import relative_ns

from .concentrated_seed import effective_modules, reseed

def late_stop(tools, tail, hits, clock, values, chart):
    late, wavefront, electron = tools
    direction = chart.direction(values["dir_u"], values["dir_v"])
    start = np.array([values[axis + "0"] for axis in "xyz"])
    endpoint = start + (values["length"] + tail) * direction
    digits = hits.pmt_id, hits.charge_pe, relative_ns(hits.time_ns, clock) - values["t0"]
    measurement = late.estimate(endpoint, *digits, wavefront=wavefront)
    if measurement is None:
        return None
    arm = "wave_point" if "wave_point" in measurement else "corrected"
    selected = late.cluster(endpoint, *digits)
    joint = None if selected is None else electron.estimate(endpoint, selected, measurement)
    if joint is not None:
        measurement.update(joint)
        arm = "joint_point"
    key = {"joint_point": "joint_covariance", "wave_point": "wave_covariance", "corrected": "corrected_covariance"}[arm]
    return np.asarray(measurement[arm]), np.asarray(measurement[key]), tail

def candidate_selector(fitter, hit, prepared, origin):
    """Return a seed selector for concentrated events, using the optional delayed-light observation."""
    if not fitter.profile.processes.michel_electrons:
        return None
    if not hasattr(fitter, "_concentrated_slot"):
        _, fitter._concentrated_slot = np.unique(fitter.layout.module_slot, return_inverse=True)
    slot = fitter._concentrated_slot
    if effective_modules(prepared[0], slot) > 8.:
        return None

    from ...physics.michel_electrons.stop_update import measurement_tools_for
    from ...physics.michel_electrons.stop_law import StopBoundary

    if not hasattr(fitter, "_concentrated_tail"):
        fitter._concentrated_tail = StopBoundary(
            fitter.layout, fitter.optics.material.threshold_mev, mcs_enabled=fitter.profile.processes.mcs
        ).tail_length
    tail = fitter._concentrated_tail
    tools = measurement_tools_for(fitter)
    ordinary_seed = fitter._seed

    def seed_candidates(search, *, selection="ranked"):
        ordinary = ordinary_seed(search, selection=selection)
        if selection != "ranked":
            return ordinary
        return reseed(search, ordinary, hit, origin, tools, tail, slot, late_stop)

    return seed_candidates
