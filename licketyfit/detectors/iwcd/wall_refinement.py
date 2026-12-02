"""Apply the detailed stopping likelihood when the observed track reaches a wall."""

from contextlib import contextmanager
import time

import numpy as np

from licketyfit.detectors.iwcd.multiple_returns import MultipleReturns
from licketyfit_fast.runtime_iwcd.adaptive_support import CountSupportRequired, increment

from ...physics.michel_electrons.fusion import path_at
from .near_wall_fit import NearJoint
from ...physics.michel_electrons.stop_update import measurement_tools_for

RADIUS_MM = 342.

def observed_stop(measurement, wave, electron, seed, hits, prompt_clock):
    delayed_digits = hits.pmt_id, hits.charge_pe, hits.time_ns - prompt_clock
    result = measurement.estimate(seed, *delayed_digits, wavefront=wave)
    if result is None:
        return None
    cluster = measurement.cluster(seed, *delayed_digits)
    revised = None if cluster is None else electron.estimate(seed, cluster, result)
    if revised is not None:
        return dict(point=revised['joint_point'], covariance=revised['joint_covariance'])
    if 'wave_point' in result:
        return dict(point=result['wave_point'], covariance=result['wave_covariance'])
    return dict(point=result['corrected'], covariance=result['corrected_covariance'])

def contained_start(evaluator, state):
    """Recover an interior visible starting point when the trial crosses."""
    initial = state.copy()
    for _ in range(8):
        path, _ = path_at(evaluator, initial)
        if path is None:
            return None
        if not path['clipped']:
            return initial
        limit = float(path['s'][-1])
        if limit <= 5.0001:
            return None
        initial[5] = min(limit - 1.e-4, initial[5] - 1.e-4)
    return None

@contextmanager
def wall_scope(fitter):
    """Use the IWCD multi-return wall model inside this event's optical scope."""
    if not fitter.profile.processes.reflection:
        with fitter.optics.near_pupil.event_scope():
            yield
        return
    original = fitter.curved_reflection
    if not hasattr(fitter, 'detailed_stop_wall'):
        detailed = MultipleReturns(fitter.optics, material_asset="iwcd_detailed_stop_reflection.json")
        detailed.fine = original.fine
        fitter.detailed_stop_wall = detailed
    fitter.curved_reflection = fitter.detailed_stop_wall
    try:
        with fitter.optics.near_pupil.event_scope():
            yield
    finally:
        fitter.curved_reflection = original

def refine(fitter, prepared, chart, hits, prompt, *, uncertainties=False):
    tick = time.process_time()
    tail = fitter.delayed_tail
    delayed = prompt['delayed_stop']
    shared = '_wall_stop_observation' in delayed
    cached = delayed.pop('_wall_stop_observation', None)
    reference = prompt['estimates']
    seed = np.array([reference['endpoint_' + a]
                     for a in 'xyz']) + tail.tail_length * np.array([reference['c' + a] for a in 'xyz'])
    clearance = float(tail.constraints(seed).min())
    outcome = dict(status='ordinary', estimated_clearance_mm=clearance)
    if clearance >= RADIUS_MM:
        return dict(outcome, cpu_s=time.process_time() - tick)
    observed = cached
    if not shared and fitter.profile.processes.michel_electrons:
        measurement, wave, electron = measurement_tools_for(fitter)
        observed = observed_stop(measurement, wave, electron, seed, hits, reference['t0'])
    displacement = None

    def wrap(obj, initial):
        nonlocal displacement
        before = contained_start(obj.evaluator, initial)
        if before is None:
            raise ValueError('No contained prompt starting position')
        displacement = float(before[5] - initial[5])
        return NearJoint(obj, tail, observed), before

    try:
        with wall_scope(fitter):
            trial = increment(
                fitter, prepared, chart, prompt['state'], 1, minimum_cap=prompt['count_support_attempts'][-1]['cap'],
                transform_objective=wrap, fixed_rows=(), uncertainties=uncertainties
            )
    except (RuntimeError, ValueError, FloatingPointError, CountSupportRequired) as error:
        return dict(
            outcome, status='fallback', reason=str(error), observed_stop=observed is not None,
            cpu_s=time.process_time() - tick
        )
    result = dict(
        status='refined', estimated_clearance_mm=clearance, observed_stop=observed is not None,
        cpu_s=time.process_time() - tick, contained_range_adjustment_mm=displacement, state=trial['state'],
        estimates=trial['estimates'], joint_nll=trial['nll'], trace=trial['trace']
    )
    if uncertainties:
        result["uncertainty"] = trial["uncertainty"]
    return result
