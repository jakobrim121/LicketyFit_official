"""Promote the inexpensive initializer and arbitrate complete physical fits."""

from licketyfit import NATIVE_INITIALIZER

import numpy as np
from ..trajectory.direction import TangentDirectionChart
from ..io.fit_result import curved_estimates, seed_range
from .final_objective import FinalObjective
from .final_search import search

def initial_state(initializer, seed, material):
    estimate = initializer["estimates"]
    chart = TangentDirectionChart.from_direction([seed["estimates"]["c" + a] for a in "xyz"])
    coordinates = chart.coordinates([estimate["c" + a] for a in "xyz"])
    if coordinates is None:
        raise ValueError("Initializer direction left the seed hemisphere")
    bends = np.asarray(initializer["coefficients_mean"]).reshape(2, -1)
    if bends.shape[1] > 12:
        raise ValueError("Initializer has more modes than the final model")
    promoted = np.zeros((2, 12))
    promoted[:, :bends.shape[1]] = bends
    state = np.r_[[estimate[a + "0"] for a in "xyz"], coordinates,
                  seed_range(estimate, material.energy_to_range_mm), estimate["t0"],
                  promoted.ravel(),
                  np.zeros(7)]
    return chart, state

def estimates(objective, state):
    model = objective.evaluator.model(state[:7], float(state[31]))
    if model is None:
        raise ValueError("Cannot report an invalid final track")
    path = model.path(state[7:31])
    return path_estimates(objective, state, model.track, path)

def path_estimates(objective, state, track, path):
    result = curved_estimates(
        state[:7], objective.chart, path, lambda _: float(track.energy_at_distance(np.array([0.0]))[0]),
        track.material.mass_mev
    )
    result.update(
        energy_reference="initial_muon_at_vertex_with_reverse_loss_mode", backward_energy_mode=float(state[31]),
        electron_azimuth_state=state[32:34].tolist(), electron_polar_brightness_state=float(state[34]),
        electron_longitudinal_brightness_state=float(state[35]), electron_angular_spread_state=float(state[36]),
        electron_tail_brightness_state=float(state[37])
    )
    return result

def literal_score(fitter, event, chart, state, order=32, timing_bins=0):
    objective = FinalObjective(fitter, event, chart, angular_order=order, literal=True, timing_bins=timing_bins)
    value, _, _, amplitude = objective.calculate(state, order=128)
    return dict(
        state=state.tolist(), posterior_nll=value, amplitude=amplitude, estimates=estimates(objective, state),
        score_scope=(f"reference_angular{order}_timing{timing_bins}" if timing_bins else f"literal_angular{order}")
    )

def reference_pair(fitter, event, chart, states, order):
    """Score alternatives on a common fine optical grid.

    Selected WCTE digits require every PMT's arrival distribution. Compress each distribution into 256 time bins (two
    moment-matched atoms per bin). For close decisions, double that resolution; below 0.001 NLL use every arrival atom.
    These are empirical decision tolerances, not error bounds. IWCD keeps its original uncompressed reference
    calculation.
    """
    selected = getattr(event, "requires_all_source_channels", False)
    levels = (256, 512, 0) if selected else (0, )
    for bins in levels:
        scores = [literal_score(fitter, event, chart, state, order, bins) for state in states]
        if len(scores) == 1 or not bins:
            return scores
        gap = abs(scores[0]["posterior_nll"] - scores[1]["posterior_nll"])
        if gap >= (0.01 if bins == 256 else 0.001):
            return scores
    return scores

def refine(fitter, event, initializer, seed):
    chart, start = initial_state(initializer, seed, fitter.optics.material)
    objective = FinalObjective(fitter, event, chart)
    proposal = (
        search(objective, start)
        if NATIVE_INITIALIZER else search(objective, start, updates=getattr(fitter, "final_updates", 4))
    )
    proposed = np.asarray(proposal["state"])
    gain = proposal["initial_nll"] - proposal["posterior_nll"]
    # This inherited empirical screen saves a costly diagnostic reference score after a large, valid improvement. Report
    # its score scope explicitly.
    reference_gain = ((2.0 if fitter.profile.name == "IWCD" else 20.0) if NATIVE_INITIALIZER else (2.0))
    if not NATIVE_INITIALIZER:
        # A finer score can affect the fitted state only when two distinct hypotheses compete. A rejected trial does not
        # require rescoring the accepted state; its complete proposal score is already available.
        compare = gain < reference_gain and not np.array_equal(proposed, start)
    if ((gain >= reference_gain and not proposal["invalid_trials"]) if NATIVE_INITIALIZER else (not compare)):
        chosen = dict(proposal, estimates=estimates(objective, proposed))
    else:
        states = (([proposed, start] if gain < reference_gain else [proposed]) if NATIVE_INITIALIZER else
                  ([proposed, start]))
        scores = reference_pair(fitter, event, chart, states, 8)
        if (len(scores) == 2 and abs(scores[0]["posterior_nll"] - scores[1]["posterior_nll"]) < 1.0):
            scores = reference_pair(fitter, event, chart, states, 32)
        candidate, incumbent = scores[0], scores[1] if len(scores) > 1 else None
        chosen = (
            candidate if incumbent is None or candidate["posterior_nll"] < incumbent["posterior_nll"] else incumbent
        )
    chosen = dict(chosen, proposal=proposal, seed_direction=chart.anchor.tolist())
    return chosen, chart

def recovery_alarm(result, time_limits=None):
    state = np.asarray(result["state"])
    bends = float(state[7:11] @ state[7:11] + state[19:23] @ state[19:23])
    clock = float(state[6])
    clock_at_boundary = time_limits is not None and min(clock - time_limits[0], time_limits[1] - clock) < .5
    return dict(
        triggered=bool(bends > 15.50731305586545 or clock_at_boundary), low_eight_bend_norm_squared=bends,
        fitted_clock_ns=clock, clock_at_boundary=bool(clock_at_boundary), bend_threshold_squared=15.50731305586545
    )
