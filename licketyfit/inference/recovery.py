"""Retain the supplied fitter's independent low-light initializer.

A contained event below 200 observed PE gets an analytic seed. Between 200 and 400 PE, require the two neural directions
to disagree by >30 degrees. These are observed-data search heuristics. The same native likelihood judges both
initializers before either is promoted to the full source model.
"""

import numpy as np
from ..seeding.analytic import fit_analytic_seed
from ..io.fit_result import convert_seed_range

def recover_low_light(fitter, response, seed_search, seed, incumbent, refine):
    charge = float(response.charge.sum())
    audit = dict(triggered=False, selected=False, observed_charge_pe=charge)
    if (fitter.network is None or incumbent["estimates"]["exits_detector"] or charge >= 400):
        return dict(incumbent, auxiliary_initializer=audit)
    if charge >= 200:
        first, second, _ = fitter.network.proposals(
            response.charge, fitter.layout.inward_normal, fitter.layout.water.reference_center
        )
        angle = float(np.degrees(np.arccos(np.clip(first.direction @ second.direction, -1, 1))))
        audit["ml_direction_difference_deg"] = angle
        if angle <= 30:
            return dict(incumbent, auxiliary_initializer=audit)
    audit["triggered"] = True
    try:
        alternate = fit_analytic_seed(
            seed_search, response.charge, response.times, fitter.profile.seed_light_scale, sweeps=2,
            seed_time_reference_ns=None
        )
        alternate = convert_seed_range(alternate, fitter.optics.seed_material, fitter.optics.material)
        candidate = refine(alternate, direction_anchor=[seed["estimates"]["c" + a] for a in "xyz"])
        audit.update(
            incumbent_nll=incumbent["posterior_nll"], alternative_nll=candidate["posterior_nll"],
            selected=bool(candidate["posterior_nll"] < incumbent["posterior_nll"])
        )
        if audit["selected"]:
            incumbent = candidate
    except (ValueError, RuntimeError, FloatingPointError) as error:
        audit["error"] = str(error)
    return dict(incumbent, auxiliary_initializer=audit)

def restart_straight(initializer, refine):
    """WCTE straight restart: observed-state trigger, followed by 6+8 polish steps."""
    bends = np.asarray(initializer["coefficients_mean"])
    unfinished = initializer.get("native_polish", {}).get("unfinished_descent", False)
    record = dict(
        triggered=bool(bends @ bends > 15.50731305586545 or unfinished), selected=False,
        bend_norm_squared=float(bends @ bends), unfinished_descent=bool(unfinished), polish_budgets=[6, 8]
    )
    chosen = initializer
    if record["triggered"]:
        try:
            candidate = dict(estimates=initializer["estimates"], wall_s=0.0)
            for budget in (6, 8):
                candidate = refine(candidate, polish=True, max_iterations=budget, adaptive_refinement=False)
            record["candidate_nll"] = candidate["posterior_nll"]
            if candidate["posterior_nll"] < initializer["posterior_nll"]:
                chosen = candidate
                record["selected"] = True
        except (ValueError, RuntimeError, FloatingPointError) as error:
            record["error"] = str(error)
    return dict(chosen, straight_restart=record)
