"""Choose a detector-data seed and check an anomalous event clock."""

from .physical_refinement import fit_ml_seed
from .analytic import fit_analytic_seed

def select_seed(fitter, search, *, selection="ranked"):
    if fitter.network is not None:

        def candidate(name):
            return fit_ml_seed(
                search, search.charge, search.times, fitter.profile.seed_light_scale, fitter.network, selection=name
            )

        result = candidate(selection)
        clock = result["estimates"]["t0"]
        lower, upper = search.time_limits
        margin = min(clock - lower, upper - clock)
        audit = dict(triggered=False, alternative_selected=False, distance_from_clock_boundary_ns=float(margin))
        if selection == "ranked" and margin < .5:
            audit["triggered"] = True
            selected = result["synthetic_initialization"]["selected"]
            try:
                other = candidate("augmented" if selected == "original" else "original")
                audit["alternative_selected"] = (other["statistics"]["fval"] < result["statistics"]["fval"])
                if audit["alternative_selected"]:
                    result = other
            except (ValueError, RuntimeError, FloatingPointError) as error:
                audit["error"] = str(error)
        return dict(result, clock_recovery=audit)
    if selection != "ranked":
        raise ValueError("Named ML proposals exist only for IWCD")
    return fit_analytic_seed(
        search, search.charge, search.times, fitter.profile.seed_light_scale,
        candidate_count=fitter.profile.analytic_seed_candidates,
        seed_time_reference_ns=None if fitter.profile.name == "IWCD" else 0.
    )
