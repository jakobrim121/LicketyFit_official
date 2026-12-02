"""Accepted IWCD stages. The batch launcher gives each stage its own process."""

from contextlib import ExitStack, contextmanager

@contextmanager
def stage_fitter(stage, cache, *, iwcd_options=None):
    """Scope the exact accepted accelerations around the selected engine."""
    from licketyfit_fast.runtime_iwcd.empty_charge_polynomial import installed as empty_charge

    if stage == "native":
        from licketyfit.fitter import Fitter
        from licketyfit_fast.runtime_iwcd.wall_reverse_runtime import installed as wall_derivative
        from licketyfit_fast.runtime_iwcd.literal_arbitration import installed as literal_score
        from licketyfit_fast.runtime_iwcd.optical_reverse_runtime import installed as reverse_derivative
    else:
        from licketyfit_fast.engine import DetectorEngine as Fitter
        from licketyfit.correlated.visible_pose import installed as visible_pose
        from licketyfit.correlated.support_safe_pose import installed as safe_pose
        from licketyfit.correlated.iwcd_posterior import IWCDShared
        from licketyfit_fast.runtime_iwcd.amplitude_panels import installed as amplitude_panels

    options = {} if iwcd_options is None else dict(iwcd_options)
    if stage == "native":
        fitter = Fitter("IWCD", cache_directory=cache / "kernels", **options)
        fitter.explicit_iwcd_configuration = "data_directory" in options
    else:
        fitter = Fitter("IWCD", cache_directory=cache / "kernels", iwcd_options=iwcd_options)
    with fitter, ExitStack() as stack:
        stack.enter_context(empty_charge())
        if stage == "native":
            fitter.optics.interior_rayleigh_proposal = fitter.profile.processes.photon_scattering
            fitter.optics.interior_metric_rayleigh = fitter.profile.processes.photon_scattering
            stack.enter_context(wall_derivative())
            stack.enter_context(literal_score())
            stack.enter_context(reverse_derivative())
        else:
            stack.enter_context(visible_pose(("IWCD", )))
            stack.enter_context(safe_pose(IWCDShared))
            stack.enter_context(amplitude_panels(6))
        yield fitter

def correlated_increment(fitter, hits, native, *, uncertainties=False):
    """Advance a native IWCD result, optionally reporting per-track errors."""
    from licketyfit.fitter import advance_iwcd

    return advance_iwcd(fitter, hits, native, uncertainties=uncertainties)
