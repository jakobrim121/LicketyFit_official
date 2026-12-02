"""IWCD detector adapter for the complete correlated-light likelihood.

The ordinary native constructor owns IWCD geometry, optical units, native source statistics, Raman-off water, light
calibration, and ML initialization. The correlated likelihood uses this detector's existing readout law.
"""

from dataclasses import replace
from pathlib import Path
import os
import numpy as np

from licketyfit.fitter import Fitter as NativeFitter

class CorrelatedIWCD(NativeFitter):
    def _event(self, charge, times, prompt_bounds):
        search, response = super()._event(charge, times, prompt_bounds)
        response.fixed_light_scale = self.profile.refined_light_scale
        response.fast_return_timing = True
        response.fast_wall_pullback = True
        response.consistent_navigation = True
        response.allow_partial_molecular_pose = True
        return search, response

def build(*, absolute_yield, cache_directory=None, iwcd_options=None):
    cache = Path(cache_directory or Path.cwd() / ".licketyfit_correlated_iwcd")
    os.environ["LF_RESEARCH_CACHE"] = str(cache)
    options = {} if iwcd_options is None else dict(iwcd_options)
    fitter = CorrelatedIWCD("IWCD", cache_directory=cache, **options)
    fitter.explicit_iwcd_configuration = "data_directory" in options
    assert fitter.research_configuration["raman_enabled"] == (
        fitter.profile.iwcd_water_raman and fitter.profile.processes.photon_scattering
    )
    assert fitter.profile.aperture_mm == 40.0
    if not absolute_yield:
        raise ValueError("The IWCD correlated adapter currently requires absolute light yield.")
    fitter.profile = replace(fitter.profile, charge_normalization="global_scale")
    fitter.optics.profile = fitter.profile
    if fitter.profile.processes.reflection:
        from .module_return import IWCDModuleReturn

        fitter.curved_reflection = IWCDModuleReturn(fitter.optics, include_dielectric=True, azimuths=3)
    from .near_pupil import NearPupil
    fitter.optics.near_pupil = NearPupil(fitter.optics.layout, data_directory=fitter.optics.data_directory)
    # A single angular component is the identity factorization of IWCD's ordinary wall response. This activates the same
    # continuous time-grid forward/reverse used by WCTE without adding any WCTE module optics.
    grouped = fitter.curved_reflection.grouped
    fitter.curved_reflection.return_timing_plan = (
        len(grouped.area_mm2), 0, np.ones((1, 1)), grouped.receiver_transfer, grouped.receiver_delay_ns,
        np.zeros(grouped.receiver_transfer.shape, dtype=np.int8)
    )
    settings = dict(
        eager_window_cache=True, fast_return_timing=True, fast_wall_pullback=True, consistent_navigation=True,
        response_timing_bins=16, amplitude_nodes=8, amplitude_proposal_steps=1, final_updates=5,
        electron_primary_cells=4
    )
    for name, value in settings.items():
        setattr(fitter, name, value)
    return fitter
