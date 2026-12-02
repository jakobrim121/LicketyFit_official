"""Configure IWCD water, collision-light moments, and analytic source derivatives."""

import numpy as np
from ...optics.native_medium import install_native_source
from .collision_backend import JointCollisionMoments
from .physical_slope_response import PhysicalSlopeResponse
from .physical_grid import PhysicalGrid

def configure(fitter):
    """Keep the original initialization order, units, and numerical model."""
    assert fitter.profile.name == "IWCD"
    scattering = fitter.profile.processes.photon_scattering
    raman = fitter.profile.iwcd_water_raman and scattering
    assert fitter.research_configuration["raman_enabled"] == raman
    assert fitter.profile.aperture_mm == 40.0
    assert not fitter.profile.prompt_charge_selection
    native = install_native_source(fitter, photon_scattering=scattering, raman_enabled=raman, bands=6)
    fitter.optics.complete_molecular_pose = scattering
    native["complete_molecular_pose_derivatives"] = scattering
    fitter.optics.reference[True].molecular.timing_bins = 32
    fitter.optics.reference[True].molecular.two_node_timing = True
    medium = fitter.optics.native_primary_medium
    weight = medium.detection_weight
    wave = medium.wavelength_nm
    detected = wave[weight > 0.]
    edges = np.linspace(detected.min(), detected.max(), 7)
    band = np.clip(np.searchsorted(edges, wave, side="right") - 1, 0, 5)
    mass = np.bincount(band, weights=weight, minlength=6)
    inverse_phase = 1. / medium.properties.phase
    mean = np.bincount(band, weights=weight * inverse_phase, minlength=6) / mass
    residual = inverse_phase - mean[band]
    fitter.optics.primary_band_variance = float(weight @ (residual * residual))
    assert np.all(medium.properties.raman > 0) == raman and np.all(medium.properties.rayleigh > 0)
    assert fitter.optics.reference[True].spectral_settings.raman == raman
    assert native["gain_unchanged"]

    # Both output measures share the same exact recoil recurrence.
    statistics = fitter.source_statistics
    statistics.fast_iwcd = True
    if not fitter.exact_source:
        statistics.physical_grid = PhysicalGrid(fitter.optics.data_directory / "physics/physical_source_grid.npz")
    statistics.polar.joint_moments = JointCollisionMoments(fitter.compiler)
    statistics.polar.joint_source_counters = dict(
        optical_requests=0, joint_calls=0, single_source_calls=0, QE_cache_hits=0, QE_fallbacks=0
    )
    fitter.source_response_type = PhysicalSlopeResponse
    fitter.optics.exact_iwcd_receiver_pose = True
