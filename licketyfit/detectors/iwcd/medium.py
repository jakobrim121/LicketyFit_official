"""Set the IWCD water-scattering channels before native-source configuration.

Production IWCD disables Raman scattering. Rebuild the channel weights on the existing spectral grid; preserve its
coordinates and normalization.
"""

from dataclasses import replace
import hashlib
import json
import numpy as np
from ...physics.rayleigh.molecular_spectrum import (
    SpectralMomentTable, channel_parameters, PARAMETER_NAMES, spectral_arrays
)
from ...physics.rayleigh.direct_survival import DirectSurvival
from ...physics.cherenkov.primary_spectrum import PrimarySpectrum
from ..quantum_efficiency import QuantumEfficiencyCalibration

def install(fitter, *, raman_enabled):
    if fitter.profile.name != "IWCD":
        raise ValueError("IWCD process audit only")
    reference = fitter.optics.reference[True]
    old = reference.spectral_table
    scattering = fitter.profile.processes.photon_scattering
    raman_enabled = raman_enabled and scattering
    settings = replace(reference.spectral_settings, rayleigh=scattering, raman=raman_enabled)
    if raman_enabled and not isinstance(reference.quantum_efficiency, QuantumEfficiencyCalibration):
        return dict(raman_enabled=True, original_arrays_retained=True, source_or_coupling_changed=False)
    parameters = old.parameters.copy()
    parameters[:, :, 0] = 0.0
    for i, beta in enumerate(old.beta):
        values = channel_parameters(float(beta), settings, reference.quantum_efficiency)
        for channel, record in values.items():
            parameters[i, channel] = [record[name] for name in PARAMETER_NAMES]
    assert np.isfinite(parameters).all()
    assert raman_enabled or np.all(parameters[:, 1, 0] == 0)
    direct = DirectSurvival(
        settings, reference.quantum_efficiency, compiler=fitter.compiler, photon_scattering=scattering
    )
    beta, distance = np.broadcast_arrays(old.direct_beta[:, None], old.direct_distance_mm[None, :])
    survival, group = direct(beta, distance)
    table = SpectralMomentTable(
        old.beta, parameters, old.direct_beta, old.direct_distance_mm, np.ascontiguousarray(survival),
        np.ascontiguousarray(group)
    )
    for refined in (False, True):
        ref = fitter.optics.reference[refined]
        ref.spectral_settings = settings
        ref.spectral_table = table
        ref.survival = DirectSurvival(
            settings, ref.quantum_efficiency, table=table, compiler=fitter.compiler, photon_scattering=scattering
        )
    wavelength, weight, qe, _, _, rayleigh, raman, _ = spectral_arrays(settings, reference.quantum_efficiency)
    path = fitter.optics.data_directory / "physics/wcsim_water_optics.json"
    fitter.optics.spectrum = PrimarySpectrum.from_quadrature(
        wavelength, weight, qe, rayleigh, raman, json.loads(path.read_text())
    )
    return dict(
        raman_enabled=bool(raman_enabled), source_or_coupling_changed=False, amplitude_or_yield_adjusted=False,
        original_spectral_grid_preserved=True,
        channel_parameters_sha256=hashlib.sha256(parameters.tobytes()).hexdigest(),
        direct_survival_sha256=hashlib.sha256(survival.tobytes()).hexdigest(),
        scope="Isolated process activation. Other legacy optical approximations remain."
    )

def configure(fitter):
    receipt = install(fitter, raman_enabled=fitter.profile.iwcd_water_raman)
    receipt.update(
        recipe="IWCD retained derivative repair and Raman off", calibration_applied=False, bias_fully_removed=False,
        legacy_emission_and_transport_approximations_retained=True
    )
    return receipt
