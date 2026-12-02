"""Configure native photon units, water transport, and electron source light.

These are the frozen v10 choices. Gain, material loss, detector geometry, and measured digits stay fixed. Module-return
light is outside this model.
"""

from dataclasses import replace
import json
import numpy as np
from .shared_medium import SharedOpticalMedium
from .native_spectrum import native_relative_qe, integration_rule
from ..physics.rayleigh.direct_survival import DirectSurvival
from ..detectors.quantum_efficiency import QuantumEfficiencyCalibration, relative_r14374_qe

def install_primary_medium(fitter, *, photon_scattering=True, raman_enabled=None, bands=6):
    if fitter.profile.name not in ("WCTE", "IWCD"):
        raise ValueError("Unsupported detector")
    if raman_enabled is None:
        if fitter.profile.name == "IWCD":
            raise ValueError("Declare the production Raman setting explicitly")
        raman_enabled = bool(photon_scattering)
    if not isinstance(raman_enabled, (bool, np.bool_)):
        raise TypeError("Raman activation must be Boolean")
    if raman_enabled and not photon_scattering:
        raise ValueError("Raman requires photon scattering")
    optics = fitter.optics
    ref = optics.reference[True]
    data = json.loads((optics.data_directory / "physics/wcsim_water_optics.json").read_text())
    supplied_qe = fitter.profile.quantum_efficiency
    calibrated = fitter.profile.name == "IWCD" and isinstance(supplied_qe, QuantumEfficiencyCalibration)
    qe = supplied_qe if calibrated else native_relative_qe
    medium = SharedOpticalMedium(data, qe, raman_enabled=bool(raman_enabled))
    # Absolute photon yield follows the QE integral; gain is not re-estimated. Native material/QE breakpoints give
    # deterministic positive quadrature.
    w, q = integration_rule(data, order=12, response_knots=supplied_qe.wavelength_nm if calibrated else None)
    native_integral = float(np.sum(q * qe(w) / w**2))
    old_integral = float(np.sum(q * relative_r14374_qe(w) * ((w >= 300) & (w <= 660)) / w**2))
    # The explicit light scale is calibrated with the supplied QE.
    factor = 1.0 if calibrated else native_integral / old_integral
    spectrum = medium.primary_spectrum(bands=bands)
    if not photon_scattering:
        prop = medium.properties
        weight = medium.detection_weight
        edges = np.linspace(medium.wavelength_nm[weight > 0].min(), medium.wavelength_nm[weight > 0].max(), bands + 1)
        idx = np.clip(np.searchsorted(edges, medium.wavelength_nm, side="right") - 1, 0, bands - 1)
        mass = np.bincount(idx, weights=weight, minlength=bands)
        absorption = (np.bincount(idx, weights=weight * prop.absorption, minlength=bands) / mass)
        spectrum = replace(spectrum, attenuation_per_mm=np.ascontiguousarray(absorption))
    optics.spectrum = replace(spectrum, yield_weight=np.ascontiguousarray(spectrum.yield_weight * factor))
    if photon_scattering:
        ref.spectral_settings = replace(ref.spectral_settings, raman=bool(raman_enabled))
        ref.spectral_table = medium.moment_table(ref.spectral_table)
        ref.survival = DirectSurvival(
            ref.spectral_settings, ref.quantum_efficiency, table=ref.spectral_table, compiler=fitter.compiler
        )
    # build_nodes multiplies this coefficient by its normalized spectral rate. Native incoming UV photons that
    # Raman-shift into the band are retained.
    ref.primary_normalization *= factor
    optics.native_primary_medium = medium
    return dict(
        scope=
        "Primary direct and first molecular interaction only; retained blacksheet and electron operators remain explicit.",
        detector=fitter.profile.name, photon_scattering=bool(photon_scattering), raman_enabled=bool(raman_enabled),
        native_QE_integral=native_integral, reference_QE_integral=old_integral, physical_source_integral_factor=factor,
        primary_bands=bands, calibration_fitted=False, gain_unchanged=True,
        rayleigh="Pinned WCSim length table, interpolated in photon energy",
        raman="Pinned3400cm^-1 Stokes shift when explicitly enabled; zero otherwise", remaining=[
            "Module return", "Multiple interactions", "Electron units/source and scattering response",
            "Retained blacksheet spectral approximation", "Fixed-threshold muon endpoint"
        ]
    )

def install_native_source(fitter, *, photon_scattering=True, raman_enabled=None, bands=6):
    """Native source mean/variance, common physical units, and primary water.

    The native cascade table supplies the electron mean; EmissionUnits keeps its normalization consistent with the
    unchanged primary-light yield.
    """
    from ..physics.cherenkov.emission_units import EmissionUnits
    from ..physics.secondary_electrons.electron_backend import ElectronYieldTable

    receipt = install_primary_medium(
        fitter, photon_scattering=photon_scattering, raman_enabled=raman_enabled, bands=bands
    )
    source = fitter.source_statistics.polar
    if not hasattr(source, "unconditional_optical_table"):
        raise ValueError("Native conditional source assets are absent")
    units = EmissionUnits(fitter.optics.seed_material.primary_normalization, fitter.profile.aperture_mm)
    field = fitter.optics.reference[True].electrons
    factor = units.electron_kernel_scale(field.settings.reference_radius_mm)
    field.settings = replace(field.settings, yield_scale=field.settings.yield_scale * factor)
    field.table = ElectronYieldTable(*source.unconditional_optical_table())
    fitter.optics.emission_units = units
    receipt.update(
        native_cascade_source=True, common_emission_unit_factor=factor,
        source_normalization="Native QE filtered cascade divided by unchanged reference QE integral and1.344 saturation",
        gain_unchanged=True, energy_residual_calibration=False, remaining=[
            "Native module direct/return closure", "Electron first-water-interaction return",
            "Repeated optical interactions", "Spectral primary endpoint", "Derivative and population gates"
        ]
    )
    fitter.optics.complete_molecular_pose = True
    receipt["complete_molecular_pose_derivatives"] = True
    fitter.native_source_receipt = receipt
    return receipt
