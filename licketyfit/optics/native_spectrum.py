"""Pinned WCSim spectral response and positive integration of its tables.

This describes PMT_QE_Method 3 with the R12199 response used by the native controls. Absolute 1/0.73, 4/3 and collection
efficiency belong to the module response, not the normalized spectrum. The Geant4 build of the production sample remains
unknown; this is a declared physical hypothesis. Upstream saves the QE method as a Boolean, so saved 1 cannot identify it.
"""

import numpy as np
from ..physics.rayleigh.molecular_spectrum import legendre_rule
from ..detectors.quantum_efficiency import R14374_WAVELENGTH_NM, R14374_RELATIVE_QE

# WCSimWCSD.cc uses this historical constant to convert photon energy to nm.
WCSIM_QE_HC_EV_NM = 2 * np.pi * 197.3
STANDARD_HC_EV_NM = 1239.8419843320026

def native_relative_qe(wavelength_nm):
    wavelength = (np.asarray(wavelength_nm, float) * WCSIM_QE_HC_EV_NM / STANDARD_HC_EV_NM)
    value = np.interp(wavelength, R14374_WAVELENGTH_NM, R14374_RELATIVE_QE)
    # GetPMTQE extrapolates its first pair below 300 nm. A negative value can never pass its uniform random comparison,
    # so its detection probability is zero there. Its explicit upper cut is 660 nm, despite later QE knots.
    slope = (R14374_RELATIVE_QE[1] - R14374_RELATIVE_QE[0]) / 20
    value = np.where(wavelength < 300, R14374_RELATIVE_QE[0] + slope * (wavelength - 300), value)
    return np.where((wavelength > 200) & (wavelength < 660), np.maximum(value, 0.0), 0.0)

def integration_rule(optical_data, *, order=8, response_knots=None):
    """Gauss integration separately on every native material/QE interval.

    Incoming Raman photons below the direct QE threshold can shift into the sensitive band, so integrate the full
    material interval, including those zero-direct-QE wavelengths. Shifted QE/material breakpoints are included.
    """
    hc = optical_data["constants"]["hc_standard_eV_nm"]
    material = hc / np.asarray(optical_data["water"]["energy_eV"])
    qe = R14374_WAVELENGTH_NM * STANDARD_HC_EV_NM / WCSIM_QE_HC_EV_NM
    zero = ((300 - R14374_RELATIVE_QE[0] * 20 / (R14374_RELATIVE_QE[1] - R14374_RELATIVE_QE[0])) * STANDARD_HC_EV_NM /
            WCSIM_QE_HC_EV_NM)
    response = np.r_[qe, zero, 660 * STANDARD_HC_EV_NM / WCSIM_QE_HC_EV_NM]
    if response_knots is not None:
        response = np.asarray(response_knots, dtype=float)
    shifted = np.r_[material, response]
    shifted = 1 / (1 / shifted + 3400e-7)
    knots = np.unique(np.r_[material, response, shifted])
    knots = knots[(knots >= material.min()) & (knots <= material.max())]
    x, w = legendre_rule(order)
    middle = (knots[:-1] + knots[1:]) / 2
    half = np.diff(knots) / 2
    return ((middle[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel())
