"""Rayleigh and Raman first-interaction laws from the supplied model.

Rayleigh uses the Einstein–Smoluchowski–Cabannes density-fluctuation formula. Raman uses the inherited OH-stretch
spectrum and photon-number scaling. Coefficients have units m⁻¹; wavelength is nm and Raman shift is cm⁻¹. These laws
contain no detector geometry, PMT acceptance or light-yield fit.
"""

from functools import lru_cache
import math
import numpy as np
from ...optics.water_dispersion import WaterState, density_derivative

BOLTZMANN_J_PER_K = 1.380649e-23
RAMAN_CENTRES = np.asarray([3020.0, 3219.0, 3422.0, 3545.0, 3626.0])
RAMAN_FWHM = np.asarray([165.0, 209.0, 226.0, 127.0, 106.0])
RAMAN_AREAS = np.asarray([0.034, 0.367, 0.516, 0.039, 0.047])

def depolarization(wavelength_nm, *, model="spectral_2026"):
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    if model == "zero":
        return np.zeros_like(wavelength)
    if model == "constant_0p04":
        return np.full_like(wavelength, 0.04)
    if model != "spectral_2026":
        raise ValueError(f"Unknown Rayleigh depolarization model {model!r}")
    return np.interp(wavelength, [491.0, 532.0, 660.0], [0.0417, 0.0393, 0.0363], left=0.0417, right=0.0363)

def rayleigh_coefficient(wavelength_nm, *, water_state=WaterState(), depolarization_model="spectral_2026"):
    water_state.validate()
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    wavelength_m = wavelength * 1e-9
    optical = density_derivative(
        wavelength, temperature_K=water_state.temperature_K, density_kg_m3=water_state.density_kg_m3
    )
    delta = depolarization(wavelength, model=depolarization_model)
    cabannes = (6.0 + 6.0 * delta) / (6.0 - 7.0 * delta)
    beta90 = ((math.pi**2 / (2.0 * wavelength_m**4)) * optical**2 * BOLTZMANN_J_PER_K * water_state.temperature_K *
              water_state.isothermal_compressibility_Pa_inv * cabannes)
    return (8.0 * math.pi / 3.0) * beta90 * (2.0 + delta) / (1.0 + delta)

def raman_coefficient(
    wavelength_nm, *, reference_wavelength_nm=532.0, reference_coefficient_m_inv=1.84e-4, photon_number_exponent=5.3
):
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    return float(reference_coefficient_m_inv) * (float(reference_wavelength_nm) /
                                                 wavelength)**float(photon_number_exponent)

def raman_shift_density(shift_cm_inv):
    shift = np.asarray(shift_cm_inv, dtype=np.float64)
    sigma = RAMAN_FWHM / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    weight = RAMAN_AREAS / np.sum(RAMAN_AREAS)
    standardized = (shift[..., None] - RAMAN_CENTRES[None, ...]) / sigma[None, ...]
    return np.sum(
        weight[None, ...] * np.exp(-0.5 * standardized * standardized) / (math.sqrt(2.0 * math.pi) * sigma[None, ...]),
        axis=-1
    )

@lru_cache(maxsize=16)
def raman_quadrature(n_nodes=8, depolarization_model="constant_0p20"):
    """Gauss–Legendre integration over the retained 2700–3900 cm⁻¹ band."""
    nodes, weights = np.polynomial.legendre.leggauss(int(n_nodes))
    half, middle = 0.5 * (3900.0 - 2700.0), 0.5 * (3900.0 + 2700.0)
    shift = middle + half * nodes
    weight = half * weights * raman_shift_density(shift)
    weight /= np.sum(weight)
    ratios = {"constant_0p20": 0.20, "constant_0p17": 0.17, "isotropic": 0.75}
    if depolarization_model not in ratios:
        raise ValueError("Unknown Raman depolarization model")
    ratio = np.full_like(shift, ratios[depolarization_model])
    result = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (shift, weight, ratio))
    for array in result:
        array.flags.writeable = False
    return result

def shifted_wavelength(wavelength_nm, shift_cm_inv):
    incoming, shift = np.broadcast_arrays(
        np.asarray(wavelength_nm, dtype=np.float64), np.asarray(shift_cm_inv, dtype=np.float64)
    )
    outgoing_wavenumber = 1e7 / incoming - shift
    return np.divide(
        1e7, outgoing_wavenumber, out=np.full_like(outgoing_wavenumber, np.inf), where=outgoing_wavenumber > 0.0
    )

def total_coefficient(
    wavelength_nm, *, water_state=WaterState(), rayleigh_depolarization_model="spectral_2026", include_rayleigh=True,
    include_raman=True
):
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    result = np.zeros_like(wavelength)
    if include_rayleigh:
        result += rayleigh_coefficient(
            wavelength, water_state=water_state, depolarization_model=rayleigh_depolarization_model
        )
    if include_raman:
        result += raman_coefficient(wavelength)
    return result
