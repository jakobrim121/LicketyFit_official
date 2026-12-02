"""IAPWS R9-97 water dispersion used by the molecular-light component.

Wavelengths enter in nm. The dimensionless density, temperature and wavelength use the reference units specified by
IAPWS. This model is intentionally kept distinct from the supplied WCSim optical table used for the direct primary
component; a readability rewrite must not silently change that physics.
"""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class WaterState:
    temperature_K: float = 293.15
    density_kg_m3: float = 998.2071
    isothermal_compressibility_Pa_inv: float = 4.58e-10

    def validate(self):
        if not 250.0 <= self.temperature_K <= 650.0:
            raise ValueError("Water temperature is outside the model domain")
        if not 500.0 <= self.density_kg_m3 <= 1200.0:
            raise ValueError("Water density is outside the model domain")
        if not 0.0 < self.isothermal_compressibility_Pa_inv < 1e-8:
            raise ValueError("Invalid water compressibility")

A0, A1, A2, A3 = 0.244257733, 9.74634476e-3, -3.73234996e-3, 2.68678472e-4
A4, A5, A6, A7 = 1.58920570e-3, 2.45934259e-3, 0.900704920, -1.66626219e-2
UV, IR = 0.2292020, 5.432937

def _lorentz_lorenz(wavelength_nm, temperature_K, density_kg_m3):
    density = float(density_kg_m3) / 1000.0
    temperature = float(temperature_K) / 273.15
    wavelength = (np.asarray(wavelength_nm, dtype=np.float64) * 1e-3) / 0.589
    squared = wavelength * wavelength
    response = (
        A0 + A1 * density + A2 * temperature + A3 * squared * temperature + A4 / squared + A5 / (squared - UV**2) + A6 /
        (squared - IR**2) + A7 * density * density
    )
    return density, temperature, wavelength, squared, response, density * response

def phase_index(wavelength_nm, *, temperature_K=293.15, density_kg_m3=998.2071):
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    if np.any(~np.isfinite(wavelength)) or np.any(wavelength <= 0.0):
        raise ValueError("Wavelength must be finite and positive")
    *_, q = _lorentz_lorenz(wavelength, temperature_K, density_kg_m3)
    if np.any(q >= 1.0):
        raise ValueError("Non-positive Lorentz–Lorenz denominator")
    return np.sqrt((1.0 + 2.0 * q) / (1.0 - q))

def group_index(wavelength_nm, *, temperature_K=293.15, density_kg_m3=998.2071):
    """n_g = n - lambda dn/dlambda, with an analytic dispersion derivative."""
    density, temperature, wavelength, squared, _, q = _lorentz_lorenz(wavelength_nm, temperature_K, density_kg_m3)
    phase = np.sqrt((1.0 + 2.0 * q) / (1.0 - q))
    response_derivative = (
        2.0 * A3 * wavelength * temperature - 2.0 * A4 / (wavelength**3) - 2.0 * A5 * wavelength /
        (squared - UV**2)**2 - 2.0 * A6 * wavelength / (squared - IR**2)**2
    )
    q_derivative = density * response_derivative
    squared_index_derivative = 3.0 / (1.0 - q)**2
    index_derivative = 0.5 * squared_index_derivative * q_derivative / phase
    return phase - wavelength * index_derivative

def density_derivative(wavelength_nm, *, temperature_K=293.15, density_kg_m3=998.2071):
    """Return rho d(n²)/d(rho), the optical factor in Rayleigh scattering."""
    density, _, _, _, response, q = _lorentz_lorenz(wavelength_nm, temperature_K, density_kg_m3)
    response_derivative = A1 + 2.0 * A7 * density
    q_derivative = response + density * response_derivative
    return density * 3.0 / (1.0 - q)**2 * q_derivative
