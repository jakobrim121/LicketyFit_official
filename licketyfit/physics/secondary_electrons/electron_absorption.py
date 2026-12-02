"""QE-weighted water absorption for the electron-light approximation.

The frozen model uses a fixed cone index and group velocity for electron light. Only its absorption is spectrally
averaged, with positive QE/lambda² weights. Molecular-scattering depletion is absent until its corresponding electron
scattered-light component is implemented. This approximation is shared by detectors; their QE spectra remain detector
inputs.
"""

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

@dataclass(frozen=True)
class ElectronAbsorption:
    table: np.ndarray  # distance [mm], survival probability
    wavelengths: np.ndarray  # normalized weight, inverse absorption length

    @classmethod
    def from_quadrature(cls, wavelength_nm, quadrature_weight, qe, optical_data):
        wavelength = np.asarray(wavelength_nm)
        weight = quadrature_weight * qe / wavelength**2
        normalizer = float(weight.sum())
        if not np.isfinite(normalizer) or normalizer <= 0.0:
            raise ValueError("Electron absorption needs nonzero calibrated light support")
        weight /= normalizer
        water = optical_data["water"]
        length = np.interp(
            optical_data["constants"]["hc_standard_eV_nm"] / wavelength, water["energy_eV"],
            water["absorption_length_mm"]
        )
        if np.any(length <= 0) or not np.all(np.isfinite(length)):
            raise ValueError("Invalid electron-light absorption length")
        distance = np.arange(0.0, 20000.1, 20.0)
        value = np.exp(-distance[:, None] / length[None, :]) @ weight
        # Unit survival at zero distance is an exact boundary condition.
        value[0] = 1.0
        table = np.ascontiguousarray(np.c_[distance, value])
        waves = np.ascontiguousarray(np.c_[weight, 1 / length])
        if not np.all(np.diff(value) <= 0) or value[0] != 1.0:
            raise ValueError("Absorption survival must start at one and decrease")
        table.flags.writeable = waves.flags.writeable = False
        return cls(table, waves)

@njit(cache=True)
def survival_value_slope(distance, table, waves):
    """Linear table inside 20 m; exact spectral continuation beyond it.

    Value and derivative follow the same piecewise function. There is no artificial maximum photon distance or constant
    tail beyond the table.
    """
    if distance >= table[-1, 0]:
        value, slope = 0.0, 0.0
        for wavelength in range(len(waves)):
            part = waves[wavelength, 0] * math.exp(-waves[wavelength, 1] * distance)
            value += part
            slope -= waves[wavelength, 1] * part
        return value, slope
    if distance < 0:
        return 1.0, 0.0
    spacing = table[1, 0] - table[0, 0]
    lower = min(int(distance / spacing), len(table) - 2)
    slope = (table[lower + 1, 1] - table[lower, 1]) / spacing
    return table[lower, 1] + (distance - table[lower, 0]) * slope, slope
