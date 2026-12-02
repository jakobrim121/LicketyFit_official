"""The supplied relative wavelength response, before absolute light calibration.

The historical optical transport uses this R14374 curve for both detectors. Keeping it here makes that inherited choice
explicit and allows each detector configuration to select its own response independently of water physics.
"""

from dataclasses import dataclass

import numpy as np

R14374_WAVELENGTH_NM = np.asarray([
    300, 320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700
], dtype=np.float64)
R14374_RELATIVE_QE = np.asarray([
    0.0787, 0.1838, 0.2401, 0.2521, 0.2695, 0.2676, 0.2593, 0.2472, 0.2276, 0.1970, 0.1777, 0.1547, 0.1033, 0.0727,
    0.0587, 0.0470, 0.0372, 0.0285, 0.0220, 0.0130, 0.0084
], dtype=np.float64)
R14374_WAVELENGTH_NM.flags.writeable = R14374_RELATIVE_QE.flags.writeable = False

def relative_r14374_qe(wavelength_nm):
    return np.interp(
        np.asarray(wavelength_nm, dtype=np.float64), R14374_WAVELENGTH_NM, R14374_RELATIVE_QE, left=0.0, right=0.0
    )

@dataclass(frozen=True)
class QuantumEfficiencyCalibration:
    """Piecewise-linear probability for the calibrated photocathode spectrum."""

    wavelength_nm: tuple[float, ...]
    efficiency: tuple[float, ...]

    def __post_init__(self):
        wavelength = np.asarray(self.wavelength_nm, dtype=float)
        efficiency = np.asarray(self.efficiency, dtype=float)
        valid = (
            wavelength.ndim == 1 and len(wavelength) >= 2 and wavelength.shape == efficiency.shape
            and np.all(np.isfinite(wavelength)) and np.all(np.isfinite(efficiency)) and wavelength[0] > 0.0
            and np.all(np.diff(wavelength) > 0.0) and np.all((0.0 <= efficiency) & (efficiency <= 1.0))
            and np.any(efficiency > 0.0)
        )
        if not valid:
            raise ValueError("Pass ordered wavelengths and physical quantum efficiencies")
        object.__setattr__(self, "wavelength_nm", tuple(wavelength))
        object.__setattr__(self, "efficiency", tuple(efficiency))

    def __call__(self, wavelength):
        return np.interp(wavelength, self.wavelength_nm, self.efficiency, left=0.0, right=0.0)
