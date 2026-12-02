"""PMT-specific first-digit transit-time spread, in nanoseconds.

The WCSim SK-I digitizer evaluates TTS using charge before its 0.985 output factor. R12199-02 (IWCD) and R14374-WCTE
have different measured response laws. These laws are detector settings, not muon or electron emission physics.
"""

from dataclasses import dataclass

import numpy as np

WCTE_CHARGE_PE = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
WCTE_RESOLUTION_NS = np.array([
    1.1654, 0.61088, 0.4186, 0.32532, 0.26484, 0.23084, 0.20969, 0.19297, 0.17716, 0.17046, 0.15455, 0.1427, 0.13699,
    0.13229
], dtype=np.float64)

@dataclass(frozen=True)
class TransitTimeCalibration:
    """Time spread versus recorded charge for a calibrated detector readout."""

    charge_pe: tuple[float, ...]
    sigma_ns: tuple[float, ...]

    def __post_init__(self):
        charge, width = np.asarray(self.charge_pe, dtype=float), np.asarray(self.sigma_ns, dtype=float)
        if (
            charge.ndim != 1 or len(charge) < 2 or width.shape != charge.shape or not np.all(np.isfinite(charge))
            or not np.all(np.isfinite(width)) or charge[0] < 0.0 or np.any(np.diff(charge) <= 0.0)
            or np.any(width <= 0.0)
        ):
            raise ValueError("Invalid measured PMT timing calibration")
        object.__setattr__(self, "charge_pe", tuple(charge))
        object.__setattr__(self, "sigma_ns", tuple(width))

def sigma_ns(charge, output_factor=0.985, model="wcte_r14374"):
    charge = np.asarray(charge, dtype=np.float64)
    if isinstance(model, TransitTimeCalibration):
        return np.interp(charge, model.charge_pe, model.sigma_ns)
    if model == "iwcd_r12199":
        input_charge = np.maximum(charge / float(output_factor), 0.5)
        return np.maximum(0.58, 0.5 * (0.33 + np.sqrt(1.890 / input_charge)))
    if model == "wcte_r14374":
        input_charge = np.clip(charge / float(output_factor), 0.5, 4.0)
        resolution = np.interp(input_charge, WCTE_CHARGE_PE, WCTE_RESOLUTION_NS)
        return np.sqrt(1.5**2 + resolution**2) / 2.355
    raise ValueError(f"Unknown PMT timing response: {model!r}")

def prepare_observations(charge, times, active, output_factor, model):
    """Select active PMTs and remove unavailable times from timing only.

    Charge likelihood still sees their measured charge. Re-indexing the small active arrays is deliberate: caching
    writable arrays by object ID is unsafe.
    """
    indices = np.ascontiguousarray(active, dtype=np.int32)
    selected_charge = np.ascontiguousarray(np.asarray(charge, dtype=np.float64)[indices])
    selected_times = np.ascontiguousarray(np.asarray(times, dtype=np.float64)[indices])
    valid = np.isfinite(selected_times)
    selected_charge = np.where(valid, selected_charge, 0.0)
    selected_times = np.where(valid, selected_times, 0.0)
    sigma = sigma_ns(selected_charge, output_factor, model)
    inverse_sigma = np.divide(1.0, sigma, out=np.zeros_like(sigma), where=np.isfinite(sigma) & (sigma > 0.0))
    return (selected_charge, selected_times, np.ascontiguousarray(inverse_sigma, dtype=np.float64))
