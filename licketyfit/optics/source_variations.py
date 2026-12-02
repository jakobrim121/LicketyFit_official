"""Reuse one optical Jacobian for Fisher information and likelihood gradients.

Optical transport supplies the field and its derivative at the current track. Small symmetric changes of those fields
probe detector response without transporting photons again. The optimizer always evaluates an accepted candidate with
the full nonlinear track model.
"""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class LocalFields:
    """The optical fields and derivatives with respect to standardized bends.

    ``primary`` and ``electrons`` include all PMTs; resolved electron sources include only timing-active PMTs. Every
    derivative has a final bend axis. Missing electron-source arrays are allowed when electron light is off. The path
    also holds wavelength-resolved primary sources and derivatives.
    """

    primary: np.ndarray
    primary_time: np.ndarray
    primary_derivative: np.ndarray
    primary_time_derivative: np.ndarray
    electrons: np.ndarray
    electron_derivative: np.ndarray
    electron_sources: np.ndarray | None
    electron_times: np.ndarray | None
    electron_source_derivative: np.ndarray | None
    electron_time_derivative: np.ndarray | None
    path: dict

    def centre(self, predict):
        return predict(
            self.primary, self.primary_time, self.path, self.electrons, self.electron_sources, self.electron_times
        )

def response_variations(fields, predict, shift_primary_path, *, step=1e-5, retain_variants=True, centre=None):
    """Return ``(charge mean, charge Jacobian, centre, optional variants)``.

    ``predict`` assembles optical fields into a complete charge/timing prediction. Its first return value is the all-PMT
    charge mean. ``shift_primary_path`` varies wavelength-resolved primary fields only; it does not reintegrate the muon
    trajectory.

    Fisher calculations can discard the variants immediately. The gradient calculation retains them in ``[plus0, minus0,
    plus1, minus1, ...]`` order.
    """
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("The optical response step must be positive and finite")
    if centre is None:
        centre = fields.centre(predict)
    modes = fields.primary_derivative.shape[1]
    jacobian = np.empty((fields.primary.size, modes), dtype=np.float64)
    variants = []
    for mode in range(modes):
        plus_path = shift_primary_path(fields.path, mode, step)
        minus_path = shift_primary_path(fields.path, mode, -step)
        plus_primary = fields.primary + step * fields.primary_derivative[:, mode]
        plus_time = fields.primary_time + step * fields.primary_time_derivative[:, mode]
        minus_primary = fields.primary - step * fields.primary_derivative[:, mode]
        minus_time = (fields.primary_time - step * fields.primary_time_derivative[:, mode])
        plus_electrons = fields.electrons + step * fields.electron_derivative[:, mode]
        minus_electrons = fields.electrons - step * fields.electron_derivative[:, mode]
        if fields.electron_sources is None:
            plus_sources = minus_sources = plus_source_times = minus_source_times = None
        else:
            plus_sources = (fields.electron_sources + step * fields.electron_source_derivative[:, :, mode])
            minus_sources = (fields.electron_sources - step * fields.electron_source_derivative[:, :, mode])
            plus_source_times = (fields.electron_times + step * fields.electron_time_derivative[:, :, mode])
            minus_source_times = (fields.electron_times - step * fields.electron_time_derivative[:, :, mode])
        plus = predict(plus_primary, plus_time, plus_path, plus_electrons, plus_sources, plus_source_times)
        minus = predict(minus_primary, minus_time, minus_path, minus_electrons, minus_sources, minus_source_times)
        jacobian[:, mode] = (np.asarray(plus[0], dtype=np.float64) -
                             np.asarray(minus[0], dtype=np.float64)) / (2.0 * step)
        if retain_variants:
            variants.extend((plus, minus))
    return (np.ascontiguousarray(centre[0], dtype=np.float64), np.ascontiguousarray(jacobian), centre, variants)
