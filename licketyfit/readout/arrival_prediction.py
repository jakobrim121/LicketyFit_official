"""The optical model's source-resolved input to the timing likelihood."""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ArrivalPrediction:
    """Unnormalized optical source masses and arrival times, in nanoseconds.

    ``base_mass`` and ``base_time`` have shape (source, active PMT). Sources include direct muon light, electron light,
    and molecular scattering. ``pe_scale`` converts these masses into the same PE means used for charge.

    Reflection is a separate measure: incident light on surface patches is multiplied by a static patch-to-PMT transfer
    matrix. A missing reflection field means zero reflected light. Arrays are shared by local variations and must not be
    modified after constructing a prediction.
    """

    active: np.ndarray
    base_mass: np.ndarray
    base_time: np.ndarray
    pe_scale: float
    reflection_mass: np.ndarray | None = None
    reflection_time: np.ndarray | None = None
    reflection_transfer: np.ndarray | None = None
    reflection_flight_time: np.ndarray | None = None
    reflection_minimum_delay: np.ndarray | None = None
    reflection_maximum_delay: np.ndarray | None = None

    @property
    def reflection_arrays(self):
        return (self.reflection_mass, self.reflection_time, self.reflection_transfer, self.reflection_flight_time)
