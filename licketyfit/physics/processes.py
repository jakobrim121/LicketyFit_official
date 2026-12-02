"""Independent switches for the optical, track, and delayed-light models."""

from dataclasses import dataclass

@dataclass(frozen=True)
class Processes:
    delta_electrons: bool = True
    mcs: bool = True
    reflection: bool = True
    photon_scattering: bool = True
    michel_electrons: bool = False

    def __post_init__(self):
        if any(type(value) is not bool for value in vars(self).values()):
            raise ValueError("Physics switches must be booleans")
