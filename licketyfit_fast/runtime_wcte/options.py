"""Validated fit settings shared by the launcher and its WCTE workers."""

from dataclasses import dataclass, field
import math

from licketyfit.physics.processes import Processes

@dataclass(frozen=True)
class FitOptions:
    particle: str = "muon"
    seeding: str = "general"
    interaction: str = "full_length"
    likelihood: str = "charge_time"
    fixed: dict = field(default_factory=dict)
    processes: Processes = Processes()
    cosmic: bool = False

    def __post_init__(self):
        if self.processes.michel_electrons:
            raise ValueError("WCTE has no qualified delayed-electron model. Set ENABLE_MICHEL_ELECTRONS = False.")
        choices = (
            (self.particle, ("muon", "pion", "kaon", "proton"), "FIT_PARTICLE"),
            (self.seeding, ("general", "beam"), "SEEDING_MODE"),
            (self.interaction, ("full_length", "absorption"), "INTERACTION_MODE"),
            (self.likelihood, ("charge_time", "charge_only", "timing_only"), "LIKELIHOOD_MODE"),
        )
        for value, allowed, name in choices:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")

        range_names = {"full_range_mm", "kinetic_energy_mev"}
        if self.interaction == "absorption":
            endpoint_names = range_names | {"visible_length_mm"}
        elif self.seeding == "beam":
            range_names = endpoint_names = {"length_mm"}
        else:
            range_names = endpoint_names = range_names | {"length_mm"}
        unbounded = {"x0_mm", "y0_mm", "z0_mm", "t0_ns"}
        if not isinstance(self.fixed, dict) or self.fixed.keys() - (unbounded | endpoint_names | {"direction"}):
            raise ValueError(
                f"FIXED_PARAMETERS keys for this mode are {', '.join(sorted(unbounded | endpoint_names | {'direction'}))}"
            )
        if self.cosmic:
            if (self.particle, self.seeding,
                self.interaction) != ("muon", "general", "full_length") or self.likelihood == "timing_only":
                raise ValueError("COSMIC requires a general full-length muon fit that includes charge")
            if self.fixed.keys() & {"x0_mm", "y0_mm", "z0_mm"}:
                raise ValueError(
                    "COSMIC compares freely fitted internal and boundary starts. Remove fixed vertex coordinates."
                )
        if len(self.fixed.keys() & range_names) > 1:
            raise ValueError("Fix at most one of length_mm, full_range_mm and kinetic_energy_mev")
        for name, value in self.fixed.items():
            values = value if name == "direction" else [value]
            if (
                not isinstance(values, (list, tuple)) or len(values) != (3 if name == "direction" else 1)
                or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
            ):
                raise ValueError(f"Invalid finite value for FIXED_PARAMETERS[{name!r}]")
            if name == "direction" and not any(values):
                raise ValueError("Fixed direction must be nonzero")
            if name in endpoint_names and value <= 0:
                raise ValueError(f"Fixed {name} must be positive")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["processes"] = Processes(**values.get("processes", {}))
        return cls(**values)
