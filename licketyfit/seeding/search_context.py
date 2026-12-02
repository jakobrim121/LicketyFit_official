"""Explicit event-local services used by both seed proposal strategies."""

from .objective import SeedObjective
from .block_search import StepSizes
from ..io.fit_result import straight_estimates

class SeedSearch:
    def __init__(self, optics, response, *, time_limits=(-10.0, 15.0), energy_screen=None, range_material=None):
        self.optics, self.response = optics, response
        self.layout, self.profile = optics.layout, optics.profile
        self.detector = optics.layout.water
        # Recovery in the supplied fitter expresses range in the final material curve while keeping the seed's optical
        # approximation.
        self.material = (optics.seed_material if range_material is None else range_material)
        self.charge, self.times = response.charge, response.times
        self.time_limits = time_limits
        self.energy_screen = energy_screen
        self.broad_steps = StepSizes(225.0, 225.0, 0.25, 250.0, 0.20)
        self.exact_steps = StepSizes(50.0, 50.0, 0.02, 100.0, 0.10)

    def objective(self, chart, *, charge_only=False):
        return SeedObjective(
            self.optics, self.response, chart, charge_only=charge_only, time_limits=self.time_limits,
            range_material=self.material
        )

    def range_limits(self):
        return 0.0, float(self.material.visible_range_mm[-1])

    def estimates(self, values, chart):
        return straight_estimates(values, chart, self.detector, self.material)
