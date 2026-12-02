"""Event response for the frozen straight-track initialization model.

Charge uses the detector's compound SPE response. Timing uses the supplied fractional-count approximation with 24
reflected-arrival bins. The refined fit instead uses the integer-count law in ``event_response.py``.
"""

import numpy as np
from ..detectors.transit_time import prepare_observations
from .event_response import ObservedResponse
from .seed_timing import seed_timing_nll, seed_time_scan

class SeedResponse(ObservedResponse):
    def __init__(self, charge, times, prompt_bounds, settings, compiler=None, *, charge_workspace=None):
        super().__init__(charge, times, prompt_bounds, settings, compiler, charge_workspace=charge_workspace)
        self.active = np.ascontiguousarray(np.flatnonzero(self.charge > 0.0), dtype=np.int32)
        self.observations = prepare_observations(
            self.charge, self.times, self.active, settings.digitizer_output_factor, settings.timing_model
        )
        self.prepared = {}

    def _source_arguments(self, prediction):
        key = id(prediction)
        if key not in self.prepared:
            if not np.array_equal(prediction.active, self.active):
                raise ValueError("Seed timing support differs from observed charge support")
            # Both accelerated responses use PMT-major transfer arrays. The older, unaccelerated PMT class used the
            # opposite convention. Check dimensions before handing arrays to unchecked kernels.
            source_shape = prediction.base_mass.shape
            transfer_shape = (len(self.active), len(prediction.reflection_mass))
            if (
                len(source_shape) != 2 or source_shape[1] != len(self.active)
                or prediction.base_time.shape != source_shape or prediction.reflection_transfer.shape != transfer_shape
                or prediction.reflection_flight_time.shape != transfer_shape
            ):
                raise ValueError("Seed source and receiver dimensions disagree")
            arguments = (
                np.ascontiguousarray(prediction.base_mass, dtype=np.float64),
                np.ascontiguousarray(prediction.base_time,
                                     dtype=np.float64), prediction.reflection_mass, prediction.reflection_time,
                np.ascontiguousarray(prediction.reflection_transfer, dtype=np.float32),
                np.ascontiguousarray(prediction.reflection_flight_time, dtype=np.float32),
                prediction.reflection_minimum_delay, prediction.reflection_maximum_delay, 24
            )
            if len(self.prepared) >= 128:
                self.prepared.pop(next(iter(self.prepared)))
            # Retain the prediction so its object ID cannot be reused.
            self.prepared[key] = prediction, arguments
        return self.prepared[key][1]

    def timing_nll(self, prediction, *, time_shift=0.0):
        settings = self.settings
        charge, times, precision = self.observations
        return float(
            seed_timing_nll(
                *self._source_arguments(prediction), charge, np.ascontiguousarray(times - float(time_shift)), precision,
                settings.digitizer_output_factor, self.prompt_lower - float(time_shift),
                self.prompt_upper - float(time_shift), prediction.pe_scale, settings.reflection_occupancy_mixture,
                settings.direct_support_pe
            )
        )

    def time_scan(self, prediction, shifts):
        settings = self.settings
        return seed_time_scan(
            *self._source_arguments(prediction), *self.observations, np.ascontiguousarray(shifts, dtype=np.float64),
            settings.digitizer_output_factor, self.prompt_lower, self.prompt_upper, prediction.pe_scale,
            settings.reflection_occupancy_mixture, settings.direct_support_pe
        )
