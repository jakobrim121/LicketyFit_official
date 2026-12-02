"""The straight seed likelihood in seven local track coordinates.

Only event time can reuse a prediction without resolving geometry. The two small FIFO caches preserve that reuse while
bounding memory across the many trial poses considered by the seed optimizer. Keys retain the supplied 12-decimal
convention, including its deterministic tie behavior.
"""

import math
from dataclasses import replace
import numpy as np
from ..trajectory.straight_extent import resolve_range_clipped_track
from .time_profile import prediction_time_seed

class SeedObjective:
    def __init__(
        self, optics, response, chart, *, charge_only=False, starts_at_boundary=False, time_limits=(-10.0, 15.0),
        range_material=None
    ):
        self.optics, self.response, self.chart = optics, response, chart
        self.detector = optics.layout.water
        self.objective_mode = "charge_only" if charge_only else "charge_time"
        self.starts_at_boundary = bool(starts_at_boundary)
        self.time_limits = time_limits
        self.range_material = (optics.seed_material if range_material is None else range_material)
        self.cache, self.prediction_cache, self.charge_cache = {}, {}, {}
        self.frozen_molecular = None
        self.calls = self.evaluations = self.optical_evaluations = (self.invalid_evaluations) = 0

    def clear_caches(self):
        self.cache.clear()
        self.prediction_cache.clear()
        self.charge_cache.clear()

    @staticmethod
    def geometry_key(values):
        return tuple(round(float(values.get(name, 0.0)), 12) for name in ("x0", "y0", "z0", "dir_u", "dir_v", "length"))

    @classmethod
    def key(cls, values):
        return (*cls.geometry_key(values), round(float(values.get("t0", 0.0)), 12))

    @staticmethod
    def put(cache, key, value, maximum):
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > maximum:
            cache.pop(next(iter(cache)))

    def valid_time(self, clock):
        return math.isfinite(clock
                             ) and (self.time_limits is None or self.time_limits[0] <= clock <= self.time_limits[1])

    def predict(self, values):
        direction = self.chart.direction(values.get("dir_u", 0.0), values.get("dir_v", 0.0))
        if direction is None:
            return None
        length = float(values.get("length", math.nan))
        track = resolve_range_clipped_track(
            self.detector, [values[axis + "0"] for axis in "xyz"], direction, length,
            starts_at_boundary=self.starts_at_boundary, inset_mm=0.5, tolerance_mm=1e-6
        )
        if track is None or length > self.range_material.visible_range_mm[-1]:
            return None
        track = self.optics.track(track, refined=False, range_material=self.range_material)
        if (not math.isfinite(track.initial_energy_mev) or track.initial_energy_mev <= track.material.threshold_mev):
            return None
        if track.visible_length_mm > track.energy_range_mm + 1e-9:
            return None
        reference = self.optics.reference[False].predict(
            track, self.optics.cells(track, refined=False), self.response.active,
            pe_scale=self.optics.profile.seed_light_scale, need_times=self.objective_mode != "charge_only",
            frozen_molecular=self.frozen_molecular
        )
        self.optical_evaluations += 1
        scale = self.optics.profile.seed_light_scale
        if self.optics.profile.charge_normalization == "event_mean":
            total = float(np.sum(reference.charge))
            if not math.isfinite(total) or total <= 0.0:
                return None
            scale = float(np.sum(self.response.charge)) / total
        expected = np.maximum(reference.charge * scale, 1e-4)
        if np.any(~np.isfinite(expected)) or np.any(expected < 0.0):
            return None
        arrivals = (None if reference.arrivals is None else replace(reference.arrivals, pe_scale=scale))
        return expected, arrivals

    def charge_nll(self, geometry_key, prediction):
        if geometry_key not in self.charge_cache:
            self.put(self.charge_cache, geometry_key, self.response.charge_nll(prediction[0]), 128)
        return self.charge_cache[geometry_key]

    def __call__(self, values):
        self.calls += 1
        key = self.key(values)
        if key in self.cache:
            return float(self.cache[key])
        self.evaluations += 1
        clock = float(values.get("t0", 0.0))
        score = math.inf
        if self.objective_mode == "charge_only" or self.valid_time(clock):
            geometry_key = self.geometry_key(values)
            if geometry_key not in self.prediction_cache:
                self.put(self.prediction_cache, geometry_key, self.predict(values), 128)
            prediction = self.prediction_cache[geometry_key]
            if prediction is not None:
                score = float(self.charge_nll(geometry_key, prediction))
                if self.objective_mode != "charge_only":
                    score += self.response.timing_nll(prediction[1], time_shift=clock)
        if not math.isfinite(score):
            self.invalid_evaluations += 1
            score = math.inf
        self.put(self.cache, key, score, 4096)
        return score

    def evaluate_t0_many(self, values, clocks):
        shifts = np.ascontiguousarray(clocks, dtype=np.float64).reshape(-1)
        geometry_key = self.geometry_key(values)
        prediction = self.prediction_cache.get(geometry_key)
        if prediction is None:
            return np.array([self(dict(values, t0=float(clock))) for clock in shifts])
        scores = np.full(len(shifts), np.inf)
        pending = []
        for index, clock in enumerate(shifts):
            self.calls += 1
            key = self.key(dict(values, t0=float(clock)))
            if key in self.cache:
                scores[index] = self.cache[key]
                continue
            self.evaluations += 1
            if self.objective_mode != "charge_only" and not self.valid_time(float(clock)):
                self.invalid_evaluations += 1
                self.put(self.cache, key, math.inf, 4096)
            else:
                pending.append((index, key))
        if pending:
            indices = [index for index, _ in pending]
            charge = float(self.charge_nll(geometry_key, prediction))
            candidate = (
                np.full(len(indices), charge) if self.objective_mode == "charge_only" else
                (self.response.time_scan(prediction[1], shifts[indices]) + charge)
            )
            for (index, key), value in zip(pending, candidate, strict=True):
                score = float(value)
                if not math.isfinite(score):
                    self.invalid_evaluations += 1
                    score = math.inf
                self.put(self.cache, key, score, 4096)
                scores[index] = score
        return scores

    def timing_seed(self, values, limits):
        prediction = self.prediction_cache.get(self.geometry_key(values))
        if prediction is None or prediction[1] is None:
            return None
        return prediction_time_seed(prediction[1], self.response.charge, self.response.times, limits)
