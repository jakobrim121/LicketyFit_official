"""Batched charge and first-arrival likelihood for positive electron brightness.

Timing atoms are prepared once for an optical hypothesis. A positive polynomial then evaluates many amplitudes cheaply.
Each result carries a bound on discarded mass and rounding; an excessive bound triggers literal evaluation with every
electron-wall atom retained.
"""

from licketyfit import NATIVE_INITIALIZER

import ctypes
import numpy as np
from ..detectors.transit_time import prepare_observations
from ..physics.secondary_electrons.electron_backend import pointer
from ..optics.physical_light import PhysicalLight
from .gaussian_timing import GAUSSIAN_SHAPE
from .empty_charge_sum import ZeroChargeMoments

class AmplitudeKernels:
    def __init__(self, compiler):
        integer, address, real, large = (ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_int64)
        signatures = {
            "prepare": (
                "amplitude_prepare.cpp", "lf_continuous_wall_prepare",
                [integer] * 7 + [address] * (12 if NATIVE_INITIALIZER else 13) + [real] * 4 + [address, integer] +
                [address] * 3 + [large, address, address, address]
            ),
            "polynomial": (
                "amplitude_polynomial.cpp", "lf_poly_prepare",
                [integer] * 3 + [large] + [address] * 5 + [real] * 2 + [address] * 5
            ),
            "evaluate": (
                "amplitude_polynomial.cpp", "lf_poly_evaluate",
                [integer] * 4 + [large] + [address] * 13 + [real] * 6 + [integer] + [address] * 3
            ),
            "exact": (
                "amplitude_exact.cpp", "lf_tail_evaluate",
                [integer] * 3 + [large] + [address] * 7 + [real] * 4 + [integer, address, address]
            ),
            "pullback": (
                "amplitude_pullback.cpp", "lf_selected_pullback",
                [integer] * 4 + [large] + [address] * 13 + [real] * 5 + [integer] + [address] * 7
            ),
            "moments": (
                "arrival_moments.cpp", "lf_first_arrival_metric",
                [integer] * 3 + [address] * 6 + [real] * 3 + [address] * 3
            ),
            "mean_derivative": (
                "arrival_moments.cpp", "lf_navigation_response",
                [integer] * 4 + [address] * 6 + [real] * 3 + [address] * 5
            ),
            "navigation_prepare": (
                "arrival_moments.cpp", "lf_navigation_prepare",
                [integer] * 3 + [address] * 6 + [real] * 3 + [address] * 5
            ),
            "navigation_contract": ("arrival_moments.cpp", "lf_navigation_contract", [integer] * 3 + [address] * 9),
            "charge": (
                "charge_amplitudes.cpp", "lf_charge_amplitudes",
                [integer] * 3 + [address] * 3 + [real] * 2 + [address] * 4
            )
        }
        for name, (filename, symbol, signature) in signatures.items():
            function = compiler.function(filename, signature, symbol=symbol)
            setattr(self, name, function)

class AmplitudeLikelihood:
    degree = 256
    maximum_polynomial_amplitude = 2.0
    tolerance = 1e-9

    def __init__(self, light, kernels, *, threshold=1e-16, exact=False):
        self.light, self.model, self.event, self.kernels = (light, light.model, light.event, kernels)
        self.raw_charge, self.delta, self.norm = (light.raw_charge, light.delta, light.norm)
        self.threshold, self.exact = threshold, exact
        self.replay = None
        self.prepare_timing()
        self.polynomial_ready = False
        self.last_error = None
        self.empty_charge = None

    def prepare_timing(self):
        light, model, event = self.light, self.model, self.event
        settings = event.settings
        active = model.active
        q, observed, inverse_sigma = prepare_observations(
            event.charge, event.times, active, settings.digitizer_output_factor, settings.timing_model
        )
        if getattr(event, "requires_all_source_channels", False):
            # Empty selected channels still need their out-of-window photons.
            q = np.maximum(q, 1.0)
        charge = event.charge_workspace
        self.response = np.ascontiguousarray(charge.response[active])
        self.charge_bounds = np.ascontiguousarray(charge.charge_bounds[active], dtype=np.int64)
        self.na = len(active)
        wall_charge, total, incident, keep, omitted, static = light.primary_wall
        self.reflected = np.ascontiguousarray(np.stack((wall_charge[active], light.electron_wall_charge[active])))
        self.relocation = np.ascontiguousarray(np.stack((omitted[active], inverse_sigma / np.sqrt(2 * np.pi))))
        indices = np.ascontiguousarray(np.flatnonzero(keep), dtype=np.int64)
        active = np.ascontiguousarray(active, dtype=np.int64)
        bins = light.primary_timing_bins
        if not NATIVE_INITIALIZER:
            mass, arrival, tail = light.mu, light.times, self.relocation[0]
            frozen_primary = None
            if getattr(light, "frozen_background", False):
                from .background_arrivals import primary_arrivals

                frozen_primary, frozen_time = primary_arrivals(self, active, observed, inverse_sigma)
                mass = np.ascontiguousarray(np.concatenate((mass, frozen_primary)))
                arrival = np.ascontiguousarray(np.concatenate((arrival, frozen_time - light.background.t0 + light.t0)))
                indices, tail = np.empty(0, np.int64), np.zeros(self.na)
        capacity = self.na * (len(light.mu if NATIVE_INITIALIZER else mass) + max(len(indices), 2 * bins) + 3)
        self.offsets = np.empty(self.na + 1, dtype=np.int64)
        self.totals = np.empty((5, self.na))
        packed = np.empty((9, capacity))
        self.primary_bins = np.zeros((9, self.na, bins))
        used, statistics = np.zeros(1, np.int64), np.zeros(3, np.int64)
        status = self.kernels.prepare(
            len(light.mu if NATIVE_INITIALIZER else mass), self.na, len(total), len(indices), light.start, light.stop,
            bins,
            *map(
                pointer, (((
                    light.mu, light.times, total, np.ascontiguousarray(incident), static["transfer"], static["delay"],
                    active, indices, self.relocation[0], q, observed, inverse_sigma
                )) if NATIVE_INITIALIZER else ((
                    mass, arrival, total, np.ascontiguousarray(incident), static["transfer"], static["delay"], active,
                    indices, tail, q, observed, inverse_sigma, np.ascontiguousarray(event.charge[active])
                )))
            ), event.prompt_lower, event.prompt_upper, self.threshold, light.t0, pointer(GAUSSIAN_SHAPE),
            len(GAUSSIAN_SHAPE), pointer(self.offsets), pointer(self.totals), pointer(packed), capacity, pointer(used),
            pointer(statistics), pointer(self.primary_bins)
        )
        if status:
            raise RuntimeError(f"Amplitude timing preparation failed: {status}")
        if not NATIVE_INITIALIZER:
            if frozen_primary is not None:
                # These cached atoms remain reflected occupancy even though the packer received them through its
                # fixed-source input array.
                self.totals[2] -= frozen_primary.sum(0)
        # Electron wall photons scale with amplitude but retain reflected occupancy, rather than contributing to the
        # direct-light gate.
        self.totals[3] -= light.electron_wall_charge[active]
        if self.totals[3].min() < -1e-8:
            raise ValueError("Negative direct-electron occupancy")
        self.packed = np.ascontiguousarray(packed[:, :used[0]])

    def charge_many_direct(self, amplitudes):
        a = np.ascontiguousarray(amplitudes, dtype=float)
        workspace = self.event.charge_workspace
        out = np.empty(len(a))
        status = self.kernels.charge(
            len(a), len(self.raw_charge), workspace.count_cap, *map(pointer, (a, self.raw_charge, self.delta)),
            self.norm, self.model.charge_floor,
            *map(pointer, (workspace.packed, workspace.charge_bounds, workspace.bounds, out))
        )
        if status:
            return np.array([self.event.charge_nll(self.light.charge_mean(value)) for value in a])
        return out

    def charge_many(self, amplitudes):
        if self.empty_charge is None and len(amplitudes) >= 64:
            self.empty_charge = ZeroChargeMoments(self)
        if self.empty_charge is not None:
            return self.empty_charge.evaluate(amplitudes)
        return self.charge_many_direct(amplitudes)

    def prepare_polynomial(self):
        size = self.degree + 1
        self.full_degree = np.full(self.na, -1, dtype=np.int64)
        self.electron_degree = self.full_degree.copy()
        self.charge_coefficients = np.zeros((self.na, size))
        self.time_coefficients = np.zeros((self.na, 3, size))
        self.maximum_density = np.zeros(self.na)
        status = self.kernels.polynomial(
            self.na, self.response.shape[1] - 1, self.degree, self.packed.shape[1],
            *map(pointer, (self.offsets, self.totals, self.packed, self.response, self.charge_bounds)), self.norm,
            self.maximum_polynomial_amplitude,
            *map(
                pointer, (
                    self.full_degree, self.electron_degree, self.charge_coefficients, self.time_coefficients,
                    self.maximum_density
                )
            )
        )
        if status:
            raise RuntimeError(f"Amplitude polynomial preparation failed: {status}")
        self.polynomial_ready = True

    def nll_many(self, amplitudes):
        a = np.ascontiguousarray(amplitudes, dtype=float).reshape(-1)
        out, error = np.empty(len(a)), np.empty(len(a))
        event, settings = self.event, self.event.settings
        if self.exact:
            status = self.kernels.exact(
                len(a), self.na, self.response.shape[1] - 1, self.packed.shape[1],
                *map(
                    pointer,
                    (a, self.offsets, self.totals, self.packed, self.response, self.charge_bounds, self.reflected)
                ), self.norm, event.prompt_lower, event.prompt_upper, settings.direct_support_pe,
                int(settings.reflection_occupancy_mixture), pointer(out), pointer(error)
            )
        else:
            if not self.polynomial_ready:
                self.prepare_polynomial()
            statistics = np.zeros(2, np.int64)
            status = self.kernels.evaluate(
                len(a), self.na, self.response.shape[1] - 1, self.degree, self.packed.shape[1],
                *map(
                    pointer, (
                        a, self.full_degree, self.electron_degree, self.charge_coefficients, self.time_coefficients,
                        self.maximum_density, self.totals, self.response, self.charge_bounds, self.reflected,
                        self.offsets, self.packed, self.relocation
                    )
                ), self.norm, event.prompt_lower, event.prompt_upper, settings.direct_support_pe, self.tolerance,
                self.maximum_polynomial_amplitude, int(settings.reflection_occupancy_mixture), pointer(out),
                pointer(error), pointer(statistics)
            )
        if status:
            raise RuntimeError(f"Amplitude timing evaluation failed: {status}")
        out += self.charge_many(a)
        bad = (error > self.tolerance) | ~np.isfinite(error)
        if np.any(bad):
            if self.threshold == 0.0:
                raise RuntimeError("Literal timing exceeds its numerical error bound")
            if self.replay is None:
                light = self.light
                full = PhysicalLight(
                    light.model, light.bends, light.loss, light.azimuth, light.source_coordinates, light.anchor,
                    light.fields, light.wall, t0=light.t0, literal=light.literal, electron_timing_bins=0,
                    retain_all_wall=True
                )
                self.replay = AmplitudeLikelihood(full, self.kernels, threshold=0.0, exact=True)
            out[bad] = self.replay.nll_many(a[bad])
        self.last_error = error
        return out

    def nll(self, amplitude):
        return float(self.nll_many([amplitude])[0])
