"""Curved primary and secondary-electron light reflected once by blacksheet.

The primary illumination resolves fine wall patches. Electron illumination uses the inherited grouped surface. Both
share the detector's receiving operator and optical constants. Multiple reflections are outside this model.

Positive two-node quadrature matching four moments in each time bin.

The first four raw moments define a two-point positive measure. Increasing bins refines the time distribution without
changing its total light.
"""

from licketyfit import NATIVE_INITIALIZER

from pathlib import Path
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import numpy as np
from ...detectors.reflection_surfaces import fine_surface
from .wall_illumination import geometry, illuminate_tree, refine_path
from ..secondary_electrons.electron_backend import pointer
from numba import njit
if not NATIVE_INITIALIZER:

    @njit(cache=True)
    def histogram_with_moments(illumination, incident, transfer, offset, tmin, tmax, bins):
        """Positive two-node quadrature matching each time bin's first 4 moments."""
        ns, npatch = illumination.shape
        na = transfer.shape[0]
        moments = np.zeros((4, bins, na))
        width = max(tmax - tmin, 1e-12) / bins
        # Angular modes leave most source-patch pairs empty. Keep the original row-major addition order, but visit only
        # pairs carrying light.
        source, patch = np.nonzero(illumination > 0)
        for i in range(na):
            for k in range(len(source)):
                s, p = source[k], patch[k]
                weight = illumination[s, p] * transfer[i, p]
                if weight <= 0:
                    continue
                time = incident[s, p] + offset[i, p]
                b = min(max(int((time - tmin) / width), 0), bins - 1)
                value = time - (tmin + (b + 0.5) * width)
                moments[0, b, i] += weight
                moments[1, b, i] += weight * value
                moments[2, b, i] += weight * value * value
                moments[3, b, i] += weight * value * value * value
        mass, moment = gaussian_nodes(moments, tmin, tmax)
        return mass, moment, moments

    @njit(cache=True)
    def gaussian_nodes(moments, tmin, tmax):
        """Convert four positive raw moments into the same two time nodes."""
        bins, na = moments.shape[1:]
        width = max(tmax - tmin, 1e-12) / bins
        mu = np.zeros((2 * bins, na))
        mt = np.zeros_like(mu)
        for b in range(bins):
            for i in range(na):
                mass = moments[0, b, i]
                if mass <= 0:
                    continue
                mean = moments[1, b, i] / mass
                second = moments[2, b, i] / mass
                variance = max(second - mean * mean, 0.0)
                origin = tmin + (b + 0.5) * width
                if variance <= 1e-20 * max(1.0, width * width):
                    mu[2 * b, i] = mass
                    mt[2 * b, i] = mass * (origin + mean)
                    continue
                third = moments[3, b, i] / mass - 3 * mean * second + 2 * mean * mean * mean
                skew = third / variance
                gap = np.sqrt(skew * skew + 4 * variance)
                lower = 0.5 * (skew - gap)
                upper = 0.5 * (skew + gap)
                left = mass * upper / gap
                right = mass - left
                mu[2 * b, i] = left
                mu[2 * b + 1, i] = right
                mt[2 * b, i] = left * (origin + mean + lower)
                mt[2 * b + 1, i] = right * (origin + mean + upper)
        return mu, mt

@njit(cache=True)
def gaussian_histogram(illumination, incident, transfer, offset, tmin, tmax, bins):
    if NATIVE_INITIALIZER:
        """Positive two-node quadrature matching each time bin's first 4 moments."""
        ns, npatch = illumination.shape
        na = transfer.shape[0]
        moments = np.zeros((4, bins, na))
        width = max(tmax - tmin, 1e-12) / bins
        for i in range(na):
            for s in range(ns):
                for p in range(npatch):
                    weight = illumination[s, p] * transfer[i, p]
                    if weight <= 0:
                        continue
                    time = incident[s, p] + offset[i, p]
                    b = min(max(int((time - tmin) / width), 0), bins - 1)
                    value = time - (tmin + (b + 0.5) * width)
                    moments[0, b, i] += weight
                    moments[1, b, i] += weight * value
                    moments[2, b, i] += weight * value * value
                    moments[3, b, i] += weight * value * value * value
        mu = np.zeros((2 * bins, na))
        mt = np.zeros_like(mu)
        for b in range(bins):
            for i in range(na):
                mass = moments[0, b, i]
                if mass <= 0:
                    continue
                mean = moments[1, b, i] / mass
                second = moments[2, b, i] / mass
                variance = max(second - mean * mean, 0.0)
                origin = tmin + (b + 0.5) * width
                if variance <= 1e-20 * max(1.0, width * width):
                    mu[2 * b, i] = mass
                    mt[2 * b, i] = mass * (origin + mean)
                    continue
                third = moments[3, b, i] / mass - 3 * mean * second + 2 * mean * mean * mean
                skew = third / variance
                gap = np.sqrt(skew * skew + 4 * variance)
                lower = 0.5 * (skew - gap)
                upper = 0.5 * (skew + gap)
                left = mass * upper / gap
                right = mass - left
                mu[2 * b, i] = left
                mu[2 * b + 1, i] = right
                mt[2 * b, i] = left * (origin + mean + lower)
                mt[2 * b + 1, i] = right * (origin + mean + upper)
        return mu, mt
    else:
        """The original two-array interface for callers that need no reverse pass."""
        mass, moment, _ = histogram_with_moments(illumination, incident, transfer, offset, tmin, tmax, bins)
        return mass, moment

def returned_time_bounds(light, time, geometry):
    """Allow empty return channels to retain a finite clock grid."""
    live = light > 0.0
    if not live.any():
        return 0.0, 1.0
    lower = float(np.min(np.where(live, time + geometry.minimum_delay_ns[None], np.inf)))
    upper = float(np.max(np.where(live, time + geometry.maximum_delay_ns[None], -np.inf)))
    return lower, upper

class CurvedReflection:
    def __init__(self, optics):
        self.optics = optics
        self.grouped = optics.reference[True].reflection.transfer
        self.fine = {}
        native = Path(__file__).resolve().parents[2] / "numerics/native"
        library = optics.compiler.load(native / "wall_charge.cpp")
        if library is None:
            raise RuntimeError("Sparse wall transport requires the Fir native runtime")
        self.transport = library.lf_sparse_wall_charge
        self.transport.restype = ctypes.c_int
        self.transport.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6

    def fine_geometry(self, factor):
        """Cache immutable float64 receiving matrices by their physical inputs.

        A file lock and atomic directory rename let separate fit workers share the large matrices. Cache data never
        contains event observations.
        """
        if factor in self.fine:
            return self.fine[factor]
        layout, profile = self.optics.layout, self.optics.profile
        if not profile.processes.reflection:
            grouped = self.grouped
            position = grouped.position_mm
            result = dict(
                position=position, normal=grouped.outward_normal, area=grouped.area_mm2,
                transfer=np.ascontiguousarray(grouped.receiver_transfer, dtype=float),
                delay=np.ascontiguousarray(grouped.receiver_delay_ns, dtype=float),
                source_major=np.ascontiguousarray(grouped.transfer, dtype=float), tree=geometry(position)
            )
            self.fine[factor] = result
            return result
        position, normal, area, _, _ = fine_surface(
            layout.reflection_prism, layout.openings, tangent_cells=10 * factor, vertical_cells=36 * factor,
            cap_divisions=10 * factor
        )
        receiver, receiver_normal = layout.position_mm, layout.inward_normal
        optics = profile.reflection_optics
        radius = profile.aperture_mm
        spectral = (optics.spectral_coefficient * profile.blacksheet_bsrff / optics.reference_bsrff)
        identity = hashlib.sha256(
            json.dumps(
                dict(
                    version=1, factor=factor, radius=radius, spectral=spectral, absorption=optics.absorption_length_mm,
                    group_index=optics.group_index, acceptance=profile.acceptance.array().tolist()
                ), sort_keys=True
            ).encode()
        )
        for array in (position, normal, area, receiver, receiver_normal):
            identity.update(np.ascontiguousarray(array).tobytes())
        cache = self.optics.compiler.directory.parent / "wall"
        cache.mkdir(parents=True, exist_ok=True)
        key = identity.hexdigest()
        target = cache / key
        with (cache / (key + ".lock")).open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                temporary = cache / (key + ".tmp." + str(os.getpid()))
                temporary.mkdir(exist_ok=False)
                try:
                    shape = (len(receiver), len(position))
                    transfer = np.lib.format.open_memmap(
                        temporary / "transfer.npy", mode="w+", dtype=float, shape=shape
                    )
                    delay = np.lib.format.open_memmap(temporary / "delay.npy", mode="w+", dtype=float, shape=shape)
                    for name in ("transfer.npy", "delay.npy"):
                        with (temporary / name).open("r+b") as stream:
                            os.posix_fallocate(stream.fileno(), 0, (temporary / name).stat().st_size)
                    angular = profile.acceptance
                    for lower in range(0, len(position), 64):
                        upper = min(lower + 64, len(position))
                        displacement = receiver[None] - position[lower:upper, None]
                        distance = np.linalg.norm(displacement, axis=2)
                        direction = displacement / distance[:, :, None]
                        outgoing = np.maximum(np.einsum("fmi,fi->fm", direction, -normal[lower:upper]), 0.0)
                        facing = -np.einsum("fmi,mi->fm", direction, receiver_normal)
                        solid_angle = (2 * math.pi * (1 - distance / np.sqrt(distance * distance + radius * radius)))
                        cosine = np.clip(facing, 0.0, 1.0)
                        power = cosine**angular.exponent
                        acceptance = (
                            angular.low + (angular.high - angular.low) * (power / (power + angular.half_power))
                        ) / angular.normalization
                        probability = (
                            outgoing / math.pi * solid_angle / (math.pi * radius * radius) * acceptance * spectral
                        )
                        probability *= np.exp(-distance / optics.absorption_length_mm)
                        probability[facing <= 0.0] = 0.0
                        transfer[:, lower:upper] = probability.T
                        delay[:, lower:upper] = (distance * optics.group_index / 299.792458).T
                    transfer.flush()
                    delay.flush()
                    del transfer, delay
                    temporary.rename(target)
                except BaseException:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
        # Slurm's temporary directory is local to this allocation. All fit workers can share its page cache without
        # repeatedly reading the network filesystem. The files contain detector geometry only.
        local_root = os.environ.get("SLURM_TMPDIR")
        if profile.name == "IWCD" and local_root:
            local_cache = Path(local_root) / "licketyfit_wall"
            local_cache.mkdir(exist_ok=True)
            local_target = local_cache / key
            with (local_cache / (key + ".lock")).open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not local_target.exists():
                    temporary = local_cache / (key + ".tmp." + str(os.getpid()))
                    try:
                        shutil.copytree(target, temporary)
                        temporary.rename(local_target)
                    finally:
                        shutil.rmtree(temporary, ignore_errors=True)
            target = local_target
        transfer = np.load(target / "transfer.npy", mmap_mode="r")
        delay = np.load(target / "delay.npy", mmap_mode="r")
        # The common IWCD matrices are small enough to retain in memory. A private array prevents repeated
        # network-backed page faults while fitting. Fine diagnostic grids keep their original mapped storage.
        if profile.name == "IWCD" and factor == 1 and not local_root:
            transfer, delay = transfer.copy(), delay.copy()
        result = dict(
            position=position, normal=normal, area=area, transfer=transfer, delay=delay,
            source_major=np.ascontiguousarray(transfer.T), tree=geometry(position)
        )
        self.fine[factor] = result
        return result

    def primary(self, model, path, *, factor=1, subdivisions=2, sigma_cut=12.0, tail_fraction=1e-18):
        static = self.fine_geometry(factor)
        covariance = model.paths.covariance_on_path(model.fixed, path)
        refined, covariance = refine_path(path, covariance, subdivisions)
        optical = self.optics.profile.reflection_optics
        norm = model.track.intensity * self.optics.seed_material.primary_normalization
        moments, _, _ = ((
            illuminate_tree(
                static["position"], static["normal"], static["area"], refined["s"], refined["position"],
                refined["tangent"], refined["cos_cherenkov"], refined["frank_tamm"], refined["particle_time_ns"],
                covariance, model.fixed["e1"], model.fixed["e2"], norm, 60.0, optical.absorption_length_mm,
                self.grouped.group_time_per_mm, True, *static["tree"], sigma_cut
            )
        ) if NATIVE_INITIALIZER else (
            illuminate_tree(
                static["position"], static["normal"], static["area"], refined["s"], refined["position"],
                refined["tangent"], refined["cos_cherenkov"], refined["frank_tamm"], refined["particle_time_ns"],
                covariance, model.fixed["e1"], model.fixed["e2"], norm, 60.0, optical.absorption_length_mm,
                self.grouped.group_time_per_mm, True, *static["tree"], sigma_cut,
                albedo_start=static.get("albedo_start", -1), albedo_table=static.get("albedo_table"),
                albedo_stride=static.get("albedo_stride", 0)
            )
        ))
        total = np.ascontiguousarray(moments[0])
        mean_time = np.divide(moments[1], total, out=np.zeros_like(total), where=total > 0.0)
        keep = total > 0.0
        order = np.argsort(total, kind="stable")
        keep[order[np.cumsum(total[order]) <= tail_fraction * total.sum()]] = False
        selected = np.ascontiguousarray(np.flatnonzero(total > 0.0), dtype=np.int64)
        flags = np.ascontiguousarray(keep, dtype=np.uint8)
        count = len(self.optics.layout.position_mm)
        charge, omitted = np.empty(count), np.empty(count)
        status = self.transport(
            count, len(total), len(selected),
            *map(pointer, (selected, flags, total, static["source_major"], charge, omitted))
        )
        if status:
            raise RuntimeError(f"Wall charge transport failed: {status}")
        if "separate_timing" in static:
            # The same illumination produces both orders. Keep one
            # spatial quadrature and the original all-order charge.
            mass, clock = static["separate_timing"]
            static = dict(static, transfer=mass, delay=clock, integrated_transfer=static["transfer"])
            total, mean_time, keep = [np.tile(column, 2) for column in (total, mean_time, keep)]
        return charge, total, mean_time, keep, omitted, static

    def electron_timing(self, light, time, active, *, bins=128, cache_moments=False, readout=None):
        """Resolved electron-wall photons, either literal or moment compressed."""
        grouped = self.grouped
        if NATIVE_INITIALIZER:
            transfer = np.ascontiguousarray(grouped.receiver_transfer[active])
            delay = np.ascontiguousarray(grouped.receiver_delay_ns[active])
        else:
            if readout is not None and getattr(readout, "fast_return_timing", False):
                from .selected_return_timing import receiver_rows

                transfer = receiver_rows(grouped.receiver_transfer, active)
                delay = receiver_rows(grouped.receiver_delay_ns, active)
            else:
                transfer = np.ascontiguousarray(grouped.receiver_transfer[active])
                delay = np.ascontiguousarray(grouped.receiver_delay_ns[active])
        if (bins == 0):
            mass = (light[:, :, None] * transfer.T[None]).reshape(-1, len(active))
            times = (time[:, :, None] + delay.T[None]).reshape(-1, len(active))
            if NATIVE_INITIALIZER:
                return np.ascontiguousarray(mass), np.ascontiguousarray(times)
            else:
                result = np.ascontiguousarray(mass), np.ascontiguousarray(times)
                return (*result, None) if cache_moments else result
        lower, upper = returned_time_bounds(light, time, grouped)
        if NATIVE_INITIALIZER:
            mass, moment = gaussian_histogram(light, time, transfer, delay, lower, upper, bins)
        else:
            if (
                readout is not None and getattr(readout, "fast_return_timing", False)
                and hasattr(self, "return_timing_plan")
            ):
                from .factorized_return_timing import pack

                return pack(self.return_timing_plan, light, time, lower, upper, bins, readout, active)
            if readout is not None:
                from ..secondary_electrons.electron_timing import pack

                return pack(light, time, transfer, delay, lower, upper, bins, readout, active)
            mass, moment, moments = histogram_with_moments(light, time, transfer, delay, lower, upper, bins)
        times = np.divide(moment, mass, out=np.full_like(moment, np.inf), where=mass > 0.0)
        if NATIVE_INITIALIZER:
            return np.ascontiguousarray(mass), np.ascontiguousarray(times)
        else:
            result = np.ascontiguousarray(mass), np.ascontiguousarray(times)
            return (*result, moments) if cache_moments else result
