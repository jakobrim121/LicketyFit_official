"""Fast, approximate diffuse return light from the optical-module domes.

Each dome is a small set of spherical patches. The analytic module supplies escape probabilities and their
outgoing-angle distributions. Positive angular modes reuse the shared transport and derivative code. This approximation
retains one module encounter and a mean internal delay.

Adding these patches to the existing reflection operator reuses its primary and electron illumination, timing
integration, and complete source derivatives. No photon paths or event-dependent tables are built inside the minimizer.
"""

from dataclasses import replace
import json
import numpy as np
from .curved_reflection import CurvedReflection
from .wall_illumination import geometry

def dome_patches(layout, radial_order=2, azimuths=6):
    """Positive equal-angle quadrature on the part of each dome in the water."""
    opening, prism = layout.openings, layout.reflection_prism
    radius, cut = opening.radius_mm, opening.dome_cut_mm
    slots = np.asarray(layout.metadata.get("physical_module_slots", np.unique(layout.module_slot)))
    axis = np.asarray(opening.inward_axis)[slots]
    axis = axis / np.linalg.norm(axis, axis=1)[:, None]
    center = opening.location_mm[slots] + (opening.cylinder_height_mm - cut) * axis
    angle = prism.rotation_rad + 2 * np.pi * np.arange(prism.sides) / prism.sides
    planes = np.vstack(
        (np.column_stack((np.sin(angle), np.zeros(len(angle)), np.cos(angle))), [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])
    )
    bounds = np.r_[np.full(len(angle), prism.apothem_mm), prism.y_centre_mm + prism.height_mm / 2,
                   -prism.y_centre_mm + prism.height_mm / 2]
    # Integrate only the cap above its mounting wall. Merely discarding quadrature points behind the wall overestimates
    # a partly exposed cap.
    alignment = -axis @ planes.T
    depth = center @ planes.T - bounds
    exposed_cut = np.max(np.where(alignment > 0.99, depth / np.maximum(alignment, 0.99), cut), axis=1)
    lower = np.maximum(cut, exposed_cut) / radius
    if np.any(lower >= 1):
        raise ValueError("An optical module has no exposed dome cap")
    z, w = np.polynomial.legendre.leggauss(radial_order)
    cosine = lower[:, None] + (1 - lower[:, None]) * (z + 1) / 2
    cosine = np.repeat(cosine, azimuths, axis=1)
    phi = np.tile(2 * np.pi * (np.arange(azimuths) + 0.5) / azimuths, radial_order)
    area = (np.repeat(w, azimuths)[None] * np.pi * radius**2 * (1 - lower[:, None]) / azimuths).ravel()
    u = np.cross(axis, np.eye(3)[np.argmin(abs(axis), axis=1)])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(axis, u)
    radial = cosine[:, :, None] * axis[:, None] + np.sqrt(1 - cosine**2)[:, :, None] * (
        np.cos(phi)[None, :, None] * u[:, None] + np.sin(phi)[None, :, None] * v[:, None]
    )
    position = (center[:, None] + radius * radial).reshape(-1, 3)
    normal = -radial.reshape(-1, 3)  # Out of the water, into the module.
    angle = prism.rotation_rad + 2 * np.pi * np.arange(prism.sides) / prism.sides
    in_water = np.all(
        position[:, 0, None] * np.sin(angle) + position[:, 2, None] * np.cos(angle) <= prism.apothem_mm, axis=1
    )
    in_water &= abs(position[:, 1] - prism.y_centre_mm) <= prism.height_mm / 2
    return tuple(np.ascontiguousarray(a[in_water]) for a in (position, normal, area))

def receiving_operator(optics, position, normal, response):
    """Diffuse view factors, with the parent's receiver and spectral units."""
    layout, profile = optics.layout, optics.profile
    optical, angular = profile.reflection_optics, profile.acceptance
    displacement = layout.position_mm[None] - position[:, None]
    distance = np.linalg.norm(displacement, axis=2)
    direction = displacement / np.maximum(distance[:, :, None], 1e-30)
    outgoing = np.maximum(-np.einsum("pri,pi->pr", direction, normal), 0.0)
    facing = -np.einsum("pri,ri->pr", direction, layout.inward_normal)
    power = np.clip(facing, 0.0, 1.0)**angular.exponent
    acceptance = (
        angular.low + (angular.high - angular.low) * power / (power + angular.half_power)
    ) / angular.normalization
    r = profile.aperture_mm
    solid_angle = 2 * np.pi * (1 - distance / np.sqrt(distance**2 + r * r))
    # Ratio to the same detected-spectrum blacksheet coefficient preserves the existing primary/electron unit
    # conventions. It is not a fitted gain.
    spectral = optical.spectral_coefficient * response["return_to_blacksheet_ratio"]
    transfer = outgoing / np.pi * solid_angle / (np.pi * r * r) * acceptance * spectral
    transfer *= np.exp(-distance / optical.absorption_length_mm)
    transfer[facing <= 0.0] = 0.0
    delay = distance * optical.group_index / 299.792458 + response["internal_delay_ns"]
    return transfer, delay

class ModuleReturnReflection(CurvedReflection):
    """Optional WCTE extension; no changes to the public fitting workflow."""
    def __init__(self, optics, *, radial_order=2, azimuths=6, response_path=None):
        super().__init__(optics)
        path = (optics.data_directory / "detectors/wcte_module_return.json" if response_path is None else response_path)
        self.response = json.loads(path.read_text())
        self.albedo_table = None
        if "incidence_cosine" in self.response:
            self.albedo_table = np.ascontiguousarray([
                self.response["incidence_cosine"], self.response["incidence_albedo_ratio"]
            ])
        self.return_geometry = dome_patches(optics.layout, radial_order, azimuths)
        position, normal, area = self.return_geometry
        transfer, delay = receiving_operator(optics, position, normal, self.response)
        self.return_transfer, self.return_delay = transfer.T.copy(), delay.T.copy()
        self.albedo_stride = 0
        if "angular_mode_probability" in self.response:
            # Incoming-angle interpolation chooses two neighboring modes. Each mode has a fixed, nonnegative outgoing
            # distribution, so transport remains a matrix product. No photon tracing occurs here.
            probabilities = np.asarray(self.response["angular_mode_probability"])
            modes, bins = probabilities.shape
            outgoing = optics.layout.position_mm[None] - position[:, None]
            outgoing /= np.linalg.norm(outgoing, axis=2)[:, :, None]
            cosine = np.maximum(-np.einsum("pri,pi->pr", outgoing, normal), 0)
            interval = np.minimum((bins * cosine).astype(int), bins - 1)
            reference = self.response["reference_hemisphere_albedo"]
            base = transfer * np.divide(1.0, 2 * cosine * reference, out=np.zeros_like(cosine), where=cosine > 0)
            # The angular modes share physical source positions and clocks. Retain their factorization for timing; all
            # other operators keep their original representation and arithmetic.
            old = len(self.grouped.area_mm2)
            self.return_timing_plan = (
                old, len(area), probabilities * bins,
                np.ascontiguousarray(np.c_[self.grouped.receiver_transfer, base.T]),
                np.ascontiguousarray(np.c_[self.grouped.receiver_delay_ns, delay.T]),
                np.ascontiguousarray(
                    np.c_[np.zeros((len(optics.layout.geometry_id), old), np.int8),
                          interval.T.astype(np.int8)]
                )
            )
            transfer = np.concatenate([base * probability[interval] * bins for probability in probabilities], axis=0)
            delay = np.tile(delay, (modes, 1))
            self.albedo_stride = len(area)
            position, normal, area = (np.tile(position, (modes, 1)), np.tile(normal, (modes, 1)), np.tile(area, modes))
            self.return_geometry = position, normal, area
            self.albedo_table = np.ascontiguousarray(np.vstack((self.response["incidence_cosine"], np.eye(modes))))
            self.return_transfer, self.return_delay = transfer.T.copy(), delay.T.copy()
        if self.albedo_stride:
            # All angular modes share the same physical patches. Evaluate electron-ray geometry once, then expand its
            # angular weights.
            old_count, patches = len(self.grouped.area_mm2), self.albedo_stride
            self.electron_geometry_rows = np.arange(old_count + patches)
            self.electron_geometry_expand = np.r_[np.arange(old_count), old_count + np.tile(np.arange(patches), modes)]
        self.grouped = append_grouped(self.grouped, position, normal, area, transfer, delay)

    def incidence_response(self, cosine):
        """Optical return ratio and slope at each incoming direction cosine."""
        if self.albedo_stride:
            grid = self.albedo_table[0]
            clipped = np.clip(cosine, grid[0], grid[-1])
            j = np.clip(np.searchsorted(grid, clipped) - 1, 0, len(grid) - 2)
            mode = 1 + np.arange(cosine.shape[-1]) // self.albedo_stride
            lo, hi = self.albedo_table[mode, j], self.albedo_table[mode, j + 1]
            slope = (hi - lo) / np.diff(grid)[j]
            value = lo + (clipped - grid[j]) * slope
            slope = np.where((cosine <= grid[0]) | (cosine >= grid[-1]), 0.0, slope)
            return value, slope
        grid, values = self.albedo_table
        j = np.clip(np.searchsorted(grid, cosine) - 1, 0, len(grid) - 2)
        slope = np.diff(values)[j] / np.diff(grid)[j]
        slope = np.where((cosine <= grid[0]) | (cosine >= grid[-1]), 0.0, slope)
        return np.interp(cosine, grid, values), slope

    def fine_geometry(self, factor):
        if factor in self.fine:
            return self.fine[factor]
        original = super().fine_geometry(factor)
        position, normal, area = self.return_geometry
        result = dict(original)
        for key, extra in [("position", position), ("normal", normal), ("area", area)]:
            result[key] = np.concatenate((original[key], extra))
        result["transfer"] = np.concatenate((original["transfer"], self.return_transfer), axis=1)
        result["delay"] = np.concatenate((original["delay"], self.return_delay), axis=1)
        result["source_major"] = np.ascontiguousarray(result["transfer"].T)
        result["tree"] = geometry(result["position"])
        if self.albedo_table is not None:
            result["albedo_start"] = len(original["area"])
            result["albedo_table"] = self.albedo_table
            result["albedo_stride"] = self.albedo_stride
        self.fine[factor] = result
        return result

def append_grouped(old, position, normal, area, transfer, delay):
    """Extend the shared electron operator without changing old patch order."""
    fields = dict(
        position_mm=position, outward_normal=normal, area_mm2=area, surface_code=np.full(len(area), 3, np.int8),
        transfer=transfer, distance_moment=transfer * delay / old.group_time_per_mm, receiver_transfer=transfer.T,
        receiver_delay_ns=delay.T, minimum_delay_ns=np.min(np.where(transfer > 0, delay, np.inf), axis=1),
        maximum_delay_ns=np.max(np.where(transfer > 0, delay, 0.0), axis=1)
    )
    for name, extra in fields.items():
        axis = 1 if name in ("receiver_transfer", "receiver_delay_ns") else 0
        fields[name] = np.ascontiguousarray(np.concatenate((getattr(old, name), extra), axis=axis))
    return replace(old, **fields, fine_patch_count=old.fine_patch_count + len(area))
