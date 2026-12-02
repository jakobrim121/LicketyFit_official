"""Intersect a boundary-crossing muon with the WCTE vessel and PMT materials."""

from dataclasses import dataclass
import math

import numpy as np

# In-situ WCPMT construction dimensions from the WCTE simulation design, in mm.
MATRIX_RADIUS = 325.603
SECTOR_INNER_RADIUS = 263.003
SECTOR_COSINE = math.cos(math.radians(8.14))
GLASS_CENTRE = 267.406
GLASS_CUT = 34.597
GLASS_OUTER_RADIUS = 53.0
GLASS_INNER_RADIUS = 51.0
REFLECTOR_BASE = 307.403
REFLECTOR_MOUTH = 320.403
MOUTH_RADIUS = 45.0
REFLECTOR_BASE_RADIUS = 36.96
REFLECTOR_THICKNESS = 0.8
VESSEL_CYLINDER_RADIUS = 254.0
DOME_THICKNESS = 15.0

GEL_INDEX, ACRYLIC_INDEX, GLASS_INDEX = 1.46, 1.49, 1.49

def _roots(a, b, c):
    """Roots of a*t^2 + 2*b*t + c."""
    if abs(a) < 1e-12:
        return (-c / (2 * b), ) if abs(b) >= 1e-12 else ()
    discriminant = b * b - a * c
    if discriminant <= 0:
        return ()
    root = math.sqrt(discriminant)
    return ((-b - root) / a, (-b + root) / a)

def _sphere(point, direction, radius):
    return _roots(1.0, point @ direction, point @ point - radius**2)

def _plane(origin, slope, level):
    return ((level - origin) / slope, ) if abs(slope) > 1e-12 else ()

def _panels(roots, lower, upper):
    edges = [lower, *sorted(t for t in roots if lower < t < upper), upper]
    return ((left, right) for left, right in zip(edges[:-1], edges[1:]) if right - left > 1e-7)

@dataclass(frozen=True)
class ModuleGeometry:
    """One placed in-situ module, including the receiver axes of its WCPMTs."""

    centre: np.ndarray
    axis: np.ndarray
    outer_radius: float
    cut: float
    cylinder_height: float
    indices: np.ndarray
    support: np.ndarray
    normals: np.ndarray

    @classmethod
    def from_layout(cls, layout, slot):
        water = layout.water
        match = np.flatnonzero(water.exclusion_slots == slot)
        indices = np.flatnonzero(layout.module_slot == slot)
        if len(match) != 1 or len(indices) < 3:
            return None
        position, normals = layout.position_mm[indices], layout.inward_normal[indices]
        # The PMT reference points lie at a common radius along the measured axes.
        x, n = position - position.mean(axis=0), normals - normals.mean(axis=0)
        denominator = np.sum(n * n)
        if denominator < 1e-10:
            return None
        radius = float(np.sum(x * n) / denominator)
        support = np.mean(position - radius * normals, axis=0)
        if not 200.0 < radius < 350.0 or np.max(np.linalg.norm(x - radius * n, axis=1)) > 2.0:
            return None
        index = match[0]
        return cls(
            water.exclusion_centres_mm[index], water.exclusion_axes[index], float(water.exclusion_radius_mm),
            float(water.exclusion_cap_cut_mm), float(layout.openings.cylinder_height_mm), indices, support, normals
        )

    @property
    def mouths(self):
        return self.support + REFLECTOR_MOUTH * self.normals

    def _hardware_chord(self, rel, ray):
        """Length of the connected cylinder/dome envelope next to the crossing."""
        z, dz = rel @ self.axis, ray @ self.axis
        radial, transverse = rel - z * self.axis, ray - dz * self.axis
        base = self.cut - self.cylinder_height
        roots = (
            *_sphere(rel, ray, self.outer_radius),
            *_roots(transverse @ transverse, radial @ transverse, radial @ radial - VESSEL_CYLINDER_RADIUS**2),
            *_plane(z, dz, self.cut), *_plane(z, dz, base)
        )
        stop = 0.0
        # The farthest possible chord is shorter than the sum of the sphere diameter and cylinder height.
        for left, right in _panels(roots, 0.0, 2 * self.outer_radius + self.cylinder_height):
            mid = (left + right) / 2
            axial = z + mid * dz
            q = rel + mid * ray
            qr = radial + mid * transverse
            inside = ((axial >= self.cut and q @ q <= self.outer_radius**2)
                      or (base <= axial <= self.cut and qr @ qr <= VESSEL_CYLINDER_RADIUS**2))
            if not inside:
                break
            stop = right
        return stop

    def shell_panels(self, point, ray, stop):
        """Transparent acrylic and gel just inside the dome."""
        rel = point - self.centre
        inner = self.outer_radius - DOME_THICKNESS
        roots = (
            *_sphere(rel, ray, inner), *_sphere(rel, ray, MATRIX_RADIUS),
            *_plane(rel @ self.axis, ray @ self.axis, self.cut)
        )
        for left, right in _panels(roots, 0.0, stop):
            mid = rel + (left + right) * 0.5 * ray
            radius = np.linalg.norm(mid)
            if mid @ self.axis >= self.cut and radius >= MATRIX_RADIUS:
                yield left, right, ACRYLIC_INDEX if radius >= inner else GEL_INDEX, 0.8 if radius >= inner else 1.0

    def pmt_panels(self, point, ray, stop, normal):
        """Transparent intervals in the PMT's angular sector, omitting air and the reflector."""
        rel = point - self.support
        z, dz = rel @ normal, ray @ normal
        cos2 = SECTOR_COSINE**2
        roots = [
            *_sphere(rel, ray, SECTOR_INNER_RADIUS), *_sphere(rel, ray, MATRIX_RADIUS),
            *_roots(dz * dz - cos2, z * dz - cos2 * (rel @ ray), z * z - cos2 * (rel @ rel))
        ]
        for left, right in _panels(roots, 0.0, stop):
            mid = rel + (left + right) * 0.5 * ray
            radius = np.linalg.norm(mid)
            if SECTOR_INNER_RADIUS <= radius <= MATRIX_RADIUS and mid @ normal >= SECTOR_COSINE * radius:
                yield from _pmt_materials(rel, ray, normal, left, right)

    def crossing(self, point, direction, *, entry):
        """Use the backward material chord for entry and the forward chord for exit."""
        ray = -direction if entry else direction
        return ray, self._hardware_chord(point - self.centre, ray)

def _pmt_materials(rel, ray, normal, left, right):
    z, dz = rel @ normal, ray @ normal
    glass = rel - GLASS_CENTRE * normal
    radial, transverse = rel - z * normal, ray - dz * normal
    slope = (MOUTH_RADIUS - REFLECTOR_BASE_RADIUS) / (REFLECTOR_MOUTH - REFLECTOR_BASE)
    r, dr = REFLECTOR_BASE_RADIUS + slope * (z - REFLECTOR_BASE), slope * dz
    roots = [
        *_sphere(glass, ray, GLASS_OUTER_RADIUS), *_sphere(glass, ray, GLASS_INNER_RADIUS),
        *_plane(z, dz, GLASS_CENTRE + GLASS_CUT), *_plane(z, dz, REFLECTOR_BASE), *_plane(z, dz, REFLECTOR_MOUTH)
    ]
    for edge in (r, r + REFLECTOR_THICKNESS):
        roots.extend(
            _roots(transverse @ transverse - dr**2, radial @ transverse - edge * dr, radial @ radial - edge**2)
        )
    for lo, hi in _panels(roots, left, right):
        t = (lo + hi) / 2
        axial = z + t * dz
        g = glass + t * ray
        if axial >= GLASS_CENTRE + GLASS_CUT and g @ g <= GLASS_OUTER_RADIUS**2:
            if g @ g >= GLASS_INNER_RADIUS**2:
                yield lo, hi, GLASS_INDEX, 1.0
        else:
            radius = np.linalg.norm(radial + t * transverse)
            inner = r + t * dr
            if not (REFLECTOR_BASE <= axial <= REFLECTOR_MOUTH and inner <= radius <= inner + REFLECTOR_THICKNESS):
                yield lo, hi, GEL_INDEX, 1.0
