"""Blacksheet geometry for the supplied one-bounce reflection approximation.

IWCD uses projected circular vessel openings. WCTE cuts its dome envelopes out of the surface. Optical reflectivity is a
separate detector calibration.
"""

from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class ReflectionPrism:
    sides: int
    apothem_mm: float
    height_mm: float
    y_centre_mm: float
    rotation_rad: float = 0.0

    def values(self):
        return (self.sides, self.apothem_mm, self.height_mm, self.y_centre_mm, self.rotation_rad)

@dataclass(frozen=True)
class SurfaceOpenings:
    location_mm: np.ndarray
    inward_axis: np.ndarray
    projected_circles: bool
    radius_mm: float
    dome_cut_mm: float = 235.0
    cylinder_height_mm: float = 155.57

def polygon_vertices(prism):
    radius = prism.apothem_mm / math.cos(math.pi / prism.sides)
    angles = (prism.rotation_rad + (np.arange(prism.sides, dtype=np.float64) + 0.5) * 2.0 * math.pi / prism.sides)
    return np.column_stack([radius * np.sin(angles), radius * np.cos(angles)])

def triangle_centroids(first, second, divisions):
    """Equal-area triangles tile one endcap sector; return centroids and areas."""
    points = []
    for i in range(divisions):
        for j in range(divisions - i):
            points.append(((i + 1.0 / 3.0) * first + (j + 1.0 / 3.0) * second) / divisions)
            if i + j < divisions - 1:
                points.append(((i + 2.0 / 3.0) * first + (j + 2.0 / 3.0) * second) / divisions)
    points = np.asarray(points, dtype=np.float64)
    area = (0.5 * abs(first[0] * second[1] - first[1] * second[0]) / (divisions * divisions))
    return points, np.full(len(points), area, dtype=np.float64)

def fine_surface(prism, openings, *, tangent_cells=10, vertical_cells=36, cap_divisions=10):
    """Return positions, outward normals, areas, surface codes and removed count."""
    xyz, normal, area, code = [], [], [], []
    nside, apothem, height, centre_y, rotation = prism.values()
    dphi = 2.0 * math.pi / nside
    half_width = apothem * math.tan(math.pi / nside)
    dy = height / vertical_cells
    dt = 2.0 * half_width / tangent_cells
    bottom = centre_y - 0.5 * height
    for face in range(nside):
        phi = rotation + face * dphi
        outward = np.array([math.sin(phi), 0.0, math.cos(phi)], dtype=np.float64)
        tangent = np.array([math.cos(phi), 0.0, -math.sin(phi)], dtype=np.float64)
        centre = apothem * outward
        for iy in range(vertical_cells):
            y = bottom + (iy + 0.5) * dy
            for it in range(tangent_cells):
                offset = -half_width + (it + 0.5) * dt
                point = centre + offset * tangent
                xyz.append((point[0], y, point[2]))
                normal.append(outward)
                area.append(dt * dy)
                code.append(0)
    vertices = polygon_vertices(prism)
    for sign, surface_code in ((-1.0, 1), (1.0, 2)):
        y = centre_y + sign * 0.5 * height
        outward = np.array([0.0, sign, 0.0], dtype=np.float64)
        for face in range(nside):
            points, areas = triangle_centroids(vertices[face], vertices[(face + 1) % nside], cap_divisions)
            for point, patch_area in zip(points, areas):
                xyz.append((point[0], y, point[1]))
                normal.append(outward)
                area.append(patch_area)
                code.append(surface_code)
    xyz, normal, area = (
        np.asarray(xyz, dtype=np.float64), np.asarray(normal, dtype=np.float64), np.asarray(area, dtype=np.float64)
    )
    code = np.asarray(code, dtype=np.int8)
    hole = np.zeros(len(xyz), dtype=bool)
    if openings.projected_circles:
        for location, raw_axis in zip(openings.location_mm, openings.inward_axis):
            axis = np.asarray(raw_axis, dtype=float).copy()
            axis /= np.linalg.norm(axis)
            aligned = normal @ (-axis) > 0.999
            delta = xyz - location
            transverse = delta - (delta @ axis)[:, None] * axis
            hole |= aligned & (np.sum(transverse**2, axis=1) < openings.radius_mm**2)
    elif len(openings.location_mm):
        centres, axes = [], []
        for location, raw_axis in zip(openings.location_mm, openings.inward_axis):
            axis = np.asarray(raw_axis, dtype=np.float64).copy()
            axis /= max(float(np.linalg.norm(axis)), 1e-30)
            centres.append(location + (openings.cylinder_height_mm - openings.dome_cut_mm) * axis)
            axes.append(axis)
        delta = xyz[:, None, :] - np.asarray(centres)[None, :, :]
        within_sphere = np.sum(delta * delta, axis=2) < openings.radius_mm**2
        within_cap = (np.einsum("pmi,mi->pm", delta, np.asarray(axes)) >= openings.dome_cut_mm)
        hole = np.any(within_sphere & within_cap, axis=1)
    return (*(np.ascontiguousarray(a[~hole]) for a in (xyz, normal, area, code)), int(np.sum(hole)))

def group_surface(xyz, normal, area, code, tangent_bins, vertical_bins, radial_bins, prism):
    """Compress the source grid while conserving every fine patch's area."""
    nside, apothem, height, centre_y, rotation = prism.values()
    bottom = centre_y - 0.5 * height
    half_width = apothem * math.tan(math.pi / nside)
    dphi = 2.0 * math.pi / nside
    keys = []
    for point, outward, surface_code in zip(xyz, normal, code):
        if surface_code == 0:
            phi = math.atan2(outward[0], outward[2])
            face = int(round((phi - rotation) / dphi)) % nside
            tangent = np.array([math.cos(rotation + face * dphi), 0.0, -math.sin(rotation + face * dphi)])
            offset = float(np.dot(point, tangent))
            it = min(tangent_bins - 1, max(0, int((offset + half_width) / (2.0 * half_width) * tangent_bins)))
            iy = min(vertical_bins - 1, max(0, int((point[1] - bottom) / height * vertical_bins)))
            key = (0, face, it, iy)
        else:
            phi = math.atan2(point[0], point[2]) % (2.0 * math.pi)
            face = int(((phi - rotation) % (2.0 * math.pi)) / dphi) % nside
            face_phi = rotation + round((phi - rotation) / dphi) * dphi
            boundary_radius = apothem / max(math.cos(phi - face_phi), 1e-9)
            fraction = math.hypot(point[0], point[2]) / boundary_radius
            ir = min(radial_bins - 1, max(0, int(fraction * radial_bins)))
            key = (int(surface_code), face, ir)
        keys.append(key)
    unique = sorted(set(keys))
    mapping = {key: i for i, key in enumerate(unique)}
    group = np.asarray([mapping[key] for key in keys], dtype=np.int32)
    count = len(unique)
    position, outward = np.zeros((count, 3)), np.zeros((count, 3))
    areas, codes = np.zeros(count), np.zeros(count, dtype=np.int8)
    for g in range(count):
        indices = np.flatnonzero(group == g)
        weights = area[indices]
        total = float(np.sum(weights))
        areas[g] = total
        position[g] = np.sum(xyz[indices] * weights[:, None], axis=0) / total
        weighted_normal = np.sum(normal[indices] * weights[:, None], axis=0)
        outward[g] = weighted_normal / max(float(np.linalg.norm(weighted_normal)), 1e-30)
        codes[g] = code[indices[0]]
    return position, outward, areas, codes, group
