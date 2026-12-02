"""Detector-owned boundary arrays for first-interaction optical transport.

First optical boundary along a photon ray: plane envelope or prism, then domes.

Distances are millimetres. Boundary and quadrature ordering preserve the supplied scalar model; no fast-math
reassociation is enabled here.
"""

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

@njit(cache=True)
def photon_exit_distance(
    sx, sy, sz, kx, ky, kz, face_nx, face_nz, n_sides, apothem_mm, y_min_mm, y_max_mm, boundary_points,
    boundary_normals, use_convex_planes, dome_centres, dome_axes, dome_radius_mm, dome_cap_cut_mm, include_domes
):
    """Distance to either the exact WCTE prism or a convex plane envelope."""
    best = 0.0
    if use_convex_planes:
        for j in range(boundary_points.shape[0]):
            nx = boundary_normals[j, 0]
            ny = boundary_normals[j, 1]
            nz = boundary_normals[j, 2]
            signed = ((sx - boundary_points[j, 0]) * nx + (sy - boundary_points[j, 1]) * ny +
                      (sz - boundary_points[j, 2]) * nz)
            if signed < -1e-06:
                return 0.0
            den = nx * kx + ny * ky + nz * kz
            if den < -1e-14:
                t = -signed / den
                if t > 1e-10 and (best <= 0.0 or t < best):
                    best = t
    else:
        for j in range(n_sides):
            nx = face_nx[j]
            nz = face_nz[j]
            den = nx * kx + nz * kz
            if den > 1e-14:
                t = (apothem_mm - nx * sx - nz * sz) / den
                if t > 1e-10:
                    y = sy + t * ky
                    if y_min_mm - 1e-07 <= y <= y_max_mm + 1e-07:
                        if best <= 0.0 or t < best:
                            best = t
        if ky > 1e-14:
            t = (y_max_mm - sy) / ky
            if t > 1e-10:
                px = sx + t * kx
                pz = sz + t * kz
                inside = True
                for j in range(n_sides):
                    if face_nx[j] * px + face_nz[j] * pz > apothem_mm + 1e-07:
                        inside = False
                        break
                if inside and (best <= 0.0 or t < best):
                    best = t
        elif ky < -1e-14:
            t = (y_min_mm - sy) / ky
            if t > 1e-10:
                px = sx + t * kx
                pz = sz + t * kz
                inside = True
                for j in range(n_sides):
                    if face_nx[j] * px + face_nz[j] * pz > apothem_mm + 1e-07:
                        inside = False
                        break
                if inside and (best <= 0.0 or t < best):
                    best = t
    if include_domes:
        nd = dome_centres.shape[0]
        rr = dome_radius_mm * dome_radius_mm
        for m in range(nd):
            qx = sx - dome_centres[m, 0]
            qy = sy - dome_centres[m, 1]
            qz = sz - dome_centres[m, 2]
            b = qx * kx + qy * ky + qz * kz
            c = qx * qx + qy * qy + qz * qz - rr
            disc = b * b - c
            if disc < 0.0:
                continue
            root = math.sqrt(disc)
            t1 = -b - root
            t2 = -b + root
            for ir in range(2):
                t = t1 if ir == 0 else t2
                if t <= 1e-07:
                    continue
                hx = sx + t * kx - dome_centres[m, 0]
                hy = sy + t * ky - dome_centres[m, 1]
                hz = sz + t * kz - dome_centres[m, 2]
                cap = hx * dome_axes[m, 0] + hy * dome_axes[m, 1] + hz * dome_axes[m, 2]
                if cap >= dome_cap_cut_mm - 1e-06:
                    if best <= 0.0 or t < best:
                        best = t
    return best

@dataclass(frozen=True)
class PhotonBoundary:
    face_x: np.ndarray
    face_z: np.ndarray
    prism_apothem_mm: float
    prism_y_min_mm: float
    prism_y_max_mm: float
    plane_points_mm: np.ndarray
    inward_normals: np.ndarray
    use_convex_planes: bool
    dome_centres_mm: np.ndarray
    dome_axes: np.ndarray
    dome_radius_mm: float
    dome_cap_cut_mm: float
    include_domes: bool

    @classmethod
    def create(
        cls, *, prism_sides, prism_apothem_mm, prism_y_min_mm, prism_y_max_mm, plane_points_mm, inward_normals,
        use_convex_planes, dome_centres_mm, dome_axes, dome_radius_mm, dome_cap_cut_mm, include_domes
    ):
        angles = 2.0 * math.pi * np.arange(prism_sides, dtype=np.float64) / prism_sides
        arrays = [
            np.ascontiguousarray(a, dtype=np.float64)
            for a in (np.cos(angles), np.sin(angles), plane_points_mm, inward_normals, dome_centres_mm, dome_axes)
        ]
        if use_convex_planes and arrays[2].shape[0] == 0:
            raise ValueError("Photon boundary needs the detector plane envelope")
        if any(a.ndim != 2 or a.shape[1] != 3 for a in arrays[2:]):
            raise ValueError("Photon boundary geometry must have three coordinates")
        return cls(
            arrays[0], arrays[1], prism_apothem_mm, prism_y_min_mm, prism_y_max_mm, arrays[2], arrays[3],
            use_convex_planes, arrays[4], arrays[5], dome_radius_mm, dome_cap_cut_mm, include_domes
        )

    def kernel_arguments(self):
        return (
            self.face_x, self.face_z, len(self.face_x), self.prism_apothem_mm, self.prism_y_min_mm, self.prism_y_max_mm,
            self.plane_points_mm, self.inward_normals, self.use_convex_planes, self.dome_centres_mm, self.dome_axes,
            self.dome_radius_mm, self.dome_cap_cut_mm, self.include_domes
        )
