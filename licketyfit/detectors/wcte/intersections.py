"""Compiled intersections with WCTE water and mPMT dome exclusions.

Candidate order and tie priorities are part of the numerical contract: spherical mPMT cap, cap plane, then outer prism.
Only the first exit from connected active water is valid; a tangent is rejected by a forward probe.
"""

import math
import numpy as np
from numba import njit

@njit(cache=True)
def _contains_wcte_active_water_numba(
    x, axis_lo, axis_hi, margin, prism_n_sides, prism_apothem, exclusion_centres, exclusion_axes, exclusion_radius,
    exclusion_cut, tolerance
):
    for k in range(3):
        if x[k] < axis_lo[k] + margin - tolerance:
            return False
        if x[k] > axis_hi[k] - margin + tolerance:
            return False

    limit = prism_apothem - margin
    for j in range(prism_n_sides):
        phi = 2.0 * math.pi * j / prism_n_sides
        if math.cos(phi) * x[0] + math.sin(phi) * x[2] > limit + tolerance:
            return False

    radius2 = exclusion_radius * exclusion_radius
    radial_margin = max(0.0, 2.0 * exclusion_radius * tolerance)
    for i in range(exclusion_centres.shape[0]):
        q0 = x[0] - exclusion_centres[i, 0]
        q1 = x[1] - exclusion_centres[i, 1]
        q2 = x[2] - exclusion_centres[i, 2]
        radial2 = q0 * q0 + q1 * q1 + q2 * q2
        axial = (q0 * exclusion_axes[i, 0] + q1 * exclusion_axes[i, 1] + q2 * exclusion_axes[i, 2])
        if radial2 < radius2 - radial_margin and axial > exclusion_cut + tolerance:
            return False
    return True

@njit(cache=True)
def _ray_exit_hit_wcte_numba(
    x, d, axis_lo, axis_hi, margin, prism_n_sides, prism_apothem, exclusion_centres, exclusion_axes, exclusion_slots,
    exclusion_radius, exclusion_cut, tolerance, check_start
):
    """Return the same first WCTE active-water surface as ray_exit_hit.

    Return tuple:
      valid, distance, kind_code, piece_code, slot, index, nx, ny, nz

    kind_code: 0=mPMT dome, 1=detector outer piece_code: 0=sphere, 1=cap_plane, 2=y_max, 3=y_min, 4=prism_face
    """
    if check_start and not _contains_wcte_active_water_numba(
        x, axis_lo, axis_hi, margin, prism_n_sides, prism_apothem, exclusion_centres, exclusion_axes, exclusion_radius,
        exclusion_cut, tolerance
    ):
        return False, 0.0, -1, -1, -1, -1, 0.0, 0.0, 0.0

    n_excl = exclusion_centres.shape[0]
    max_candidates = 2 + prism_n_sides + 2 * n_excl
    distances = np.full(max_candidates, np.inf, dtype=np.float64)
    priorities = np.full(max_candidates, 1000, dtype=np.int64)
    kinds = np.full(max_candidates, -1, dtype=np.int64)
    pieces = np.full(max_candidates, -1, dtype=np.int64)
    slots = np.full(max_candidates, -1, dtype=np.int64)
    indices = np.full(max_candidates, -1, dtype=np.int64)
    normals = np.zeros((max_candidates, 3), dtype=np.float64)
    count = 0

    def add(value, priority, kind, piece, slot, index, nx, ny, nz):
        nonlocal count
        if not math.isfinite(value) or value < -tolerance:
            return
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if not math.isfinite(norm) or norm <= 0.0:
            return
        distances[count] = max(0.0, value)
        priorities[count] = priority
        kinds[count] = kind
        pieces[count] = piece
        slots[count] = slot
        indices[count] = index
        normals[count, 0] = nx / norm
        normals[count, 1] = ny / norm
        normals[count, 2] = nz / norm
        count += 1

    lo_y = axis_lo[1] + margin
    hi_y = axis_hi[1] - margin
    if d[1] > 1.0e-15:
        add((hi_y - x[1]) / d[1], 20, 1, 2, -1, 1, 0.0, 1.0, 0.0)
    elif d[1] < -1.0e-15:
        add((lo_y - x[1]) / d[1], 20, 1, 3, -1, 1, 0.0, -1.0, 0.0)

    limit = prism_apothem - margin
    for j in range(prism_n_sides):
        phi = 2.0 * math.pi * j / prism_n_sides
        nx = math.cos(phi)
        nz = math.sin(phi)
        velocity = nx * d[0] + nz * d[2]
        if velocity > 1.0e-15:
            value = (limit - (nx * x[0] + nz * x[2])) / velocity
            add(value, 20, 1, 4, -1, j, nx, 0.0, nz)

    radius = exclusion_radius
    radius2 = radius * radius
    disc_tol = max(1.0e-9, 2.0 * radius * tolerance)
    for i in range(n_excl):
        q0 = x[0] - exclusion_centres[i, 0]
        q1 = x[1] - exclusion_centres[i, 1]
        q2 = x[2] - exclusion_centres[i, 2]
        b = q0 * d[0] + q1 * d[1] + q2 * d[2]
        c = q0 * q0 + q1 * q1 + q2 * q2 - radius2
        disc = b * b - c
        if disc >= -disc_tol:
            root = math.sqrt(max(disc, 0.0))
            t = -b - root
            if math.isfinite(t) and t >= -tolerance:
                tt = max(t, 0.0)
                rel0 = q0 + tt * d[0]
                rel1 = q1 + tt * d[1]
                rel2 = q2 + tt * d[2]
                axial = (rel0 * exclusion_axes[i, 0] + rel1 * exclusion_axes[i, 1] + rel2 * exclusion_axes[i, 2])
                deriv = rel0 * d[0] + rel1 * d[1] + rel2 * d[2]
                if axial >= exclusion_cut - tolerance and deriv <= max(1.0e-12, tolerance):
                    relnorm = math.sqrt(rel0 * rel0 + rel1 * rel1 + rel2 * rel2)
                    if relnorm > 0.0:
                        add(t, 0, 0, 0, int(exclusion_slots[i]), i, -rel0 / relnorm, -rel1 / relnorm, -rel2 / relnorm)

        axial0 = (q0 * exclusion_axes[i, 0] + q1 * exclusion_axes[i, 1] + q2 * exclusion_axes[i, 2])
        axial_v = (exclusion_axes[i, 0] * d[0] + exclusion_axes[i, 1] * d[1] + exclusion_axes[i, 2] * d[2])
        if axial_v > 1.0e-15:
            t = (exclusion_cut - axial0) / axial_v
            if math.isfinite(t) and t >= -tolerance:
                tt = max(t, 0.0)
                rel0 = q0 + tt * d[0]
                rel1 = q1 + tt * d[1]
                rel2 = q2 + tt * d[2]
                radial2 = rel0 * rel0 + rel1 * rel1 + rel2 * rel2
                if radial2 <= radius2 + 2.0 * radius * tolerance:
                    add(
                        t, 1, 0, 1, int(exclusion_slots[i]), i, exclusion_axes[i, 0], exclusion_axes[i, 1],
                        exclusion_axes[i, 2]
                    )

    if count == 0:
        return False, 0.0, -1, -1, -1, -1, 0.0, 0.0, 0.0

    probe = max(1.0e-5, 10.0 * tolerance)
    probe_tol = max(1.0e-10, 0.1 * tolerance)
    # Usually the first chronological candidate is valid.  Exact tangencies and coincident seams are handled by removing
    # an invalid candidate and trying the next, matching the reference loop.
    for _ in range(count):
        best = -1
        best_distance = np.inf
        best_priority = 1000000
        for i in range(count):
            value = distances[i]
            priority = priorities[i]
            if value < best_distance or (value == best_distance and priority < best_priority):
                best = i
                best_distance = value
                best_priority = priority
        if best < 0 or not math.isfinite(best_distance):
            break
        after = np.empty(3, dtype=np.float64)
        after[0] = x[0] + (best_distance + probe) * d[0]
        after[1] = x[1] + (best_distance + probe) * d[1]
        after[2] = x[2] + (best_distance + probe) * d[2]
        if not _contains_wcte_active_water_numba(
            after, axis_lo, axis_hi, margin, prism_n_sides, prism_apothem, exclusion_centres, exclusion_axes,
            exclusion_radius, exclusion_cut, probe_tol
        ):
            return (
                True, best_distance, kinds[best], pieces[best], slots[best], indices[best], normals[best, 0],
                normals[best, 1], normals[best, 2]
            )
        distances[best] = np.inf
    return False, 0.0, -1, -1, -1, -1, 0.0, 0.0, 0.0
