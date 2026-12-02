"""Electron light and its path derivatives, from one source–receiver calculation.

``make_electron_kernel`` compiles four output choices from this one formula: source charges/times, total charge
gradients, source charge/time gradients, or a weighted reverse into the twelve local source coordinates. The choice is
fixed at compilation, so unused derivatives and large source arrays are absent from charge-only work. Native SIMD still
handles the fast forward total; this kernel handles resolved sources and path derivatives.

Lengths are mm, cell widths cm, energies MeV, times ns. The 0.01 mm distance regularizer, clipped angular table, and
cell-visibility ramp are the fitted piecewise model. Clamped quantities have zero derivative. Read in order: source
energy weights → ray geometry → visibility → emission/acceptance → charge → chain rule through source position, tangent,
and cell ends.
"""

import math
import numpy as np
from ...numerics.interpolation import corrected_bracket
from numba import njit, prange
from .electron_absorption import survival_value_slope
from ...detectors.angular_acceptance import relative_efficiency

from functools import lru_cache
from ...detectors.angular_acceptance import compiled_acceptance

@lru_cache(maxsize=24)
def make_electron_kernel(acceptance, output, fast=False):
    """Specialize a fixed output choice and detector angular acceptance."""
    if output not in {"sources", "charge_gradient", "source_gradient", "reverse"}:
        raise ValueError(f"Unknown electron output: {output}")
    reverse = output == "reverse"
    resolved = output != "charge_gradient"
    differentiate = output not in {"sources", "reverse"}
    acceptance_value, acceptance_derivative, _ = compiled_acceptance(acceptance, 512 if fast else 0)

    @njit(cache=True, fastmath=True, parallel=not reverse)
    def electron_kernel(
        receiver_position, receiver_normal, source_position, source_tangent, source_lower, source_upper, source_time_ns,
        position_jacobian, tangent_jacobian, lower_jacobian, upper_jacobian, width_cm, energy_mev, energy_grid,
        cosine_grid, yield_table, finite_disk, aperture_mm, reference_radius_mm, distance_power, yield_scale,
        energy_power, reference_energy_mev, minimum_energy_mev, intensity, time_per_mm, facing_width, segment_gate,
        module_type, efficiency_table, apply_efficiency, absorption_table, absorption_waves, mass_score=None,
        time_score=None
    ):
        source_count = source_position.shape[0]
        receiver_count = receiver_position.shape[0]
        mode_count = position_jacobian.shape[2] if differentiate else 0
        rows = source_count if resolved else 1
        source_charge = np.zeros((rows, receiver_count))
        source_arrival_time = np.full((rows, receiver_count), np.inf)
        source_charge_jacobian = np.zeros((rows, receiver_count, mode_count))
        source_time_jacobian = np.zeros((rows, receiver_count, mode_count))
        if reverse:
            local = np.zeros((source_count, 4, 3))
        K_min = energy_grid[0]
        K_max = energy_grid[-1]
        inv_dK = 1.0 / (energy_grid[1] - energy_grid[0])
        inv_du = 1.0 / (cosine_grid[1] - cosine_grid[0])
        energy_count = energy_grid.size
        cosine_count = cosine_grid.size
        omega_ref = 1.0 - reference_radius_mm / math.sqrt(
            reference_radius_mm * reference_radius_mm + aperture_mm * aperture_mm
        )
        source_valid = np.zeros(source_count, dtype=np.uint8)
        source_weights = np.zeros(source_count, dtype=np.float64)
        source_energy_index = np.zeros(source_count, dtype=np.int64)
        source_energy_fraction = np.zeros(source_count, dtype=np.float64)
        for j in range(source_count):
            K = energy_mev[j]
            ds = width_cm[j]
            if (K <= 0.0 or ds <= 0.0 or (not math.isfinite(K)) or (not math.isfinite(ds))):
                continue
            sw = 1.0
            if energy_power != 0.0 and reference_energy_mev > 0.0:
                sw = (max(K, minimum_energy_mev) / reference_energy_mev)**energy_power
            source_weight = yield_scale * sw * ds
            if source_weight <= 0.0 or not math.isfinite(source_weight):
                continue
            Kc = min(max(K, K_min), K_max)
            iK = corrected_bracket(energy_grid, Kc, int(math.floor((Kc - K_min) * inv_dK)))
            iK = max(0, min(iK, energy_count - 2))
            source_energy_index[j] = iK
            source_energy_fraction[j] = (Kc - energy_grid[iK]) / (energy_grid[iK + 1] - energy_grid[iK] + 1e-300)
            source_weights[j] = source_weight
            source_valid[j] = 1
        # Reverse sums receivers in their original order; its specialization disables parallelism. Forward outputs own
        # independent receiver rows.
        for i in prange(receiver_count):
            px = receiver_position[i, 0]
            py = receiver_position[i, 1]
            pz = receiver_position[i, 2]
            nx = receiver_normal[i, 0]
            ny = receiver_normal[i, 1]
            nz = receiver_normal[i, 2]
            charge_sum = 0.0
            jrow = np.zeros(mode_count)
            for j in range(source_count):
                if source_valid[j] == 0:
                    continue
                dx = px - source_position[j, 0]
                dy = py - source_position[j, 1]
                dz = pz - source_position[j, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 0.0:
                    continue
                rgeom = math.sqrt(r2)
                r = rgeom + 0.01
                invr = 1.0 / r
                ux = source_tangent[j, 0]
                uy = source_tangent[j, 1]
                uz = source_tangent[j, 2]
                angular = (dx * ux + dy * uy + dz * uz) * invr
                if not math.isfinite(angular):
                    continue
                angular_clamped = False
                if angular < -1.0:
                    angular = -1.0
                    angular_clamped = True
                elif angular > 1.0:
                    angular = 1.0
                    angular_clamped = True
                facing_cosine = -(dx * nx + dy * ny + dz * nz) * invr
                if not math.isfinite(facing_cosine):
                    continue
                visible_fraction = 1.0
                gate_case = 0
                alo = 0.0
                ahi = 0.0
                gate_den = 1.0
                # Integrate the visible fraction of the finite emission cell.
                if segment_gate != 0:
                    alo = -((px - source_lower[j, 0]) * nx + (py - source_lower[j, 1]) * ny +
                            (pz - source_lower[j, 2]) * nz)
                    ahi = -((px - source_upper[j, 0]) * nx + (py - source_upper[j, 1]) * ny +
                            (pz - source_upper[j, 2]) * nz)
                    if alo <= 0.0 and ahi <= 0.0:
                        continue
                    if alo > 0.0 and ahi > 0.0:
                        visible_fraction = 1.0
                    elif ahi > 0.0:
                        gate_den = ahi - alo
                        visible_fraction = ahi / gate_den
                        gate_case = 1
                    else:
                        gate_den = alo - ahi
                        visible_fraction = alo / gate_den
                        gate_case = 2
                    if facing_cosine <= 0.0:
                        facing_cosine = 0.0
                        cost_clamped = True
                    else:
                        cost_clamped = False
                elif facing_cosine <= 0.0:
                    continue
                else:
                    cost_clamped = False
                if facing_width > 0.0:
                    if facing_cosine >= facing_width:
                        visibility = 1.0
                        dvis_dcost = 0.0
                    else:
                        vv = max(facing_cosine, 0.0) / facing_width
                        visibility = vv * vv * (3.0 - 2.0 * vv)
                        dvis_dcost = 6.0 * vv * (1.0 - vv) / facing_width
                else:
                    visibility = 1.0
                    dvis_dcost = 0.0
                uc = min(max(angular, cosine_grid[0]), cosine_grid[-1])
                iu = int(math.floor((uc - cosine_grid[0]) * inv_du))
                iu = max(0, min(iu, cosine_count - 2))
                du_grid = cosine_grid[iu + 1] - cosine_grid[iu] + 1e-300
                tu = (uc - cosine_grid[iu]) / du_grid
                iK = source_energy_index[j]
                tK = source_energy_fraction[j]
                # Bilinear interpolation of dS_e/du in energy and direction cosine.
                p0 = yield_table[iK, iu] + tu * (yield_table[iK, iu + 1] - yield_table[iK, iu])
                p1 = yield_table[iK + 1, iu] + tu * (yield_table[iK + 1, iu + 1] - yield_table[iK + 1, iu])
                angular_yield = p0 + tK * (p1 - p0)
                if angular_yield <= 0.0 or not math.isfinite(angular_yield):
                    continue
                dkern_du = ((1.0 - tK) * (yield_table[iK, iu + 1] - yield_table[iK, iu]) + tK *
                            (yield_table[iK + 1, iu + 1] - yield_table[iK + 1, iu])) / du_grid
                angular_table_clamped = (angular_clamped or angular <= cosine_grid[0] or angular >= cosine_grid[-1])
                acceptance = acceptance_value(facing_cosine)
                acceptance_slope = acceptance_derivative(facing_cosine)
                finite_disk_branch = (finite_disk and aperture_mm > 0.0 and (omega_ref > 0.0))
                if finite_disk_branch:
                    disk_den = math.sqrt(r * r + aperture_mm * aperture_mm)
                    shape = 1.0 - r / disk_den
                    radial = max(shape / omega_ref, 0.0)
                    optical_factor = radial * acceptance
                    if radial > 0.0:
                        dradial_dr = (-(aperture_mm * aperture_mm / (disk_den * disk_den * disk_den)) / omega_ref)
                    else:
                        dradial_dr = 0.0
                else:
                    radial = (reference_radius_mm / r)**distance_power
                    optical_factor = radial * acceptance
                    dradial_dr = -distance_power * radial / r
                survival, dsurvival = survival_value_slope(r - 0.01, absorption_table, absorption_waves)
                dradial_dr = dradial_dr * survival + radial * dsurvival
                radial *= survival
                optical_factor *= survival
                base_optical_factor = optical_factor
                rel_eff = 1.0
                rel_eff_slope = 0.0
                if apply_efficiency != 0:
                    rel_eff, rel_eff_slope = relative_efficiency(facing_cosine, module_type[i], efficiency_table)
                    optical_factor *= rel_eff
                contribution = (
                    source_weights[j] * optical_factor * angular_yield * visibility * visible_fraction * intensity
                )
                if contribution <= 0.0 or not math.isfinite(contribution):
                    continue
                if resolved:
                    source_charge[j, i] = contribution
                    source_arrival_time[j, i] = source_time_ns[j] + r * time_per_mm
                else:
                    charge_sum += contribution
                if reverse:
                    common = source_weights[j] * intensity * mass_score[j, i]
                    # Reverse the four scalar geometric quantities before mapping them to the twelve source coordinates.
                    # Receiver sums happen here, avoiding a source x PMT x track-parameter tensor.
                    gd = (common * dradial_dr * acceptance * rel_eff * angular_yield * visibility * visible_fraction)
                    gd += time_score[j, i] * time_per_mm
                    ga = (
                        0.0 if angular_table_clamped else common * optical_factor * dkern_du * visibility *
                        visible_fraction
                    )
                    gc = common * ((radial * acceptance_slope * rel_eff + base_optical_factor * rel_eff_slope) *
                                   angular_yield * visibility * visible_fraction +
                                   optical_factor * angular_yield * dvis_dcost * visible_fraction)
                    if cost_clamped:
                        gc = 0.0
                    along = gd - (ga * angular + gc * facing_cosine) * invr
                    local[j, 0, 0] += -along * dx / rgeom + (-ga * ux + gc * nx) * invr
                    local[j, 0, 1] += -along * dy / rgeom + (-ga * uy + gc * ny) * invr
                    local[j, 0, 2] += -along * dz / rgeom + (-ga * uz + gc * nz) * invr
                    local[j, 1, 0] += ga * dx * invr
                    local[j, 1, 1] += ga * dy * invr
                    local[j, 1, 2] += ga * dz * invr
                    if gate_case != 0:
                        vg = (common * optical_factor * angular_yield * visibility / (gate_den * gate_den))
                        gl, gu = ((vg * ahi, -vg * alo) if gate_case == 1 else (-vg * ahi, vg * alo))
                        local[j, 2, 0] += gl * nx
                        local[j, 2, 1] += gl * ny
                        local[j, 2, 2] += gl * nz
                        local[j, 3, 0] += gu * nx
                        local[j, 3, 1] += gu * ny
                        local[j, 3, 2] += gu * nz
                    continue
                common = source_weights[j] * intensity
                # Chain rule through source position, tangent, visibility and acceptance.
                for k in range(mode_count):
                    dpx = position_jacobian[j, 0, k]
                    dpy = position_jacobian[j, 1, k]
                    dpz = position_jacobian[j, 2, k]
                    dr = -(dx * dpx + dy * dpy + dz * dpz) / rgeom
                    drx = (-dpx - dx * invr * dr) * invr
                    dry = (-dpy - dy * invr * dr) * invr
                    drz = (-dpz - dz * invr * dr) * invr
                    dtux = tangent_jacobian[j, 0, k]
                    dtuy = tangent_jacobian[j, 1, k]
                    dtuz = tangent_jacobian[j, 2, k]
                    dangular = (dtux * dx * invr + dtuy * dy * invr + dtuz * dz * invr + ux * drx + uy * dry + uz * drz)
                    if angular_clamped:
                        dangular = 0.0
                    dcost = -(drx * nx + dry * ny + drz * nz)
                    if cost_clamped:
                        dcost = 0.0
                    dvis_seg = 0.0
                    if gate_case != 0:
                        dalo = (
                            lower_jacobian[j, 0, k] * nx + lower_jacobian[j, 1, k] * ny + lower_jacobian[j, 2, k] * nz
                        )
                        dahi = (
                            upper_jacobian[j, 0, k] * nx + upper_jacobian[j, 1, k] * ny + upper_jacobian[j, 2, k] * nz
                        )
                        if gate_case == 1:
                            dvis_seg = (ahi * dalo - alo * dahi) / (gate_den * gate_den)
                        else:
                            dvis_seg = (alo * dahi - ahi * dalo) / (gate_den * gate_den)
                    dvis = dvis_dcost * dcost
                    dkern = 0.0 if angular_table_clamped else dkern_du * dangular
                    dpwr = acceptance_slope * dcost
                    base_optical_derivative = (dradial_dr * dr * acceptance + radial * dpwr)
                    optical_derivative = base_optical_derivative
                    if apply_efficiency != 0:
                        optical_derivative = (
                            base_optical_derivative * rel_eff + base_optical_factor * rel_eff_slope * dcost
                        )
                    contribution_derivative = common * (
                        optical_derivative * angular_yield * visibility * visible_fraction + optical_factor * dkern *
                        visibility * visible_fraction + optical_factor * angular_yield * dvis * visible_fraction +
                        optical_factor * angular_yield * visibility * dvis_seg
                    )
                    if math.isfinite(contribution_derivative):
                        if resolved:
                            source_charge_jacobian[j, i, k] = contribution_derivative
                        else:
                            jrow[k] += contribution_derivative
                    if resolved:
                        source_time_jacobian[j, i, k] = time_per_mm * dr
            if not resolved:
                source_charge[0, i] = charge_sum
                for k in range(mode_count):
                    source_charge_jacobian[0, i, k] = jrow[k]
        if reverse:
            return source_charge, source_arrival_time, local
        if not differentiate:
            return source_charge, source_arrival_time
        if not resolved:
            return source_charge[0], source_charge_jacobian[0]
        return (source_charge, source_arrival_time, source_charge_jacobian, source_time_jacobian)

    return electron_kernel
