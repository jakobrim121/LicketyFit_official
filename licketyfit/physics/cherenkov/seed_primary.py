"""Primary-light approximation used only to obtain a fast straight seed.

The refined fit uses wavelength-resolved curved emission instead. This seed retains the supplied single phase index,
root-overlap endpoint and analytic cone-density Jacobian. Detector PMT response is captured once at construction.

Photon path and muon speed for the seed's direct-light survival integral.

The refined primary model instead integrates the spectrum at curved source segments. This cheap seed approximation
assigns one cone root to each PMT.
"""

from functools import lru_cache
import math
import numpy as np
from numba import njit
from .seed_endpoint import endpoint_overlap, interpolate_stopping_power

@njit(cache=True)
def prepare_paths(
    position, start, direction, raw_root, collapse_weight, collapsed_root, energy_mev, length_mm, mass_mev,
    fallback_beta
):
    """Return beta, photon distance and the bounded emission coordinate.

    The 0.01 mm distance regularizer is part of the supplied seed model. Keep ordinary arithmetic here: reassociation
    would change the spectral lookup.
    """
    count = len(position)
    beta = np.empty(count)
    photon_distance = np.empty(count)
    emission_distance = np.empty(count)
    maximum = max(length_mm, 0.0)
    for i in range(count):
        root = collapsed_root[i] if collapse_weight[i] > 0.0 else raw_root[i]
        root = min(max(root, 0.0), maximum)
        emission_distance[i] = root
        dx = position[i, 0] - (start[0] + root * direction[0])
        dy = position[i, 1] - (start[1] + root * direction[1])
        dz = position[i, 2] - (start[2] + root * direction[2])
        photon_distance[i] = math.sqrt((dx * dx + dy * dy) + dz * dz) + 0.01
        gamma = 1.0 + max(energy_mev[i], 0.0) / mass_mev
        beta_squared = max(1.0 - 1.0 / max(gamma * gamma, 1.0), 0.0)
        value = math.sqrt(beta_squared)
        beta[i] = value if math.isfinite(value) and value > 0.0 else fallback_beta
    return beta, photon_distance, emission_distance

@lru_cache(maxsize=8)
def make_seed_primary(acceptance):
    pl_y0, pl_yinf = acceptance.low, acceptance.high
    pl_nfit = acceptance.exponent
    pl_x50n = acceptance.half_power
    pl_max = acceptance.normalization

    @njit(cache=True, fastmath=True)
    def seed_primary(
        receiver_position, receiver_normal, raw_distance_mm, collapse_weight, collapsed_distance_mm,
        emission_energy_mev, start_mm, direction, module_type, relative_efficiency, stopping_energy_grid,
        stopping_power_grid, primary_normalization, primary_aperture_mm, endpoint_scope, endpoint_aperture_mm,
        track_length, phase_index, mass_mev, intensity, start_time_ns, velocity_mm_ns, light_speed_mm_ns, need_times,
        facing_width, centred_visibility
    ):
        """Straight seed charge with finite-aperture root overlap and analytic cone density."""
        receiver_count = receiver_position.shape[0]
        charge = np.zeros(receiver_count, dtype=np.float64)
        if need_times:
            time = np.empty(receiver_count, dtype=np.float64)
        else:
            time = np.empty(0, dtype=np.float64)
        n_grid = relative_efficiency.shape[1]
        nde = stopping_energy_grid.shape[0]
        tdx = direction[0]
        tdy = direction[1]
        tdz = direction[2]
        # Each PMT is independent; no receiver reduction is reordered.
        for i in range(receiver_count):
            scale = collapse_weight[i]
            if scale > 0.0:
                emission_distance = collapsed_distance_mm[i]
            else:
                emission_distance = raw_distance_mm[i]
            if scale <= 0.0:
                emission_distance = 0.0
            else:
                # Project the PMT disk into cone-root coordinates; its overlap with the finite track softens the
                # endpoint.
                s_center_endpoint = emission_distance
                yx = receiver_position[i, 0] - start_mm[0]
                yy = receiver_position[i, 1] - start_mm[1]
                yz = receiver_position[i, 2] - start_mm[2]
                u_line = yx * tdx + yy * tdy + yz * tdz
                bx = yx - u_line * tdx
                by = yy - u_line * tdy
                bz = yz - u_line * tdz
                rho = math.sqrt(bx * bx + by * by + bz * bz)
                Eep = emission_energy_mev[i]
                gamma_ep = 1.0 + Eep / mass_mev
                beta2_ep = 1.0 - 1.0 / max(gamma_ep * gamma_ep, 1e-30)
                if beta2_ep < 0.0:
                    beta2_ep = 0.0
                beta_ep = math.sqrt(beta2_ep)
                if phase_index * beta_ep > 1.0:
                    cos_tc_ep = 1.0 / (phase_index * beta_ep)
                    if cos_tc_ep > 1.0:
                        cos_tc_ep = 1.0
                    elif cos_tc_ep < -1.0:
                        cos_tc_ep = -1.0
                    sin2_tc_ep = 1.0 - cos_tc_ep * cos_tc_ep
                    if sin2_tc_ep < 1e-18:
                        sin2_tc_ep = 1e-18
                    sin_tc_ep = math.sqrt(sin2_tc_ep)
                    cot_ep = cos_tc_ep / sin_tc_ep
                    dEdx_ep = interpolate_stopping_power(Eep, stopping_energy_grid, stopping_power_grid)
                    dc_ds_ep = dEdx_ep / (phase_index * mass_mev * beta_ep**3 * gamma_ep**3)
                    d_cot_ds_ep = dc_ds_ep / (sin2_tc_ep * sin_tc_ep)
                else:
                    cot_ep = 0.0
                    d_cot_ds_ep = 0.0
                if rho > 1e-12 and math.isfinite(cot_ep):
                    denom_root = 1.0 + rho * d_cot_ds_ep
                    if not math.isfinite(denom_root) or denom_root <= 1e-12:
                        denom_root = 1.0
                    gx = (tdx - cot_ep * bx / rho) / denom_root
                    gy = (tdy - cot_ep * by / rho) / denom_root
                    gz = (tdz - cot_ep * bz / rho) / denom_root
                else:
                    gx = tdx
                    gy = tdy
                    gz = tdz
                nx = receiver_normal[i, 0]
                ny = receiver_normal[i, 1]
                nz = receiver_normal[i, 2]
                n2 = nx * nx + ny * ny + nz * nz
                if n2 > 1e-18:
                    gd = (gx * nx + gy * ny + gz * nz) / n2
                    gpx = gx - gd * nx
                    gpy = gy - gd * ny
                    gpz = gz - gd * nz
                else:
                    gpx = gx
                    gpy = gy
                    gpz = gz
                h_endpoint = endpoint_aperture_mm * math.sqrt(gpx * gpx + gpy * gpy + gpz * gpz)
                w_endpoint, _ = endpoint_overlap(s_center_endpoint, track_length, h_endpoint, endpoint_scope)
                scale = scale * w_endpoint
                if w_endpoint > 0.0:
                    if emission_distance < 0.0:
                        emission_distance = 0.0
                    elif emission_distance > track_length:
                        emission_distance = track_length
                else:
                    scale = 0.0
                    emission_distance = 0.0
            # Geometry and the approximate seed clock share the clipped root.
            ex = start_mm[0] + emission_distance * tdx
            ey = start_mm[1] + emission_distance * tdy
            ez = start_mm[2] + emission_distance * tdz
            dx = receiver_position[i, 0] - ex
            dy = receiver_position[i, 1] - ey
            dz = receiver_position[i, 2] - ez
            r = math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01
            facing_cosine = (
                -(dx * receiver_normal[i, 0] + dy * receiver_normal[i, 1] + dz * receiver_normal[i, 2]) / r
            )
            if facing_width > 0.0 and centred_visibility != 0:
                valid_cost = (math.isfinite(facing_cosine) and facing_cosine > -facing_width)
                if facing_cosine >= facing_width:
                    visibility = 1.0
                elif facing_cosine <= -facing_width:
                    visibility = 0.0
                else:
                    u_s = (facing_cosine + facing_width) / (2.0 * facing_width)
                    visibility = u_s * u_s * (3.0 - 2.0 * u_s)
            else:
                valid_cost = math.isfinite(facing_cosine) and facing_cosine > 0.0
                if facing_width > 0.0:
                    if facing_cosine <= 0.0:
                        visibility = 0.0
                    elif facing_cosine >= facing_width:
                        visibility = 1.0
                    else:
                        u_s = facing_cosine / facing_width
                        visibility = u_s * u_s * (3.0 - 2.0 * u_s)
                else:
                    visibility = 1.0
            if not valid_cost:
                scale = 0.0
            if need_times:
                time[i] = (start_time_ns + emission_distance / velocity_mm_ns + r * phase_index / light_speed_mm_ns)
            active = scale > 0.0 and valid_cost
            if not active:
                continue
            # Photocathode acceptance is followed by module calibration.
            x = facing_cosine
            if x < 0.0:
                x = 0.0
            elif x > 1.0:
                x = 1.0
            xn = x**pl_nfit
            angular_response = (pl_y0 + (pl_yinf - pl_y0) * (xn / (xn + pl_x50n))) / pl_max
            E = emission_energy_mev[i]
            gamma = 1.0 + E / mass_mev
            g2 = gamma * gamma
            beta2 = 1.0 - 1.0 / g2
            if beta2 < 0.0:
                beta2 = 0.0
            beta = math.sqrt(beta2)
            # The cone density includes the changing angle as the muon loses energy and the finite photocathode
            # aperture.
            geometric_yield = 0.0
            if phase_index * beta > 1.0:
                cos_tc = 1.0 / (phase_index * beta)
                sin2_tc = 1.0 - cos_tc * cos_tc
                if E <= stopping_energy_grid[0]:
                    dEdx = stopping_power_grid[0]
                elif E >= stopping_energy_grid[nde - 1]:
                    dEdx = stopping_power_grid[nde - 1]
                else:
                    lo = 0
                    hi = nde
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if stopping_energy_grid[mid] < E:
                            lo = mid + 1
                        else:
                            hi = mid
                    x0 = stopping_energy_grid[lo - 1]
                    x1 = stopping_energy_grid[lo]
                    y0 = stopping_power_grid[lo - 1]
                    y1 = stopping_power_grid[lo]
                    dEdx = y0 + (E - x0) / (x1 - x0) * (y1 - y0)
                dc_ds = dEdx / (phase_index * mass_mev * beta**3 * gamma**3)
                r_eff = math.sqrt(r * r + primary_aperture_mm * primary_aperture_mm)
                denom = r_eff * sin2_tc + r_eff * r_eff * dc_ds
                if math.isfinite(denom) and denom > 0.0:
                    geometric_yield = (1.0 / denom * primary_normalization * angular_response)
            rel = 1.0
            code = module_type[i]
            if code >= 0 and code < relative_efficiency.shape[0] and (n_grid >= 2):
                xc = facing_cosine
                if xc < 0.0:
                    xc = 0.0
                elif xc > 1.0:
                    xc = 1.0
                xc *= n_grid - 1
                i0 = int(math.floor(xc))
                if i0 < 0:
                    i0 = 0
                elif i0 > n_grid - 2:
                    i0 = n_grid - 2
                t = xc - i0
                rel = relative_efficiency[code,
                                          i0] + t * (relative_efficiency[code, i0 + 1] - relative_efficiency[code, i0])
            charge[i] = intensity * geometric_yield * scale * rel * visibility
        return (charge, time)

    return seed_primary
