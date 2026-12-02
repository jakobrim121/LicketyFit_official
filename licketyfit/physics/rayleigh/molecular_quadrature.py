"""First-interaction quadrature along Cherenkov photons emitted by a straight muon.

Distances are millimetres. Boundary and quadrature ordering preserve the supplied scalar model; no fast-math
reassociation is enabled here.
"""

import math
import numpy as np
from numba import njit
from ...detectors.photon_boundary import photon_exit_distance

LIGHT_SPEED_MM_NS = 299.792458

@njit(cache=True)
def integrate_interactions(
    start, direction, e1, e2, source_distance, source_weight, betas, particle_time, cherenkov_weight, azimuth,
    azimuth_weight, interaction_nodes, interaction_weights, valid_channel, hazard, incident_attenuation,
    outgoing_attenuation, n_phase, n_group_in, n_group_out, depolarization, wavelength_in, wavelength_out, intensity,
    primary_normalization, start_time_ns, face_nx, face_nz, n_sides, apothem_mm, y_min_mm, y_max_mm, boundary_points,
    boundary_normals, use_convex_planes, dome_centres, dome_axes, dome_radius_mm, dome_cap_cut_mm, include_domes
):
    """Integrate emission position, cone azimuth and first-interaction distance.

    Channel 0 is Rayleigh and channel 1 is Raman. Spectral parameters have shape (muon quadrature node, channel). The
    returned arrays are allocated to maximum size; the last return value gives their populated prefix.
    """
    nt = source_distance.size
    nphi = azimuth.shape[2]
    nu = interaction_nodes.size
    max_nodes = nt * 2 * nphi * nu
    position = np.empty((max_nodes, 3), dtype=np.float64)
    incident = np.empty((max_nodes, 3), dtype=np.float64)
    polarization = np.empty((max_nodes, 3), dtype=np.float64)
    weight = np.empty(max_nodes, dtype=np.float64)
    channel_out = np.empty(max_nodes, dtype=np.int8)
    outgoing_coeff = np.empty(max_nodes, dtype=np.float64)
    dep_out = np.empty(max_nodes, dtype=np.float64)
    ng_out = np.empty(max_nodes, dtype=np.float64)
    base_time = np.empty(max_nodes, dtype=np.float64)
    wl_in_out = np.empty(max_nodes, dtype=np.float64)
    wl_out_out = np.empty(max_nodes, dtype=np.float64)
    source_s = np.empty(max_nodes, dtype=np.float64)
    incident_path = np.empty(max_nodes, dtype=np.float64)
    count = 0
    dx0 = direction[0]
    dy0 = direction[1]
    dz0 = direction[2]
    for it in range(nt):
        beta = betas[it]
        ft = cherenkov_weight[it]
        if not 0.0 < beta <= 1.0 or ft <= 0.0:
            continue
        s = source_distance[it]
        sx = start[0] + s * dx0
        sy = start[1] + s * dy0
        sz = start[2] + s * dz0
        prefactor = intensity * primary_normalization * ft * source_weight[it]
        for ch in range(2):
            if valid_channel[it, ch] == 0:
                continue
            ctc = 1.0 / (beta * n_phase[it, ch])
            if ctc >= 1.0:
                continue
            if ctc < -1.0:
                ctc = -1.0
            stc = math.sqrt(max(1.0 - ctc * ctc, 0.0))
            for iphi in range(nphi):
                if azimuth_weight[it, ch, iphi] <= 0.0:
                    continue
                pref = prefactor * azimuth_weight[it, ch, iphi]
                phi = azimuth[it, ch, iphi]
                cp = math.cos(phi)
                sp = math.sin(phi)
                kx = ctc * dx0 + stc * cp * e1[0] + stc * sp * e2[0]
                ky = ctc * dy0 + stc * cp * e1[1] + stc * sp * e2[1]
                kz = ctc * dz0 + stc * cp * e1[2] + stc * sp * e2[2]
                kn = math.sqrt(kx * kx + ky * ky + kz * kz)
                if kn <= 0.0:
                    continue
                kx /= kn
                ky /= kn
                kz /= kn
                # Cherenkov polarization lies in the muon/photon plane.
                dk = dx0 * kx + dy0 * ky + dz0 * kz
                ex = dx0 - dk * kx
                ey = dy0 - dk * ky
                ez = dz0 - dk * kz
                en = math.sqrt(ex * ex + ey * ey + ez * ez)
                if en <= 0.0:
                    continue
                ex /= en
                ey /= en
                ez /= en
                T = photon_exit_distance(
                    sx, sy, sz, kx, ky, kz, face_nx, face_nz, n_sides, apothem_mm, y_min_mm, y_max_mm, boundary_points,
                    boundary_normals, use_convex_planes, dome_centres, dome_axes, dome_radius_mm, dome_cap_cut_mm,
                    include_domes
                )
                if T <= 0.0:
                    continue
                halfT = 0.5 * T
                for iu in range(nu):
                    u = halfT * (interaction_nodes[iu] + 1.0)
                    du = halfT * interaction_weights[iu]
                    # Channel hazard times survival to the first interaction.
                    amp = (pref * hazard[it, ch] * du * math.exp(-incident_attenuation[it, ch] * u))
                    if amp <= 0.0:
                        continue
                    position[count, 0] = sx + u * kx
                    position[count, 1] = sy + u * ky
                    position[count, 2] = sz + u * kz
                    incident[count, 0] = kx
                    incident[count, 1] = ky
                    incident[count, 2] = kz
                    polarization[count, 0] = ex
                    polarization[count, 1] = ey
                    polarization[count, 2] = ez
                    weight[count] = amp
                    channel_out[count] = np.int8(ch)
                    outgoing_coeff[count] = outgoing_attenuation[it, ch]
                    dep_out[count] = depolarization[it, ch]
                    ng_out[count] = n_group_out[it, ch]
                    base_time[count] = (start_time_ns + particle_time[it] + n_group_in[it, ch] * u / LIGHT_SPEED_MM_NS)
                    wl_in_out[count] = wavelength_in[it, ch]
                    wl_out_out[count] = wavelength_out[it, ch]
                    source_s[count] = s
                    incident_path[count] = u
                    count += 1
    return (
        position, incident, polarization, weight, channel_out, outgoing_coeff, dep_out, ng_out, base_time, wl_in_out,
        wl_out_out, source_s, incident_path, count
    )
