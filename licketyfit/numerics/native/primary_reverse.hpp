// Wavelength-resolved primary Cherenkov light; lengths in mm, times in ns.
// Segment midpoints provide geometry, but Gaussian cone support is integrated
// between both endpoints. Residual scattering and the PMT disk's angular
// second moment broaden each wavelength's cone. Absorption/scattering removal
// and group velocity use the same wavelength as the emission-angle law.
//
// Compiler policy selects contraction. Each output retains its configured
// accumulation order; algebraic reassociation can change fit trajectories.
#include "primary_interval.hpp"
#include "acceptance_table.hpp"

// Only geometric fields depend on receiver; source energy/covariance is shared.
struct ReceiverSegment : Segment {
    ReceiverLanes position_x, position_y, position_z;
    ReceiverLanes tangent_x, tangent_y, tangent_z, tangent_norm;
};
struct ReceiverSegmentDerivative {
    ReceiverLanes position_x, position_y, position_z, tangent_x, tangent_y, tangent_z;
};

// Two entry points use the same photon integrand. Weighted mode contracts
// charge and arrival-time scores; unweighted mode exposes the path Jacobian.
// The choice is fixed at compilation and introduces no runtime branch.
extern "C" int LF_PRIMARY_REVERSE_NAME(
    int receiver_count, int node_count, int mode_count, const double *receiver_position, const double *receiver_normal,
    const double *distance, const double *position, const double *tangent, const double *position_derivative,
    const double *tangent_derivative, const double *beta, const double *cone_cosine, const double *particle_time,
    const double *residual_covariance, const double *e1, const double *e2, const double *frame_derivative,
    double aperture, double yield_normalization, double reference_radius, double intensity, double start_time,
    double mean_time_per_mm, double facing_width, int facing_centered, double chromatic_cosine_variance,
    int support_only, int wavelength_count, const double *phase, const double *spectral_weight,
    const double *attenuation, double reference_saturation, const double *wavelength_time_per_mm, int apply_efficiency,
    int efficiency_bins, const int64_t *module_type, const double *efficiency_table, const double *acceptance,
    double *charge, double *mean_time, double *mean_emission_distance, double *spectral_charge, double *spectral_time,
    double *charge_jacobian, double *time_jacobian, double *spectral_charge_jacobian, double *spectral_time_jacobian) {
    constexpr bool weighted = LF_PRIMARY_REVERSE_WEIGHTED;
    if (receiver_count < 0 || node_count < 2 || wavelength_count < 1) return 1;
    const ReceiverLanes zero = broadcast(0.), one = broadcast(1.);
    std::vector<Segment> segments(node_count - 1);
    std::vector<double> weights((node_count - 1) * wavelength_count), inv0((node_count - 1) * wavelength_count),
        inv1((node_count - 1) * wavelength_count);
    const double pmin = *std::min_element(phase, phase + wavelength_count),
                 pmax = *std::max_element(phase, phase + wavelength_count);
    // Prepare source quantities once, independent of receivers.
    for (int segment_index = 0; segment_index < node_count - 1; ++segment_index) {
        Segment &segment = segments[segment_index];
        segment.length = distance[segment_index + 1] - distance[segment_index];
        segment.position_variance =
            .5 * (residual_covariance[4 * segment_index] + residual_covariance[4 * segment_index + 4]);
        segment.cross_covariance =
            .5 * (residual_covariance[4 * segment_index + 1] + residual_covariance[4 * segment_index + 5]);
        segment.slope_variance =
            .5 * (residual_covariance[4 * segment_index + 3] + residual_covariance[4 * segment_index + 7]);
        double bm = .5 * (beta[segment_index] + beta[segment_index + 1]);
        segment.chromatic_variance = chromatic_cosine_variance / (bm * bm);
        double betamin = std::min(beta[segment_index], beta[segment_index + 1]);
        segment.chromatic_bound = chromatic_cosine_variance / (betamin * betamin);
        segment.yield_scale = intensity * yield_normalization * segment.length;
        for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
            double b0 = beta[segment_index] * phase[wavelength], b1 = beta[segment_index + 1] * phase[wavelength];
            weights[segment_index * wavelength_count + wavelength] =
                spectral_weight[wavelength] * .5 *
                (std::max(1. - 1. / (b0 * b0), 0.) + std::max(1. - 1. / (b1 * b1), 0.)) / reference_saturation;
            inv0[segment_index * wavelength_count + wavelength] = 1. / b0;
            inv1[segment_index * wavelength_count + wavelength] = 1. / b1;
        }
        segment.emission_distance = .5 * (distance[segment_index] + distance[segment_index + 1]);
        segment.emission_time = start_time + .5 * (particle_time[segment_index] + particle_time[segment_index + 1]);
    }
    std::fill(charge_jacobian, charge_jacobian + size_t(node_count) * 3 * receiver_count, 0.);
    std::fill(time_jacobian, time_jacobian + size_t(node_count) * 3 * receiver_count, 0.);
    if constexpr (weighted)
        std::fill(spectral_charge_jacobian, spectral_charge_jacobian + size_t(6) * receiver_count, 0.);
    // position_derivative: total-charge weights; tangent_derivative: spectral
    // mass weights; frame_derivative: spectral first-moment weights.
    // charge_jacobian/time_jacobian: path position/tangent pullbacks.
    // spectral_charge_jacobian: residual-scattering frame pullback.
    // Accumulate path intervals in their original order for each receiver.
    for (int first = 0; first < receiver_count; first += 8) {
        int width = std::min(8, receiver_count - first);
        __mmask8 valid = (1u << width) - 1;
        ReceiverLanes px = {}, py = {}, pz = {}, nx = {}, ny = {}, nz = {};
        for (int j = 0; j < 8; ++j) {
            int i = first + std::min(j, width - 1);
            px[j] = receiver_position[3 * i];
            py[j] = receiver_position[3 * i + 1];
            pz[j] = receiver_position[3 * i + 2];
            nx[j] = receiver_normal[3 * i];
            ny[j] = receiver_normal[3 * i + 1];
            nz[j] = receiver_normal[3 * i + 2];
        }
        auto load = [&](const double *base, int row) {
            return _mm512_mask_loadu_pd(broadcast(base[size_t(row) * receiver_count + first]), valid,
                                        base + size_t(row) * receiver_count + first);
        };
        ReceiverLanes dx = px - load(position, 0), dy = py - load(position, 1), dz = pz - load(position, 2);
        ReceiverLanes r0 = lane_sqrt(dx * dx + dy * dy + dz * dz), rx = dx / r0, ry = dy / r0, rz = dz / r0;
        ReceiverLanes endpoint_x = rx, endpoint_y = ry, endpoint_z = rz,
                      endpoint_cv = load(tangent, 0) * rx + load(tangent, 1) * ry + load(tangent, 2) * rz;
        ReceiverLanes f0 = endpoint_cv - cone_cosine[0];
        ReceiverLanes charge_sum = {}, time_sum = {}, distance_sum = {};
        std::vector<ReceiverLanes> component(wavelength_count), component0(wavelength_count),
            component1(wavelength_count), component_sigma(wavelength_count), component_r(wavelength_count);
        std::vector<ReceiverLanes> charge_derivative_sum(mode_count);
        for (int segment_index = 0; segment_index < node_count - 1; ++segment_index) {
            ReceiverSegment segment;
            static_cast<Segment &>(segment) = segments[segment_index];
            segment.position_x = .5 * (load(position, 3 * segment_index) + load(position, 3 * segment_index + 3));
            segment.position_y = .5 * (load(position, 3 * segment_index + 1) + load(position, 3 * segment_index + 4));
            segment.position_z = .5 * (load(position, 3 * segment_index + 2) + load(position, 3 * segment_index + 5));
            segment.tangent_x = .5 * (load(tangent, 3 * segment_index) + load(tangent, 3 * segment_index + 3));
            segment.tangent_y = .5 * (load(tangent, 3 * segment_index + 1) + load(tangent, 3 * segment_index + 4));
            segment.tangent_z = .5 * (load(tangent, 3 * segment_index + 2) + load(tangent, 3 * segment_index + 5));
            ReceiverLanes tn = lane_sqrt(segment.tangent_x * segment.tangent_x + segment.tangent_y * segment.tangent_y +
                                         segment.tangent_z * segment.tangent_z);
            segment.tangent_norm = tn;
            segment.tangent_x /= tn;
            segment.tangent_y /= tn;
            segment.tangent_z /= tn;

            __mmask8 active = valid;
            if (support_only) {
                active &= ~_mm512_cmp_pd_mask(charge_sum, zero, _CMP_GT_OQ);
                if (!active) break;
            }
            ReceiverLanes dx1 = px - load(position, 3 * segment_index + 3),
                          dy1 = py - load(position, 3 * segment_index + 4),
                          dz1 = pz - load(position, 3 * segment_index + 5);
            ReceiverLanes r1 = lane_sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1), rx1 = dx1 / r1, ry1 = dy1 / r1,
                          rz1 = dz1 / r1;
            ReceiverLanes cv1 = load(tangent, 3 * segment_index + 3) * rx1 +
                                load(tangent, 3 * segment_index + 4) * ry1 + load(tangent, 3 * segment_index + 5) * rz1;
            ReceiverLanes f1 = cv1 - cone_cosine[segment_index + 1];
            ReceiverLanes lower = lane_min(f0 + cone_cosine[segment_index] - 1. / (beta[segment_index] * pmin),
                                           f1 + cone_cosine[segment_index + 1] - 1. / (beta[segment_index + 1] * pmin));
            ReceiverLanes upper = lane_max(f0 + cone_cosine[segment_index] - 1. / (beta[segment_index] * pmax),
                                           f1 + cone_cosine[segment_index + 1] - 1. / (beta[segment_index + 1] * pmax));
            ReceiverLanes rmin = lane_max(lane_min(r0, r1) - segment.length, one);
            ReceiverLanes vmax = segment.slope_variance + 2. * std::abs(segment.cross_covariance) / rmin +
                                 (segment.position_variance + .25 * aperture * aperture) / (rmin * rmin) +
                                 segment.chromatic_bound;
            ReceiverLanes bound = 8. * lane_sqrt(lane_max(vmax, broadcast(1.e-14)));
            active &= ~(_mm512_cmp_pd_mask(lower, bound, _CMP_GT_OQ) | _mm512_cmp_pd_mask(upper, -bound, _CMP_LT_OQ));
            ReceiverLanes oldf = f0, oldr = r0, rx0 = endpoint_x, ry0 = endpoint_y, rz0 = endpoint_z, cv0 = endpoint_cv;
            r0 = r1;
            f0 = f1;
            endpoint_x = rx1;
            endpoint_y = ry1;
            endpoint_z = rz1;
            endpoint_cv = cv1;
            if (!active) continue;
            dx = px - segment.position_x;
            dy = py - segment.position_y;
            dz = pz - segment.position_z;
            ReceiverLanes r = lane_sqrt(dx * dx + dy * dy + dz * dz);
            rx = dx / r;
            ry = dy / r;
            rz = dz / r;
            ReceiverLanes facing = -(rx * nx + ry * ny + rz * nz), vis;
            if (facing_width <= 0.)
                vis = (facing > zero) ? one : zero;
            else {
                ReceiverLanes u =
                    facing_centered ? (facing + facing_width) / (2. * facing_width) : facing / facing_width;
                u = lane_max(zero, lane_min(one, u));
                vis = u * u * (3. - 2. * u);
            }
            active &= _mm512_cmp_pd_mask(vis, zero, _CMP_GT_OQ);
            if (!active) continue;
            ReceiverLanes cv = segment.tangent_x * rx + segment.tangent_y * ry + segment.tangent_z * rz,
                          gx = (segment.tangent_x - cv * rx) / r, gy = (segment.tangent_y - cv * ry) / r,
                          gz = (segment.tangent_z - cv * rz) / r;
            ReceiverLanes gn = gx * nx + gy * ny + gz * nz, gpx = gx - gn * nx, gpy = gy - gn * ny, gpz = gz - gn * nz;
            ReceiverLanes b1 = rx * e1[0] + ry * e1[1] + rz * e1[2], b2 = rx * e2[0] + ry * e2[1] + rz * e2[2];
            ReceiverLanes a1 = -(gx * e1[0] + gy * e1[1] + gz * e1[2]), a2 = -(gx * e2[0] + gy * e2[1] + gz * e2[2]);
            // Project the displacement/slope covariance onto cone residual.
            ReceiverLanes variance =
                segment.slope_variance * (b1 * b1 + b2 * b2) + 2. * segment.cross_covariance * (a1 * b1 + a2 * b2) +
                segment.position_variance * (a1 * a1 + a2 * a2) +
                .25 * aperture * aperture * (gpx * gpx + gpy * gpy + gpz * gpz) + segment.chromatic_variance;
            ReceiverLanes sigma = lane_sqrt(lane_max(variance, broadcast(1.e-14)));
            active &= ~(_mm512_cmp_pd_mask(lower, 8. * sigma, _CMP_GT_OQ) |
                        _mm512_cmp_pd_mask(upper, -8. * sigma, _CMP_LT_OQ));
            if (!active) continue;
            // Sum wavelengths only after evaluating their own cone and attenuation.
            ReceiverLanes integral = {}, dj0 = {}, dj1 = {}, djs = {}, djr = {}, unweighted_integral = {},
                          arrival_radial = {};
            for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
                component[wavelength] = component0[wavelength] = component1[wavelength] = component_sigma[wavelength] =
                    component_r[wavelength] = zero;
                if (weights[segment_index * wavelength_count + wavelength] <= 0.) continue;
                ReceiverLanes ff0 = oldf + cone_cosine[segment_index] -
                                    inv0[segment_index * wavelength_count + wavelength],
                              ff1 = f1 + cone_cosine[segment_index + 1] -
                                    inv1[segment_index * wavelength_count + wavelength];
                __mmask8 use = active;
                use &= ~(_mm512_cmp_pd_mask(lane_min(ff0, ff1), 8. * sigma, _CMP_GT_OQ) |
                         _mm512_cmp_pd_mask(lane_max(ff0, ff1), -8. * sigma, _CMP_LT_OQ));
                if (!use) continue;
                IntervalDerivative ii = interval_derivative(ff0, ff1, sigma, use);
                ReceiverLanes jj = ii.value, ww = {};
                ReceiverLanes exponent = _mm512_mask_mov_pd(zero, use, -attenuation[wavelength] * r);
                ww = _mm512_mask_mov_pd(
                    zero, use, weights[segment_index * wavelength_count + wavelength] * _ZGVeN8v_exp(exponent));
                component[wavelength] = ww * jj;
                component0[wavelength] = ww * ii.start;
                component1[wavelength] = ww * ii.end;
                component_sigma[wavelength] = ww * ii.width;
                component_r[wavelength] = -attenuation[wavelength] * ww * jj;
                if constexpr (weighted) {
                    ReceiverLanes moment_score = load(frame_derivative, wavelength);
                    ReceiverLanes arrival = segment.emission_time + r * wavelength_time_per_mm[wavelength];
                    ReceiverLanes score =
                        load(position_derivative, 0) + load(tangent_derivative, wavelength) + moment_score * arrival;
                    unweighted_integral += component[wavelength];
                    integral += score * component[wavelength];
                    dj0 += score * component0[wavelength];
                    dj1 += score * component1[wavelength];
                    djs += score * component_sigma[wavelength];
                    djr += score * component_r[wavelength];
                    arrival_radial += moment_score * component[wavelength] * wavelength_time_per_mm[wavelength];
                } else {
                    integral += component[wavelength];
                    dj0 += component0[wavelength];
                    dj1 += component1[wavelength];
                    djs += component_sigma[wavelength];
                    djr -= attenuation[wavelength] * ww * jj;
                }
            }
            if constexpr (weighted)
                active &= _mm512_cmp_pd_mask(unweighted_integral, zero, _CMP_GT_OQ);
            else
                active &= _mm512_cmp_pd_mask(integral, zero, _CMP_GT_OQ);
            if (!active) continue;
            ReceiverLanes sv = one;
            ReceiverLanes reff = r * r + reference_radius * reference_radius;
            ReceiverLanes power = {}, power_der = {};
            if (int(acceptance[7])) {
                auto response = acceptance_table(facing, acceptance);
                power = response.value;
                power_der = _mm512_maskz_mov_pd(active, response.slope);
            } else {
                ReceiverLanes cn = acceptance_power(lane_max(zero, lane_min(one, facing)), active, acceptance[2]);
                power = (acceptance[0] + (acceptance[1] - acceptance[0]) * (cn / (cn + acceptance[3]))) / acceptance[4];
                ReceiverLanes cface = lane_max(zero, lane_min(one, facing));
                __mmask8 interior =
                    active & _mm512_cmp_pd_mask(facing, zero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(facing, one, _CMP_LT_OQ);
                ReceiverLanes pow_input = _mm512_mask_mov_pd(one, interior, cface);
                ReceiverLanes dpow = _ZGVeN8vv_pow(pow_input, broadcast(acceptance[2] - 1.));
                power_der = _mm512_maskz_mov_pd(interior,
                                                (acceptance[1] - acceptance[0]) * acceptance[2] * dpow * acceptance[3] /
                                                    ((cn + acceptance[3]) * (cn + acceptance[3])) / acceptance[4]);
            }
            ReceiverLanes vis_der = {};
            if (facing_width > 0.) {
                ReceiverLanes u =
                    facing_centered ? (facing + facing_width) / (2. * facing_width) : facing / facing_width;
                __mmask8 within =
                    active & _mm512_cmp_pd_mask(facing, broadcast(facing_centered ? -facing_width : 0.), _CMP_GT_OQ) &
                    _mm512_cmp_pd_mask(facing, broadcast(facing_width), _CMP_LT_OQ);
                vis_der = _mm512_maskz_mov_pd(within, (facing_centered ? 3. : 6.) * u * (1. - u) / facing_width);
            }
            ReceiverLanes re = one, red = {};
            if (apply_efficiency && efficiency_bins >= 2) {
                for (int lane = 0; lane < width; ++lane) {
                    int64_t code = module_type[first + lane];
                    if (code < 0) continue;
                    const double *tab = efficiency_table + code * efficiency_bins;
                    double cost = facing[lane];
                    if (cost <= 0.)
                        re[lane] = tab[0];
                    else if (cost >= 1.)
                        re[lane] = tab[efficiency_bins - 1];
                    else {
                        double x = cost * (efficiency_bins - 1);
                        int i = int(std::floor(x));
                        i = std::max(0, std::min(efficiency_bins - 2, i));
                        double fraction = x - i;
                        re[lane] = tab[i] + fraction * (tab[i + 1] - tab[i]);
                        red[lane] = (tab[i + 1] - tab[i]) * (efficiency_bins - 1);
                    }
                }
            }
            ReceiverLanes angular = power * vis * re,
                          angular_der = (power_der * vis + power * vis_der) * re + power * vis * red;
            ReceiverLanes amp = segment.yield_scale * angular * sv / reff, value;
            if constexpr (weighted)
                value = _mm512_mask_mov_pd(zero, active, amp * unweighted_integral);
            else
                value = _mm512_mask_mov_pd(zero, active, amp * integral);
            charge_sum += value;
            if (!support_only) {
                ReceiverLanes vscore = .5 * amp * djs / sigma;
                ReceiverLanes ba1 = 2. * segment.cross_covariance * b1 + 2. * segment.position_variance * a1;
                ReceiverLanes ba2 = 2. * segment.cross_covariance * b2 + 2. * segment.position_variance * a2;
                ReceiverLanes bb1 = 2. * segment.slope_variance * b1 + 2. * segment.cross_covariance * a1;
                ReceiverLanes bb2 = 2. * segment.slope_variance * b2 + 2. * segment.cross_covariance * a2;
                ReceiverLanes bgx = vscore * (-ba1 * e1[0] - ba2 * e2[0] + .5 * aperture * aperture * gpx);
                ReceiverLanes bgy = vscore * (-ba1 * e1[1] - ba2 * e2[1] + .5 * aperture * aperture * gpy);
                ReceiverLanes bgz = vscore * (-ba1 * e1[2] - ba2 * e2[2] + .5 * aperture * aperture * gpz);
                ReceiverLanes face_score = integral * segment.yield_scale * angular_der / reff;
                ReceiverLanes brx = vscore * (bb1 * e1[0] + bb2 * e2[0]) - face_score * nx;
                ReceiverLanes bry = vscore * (bb1 * e1[1] + bb2 * e2[1]) - face_score * ny;
                ReceiverLanes brz = vscore * (bb1 * e1[2] + bb2 * e2[2]) - face_score * nz;
                ReceiverLanes br;
                if constexpr (weighted)
                    br = amp * (djr + arrival_radial) -
                         integral * segment.yield_scale * angular * 2. * r / (reff * reff);
                else
                    br = amp * djr - integral * segment.yield_scale * angular * 2. * r / (reff * reff);
                ReceiverLanes bcv = -(bgx * rx + bgy * ry + bgz * rz) / r;
                ReceiverLanes btx = bgx / r + bcv * rx, bty = bgy / r + bcv * ry, btz = bgz / r + bcv * rz;
                brx += -cv * bgx / r + bcv * segment.tangent_x;
                bry += -cv * bgy / r + bcv * segment.tangent_y;
                brz += -cv * bgz / r + bcv * segment.tangent_z;
                br -= (bgx * gx + bgy * gy + bgz * gz) / r;
                ReceiverLanes radial = brx * rx + bry * ry + brz * rz;
                ReceiverLanes bpx = (-brx + radial * rx) / r - br * rx;
                ReceiverLanes bpy = (-bry + radial * ry) / r - br * ry;
                ReceiverLanes bpz = (-brz + radial * rz) / r - br * rz;
                ReceiverLanes longitudinal =
                    btx * segment.tangent_x + bty * segment.tangent_y + btz * segment.tangent_z;
                btx = (btx - longitudinal * segment.tangent_x) / segment.tangent_norm;
                bty = (bty - longitudinal * segment.tangent_y) / segment.tangent_norm;
                btz = (btz - longitudinal * segment.tangent_z) / segment.tangent_norm;
                auto add = [&](double *destination, int row, ReceiverLanes increment) {
                    double *at = destination + size_t(row) * receiver_count + first;
                    ReceiverLanes old = _mm512_maskz_loadu_pd(valid, at);
                    _mm512_mask_storeu_pd(at, valid, old + _mm512_maskz_mov_pd(active, increment));
                };
                if constexpr (weighted) {
                    add(spectral_charge_jacobian, 0, vscore * (bb1 * rx - ba1 * gx));
                    add(spectral_charge_jacobian, 1, vscore * (bb1 * ry - ba1 * gy));
                    add(spectral_charge_jacobian, 2, vscore * (bb1 * rz - ba1 * gz));
                    add(spectral_charge_jacobian, 3, vscore * (bb2 * rx - ba2 * gx));
                    add(spectral_charge_jacobian, 4, vscore * (bb2 * ry - ba2 * gy));
                    add(spectral_charge_jacobian, 5, vscore * (bb2 * rz - ba2 * gz));
                }
                ReceiverLanes end0 = amp * dj0, end1 = amp * dj1;
                add(charge_jacobian, 3 * segment_index,
                    .5 * bpx - end0 * (load(tangent, 3 * segment_index) - cv0 * rx0) / oldr);
                add(charge_jacobian, 3 * segment_index + 1,
                    .5 * bpy - end0 * (load(tangent, 3 * segment_index + 1) - cv0 * ry0) / oldr);
                add(charge_jacobian, 3 * segment_index + 2,
                    .5 * bpz - end0 * (load(tangent, 3 * segment_index + 2) - cv0 * rz0) / oldr);
                add(charge_jacobian, 3 * segment_index + 3,
                    .5 * bpx - end1 * (load(tangent, 3 * segment_index + 3) - cv1 * rx1) / r1);
                add(charge_jacobian, 3 * segment_index + 4,
                    .5 * bpy - end1 * (load(tangent, 3 * segment_index + 4) - cv1 * ry1) / r1);
                add(charge_jacobian, 3 * segment_index + 5,
                    .5 * bpz - end1 * (load(tangent, 3 * segment_index + 5) - cv1 * rz1) / r1);
                add(time_jacobian, 3 * segment_index, .5 * btx + end0 * rx0);
                add(time_jacobian, 3 * segment_index + 1, .5 * bty + end0 * ry0);
                add(time_jacobian, 3 * segment_index + 2, .5 * btz + end0 * rz0);
                add(time_jacobian, 3 * segment_index + 3, .5 * btx + end1 * rx1);
                add(time_jacobian, 3 * segment_index + 4, .5 * bty + end1 * ry1);
                add(time_jacobian, 3 * segment_index + 5, .5 * btz + end1 * rz1);
            }
        }
        for (int lane = 0; lane < width; ++lane) {
            charge[first + lane] = charge_sum[lane];
        }
    }
    return 0;
}
