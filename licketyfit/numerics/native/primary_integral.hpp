// Primary Cherenkov emission and its analytic derivatives.
// Output policy changes storage/contraction, not the photon integral.
// All coordinates use mm and ns. Each numbered specialization preserves its
// original scalar summation order, cone endpoints and wavelength transport.
#define LF_PRIMARY_FORWARD 0
#define LF_PRIMARY_JACOBIAN 1
#define LF_PRIMARY_CONTRACTION 2
#define LF_PRIMARY_PATH_JACOBIAN 3
// These policies only select stored outputs. The integrand is shared.
#define LF_PRIMARY_WITH_DERIVATIVES (LF_PRIMARY_OUTPUT != LF_PRIMARY_FORWARD)
#define LF_PRIMARY_WITH_TIMES (LF_PRIMARY_OUTPUT != LF_PRIMARY_PATH_JACOBIAN)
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

extern "C" int LF_PRIMARY_FUNCTION(
    int receiver_count, int node_count,
#if LF_PRIMARY_WITH_DERIVATIVES
    int mode_count,
#endif
    const double *receiver_position, const double *receiver_normal, const double *distance, const double *position,
    const double *tangent,
#if LF_PRIMARY_WITH_DERIVATIVES
    const double *position_derivative, const double *tangent_derivative,
#endif
    const double *beta, const double *cone_cosine, const double *particle_time, const double *residual_covariance,
    const double *e1, const double *e2,
#if LF_PRIMARY_WITH_DERIVATIVES
    const double *frame_derivative,
#endif
    double aperture, double yield_normalization, double reference_radius, double intensity, double start_time,
    double mean_time_per_mm, double facing_width, int facing_centered, double chromatic_cosine_variance,
    int support_only, int wavelength_count, const double *phase, const double *spectral_weight,
    const double *attenuation, double reference_saturation, const double *wavelength_time_per_mm, int apply_efficiency,
    int efficiency_bins, const int64_t *module_type, const double *efficiency_table, const double *acceptance,
    double *charge, double *mean_time, double *mean_emission_distance, double *spectral_charge, double *spectral_time
#if LF_PRIMARY_WITH_DERIVATIVES
    ,
    double *charge_jacobian, double *time_jacobian, double *spectral_charge_jacobian, double *spectral_time_jacobian
#endif
) {
    if (receiver_count < 0 || node_count < 2 || wavelength_count < 1
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
        || mode_count != 1 || support_only
#endif
    )
        return 1;
    const ReceiverLanes zero = broadcast(0.), one = broadcast(1.);
    std::vector<Segment> segments(node_count - 1);
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
    std::vector<SegmentDerivative> segment_derivatives((node_count - 1) * mode_count);
#endif
    std::vector<double> weights((node_count - 1) * wavelength_count), inv0((node_count - 1) * wavelength_count),
        inv1((node_count - 1) * wavelength_count);
    const double pmin = *std::min_element(phase, phase + wavelength_count),
                 pmax = *std::max_element(phase, phase + wavelength_count);
    // Prepare source quantities once, independent of receivers.
    for (int segment_index = 0; segment_index < node_count - 1; ++segment_index) {
        Segment &segment = segments[segment_index];
        segment.length = distance[segment_index + 1] - distance[segment_index];
        segment.position_x = .5 * (position[3 * segment_index] + position[3 * segment_index + 3]);
        segment.position_y = .5 * (position[3 * segment_index + 1] + position[3 * segment_index + 4]);
        segment.position_z = .5 * (position[3 * segment_index + 2] + position[3 * segment_index + 5]);
        segment.tangent_x = .5 * (tangent[3 * segment_index] + tangent[3 * segment_index + 3]);
        segment.tangent_y = .5 * (tangent[3 * segment_index + 1] + tangent[3 * segment_index + 4]);
        segment.tangent_z = .5 * (tangent[3 * segment_index + 2] + tangent[3 * segment_index + 5]);
        double tn = std::sqrt(segment.tangent_x * segment.tangent_x + segment.tangent_y * segment.tangent_y +
                              segment.tangent_z * segment.tangent_z);
#if LF_PRIMARY_WITH_DERIVATIVES
        segment.tangent_norm = tn;
#endif
        segment.tangent_x /= tn;
        segment.tangent_y /= tn;
        segment.tangent_z /= tn;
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
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
        for (int j = 0; j < mode_count; ++j) {
            SegmentDerivative &derivative = segment_derivatives[segment_index * mode_count + j];
            derivative.position_x = .5 * (position_derivative[(3 * segment_index) * mode_count + j] +
                                          position_derivative[(3 * segment_index + 3) * mode_count + j]);
            derivative.position_y = .5 * (position_derivative[(3 * segment_index + 1) * mode_count + j] +
                                          position_derivative[(3 * segment_index + 4) * mode_count + j]);
            derivative.position_z = .5 * (position_derivative[(3 * segment_index + 2) * mode_count + j] +
                                          position_derivative[(3 * segment_index + 5) * mode_count + j]);
            double x = .5 * (tangent_derivative[(3 * segment_index) * mode_count + j] +
                             tangent_derivative[(3 * segment_index + 3) * mode_count + j]);
            double y = .5 * (tangent_derivative[(3 * segment_index + 1) * mode_count + j] +
                             tangent_derivative[(3 * segment_index + 4) * mode_count + j]);
            double z = .5 * (tangent_derivative[(3 * segment_index + 2) * mode_count + j] +
                             tangent_derivative[(3 * segment_index + 5) * mode_count + j]);
            double projection = segment.tangent_x * x + segment.tangent_y * y + segment.tangent_z * z;
            derivative.tangent_x = (x - segment.tangent_x * projection) / segment.tangent_norm;
            derivative.tangent_y = (y - segment.tangent_y * projection) / segment.tangent_norm;
            derivative.tangent_z = (z - segment.tangent_z * projection) / segment.tangent_norm;
        }
#endif
    }
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
    std::vector<ReceiverLanes> spectral_charge_sum(wavelength_count), spectral_time_sum(wavelength_count),
        component(wavelength_count);
#endif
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
        ReceiverLanes dx = px - position[0], dy = py - position[1], dz = pz - position[2];
        ReceiverLanes r0 = lane_sqrt(dx * dx + dy * dy + dz * dz), rx = dx / r0, ry = dy / r0, rz = dz / r0;
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
        ReceiverLanes f0 = tangent[0] * rx + tangent[1] * ry + tangent[2] * rz - cone_cosine[0];
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
        ReceiverLanes endpoint_x = rx, endpoint_y = ry, endpoint_z = rz,
                      endpoint_cv = tangent[0] * rx + tangent[1] * ry + tangent[2] * rz;
        ReceiverLanes f0 = endpoint_cv - cone_cosine[0];
#endif
#if LF_PRIMARY_WITH_TIMES
        ReceiverLanes charge_sum = {}, time_sum = {}, distance_sum = {};
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
        std::fill(spectral_charge_sum.begin(), spectral_charge_sum.end(), zero);
        std::fill(spectral_time_sum.begin(), spectral_time_sum.end(), zero);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
        std::vector<ReceiverLanes> spectral_charge_sum(wavelength_count), spectral_time_sum(wavelength_count),
            component(wavelength_count),
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
            ReceiverLanes charge_sum = {};
        std::vector<ReceiverLanes> component(wavelength_count),
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
            component0(wavelength_count), component1(wavelength_count), component_sigma(wavelength_count),
            component_r(wavelength_count);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
        std::vector<ReceiverLanes> charge_derivative_sum(mode_count), time_derivative_sum(mode_count),
            spectral_charge_derivative_sum(wavelength_count * mode_count),
            spectral_time_derivative_sum(wavelength_count * mode_count);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
        std::vector<ReceiverLanes> charge_derivative_sum(6 * node_count);
#endif
        for (int segment_index = 0; segment_index < node_count - 1; ++segment_index) {
            const Segment &segment = segments[segment_index];
            __mmask8 active = valid;
            if (support_only) {
                active &= ~_mm512_cmp_pd_mask(charge_sum, zero, _CMP_GT_OQ);
                if (!active) break;
            }
            ReceiverLanes dx1 = px - position[3 * segment_index + 3], dy1 = py - position[3 * segment_index + 4],
                          dz1 = pz - position[3 * segment_index + 5];
            ReceiverLanes r1 = lane_sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1), rx1 = dx1 / r1, ry1 = dy1 / r1,
                          rz1 = dz1 / r1;
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
            ReceiverLanes f1 = tangent[3 * segment_index + 3] * rx1 + tangent[3 * segment_index + 4] * ry1 +
                               tangent[3 * segment_index + 5] * rz1 - cone_cosine[segment_index + 1];
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
            ReceiverLanes cv1 = tangent[3 * segment_index + 3] * rx1 + tangent[3 * segment_index + 4] * ry1 +
                                tangent[3 * segment_index + 5] * rz1;
            ReceiverLanes f1 = cv1 - cone_cosine[segment_index + 1];
#endif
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
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
            ReceiverLanes oldf = f0;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
            ReceiverLanes oldf = f0, oldr = r0, rx0 = endpoint_x, ry0 = endpoint_y, rz0 = endpoint_z, cv0 = endpoint_cv;
#endif
            r0 = r1;
            f0 = f1;
#if LF_PRIMARY_WITH_DERIVATIVES
            endpoint_x = rx1;
            endpoint_y = ry1;
            endpoint_z = rz1;
            endpoint_cv = cv1;
#endif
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
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
            ReceiverLanes integral = {};
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
            ReceiverLanes integral = {}, dj0 = {}, dj1 = {}, djs = {}, djr = {};
#endif
            for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
                component[wavelength] = zero;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                component[wavelength] = component0[wavelength] = component1[wavelength] = component_sigma[wavelength] =
                    component_r[wavelength] = zero;
#endif
                if (weights[segment_index * wavelength_count + wavelength] <= 0.) continue;
                ReceiverLanes ff0 = oldf + cone_cosine[segment_index] -
                                    inv0[segment_index * wavelength_count + wavelength],
                              ff1 = f1 + cone_cosine[segment_index + 1] -
                                    inv1[segment_index * wavelength_count + wavelength];
                __mmask8 use = active;
                use &= ~(_mm512_cmp_pd_mask(lane_min(ff0, ff1), 8. * sigma, _CMP_GT_OQ) |
                         _mm512_cmp_pd_mask(lane_max(ff0, ff1), -8. * sigma, _CMP_LT_OQ));
                if (!use) continue;
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
                ReceiverLanes jj = interval_value<true>(ff0, ff1, sigma, use), ww = {};
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                IntervalDerivative ii = interval_derivative(ff0, ff1, sigma, use);
                ReceiverLanes jj = ii.value, ww = {};
#endif
                ReceiverLanes exponent = _mm512_mask_mov_pd(zero, use, -attenuation[wavelength] * r);
                ww = _mm512_mask_mov_pd(
                    zero, use, weights[segment_index * wavelength_count + wavelength] * _ZGVeN8v_exp(exponent));
                component[wavelength] = ww * jj;
#if LF_PRIMARY_WITH_DERIVATIVES
                component0[wavelength] = ww * ii.start;
                component1[wavelength] = ww * ii.end;
                component_sigma[wavelength] = ww * ii.width;
                component_r[wavelength] = -attenuation[wavelength] * ww * jj;
#endif
                integral += component[wavelength];
#if LF_PRIMARY_WITH_DERIVATIVES
                dj0 += component0[wavelength];
                dj1 += component1[wavelength];
                djs += component_sigma[wavelength];
                djr -= attenuation[wavelength] * ww * jj;
#endif
            }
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
#if LF_PRIMARY_WITH_DERIVATIVES
                ReceiverLanes cface = lane_max(zero, lane_min(one, facing));
                __mmask8 interior =
                    active & _mm512_cmp_pd_mask(facing, zero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(facing, one, _CMP_LT_OQ);
                ReceiverLanes pow_input = _mm512_mask_mov_pd(one, interior, cface);
                ReceiverLanes dpow = _ZGVeN8vv_pow(pow_input, broadcast(acceptance[2] - 1.));
                power_der = _mm512_maskz_mov_pd(interior,
                                                (acceptance[1] - acceptance[0]) * acceptance[2] * dpow * acceptance[3] /
                                                    ((cn + acceptance[3]) * (cn + acceptance[3])) / acceptance[4]);
#endif
            }
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
            ReceiverLanes re = one;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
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
#endif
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
#if LF_PRIMARY_WITH_DERIVATIVES
                        red[lane] = (tab[i + 1] - tab[i]) * (efficiency_bins - 1);
#endif
                    }
                }
            }
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
            ReceiverLanes angular = power * vis * re;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
            ReceiverLanes angular = power * vis * re,
                          angular_der = (power_der * vis + power * vis_der) * re + power * vis * red;
#endif
            ReceiverLanes amp = segment.yield_scale * angular * sv / reff,
                          value = _mm512_mask_mov_pd(zero, active, amp * integral);
            charge_sum += value;
            if (!support_only) {
#if LF_PRIMARY_WITH_TIMES
                ReceiverLanes arrival = segment.emission_time + r * mean_time_per_mm;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD || LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                time_sum += value * arrival;
                distance_sum += value * segment.emission_distance;
                for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
                    ReceiverLanes mass = _mm512_mask_mov_pd(zero, active, amp * component[wavelength]);
                    spectral_charge_sum[wavelength] += mass;
                    spectral_time_sum[wavelength] +=
                        mass * (segment.emission_time + r * wavelength_time_per_mm[wavelength]);
                }
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                for (int j = 0; j < mode_count; ++j) {
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                    const SegmentDerivative &derivative = segment_derivatives[segment_index * mode_count + j];
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                    // One derivative direction per receiver, stored as
                    // (path node, spatial component, receiver). Linearity
                    // makes this the required weighted sum of all modes.
                    auto load = [&](const double *array, int node, int component) {
                        return _mm512_maskz_loadu_pd(valid, array + (3 * node + component) * receiver_count + first);
                    };
                    struct LaneDerivative {
                        ReceiverLanes position_x, position_y, position_z;
                        ReceiverLanes tangent_x, tangent_y, tangent_z;
                    } derivative;
                    derivative.position_x = .5 * (load(position_derivative, segment_index, 0) +
                                                  load(position_derivative, segment_index + 1, 0));
                    derivative.position_y = .5 * (load(position_derivative, segment_index, 1) +
                                                  load(position_derivative, segment_index + 1, 1));
                    derivative.position_z = .5 * (load(position_derivative, segment_index, 2) +
                                                  load(position_derivative, segment_index + 1, 2));
                    ReceiverLanes tx = .5 * (load(tangent_derivative, segment_index, 0) +
                                             load(tangent_derivative, segment_index + 1, 0));
                    ReceiverLanes ty = .5 * (load(tangent_derivative, segment_index, 1) +
                                             load(tangent_derivative, segment_index + 1, 1));
                    ReceiverLanes tz = .5 * (load(tangent_derivative, segment_index, 2) +
                                             load(tangent_derivative, segment_index + 1, 2));
                    ReceiverLanes projection = segment.tangent_x * tx + segment.tangent_y * ty + segment.tangent_z * tz;
                    derivative.tangent_x = (tx - segment.tangent_x * projection) / segment.tangent_norm;
                    derivative.tangent_y = (ty - segment.tangent_y * projection) / segment.tangent_norm;
                    derivative.tangent_z = (tz - segment.tangent_z * projection) / segment.tangent_norm;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
                    // Six coordinates per endpoint: x,y,z, tangent_x,y,z.
                    for (int j = 0; j < 12; ++j) {
                        int coordinate = j % 6, axis = coordinate % 3;
                        bool displacement = coordinate < 3;
                        double dp[3] = {}, dt[3] = {};
                        if (displacement)
                            dp[axis] = .5;
                        else
                            dt[axis] = .5;
                        double projection =
                            segment.tangent_x * dt[0] + segment.tangent_y * dt[1] + segment.tangent_z * dt[2];
                        SegmentDerivative derivative;
                        derivative.position_x = dp[0];
                        derivative.position_y = dp[1];
                        derivative.position_z = dp[2];
                        derivative.tangent_x = (dt[0] - segment.tangent_x * projection) / segment.tangent_norm;
                        derivative.tangent_y = (dt[1] - segment.tangent_y * projection) / segment.tangent_norm;
                        derivative.tangent_z = (dt[2] - segment.tangent_z * projection) / segment.tangent_norm;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                        ReceiverLanes dr = -(rx * derivative.position_x + ry * derivative.position_y +
                                             rz * derivative.position_z),
                                      drx = (-derivative.position_x - rx * dr) / r,
                                      dry = (-derivative.position_y - ry * dr) / r,
                                      drz = (-derivative.position_z - rz * dr) / r;
                        ReceiverLanes dcv = derivative.tangent_x * rx + derivative.tangent_y * ry +
                                            derivative.tangent_z * rz + segment.tangent_x * drx +
                                            segment.tangent_y * dry + segment.tangent_z * drz;
                        ReceiverLanes dgx = (derivative.tangent_x - dcv * rx - cv * drx) / r - gx * dr / r,
                                      dgy = (derivative.tangent_y - dcv * ry - cv * dry) / r - gy * dr / r,
                                      dgz = (derivative.tangent_z - dcv * rz - cv * drz) / r - gz * dr / r;
                        ReceiverLanes db1 = drx * e1[0] + dry * e1[1] + drz * e1[2],
                                      db2 = drx * e2[0] + dry * e2[1] + drz * e2[2];
                        ReceiverLanes da1 = -(dgx * e1[0] + dgy * e1[1] + dgz * e1[2]),
                                      da2 = -(dgx * e2[0] + dgy * e2[1] + dgz * e2[2]);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                        // Rotating the starting direction rotates the residual-scattering frame.
                        db1 += rx * frame_derivative[j] + ry * frame_derivative[mode_count + j] +
                               rz * frame_derivative[2 * mode_count + j];
                        db2 += rx * frame_derivative[3 * mode_count + j] + ry * frame_derivative[4 * mode_count + j] +
                               rz * frame_derivative[5 * mode_count + j];
                        da1 -= gx * frame_derivative[j] + gy * frame_derivative[mode_count + j] +
                               gz * frame_derivative[2 * mode_count + j];
                        da2 -= gx * frame_derivative[3 * mode_count + j] + gy * frame_derivative[4 * mode_count + j] +
                               gz * frame_derivative[5 * mode_count + j];
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                        ReceiverLanes dvariance =
                            2. * segment.slope_variance * (b1 * db1 + b2 * db2) +
                            2. * segment.cross_covariance * (da1 * b1 + a1 * db1 + da2 * b2 + a2 * db2) +
                            2. * segment.position_variance * (a1 * da1 + a2 * da2) +
                            .5 * aperture * aperture * (gpx * dgx + gpy * dgy + gpz * dgz);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                    ReceiverLanes df0 =
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                        tangent_derivative[(3 * segment_index) * mode_count + j] * rx0 +
                        tangent_derivative[(3 * segment_index + 1) * mode_count + j] * ry0 +
                        tangent_derivative[(3 * segment_index + 2) * mode_count + j] * rz0 -
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                        load(tangent_derivative, segment_index, 0) * rx0 +
                        load(tangent_derivative, segment_index, 1) * ry0 +
                        load(tangent_derivative, segment_index, 2) * rz0 -
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                        ((tangent[3 * segment_index] - cv0 * rx0) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index) * mode_count + j] +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index, 0) +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                         (tangent[3 * segment_index + 1] - cv0 * ry0) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index + 1) * mode_count + j] +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index, 1) +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                         (tangent[3 * segment_index + 2] - cv0 * rz0) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index + 2) * mode_count + j]) /
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index, 2)) /
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                            oldr;
                    ReceiverLanes df1 =
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                        tangent_derivative[(3 * segment_index + 3) * mode_count + j] * rx1 +
                        tangent_derivative[(3 * segment_index + 4) * mode_count + j] * ry1 +
                        tangent_derivative[(3 * segment_index + 5) * mode_count + j] * rz1 -
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                        load(tangent_derivative, segment_index + 1, 0) * rx1 +
                        load(tangent_derivative, segment_index + 1, 1) * ry1 +
                        load(tangent_derivative, segment_index + 1, 2) * rz1 -
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                        ((tangent[3 * segment_index + 3] - cv1 * rx1) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index + 3) * mode_count + j] +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index + 1, 0) +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                         (tangent[3 * segment_index + 4] - cv1 * ry1) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index + 4) * mode_count + j] +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index + 1, 1) +
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                         (tangent[3 * segment_index + 5] - cv1 * rz1) *
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                             position_derivative[(3 * segment_index + 5) * mode_count + j]) /
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                             load(position_derivative, segment_index + 1, 2)) /
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                            r1;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
                    ReceiverLanes ray0 = axis == 0 ? rx0 : (axis == 1 ? ry0 : rz0);
                    ReceiverLanes ray1 = axis == 0 ? rx1 : (axis == 1 ? ry1 : rz1);
                    ReceiverLanes df0 = {}, df1 = {};
                    if (j < 6)
                        df0 = displacement ? -(tangent[3 * segment_index + axis] - cv0 * ray0) / oldr : ray0;
                    else
                        df1 = displacement ? -(tangent[3 * (segment_index + 1) + axis] - cv1 * ray1) / r1 : ray1;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                    ReceiverLanes dint = dj0 * df0 + dj1 * df1 + djs * .5 * dvariance / sigma + djr * dr,
                                  dface = -(drx * nx + dry * ny + drz * nz);
                    ReceiverLanes damp =
                        segment.yield_scale * ((angular_der * dface * sv + angular * zero * dr) / reff -
                                               angular * sv * 2. * r * dr / (reff * reff));
                    ReceiverLanes deriv = _mm512_maskz_mov_pd(active, damp * integral + amp * dint);
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN || LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                    charge_derivative_sum[j] += deriv;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                    time_derivative_sum[j] +=
                        _mm512_maskz_mov_pd(active, deriv * arrival + value * mean_time_per_mm * dr);
                    for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
                        ReceiverLanes ldint = component0[wavelength] * df0 + component1[wavelength] * df1 +
                                              component_sigma[wavelength] * .5 * dvariance / sigma +
                                              component_r[wavelength] * dr;
                        ReceiverLanes ldmu = _mm512_maskz_mov_pd(active, damp * component[wavelength] + amp * ldint);
                        spectral_charge_derivative_sum[wavelength * mode_count + j] += ldmu;
                        spectral_time_derivative_sum[wavelength * mode_count + j] += _mm512_maskz_mov_pd(
                            active, ldmu * (segment.emission_time + r * wavelength_time_per_mm[wavelength]) +
                                        amp * component[wavelength] * wavelength_time_per_mm[wavelength] * dr);
                    }
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
                    charge_derivative_sum[6 * segment_index + j] += deriv;
#endif
#if LF_PRIMARY_WITH_DERIVATIVES
                    }
#endif
                }
            }
            for (int j = 0; j < width; ++j) {
                charge[first + j] = charge_sum[j];
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD || LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                mean_time[first + j] = !support_only && charge_sum[j] > 0. ? time_sum[j] / charge_sum[j] : NAN;
                mean_emission_distance[first + j] =
                    !support_only && charge_sum[j] > 0. ? distance_sum[j] / charge_sum[j] : NAN;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                for (int mode = 0; mode < mode_count; ++mode) {
                    int ix = (first + j) * mode_count + mode;
                    charge_jacobian[ix] = charge_derivative_sum[mode][j];
                    time_jacobian[ix] =
                        !support_only && charge_sum[j] > 0.
                            ? (time_derivative_sum[mode][j] - mean_time[first + j] * charge_derivative_sum[mode][j]) /
                                  charge_sum[j]
                            : time_derivative_sum[mode][j];
                }
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD || LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                for (int wavelength = 0; wavelength < wavelength_count; ++wavelength) {
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD
                    spectral_charge[wavelength * receiver_count + first + j] = spectral_charge_sum[wavelength][j];
                    spectral_time[wavelength * receiver_count + first + j] =
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                        int ix = wavelength * receiver_count + first + j;
                    spectral_charge[ix] = spectral_charge_sum[wavelength][j];
                    spectral_time[ix] =
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD || LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                        spectral_charge_sum[wavelength][j] > 0.
                            ? spectral_time_sum[wavelength][j] / spectral_charge_sum[wavelength][j]
                            : INFINITY;
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                    for (int mode = 0; mode < mode_count; ++mode) {
                        int iy = ix * mode_count + mode;
                        spectral_charge_jacobian[iy] =
                            spectral_charge_derivative_sum[wavelength * mode_count + mode][j];
                        spectral_time_jacobian[iy] =
                            spectral_charge_sum[wavelength][j] > 0.
                                ? (spectral_time_derivative_sum[wavelength * mode_count + mode][j] -
                                   spectral_time[ix] *
                                       spectral_charge_derivative_sum[wavelength * mode_count + mode][j]) /
                                      spectral_charge_sum[wavelength][j]
                                : spectral_time_derivative_sum[wavelength * mode_count + mode][j];
                    }
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_FORWARD || LF_PRIMARY_OUTPUT == LF_PRIMARY_JACOBIAN
                }
#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_CONTRACTION
                charge_jacobian[first + j] = charge_derivative_sum[0][j];

#endif
#if LF_PRIMARY_OUTPUT == LF_PRIMARY_PATH_JACOBIAN
                for (int coordinate = 0; coordinate < 6 * node_count; ++coordinate)
                    charge_jacobian[(first + j) * (6 * node_count) + coordinate] = charge_derivative_sum[coordinate][j];
#endif
            }
        }
        return 0;
    }
