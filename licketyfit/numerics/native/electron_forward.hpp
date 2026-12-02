// Electron transport for straight and curved paths.
// LF_CURVED_ELECTRON selects the supplied arithmetic policy: curved paths fold acceptance constants, use vector
// powers, and accumulate intensity per source. Straight paths retain scalar powers and multiply intensity at the end.
// The geometry, segment visibility, absorption and table interpolation share one implementation.
#include "electron_common.hpp"
#if LF_CURVED_ELECTRON
#include "acceptance_table.hpp"
#endif

struct ElectronSource {
#if LF_CURVED_ELECTRON
    double weight, energy_offset, energy_spacing;
#else
    double weight, energy_fraction;
#endif
    int energy_index;
    bool valid;
};
inline ReceiverLanes scalar_power(ReceiverLanes x, ReceiverLanes y) {
#if LF_CURVED_ELECTRON
    return _ZGVeN8vv_pow(x, y);
#else
    ReceiverLanes result = {};
    for (int lane = 0; lane < 8; ++lane) result[lane] = std::pow(x[lane], y[lane]);
    return result;
#endif
}

#if LF_CURVED_ELECTRON
// A cubic table replaces repeated powers only for the configured IWCD path.
// The table stores both values and slopes of the same acceptance calibration.
inline ReceiverLanes electron_acceptance(ReceiverLanes cosine, const double *a) {
    cosine = lane_max(broadcast(0.), lane_min(broadcast(1.), cosine));
    int intervals = int(a[7]);
    if (!intervals) {
        ReceiverLanes power = scalar_power(cosine, broadcast(a[2]));
        return (broadcast(a[5]) * power) / (power + a[3]) + broadcast(a[6]);
    }
    return acceptance_table(cosine, a).value;
}

#endif
extern "C" int LF_ELECTRON_FUNCTION(
    int receiver_count, int source_count, int energy_count, int cosine_count, int absorption_count,
    int wavelength_count, const double *receiver_position, const double *receiver_normal, const double *source_position,
    const double *source_tangent, const double *source_lower, const double *source_upper, const double *source_time,
    const double *source_width_cm, const double *energy_mev, const double *energy_grid, const double *cosine_grid,
    const double *yield_table, const double *absorption_table, const double *absorption_waves, int finite_disk,
    double aperture_mm, double reference_radius_mm, double distance_power, double yield_scale, double energy_power,
    double reference_energy_mev, double minimum_energy_mev, double intensity, double time_per_mm, double facing_width,
    int segment_gate, int compute_time, const double *acceptance, double *charge, double *mean_time,
#if !LF_CURVED_ELECTRON
    const double *acceptance_table, int acceptance_count, const int32_t *timing_column, int timed_receiver_count,
    int return_sources, const double *source_flight_time, double start_time, double source_time_per_mm,
    int return_source_times,
#endif
    double *source_charge, double *source_arrival_time
#if !LF_CURVED_ELECTRON
    ,
    double phase_index, double inverse_c
#endif
) {
    if (receiver_count < 0 || source_count < 0 || energy_count < 2 || cosine_count < 2 || absorption_count < 2 ||
        wavelength_count < 1)
        return 1;
    const double inverse_energy_spacing = 1. / (energy_grid[1] - energy_grid[0]),
                 inverse_cosine_spacing = 1. / (cosine_grid[1] - cosine_grid[0]);
    const double reference_solid_angle =
        1. -
        reference_radius_mm / std::sqrt(std::fma(reference_radius_mm, reference_radius_mm, aperture_mm * aperture_mm));
    const double inverse_solid_angle = 1. / reference_solid_angle, inverse_facing_width = 1. / facing_width,
                 inverse_reference_energy = 1. / reference_energy_mev;
    const ReceiverLanes zero = broadcast(0.), one = broadcast(1.);
    std::vector<ElectronSource> sources(source_count);
    // Hoist source weights and energy-table locations out of the receiver loop.
    for (int j = 0; j < source_count; ++j) {
        auto &source = sources[j];
        source.valid = false;
        const double k = energy_mev[j];
        if (!(k > 0.) || !(source_width_cm[j] > 0.) || !std::isfinite(k) || !std::isfinite(source_width_cm[j]))
            continue;
        double sw = 1.;
        if (energy_power != 0. && reference_energy_mev > 0.)
            sw = std::pow(std::max(k, minimum_energy_mev) * inverse_reference_energy, energy_power);
        source.weight = (yield_scale * source_width_cm[j]) * sw;
        if (!(source.weight > 0.) || !std::isfinite(source.weight)) continue;
        const double kc = std::min(std::max(k, energy_grid[0]), energy_grid[energy_count - 1]);
        source.energy_index =
            std::max(0, std::min(int(std::floor((kc - energy_grid[0]) * inverse_energy_spacing)), energy_count - 2));
        // Preserve the uniform-grid guess when it brackets the energy; conditional tables add nonuniform knots.
        if (kc < energy_grid[source.energy_index] || kc > energy_grid[source.energy_index + 1])
            source.energy_index = std::max(
                0, std::min(int(std::upper_bound(energy_grid, energy_grid + energy_count, kc) - energy_grid) - 1,
                            energy_count - 2));
#if LF_CURVED_ELECTRON
        source.energy_offset = kc - energy_grid[source.energy_index];
        source.energy_spacing = energy_grid[source.energy_index + 1] - energy_grid[source.energy_index] + 1.e-300;
#else
        source.energy_fraction = std::min(
            1., std::max(0., (kc - energy_grid[source.energy_index]) /
                                 (energy_grid[source.energy_index + 1] - energy_grid[source.energy_index] + 1.e-300)));
#endif
        source.valid = true;
    }
    // Eight PMTs per vector; the final partial vector repeats its last valid PMT.
    for (int first = 0; first < receiver_count; first += 8) {
        const int width = std::min(8, receiver_count - first);
        ReceiverLanes px = {}, py = {}, pz = {}, nx = {}, ny = {}, nz = {};
        for (int k = 0; k < 8; ++k) {
            int i = first + std::min(k, width - 1);
            px[k] = receiver_position[3 * i];
            py[k] = receiver_position[3 * i + 1];
            pz[k] = receiver_position[3 * i + 2];
            nx[k] = receiver_normal[3 * i];
            ny[k] = receiver_normal[3 * i + 1];
            nz[k] = receiver_normal[3 * i + 2];
        }
        ReceiverLanes charge_sum = {}, time_sum = {};
        for (int j = 0; j < source_count; ++j) {
            const auto &source = sources[j];
            if (!source.valid) continue;
            const ReceiverLanes dx = px - source_position[3 * j], dy = py - source_position[3 * j + 1],
                                dz = pz - source_position[3 * j + 2];
            const ReceiverLanes r2 = fused_add(dz, dz, fused_add(dy, dy, dx * dx));
            __mmask8 active = _mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ);
            const ReceiverLanes r = _mm512_sqrt_pd(lane_max(r2, zero)) + .01, ir = one / r;
            ReceiverLanes u =
                fused_add(dz, broadcast(source_tangent[3 * j + 2]),
                          fused_add(dy, broadcast(source_tangent[3 * j + 1]), dx * source_tangent[3 * j])) *
                ir;
#if LF_CURVED_ELECTRON
            u = lane_max(broadcast(-1.), lane_min(one, u));
#else
            active &= _mm512_cmp_pd_mask(u, broadcast(-1.), _CMP_GE_OQ);
            u = lane_min(one, u);
#endif
            ReceiverLanes facing_cosine = _mm512_fmsub_pd(dx, -nx, fused_add(dy, ny, dz * nz)) * ir;
            ReceiverLanes visible = one;
            // Fraction of the finite emission cell on the visible side of the PMT plane.
            if (segment_gate) {
                ReceiverLanes al =
                    -fused_add(pz - source_lower[3 * j + 2], nz,
                               fused_add(py - source_lower[3 * j + 1], ny, (px - source_lower[3 * j]) * nx));
                ReceiverLanes ah =
                    -fused_add(pz - source_upper[3 * j + 2], nz,
                               fused_add(py - source_upper[3 * j + 1], ny, (px - source_upper[3 * j]) * nx));
                active &= _mm512_cmp_pd_mask(lane_max(al, ah), zero, _CMP_GT_OQ);
                ReceiverLanes fraction = (ah > zero) ? ah / (ah - al) : al / (al - ah);
                visible = ((al > zero) & (ah > zero)) ? one : fraction;
                facing_cosine = lane_max(zero, facing_cosine);
            } else
                active &= _mm512_cmp_pd_mask(facing_cosine, zero, _CMP_GT_OQ);
            if (!active) continue;
#if LF_CURVED_ELECTRON
            ReceiverLanes vis = one;
#else
            ReceiverLanes visibility = visible;
#endif
            if (facing_width > 0.) {
#if LF_CURVED_ELECTRON
                ReceiverLanes x = lane_max(zero, facing_cosine) * inverse_facing_width;
                vis = (facing_cosine >= broadcast(facing_width))
                          ? one
                          : (x * x) * fused_add(broadcast(-2.), x, broadcast(3.));
#else
                ReceiverLanes x = facing_cosine * inverse_facing_width;
                visibility = (facing_cosine >= broadcast(facing_width))
                                 ? visible
                                 : ((x * x) * visible) * fused_add(broadcast(-2.), x, broadcast(3.));
#endif
            }
            // Bilinear interpolation in muon energy and photon direction cosine.
            ReceiverLanes uc =
                lane_max(broadcast(cosine_grid[0]), lane_min(broadcast(cosine_grid[cosine_count - 1]), u));
            IndexLanes iu =
                __builtin_convertvector(_mm512_floor_pd((uc - cosine_grid[0]) * inverse_cosine_spacing), IndexLanes);
            iu = __builtin_convertvector(
                lane_max(zero, lane_min(broadcast(cosine_count - 2), __builtin_convertvector(iu, ReceiverLanes))),
                IndexLanes);
            ReceiverLanes ul = gather(cosine_grid, iu), tu = (uc - ul) / (gather(cosine_grid, iu + 1) - ul + 1.e-300);
#if LF_CURVED_ELECTRON
#else
            tu = lane_max(zero, lane_min(one, tu));
#endif
            const double *row0 = yield_table + source.energy_index * cosine_count;
            const double *row1 = row0 + cosine_count;
            ReceiverLanes f0 = gather(row0, iu), f1 = gather(row1, iu);
            ReceiverLanes p0 = fused_add(tu, gather(row0, iu + 1) - f0, f0);
            ReceiverLanes diff = fused_add(tu, gather(row1, iu + 1) - f1, f1 - p0);
#if LF_CURVED_ELECTRON
            ReceiverLanes kernel = p0 + (source.energy_offset * diff) / source.energy_spacing;
#else
            ReceiverLanes kernel = fused_add(broadcast(source.energy_fraction), diff, p0);
#endif
            active &= _mm512_cmp_pd_mask(kernel, zero, _CMP_GT_OQ);
            if (!active) continue;
#if LF_CURVED_ELECTRON
            ReceiverLanes acceptance_value = electron_acceptance(facing_cosine, acceptance);
#else
            ReceiverLanes acceptance_value;
            if (acceptance_count >= 2) {
                ReceiverLanes f = lane_max(zero, lane_min(one, facing_cosine)) * (acceptance_count - 1);
                IndexLanes ix =
                    __builtin_convertvector(lane_min(broadcast(acceptance_count - 2), _mm512_floor_pd(f)), IndexLanes);
                ReceiverLanes fraction = f - __builtin_convertvector(ix, ReceiverLanes),
                              base = gather(acceptance_table, ix);
                acceptance_value = fused_add(fraction, gather(acceptance_table, ix + 1) - base, base);
            } else {
                ReceiverLanes cosine_power =
                    scalar_power(lane_max(zero, lane_min(one, facing_cosine)), broadcast(acceptance[2]));
                acceptance_value = (acceptance[0] +
                                    (acceptance[1] - acceptance[0]) * (cosine_power / (cosine_power + acceptance[3]))) /
                                   acceptance[4];
            }
#endif
            ReceiverLanes optical_factor;
            if (finite_disk && aperture_mm > 0. && reference_solid_angle > 0.) {
                ReceiverLanes shape = one - r / _mm512_sqrt_pd(fused_add(r, r, broadcast(aperture_mm * aperture_mm)));
                optical_factor = lane_max(zero, shape * inverse_solid_angle) * acceptance_value;
            } else
                optical_factor =
                    scalar_power(broadcast(reference_radius_mm) / r, broadcast(distance_power)) * acceptance_value;
            // Absorption uses geometric distance, before the 0.01 mm regularizer.
            ReceiverLanes survival = electron_survival(r - .01, active, absorption_table, absorption_count,
                                                       absorption_waves, wavelength_count);
            optical_factor *= survival;
#if LF_CURVED_ELECTRON
            ReceiverLanes contribution = (((source.weight * intensity) * (vis * visible)) * optical_factor) * kernel;
#else
            ReceiverLanes contribution = ((kernel * visibility) * optical_factor) * source.weight;
#endif
            active &= _mm512_cmp_pd_mask(contribution, zero, _CMP_GT_OQ);
            contribution = _mm512_maskz_mov_pd(active, contribution);
            charge_sum += contribution;
#if LF_CURVED_ELECTRON
            if (source_charge) {
                ReceiverLanes arrival = source_time[j] + r * time_per_mm;
                for (int lane = 0; lane < width; ++lane) {
                    int64_t cell = int64_t(j) * receiver_count + first + lane;
                    source_charge[cell] = contribution[lane];
                    source_arrival_time[cell] = contribution[lane] > 0. ? arrival[lane] : INFINITY;
#else
            if (return_sources) {
                ReceiverLanes nt =
                    fused_add(r, broadcast(source_time_per_mm), broadcast(start_time)) + source_flight_time[j];
                for (int k = 0; k < width; ++k) {
                    int column = timing_column[first + k];
                    if (column >= 0 && (active & (1u << k))) {
                        source_charge[j * timed_receiver_count + column] = contribution[k] * intensity;
                        if (return_source_times) source_arrival_time[j * timed_receiver_count + column] = nt[k];
                    }
#endif
                }
            }
            if (compute_time)
                time_sum =
#if LF_CURVED_ELECTRON
                    fused_add(contribution, fused_add(r, broadcast(time_per_mm), broadcast(source_time[j])), time_sum);
#else
                    fused_add(contribution, fused_add(r * phase_index, broadcast(inverse_c), broadcast(source_time[j])),
                              time_sum);
#endif
        }
#if LF_CURVED_ELECTRON
#else
        charge_sum *= intensity;
        time_sum *= intensity;
#endif
        ReceiverLanes out_t = compute_time ? time_sum / charge_sum : zero;
        for (int k = 0; k < width; ++k) {
            charge[first + k] = charge_sum[k];
            mean_time[first + k] =
                compute_time ? (charge_sum[k] > 0. ? out_t[k] : std::numeric_limits<double>::quiet_NaN()) : 0.;
        }
    }
    return 0;
}
#if LF_CURVED_ELECTRON
#else
extern "C" void electron_straight_prepare(int source_count, const double *source, const double *start,
                                          const double *direction, double v, double t0, double offset, int timing,
                                          double *position, double *source_time) {
    double inverse_v = 1. / v, base_time = t0 + offset;
    for (int j = 0; j < source_count; ++j) {
        for (int k = 0; k < 3; ++k) position[3 * j + k] = std::fma(source[j], direction[k], start[k]);
        source_time[j] = timing ? std::fma(source[j], inverse_v, base_time) : 0.;
    }
}
#endif
