// Molecular charge and continuous time deposits. Each SIMD lane is one PMT;
// all source nodes are summed in their original order, in double precision.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <vector>

using Lanes = double __attribute__((vector_size(64)));
using Indices = int __attribute__((vector_size(32)));
extern "C" Lanes _ZGVeN8v_exp(Lanes);
static inline Lanes broadcast(double x) { return _mm512_set1_pd(x); }
static inline Lanes minimum(Lanes x, Lanes y) { return _mm512_min_pd(x, y); }
static inline Lanes maximum(Lanes x, Lanes y) { return _mm512_max_pd(x, y); }
static inline Lanes gather(const double *values, Indices i) { return _mm512_i32gather_pd((__m256i)i, values, 8); }
static inline Indices integers(Lanes x) { return __builtin_convertvector(x, Indices); }
static inline Lanes doubles(Indices x) { return __builtin_convertvector(x, Lanes); }

// The standard table samples exp(-x) up to optical depth 1/8. Its
// linear interpolation varies from the continuous curve by a convexity
// term below 5e-13. Reproduce that term with the same fractional cell.
static inline Lanes standard_attenuation(Lanes depth, __mmask8 active) {
    Lanes zero = broadcast(0.), one = broadcast(1.);
    __mmask8 tail = active & _mm512_cmp_pd_mask(depth, broadcast(.125), _CMP_GE_OQ);
    Lanes x = maximum(zero, minimum(depth, broadcast(.125)));
    Lanes p = broadcast(-1. / 362880.);
    p = p * x + 1. / 40320.;
    p = p * x - 1. / 5040.;
    p = p * x + 1. / 720.;
    p = p * x - 1. / 120.;
    p = p * x + 1. / 24.;
    p = p * x - 1. / 6.;
    p = p * x + .5;
    p = p * x - 1.;
    p = p * x + 1.;
    constexpr double delta = .125 / 65535.;
    Lanes cell = x * (65535. / .125);
    Lanes f = cell - _mm512_floor_pd(cell);
    p *= one + (.5 * delta * delta) * f * (one - f);
    if (tail) {
        Lanes exponent = _mm512_mask_mov_pd(zero, tail, -depth);
        p = _mm512_mask_mov_pd(p, tail, _ZGVeN8v_exp(exponent));
    }
    return p;
}

extern "C" int molecular_receiver(int receivers, int sources, int bins, int response_count, int attenuation_count,
                                  const double *position, const double *normal, const int64_t *selected,
                                  const double *source_position, const double *polarization,
                                  const double *polarized_weight, const double *isotropic_weight,
                                  const int64_t *channel, const double *attenuation_per_mm, const double *group_index,
                                  const double *base_time, const double *response_lut, const double *attenuation_lut,
                                  double aperture_mm, double facing_width, double first_time, double last_time,
                                  double attenuation_limit, double *charge, double *rayleigh, double *raman,
                                  double *time_mass, double *time_moment, double *time_second, double *time_third) {
    const bool standard = attenuation_limit == -.125 && attenuation_count == 65536;
    attenuation_limit = std::abs(attenuation_limit);
    if (receivers < 0 || sources < 0 || bins < 0 || response_count < 2 || attenuation_count < 2 || aperture_mm <= 0 ||
        attenuation_limit <= 0)
        return 1;
    const double aperture_squared = aperture_mm * aperture_mm;
    const double time_step = bins > 0 ? (last_time - first_time) / bins : 1.;
    const Lanes zero = broadcast(0.), one = broadcast(1.);
    // Keep the current receiver packet's histogram together in memory.
    // Distinct lanes always target different receivers, even in the same bin.
    std::vector<double> packet_mass(size_t(bins) * 8), packet_moment(size_t(bins) * 8);
    std::vector<double> packet_second(time_second ? size_t(bins) * 8 : 0);
    std::vector<double> packet_third(time_third ? size_t(bins) * 8 : 0);
    const __m512i lane_index = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    auto add_packet = [&](double *array, __m512i slot, __mmask8 live, Lanes value) {
        Lanes accumulated = _mm512_mask_i64gather_pd(zero, live, slot, array, 8);
        _mm512_mask_i64scatter_pd(array, live, slot, accumulated + value, 8);
    };
    auto deposit = [&](Lanes bin, __mmask8 active, Lanes amount, Lanes arrival) {
        if (!active) return;
        __m512i slot = _mm512_add_epi64(_mm512_slli_epi64(_mm512_cvttpd_epi64(bin), 3), lane_index);
        add_packet(packet_mass.data(), slot, active, amount);
        if (time_second) {
            Lanes offset = arrival - (first_time + (bin + .5) * time_step);
            Lanes first = amount * offset, second = first * offset;
            add_packet(packet_moment.data(), slot, active, first);
            add_packet(packet_second.data(), slot, active, second);
            add_packet(packet_third.data(), slot, active, second * offset);
        } else {
            add_packet(packet_moment.data(), slot, active, amount * arrival);
        }
    };

    for (int first = 0; first < receivers; first += 8) {
        const int count = std::min(8, receivers - first);
        Lanes px = {}, py = {}, pz = {}, nx = {}, ny = {}, nz = {};
        // Populate unused tail lanes with a valid receiver; mask them before
        // summing or depositing light. This keeps all gathers in bounds.
        for (int lane = 0; lane < 8; ++lane) {
            int i = int(selected[first + std::min(lane, count - 1)]);
            px[lane] = position[3 * i];
            py[lane] = position[3 * i + 1];
            pz[lane] = position[3 * i + 2];
            nx[lane] = normal[3 * i];
            ny[lane] = normal[3 * i + 1];
            nz[lane] = normal[3 * i + 2];
        }
        std::fill(packet_mass.begin(), packet_mass.end(), 0.);
        std::fill(packet_moment.begin(), packet_moment.end(), 0.);
        std::fill(packet_second.begin(), packet_second.end(), 0.);
        std::fill(packet_third.begin(), packet_third.end(), 0.);
        Lanes total = {}, ray = {}, ram = {};
        for (int source = 0; source < sources; ++source) {
            Lanes dx = px - source_position[3 * source];
            Lanes dy = py - source_position[3 * source + 1];
            Lanes dz = pz - source_position[3 * source + 2];
            Lanes r2 = dx * dx + dy * dy + dz * dz;
            __mmask8 active = ((1u << count) - 1) & _mm512_cmp_pd_mask(r2, broadcast(1e-12), _CMP_GT_OQ);
            Lanes r = _mm512_sqrt_pd(maximum(r2, broadcast(1e-12)));
            Lanes inverse_r = one / r, kx = dx * inverse_r, ky = dy * inverse_r, kz = dz * inverse_r;
            Lanes facing = -(nx * kx + ny * ky + nz * kz), visibility = {};
            if (facing_width <= 0) {
                visibility = _mm512_mask_mov_pd(visibility, _mm512_cmp_pd_mask(facing, zero, _CMP_GT_OQ), one);
            } else {
                Lanes u = (facing + facing_width) / (2. * facing_width);
                visibility = 3. * u * u - 2. * u * u * u;
                visibility = _mm512_mask_mov_pd(visibility,
                                                _mm512_cmp_pd_mask(facing, broadcast(-facing_width), _CMP_LE_OQ), zero);
                visibility = _mm512_mask_mov_pd(visibility,
                                                _mm512_cmp_pd_mask(facing, broadcast(facing_width), _CMP_GE_OQ), one);
            }
            active &= _mm512_cmp_pd_mask(visibility, zero, _CMP_GT_OQ);
            if (!active) continue;

            // Polarization-dependent scattering phase density and the exact
            // axial disk solid angle used by the supplied approximation.
            Lanes cosine =
                maximum(broadcast(-1.), minimum(one, polarization[3 * source] * kx + polarization[3 * source + 1] * ky +
                                                         polarization[3 * source + 2] * kz));
            Lanes phase = polarized_weight[source] * (one - cosine * cosine) + isotropic_weight[source];
            Lanes solid_angle = 2. * (one - r / _mm512_sqrt_pd(r2 + aperture_squared)) / aperture_squared;

            Lanes response_coordinate = maximum(zero, minimum(one, facing)) * (response_count - 1);
            Indices response_cell = integers(response_coordinate);
            Indices safe_cell = integers(minimum(broadcast(response_count - 2), doubles(response_cell)));
            Lanes lower = gather(response_lut, safe_cell);
            Lanes response =
                lower + (response_coordinate - doubles(response_cell)) * (gather(response_lut, safe_cell + 1) - lower);
            response = _mm512_mask_mov_pd(
                response, _mm512_cmp_pd_mask(response_coordinate, broadcast(response_count - 1), _CMP_GE_OQ),
                broadcast(response_lut[response_count - 1]));

            // The exponential table covers small optical depths. Its tail
            // continues with exp(-depth), with no path-distance cutoff.
            Lanes depth = attenuation_per_mm[source] * r, attenuation = one;
            if (standard) {
                attenuation = standard_attenuation(depth, active);
            } else {
                __mmask8 outside = active & _mm512_cmp_pd_mask(depth, broadcast(attenuation_limit), _CMP_GE_OQ);
                if (outside) {
                    Lanes exponent = _mm512_mask_mov_pd(zero, outside, -depth);
                    attenuation = _mm512_mask_mov_pd(attenuation, outside, _ZGVeN8v_exp(exponent));
                }
                __mmask8 lookup = active & ~outside & _mm512_cmp_pd_mask(depth, zero, _CMP_GT_OQ);
                if (lookup) {
                    Lanes coordinate = depth * (attenuation_count - 1) / attenuation_limit;
                    Indices cell = integers(minimum(broadcast(attenuation_count - 2), maximum(zero, coordinate)));
                    Lanes low = gather(attenuation_lut, cell), fraction = coordinate - doubles(cell);
                    Lanes value = low + fraction * (gather(attenuation_lut, cell + 1) - low);
                    value = _mm512_mask_mov_pd(
                        value, _mm512_cmp_pd_mask(coordinate, broadcast(attenuation_count - 1), _CMP_GE_OQ),
                        broadcast(attenuation_lut[attenuation_count - 1]));
                    attenuation = _mm512_mask_mov_pd(attenuation, lookup, value);
                }
            }
            Lanes amplitude = phase * solid_angle * response * visibility * attenuation;
            active &= _mm512_cmp_pd_mask(amplitude, zero, _CMP_GT_OQ) &
                      _mm512_cmp_pd_mask(amplitude, broadcast(1.7976931348623157e308), _CMP_LE_OQ);
            amplitude = _mm512_maskz_mov_pd(active, amplitude);
            total += amplitude;
            if (channel[source] == 0)
                ray += amplitude;
            else
                ram += amplitude;

            if (bins > 0) {
                Lanes time = base_time[source] + group_index[source] * r / 299.792458;
                Lanes coordinate = (time - first_time) / time_step - .5;
                Lanes unbounded_bin = _mm512_floor_pd(coordinate);
                Lanes lower_bin = maximum(zero, minimum(broadcast(bins - 1), unbounded_bin));
                __mmask8 split = active & _mm512_cmp_pd_mask(unbounded_bin, zero, _CMP_GE_OQ) &
                                 _mm512_cmp_pd_mask(unbounded_bin, broadcast(bins - 1), _CMP_LT_OQ);
                Lanes fraction = coordinate - unbounded_bin;
                Lanes low_mass = _mm512_mask_mov_pd(amplitude, split, amplitude * (1. - fraction));
                deposit(lower_bin, active, low_mass, time);
                deposit(lower_bin + one, split, amplitude * fraction, time);
            }
        }
        __mmask8 live = (1u << count) - 1;
        for (int bin = 0; bin < bins; ++bin) {
            int64_t output = int64_t(bin) * receivers + first;
            int64_t packet = int64_t(bin) * 8;
            _mm512_mask_storeu_pd(time_mass + output, live, _mm512_loadu_pd(packet_mass.data() + packet));
            _mm512_mask_storeu_pd(time_moment + output, live, _mm512_loadu_pd(packet_moment.data() + packet));
            if (time_second) {
                _mm512_mask_storeu_pd(time_second + output, live, _mm512_loadu_pd(packet_second.data() + packet));
                _mm512_mask_storeu_pd(time_third + output, live, _mm512_loadu_pd(packet_third.data() + packet));
            }
        }
        for (int lane = 0; lane < count; ++lane) {
            charge[first + lane] = total[lane];
            rayleigh[first + lane] = ray[lane];
            raman[first + lane] = ram[lane];
        }
    }
    return 0;
}
