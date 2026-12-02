// Fast receiver for the inherited straight seed, using one arrival-time bin.
// The final curved model uses molecular_receiver.cpp and continuous deposits.
// Eight independent PMTs occupy eight SIMD lanes. Keep the supplied algebra,
// fused moment updates, and fast-math compilation for numerical compatibility.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <vector>
using Lanes = double __attribute__((vector_size(64)));
using Indices = int __attribute__((vector_size(32)));
inline Lanes broadcast(double x) { return _mm512_set1_pd(x); }
inline Lanes minimum(Lanes a, Lanes b) { return _mm512_min_pd(a, b); }
inline Lanes maximum(Lanes a, Lanes b) { return _mm512_max_pd(a, b); }
inline Lanes gather(const double *x, Indices i) { return _mm512_i32gather_pd((__m256i)i, x, 8); }
extern "C" Lanes _ZGVeN8v_exp(Lanes);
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

extern "C" int seed_molecular_receiver(int receivers, int sources, const double *position, const double *normal,
                                       const double *source_position, const double *polarization,
                                       const double *polarized_weight, const double *isotropic_weight,
                                       const int8_t *channel, const double *attenuation_per_mm,
                                       const double *group_index, const double *base_time, double aperture_mm,
                                       double facing_width, int bins, double first_time, double last_time,
                                       const double *response_lut, int response_count, const double *attenuation_lut,
                                       int attenuation_count, double attenuation_limit, double *charge,
                                       double *rayleigh, double *raman, double *time_mass, double *time_moment) {
    if (receivers < 0 || sources < 0 || bins < 0 || response_count < 2 || attenuation_count < 2) return 1;
    const bool standard = attenuation_limit == -.125 && attenuation_count == 65536;
    attenuation_limit = std::abs(attenuation_limit);
    const double time_step = bins > 0 ? (last_time - first_time) / bins : 1.;
    const double aperture_squared = aperture_mm * aperture_mm;
    const Lanes zero = broadcast(0.), one = broadcast(1.);
    auto block = [&](int first) {
        const int width = std::min(8, receivers - first);
        Lanes px = {}, py = {}, pz = {}, nx = {}, ny = {}, nz = {};
        for (int k = 0; k < 8; ++k) {
            int j = first + std::min(k, width - 1);
            px[k] = position[3 * j];
            py[k] = position[3 * j + 1];
            pz[k] = position[3 * j + 2];
            nx[k] = normal[3 * j];
            ny[k] = normal[3 * j + 1];
            nz[k] = normal[3 * j + 2];
        }
        Lanes total = {}, ray = {}, ram = {};
        std::vector<double> bin_mass(bins * 8, 0.), bin_moment(bins * 8, 0.);
        for (int j = 0; j < sources; ++j) {
            const Lanes dx = px - source_position[3 * j], dy = py - source_position[3 * j + 1],
                        dz = pz - source_position[3 * j + 2];
            const Lanes r2 = dx * dx + dy * dy + dz * dz, r = _mm512_sqrt_pd(maximum(r2, broadcast(1.e-12)));
            const Lanes ir = one / r, kx = dx * ir, ky = dy * ir, kz = dz * ir;
            const Lanes facing = -(nx * kx + ny * ky + nz * kz);
            Lanes visibility;
            if (facing_width <= 0.)
                visibility = (facing > zero) ? one : zero;
            else {
                Lanes u = maximum(zero, minimum(one, (facing + facing_width) / (2. * facing_width)));
                visibility = 3. * u * u - 2. * u * u * u;
            }
            if (!_mm512_cmp_pd_mask(visibility, zero, _CMP_GT_OQ)) continue;
            // Rayleigh/Raman polarization density and finite-disk solid angle.
            Lanes polarization_cosine =
                maximum(broadcast(-1.), minimum(one, polarization[3 * j] * kx + polarization[3 * j + 1] * ky +
                                                         polarization[3 * j + 2] * kz));
            const Lanes phase =
                polarized_weight[j] * (one - polarization_cosine * polarization_cosine) + isotropic_weight[j];
            const Lanes disk_distance = _mm512_sqrt_pd(r2 + aperture_squared),
                        solid_angle = 2. / (disk_distance * (disk_distance + r));
            Lanes fr = maximum(zero, minimum(one, facing)) * (response_count - 1);
            Indices response_cell = __builtin_convertvector(minimum(fr, broadcast(response_count - 2)), Indices);
            Lanes tr = fr - __builtin_convertvector(response_cell, Lanes), rlo = gather(response_lut, response_cell),
                  rhi = gather(response_lut, response_cell + 1);
            Lanes response = (fr >= broadcast(response_count - 1)) ? broadcast(response_lut[response_count - 1])
                                                                   : rlo + tr * (rhi - rlo);
            const Lanes depth = attenuation_per_mm[j] * r;
            Lanes attenuation = one;
            if (standard) {
                attenuation = standard_attenuation(depth, 255);
            } else {
                Lanes fe = maximum(zero, minimum(broadcast(attenuation_count - 1),
                                                 depth * (attenuation_count - 1) / attenuation_limit));
                Indices attenuation_cell =
                    __builtin_convertvector(minimum(fe, broadcast(attenuation_count - 2)), Indices);
                Lanes te = fe - __builtin_convertvector(attenuation_cell, Lanes),
                      elo = gather(attenuation_lut, attenuation_cell),
                      ehi = gather(attenuation_lut, attenuation_cell + 1);
                attenuation = elo + te * (ehi - elo);
                attenuation = (depth <= zero) ? one : attenuation;
                unsigned tail = _mm512_cmp_pd_mask(depth, broadcast(attenuation_limit), _CMP_GE_OQ);
                if (tail) {
                    for (int k = 0; k < 8; ++k)
                        if (tail & (1u << k)) attenuation[k] = std::exp(-depth[k]);
                }
            }
            Lanes amplitude = phase * solid_angle * response * visibility * attenuation;
            amplitude =
                ((r2 > broadcast(1.e-12)) & (amplitude > zero) & (amplitude <= broadcast(1.7976931348623157e308)))
                    ? amplitude
                    : zero;
            total += amplitude;
            if (channel[j] == 0)
                ray += amplitude;
            else
                ram += amplitude;
            if (bins > 0) {
                Lanes arrival = base_time[j] + group_index[j] * r / 299.792458;
                Lanes bin_coordinate = maximum(zero, minimum(broadcast(bins - 1), (arrival - first_time) / time_step));
                Indices bin_index = __builtin_convertvector(bin_coordinate, Indices);
                // Group lanes sharing a bin. Each lane still sums source
                // nodes in their original order; this is not a reduction.
                unsigned remaining = 255;
                while (remaining) {
                    int lane = __builtin_ctz(remaining);
                    int bin = bin_index[lane];
                    unsigned lanes = _mm256_cmpeq_epi32_mask((__m256i)bin_index, _mm256_set1_epi32(bin));
                    double *mass_row = bin_mass.data() + bin * 8;
                    double *moment_row = bin_moment.data() + bin * 8;
                    Lanes old_mass = _mm512_loadu_pd(mass_row), old_moment = _mm512_loadu_pd(moment_row);
                    _mm512_storeu_pd(mass_row, _mm512_mask_add_pd(old_mass, lanes, old_mass, amplitude));
                    _mm512_storeu_pd(moment_row, _mm512_mask3_fmadd_pd(amplitude, arrival, old_moment, lanes));
                    remaining &= ~lanes;
                }
            }
        }
        for (int k = 0; k < width; ++k) {
            int column = first + k;
            charge[column] = total[k];
            rayleigh[column] = ray[k];
            raman[column] = ram[k];
            for (int ib = 0; ib < bins; ++ib) {
                time_mass[ib * receivers + column] = bin_mass[ib * 8 + k];
                time_moment[ib * receivers + column] = bin_moment[ib * 8 + k];
            }
        }
    };
    for (int i = 0; i < receivers; i += 8) block(i);
    return 0;
}