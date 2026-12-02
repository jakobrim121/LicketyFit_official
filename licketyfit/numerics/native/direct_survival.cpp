// Molecular survival averaged over the detected Frank–Tamm spectrum.
// Eight independent receiver lanes retain the scalar wavelength order.
#include <algorithm>
#include <vector>
#include <immintrin.h>

using Lanes = double __attribute__((vector_size(64)));
extern "C" Lanes _ZGVeN8v_exp(Lanes);
static inline Lanes broadcast(double value) { return _mm512_set1_pd(value); }

extern "C" int direct_survival(int receivers, int wavelengths, const double *beta, const double *distance,
                               const double *wavelength, const double *quadrature, const double *efficiency,
                               const double *phase_index, const double *group_index, const double *rayleigh_per_m,
                               const double *raman_per_m, double *survival, double *group) {
    if (receivers < 0 || wavelengths < 1) return 1;
    std::vector<Lanes> spectrum(wavelengths);
    const Lanes zero = broadcast(0.), one = broadcast(1.);
    for (int first = 0; first < receivers; first += 8) {
        int count = std::min(8, receivers - first);
        Lanes speed = zero, path = zero;
        for (int lane = 0; lane < count; ++lane) {
            speed[lane] = beta[first + lane];
            path[lane] = distance[first + lane];
        }
        Lanes speed_squared = speed * speed, total = zero;
        for (int j = 0; j < wavelengths; ++j) {
            Lanes denominator =
                _mm512_max_pd(speed_squared * broadcast(phase_index[j] * phase_index[j]), broadcast(1e-300));
            Lanes emission = _mm512_max_pd(one - one / denominator, zero);
            spectrum[j] = ((broadcast(quadrature[j]) * broadcast(efficiency[j])) * emission) /
                          broadcast(wavelength[j] * wavelength[j]);
            total += spectrum[j];
        }
        Lanes arrived_sum = zero, weighted_group = zero, weight_sum = zero;
        Lanes physical_path = _mm512_max_pd(path, zero);
        __mmask8 emits = _mm512_cmp_pd_mask(total, zero, _CMP_GT_OQ);
        Lanes safe_total = _mm512_mask_mov_pd(one, emits, total);
        for (int j = 0; j < wavelengths; ++j) {
            Lanes weight = _mm512_maskz_mov_pd(emits, spectrum[j] / safe_total);
            Lanes arrived = weight * _ZGVeN8v_exp((-physical_path) * broadcast(rayleigh_per_m[j] + raman_per_m[j]) /
                                                  broadcast(1000.));
            weight_sum += weight;
            arrived_sum += arrived;
            weighted_group += arrived * broadcast(group_index[j]);
        }
        __mmask8 arrives = _mm512_cmp_pd_mask(arrived_sum, zero, _CMP_GT_OQ);
        Lanes safe_arrived = _mm512_mask_mov_pd(one, arrives, arrived_sum);
        Lanes mean_group = _mm512_mask_mov_pd(broadcast(1.384730463081079), arrives, weighted_group / safe_arrived);
        __mmask8 no_loss =
            _mm512_cmp_pd_mask(weight_sum, zero, _CMP_LE_OQ) | _mm512_cmp_pd_mask(path, zero, _CMP_LE_OQ);
        Lanes probability = _mm512_mask_mov_pd(arrived_sum, no_loss, one);
        for (int lane = 0; lane < count; ++lane) {
            survival[first + lane] = probability[lane];
            group[first + lane] = mean_group[lane];
        }
    }
    return 0;
}
