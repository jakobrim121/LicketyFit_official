// Eight independent PMT mixtures, with the same recurrence order as Numba.
// AVX512 changes how many channels run at once, not the sum within a channel.
// Scalar libm log and explicit multiply/add ordering preserve final rounding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

using EightDoubles = double __attribute__((vector_size(64)));
inline EightDoubles broadcast(double value) { return _mm512_set1_pd(value); }

extern "C" int charge_mixtures(int channel_count, int count_cap, const double *expected_pe, const double *response,
                               const int64_t *charge_bounds, const double *response_bounds, double *log_probability,
                               double *score, uint8_t *needs_fallback) {
    const EightDoubles one = broadcast(1.0);
    int exceptional_channels = 0;
    for (int first = 0; first < channel_count; first += 8) {
        const int width = std::min(8, channel_count - first);
        const int block = first / 8;
        __mmask8 active = (1u << width) - 1;
        __mmask8 broken = 0;
        EightDoubles mean = {}, limits = {}, bounds = {};
        for (int lane = 0; lane < 8; ++lane) {
            const int channel = first + std::min(lane, width - 1);
            mean[lane] = expected_pe[channel];
            bounds[lane] = response_bounds[channel];
            if (!std::isfinite(mean[lane]) || mean[lane] <= 0.0 || mean[lane] > 1.e6) {
                limits[lane] = 0.0;
                active &= ~(1u << lane);
                if (mean[lane] > 1.e6) broken |= (1u << lane);
            } else {
                const int mean_bound = int(std::ceil(mean[lane] + 12.0 * std::sqrt(mean[lane] + 1.0) + 12.0));
                limits[lane] = std::min(count_cap, std::max(20, std::max(mean_bound, int(charge_bounds[channel]))));
            }
        }

        // Layout: [block of eight channels, latent count, lane]. Each load
        // obtains the response for the same count in eight different PMTs.
        const double *block_response = response + block * (count_cap + 1) * 8;
        EightDoubles polynomial = one;
        EightDoubles weight_sum = _mm512_loadu_pd(block_response);
        EightDoubles count_sum = {}, count_squared_sum = {};
        for (int count = 1; active && count <= count_cap; ++count) {
            const EightDoubles next_polynomial = polynomial * (mean / broadcast(double(count)));
            const EightDoubles weight = next_polynomial * _mm512_loadu_pd(block_response + count * 8);
            polynomial = _mm512_mask_mov_pd(polynomial, active, next_polynomial);
            weight_sum = _mm512_mask_add_pd(weight_sum, active, weight_sum, weight);
            count_sum = _mm512_mask_add_pd(count_sum, active, count_sum, double(count) * weight);
            count_squared_sum =
                _mm512_mask_add_pd(count_squared_sum, active, count_squared_sum, double(count * count) * weight);
            const __mmask8 finite =
                _mm512_cmp_pd_mask(_mm512_abs_pd(polynomial), broadcast(INFINITY), _CMP_LT_OQ) &
                _mm512_cmp_pd_mask(_mm512_abs_pd(weight_sum), broadcast(INFINITY), _CMP_LT_OQ) &
                _mm512_cmp_pd_mask(_mm512_abs_pd(count_sum), broadcast(INFINITY), _CMP_LT_OQ) &
                _mm512_cmp_pd_mask(_mm512_abs_pd(count_squared_sum), broadcast(INFINITY), _CMP_LT_OQ);
            broken |= active & ~finite;
            active &= finite;
            if (count % 4 == 0) {
                const EightDoubles tail_bound = polynomial * bounds;
                const __mmask8 negligible =
                    _mm512_cmp_pd_mask(broadcast(count), mean, _CMP_GE_OQ) &
                    _mm512_cmp_pd_mask(_mm512_abs_pd(bounds), broadcast(INFINITY), _CMP_LT_OQ) &
                    _mm512_cmp_pd_mask(tail_bound, 5.551115123125783e-17 * weight_sum, _CMP_LT_OQ) &
                    _mm512_cmp_pd_mask(limits * tail_bound, 5.551115123125783e-17 * count_sum, _CMP_LT_OQ) &
                    _mm512_cmp_pd_mask(limits * limits * tail_bound, 5.551115123125783e-17 * count_squared_sum,
                                       _CMP_LT_OQ);
                active &= ~negligible;
            }
            active &= ~_mm512_cmp_pd_mask(broadcast(count), limits, _CMP_GE_OQ);
        }

        for (int lane = 0; lane < width; ++lane) {
            const int channel = first + lane;
            needs_fallback[channel] = 0;
            if (!std::isfinite(mean[lane]) || mean[lane] < 0.0) {
                log_probability[channel] = -1.e300;
                score[channel] = 0.0;
                continue;
            }
            if (mean[lane] == 0.0) {
                if (weight_sum[lane] > 0.0 && std::isfinite(weight_sum[lane])) {
                    log_probability[channel] = std::log(weight_sum[lane]);
                    score[channel] = 1.0 - block_response[8 + lane] / weight_sum[lane];
                } else {
                    log_probability[channel] = -1.e300;
                    score[channel] = 0.0;
                }
                continue;
            }
            if (!(broken & (1u << lane)) && weight_sum[lane] > 0.0) {
                const double posterior_mean = count_sum[lane] / weight_sum[lane];
                const double second_moment = count_squared_sum[lane] / weight_sum[lane];
                double variance = second_moment - posterior_mean * posterior_mean;
                if (variance < 0.0 && variance > -1.e-12 * std::max(second_moment, 1.0)) variance = 0.0;
                if (variance >= 0.0 && std::isfinite(variance)) {
                    log_probability[channel] = -mean[lane] + std::log(weight_sum[lane]);
                    if (mean[lane] > 1.e-300) {
                        score[channel] = 1.0 - posterior_mean / mean[lane];
                    } else {
                        const double p0 = block_response[lane];
                        const double p1 = block_response[8 + lane];
                        score[channel] = p0 > 0.0 && std::isfinite(p0) && std::isfinite(p1) ? 1.0 - p1 / p0 : 0.0;
                    }
                    continue;
                }
            }
            // The caller recomputes only these lanes using log-sum-exp.
            needs_fallback[channel] = 1;
            ++exceptional_channels;
            log_probability[channel] = 0.0;
            score[channel] = 0.0;
        }
    }
    return exceptional_channels;
}
