// Shared numerical count law and Gaussian gate integral for timing kernels.
// P(n | q, mean) is proportional to mean^n/n! times the detector charge response.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

static void count_posterior(double mean_pe, const double *response, int cap, int charge_bound,
                            std::vector<double> &probability) {
    const int count_limit =
        std::min(cap, std::max({20, charge_bound, int(std::ceil(mean_pe + 12 * std::sqrt(mean_pe + 1) + 12))}));
    probability.assign(count_limit + 1, 0.0);
    if (mean_pe <= 0) return;
    double term = 1.0, total = response[0];
    probability[0] = total;
    bool valid = std::isfinite(total);
    for (int count = 1; count <= count_limit; ++count) {
        term *= mean_pe / count;
        probability[count] = term * response[count];
        total += probability[count];
        if (!std::isfinite(term) || !std::isfinite(total)) {
            valid = false;
            break;
        }
    }
    if (!valid || total <= 0) {
        double maximum = -INFINITY;
        for (int count = 0; count <= count_limit; ++count) {
            if (response[count] > 0) {
                probability[count] = count * std::log(mean_pe) - std::lgamma(count + 1) + std::log(response[count]);
                maximum = std::max(maximum, probability[count]);
            } else
                probability[count] = -INFINITY;
        }
        if (!std::isfinite(maximum)) {
            std::fill(probability.begin(), probability.end(), 0.0);
            return;
        }
        total = 0.0;
        for (int count = 0; count <= count_limit; ++count) {
            probability[count] = std::exp(probability[count] - maximum);
            total += probability[count];
        }
    }
    for (double &value : probability) value /= total;
    int last = count_limit;
    double omitted = 0.0;
    while (last > 1 && omitted + probability[last] <= 1e-14) {
        omitted += probability[last];
        --last;
    }
    probability.resize(last + 1);
    for (double &value : probability) value /= (1.0 - omitted);
}

static inline double normal_interval(double lower, double upper) {
    if (!std::isfinite(lower) || !std::isfinite(upper) || upper <= lower) return 0.0;
    if (lower <= -9.0 && upper >= 9.0) return 1.0; // Both erf values round to +/-1.
    const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
    if (upper <= 0) return .5 * (std::erfc(-upper * inverse_sqrt_two) - std::erfc(-lower * inverse_sqrt_two));
    if (lower >= 0) return .5 * (std::erfc(lower * inverse_sqrt_two) - std::erfc(upper * inverse_sqrt_two));
    return .5 * (std::erf(upper * inverse_sqrt_two) - std::erf(lower * inverse_sqrt_two));
}

#ifdef LF_FAST_TIMING
#include <immintrin.h>
using GaussianLanes = double __attribute__((vector_size(64)));
extern "C" GaussianLanes _ZGVeN8v_erf(GaussianLanes);
extern "C" GaussianLanes _ZGVeN8v_erfc(GaussianLanes);

// Independent intervals in eight lanes. Same-side tails use erfc, avoiding
// subtraction of probabilities near one. Invalid intervals have zero mass.
static inline GaussianLanes normal_intervals(GaussianLanes lower, GaussianLanes upper) {
    GaussianLanes zero = {}, probability = {};
    __mmask8 valid = _mm512_cmp_pd_mask(lower, upper, _CMP_LT_OQ) &
                     _mm512_cmp_pd_mask(_mm512_abs_pd(lower), _mm512_set1_pd(INFINITY), _CMP_LT_OQ) &
                     _mm512_cmp_pd_mask(_mm512_abs_pd(upper), _mm512_set1_pd(INFINITY), _CMP_LT_OQ);
    lower = _mm512_maskz_mov_pd(valid, lower);
    upper = _mm512_maskz_mov_pd(valid, upper);
    __mmask8 full = valid & _mm512_cmp_pd_mask(lower, _mm512_set1_pd(-9.), _CMP_LE_OQ) &
                    _mm512_cmp_pd_mask(upper, _mm512_set1_pd(9.), _CMP_GE_OQ);
    __mmask8 positive = valid & ~full & _mm512_cmp_pd_mask(lower, zero, _CMP_GE_OQ);
    __mmask8 negative = valid & ~full & _mm512_cmp_pd_mask(upper, zero, _CMP_LE_OQ);
    __mmask8 mixed = valid & ~(positive | negative | full);
    const double scale = 1. / std::sqrt(2.);
    if (positive | negative) {
        GaussianLanes a = _ZGVeN8v_erfc(_mm512_abs_pd(lower) * scale);
        GaussianLanes b = _ZGVeN8v_erfc(_mm512_abs_pd(upper) * scale);
        probability = _mm512_mask_mov_pd(probability, positive, .5 * (a - b));
        probability = _mm512_mask_mov_pd(probability, negative, .5 * (b - a));
    }
    if (mixed)
        probability =
            _mm512_mask_mov_pd(probability, mixed, .5 * (_ZGVeN8v_erf(upper * scale) - _ZGVeN8v_erf(lower * scale)));
    return _mm512_mask_mov_pd(probability, full, _mm512_set1_pd(1.));
}
#endif
