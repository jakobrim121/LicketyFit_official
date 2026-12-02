// Gaussian cone-residual integration for the wavelength-resolved primary.
// Eight SIMD lanes represent eight receivers. Lane order never changes the
// order in which a receiver accumulates path segments or wavelengths.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>

using ReceiverLanes = double __attribute__((vector_size(64)));
extern "C" ReceiverLanes _ZGVeN8v_erf(ReceiverLanes);
extern "C" ReceiverLanes _ZGVeN8v_erfc(ReceiverLanes);
extern "C" ReceiverLanes _ZGVeN8v_exp(ReceiverLanes);
extern "C" ReceiverLanes _ZGVeN8vv_pow(ReceiverLanes, ReceiverLanes);

static inline ReceiverLanes broadcast(double value) { return _mm512_set1_pd(value); }
static inline ReceiverLanes lane_min(ReceiverLanes a, ReceiverLanes b) { return _mm512_min_pd(a, b); }
static inline ReceiverLanes lane_max(ReceiverLanes a, ReceiverLanes b) { return _mm512_max_pd(a, b); }
static inline ReceiverLanes lane_abs(ReceiverLanes a) { return _mm512_abs_pd(a); }
static inline ReceiverLanes lane_sqrt(ReceiverLanes a) { return _mm512_sqrt_pd(a); }

struct Segment {
    double length, position_x, position_y, position_z;
    double tangent_x, tangent_y, tangent_z, tangent_norm;
    double position_variance, cross_covariance, slope_variance;
    double chromatic_variance, chromatic_bound;
    double yield_scale, emission_distance, emission_time;
};

struct SegmentDerivative {
    double position_x, position_y, position_z, tangent_x, tangent_y, tangent_z;
};

// Integral_0^1 Normal(f0 + a*(f1-f0); 0, sigma) da.
// The nearly-flat limit uses three-point Gaussian quadrature to avoid dividing
// two almost equal CDF values. For separated endpoints, tail-aware CDF
// differences avoid cancellation. Preserve the supplied scalar path's shared
// erfc evaluation and the derivative path's erf evaluation across zero: the
// mathematically equivalent formulas have different final rounding.
template <bool shared_tail>
static inline ReceiverLanes interval_value(ReceiverLanes f0, ReceiverLanes f1, ReceiverLanes sigma, __mmask8 active) {
    ReceiverLanes result = {}, zero = broadcast(0.), difference = f1 - f0;
    __mmask8 flat = active & _mm512_cmp_pd_mask(lane_abs(difference), 1.e-3 * sigma, _CMP_LT_OQ);
    if (flat) {
        const double fraction[] = {.1127016653792583, .5, .8872983346207417};
        const double weight[] = {5. / 18., 4. / 9., 5. / 18.};
        ReceiverLanes integral = {};
        for (int point = 0; point < 3; ++point) {
            ReceiverLanes z = _mm512_mask_mov_pd(zero, flat, (f0 + fraction[point] * difference) / sigma);
            ReceiverLanes density = (_ZGVeN8v_exp(-.5 * z * z) / std::sqrt(2. * M_PI)) / sigma;
            integral += weight[point] * density;
        }
        result = _mm512_mask_mov_pd(result, flat, integral);
    }
    __mmask8 ordinary = active & ~flat;
    if (ordinary) {
        ReceiverLanes z0 = f0 / sigma, z1 = f1 / sigma, probability = {};
        __mmask8 positive =
            ordinary & _mm512_cmp_pd_mask(z0, zero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(z1, zero, _CMP_GT_OQ);
        __mmask8 negative =
            ordinary & _mm512_cmp_pd_mask(z0, zero, _CMP_LT_OQ) & _mm512_cmp_pd_mask(z1, zero, _CMP_LT_OQ);
        __mmask8 same_side = positive | negative, mixed = ordinary & ~same_side;
        if constexpr (shared_tail) {
            ReceiverLanes u0 = _mm512_mask_mov_pd(zero, ordinary, lane_abs(z0) / std::sqrt(2.));
            ReceiverLanes u1 = _mm512_mask_mov_pd(zero, ordinary, lane_abs(z1) / std::sqrt(2.));
            ReceiverLanes tail0 = _ZGVeN8v_erfc(u0), tail1 = _ZGVeN8v_erfc(u1);
            probability = _mm512_mask_mov_pd(probability, positive, .5 * (tail0 - tail1));
            probability = _mm512_mask_mov_pd(probability, negative, .5 * (tail1 - tail0));
            if (mixed) {
                ReceiverLanes erf0 = broadcast(1.) - tail0, erf1 = broadcast(1.) - tail1;
                erf0 = _mm512_mask_mov_pd(erf0, _mm512_cmp_pd_mask(z0, zero, _CMP_LT_OQ), -erf0);
                erf1 = _mm512_mask_mov_pd(erf1, _mm512_cmp_pd_mask(z1, zero, _CMP_LT_OQ), -erf1);
                probability = _mm512_mask_mov_pd(probability, mixed, .5 * (erf1 - erf0));
            }
        } else {
            if (same_side) {
                ReceiverLanes u0 = _mm512_mask_mov_pd(zero, same_side, lane_abs(z0) / std::sqrt(2.));
                ReceiverLanes u1 = _mm512_mask_mov_pd(zero, same_side, lane_abs(z1) / std::sqrt(2.));
                ReceiverLanes tail0 = _ZGVeN8v_erfc(u0), tail1 = _ZGVeN8v_erfc(u1);
                probability = _mm512_mask_mov_pd(probability, positive, .5 * (tail0 - tail1));
                probability = _mm512_mask_mov_pd(probability, negative, .5 * (tail1 - tail0));
            }
            if (mixed) {
                ReceiverLanes u0 = _mm512_mask_mov_pd(zero, mixed, z0 / std::sqrt(2.));
                ReceiverLanes u1 = _mm512_mask_mov_pd(zero, mixed, z1 / std::sqrt(2.));
                probability = _mm512_mask_mov_pd(probability, mixed, .5 * (_ZGVeN8v_erf(u1) - _ZGVeN8v_erf(u0)));
            }
        }
        result = _mm512_mask_mov_pd(result, ordinary, probability / difference);
    }
    return result;
}

struct IntervalDerivative {
    ReceiverLanes value, start, end, width;
};

static inline IntervalDerivative interval_derivative(ReceiverLanes f0, ReceiverLanes f1, ReceiverLanes sigma,
                                                     __mmask8 active) {
    IntervalDerivative out = {};
    ReceiverLanes zero = broadcast(0.), difference = f1 - f0;
    __mmask8 flat = active & _mm512_cmp_pd_mask(lane_abs(difference), 1.e-3 * sigma, _CMP_LT_OQ);
    if (flat) {
        const double fraction[] = {.1127016653792583, .5, .8872983346207417};
        const double weight[] = {5. / 18., 4. / 9., 5. / 18.};
        for (int point = 0; point < 3; ++point) {
            ReceiverLanes residual = f0 + fraction[point] * difference;
            ReceiverLanes z = _mm512_mask_mov_pd(zero, flat, residual / sigma);
            ReceiverLanes density = (_ZGVeN8v_exp(-.5 * z * z) / std::sqrt(2. * M_PI)) / sigma;
            ReceiverLanes derivative = -residual * density / (sigma * sigma);
            out.value += weight[point] * density;
            out.start += weight[point] * (1. - fraction[point]) * derivative;
            out.end += weight[point] * fraction[point] * derivative;
            out.width += weight[point] * density * (z * z - 1.) / sigma;
        }
        out.value = _mm512_maskz_mov_pd(flat, out.value);
        out.start = _mm512_maskz_mov_pd(flat, out.start);
        out.end = _mm512_maskz_mov_pd(flat, out.end);
        out.width = _mm512_maskz_mov_pd(flat, out.width);
    }
    __mmask8 ordinary = active & ~flat;
    if (ordinary) {
        ReceiverLanes value = interval_value<false>(f0, f1, sigma, ordinary);
        ReceiverLanes z0 = _mm512_maskz_mov_pd(ordinary, f0 / sigma), z1 = _mm512_maskz_mov_pd(ordinary, f1 / sigma);
        ReceiverLanes p0 = (_ZGVeN8v_exp(-.5 * z0 * z0) / std::sqrt(2. * M_PI)) / sigma;
        ReceiverLanes p1 = (_ZGVeN8v_exp(-.5 * z1 * z1) / std::sqrt(2. * M_PI)) / sigma;
        out.value = _mm512_mask_mov_pd(out.value, ordinary, value);
        out.start = _mm512_mask_mov_pd(out.start, ordinary, (value - p0) / difference);
        out.end = _mm512_mask_mov_pd(out.end, ordinary, (p1 - value) / difference);
        out.width = _mm512_mask_mov_pd(out.width, ordinary, (f0 * p0 - f1 * p1) / (sigma * difference));
    }
    return out;
}

static inline ReceiverLanes acceptance_power(ReceiverLanes cosine, __mmask8 active, double exponent) {
    ReceiverLanes input = _mm512_mask_mov_pd(broadcast(1.), active, cosine);
    return _mm512_mask_mov_pd(broadcast(0.), active, _ZGVeN8vv_pow(input, broadcast(exponent)));
}
