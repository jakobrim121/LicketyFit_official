// Cubic Hermite interpolation of a detector's calibrated angular response.
// A table carries analytic slopes, so its value and Jacobian describe the
// same smooth function. Eight lanes evaluate eight independent receivers.
#pragma once
#include <immintrin.h>
using AcceptanceLanes = double __attribute__((vector_size(64)));
using AcceptanceIndices = int __attribute__((vector_size(32)));
struct AcceptancePair {
    AcceptanceLanes value, slope;
};
inline AcceptancePair acceptance_table(AcceptanceLanes facing, const double *a) {
    const int intervals = int(a[7]);
    const double *values = a + 8, *slopes = values + intervals + 1;
    AcceptanceLanes zero = _mm512_setzero_pd(), one = _mm512_set1_pd(1.);
    AcceptanceLanes cosine = _mm512_max_pd(zero, _mm512_min_pd(one, facing));
    AcceptanceLanes coordinate = cosine * intervals;
    AcceptanceIndices cell =
        __builtin_convertvector(_mm512_min_pd(coordinate, _mm512_set1_pd(intervals - 1)), AcceptanceIndices);
    AcceptanceLanes fraction = coordinate - __builtin_convertvector(cell, AcceptanceLanes);
    AcceptanceLanes lower = _mm512_i32gather_pd((__m256i)cell, values, 8);
    AcceptanceLanes upper = _mm512_i32gather_pd((__m256i)(cell + 1), values, 8);
    AcceptanceLanes first = _mm512_i32gather_pd((__m256i)cell, slopes, 8) / intervals;
    AcceptanceLanes last = _mm512_i32gather_pd((__m256i)(cell + 1), slopes, 8) / intervals;
    AcceptanceLanes quadratic = 3. * (upper - lower) - 2. * first - last;
    AcceptanceLanes cubic = 2. * (lower - upper) + first + last;
    AcceptanceLanes value = lower + fraction * (first + fraction * (quadratic + fraction * cubic));
    AcceptanceLanes slope = intervals * (first + fraction * (2. * quadratic + 3. * fraction * cubic));
    __mmask8 interior = _mm512_cmp_pd_mask(facing, zero, _CMP_GT_OQ) & _mm512_cmp_pd_mask(facing, one, _CMP_LT_OQ);
    return {value, _mm512_maskz_mov_pd(interior, slope)};
}
