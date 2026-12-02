// Shared receiver-lane arithmetic for electron-light integration.
// Each lane is an independent PMT. Sources are always summed in their
// original longitudinal order; SIMD never changes the reduction order.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <immintrin.h>
using ReceiverLanes = double __attribute__((vector_size(64)));
using IndexLanes = int __attribute__((vector_size(32)));
extern "C" ReceiverLanes _ZGVeN8vv_pow(ReceiverLanes, ReceiverLanes);
extern "C" ReceiverLanes _ZGVeN8v_exp(ReceiverLanes);
inline ReceiverLanes broadcast(double x) { return _mm512_set1_pd(x); }
inline ReceiverLanes lane_min(ReceiverLanes x, ReceiverLanes y) { return _mm512_min_pd(x, y); }
inline ReceiverLanes lane_max(ReceiverLanes x, ReceiverLanes y) { return _mm512_max_pd(x, y); }
inline ReceiverLanes gather(const double *p, IndexLanes i) { return _mm512_i32gather_pd((__m256i)i, p, 8); }
inline ReceiverLanes fused_add(ReceiverLanes x, ReceiverLanes y, ReceiverLanes z) { return _mm512_fmadd_pd(x, y, z); }

// The interpolation and exponential continuation are shared by straight and
// curved tracks. Compile with contraction disabled: only the explicit FMA
// calls elsewhere reproduce the supplied Numba-derived arithmetic.
inline ReceiverLanes electron_survival(ReceiverLanes distance, __mmask8 active, const double *absorption_table,
                                       int absorption_count, const double *absorption_waves, int wavelength_count) {
    const ReceiverLanes zero = broadcast(0.);
    const double abs_h = absorption_table[2] - absorption_table[0];
    ReceiverLanes survival = {};
    const __mmask8 outside =
        active & _mm512_cmp_pd_mask(distance, broadcast(absorption_table[2 * (absorption_count - 1)]), _CMP_GE_OQ);
    const __mmask8 inside = active & ~outside;
    if (inside) {
        IndexLanes ia = __builtin_convertvector(
            lane_max(zero, lane_min(broadcast(absorption_count - 2), distance / abs_h)), IndexLanes);
        ReceiverLanes value = gather(absorption_table, ia * 2 + 1);
        ReceiverLanes slope = (gather(absorption_table, ia * 2 + 3) - value) / abs_h;
        ReceiverLanes result = value + (distance - gather(absorption_table, ia * 2)) * slope;
        survival = _mm512_mask_mov_pd(survival, inside, result);
    }
    if (outside) {
        ReceiverLanes total = {};
        for (int wave = 0; wave < wavelength_count; ++wave) {
            ReceiverLanes argument = _mm512_mask_mov_pd(zero, outside, -absorption_waves[2 * wave + 1] * distance);
            total += absorption_waves[2 * wave] * _ZGVeN8v_exp(argument);
        }
        survival = _mm512_mask_mov_pd(survival, outside, total);
    }
    return survival;
}
