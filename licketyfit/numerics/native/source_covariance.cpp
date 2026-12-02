// Integrate covariance by supplying the positive Gaussian-field kernel
// K(i,j) = exp(f_i dot f_j - shift). The Python caller applies the quadrature
// weights and observable controls. shift keeps exponents finite and cancels
// from normalized moment ratios. Symmetry lets each 8-by-8 block serve twice.
// Exact symmetry reuse for the full positive covariance matrix, on one core.
// Every dot product retains the original field order and strict F64 arithmetic.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
using V = double __attribute__((vector_size(64)));
extern "C" V _ZGVeN8v_exp(V);

static inline void transpose(V *a) {
    V t[8], s[8];
    for (int k = 0; k < 4; ++k) {
        t[2 * k] = _mm512_unpacklo_pd(a[2 * k], a[2 * k + 1]);
        t[2 * k + 1] = _mm512_unpackhi_pd(a[2 * k], a[2 * k + 1]);
    }
    for (int k = 0; k < 2; ++k) {
        const int p = 4 * k;
        s[p] = _mm512_shuffle_f64x2(t[p], t[p + 2], 0x88);
        s[p + 1] = _mm512_shuffle_f64x2(t[p + 1], t[p + 3], 0x88);
        s[p + 2] = _mm512_shuffle_f64x2(t[p], t[p + 2], 0xdd);
        s[p + 3] = _mm512_shuffle_f64x2(t[p + 1], t[p + 3], 0xdd);
    }
    for (int k = 0; k < 4; ++k) {
        a[k] = _mm512_shuffle_f64x2(s[k], s[k + 4], 0x88);
        a[k + 4] = _mm512_shuffle_f64x2(s[k], s[k + 4], 0xdd);
    }
}

extern "C" int lf_source_covariance(int n, int r, const double *fields, double shift, double *output) {
    if (n < 0 || r < 1 || r > 5 || !std::isfinite(shift)) return 1;
    if (n % 8) {
        for (int i = 0; i < n; ++i) {
            int j = 0;
            for (; j + 8 <= n; j += 8) {
                V value = {};
                for (int k = 0; k < r; ++k)
                    value += fields[int64_t(k) * n + i] * _mm512_loadu_pd(fields + int64_t(k) * n + j);
                _mm512_storeu_pd(output + int64_t(i) * n + j, _ZGVeN8v_exp(value - shift));
            }
            for (; j < n; ++j) {
                double value = 0.;
                for (int k = 0; k < r; ++k) value += fields[int64_t(k) * n + i] * fields[int64_t(k) * n + j];
                output[int64_t(i) * n + j] = std::exp(value - shift);
            }
        }
        return 0;
    }
    for (int i = 0; i < n; i += 8)
        for (int j = i; j < n; j += 8) {
            V right[5], block[8];
            for (int k = 0; k < r; ++k) right[k] = _mm512_loadu_pd(fields + int64_t(k) * n + j);
            for (int lane = 0; lane < 8; ++lane) {
                V value = {};
                for (int k = 0; k < r; ++k) value += fields[int64_t(k) * n + i + lane] * right[k];
                block[lane] = _ZGVeN8v_exp(value - shift);
                _mm512_storeu_pd(output + int64_t(i + lane) * n + j, block[lane]);
            }
            if (i != j) {
                transpose(block);
                for (int lane = 0; lane < 8; ++lane) _mm512_storeu_pd(output + int64_t(j + lane) * n + i, block[lane]);
            }
        }
    return 0;
}
