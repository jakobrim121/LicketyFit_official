// Apply exp(z dot f - |f|^2/2) to each source/receiver entry.
// z contains four standardized Gaussian source coordinates; f is the four
// physical field loadings at that emission distance and polar angle.
// Subtracting |f|^2/2 makes the mean multiplier one under the Gaussian prior.
// The final subthreshold segment uses the separately supplied tail loadings.
// Four positive Gaussian source fields, fused over eight ray directions.
// Clenshaw recurrence and all sums retain the NumPy expression order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
using V = double __attribute__((vector_size(64)));
extern "C" V _ZGVeN8v_exp(V);
static inline V broadcast(double x) { return _mm512_set1_pd(x); }
static inline V legendre4(const double *c, V x) {
    V c0 = broadcast(c[3]), c1 = broadcast(c[4]);
    for (int i = 3; i <= 5; ++i) {
        int nd = 7 - i;
        V tmp = c0;
        c0 = c[5 - i] - c1 * (double(nd - 1) / nd);
        c1 = tmp + c1 * x * (double(2 * nd - 1) / nd);
    }
    return c0 + c1 * x;
}
extern "C" int lf_four_field_apply(int ns, int nr, int offset, const double *input, const double *cosine,
                                   const double *s, const double *fields, const double *tail, const double *state,
                                   double range, double *output) {
    if (ns < 0 || nr < 0 || range <= 0 || !std::isfinite(range)) return 1;
    for (int i = 0; i < ns; ++i) {
        double fraction = s[i] / range;
        for (int j = 0; j < nr; j += 8) {
            int left = std::min(8, nr - j);
            __mmask8 mask = (1u << left) - 1;
            int64_t at = int64_t(i) * nr + j;
            V x = _mm512_maskz_loadu_pd(mask, cosine + at), f[4];
            for (int k = 0; k < 4; ++k)
                f[k] =
                    fraction <= 1. ? legendre4(fields + 10 * k, x) + fraction * fields[10 * k + 5] : broadcast(tail[k]);
            V exponent = state[0] * f[0] + state[1] * f[1] + state[2] * f[2] + state[3] * f[3];
            V variance = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
            V weight = _ZGVeN8v_exp(exponent - .5 * variance), v = _mm512_maskz_loadu_pd(mask, input + at);
            V result = offset ? (v + 1.) * weight - 1. : v * weight;
            _mm512_mask_storeu_pd(output + at, mask, result);
        }
    }
    return 0;
}
