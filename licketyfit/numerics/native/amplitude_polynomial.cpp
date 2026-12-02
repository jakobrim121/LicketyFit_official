#include "amplitude_math.hpp"
// Prepare nonnegative polynomial coefficients in electron amplitude, then
// evaluate many amplitude nodes with Horner's recurrence. A shared scalar
// reciprocal replaces lane-wise division; the error bound includes its rounding.
#include <cstring>
// Nonnegative affine-PGF polynomials for the unchanged first-arrival density.
// D_n=(hi^n-lo^n)/n! is formed without subtraction:
// D_(n+1)=(hi D_n + (hi-lo) lo^n/n!)/(n+1).
// Electron-degree omission is bounded by the positive charge polynomial tail.
static inline double polynomial(const double *c, int n, double a) {
    double v = c[n];
    for (int k = n - 1; k >= 0; --k) v = v * a + c[k];
    return v;
}
extern "C" int lf_poly_prepare(int na, int cap, int degree, int64_t stride, const int64_t *offsets,
                               const double *totals, const double *packed, const double *response,
                               const int64_t *charge, double scale, double maxa, int64_t *full_degree,
                               int64_t *electron_degree, double *qcoeff, double *timed, double *maximum_pdf) {
    const int size = degree + 1;
    const int padded = ((size + 7) / 8) * 8;
    std::vector<double> lo(size), comp(3 * size);
    std::vector<V> atom_low(size), atom_dif(size), atom_sum(size), atom_comp(size);
    for (int i = 0; i < na; ++i) {
        full_degree[i] = electron_degree[i] = -1;
        double f = scale * totals[i], e = scale * totals[na + i], lam = f + maxa * e;
        if (totals[4 * na + i] == 0) {
            full_degree[i] = electron_degree[i] = 0;
            continue;
        }
        if (f < 0 || e < 0 || lam > 300 || !std::isfinite(lam)) continue;
        int nmax = std::min(cap, std::max({20, int(charge[i]), int(std::ceil(lam + 12 * std::sqrt(lam + 1) + 12))}));
        if (nmax > degree) continue;
        double *qc = qcoeff + int64_t(i) * size;
        const double *r = response + int64_t(i) * (cap + 1);
        // With nonnegative R(Q|n), Poisson exponential tilting makes N|Q
        // stochastically increasing in lambda. A tail bound at maximum amplitude
        // therefore covers every smaller nonnegative amplitude.
        std::vector<double> count_terms(nmax + 1);
        double poisson = 1., count_total = r[0];
        count_terms[0] = r[0];
        for (int n = 1; n <= nmax; ++n) {
            poisson *= lam / n;
            count_terms[n] = poisson * r[n];
            count_total += count_terms[n];
        }
        if (!(count_total > 0) || !std::isfinite(count_total)) continue;
        double count_tail = 0.;
        while (nmax > 1 && count_tail + count_terms[nmax] <= 1e-17 * count_total) {
            count_tail += count_terms[nmax];
            --nmax;
        }
        std::fill(lo.begin(), lo.end(), 0.);
        lo[0] = 1.;
        qc[0] = r[0];
        for (int n = 1; n <= nmax; ++n) {
            for (int k = n; k >= 0; --k) lo[k] = (f * lo[k] + (k ? e * lo[k - 1] : 0.)) / n;
            for (int k = 0; k <= n; ++k) qc[k] += r[n] * lo[k];
        }
        double total = polynomial(qc, nmax, maxa), power = 1., tail = 0.;
        int cutoff = nmax;
        for (int k = 0; k < nmax; ++k) power *= maxa;
        for (int k = nmax; k > 0; --k) {
            double term = qc[k] * power;
            if (tail + term > 1e-16 * total) break;
            tail += term;
            cutoff = k - 1;
            power /= maxa;
        }
        full_degree[i] = nmax;
        electron_degree[i] = cutoff;
        double *output = timed + int64_t(i) * 3 * size;
        std::fill(comp.begin(), comp.end(), 0.);
        double maxpdf = 0.;
        // SIMD lanes carry independent timing atoms. Coefficient recursion remains
        // positive; descending k preserves the previous order in-place. Sum atoms
        // in the original order with the same compensation and operation grouping.
        for (int64_t j = offsets[i]; j < offsets[i + 1]; j += 8) {
            const int width = int(std::min<int64_t>(8, offsets[i + 1] - j));
            V vd0 = {}, vd1 = {}, vl0 = {}, vl1 = {};
            double factors[3][8] = {};
            bool live = false;
            for (int lane = 0; lane < width; ++lane) {
                const int64_t x = j + lane;
                vd0[lane] = scale * packed[x];
                vd1[lane] = scale * packed[stride + x];
                vl0[lane] = scale * packed[2 * stride + x];
                vl1[lane] = scale * packed[3 * stride + x];
                for (int b = 0; b < 3; ++b) factors[b][lane] = packed[(4 + b) * stride + x];
                maxpdf = std::max(maxpdf, factors[0][lane] + factors[2][lane]);
                live = live || factors[0][lane] != 0. || factors[1][lane] != 0. || factors[2][lane] != 0.;
            }
            if (!live) continue;
            const V vh0 = vl0 + vd0, vh1 = vl1 + vd1, zero = {};
            for (int k = 0; k <= cutoff; ++k) atom_low[k] = atom_dif[k] = atom_sum[k] = atom_comp[k] = zero;
            atom_low[0] = broadcast(1.);
            for (int n = 1; n <= nmax; ++n) {
                const V invn = broadcast(1.0 / double(n)), vr = broadcast(r[n]);
                for (int k = std::min(n, cutoff); k >= 0; --k) {
                    V lv = atom_low[k], lp = k ? atom_low[k - 1] : zero;
                    V dv = atom_dif[k], dp = k ? atom_dif[k - 1] : zero;
                    V next_d = (vh0 * dv + vh1 * dp + vd0 * lv + vd1 * lp) * invn;
                    V next_l = (vl0 * lv + vl1 * lp) * invn;
                    atom_dif[k] = next_d;
                    atom_low[k] = next_l;
                    if (r[n] != 0.) {
                        V y = vr * next_d - atom_comp[k], next_sum = atom_sum[k] + y;
                        atom_comp[k] = (next_sum - atom_sum[k]) - y;
                        atom_sum[k] = next_sum;
                    }
                }
            }
            for (int lane = 0; lane < width; ++lane) {
                for (int b = 0; b < 3; ++b) {
                    double factor = factors[b][lane];
                    if (factor == 0.) continue;
                    for (int k = 0; k <= cutoff; ++k) {
                        int ix = b * size + k;
                        double y = factor * atom_sum[k][lane] - comp[ix], t = output[ix] + y;
                        comp[ix] = (t - output[ix]) - y;
                        output[ix] = t;
                    }
                }
            }
        }
        maximum_pdf[i] = maxpdf;
    }
    return 0;
}
static void literal_column(int i, int na, int cap, int64_t stride, double a, const int64_t *offsets,
                           const double *totals, const double *packed, const double *response, const int64_t *charge,
                           const double *ref, const double *relocation, double scale, double low, double high,
                           double support, int occupancy, double &value, double &error) {
    double total = totals[i] + a * totals[na + i];
    value = error = 0.;
    if (total <= 0 || !std::isfinite(total)) {
        value = total == 0 && occupancy && high > low ? std::log(high - low) : -std::log(1e-300);
        return;
    }
    std::vector<double> p;
    count_posterior(std::max(scale * total, 1e-300), response + int64_t(i) * (cap + 1), cap, int(charge[i]), p);
    double density = 0., acceptance = 0., densityerror = 0.;
    for (int64_t j = offsets[i]; j < offsets[i + 1]; j += 8) {
        int width = int(std::min<int64_t>(8, offsets[i + 1] - j));
        V delta = {}, lo = {}, hi = {};
        for (int k = 0; k < width; ++k) {
            int64_t ix = j + k;
            delta[k] = (packed[ix] + a * packed[stride + ix]) / total;
            lo[k] = (packed[2 * stride + ix] + a * packed[3 * stride + ix]) / total;
            hi[k] = lo[k] + delta[k];
        }
        V val = broadcast(p.back()), difference = {};
        for (int k = int(p.size()) - 2; k >= 0; --k) {
            difference = hi * difference + val;
            val = lo * val + broadcast(p[k]);
        }
        V weight = delta * difference;
        for (int k = 0; k < width; ++k) {
            double w = weight[k];
            if (w <= 0 || !std::isfinite(w)) continue;
            density += w * packed[4 * stride + j + k];
            acceptance += w * packed[5 * stride + j + k];
            densityerror += w * packed[6 * stride + j + k];
        }
    }

    double h = std::min(1., cap * relocation[i] / total);
    double lower = acceptance - h;
    density = acceptance > 0 ? density / acceptance : 0.;
    densityerror = lower > 0 ? (densityerror + h * (relocation[na + i] + density)) / lower : INFINITY;
    if (occupancy) {
        double mb = std::max(scale * (totals[2 * na + i] + a * totals[3 * na + i]), 0.),
               mr = std::max(scale * (ref[i] + a * ref[na + i]), 0.);
        double gate = mb / (mb + std::max(support, 1e-12));
        double trust = gate + (1. - gate) * (-std::expm1(-mr));
        density = trust * density + (1. - trust) / std::max(high - low, 1e-12);
        densityerror *= trust;
    }
    value = -std::log(std::max(density, 1e-300));
    error = density > densityerror ? -std::log1p(-densityerror / density) : INFINITY;
}
extern "C" int lf_poly_evaluate(int nv, int na, int cap, int degree, int64_t stride, const double *amplitudes,
                                const int64_t *full_degree, const int64_t *electron_degree, const double *qcoeff,
                                const double *timed, const double *maximum_pdf, const double *totals,
                                const double *response, const int64_t *charge, const double *ref,
                                const int64_t *offsets, const double *packed, const double *relocation, double scale,
                                double low, double high, double support, double tolerance, double maxa, int occupancy,
                                double *out, double *errors, int64_t *stats) {
    const int size = degree + 1;
    std::vector<double> logfactorial(size + 1);
    for (int n = 1; n <= size; ++n) logfactorial[n] = logfactorial[n - 1] + std::log(double(n));
    stats[0] = stats[1] = 0;
    for (int v = 0; v < nv; ++v) {
        double a = amplitudes[v];
        out[v] = 0.;
        errors[v] = 0.;
        if (a < 0 || !std::isfinite(a)) {
            errors[v] = INFINITY;
            continue;
        }
        for (int i = 0; i < na; ++i) {
            if (totals[4 * na + i] == 0) continue;
            ++stats[0];
            auto replay = [&]() {
                double value, error;
                literal_column(i, na, cap, stride, a, offsets, totals, packed, response, charge, ref, relocation, scale,
                               low, high, support, occupancy, value, error);
                out[v] += value;
                errors[v] += error;
                ++stats[1];
            };
            int nmax = int(full_degree[i]), cutoff = int(electron_degree[i]);
            if (nmax < 0 || cutoff < 0 || a > maxa) {
                replay();
                continue;
            }
            double total = totals[i] + a * totals[na + i], lam = scale * total;
            if (!(lam > 0) || lam > 300) {
                replay();
                continue;
            }
            const double *r = response + int64_t(i) * (cap + 1);
            const double *qc = qcoeff + int64_t(i) * size;
            const double *tc = timed + int64_t(i) * 3 * size;
            int last =
                std::min(cap, std::max({20, int(charge[i]), int(std::ceil(lam + 12 * std::sqrt(lam + 1) + 12))}));
            // Existing posterior trimming omits at most 1e-14 of its positive mass.
            // Bound that mass directly; no count-posterior reconstruction is needed.
            double n_tail = 1.002e-14 * polynomial(qc, nmax, a);
            if (last < nmax) {
                double term = std::exp((last + 1) * std::log(lam) - logfactorial[last + 1]);
                n_tail += term * r[last + 1];
                for (int n = last + 2; n <= nmax; ++n) {
                    term *= lam / n;
                    n_tail += term * r[n];
                }
            }
            double k_tail = 0.;
            if (cutoff < nmax) {
                k_tail = polynomial(qc + cutoff + 1, nmax - cutoff - 1, a) * std::pow(a, cutoff + 1);
            }
            double d = polynomial(tc, cutoff, a), accept = polynomial(tc + size, cutoff, a);
            double tiny = polynomial(tc + 2 * size, cutoff, a);
            double lower = accept - n_tail;
            if (!(lower > 0) || !std::isfinite(d) || !std::isfinite(accept)) {
                replay();
                continue;
            }
            double density = d / accept;
            double err =
                maximum_pdf[i] * (k_tail + n_tail) / lower + d * (k_tail + n_tail) / (accept * lower) + tiny / lower;
            // Positive recurrences and compensated atom sums have no cancellation.
            double round = (10 * std::max(nmax, last) + 144) * 2.220446049250313e-16;
            err += round * density;
            // Couple the original and relocated photon-time distributions. Conditional
            // on N, a minimum can change only if at least one of N source labels is
            // relocated. P(change) <= N*epsilon/total; N<=cap. Bound both the timing
            // density (kernel <= maxpdf) and its prompt-window acceptance (<=1).
            double h = std::min(1., cap * relocation[i] / total);
            if (h > 0) {
                double normalized_lower = lower / polynomial(qc, nmax, a) - h;
                if (!(normalized_lower > 0)) {
                    replay();
                    continue;
                }
                err += h * (relocation[na + i] + density + err) / normalized_lower;
            }
            double trust = 1.;
            if (occupancy) {
                double mb = std::max(scale * (totals[2 * na + i] + a * totals[3 * na + i]), 0.),
                       mr = std::max(scale * (ref[i] + a * ref[na + i]), 0.);
                double gate = mb / (mb + std::max(support, 1e-12));
                trust = gate + (1. - gate) * (-std::expm1(-mr));
                density = trust * density + (1. - trust) / std::max(high - low, 1e-12);
            }
            err = trust * err + 4.440892098500626e-16 * density;
            if (!(density > err) || !std::isfinite(err)) {
                replay();
                continue;
            }
            double bound = -std::log1p(-err / density);
            if (bound > tolerance / std::max(1, na)) {
                replay();
                continue;
            }
            out[v] += -std::log(std::max(density, 1e-300));
            errors[v] += bound;
        }
    }
    return 0;
}
