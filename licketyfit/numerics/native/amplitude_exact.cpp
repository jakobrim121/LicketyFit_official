#include "amplitude_math.hpp"
extern "C" int lf_tail_evaluate(int nv, int na, int cap, int64_t stride, const double *amplitudes,
                                const int64_t *offsets, const double *totals, const double *packed,
                                const double *response, const int64_t *charge, const double *ref, double scale,
                                double low, double high, double support, int occupancy, double *out, double *errors) {
    std::vector<double> p;
    bool window = std::isfinite(low) && std::isfinite(high) && high > low;
    for (int v = 0; v < nv; ++v) {
        double a = amplitudes[v];
        if (a < 0 || !std::isfinite(a)) return 3;
        out[v] = 0.;
        errors[v] = 0.;
        for (int i = 0; i < na; ++i) {
            if (totals[4 * na + i] == 0) continue;
            double total = totals[i] + a * totals[na + i];
            if (total <= 0 || !std::isfinite(total)) {
                out[v] += total == 0 && occupancy && window ? std::log(high - low) : -std::log(1e-300);
                continue;
            }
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
            densityerror = acceptance > 0 ? densityerror / acceptance : 0.;
            density = acceptance > 0 ? density / acceptance : 0.;
            if (occupancy) {
                double mb = std::max(scale * (totals[2 * na + i] + a * totals[3 * na + i]), 0.),
                       mr = std::max(scale * (ref[i] + a * ref[na + i]), 0.);
                double gate = mb / (mb + std::max(support, 1e-12));
                double trust = gate + (1. - gate) * (-std::expm1(-mr));
                density = trust * density + (1. - trust) / std::max(high - low, 1e-12);
                densityerror *= trust;
            }
            out[v] += -std::log(std::max(density, 1e-300));
            errors[v] += std::log1p(densityerror / std::max(density, 1e-300));
        }
    }
    return 0;
}
