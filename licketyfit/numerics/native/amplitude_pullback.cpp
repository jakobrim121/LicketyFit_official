#include "amplitude_math.hpp"
#define broadcast charge_broadcast
#include "charge.cpp"
#undef broadcast

extern "C" int lf_selected_pullback(int nv, int na, int np, int cap, int64_t stride, const double *amplitude,
                                    const double *probability, const int64_t *offsets, const double *totals,
                                    const double *packed, const double *response, const int64_t *charge,
                                    const double *ref, const double *raw, const double *delta,
                                    const double *charge_response, const int64_t *charge_counts,
                                    const double *charge_bounds, double scale, double floor, double low, double high,
                                    double support, int occupancy, double *out, double *dpacked, double *dtotals,
                                    double *dref, double *draw, double *ddelta, int64_t *branches) {
    std::fill(branches, branches + 3, 0);
    std::fill(dpacked, dpacked + 6 * stride, 0.);
    std::fill(dtotals, dtotals + 2 * na, 0.);
    std::fill(dref, dref + 2 * na, 0.);
    std::fill(draw, draw + np, 0.);
    std::fill(ddelta, ddelta + np, 0.);
    std::vector<double> p, prime, weights(stride), dm(stride), dtail(stride);
    std::vector<double> lam(np), logp(np), score(np);
    std::vector<uint8_t> fallback(np);
    const double uniform = 1. / std::max(high - low, 1e-12), ss = std::max(support, 1e-12);
    for (int v = 0; v < nv; ++v) {
        const double a = amplitude[v], post = probability[v];
        out[v] = 0.;
        if (a < 0 || post < 0 || !std::isfinite(a) || !std::isfinite(post)) return 1;
        for (int i = 0; i < np; ++i) lam[i] = std::max(std::max(raw[i] + (a - 1.) * delta[i], 0.) * scale, floor);
        int rc = charge_mixtures(np, cap, lam.data(), charge_response, charge_counts, charge_bounds, logp.data(),
                                 score.data(), fallback.data());
        if (rc) return 2;
        for (int i = 0; i < np; ++i) {
            if (logp[i] <= -1e299 || !std::isfinite(logp[i]) || !std::isfinite(score[i])) return 3;
            out[v] -= logp[i];
            if ((raw[i] + (a - 1.) * delta[i]) * scale > floor) {
                double g = post * scale * score[i];
                draw[i] += g;
                ddelta[i] += (a - 1.) * g;
            }
        }
        for (int i = 0; i < na; ++i) {
            if (totals[4 * na + i] == 0.) continue;
            const double total = totals[i] + a * totals[na + i];
#ifdef LF_INITIALIZER_NUMERICS
            if (!(total > 0.) || !std::isfinite(total)) return 4;
#else
            if (!(total > 0.) || !std::isfinite(total)) {
                // Match literal_column / lf_tail_evaluate exactly. A channel
                // with zero timing mass has the forward's constant uniform
                // occupancy branch (or its constant density floor). There is
                // no count posterior or photon-atom derivative on this branch.
                out[v] += total == 0. && occupancy && high > low ? std::log(high - low) : -std::log(1e-300);
                ++branches[0];
                continue;
            }
#endif
            count_posterior(std::max(scale * total, 1e-300), response + int64_t(i) * (cap + 1), cap, int(charge[i]), p);
            if (p.size() < 2) return 5;
            prime.resize(p.size() - 1);
            for (int k = 0; k < int(prime.size()); ++k) prime[k] = (k + 1) * p[k + 1];
            double density = 0., acceptance = 0.;
            for (int64_t first = offsets[i]; first < offsets[i + 1]; first += 8) {
                int width = int(std::min<int64_t>(8, offsets[i + 1] - first));
                V mass = {}, lo = {}, hi = {};
                for (int lane = 0; lane < width; ++lane) {
                    int64_t j = first + lane;
                    mass[lane] = (packed[j] + a * packed[stride + j]) / total;
                    lo[lane] = (packed[2 * stride + j] + a * packed[3 * stride + j]) / total;
                    hi[lane] = lo[lane] + mass[lane];
                }
                V val = broadcast(p.back()), difference = {};
                for (int k = int(p.size()) - 2; k >= 0; --k) {
                    difference = hi * difference + val;
                    val = lo * val + broadcast(p[k]);
                }
                V pv = broadcast(prime.back()), pd = {};
                for (int k = int(prime.size()) - 2; k >= 0; --k) {
                    pd = hi * pd + pv;
                    pv = lo * pv + broadcast(prime[k]);
                }
                V weight = mass * difference, dmass = (pv + mass * pd) / total, dta = mass * pd / total;
                // Count-law normalization cancels in density / window acceptance.
                // These are derivatives of the unnormalized Poisson PGF, divided by
                // the same center normalization; suffix and mass carry all dependence.
                for (int lane = 0; lane < width; ++lane) {
                    int64_t j = first + lane;
                    weights[j] = weight[lane];
                    dm[j] = dmass[lane];
                    dtail[j] = dta[lane];
                    if (weights[j] < 0. || !std::isfinite(weights[j])) return 6;
                    density += weights[j] * packed[4 * stride + j];
                    acceptance += weights[j] * packed[5 * stride + j];
                }
            }
            if (acceptance < 0. || density < 0. || !std::isfinite(acceptance) || !std::isfinite(density)) return 7;
            if (acceptance == 0.) ++branches[0];
            if (density == 0.) ++branches[1];
            double conditional = acceptance > 0. ? density / acceptance : 0., trust = 1., gate = 1., ref_closed = 0.,
                   mb = 0., mr = 0.;
            if (occupancy) {
                mb = std::max(scale * (totals[2 * na + i] + a * totals[3 * na + i]), 0.);
                mr = std::max(scale * (ref[i] + a * ref[na + i]), 0.);
                gate = mb / (mb + ss);
                ref_closed = std::exp(-mr);
                trust = gate + (1. - gate) * (-std::expm1(-mr));
            }
            double observed = trust * conditional + (1. - trust) * uniform;
            if (!std::isfinite(observed)) return 8;
            // Reproduce the scorer's density floor and zero-window branch exactly.
            // A zero conditional density can still have a positive occupancy mixture.
            if (observed <= 1e-300) {
                out[v] -= std::log(1e-300);
                ++branches[2];
                continue;
            }
            out[v] -= std::log(observed);
            double df = acceptance > 0. ? -post * trust / (observed * acceptance) : 0.;
            double dac = -df * conditional;
            for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                double dw = df * packed[4 * stride + j] + dac * packed[5 * stride + j];
                double gm = dw * dm[j], gt = dw * dtail[j];
                dpacked[j] += gm;
                dpacked[stride + j] += a * gm;
                dpacked[2 * stride + j] += gt;
                dpacked[3 * stride + j] += a * gt;
                dpacked[4 * stride + j] += df * weights[j];
                dpacked[5 * stride + j] += dac * weights[j];
            }
            if (occupancy) {
                double dtrust = -post * (conditional - uniform) / observed;
                double gb = dtrust * ref_closed * ss / ((mb + ss) * (mb + ss)) * scale;
                double gr = dtrust * (1. - gate) * ref_closed * scale;
                if (mb > 0.) {
                    dtotals[i] += gb;
                    dtotals[na + i] += a * gb;
                }
                if (mr > 0.) {
                    dref[i] += gr;
                    dref[na + i] += a * gr;
                }
            }
        }
    }
    return 0;
}
