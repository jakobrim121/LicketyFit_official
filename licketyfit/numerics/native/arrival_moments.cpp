#include "amplitude_math.hpp"
// Moments of the first non-reflected photon conditional on measured charge.
// Reflected photons are an un-timed pool for this navigation approximation.
// The full optical likelihood, including reflected times, is never replaced.
extern "C" int lf_first_arrival_metric(int nb, int na, int cap, const double *mu, const double *times,
                                       const double *total, const double *response, const int64_t *charge,
                                       const double *invsigma, double scale, double low, double high, double *means,
                                       double *variances, double *probabilities) {
    struct Atom {
        double mass, time;
    };
    std::vector<Atom> atoms;
    atoms.reserve(nb);
    std::vector<double> suffix(nb + 1), p;
    bool window = std::isfinite(low) && std::isfinite(high) && high > low;
    for (int i = 0; i < na; ++i) {
        means[i] = probabilities[i] = 0.;
        double sigma = invsigma[i] > 0 ? 1. / invsigma[i] : 1.;
        variances[i] = sigma * sigma;
        double all = total[i];
        if (!(all > 0) || !std::isfinite(all)) continue;
        atoms.clear();
        double direct = 0.;
        for (int j = 0; j < nb; ++j) {
            int64_t k = int64_t(j) * na + i;
            double m = mu[k], t = times[k];
            if (m > 0 && std::isfinite(m) && std::isfinite(t)) {
                atoms.push_back({m, t});
                direct += m;
            }
        }
        if (direct > all + 1e-8 * std::max(1., all)) return 2;
        if (atoms.empty()) continue;
        std::stable_sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) { return a.time < b.time; });
        int n = int(atoms.size());
        suffix[n] = std::max(all - direct, 0.);
        for (int j = n - 1; j >= 0; --j) suffix[j] = suffix[j + 1] + atoms[j].mass;
        count_posterior(std::max(scale * all, 1e-300), response + int64_t(i) * (cap + 1), cap, int(charge[i]), p);
        double mass = 0., first = 0., second = 0.;
        // Center moments to avoid cancellation from the absolute track time.
        double origin = atoms[0].time;
        for (int j = 0; j < n; ++j) {
            double delta = atoms[j].mass / all, lo = suffix[j + 1] / all, hi = lo + delta;
            double val = p.back(), difference = 0.;
            for (int k = int(p.size()) - 2; k >= 0; --k) {
                difference = hi * difference + val;
                val = lo * val + p[k];
            }
            double w = delta * difference;
            if (!(w > 0)) continue;
            double t = atoms[j].time - origin, a = (low - atoms[j].time) / sigma, b = (high - atoms[j].time) / sigma;
            double accept = 1., pdfa = 0., pdfb = 0.;
            if (window && !(a <= -9. && b >= 9.)) {
                accept = normal_interval(a, b);
                pdfa = std::exp(-.5 * a * a) / std::sqrt(2 * M_PI);
                pdfb = std::exp(-.5 * b * b) / std::sqrt(2 * M_PI);
            }
            double shift = sigma * (pdfa - pdfb);
            mass += w * accept;
            first += w * (t * accept + shift);
            double edge = window ? a * pdfa - b * pdfb : 0.;
            second += w * ((t * t + sigma * sigma) * accept + 2 * t * shift + sigma * sigma * edge);
        }
        if (mass > 1e-14) {
            double mean = first / mass, var = second / mass - mean * mean;
            if (var < -1e-7 || !std::isfinite(var) || mass > 1. + 1e-10) return 3;
            means[i] = origin + mean;
            variances[i] = std::max(var, 1e-6);
            probabilities[i] = std::min(mass, 1.);
        }
    }
    return 0;
}

extern "C" int lf_navigation_response(int nb, int na, int cap, int nc, const double *mu, const double *times,
                                      const double *total, const double *response, const int64_t *charge,
                                      const double *invsigma, double scale, double low, double high, const double *dmu,
                                      const double *dtime, const double *dtotal, double *means, double *jac) {
    struct Atom {
        double mass, time;
        int row;
    };
    std::vector<Atom> atoms;
    atoms.reserve(nb);
    std::vector<double> suffix(nb + 1), p, prime, weight(nb), mass_score(nb), tail_score(nb), accept(nb), shift(nb),
        edge(nb), pdf_difference(nb);
    bool window = std::isfinite(low) && std::isfinite(high) && high > low;
    std::fill(jac, jac + int64_t(na) * nc, 0.);
    for (int i = 0; i < na; ++i) {
        means[i] = 0.;
        double all = total[i];
        if (!(all > 0.) || !std::isfinite(all)) continue;
        double sigma = invsigma[i] > 0. ? 1. / invsigma[i] : 1., direct = 0.;
        atoms.clear();
        for (int j = 0; j < nb; ++j) {
            int64_t k = int64_t(j) * na + i;
            double m = mu[k], t = times[k];
            if (m > 0. && std::isfinite(m) && std::isfinite(t)) {
                atoms.push_back({m, t, j});
                direct += m;
            }
        }
        if (direct > all + 1e-8 * std::max(1., all)) return 2;
        if (atoms.empty()) continue;
        std::stable_sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) { return a.time < b.time; });
        int n = int(atoms.size());
        bool pool_live = all > direct;
        suffix[n] = std::max(all - direct, 0.);
        for (int j = n - 1; j >= 0; --j) suffix[j] = suffix[j + 1] + atoms[j].mass;
        count_posterior(std::max(scale * all, 1e-300), response + int64_t(i) * (cap + 1), cap, int(charge[i]), p);
        if (p.size() < 2) return 3;
        prime.resize(p.size() - 1);
        for (int k = 0; k < int(prime.size()); ++k) prime[k] = (k + 1) * p[k + 1];
        double mass = 0., first = 0., origin = atoms[0].time;
        for (int j = 0; j < n; ++j) {
            double delta = atoms[j].mass / all, lo = suffix[j + 1] / all, hi = lo + delta;
            double val = p.back(), difference = 0.;
            for (int k = int(p.size()) - 2; k >= 0; --k) {
                difference = hi * difference + val;
                val = lo * val + p[k];
            }
            weight[j] = delta * difference;
            double pv = prime.back(), pd = 0.;
            for (int k = int(prime.size()) - 2; k >= 0; --k) {
                pd = hi * pd + pv;
                pv = lo * pv + prime[k];
            }
            mass_score[j] = (pv + delta * pd) / all;
            tail_score[j] = delta * pd / all;
            double t = atoms[j].time - origin, a = (low - atoms[j].time) / sigma, b = (high - atoms[j].time) / sigma;
            double ac = 1., pa = 0., pb = 0.;
            if (window && !(a <= -9. && b >= 9.)) {
                ac = normal_interval(a, b);
                pa = std::exp(-.5 * a * a) / std::sqrt(2 * M_PI);
                pb = std::exp(-.5 * b * b) / std::sqrt(2 * M_PI);
            }
            accept[j] = ac;
            shift[j] = sigma * (pa - pb);
            edge[j] = window ? a * pa - b * pb : 0.;
            pdf_difference[j] = (pa - pb) / sigma;
            if (weight[j] > 0.) {
                mass += weight[j] * ac;
                first += weight[j] * (t * ac + shift[j]);
            }
        }
        if (mass <= 1e-14) continue;
        double mean = first / mass;
        means[i] = origin + mean;
        double pool_score = 0.;
        for (int j = 0; j < n; ++j) {
            double time = atoms[j].time - origin;
            double dw = ((time - mean) * accept[j] + shift[j]) / mass;
            mass_score[j] *= dw;
            tail_score[j] *= dw;
            pool_score += tail_score[j];
        }
        if (pool_live)
            for (int k = 0; k < nc; ++k) jac[int64_t(i) * nc + k] = pool_score * dtotal[int64_t(i) * nc + k];
        double prefix = 0.;
        for (int j = 0; j < n; ++j) {
            double gm = mass_score[j] + prefix - (pool_live ? pool_score : 0.);
            prefix += tail_score[j];
            double gt = weight[j] * (accept[j] + edge[j] + (atoms[j].time - origin - mean) * pdf_difference[j]) / mass;
            int64_t base = (int64_t(atoms[j].row) * na + i) * nc;
            for (int k = 0; k < nc; ++k) jac[int64_t(i) * nc + k] += gm * dmu[base + k] + gt * dtime[base + k];
        }
    }
    return 0;
}

// Prepared coefficients depend only on this optical basis and amplitude.
extern "C" int lf_navigation_prepare(int nb, int na, int cap, const double *mu, const double *times,
                                     const double *total, const double *response, const int64_t *charge,
                                     const double *invsigma, double scale, double low, double high, double *means,
                                     double *gmu, double *gtime, double *gtotal, int64_t *order) {
    struct Atom {
        double mass, time;
        int row;
    };
    std::vector<Atom> atoms;
    atoms.reserve(nb);
    std::vector<double> suffix(nb + 1), p, prime, weight(nb), mass_score(nb), tail_score(nb), accept(nb), shift(nb),
        edge(nb), pdf_difference(nb);
    bool window = std::isfinite(low) && std::isfinite(high) && high > low;
    std::fill(gmu, gmu + int64_t(na) * nb, 0.);
    std::fill(gtime, gtime + int64_t(na) * nb, 0.);
    std::fill(gtotal, gtotal + na, 0.);
    std::fill(order, order + int64_t(na) * nb, int64_t(-1));
    for (int i = 0; i < na; ++i) {
        means[i] = 0.;
        double all = total[i];
        if (!(all > 0.) || !std::isfinite(all)) continue;
        double sigma = invsigma[i] > 0. ? 1. / invsigma[i] : 1., direct = 0.;
        atoms.clear();
        for (int j = 0; j < nb; ++j) {
            int64_t k = int64_t(j) * na + i;
            double m = mu[k], t = times[k];
            if (m > 0. && std::isfinite(m) && std::isfinite(t)) {
                atoms.push_back({m, t, j});
                direct += m;
            }
        }
        if (direct > all + 1e-8 * std::max(1., all)) return 2;
        if (atoms.empty()) continue;
        std::stable_sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) { return a.time < b.time; });
        int n = int(atoms.size());
        bool pool_live = all > direct;
        suffix[n] = std::max(all - direct, 0.);
        for (int j = n - 1; j >= 0; --j) suffix[j] = suffix[j + 1] + atoms[j].mass;
        count_posterior(std::max(scale * all, 1e-300), response + int64_t(i) * (cap + 1), cap, int(charge[i]), p);
        if (p.size() < 2) return 3;
        prime.resize(p.size() - 1);
        for (int k = 0; k < int(prime.size()); ++k) prime[k] = (k + 1) * p[k + 1];
        double mass = 0., first = 0., origin = atoms[0].time;
        for (int j = 0; j < n; ++j) {
            double delta = atoms[j].mass / all, lo = suffix[j + 1] / all, hi = lo + delta;
            double val = p.back(), difference = 0.;
            for (int k = int(p.size()) - 2; k >= 0; --k) {
                difference = hi * difference + val;
                val = lo * val + p[k];
            }
            weight[j] = delta * difference;
            double pv = prime.back(), pd = 0.;
            for (int k = int(prime.size()) - 2; k >= 0; --k) {
                pd = hi * pd + pv;
                pv = lo * pv + prime[k];
            }
            mass_score[j] = (pv + delta * pd) / all;
            tail_score[j] = delta * pd / all;
            double t = atoms[j].time - origin, a = (low - atoms[j].time) / sigma, b = (high - atoms[j].time) / sigma;
            double ac = 1., pa = 0., pb = 0.;
            if (window && !(a <= -9. && b >= 9.)) {
                ac = normal_interval(a, b);
                pa = std::exp(-.5 * a * a) / std::sqrt(2 * M_PI);
                pb = std::exp(-.5 * b * b) / std::sqrt(2 * M_PI);
            }
            accept[j] = ac;
            shift[j] = sigma * (pa - pb);
            edge[j] = window ? a * pa - b * pb : 0.;
            pdf_difference[j] = (pa - pb) / sigma;
            if (weight[j] > 0.) {
                mass += weight[j] * ac;
                first += weight[j] * (t * ac + shift[j]);
            }
        }
        if (mass <= 1e-14) continue;
        double mean = first / mass;
        means[i] = origin + mean;
        double pool_score = 0.;
        for (int j = 0; j < n; ++j) {
            double time = atoms[j].time - origin;
            double dw = ((time - mean) * accept[j] + shift[j]) / mass;
            mass_score[j] *= dw;
            tail_score[j] *= dw;
            pool_score += tail_score[j];
        }
        if (pool_live) gtotal[i] = pool_score;
        double prefix = 0.;
        for (int j = 0; j < n; ++j) {
            double gm = mass_score[j] + prefix - (pool_live ? pool_score : 0.);
            prefix += tail_score[j];
            double gt = weight[j] * (accept[j] + edge[j] + (atoms[j].time - origin - mean) * pdf_difference[j]) / mass;
            int64_t index = int64_t(atoms[j].row) * na + i;
            gmu[index] = gm;
            gtime[index] = gt;
            order[int64_t(j) * na + i] = atoms[j].row;
        }
    }
    return 0;
}

// Reuse the exact navigation adjoint for source, bend and clock directions.
// Accumulate in the original stable time order to preserve numerical behavior.
extern "C" int lf_navigation_contract(int nb, int na, int nc, const int64_t *order, const double *gmu,
                                      const double *gtime, const double *gtotal, const double *dmu, const double *dtime,
                                      const double *dtotal, const int64_t *row_map, double *jac) {
    for (int i = 0; i < na; ++i) {
        for (int k = 0; k < nc; ++k) jac[int64_t(i) * nc + k] = gtotal[i] * dtotal[int64_t(i) * nc + k];
        for (int j = 0; j < nb; ++j) {
            int64_t row = order[int64_t(j) * na + i];
            if (row < 0) break;
            int64_t derivative_row = row_map ? row_map[row] : row;
            if (derivative_row < 0) continue; // An omitted row has exactly zero mass and time derivatives.
            int64_t index = row * na + i, base = (derivative_row * na + i) * nc;
            double gm = gmu[index], gt = gtime[index];
            for (int k = 0; k < nc; ++k) jac[int64_t(i) * nc + k] += gm * dmu[base + k] + gt * dtime[base + k];
        }
    }
    return 0;
}
