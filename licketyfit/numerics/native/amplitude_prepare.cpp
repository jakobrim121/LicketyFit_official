#include "amplitude_math.hpp"
// Continuous positive time-bin partition, followed by two-node Gauss quadrature.
// Each atom is split between adjacent bins. Moments 0..3 are preserved.
// Fused receiver-major wall transport; unchanged physical source and timing law.
extern "C" int
lf_continuous_wall_prepare(int nb, int na, int np, int nk, int first, int last, int bins, const double *mu,
                           const double *tt, const double *illumination, const double *incident, const double *transfer,
                           const double *offset, const int64_t *active, const int64_t *keep, const double *tail,
#ifdef LF_INITIALIZER_NUMERICS
                           const double *q, const double *obs, const double *isig, double low, double high,
#else
                           const double *q, const double *obs, const double *isig, const double *observed_charge,
                           double low, double high,
#endif
                           double threshold, double t0, const double *lut, int nlut, int64_t *offsets, double *totals,
                           double *packed, int64_t capacity, int64_t *used, int64_t *stats, double *bin_state) {
    struct Atom {
        double t, f, e, pdf, accept, error, identity;
    };
    std::vector<Atom> atoms;
    atoms.reserve(nb + nk + 1);
    std::vector<double> tf(nb + nk + 1 + 1), te(nb + nk + 1 + 1);
    int64_t at = 0;
    bool window = std::isfinite(low) && std::isfinite(high) && high > low;
    stats[0] = stats[1] = stats[2] = 0;
    for (int i = 0; i < na; ++i) {
        offsets[i] = at;
        for (int k = 0; k < 5; ++k) totals[k * na + i] = 0.;
        if (q[i] <= 0 || !std::isfinite(obs[i]) || isig[i] <= 0) continue;
        totals[4 * na + i] = 1.;
        atoms.clear();
#ifdef LF_INITIALIZER_NUMERICS
        double zcut = std::sqrt(std::max(0., -2. * std::log(threshold * std::sqrt(2 * M_PI) / isig[i])));
#else
        // Empty selected channels use their count-dependent gate law below.
        // They have no measured charge/time density to prepare here.
        const bool measured_digit = observed_charge[i] > 0.;
        // A positive digit has a measured-charge timing width. Pool only
        // negligible Gaussian tails in its constant-acceptance region.
        // Empty selected PMTs retain every atom: their gate depends on count.
        double zcut = observed_charge[i] > 0.
                          ? std::sqrt(std::max(0., -2. * std::log(threshold * std::sqrt(2 * M_PI) / isig[i])))
                          : INFINITY;
#endif
        Atom gaps[2] = {{0., 0., 0., 0., 1., 0.}, {0., 0., 0., 0., 1., 0.}};
        double nearest[2] = {1e300, 1e300};
        bool live[2] = {false, false};
        // The IWCD batch path fills acceptance after the atoms are collected.
        auto acceptance = [&](double t) {
#ifdef LF_FAST_TIMING
            return 1.;
#else
#ifdef LF_INITIALIZER_NUMERICS
            return window ? normal_interval((low - t) * isig[i], (high - t) * isig[i]) : 1.;
#else
            return window && measured_digit ? normal_interval((low - t) * isig[i], (high - t) * isig[i]) : 1.;
#endif
#endif
        };
        auto append = [&](double f, double e, double t, double identity) {
            if (!std::isfinite(t)) return;
            if (f <= 0 && e <= 0) {
                // A Gauss node rounded to zero mass still has a mass derivative.
                // Retain its identity; its zero weight leaves the forward measure unchanged.
                if (f == 0. && e == 0. && identity >= nb && identity < nb + 2 * bins) {
                    double z = (obs[i] - t) * isig[i];
                    atoms.push_back(
#ifdef LF_INITIALIZER_NUMERICS
                        {
                            t, 0., 0., exp_lut(z, lut, nlut) * isig[i] / std::sqrt(2 * M_PI),
#else
                        {t, 0., 0., (measured_digit ? exp_lut(z, lut, nlut) * isig[i] / std::sqrt(2 * M_PI) : 0.),
#endif
                                acceptance(t), 0., identity
                        });
                }
                return;
            }
            ++stats[0];
#ifdef LF_INITIALIZER_NUMERICS
#else
            if (!measured_digit) {
                atoms.push_back({t, f, e, 0., 1., 0., identity});
                return;
            }
#endif
            double z = (obs[i] - t) * isig[i], az = std::abs(z);
            bool constant = !window || ((low - t) * isig[i] <= -9. && (high - t) * isig[i] >= 9.);
            if (az >= zcut && constant) {
                int j = t < obs[i] ? 0 : 1;
                gaps[j].f += f;
                gaps[j].e += e;
                gaps[j].t = t;
                nearest[j] = std::min(nearest[j], az);
                live[j] = true;
            } else {
#ifdef LF_INITIALIZER_NUMERICS
                atoms.push_back({
                    t, f, e, exp_lut(z, lut, nlut) * isig[i] / std::sqrt(2 * M_PI),
#else
                atoms.push_back({t, f, e, (measured_digit ? exp_lut(z, lut, nlut) * isig[i] / std::sqrt(2 * M_PI) : 0.),
#endif
                        acceptance(t), 0., identity
                });
            }
        };
        double fixed = 0., electron = 0., fixedbase = 0., electronbase = 0.;
        for (int j = 0; j < nb; ++j) {
            double m = mu[int64_t(j) * na + i], t = tt[int64_t(j) * na + i];
            if (m <= 0 || !std::isfinite(m) || !std::isfinite(t)) continue;
            if (j >= first && j < last) {
                electron += m;
                electronbase += m;
                append(0., m, t, j);
            } else {
                fixed += m;
                fixedbase += m;
                append(m, 0., t, j);
            }
        }
        double masssum = 0., timesum = 0.;
        int receiver = int(active[i]);
        struct WallAtom {
            double m, t;
        };
        std::vector<WallAtom> wall;
        wall.reserve(nk);
        double tmin = INFINITY, tmax = -INFINITY;
        for (int j = 0; j < nk; ++j) {
            int point = int(keep[j]);
            int64_t cell = int64_t(receiver) * np + point;
            double m = illumination[point] * transfer[cell];
            if (m <= 0) continue;
            double t = incident[point] + offset[cell] + t0;
            if (!std::isfinite(m) || !std::isfinite(t)) return 3;
            masssum += m;
            timesum += m * t;
            fixed += m;
            if (bins <= 0)
                append(m, 0., t, nb + point);
            else {
                wall.push_back({m, t});
                tmin = std::min(tmin, t);
                tmax = std::max(tmax, t);
            }
        }
        if (bins > 0 && !wall.empty()) {
            if (tmax - tmin < 1e-12)
                append(masssum, 0., timesum / masssum, nb);
            else {
#ifdef LF_FIXED_PRIMARY_WIDTH
                // Fixed absolute-time spacing: faint atoms do not move live bins.
                const double width = LF_FIXED_PRIMARY_WIDTH;
                tmin = std::floor(tmin / width) * width;
                if (tmax > tmin + (bins - 1) * width + 1e-10)
                    return 9; // Reject undersized support; never clip photons.
#else
                double width = (tmax - tmin) / std::max(1, bins - 1);
#endif
                std::vector<double> moments(4 * bins, 0.);
                auto accumulate = [&](int b, double mass, double t) {
                    if (mass <= 0.) return;
                    double x = t - (tmin + b * width), old = moments[b], sum = old + mass;
                    double delta = x - moments[bins + b], r = mass / sum;
                    double m2 = moments[2 * bins + b];
                    moments[3 * bins + b] += delta * delta * delta * old * r * (1. - 2. * r) - 3. * delta * r * m2;
                    moments[2 * bins + b] += delta * delta * old * r;
                    moments[bins + b] += delta * r;
                    moments[b] = sum;
                };
                for (const auto &w : wall) {
                    if (bins == 1) {
                        accumulate(0, w.m, w.t);
                        continue;
                    }
                    double cell = std::max(0., std::min(double(bins - 1), (w.t - tmin) / width));
                    int b = std::min(bins - 2, int(cell));
                    double fraction = cell - b;
                    // Positive linear partition of unity makes membership continuous.
                    accumulate(b, w.m * (1. - fraction), w.t);
                    accumulate(b + 1, w.m * fraction, w.t);
                }
                for (int b = 0; b < bins; ++b) {
                    double m = moments[b];
                    if (m <= 0.) continue;
                    double mean = moments[bins + b];
                    double variance = std::max(moments[2 * bins + b] / m, 0.), origin = tmin + b * width;
                    auto record = [&](int row, double value) { bin_state[(int64_t(row) * na + i) * bins + b] = value; };
                    record(0, m);
                    record(1, mean);
                    record(2, variance);
                    record(4, 1.);
                    if (variance < 1e-24 * width * width) {
                        append(m, 0., origin + mean, nb + 2 * b);
                        continue;
                    }
                    double third = moments[3 * bins + b] / m;
                    record(3, third);
                    record(4, 2.);
                    double skew = third / variance, gap = std::sqrt(skew * skew + 4 * variance);
                    double lower = skew >= 0 ? -2. * variance / (skew + gap) : .5 * (skew - gap);
                    double upper = skew <= 0 ? 2. * variance / (gap - skew) : .5 * (skew + gap);
                    double left = m * upper / gap, right = m - left;
                    double lt = origin + mean + lower, rt = origin + mean + upper;
                    record(5, left);
                    record(6, right);
                    record(7, lt);
                    record(8, rt);
                    double lowbin = std::max(tmin, tmin + (b - 1) * width),
                           highbin = std::min(tmax, tmin + (b + 1) * width);
                    if (left < 0. || right < 0. || !std::isfinite(lt) || !std::isfinite(rt) || lt < lowbin - 1e-8 ||
                        rt > highbin + 1e-8) {
                        // A numerically degenerate bin retains its literal positive atoms.
                        record(4, 3.);
                        for (const auto &w : wall) {
                            double fraction = bins == 1 ? 1. : std::max(0., 1. - std::abs((w.t - tmin) / width - b));
                            if (fraction > 0.) append(w.m * fraction, 0., w.t, 1.e9 + b * np + (&w - wall.data()));
                        }
                        continue;
                    }
                    append(left, 0., std::max(lowbin, std::min(highbin, lt)), nb + 2 * b);
                    append(right, 0., std::max(lowbin, std::min(highbin, rt)), nb + 2 * b + 1);
                }
            }
        }
        if (tail[i] > 0) {
            double t = masssum > 0 ? timesum / masssum : 0.;
            fixed += tail[i];
            append(tail[i], 0., t, 9.e12);
        }
#ifdef LF_FAST_TIMING
        // Eight independent atoms share vector erf/erfc calls. Same-side
        // intervals use survival probabilities to avoid tail cancellation.
#ifdef LF_INITIALIZER_NUMERICS
        if (window) {
#else
        if (window && measured_digit) {
#endif
            for (size_t first = 0; first < atoms.size(); first += 8) {
                V lo = {}, hi = {};
                int count = std::min(size_t(8), atoms.size() - first);
                for (int lane = 0; lane < count; ++lane) {
                    lo[lane] = (low - atoms[first + lane].t) * isig[i];
                    hi[lane] = (high - atoms[first + lane].t) * isig[i];
                }
                V probability = normal_intervals(lo, hi);
                for (int lane = 0; lane < count; ++lane) atoms[first + lane].accept = probability[lane];
            }
        }
#endif
        for (int j = 0; j < 2; ++j)
            if (live[j]) {
                gaps[j].error = exp_lut(nearest[j], lut, nlut) * isig[i] / std::sqrt(2 * M_PI);
                gaps[j].identity = -1 - j;
                atoms.push_back(gaps[j]);
                ++stats[2];
            }
#ifdef LF_INITIALIZER_NUMERICS
#else
        if (observed_charge[i] <= 0. && window) {
            // An empty selected channel has a clamped count-dependent CDF
            // between these boundaries. Only its total fixed/electron mass
            // matters there; retain the existing tail label for the reverse pass.
            double earliest = INFINITY, latest = -INFINITY;
            int interior = 0;
            for (const auto &atom : atoms) {
                if (atom.f <= 0. && atom.e <= 0.) continue;
                earliest = std::min(earliest, atom.t);
                latest = std::max(latest, atom.t);
                if (low + 7. <= atom.t && atom.t <= high - 7.) ++interior;
            }
            // Preserve the integration-group check: never collapse an
            // original distribution whose span could exceed the 40 ns group.
            if (latest - earliest <= 40. && interior > 1) {
                Atom pool = {0., 0., 0., 0., 1., 0., -2.};
                size_t kept = 0;
                for (const auto atom : atoms) {
                    bool inside = low + 7. <= atom.t && atom.t <= high - 7.;
                    if (inside && (atom.f > 0. || atom.e > 0.)) {
                        pool.f += atom.f;
                        pool.e += atom.e;
                        pool.t = atom.t; // Keep a time inside the original support.
                    } else {
                        atoms[kept++] = atom;
                    }
                }
                atoms.resize(kept);
                atoms.push_back(pool);
                ++stats[2];
            }
        }
#endif
        std::stable_sort(atoms.begin(), atoms.end(), [](const Atom &a, const Atom &b) { return a.t < b.t; });
        int n = int(atoms.size());
        stats[1] += n;
        tf.resize(n + 1);
        te.resize(n + 1);
        tf[n] = te[n] = 0.;
        for (int j = n - 1; j >= 0; --j) {
            tf[j] = tf[j + 1] + atoms[j].f;
            te[j] = te[j + 1] + atoms[j].e;
        }
        // Match the timing distribution's own chronological totals.
        totals[i] = tf[0];
        totals[na + i] = te[0];
        totals[2 * na + i] = fixedbase;
        totals[3 * na + i] = electronbase;
        for (int j = 0; j < n; ++j) {
            if (at >= capacity) return 2;
            packed[at] = atoms[j].f;
            packed[capacity + at] = atoms[j].e;
            packed[2 * capacity + at] = tf[j + 1];
            packed[3 * capacity + at] = te[j + 1];
            packed[4 * capacity + at] = atoms[j].pdf;
            packed[5 * capacity + at] = atoms[j].accept;
            packed[6 * capacity + at] = atoms[j].error;
            packed[7 * capacity + at] = atoms[j].t;
            packed[8 * capacity + at] = atoms[j].identity;
            ++at;
        }
    }
    offsets[na] = at;
    *used = at;
    return 0;
}
