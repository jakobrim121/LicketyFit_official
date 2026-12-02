// Fixed-scale WCTE readout. A positive digit uses the joint charge/time
// density. An empty channel also permits a digit outside the timestamp gate.
// The response and integration-group assumptions match SelectedLikelihood.
#include "amplitude_math.hpp"

static double upper_tail(double mu, int limit) {
    if (mu <= 0.) return 0.;
    if (mu > limit + 16. * std::sqrt(mu + 1.) + 40.) return 1.;
    double term = std::exp(-mu + limit * std::log(mu) - std::lgamma(limit + 1.));
    double result = 0.;
    int stop = int(std::max(mu, double(limit)) + 16. * std::sqrt(mu + 1.) + 100.);
    for (int n = limit + 1; n <= stop; ++n) {
        term *= mu / n;
        result += term;
        if (n > mu && term <= std::max(result * 1e-16, 1e-320)) break;
    }
    return std::min(result, 1.);
}

extern "C" int lf_selected_fixed(int nv, int na, int cap, int64_t stride, int64_t boundary_count,
                                 const double *amplitudes, const double *posterior, const int64_t *offsets,
                                 const double *packed, const double *response, const int64_t *bounds,
                                 const double *observed, const double *reflected, const double *totals,
                                 const double *windows, const double *window_base, const int64_t *window_index,
                                 const double *window_edge, double scale, double lower, double width, double support,
                                 double known_span, int occupancy, int selection, double *out, double *gradient,
                                 double *time_gradient, double *total_gradient, double *reflection_gradient,
                                 double *maximum_span) {
    const bool reverse = posterior != nullptr;
    if (!(scale > 0.) || !(width > 0.) || cap < 256) return 1;
    if (reverse) {
        std::fill(gradient, gradient + 6 * stride, 0.);
        std::fill(time_gradient, time_gradient + stride, 0.);
        std::fill(total_gradient, total_gradient + 2 * na, 0.);
        std::fill(reflection_gradient, reflection_gradient + 2 * na, 0.);
    }
    std::vector<double> p(257), outside(257), selected(257);
    // Forward scores do not consume atom derivatives. Reserve these arrays
    // only for the reverse pass instead of clearing them at every score.
    const int64_t reverse_size = reverse ? stride : 0;
    std::vector<double> weights(reverse_size), dm(reverse_size), dr(reverse_size), dt(reverse_size);
    auto gate = [&](int field, int64_t j, int n) {
        if (n == 0) return window_base[(field >= 2 ? stride : 0) + j];
        return windows[((field >= 2 ? boundary_count : 0) + window_index[j]) * 24 + n - 1];
    };
    auto region = [&](int64_t j) { return int(window_index[2 * stride + j]); };
    auto acceptance = [&](int64_t j, int n, int field) {
        if (n > 24) return gate(field, j, 0);
        int where = region(j);
        if (where == 2) return field == 0 ? window_edge[n] : 0.;
        if (where == 1 || where == 3) return 0.;
        return gate(field, j, n);
    };
    *maximum_span = known_span >= 0. ? known_span : 0.;
    for (int v = 0; v < nv; ++v) {
        const double amplitude = amplitudes[v];
        const double post = reverse ? posterior[v] : 0.;
        if (amplitude < 0. || !std::isfinite(amplitude) || post < 0.) return 2;
        out[v] = 0.;
        for (int c = 0; c < na; ++c) {
            int64_t begin = offsets[c], end = offsets[c + 1];
            if (begin == end) continue;
            const double total = packed[begin] + amplitude * packed[stride + begin] + packed[2 * stride + begin] +
                                 amplitude * packed[3 * stride + begin];
            if (!(total > 0.) || !std::isfinite(total)) return 3;
            const double mu = scale * total;
            int limit =
                std::min(256, std::max({24, int(bounds[c]), int(std::ceil(2 * mu + 12 * std::sqrt(2 * mu + 1) + 12))}));
            if (known_span < 0.) {
                double first = INFINITY, last = -INFINITY;
                for (int64_t j = begin; j < end; ++j) {
                    double mass = packed[j] + amplitude * packed[stride + j];
                    if (mass > 1e-12 * total) {
                        first = std::min(first, packed[7 * stride + j]);
                        last = std::max(last, packed[7 * stride + j]);
                    }
                }
                *maximum_span = std::max(*maximum_span, last - first);
            }
            if ((selection == 1 && observed[c] > 0.) || (selection == 2 && observed[c] <= 0.)) continue;
            const bool positive = observed[c] > 0.;
            if (!positive && mu > 0. && mu < 700.) {
                // P(empty) >= exp(-mu). Bound the omitted Poisson series
                // relative to that positive lower bound, even for dark PMTs.
                int n = std::max(1, int(std::ceil(mu)));
                double term = std::exp(n * std::log(mu) - std::lgamma(n + 1.));
                for (; n < limit; ++n) {
                    double next = term * mu / (n + 1.);
                    double bound = next / (1. - mu / (n + 2.));
                    if (bound < 1e-17) {
                        limit = n;
                        break;
                    }
                    term = next;
                }
            }
            double poisson = std::exp(-mu), charge_probability = 0.;
            for (int n = 0; n <= limit; ++n) {
                if (n) poisson *= mu / n;
                p[n] = positive ? poisson * response[int64_t(c) * (cap + 1) + n] : poisson;
                charge_probability += p[n];
            }
            double probability, common = 0.;
            if (positive) {
                if (!(charge_probability > 0.)) {
                    out[v] -= std::log(1e-300);
                    continue;
                }
                for (int n = 0; n <= limit; ++n) p[n] /= charge_probability;
                const int full_limit = limit;
                double dropped = 0.;
                while (limit > 1 && dropped + p[limit] < 1e-20) {
                    dropped += p[limit];
                    --limit;
                }
                double density = 0., acceptance = 0.;
                double largest_factor = 0.;
                const double direct = totals[2 * na + c] + amplitude * totals[3 * na + c];
                const double reflection = reflected[c] + amplitude * reflected[na + c];
                double complement =
                    occupancy ? support / (scale * direct + support) * std::exp(-scale * reflection) : 0.;
                const double trust = 1. - complement;
                double mixture = 0.;
                for (int pass = 0; pass < 2; ++pass) {
                    density = acceptance = 0.;
                    // Eight independent atoms share each positive PGF recurrence.
                    for (int64_t j = begin; j < end; j += 8) {
                        int count = int(std::min<int64_t>(8, end - j));
                        V mass = {}, low = {};
                        for (int lane = 0; lane < count; ++lane) {
                            int64_t k = j + lane;
                            mass[lane] = (packed[k] + amplitude * packed[stride + k]) / total;
                            low[lane] = (packed[2 * stride + k] + amplitude * packed[3 * stride + k]) / total;
                        }
                        V high = low + mass, value = broadcast(p[limit]), difference = {};
                        for (int n = limit - 1; n >= 0; --n) {
                            difference = high * difference + value;
                            value = low * value + broadcast(p[n]);
                        }
                        V w = mass * difference, prime = broadcast(limit * p[limit]), divided_prime = {};
                        if (reverse) {
                            for (int n = limit - 2; n >= 0; --n) {
                                divided_prime = high * divided_prime + prime;
                                prime = low * prime + broadcast((n + 1) * p[n + 1]);
                            }
                        }
                        V gm = {}, gr = {};
                        if (reverse) {
                            gm = (prime + mass * divided_prime) / total;
                            gr = mass * divided_prime / total;
                        }
                        for (int lane = 0; lane < count; ++lane) {
                            int64_t k = j + lane;
                            double weight = std::max(w[lane], 0.);
                            if (reverse) {
                                weights[k] = weight;
                                dm[k] = gm[lane];
                                dr[k] = gr[lane];
                            }
                            density += weight * packed[4 * stride + k];
                            acceptance += weight * packed[5 * stride + k];
                            largest_factor = std::max(largest_factor, trust * packed[4 * stride + k] +
                                                                          complement * packed[5 * stride + k] / width);
                        }
                    }
                    mixture = trust * density + complement * acceptance / width;
                    // A count-tail probability bounds its contribution to any
                    // first-photon density by the largest atom density.
                    if (pass == 0 && limit < full_limit && dropped * largest_factor > 1e-13 * mixture) {
                        limit = full_limit;
                        continue;
                    }
                    break;
                }
                probability = charge_probability * mixture;
                if (reverse && probability > 1e-300) {
                    common = scale;
                    double df = -trust / mixture, da = -complement / (width * mixture);
                    for (int64_t j = begin; j < end; ++j) {
                        double coefficient = df * packed[4 * stride + j] + da * packed[5 * stride + j];
                        double mass_score = common + coefficient * dm[j];
                        gradient[j] += post * mass_score;
                        gradient[stride + j] += post * amplitude * mass_score;
                        gradient[2 * stride + j] += post * coefficient * dr[j];
                        gradient[3 * stride + j] += post * amplitude * coefficient * dr[j];
                        time_gradient[j] += post * weights[j] * (df * gate(1, j, 0) + da * gate(3, j, 0));
                    }
                    double dtrust = -(density - acceptance / width) / mixture;
                    double gb = post * dtrust * complement / (scale * direct + support) * scale;
                    double gr = post * dtrust * complement * scale;
                    total_gradient[c] += gb;
                    total_gradient[na + c] += amplitude * gb;
                    reflection_gradient[c] += gr;
                    reflection_gradient[na + c] += amplitude * gr;
                }
            } else {
                std::fill(outside.begin(), outside.end(), 0.);
                std::fill(selected.begin(), selected.end(), 0.);
                for (int64_t j = begin; j < end;) {
                    // Interior sources have identical count-dependent gate
                    // probabilities. Their chronological powers telescope
                    // exactly, so integrate a whole contiguous block once.
                    int64_t next = j + 1;
                    int where = region(j);
                    if (limit <= 24 && where != 0) next = window_index[stride + j];
                    double tail = packed[2 * stride + next - 1] + amplitude * packed[3 * stride + next - 1];
                    double mass = packed[j] + amplitude * packed[stride + j];
                    if (next > j + 1) mass += packed[2 * stride + j] + amplitude * packed[3 * stride + j] - tail;
                    if (mass <= 0. && !reverse) {
                        j = next;
                        continue;
                    }
                    double a = (tail + mass) / total, b = tail / total, pa = 1., pb = 1.;
                    double gm = 0., gr = 0., gt = 0.;
                    for (int n = 1; n <= limit; ++n) {
                        double dmass = n * pa / total, dtail = n * (pa - pb) / total;
                        pa *= a;
                        pb *= b;
                        double w = std::max(pa - pb, 0.);
                        double accept = acceptance(j, n, 0);
                        selected[n] += w * accept;
                        outside[n] += w * std::max(1. - accept, 0.);
                        if (reverse) {
                            gm += p[n] * dmass * accept;
                            gr += p[n] * dtail * accept;
                            gt += p[n] * w * acceptance(j, n, 2);
                        }
                    }
                    if (reverse) {
                        for (int64_t k = j; k < next; ++k) {
                            dm[k] = gm;
                            dr[k] = 0.;
                            dt[k] = 0.;
                        }
                        dr[next - 1] = gr;
                        dt[j] = gt;
                    }
                    j = next;
                }
                probability = p[0] + upper_tail(mu, limit);
                double selected_probability = 0.;
                for (int n = 1; n <= limit; ++n) {
                    probability += p[n] * outside[n];
                    selected_probability += p[n] * selected[n];
                }
                if (reverse && probability > 1e-300) {
                    common = -scale * selected_probability;
                    double factor = post / probability;
                    for (int64_t j = begin; j < end; ++j) {
                        gradient[j] += factor * (dm[j] + common);
                        gradient[stride + j] += factor * amplitude * (dm[j] + common);
                        gradient[2 * stride + j] += factor * dr[j];
                        gradient[3 * stride + j] += factor * amplitude * dr[j];
                        time_gradient[j] += factor * dt[j];
                    }
                }
            }
            out[v] -= std::log(std::max(probability, 1e-300));
        }
    }
    return 0;
}

static double polynomial_value(const double *coefficients, int degree, double x) {
    double value = coefficients[degree];
    for (int k = degree - 1; k >= 0; --k) value = value * x + coefficients[k];
    return value;
}

// Reuse the common positive first-arrival polynomials. The selected law
// keeps their joint density; it does not divide by timestamp acceptance.
extern "C" int lf_selected_positive_polynomial(int nv, int na, int degree, const double *amplitudes,
                                               const double *observed, const int64_t *full_degree,
                                               const int64_t *electron_degree, const double *charge,
                                               const double *timed, const double *maximum_pdf, const double *totals,
                                               const double *reflected, double scale, double width, double support,
                                               double max_amplitude, int occupancy, double *out, int64_t *fallback) {
    int size = degree + 1;
    for (int v = 0; v < nv; ++v) {
        double a = amplitudes[v];
        out[v] = 0.;
        fallback[v] = 0;
        for (int c = 0; c < na; ++c) {
            if (observed[c] <= 0.) continue;
            int full = full_degree[c], kept = electron_degree[c];
            if (full < 0 || kept < 0 || a < 0. || a > max_amplitude) {
                fallback[v] = 1;
                continue;
            }
            const double *q = charge + int64_t(c) * size;
            const double *t = timed + int64_t(c) * 3 * size;
            double density = polynomial_value(t, kept, a);
            double acceptance = polynomial_value(t + size, kept, a);
            double mu = scale * (totals[c] + a * totals[na + c]);
            double direct = scale * (totals[2 * na + c] + a * totals[3 * na + c]);
            double reflected_mu = scale * (reflected[c] + a * reflected[na + c]);
            double complement = occupancy ? support / (direct + support) * std::exp(-reflected_mu) : 0.;
            double mixture = (1. - complement) * density + complement * acceptance / width;
            double qfull = polynomial_value(q, full, a), qkept = polynomial_value(q, kept, a);
            double omitted = std::max(qfull - qkept, 0.) + 1e-14 * qfull;
            double bound = omitted * std::max(maximum_pdf[c], 1. / width);
            if (!(mixture > 0.) || !std::isfinite(mixture) || bound > 1e-9 * mixture) {
                fallback[v] = 1;
                continue;
            }
            out[v] += std::min(mu - std::log(mixture), -std::log(1e-300));
        }
    }
    return 0;
}
