// Reverse the selected-charge polynomial at all integration nodes together.
// SIMD lanes are independent amplitudes. The output is their weighted sum.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

template <int fixed_nodes>
static int reverse_impl(int channels, int atoms, int node_count, int width, int response_width, int boundary_count,
                        const int64_t *offsets, const double *packed, const double *response, const double *observed,
                        const double *windows, const double *base, const int64_t *index, const double *edge,
                        const double *amplitude, const double *score, const double *total_score, double *gradient,
                        double *timing) {
    const int nodes = fixed_nodes ? fixed_nodes : node_count;
    // Specialize work arrays; all photon grouping and arithmetic stay intact.
    auto buffer = [&]() {
        if constexpr (fixed_nodes)
            return std::array<double, fixed_nodes>{};
        else
            return std::vector<double>(nodes);
    };
    auto total = buffer(), common = buffer(), a = buffer(), b = buffer();
    auto pa = buffer(), pb = buffer(), gm = buffer(), gr = buffer(), gt = buffer();
    auto fh = buffer(), fl = buffer(), dh = buffer(), dl = buffer();
    auto mass = [&](int atom, int k) { return packed[atom] + amplitude[k] * packed[atoms + atom]; };
    auto tail = [&](int atom, int k) { return packed[2 * atoms + atom] + amplitude[k] * packed[3 * atoms + atom]; };
    auto add = [&](int atom) {
        for (int k = 0; k < nodes; ++k) {
            gradient[atom] += gm[k];
            gradient[atoms + atom] += amplitude[k] * gm[k];
            gradient[2 * atoms + atom] += gr[k];
            gradient[3 * atoms + atom] += amplitude[k] * gr[k];
            timing[atom] += gt[k];
        }
    };
    for (int c = 0; c < channels; ++c) {
        int begin = offsets[c], end = offsets[c + 1];
        if (begin == end) continue;
        const double *scores = score + int64_t(c) * width * nodes;
        // No later reverse contribution exists once all lane weights are zero.
        // This is an exact zero check, not a numerical tail cutoff.
        int count_limit = width;
        if (observed[c] <= 0.) {
            while (count_limit > 1) {
                bool live = false;
                for (int k = 0; k < nodes; ++k) live |= scores[(count_limit - 1) * nodes + k] != 0.;
                if (live) break;
                --count_limit;
            }
        }
        for (int k = 0; k < nodes; ++k) {
            total[k] = mass(begin, k) + tail(begin, k);
            if (total[k] <= 0.) return 1;
            common[k] = total_score[int64_t(c) * nodes + k];
        }
        if (observed[c] > 0.) {
            int last = width - 1;
            for (; last > 0; --last) {
                bool live = false;
                for (int k = 0; k < nodes; ++k)
                    live |= scores[last * nodes + k] * response[int64_t(c) * response_width + last] != 0.;
                if (live) break;
            }
            // Since 0 <= a,b <= 1, each timing-polynomial difference is
            // at most one. This coefficient sum bounds all amplitude lanes.
            double score_bound = 0.;
            for (int count = 1; count <= last; ++count)
                for (int k = 0; k < nodes; ++k)
                    score_bound += std::abs(scores[count * nodes + k] * response[int64_t(c) * response_width + count]);
            auto negligible_time = [&](int atom) {
                return base[atoms + atom] == 0. ||
                       std::abs(base[atoms + atom]) * score_bound <= 1e-12 / std::max(atoms, 1);
            };
            for (int atom = begin; atom < end;) {
                double accept = packed[5 * atoms + atom], slope = base[atoms + atom];
                if (accept == 0. && slope == 0.) {
                    ++atom;
                    continue;
                }
                int final = atom;
                if (accept == 1. && negligible_time(atom))
                    while (final + 1 < end && packed[5 * atoms + final + 1] == 1. && negligible_time(final + 1))
                        ++final;
                for (int k = 0; k < nodes; ++k) {
                    a[k] = (tail(atom, k) + mass(atom, k)) / total[k];
                    b[k] = tail(final, k) / total[k];
                    fh[k] = fl[k] = dh[k] = dl[k] = 0.;
                }
                for (int count = last; count > 0; --count) {
                    double response_value = response[int64_t(c) * response_width + count];
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        double s = scores[count * nodes + k] * response_value;
                        fh[k] = fh[k] * a[k] + s;
                        fl[k] = fl[k] * b[k] + s;
                        dh[k] = dh[k] * a[k] + count * s;
                        dl[k] = dl[k] * b[k] + count * s;
                    }
                }
                for (int k = 0; k < nodes; ++k) {
                    gm[k] = accept * dh[k] / total[k];
                    gr[k] = accept * (dh[k] - dl[k]) / total[k];
                    gt[k] = slope * (a[k] * fh[k] - b[k] * fl[k]);
                    common[k] -= accept * (a[k] * dh[k] - b[k] * dl[k]) / total[k];
                }
                if (final == atom)
                    add(atom);
                else
                    for (int k = 0; k < nodes; ++k) {
                        double high = accept * dh[k] / total[k], low = -accept * dl[k] / total[k];
                        gradient[atom] += high;
                        gradient[atoms + atom] += amplitude[k] * high;
                        gradient[2 * atoms + atom] += high;
                        gradient[3 * atoms + atom] += amplitude[k] * high;
                        gradient[2 * atoms + final] += low;
                        gradient[3 * atoms + final] += amplitude[k] * low;
                    }
                atom = final + 1;
            }
        } else {
            for (int atom = begin; atom < end;) {
                int region = index[2 * atoms + atom];
                int following = region ? index[atoms + atom] : atom + 1;
                int last = following - 1;
                for (int k = 0; k < nodes; ++k) {
                    a[k] = (mass(atom, k) + tail(atom, k)) / total[k];
                    b[k] = tail(last, k) / total[k];
                    pa[k] = pb[k] = 1.;
                    gm[k] = gr[k] = gt[k] = 0.;
                }
                for (int count = 1; count < std::min(25, count_limit); ++count) {
                    int boundary = index[atom];
                    double selected = region == 2 ? edge[count] : (region ? 0. : windows[boundary * 24 + count - 1]);
                    double derivative = region ? 0. : windows[(boundary + boundary_count) * 24 + count - 1];
                    double accept = std::max(1. - selected, 0.);
                    double slope = accept > 0. ? -derivative : 0.;
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        double high = count * pa[k] / total[k], low = count * pb[k] / total[k];
                        pa[k] *= a[k];
                        pb[k] *= b[k];
                        double weight = std::max(pa[k] - pb[k], 0.), s = scores[count * nodes + k];
                        gm[k] += s * accept * high;
                        gr[k] -= s * accept * low;
                        gt[k] += s * slope * weight;
                        common[k] -= s * accept * count * weight / total[k];
                    }
                }
                for (int k = 0; k < nodes; ++k) {
                    gradient[atom] += gm[k];
                    gradient[atoms + atom] += amplitude[k] * gm[k];
                    gradient[2 * atoms + atom] += gm[k];
                    gradient[3 * atoms + atom] += amplitude[k] * gm[k];
                    gradient[2 * atoms + last] += gr[k];
                    gradient[3 * atoms + last] += amplitude[k] * gr[k];
                    timing[atom] += gt[k];
                }
                atom = following;
            }
            double score_bound = 0.;
            for (int count = 25; count < count_limit; ++count)
                for (int k = 0; k < nodes; ++k) score_bound += std::abs(scores[count * nodes + k]);
            auto negligible_time = [&](int atom) {
                return base[atoms + atom] == 0. ||
                       std::abs(base[atoms + atom]) * score_bound <= 1e-12 / std::max(atoms, 1);
            };
            for (int atom = begin; atom < end;) {
                double accept = std::max(1. - base[atom], 0.);
                if (accept <= 0.) {
                    ++atom;
                    continue;
                }
                double slope = -base[atoms + atom];
                int final = atom;
                if (accept == 1. && negligible_time(atom))
                    while (final + 1 < end && base[final + 1] == 0. && negligible_time(final + 1)) ++final;
                for (int k = 0; k < nodes; ++k) {
                    a[k] = (mass(atom, k) + tail(atom, k)) / total[k];
                    b[k] = tail(final, k) / total[k];
                    pa[k] = std::pow(a[k], 24);
                    pb[k] = std::pow(b[k], 24);
                    gm[k] = gr[k] = gt[k] = 0.;
                }
                for (int count = 25; count < count_limit; ++count) {
#pragma omp simd
                    for (int k = 0; k < nodes; ++k) {
                        double high = count * pa[k] / total[k], both = count * (pa[k] - pb[k]) / total[k];
                        pa[k] *= a[k];
                        pb[k] *= b[k];
                        double weight = std::max(pa[k] - pb[k], 0.), s = scores[count * nodes + k];
                        gm[k] += s * accept * high;
                        gr[k] += s * accept * (final == atom ? both : both - high);
                        gt[k] += s * slope * weight;
                        common[k] -= s * accept * count * weight / total[k];
                    }
                }
                if (final == atom)
                    add(atom);
                else
                    for (int k = 0; k < nodes; ++k) {
                        gradient[atom] += gm[k];
                        gradient[atoms + atom] += amplitude[k] * gm[k];
                        gradient[2 * atoms + atom] += gm[k];
                        gradient[3 * atoms + atom] += amplitude[k] * gm[k];
                        gradient[2 * atoms + final] += gr[k];
                        gradient[3 * atoms + final] += amplitude[k] * gr[k];
                    }
                atom = final + 1;
            }
        }
        for (int k = 0; k < nodes; ++k) {
            gradient[begin] += common[k];
            gradient[atoms + begin] += amplitude[k] * common[k];
            gradient[2 * atoms + begin] += common[k];
            gradient[3 * atoms + begin] += amplitude[k] * common[k];
        }
    }
    return 0;
}

extern "C" int charge_reverse(int channels, int atoms, int nodes, int width, int response_width, int boundary_count,
                              const int64_t *offsets, const double *packed, const double *response,
                              const double *observed, const double *windows, const double *base, const int64_t *index,
                              const double *edge, const double *amplitude, const double *score,
                              const double *total_score, double *gradient, double *timing) {
    switch (nodes) {
    case 4:
        return reverse_impl<4>(channels, atoms, nodes, width, response_width, boundary_count, offsets, packed, response,
                               observed, windows, base, index, edge, amplitude, score, total_score, gradient, timing);
    default:
        return reverse_impl<0>(channels, atoms, nodes, width, response_width, boundary_count, offsets, packed, response,
                               observed, windows, base, index, edge, amplitude, score, total_score, gradient, timing);
    }
}
