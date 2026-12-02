// Share one recoil/Legendre recurrence across one or three source measures.
// Each output keeps its transfer summation order; no angular degree is dropped.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>
using Lanes = double __attribute__((vector_size(64)));
using Indices = int __attribute__((vector_size(32)));

template <int Fields>
int collision_integral(int stations, int transfers, int levels, int energies, const double *kinetic,
                       const double *transfer, const double *rate, const double *energy, const double *const *marks,
                       const int *degrees, double *const *outputs) {
    if (stations < 0 || transfers < 1 || levels < 1 || energies < 2) return 1;
    const double mu = 105.6583755, el = .51099895;
    const Lanes one = _mm512_set1_pd(1.);
    std::vector<Lanes> fraction(transfers), recoil(transfers), weight(transfers), previous(transfers),
        current(transfers);
    std::vector<Indices> index(transfers);
    std::vector<int> common(transfers);
    for (int first = 0; first < stations; first += 8) {
        int count = std::min(8, stations - first);
        for (int j = 0; j < transfers; ++j) {
            for (int lane = 0; lane < 8; ++lane) {
                int i = first + std::min(lane, count - 1);
                double k = kinetic[i], t = transfer[int64_t(i) * transfers + j];
                if (t < energy[0] || t > energy[energies - 1]) return 2;
                int lo = std::min(int(std::upper_bound(energy, energy + energies, t) - energy) - 1, energies - 2);
                double f = (t - energy[lo]) / (energy[lo + 1] - energy[lo]);
                double c = t * (k + mu + el) / std::sqrt(k * (k + 2 * mu) * t * (t + 2 * el));
                if (c < -1. - 1e-12 || c > 1. + 1e-12) return 3;
                index[j][lane] = lo;
                fraction[j][lane] = f;
                recoil[j][lane] = std::min(1., std::max(-1., c));
                weight[j][lane] = rate[int64_t(i) * transfers + j];
            }
            int same = index[j][0];
            for (int lane = 1; lane < 8; ++lane)
                if (index[j][lane] != same) same = -1;
            common[j] = same;
            previous[j] = one;
            current[j] = recoil[j];
        }
        for (int l = 0; l < levels; ++l) {
            const double a = l > 1 ? double(2 * l - 1) / l : 0., b = l > 1 ? double(l - 1) / l : 0.;
            Lanes totals[Fields] = {};
            for (int j = 0; j < transfers; ++j) {
                if (l > 1) {
                    Lanes p = a * recoil[j] * current[j] - b * previous[j];
                    previous[j] = current[j];
                    current[j] = p;
                }
                const Lanes polynomial = l == 0 ? one : current[j];
                const Lanes weighted = weight[j] * polynomial;
                for (int field = 0; field < Fields; ++field) {
                    if (l >= degrees[field]) continue;
                    const double *row = marks[field] + int64_t(l) * energies;
                    Lanes lower, upper;
                    if (common[j] >= 0) {
                        lower = _mm512_set1_pd(row[common[j]]);
                        upper = _mm512_set1_pd(row[common[j] + 1]);
                    } else {
                        lower = _mm512_i32gather_pd((__m256i)index[j], row, 8);
                        upper = _mm512_i32gather_pd((__m256i)(index[j] + 1), row, 8);
                    }
                    const Lanes mark = (one - fraction[j]) * lower + fraction[j] * upper;
                    totals[field] += weighted * mark;
                }
            }
            for (int field = 0; field < Fields; ++field)
                if (l < degrees[field])
                    for (int lane = 0; lane < count; ++lane)
                        outputs[field][int64_t(first + lane) * degrees[field] + l] = totals[field][lane];
        }
    }
    return 0;
}

// Separate C entry points keep the Python interfaces small and fully typed.
extern "C" int lf_collision_moments(int stations, int transfers, int levels, int energies, const double *kinetic,
                                    const double *transfer, const double *rate, const double *energy,
                                    const double *scalar, double *output) {
    const double *marks[] = {scalar};
    double *outputs[] = {output};
    return collision_integral<1>(stations, transfers, levels, energies, kinetic, transfer, rate, energy, marks, &levels,
                                 outputs);
}

extern "C" int lf_collision_moments_joint(int stations, int transfers, int levels, int low_levels, int energies,
                                          const double *kinetic, const double *transfer, const double *rate,
                                          const double *energy, const double *scalar, const double *qe,
                                          const double *low_scalar, double *output, double *qe_output,
                                          double *low_output) {
    if (low_levels < 1 || low_levels > levels) return 1;
    const double *marks[] = {scalar, qe, low_scalar};
    const int degrees[] = {levels, levels, low_levels};
    double *outputs[] = {output, qe_output, low_output};
    return collision_integral<3>(stations, transfers, levels, energies, kinetic, transfer, rate, energy, marks, degrees,
                                 outputs);
}
