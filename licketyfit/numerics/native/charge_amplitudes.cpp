#include <vector>
#include "charge.cpp"

extern "C" int lf_charge_amplitudes(int nv, int np, int cap, const double *amplitudes, const double *raw,
                                    const double *delta, double norm, double floor, const double *response,
                                    const int64_t *ncharge, const double *bounds, double *out) {
    std::vector<double> lam(np), logp(np), score(np);
    std::vector<uint8_t> fallback(np);
    for (int v = 0; v < nv; ++v) {
        if (amplitudes[v] < 0 || !std::isfinite(amplitudes[v])) return -1;
        for (int i = 0; i < np; ++i)
            lam[i] = std::max(std::max(raw[i] + (amplitudes[v] - 1) * delta[i], 0.) * norm, floor);
        int count =
            charge_mixtures(np, cap, lam.data(), response, ncharge, bounds, logp.data(), score.data(), fallback.data());
        if (count) return v + 1;
        double sum = 0.;
        for (int i = 0; i < np; ++i) {
            if (logp[i] <= -1e299 || !std::isfinite(logp[i])) return -2;
            sum -= logp[i];
        }
        out[v] = sum;
    }
    return 0;
}
