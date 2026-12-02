// Exact positive transport with a source-major matrix; no light is truncated.
#include <cstdint>
extern "C" int lf_sparse_wall_charge(int receivers, int points, int count, const int64_t *selected, const uint8_t *kept,
                                     const double *illumination, const double *transfer, double *charge, double *tail) {
    for (int r = 0; r < receivers; ++r) charge[r] = tail[r] = 0.;
    for (int j = 0; j < count; ++j) {
        int p = int(selected[j]);
        double w = illumination[p];
        const double *row = transfer + int64_t(p) * receivers;
        if (kept[p]) {
            for (int r = 0; r < receivers; ++r) charge[r] += w * row[r];
        } else {
            for (int r = 0; r < receivers; ++r) {
                double q = w * row[r];
                charge[r] += q;
                tail[r] += q;
            }
        }
    }
    return 0;
}
