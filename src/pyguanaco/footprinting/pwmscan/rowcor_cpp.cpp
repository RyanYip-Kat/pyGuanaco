#include "rowcor_cpp.h"

#include <cmath>
#include <thread>
#include <vector>

namespace {

void cor_range(const std::int32_t* idx_x, const std::int32_t* idx_y,
               std::int32_t p0, std::int32_t p1,
               const double* x, std::int32_t ncol,
               const double* y,
               double* out_cor) {
    std::vector<double> sx(ncol), sy(ncol);
    for (std::int32_t i = p0; i < p1; ++i) {
        const double* a = x + (std::int64_t)idx_x[i] * ncol;
        const double* b = y + (std::int64_t)idx_y[i] * ncol;
        double mx = 0.0, my = 0.0;
        int n = 0;
        for (std::int32_t c = 0; c < ncol; ++c) {
            double av = a[c], bv = b[c];
            if (std::isfinite(av) && std::isfinite(bv)) {
                mx += av; my += bv; ++n;
            }
        }
        if (n < 2) { out_cor[i] = 0.0; continue; }
        mx /= n; my /= n;
        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (std::int32_t c = 0; c < ncol; ++c) {
            double av = a[c], bv = b[c];
            if (std::isfinite(av) && std::isfinite(bv)) {
                double dx = av - mx, dy = bv - my;
                sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
            }
        }
        double denom = std::sqrt(sxx * syy);
        out_cor[i] = (denom > 0) ? sxy / denom : 0.0;
    }
}

}  // namespace

void row_cor_impl(
    const std::int32_t* idx_x, const std::int32_t* idx_y, std::int32_t n_pairs,
    const double* x, std::int32_t nrow_x, std::int32_t ncol,
    const double* y, std::int32_t nrow_y,
    double* out_cor, std::int32_t n_threads) {
    (void)nrow_x;
    (void)nrow_y;
    if (n_pairs <= 0) return;
    std::int32_t nthread = std::min<std::int32_t>(std::max(1, n_threads), n_pairs);
    if (nthread <= 1) {
        cor_range(idx_x, idx_y, 0, n_pairs, x, ncol, y, out_cor);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nthread);
    std::int32_t chunk = (n_pairs + nthread - 1) / nthread;
    for (std::int32_t t = 0; t < nthread; ++t) {
        std::int32_t p0 = t * chunk;
        std::int32_t p1 = std::min(p0 + chunk, n_pairs);
        if (p0 >= p1) break;
        threads.emplace_back(cor_range, idx_x, idx_y, p0, p1, x, ncol, y,
                             out_cor);
    }
    for (auto& th : threads) th.join();
}
