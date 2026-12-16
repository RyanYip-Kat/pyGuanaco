#pragma once

#include <cstdint>

// Pearson row correlation (port of ArchR's rowCorCpp).
// Computes cor(X[idxX[i], :], Y[idxY[i], :]) for each pair i.
// X / Y are row-major (nrow × ncol); rows are indexed by idxX / idxY.
void row_cor_impl(
    const std::int32_t* idx_x, const std::int32_t* idx_y, std::int32_t n_pairs,
    const double* x, std::int32_t nrow_x, std::int32_t ncol,
    const double* y, std::int32_t nrow_y,
    double* out_cor, std::int32_t n_threads);
