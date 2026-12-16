#include "deviations_cpp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// Sum of the columns `cols` of a CSC matrix X (n_cells x n_peaks), into `out`
// (length n_cells). Repeated column indices are counted repeatedly, matching
// Armadillo's X.cols(idx) * ones behavior.
void column_sum(const std::int32_t* indptr, const std::int32_t* indices,
                const double* data, int n_cells,
                const std::int32_t* cols, int n_cols,
                std::vector<double>& out) {
    std::fill(out.begin(), out.end(), 0.0);
    for (int k = 0; k < n_cols; ++k) {
        int c = cols[k];
        for (int p = indptr[c]; p < indptr[c + 1]; ++p) {
            out[indices[p]] += data[p];
        }
    }
}

// Sum of expect over the columns `cols` (with repeats).
double expect_sum(const double* expect, const std::int32_t* cols, int n_cols) {
    double s = 0.0;
    for (int k = 0; k < n_cols; ++k) {
        s += expect[cols[k]];
    }
    return s;
}

// Compute deviations for the motifs in [m_start, m_end).
void deviations_range(
    const std::int32_t* x_indptr, const std::int32_t* x_indices,
    const double* x_data, int n_cells, int n_peaks,
    const std::int32_t* bg, int n_iter,
    const std::int32_t* anno_indptr, const std::int32_t* anno_indices,
    int n_motifs, const double* expect, const double* cps,
    int m_start, int m_end,
    double* out_dev, double* out_z) {
    std::vector<double> observed(n_cells);
    std::vector<double> dev_fg(n_cells);
    std::vector<double> dev_bg(n_cells * n_iter);
    std::vector<std::int32_t> cols;      // peak index scratch
    std::vector<std::int32_t> bg_cols;   // background peak scratch
    std::vector<double> exp_bg(n_iter);

    for (int m = m_start; m < m_end; ++m) {
        // Foreground peaks for this motif.
        int a0 = anno_indptr[m], a1 = anno_indptr[m + 1];
        cols.assign(anno_indices + a0, anno_indices + a1);
        int n_fg = (int)cols.size();
        if (n_fg == 0) {
            for (int c = 0; c < n_cells; ++c) {
                out_dev[c * n_motifs + m] = 0.0;
                out_z[c * n_motifs + m] = 0.0;
            }
            continue;
        }
        column_sum(x_indptr, x_indices, x_data, n_cells, cols.data(), n_fg,
                   observed);
        double exp_fg = expect_sum(expect, cols.data(), n_fg);
        for (int c = 0; c < n_cells; ++c) {
            double e = exp_fg * cps[c];
            double dev = e > 0 ? (observed[c] - e) / e : 0.0;
            dev_fg[c] = dev;
        }

        // Background deviations across all iterations.
        for (int j = 0; j < n_iter; ++j) {
            bg_cols.resize(n_fg);
            for (int k = 0; k < n_fg; ++k) {
                bg_cols[k] = bg[(std::int64_t)cols[k] * n_iter + j];
            }
            column_sum(x_indptr, x_indices, x_data, n_cells, bg_cols.data(),
                       n_fg, observed);
            exp_bg[j] = expect_sum(expect, bg_cols.data(), n_fg);
            for (int c = 0; c < n_cells; ++c) {
                double e = exp_bg[j] * cps[c];
                dev_bg[c * n_iter + j] = e > 0 ? (observed[c] - e) / e : 0.0;
            }
        }

        // Background mean / sd per cell, then corrected deviations + z.
        for (int c = 0; c < n_cells; ++c) {
            const double* row = dev_bg.data() + (std::int64_t)c * n_iter;
            double mean = 0.0;
            for (int j = 0; j < n_iter; ++j) mean += row[j];
            mean /= n_iter;
            double var = 0.0;
            for (int j = 0; j < n_iter; ++j) {
                double d = row[j] - mean;
                var += d * d;
            }
            var = n_iter > 1 ? var / (n_iter - 1) : 0.0;
            double sd = std::sqrt(var);
            double dev = dev_fg[c] - mean;
            out_dev[c * n_motifs + m] = dev;
            out_z[c * n_motifs + m] = sd > 0 ? dev / sd : 0.0;
        }
    }
}

}  // namespace

void compute_deviations(
    const std::int32_t* x_indptr, const std::int32_t* x_indices,
    const double* x_data, std::int32_t n_cells, std::int32_t n_peaks,
    const std::int32_t* bg, std::int32_t n_iter,
    const std::int32_t* anno_indptr, const std::int32_t* anno_indices,
    std::int32_t n_motifs, const double* expect, const double* cps,
    std::int32_t n_threads, double* out_dev, double* out_z) {
    if (n_motifs <= 0 || n_cells <= 0) return;
    if (n_threads <= 1) {
        deviations_range(x_indptr, x_indices, x_data, n_cells, n_peaks, bg,
                         n_iter, anno_indptr, anno_indices, n_motifs, expect,
                         cps, 0, n_motifs, out_dev, out_z);
        return;
    }
    std::int32_t nthread = std::min<std::int32_t>(n_threads, n_motifs);
    if (nthread <= 1) {
        deviations_range(x_indptr, x_indices, x_data, n_cells, n_peaks, bg,
                         n_iter, anno_indptr, anno_indices, n_motifs, expect,
                         cps, 0, n_motifs, out_dev, out_z);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nthread);
    std::int32_t chunk = (n_motifs + nthread - 1) / nthread;
    for (std::int32_t t = 0; t < nthread; ++t) {
        std::int32_t ms = t * chunk;
        std::int32_t me = std::min(ms + chunk, n_motifs);
        if (ms >= me) break;
        threads.emplace_back(deviations_range, x_indptr, x_indices, x_data,
                             n_cells, n_peaks, bg, n_iter, anno_indptr,
                             anno_indices, n_motifs, expect, cps, ms, me,
                             out_dev, out_z);
    }
    for (auto& th : threads) th.join();
}
