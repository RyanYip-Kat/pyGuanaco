#pragma once

#include <cstdint>

// ChromVAR deviation computation (port of ArchR's deviations_cpp from
// src/chromVAR.cpp).
//
// X       : (n_cells x n_peaks) counts in CSC form.
// bg      : (n_peaks x n_iter) int32 background peak indices, 0-based.
// anno    : (n_peaks x n_motifs) binary motif-match matrix in CSC form.
// expect  : (n_peaks,) per-peak normalized expectation (rowSums / total).
// cps     : (n_cells,) per-cell counts (counts per sample).
//
// For each motif the observed / expected deviations of the foreground peaks
// are compared against the distribution of deviations over the GC-/depth-
// matched background peaks. Outputs are (n_cells x n_motifs) row-major.
void compute_deviations(
    const std::int32_t* x_indptr,   // (n_peaks + 1)
    const std::int32_t* x_indices,  // row indices per column
    const double* x_data,           // values per column
    std::int32_t n_cells,
    std::int32_t n_peaks,
    const std::int32_t* bg,         // (n_peaks * n_iter)
    std::int32_t n_iter,
    const std::int32_t* anno_indptr,   // (n_motifs + 1)
    const std::int32_t* anno_indices,  // row indices per motif column
    std::int32_t n_motifs,
    const double* expect,           // (n_peaks,)
    const double* cps,              // (n_cells,)
    std::int32_t n_threads,
    double* out_dev,                // (n_cells * n_motifs)
    double* out_z                   // (n_cells * n_motifs)
);
