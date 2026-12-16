# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# distutils: language=c++

"""Cython wrapper around the C++ PWM scanner (see ``scan_cpp.cpp``).

Exposes ``scan(...)`` which performs a fast sliding-window PWM scan of peak
sequences and returns the matching (peak, pwm) index pairs.
"""

import numpy as np
cimport numpy as cnp
from libc.stdint cimport int32_t
from libcpp.vector cimport vector

cnp.import_array()

cdef extern from "scan_cpp.h":
    cdef struct PwmMatch:
        unsigned int peak
        unsigned int pwm

    cdef struct PwmPos:
        unsigned int peak
        unsigned int pwm
        int offset
        signed char strand

    vector[PwmMatch] scan_pwms(
        const signed char* seq,
        const int* seq_len,
        int n_peaks,
        int L,
        const double* pwm,
        const int* pwm_off,
        const int* pwm_w,
        const double* thr,
        int n_pwms,
        int n_threads) except +

    vector[PwmPos] scan_pwms_positions(
        const signed char* seq,
        const int* seq_len,
        int n_peaks,
        int L,
        const double* pwm,
        const int* pwm_off,
        const int* pwm_w,
        const double* thr,
        int n_pwms,
        int n_threads) except +


cdef extern from "kmer_cpp.h":
    void kmer_position_frequency(
        const signed char* codes, int32_t chrom_len,
        const int32_t* starts, const signed char* strands, int32_t n_pos,
        int32_t k, int32_t window, int32_t* out) except +

cdef extern from "rowcor_cpp.h":
    void row_cor_impl(
        const int32_t* idx_x, const int32_t* idx_y, int32_t n_pairs,
        const double* x, int32_t nrow_x, int32_t ncol,
        const double* y, int32_t nrow_y,
        double* out_cor, int32_t n_threads) except +


def scan(
    cnp.ndarray[cnp.int8_t, ndim=2, mode="c"] seq_codes,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] seq_lens,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] pwm_data,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] pwm_offsets,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] pwm_widths,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] thresholds,
    int n_threads=1,
):
    """Run the C++ PWM scan.

    Parameters
    ----------
    seq_codes : (n_peaks, L) int8  — peak sequences, 0/1/2/3 for A/C/G/T, -1 else.
    seq_lens : (n_peaks,) int32     — valid length of each row.
    pwm_data : (n_elems,) float64   — flattened log-odds matrices (4 x w each).
    pwm_offsets : (n_pwms,) int32   — start index of each PWM in pwm_data.
    pwm_widths : (n_pwms,) int32    — width of each PWM.
    thresholds : (n_pwms,) float64  — score threshold per PWM.
    n_threads : int                 — worker threads.

    Returns
    -------
    (rows, cols) : two (n_matches,) int32 arrays of (peak, pwm) index pairs.
    """
    cdef int n_peaks = seq_codes.shape[0]
    cdef int L = seq_codes.shape[1]
    cdef int n_pwms = pwm_widths.shape[0]
    cdef int nt = n_threads

    cdef const signed char* sp = <const signed char*>&seq_codes[0, 0]
    cdef const int* slp = <const int*>&seq_lens[0]
    cdef const double* pp = <const double*>&pwm_data[0]
    cdef const int* pop = <const int*>&pwm_offsets[0]
    cdef const int* pwp = <const int*>&pwm_widths[0]
    cdef const double* tp = <const double*>&thresholds[0]

    cdef vector[PwmMatch] res = scan_pwms(
        sp, slp, n_peaks, L, pp, pop, pwp, tp, n_pwms, nt)

    cdef size_t i, n = res.size()
    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    cdef cnp.int32_t* rp = <cnp.int32_t*>cnp.PyArray_DATA(rows)
    cdef cnp.int32_t* cp = <cnp.int32_t*>cnp.PyArray_DATA(cols)
    for i in range(n):
        rp[i] = res[i].peak
        cp[i] = res[i].pwm
    return rows, cols


def scan_positions(
    cnp.ndarray[cnp.int8_t, ndim=2, mode="c"] seq_codes,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] seq_lens,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] pwm_data,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] pwm_offsets,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] pwm_widths,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] thresholds,
    int n_threads=1,
):
    """Run the C++ PWM scan and report motif positions (both strands).

    Returns ``(rows, cols, offsets, strands)`` where ``offsets`` are motif
    starts relative to each peak start and ``strands`` are 0 ('+') / 1 ('-').
    """
    cdef int n_peaks = seq_codes.shape[0]
    cdef int L = seq_codes.shape[1]
    cdef int n_pwms = pwm_widths.shape[0]
    cdef int nt = n_threads

    cdef const signed char* sp = <const signed char*>&seq_codes[0, 0]
    cdef const int* slp = <const int*>&seq_lens[0]
    cdef const double* pp = <const double*>&pwm_data[0]
    cdef const int* pop = <const int*>&pwm_offsets[0]
    cdef const int* pwp = <const int*>&pwm_widths[0]
    cdef const double* tp = <const double*>&thresholds[0]

    cdef vector[PwmPos] res = scan_pwms_positions(
        sp, slp, n_peaks, L, pp, pop, pwp, tp, n_pwms, nt)

    cdef size_t i, n = res.size()
    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    offs = np.empty(n, dtype=np.int32)
    strands = np.empty(n, dtype=np.int8)
    cdef cnp.int32_t* rp = <cnp.int32_t*>cnp.PyArray_DATA(rows)
    cdef cnp.int32_t* cp = <cnp.int32_t*>cnp.PyArray_DATA(cols)
    cdef cnp.int32_t* op = <cnp.int32_t*>cnp.PyArray_DATA(offs)
    cdef cnp.int8_t* sp2 = <cnp.int8_t*>cnp.PyArray_DATA(strands)
    for i in range(n):
        rp[i] = res[i].peak
        cp[i] = res[i].pwm
        op[i] = res[i].offset
        sp2[i] = res[i].strand
    return rows, cols, offs, strands


def kmer_table(
    cnp.ndarray[cnp.int8_t, ndim=1, mode="c"] codes,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] starts,
    cnp.ndarray[cnp.int8_t, ndim=1, mode="c"] strands,
    int k,
    int window,
):
    """Build a (4^k × window) k-mer position frequency table.

    ``codes`` is a chromosome's int8 nucleotide codes (0-3, -1 for N),
    ``starts`` the window start positions and ``strands`` 0 ('+') / 1 ('-').
    """
    cdef int n_kmers = 1 << (2 * k)  # 4^k
    cdef int chrom_len = codes.shape[0]
    cdef int n_pos = starts.shape[0]
    out = np.zeros(n_kmers * window, dtype=np.int32)
    kmer_position_frequency(
        &codes[0], chrom_len,
        &starts[0], &strands[0], n_pos,
        k, window,
        <int32_t*>cnp.PyArray_DATA(out),
    )
    return out.reshape(n_kmers, window)


def row_cor(
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] idx_x,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] idx_y,
    cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] x,
    cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] y,
    int n_threads=1,
):
    """Pearson correlation of matched rows of X and Y.

    ``idx_x`` / ``idx_y`` are row indices into X / Y (same length n_pairs).
    Returns (n_pairs,) float64 correlations.
    """
    cdef int n_pairs = idx_x.shape[0]
    cdef int ncol = x.shape[1]
    cdef int nrow_x = x.shape[0]
    cdef int nrow_y = y.shape[0]
    out = np.zeros(n_pairs, dtype=np.float64)
    row_cor_impl(
        &idx_x[0], &idx_y[0], n_pairs,
        &x[0, 0], nrow_x, ncol,
        &y[0, 0], nrow_y,
        <double*>cnp.PyArray_DATA(out), n_threads,
    )
    return out
