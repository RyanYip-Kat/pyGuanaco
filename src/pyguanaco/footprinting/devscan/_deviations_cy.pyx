# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# distutils: language=c++

"""Cython wrapper around the C++ chromVAR deviations core."""

import numpy as np
cimport numpy as cnp
from libc.stdint cimport int32_t
from libcpp.vector cimport vector

cnp.import_array()

cdef extern from "deviations_cpp.h":
    void compute_deviations(
        const int32_t* x_indptr, const int32_t* x_indices, const double* x_data,
        int32_t n_cells, int32_t n_peaks,
        const int32_t* bg, int32_t n_iter,
        const int32_t* anno_indptr, const int32_t* anno_indices, int32_t n_motifs,
        const double* expect, const double* cps, int32_t n_threads,
        double* out_dev, double* out_z)


def compute(
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] x_indptr,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] x_indices,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] x_data,
    int n_cells,
    cnp.ndarray[cnp.int32_t, ndim=2, mode="c"] bg,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] anno_indptr,
    cnp.ndarray[cnp.int32_t, ndim=1, mode="c"] anno_indices,
    int n_motifs,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] expect,
    cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] cps,
    int n_threads,
):
    """Run the C++ chromVAR deviations computation.

    X is supplied as CSC (n_cells x n_peaks). Returns
    (deviations, z) each (n_cells, n_motifs) float64 arrays.
    """
    cdef int32_t n_peaks = x_indptr.shape[0] - 1
    cdef int32_t n_iter = bg.shape[1]
    cdef int32_t nc = n_cells
    cdef int32_t nm = n_motifs
    cdef int32_t nt = n_threads

    out_dev = np.zeros((n_cells, n_motifs), dtype=np.float64)
    out_z = np.zeros((n_cells, n_motifs), dtype=np.float64)

    compute_deviations(
        &x_indptr[0], &x_indices[0], &x_data[0],
        nc, n_peaks,
        &bg[0, 0], n_iter,
        &anno_indptr[0], &anno_indices[0], nm,
        &expect[0], &cps[0], nt,
        <double*>cnp.PyArray_DATA(out_dev),
        <double*>cnp.PyArray_DATA(out_z),
    )
    return out_dev, out_z
