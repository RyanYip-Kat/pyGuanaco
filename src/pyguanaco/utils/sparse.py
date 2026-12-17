"""Sparse matrix utilities for pyArch.

Mirrors ArchR's R/SparseUtils.R — efficient operations on scipy sparse matrices
for column normalization, row/col sums on binary matrices, row variances, etc.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def normalize_cols(
    mat: sparse.spmatrix,
    col_sums: np.ndarray | None = None,
    scale_to: float | None = None,
) -> sparse.spmatrix:
    """Normalize each column of a sparse matrix by its sum.

    Mirrors ArchR's `.normalizeCols()`.

    Parameters
    ----------
    mat : sparse matrix (CSC format)
        Input matrix.
    col_sums : ndarray or None
        Pre-computed column sums. Computed if None.
    scale_to : float or None
        If provided, multiply normalized values by scale_to.

    Returns
    -------
    sparse matrix
        Column-normalized matrix (modified in-place).
    """
    mat = mat.tocsc()
    if col_sums is None:
        col_sums = np.array(mat.sum(axis=0)).ravel()

    # Avoid division by zero
    col_sums_safe = col_sums.copy()
    col_sums_safe[col_sums_safe == 0] = 1.0

    # Normalize: mat.data / col_sums[col_index]
    scale = 1.0 / col_sums_safe
    if scale_to is not None:
        scale = scale * scale_to

    # In CSC, mat.indices stores ROW indices. Column indices are derived from indptr.
    col_idx = np.repeat(np.arange(mat.shape[1]), np.diff(mat.indptr))
    mat.data = mat.data * scale[col_idx]
    return mat


def col_binary_sums(mat: sparse.spmatrix) -> np.ndarray:
    """Compute column sums after binarizing the matrix.

    Mirrors ArchR's `.colBinarySums()`.
    Values > 0 become 1 before summing.

    Parameters
    ----------
    mat : sparse matrix
        Input matrix.

    Returns
    -------
    ndarray
        Binary column sums (shape: n_cols,).
    """
    mat_bin = mat.copy()
    mat_bin.data = (mat_bin.data > 0).astype(np.float64)
    return np.array(mat_bin.sum(axis=0)).ravel()


def row_binary_sums(mat: sparse.spmatrix) -> np.ndarray:
    """Compute row sums after binarizing the matrix."""
    mat_bin = mat.copy()
    mat_bin.data = (mat_bin.data > 0).astype(np.float64)
    return np.array(mat_bin.sum(axis=1)).ravel()


def sparse_row_vars(
    mat: sparse.spmatrix,
    row_means: np.ndarray | None = None,
) -> np.ndarray:
    """Compute row variances of a sparse matrix.

    Mirrors ArchR's `.sparseRowVars()`.

    Parameters
    ----------
    mat : sparse matrix (CSR format)
        Input matrix.
    row_means : ndarray or None
        Pre-computed row means. Computed if None.

    Returns
    -------
    ndarray
        Row variances.
    """
    mat = mat.tocsr()
    if row_means is None:
        row_means = np.array(mat.mean(axis=1)).ravel()

    # E[X^2] - E[X]^2
    mat_sq = mat.copy()
    mat_sq.data = mat_sq.data ** 2
    row_means_sq = np.array(mat_sq.mean(axis=1)).ravel()

    var = row_means_sq - row_means ** 2
    # Adjust for sample variance (n/(n-1))
    n = mat.shape[1]
    if n > 1:
        var = var * n / (n - 1)

    return var


def sparse_row_sds(mat: sparse.spmatrix) -> np.ndarray:
    """Compute row standard deviations."""
    return np.sqrt(np.maximum(sparse_row_vars(mat), 0))


def row_z_scores(
    mat: np.ndarray,
    min_val: float = -2.0,
    max_val: float = 2.0,
    limit: bool = False,
) -> np.ndarray:
    """Compute row Z-scores of a dense matrix.

    Mirrors ArchR's `.rowZscores()`.

    Parameters
    ----------
    mat : ndarray
        (n_rows, n_cols) matrix.
    min_val, max_val : float
        Clipping bounds (used only if limit=True).
    limit : bool
        If True, clip values to [min_val, max_val].

    Returns
    -------
    ndarray
        Row-Z-scored matrix.
    """
    if mat.ndim != 2 or mat.shape[1] <= 1:
        return np.zeros_like(mat, dtype=np.float64)
    row_means = mat.mean(axis=1, keepdims=True)
    row_sds = mat.std(axis=1, ddof=1, keepdims=True)
    row_sds[(row_sds == 0) | ~np.isfinite(row_sds)] = 1.0

    z = (mat - row_means) / row_sds

    if limit:
        z = np.clip(z, min_val, max_val)

    return z


def scale_dims(
    mat: np.ndarray,
    center: bool = True,
    scale: bool = True,
) -> np.ndarray:
    """Scale (z-score) columns of a matrix.

    Mirrors ArchR's `.scaleDims()`.

    Parameters
    ----------
    mat : ndarray
        (n_cells, n_dims) reduced dimensions matrix.
    center : bool
        If True, subtract column means.
    scale : bool
        If True, divide by column standard deviations.

    Returns
    -------
    ndarray
        Scaled matrix.
    """
    result = mat.copy().astype(np.float64)
    if center:
        result = result - result.mean(axis=0, keepdims=True)
    if scale:
        std = result.std(axis=0, ddof=1, keepdims=True)
        std[std == 0] = 1.0
        result = result / std
    return result


def group_means(
    mat: np.ndarray,
    groups: np.ndarray,
    sparse_input: bool = False,
) -> np.ndarray:
    """Compute group means for each row.

    Mirrors ArchR's `.groupMeans()`.

    Parameters
    ----------
    mat : ndarray or sparse matrix
        (n_features, n_samples) matrix.
    groups : ndarray
        Group labels for each sample (length = n_samples).
    sparse_input : bool
        Whether mat is a sparse matrix.

    Returns
    -------
    ndarray
        (n_features, n_groups) matrix of group means.
    """
    unique_groups = np.unique(groups)
    n_features = mat.shape[0]
    result = np.zeros((n_features, len(unique_groups)))

    for i, g in enumerate(unique_groups):
        mask = groups == g
        if sparse_input:
            result[:, i] = mat[:, mask].mean(axis=1).A.ravel()
        else:
            result[:, i] = mat[:, mask].mean(axis=1)

    return result


def safe_subset(
    mat: sparse.spmatrix,
    subset_rows: list[str] | None = None,
    subset_cols: list[str] | None = None,
    row_names: list[str] | None = None,
    col_names: list[str] | None = None,
) -> sparse.spmatrix:
    """Safely subset a sparse matrix, adding zero rows/cols for missing names.

    Mirrors ArchR's `.safeSubset()`.

    Parameters
    ----------
    mat : sparse matrix
        Input matrix.
    subset_rows : list of str or None
        Desired row names (order preserved). Missing rows get all zeros.
    subset_cols : list of str or None
        Desired column names. Missing cols get all zeros.
    row_names : list of str or None
        Current row names of the matrix.
    col_names : list of str or None
        Current column names of the matrix.

    Returns
    -------
    sparse matrix
    """
    if subset_rows is not None and row_names is not None:
        row_to_idx = {name: i for i, name in enumerate(row_names)}
        idx = []
        missing = []
        for i, name in enumerate(subset_rows):
            if name in row_to_idx:
                idx.append((i, row_to_idx[name]))
            else:
                missing.append(i)
        # Build new matrix
        new_mat = sparse.lil_matrix((len(subset_rows), mat.shape[1]))
        for new_i, old_i in idx:
            new_mat[new_i, :] = mat[old_i, :]
        mat = new_mat.tocsc()

    if subset_cols is not None and col_names is not None:
        col_to_idx = {name: i for i, name in enumerate(col_names)}
        idx = []
        for i, name in enumerate(subset_cols):
            if name in col_to_idx:
                idx.append((i, col_to_idx[name]))
        new_mat = sparse.lil_matrix((mat.shape[0], len(subset_cols)))
        for new_j, old_j in idx:
            new_mat[:, new_j] = mat[:, old_j]
        mat = new_mat.tocsc()

    return mat


def compute_roc(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """Compute ROC curve and AUC.

    Mirrors ArchR's `.computeROC()`.

    Parameters
    ----------
    labels : ndarray (bool)
        True binary labels.
    scores : ndarray
        Predicted scores (higher = more likely positive).

    Returns
    -------
    dict
        With keys 'fpr' (false positive rate), 'tpr' (true positive rate), 'auc'.
    """
    order = np.argsort(scores)[::-1]
    labels = labels[order].astype(bool)

    n_pos = labels.sum()
    n_neg = (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return {"fpr": np.array([]), "tpr": np.array([]), "auc": 0.5}

    tpr = np.cumsum(labels) / n_pos
    fpr = np.cumsum(~labels) / n_neg

    # AUC by trapezoidal rule
    auc = np.trapz(tpr, fpr)

    return {"fpr": fpr, "tpr": tpr, "auc": float(auc)}


def center_roll_mean(values: np.ndarray, window: int = 11) -> np.ndarray:
    """Compute a centered rolling mean.

    Mirrors ArchR's `.centerRollMean()` used in TSS smoothing.

    Parameters
    ----------
    values : ndarray
        1D array of values.
    window : int
        Odd-numbered window size.

    Returns
    -------
    ndarray
        Smoothed values (same length as input).
    """
    if window % 2 == 0:
        window += 1
    half = window // 2

    result = np.full_like(values, np.nan, dtype=np.float64)
    n = len(values)

    for i in range(n):
        left = max(0, i - half)
        right = min(n, i + half + 1)
        result[i] = np.mean(values[left:right])

    # Fill NaN edges with nearest valid value
    mask = np.isnan(result)
    if mask.any():
        result[mask] = np.interp(
            np.flatnonzero(mask),
            np.flatnonzero(~mask),
            result[~mask],
        )

    return result
