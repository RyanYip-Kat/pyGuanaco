"""AnnData-native Iterative Latent Semantic Indexing for scATAC data."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from ..utils.atac import (
    AtacDataError,
    resolve_atac_matrix,
    require_atac_anndata,
)


def add_iterative_lsi(
    adata: ad.AnnData,
    use_matrix: str = "PeakMatrix",
    name: str = "IterativeLSI",
    iterations: int = 2,
    cluster_params: dict[str, Any] | None = None,
    first_selection: str = "top",
    depth_col: str = "n_fragments",
    var_features: int = 25_000,
    dims_to_use: list[int] | None = None,
    lsi_method: int | str = 2,
    scale_dims_flag: bool = True,
    cor_cutoff: float = 0.75,
    binarize: bool = True,
    outlier_quantiles: tuple[float, float] | None = (0.02, 0.98),
    filter_bias: bool = True,
    sample_cells_pre: int | None = None,
    project_cells_pre: bool = False,
    sample_cells_final: int | None = None,
    selection_method: str = "var",
    scale_to: int = 10_000,
    total_features: int = 500_000,
    filter_quantile: float = 0.995,
    exclude_chr: list[str] | None = None,
    keep_zero_lsi: bool = False,
    seed: int = 1,
    threads: int | None = None,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Add iterative TF-IDF/SVD latent semantic dimensions to ``adata.obsm``."""
    require_atac_anndata(adata)
    del (
        filter_bias,
        sample_cells_pre,
        project_cells_pre,
        sample_cells_final,
        total_features,
        filter_quantile,
        exclude_chr,
        threads,
    )
    if iterations < 1:
        raise AtacDataError("iterations must be positive")
    if var_features < 1:
        raise AtacDataError("var_features must be positive")
    if first_selection not in {"top", "var", "variable"}:
        raise AtacDataError("first_selection must be 'top' or 'var'")
    if selection_method not in {"var", "vmr"}:
        raise AtacDataError("selection_method must be 'var' or 'vmr'")
    if name in adata.obsm and not force:
        return adata

    matrix, feature_names = resolve_atac_matrix(
        adata, use_matrix, binarize=binarize
    )
    if sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix, dtype=np.float64)
    else:
        matrix = sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    n_cells, n_features = matrix.shape
    if n_cells < 2 or n_features < 2:
        raise AtacDataError("Iterative LSI requires at least two cells and two features")

    n_selected = min(int(var_features), n_features)
    selected = _initial_feature_selection(
        matrix,
        n_selected=n_selected,
        method=first_selection,
    )
    max_components = min(n_cells - 1, len(selected) - 1)
    if max_components < 1:
        raise AtacDataError("Too few variable features remain for SVD")
    if dims_to_use is None:
        requested_dims = None
        n_components = min(30, max_components)
    else:
        requested_dims = np.asarray(dims_to_use, dtype=int)
        if (
            requested_dims.ndim != 1
            or requested_dims.size == 0
            or np.any(requested_dims < 0)
        ):
            raise AtacDataError("dims_to_use must contain non-negative 0-based indices")
        if len(set(requested_dims.tolist())) != len(requested_dims):
            raise AtacDataError("dims_to_use must not contain duplicates")
        n_components = int(requested_dims.max()) + 1
        if n_components > max_components:
            raise AtacDataError(
                f"Requested dimensions need {n_components} components, "
                f"but only {max_components} are available"
            )

    depth = _cell_depth(adata, matrix, depth_col)
    log_depth = np.log10(np.maximum(depth, 0.0) + 1.0)
    coordinates = np.zeros((n_cells, n_components), dtype=np.float64)
    for iteration in range(iterations):
        subset = matrix[:, selected]
        transformed = _tfidf_transform(
            subset,
            method=lsi_method,
            scale_to=scale_to,
        )
        effective_components = min(n_components, transformed.shape[0] - 1, transformed.shape[1] - 1)
        if effective_components < 1:
            raise AtacDataError("TF-IDF matrix is too small for SVD")
        svd = TruncatedSVD(
            n_components=effective_components,
            random_state=int(seed) + iteration,
        )
        coordinates[:, :effective_components] = svd.fit_transform(transformed)
        if iteration == iterations - 1:
            break
        scaled = _scale_dims(coordinates)
        correlations = _correlations_to_depth(scaled, log_depth)
        keep = np.flatnonzero(np.abs(correlations) <= float(cor_cutoff))
        if keep.size == 0:
            keep = np.asarray([int(np.argmin(np.abs(correlations)))])
        clusters = _quick_clusters(
            scaled[:, keep],
            cluster_params=cluster_params,
            seed=int(seed) + iteration,
        )
        selected = _select_iterative_features(
            matrix,
            clusters=clusters,
            n_select=n_selected,
            method=selection_method,
        )

    corr_none = _correlations_to_depth(coordinates, log_depth)
    corr_scaled = _correlations_to_depth(_scale_dims(coordinates), log_depth)
    if requested_dims is None:
        output_coordinates = coordinates
        output_corr_none = corr_none
        output_corr_scaled = corr_scaled
        stored_dims = list(range(n_components))
    else:
        output_coordinates = coordinates[:, requested_dims]
        output_corr_none = corr_none[requested_dims]
        output_corr_scaled = corr_scaled[requested_dims]
        stored_dims = requested_dims.tolist()

    adata.obsm[name] = output_coordinates.astype(np.float32)
    adata.uns[f"{name}_params"] = {
        "useMatrix": str(use_matrix),
        "scaleDims": bool(scale_dims_flag),
        "LSIMethod": str(lsi_method),
        "binarize": bool(binarize),
        "scaleTo": int(scale_to),
        "varFeatures": int(n_selected),
        "iterations": int(iterations),
        "dimsToUse": np.asarray(stored_dims, dtype=np.int32),
        "corCutOff": float(cor_cutoff),
        "seed": int(seed),
    }
    adata.uns[f"{name}_depth_correlations"] = np.vstack(
        [output_corr_none, output_corr_scaled]
    ).astype(np.float32)
    adata.uns[f"{name}_feature_selection"] = np.asarray(
        feature_names[selected], dtype=str
    )
    if verbose:
        print(
            f"Stored Iterative LSI in adata.obsm[{name!r}] with "
            f"{output_coordinates.shape[1]} dimensions"
        )
    return adata


def _initial_feature_selection(
    matrix: sparse.csr_matrix,
    *,
    n_selected: int,
    method: str,
) -> np.ndarray:
    if method == "top":
        scores = np.asarray(matrix.sum(axis=0)).ravel()
    else:
        scores = _column_variances(matrix)
    nonzero = np.flatnonzero(scores > 0)
    if nonzero.size == 0:
        raise AtacDataError("No accessible features remain for LSI")
    order = nonzero[np.argsort(scores[nonzero], kind="stable")[::-1]]
    return np.sort(order[:n_selected])


def _select_iterative_features(
    matrix: sparse.csr_matrix,
    *,
    clusters: np.ndarray,
    n_select: int,
    method: str,
) -> np.ndarray:
    unique = np.unique(clusters)
    cluster_means = np.zeros((len(unique), matrix.shape[1]), dtype=np.float64)
    for row, cluster in enumerate(unique):
        cluster_means[row] = np.asarray(
            matrix[clusters == cluster].mean(axis=0)
        ).ravel()
    variances = cluster_means.var(axis=0, ddof=0)
    if method == "vmr":
        scores = variances / np.maximum(cluster_means.mean(axis=0), 1e-9)
    else:
        scores = variances
    nonzero = np.flatnonzero(scores > 0)
    if nonzero.size == 0:
        return _initial_feature_selection(
            matrix, n_selected=n_select, method="top"
        )
    order = nonzero[np.argsort(scores[nonzero], kind="stable")[::-1]]
    return np.sort(order[: min(n_select, len(order))])


def _column_variances(matrix: sparse.csr_matrix) -> np.ndarray:
    n_cells = matrix.shape[0]
    means = np.asarray(matrix.mean(axis=0)).ravel()
    squared = matrix.multiply(matrix)
    mean_squares = np.asarray(squared.mean(axis=0)).ravel()
    if n_cells <= 1:
        return np.zeros(matrix.shape[1], dtype=np.float64)
    return np.maximum((mean_squares - means**2) * n_cells / (n_cells - 1), 0.0)


def _tfidf_transform(
    matrix: sparse.csr_matrix,
    *,
    method: int | str,
    scale_to: int,
) -> sparse.csr_matrix:
    x = matrix.tocsr().astype(np.float64, copy=True)
    cell_sums = np.asarray(x.sum(axis=1)).ravel()
    inverse = np.zeros_like(cell_sums)
    positive = cell_sums > 0
    inverse[positive] = 1.0 / cell_sums[positive]
    tf = sparse.diags(inverse) @ x
    feature_counts = np.maximum(x.getnnz(axis=0).astype(np.float64), 1.0)
    n_cells = float(max(x.shape[0], 1))
    method_key = str(method).lower()
    if method_key in {"1", "tf-logidf"}:
        idf = np.log1p(n_cells / feature_counts)
        transformed = tf.multiply(idf)
    elif method_key in {"2", "log(tf-idf)"}:
        idf = n_cells / feature_counts
        transformed = (tf.multiply(idf)).tocsr()
        transformed.data = np.log1p(transformed.data * float(scale_to))
    elif method_key in {"3", "logtf-logidf"}:
        tf.data = np.log1p(tf.data)
        transformed = tf.multiply(np.log1p(n_cells / feature_counts))
    else:
        raise AtacDataError(
            "LSI method must be 1/'tf-logidf', 2/'log(tf-idf)', "
            "or 3/'logtf-logidf'"
        )
    return transformed.tocsr()


def _cell_depth(
    adata: ad.AnnData,
    matrix: sparse.csr_matrix,
    depth_col: str,
) -> np.ndarray:
    candidates = [depth_col, "nFrags", "n_fragments"]
    for column in candidates:
        if column in adata.obs:
            values = np.asarray(adata.obs[column], dtype=float)
            if np.isfinite(values).any():
                return np.nan_to_num(values, nan=0.0)
    return np.asarray(matrix.sum(axis=1)).ravel().astype(float)


def _correlations_to_depth(
    coordinates: np.ndarray, log_depth: np.ndarray
) -> np.ndarray:
    result = np.zeros(coordinates.shape[1], dtype=np.float64)
    for dimension in range(coordinates.shape[1]):
        values = coordinates[:, dimension]
        if np.std(values) == 0 or np.std(log_depth) == 0:
            continue
        result[dimension] = float(np.corrcoef(values, log_depth)[0, 1])
    return result


def _scale_dims(matrix: np.ndarray) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float64).copy()
    result -= result.mean(axis=0, keepdims=True)
    sd = result.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    result /= sd
    return result


def _quick_clusters(
    coordinates: np.ndarray,
    *,
    cluster_params: dict[str, Any] | None,
    seed: int,
) -> np.ndarray:
    n_cells = coordinates.shape[0]
    params = cluster_params or {}
    explicit = params.get("nClusters", params.get("n_clusters"))
    if explicit is None:
        n_clusters = min(6, max(2, int(round(np.sqrt(n_cells / 2.0)))))
    else:
        n_clusters = int(explicit)
    n_clusters = max(1, min(n_cells, n_clusters))
    if n_clusters == 1:
        return np.zeros(n_cells, dtype=np.int64)
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(
        coordinates
    )


__all__ = ["add_iterative_lsi"]
