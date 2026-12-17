"""AnnData-native Iterative Latent Semantic Indexing for scATAC data.

The numerical workflow mirrors ArchR's ``addIterativeLSI`` implementation while
remaining entirely in Python.  The implementation uses ArchR's TF-IDF formulas,
feature-selection rules, depth-correlation filtering, outlier projection, and
row-wise dimension scaling.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from ..utils.atac import (
    AtacDataError,
    require_atac_anndata,
    resolve_atac_matrix,
)

_DEFAULT_CLUSTER_PARAMS = {
    "resolution": 2.0,
    "sampleCells": 10_000,
    "maxClusters": 6,
    "n.start": 10,
}


@dataclass
class _LSIModel:
    components: np.ndarray
    singular_values: np.ndarray
    feature_keep: np.ndarray
    feature_sums: np.ndarray
    n_documents: int
    binarize: bool
    lsi_method: str
    scale_to: float
    keep_zero_lsi: bool


@dataclass
class _LSIFit:
    coordinates: np.ndarray
    model: _LSIModel
    outliers: np.ndarray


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
    sample_cells_pre: int | None = 10_000,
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
    if iterations < 1:
        raise AtacDataError("iterations must be positive")
    if var_features < 1:
        raise AtacDataError("var_features must be positive")
    if total_features < 1:
        raise AtacDataError("total_features must be positive")
    if not 0.0 < float(filter_quantile) <= 1.0:
        raise AtacDataError("filter_quantile must be in (0, 1]")
    if scale_to < 1:
        raise AtacDataError("scale_to must be positive")
    if sample_cells_pre is not None and sample_cells_pre < 2:
        raise AtacDataError("sample_cells_pre must be at least 2")
    if sample_cells_final is not None and sample_cells_final < 2:
        raise AtacDataError("sample_cells_final must be at least 2")
    first_selection_key = str(first_selection).lower()
    if first_selection_key == "variable":
        first_selection_key = "var"
    if first_selection_key not in {"top", "var"}:
        raise AtacDataError("first_selection must be 'top' or 'var'")
    selection_method_key = str(selection_method).lower()
    if selection_method_key not in {"var", "vmr"}:
        raise AtacDataError("selection_method must be 'var' or 'vmr'")
    lsi_method_key = str(lsi_method).lower()
    if lsi_method_key not in {
        "1",
        "tf-logidf",
        "2",
        "log(tf-idf)",
        "3",
        "logtf-logidf",
    }:
        raise AtacDataError(
            "LSI method must be 1/'tf-logidf', 2/'log(tf-idf)', "
            "or 3/'logtf-logidf'"
        )
    if outlier_quantiles is not None:
        if len(outlier_quantiles) != 2:
            raise AtacDataError(
                "outlier_quantiles must contain exactly two probabilities"
            )
        lower_q, upper_q = (float(value) for value in outlier_quantiles)
        if not (0.0 <= lower_q < upper_q <= 1.0):
            raise AtacDataError(
                "outlier_quantiles must satisfy 0 <= lower < upper <= 1"
            )
    if name in adata.obsm and not force:
        return adata

    raw_matrix, feature_names = resolve_atac_matrix(
        adata,
        use_matrix,
        binarize=False,
    )
    if sparse.issparse(raw_matrix):
        matrix = sparse.csr_matrix(raw_matrix, dtype=np.float64)
    else:
        matrix = sparse.csr_matrix(np.asarray(raw_matrix, dtype=np.float64))
    feature_names = np.asarray(feature_names.astype(str), dtype=str)

    if exclude_chr:
        if "chrom" not in adata.var or len(feature_names) != adata.n_vars:
            raise AtacDataError(
                "exclude_chr requires feature-aligned adata.var['chrom']"
            )
        excluded = {str(chrom) for chrom in exclude_chr}
        keep = ~adata.var["chrom"].astype(str).isin(excluded).to_numpy()
        matrix = matrix[:, keep]
        feature_names = feature_names[keep]

    if (
        first_selection_key == "top"
        and not binarize
        and matrix.nnz
        and not np.all(np.isin(matrix.data, [0.0, 1.0]))
    ):
        raise AtacDataError(
            "first_selection='top' with binarize=False requires an "
            "already binarized matrix"
        )

    n_cells, n_features = matrix.shape
    if n_cells < 2 or n_features < 2:
        raise AtacDataError(
            "Iterative LSI requires at least two cells and two features"
        )

    n_selected = min(int(var_features), n_features)
    selected = _initial_feature_selection(
        matrix,
        n_selected=n_selected,
        method=first_selection_key,
        total_features=int(total_features),
        filter_quantile=float(filter_quantile),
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
            raise AtacDataError(
                "dims_to_use must contain non-negative 0-based indices"
            )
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
    cluster_settings = _resolve_cluster_params(cluster_params)
    n_jobs = max(1, int(threads)) if threads is not None else 1

    coordinates = np.zeros((n_cells, n_components), dtype=np.float64)
    final_outliers = np.asarray([], dtype=int)
    for iteration in range(iterations):
        iteration_number = iteration + 1
        sample_limit = (
            sample_cells_pre if iteration_number < iterations else sample_cells_final
        )
        sample_indices = _sample_cells_by_sample(
            adata,
            n_cells=n_cells,
            sample_limit=sample_limit,
            outlier_quantiles=outlier_quantiles,
            log_depth=log_depth,
            seed=int(seed) + iteration,
        )
        sampled = sample_indices.size < n_cells
        project_all = (
            iteration_number == iterations
            or bool(project_cells_pre)
            or not sampled
        )

        selected_matrix = matrix[:, selected]
        fit_matrix = (
            selected_matrix[sample_indices] if sampled else selected_matrix
        )
        fit = _fit_lsi_model(
            fit_matrix,
            n_components=n_components,
            binarize=binarize,
            lsi_method=lsi_method_key,
            scale_to=float(scale_to),
            outlier_quantiles=outlier_quantiles,
            keep_zero_lsi=keep_zero_lsi,
            seed=int(seed),
        )

        if not sampled:
            coordinates = fit.coordinates
            iteration_outliers = fit.outliers
        else:
            coordinates = np.full((n_cells, n_components), np.nan, dtype=np.float64)
            coordinates[sample_indices] = fit.coordinates
            iteration_outliers = sample_indices[fit.outliers]
            if project_all:
                remainder = np.setdiff1d(
                    np.arange(n_cells, dtype=int),
                    sample_indices,
                )
                if remainder.size:
                    coordinates[remainder] = _project_lsi_matrix(
                        selected_matrix[remainder],
                        fit.model,
                        n_components=n_components,
                    )
        final_outliers = iteration_outliers

        if iteration_number == iterations:
            break

        finite = np.all(np.isfinite(coordinates), axis=1)
        if int(finite.sum()) < 2:
            raise AtacDataError("Too few cells remain after LSI outlier filtering")
        scaled = _scale_dims(coordinates[finite])
        scaled_correlations = _correlations_to_depth(
            scaled,
            log_depth[finite],
        )
        dims_kept = np.flatnonzero(
            np.abs(scaled_correlations) <= float(cor_cutoff)
        )
        if dims_kept.size == 0:
            dims_kept = np.asarray(
                [int(np.argmin(np.abs(scaled_correlations)))],
                dtype=int,
            )
        elif dims_kept.size == 1 and n_components > 1:
            remaining = np.setdiff1d(
                np.arange(n_components, dtype=int),
                dims_kept,
            )
            dims_kept = np.sort(
                np.concatenate(
                    [
                        dims_kept,
                        [remaining[np.argmin(np.abs(scaled_correlations[remaining]))]],
                    ]
                )
            )
        clusters = _archr_quick_clusters(
            scaled[:, dims_kept],
            cluster_params=cluster_settings,
            seed=int(seed) + iteration,
            bias_values=log_depth[finite],
            filter_bias=bool(filter_bias),
            threads=n_jobs,
        )
        if np.unique(clusters).size > 1:
            selected = _select_iterative_features(
                matrix[finite],
                clusters=clusters,
                n_select=n_selected,
                method=selection_method_key,
                scale_to=float(scale_to),
                first_selection=first_selection_key,
                total_features=int(total_features),
            )

    finite = np.all(np.isfinite(coordinates), axis=1)
    if not np.all(finite):
        coordinates = np.nan_to_num(coordinates, nan=0.0)
    correlation_none = _correlations_to_depth(coordinates, log_depth)
    correlation_scaled = _correlations_to_depth(
        _scale_dims(coordinates),
        log_depth,
    )
    if requested_dims is None:
        output_coordinates = coordinates
        output_corr_none = correlation_none
        output_corr_scaled = correlation_scaled
        stored_dims = list(range(n_components))
    else:
        output_coordinates = coordinates[:, requested_dims]
        output_corr_none = correlation_none[requested_dims]
        output_corr_scaled = correlation_scaled[requested_dims]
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
        "firstSelection": first_selection_key,
        "selectionMethod": selection_method_key,
        "outlierQuantiles": (
            [float(value) for value in outlier_quantiles]
            if outlier_quantiles is not None
            else None
        ),
        "filterBias": bool(filter_bias),
        "sampleCellsPre": (
            int(sample_cells_pre) if sample_cells_pre is not None else None
        ),
        "projectCellsPre": bool(project_cells_pre),
        "sampleCellsFinal": (
            int(sample_cells_final) if sample_cells_final is not None else None
        ),
        "totalFeatures": int(total_features),
        "filterQuantile": float(filter_quantile),
        "excludeChr": [str(chrom) for chrom in (exclude_chr or [])],
        "keepZeroLSI": bool(keep_zero_lsi),
        "nDimensions": int(n_components),
    }
    adata.uns[f"{name}_depth_correlations"] = np.vstack(
        [output_corr_none, output_corr_scaled]
    ).astype(np.float32)
    adata.uns[f"{name}_feature_selection"] = np.asarray(
        feature_names[selected],
        dtype=str,
    )
    adata.uns[f"{name}_outliers"] = np.asarray(
        adata.obs_names[final_outliers],
        dtype=str,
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
    total_features: int = 500_000,
    filter_quantile: float = 0.995,
) -> np.ndarray:
    if method == "top":
        scores = np.asarray(matrix.sum(axis=0)).ravel()
    else:
        scores = _log2_column_variances(matrix)
    nonzero = np.flatnonzero(scores > 0)
    if nonzero.size == 0:
        raise AtacDataError("No accessible features remain for LSI")
    order = nonzero[np.argsort(scores[nonzero], kind="stable")[::-1]]
    if method == "top" and nonzero.size > 2.25 * n_selected:
        remove_top = int(np.floor((1.0 - float(filter_quantile)) * total_features))
        if remove_top > 0:
            candidate = order[remove_top : remove_top + n_selected]
            if candidate.size < n_selected:
                raise AtacDataError(
                    "Not enough features remain after ArchR filter_quantile trimming"
                )
            order = candidate
    return np.sort(order[:n_selected])


def _log2_column_variances(matrix: sparse.csr_matrix) -> np.ndarray:
    n_cells = matrix.shape[0]
    if n_cells <= 1:
        return np.zeros(matrix.shape[1], dtype=np.float64)
    values = matrix.tocsr(copy=True).astype(np.float64)
    values.data = np.log2(values.data + 1.0)
    means = np.asarray(values.sum(axis=0)).ravel() / n_cells
    squared = values.copy()
    squared.data = squared.data**2
    mean_squares = np.asarray(squared.sum(axis=0)).ravel() / n_cells
    return np.maximum(
        (mean_squares - means**2) * n_cells / (n_cells - 1),
        0.0,
    )


def _select_iterative_features(
    matrix: sparse.csr_matrix,
    *,
    clusters: np.ndarray,
    n_select: int,
    method: str,
    scale_to: int = 10_000,
    first_selection: str = "top",
    total_features: int = 500_000,
) -> np.ndarray:
    candidate_features = np.arange(matrix.shape[1], dtype=int)
    if first_selection == "top" and candidate_features.size > total_features:
        feature_sums = np.asarray(matrix.sum(axis=0)).ravel()
        order = np.argsort(feature_sums, kind="stable")[::-1]
        candidate_features = np.sort(order[: int(total_features)])

    unique = np.unique(clusters)
    cluster_sums = np.zeros(
        (len(unique), candidate_features.size),
        dtype=np.float64,
    )
    for row, cluster in enumerate(unique):
        cluster_sums[row] = np.asarray(
            matrix[clusters == cluster][:, candidate_features].sum(axis=0)
        ).ravel()

    if method == "vmr":
        variances = cluster_sums.var(axis=0, ddof=1)
        scores = variances / np.maximum(cluster_sums.mean(axis=0), 1e-9)
    else:
        cluster_totals = cluster_sums.sum(axis=1, keepdims=True)
        normalized = np.divide(
            cluster_sums,
            cluster_totals,
            out=np.zeros_like(cluster_sums),
            where=cluster_totals > 0,
        )
        normalized = np.log2(normalized * float(scale_to) + 1.0)
        scores = normalized.var(axis=0, ddof=1)
    nonzero = np.flatnonzero(scores > 0)
    if nonzero.size == 0:
        return np.sort(candidate_features[: min(n_select, candidate_features.size)])
    order = nonzero[np.argsort(scores[nonzero], kind="stable")[::-1]]
    return np.sort(
        candidate_features[order[: min(n_select, len(order))]]
    )


def _tfidf_transform(
    matrix: sparse.csr_matrix,
    *,
    method: int | str,
    scale_to: int,
    feature_sums: np.ndarray | None = None,
    n_documents: int | None = None,
    cell_sums: np.ndarray | None = None,
) -> sparse.csr_matrix:
    x = matrix.tocsr().astype(np.float64, copy=True)
    if cell_sums is None:
        cell_sums_array = np.asarray(x.sum(axis=1)).ravel()
    else:
        cell_sums_array = np.asarray(cell_sums, dtype=np.float64)
    inverse = np.zeros_like(cell_sums_array)
    positive = cell_sums_array > 0
    inverse[positive] = 1.0 / cell_sums_array[positive]
    tf = sparse.diags(inverse) @ x

    if feature_sums is None:
        sums = np.asarray(x.sum(axis=0)).ravel()
    else:
        sums = np.asarray(feature_sums, dtype=np.float64)
    sums = np.maximum(sums, 1.0)
    n_cells = float(n_documents if n_documents is not None else max(x.shape[0], 1))
    method_key = str(method).lower()
    if method_key in {"1", "tf-logidf"}:
        idf = np.log1p(n_cells / sums)
        transformed = tf.multiply(idf)
    elif method_key in {"2", "log(tf-idf)"}:
        idf = n_cells / sums
        transformed = (tf.multiply(idf)).tocsr()
        transformed.data = np.log1p(transformed.data * float(scale_to))
    elif method_key in {"3", "logtf-logidf"}:
        tf.data = np.log1p(tf.data)
        transformed = tf.multiply(np.log1p(n_cells / sums))
    else:
        raise AtacDataError(
            "LSI method must be 1/'tf-logidf', 2/'log(tf-idf)', "
            "or 3/'logtf-logidf'"
        )
    return transformed.tocsr()


def _fit_lsi_model(
    raw_matrix: sparse.csr_matrix,
    *,
    n_components: int,
    binarize: bool,
    lsi_method: str,
    scale_to: float,
    outlier_quantiles: tuple[float, float] | None,
    keep_zero_lsi: bool,
    seed: int,
) -> _LSIFit:
    matrix = raw_matrix.tocsr(copy=True).astype(np.float64)
    if binarize:
        matrix.data = (matrix.data > 0).astype(np.float64)
        matrix.eliminate_zeros()

    cell_sums = np.asarray(matrix.sum(axis=1)).ravel()
    zero_cells = cell_sums == 0
    if keep_zero_lsi:
        cell_sums[zero_cells] = 1.0
        active = np.ones(matrix.shape[0], dtype=bool)
    else:
        active = ~zero_cells
    if int(active.sum()) < 2:
        raise AtacDataError("Too few non-zero cells remain for LSI")

    active_indices = np.flatnonzero(active)
    outliers = np.asarray([], dtype=int)
    fit_indices = active_indices
    if outlier_quantiles is not None:
        lower_q, upper_q = (float(value) for value in outlier_quantiles)
        lower_bound, upper_bound = np.quantile(
            cell_sums[active_indices],
            [min(lower_q, upper_q), max(lower_q, upper_q)],
        )
        cell_outliers = (
            (cell_sums[active_indices] <= lower_bound)
            | (cell_sums[active_indices] >= upper_bound)
        )
        if int((~cell_outliers).sum()) < 2:
            cell_outliers[:] = False
        outliers = active_indices[cell_outliers]
        fit_indices = active_indices[~cell_outliers]

    fit_raw = matrix[fit_indices]
    feature_sums_all = np.asarray(fit_raw.sum(axis=0)).ravel()
    feature_keep = np.flatnonzero(feature_sums_all > 0)
    if feature_keep.size < 2:
        raise AtacDataError("Too few non-zero features remain for SVD")
    fit_features = fit_raw[:, feature_keep]
    feature_sums = feature_sums_all[feature_keep]
    n_documents = fit_features.shape[0]
    transformed = _tfidf_transform(
        fit_features,
        method=lsi_method,
        scale_to=int(scale_to),
        feature_sums=feature_sums,
        n_documents=n_documents,
    )
    effective_components = min(
        int(n_components),
        n_documents - 1,
        feature_keep.size - 1,
    )
    if effective_components < 1:
        raise AtacDataError("TF-IDF matrix is too small for SVD")
    svd = TruncatedSVD(
        n_components=effective_components,
        random_state=int(seed),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in divide",
            category=RuntimeWarning,
        )
        fit_coordinates = svd.fit_transform(transformed)
    model = _LSIModel(
        components=svd.components_,
        singular_values=svd.singular_values_,
        feature_keep=feature_keep,
        feature_sums=feature_sums,
        n_documents=int(n_documents),
        binarize=bool(binarize),
        lsi_method=str(lsi_method),
        scale_to=float(scale_to),
        keep_zero_lsi=bool(keep_zero_lsi),
    )
    coordinates = np.zeros(
        (matrix.shape[0], int(n_components)),
        dtype=np.float64,
    )
    coordinates[fit_indices, :effective_components] = fit_coordinates
    if outliers.size:
        coordinates[outliers] = _project_lsi_matrix(
            matrix[outliers],
            model,
            n_components=int(n_components),
        )
    return _LSIFit(
        coordinates=coordinates,
        model=model,
        outliers=outliers,
    )


def _project_lsi_matrix(
    raw_matrix: sparse.csr_matrix,
    model: _LSIModel,
    *,
    n_components: int,
) -> np.ndarray:
    matrix = raw_matrix.tocsr(copy=True).astype(np.float64)
    if model.binarize:
        matrix.data = (matrix.data > 0).astype(np.float64)
        matrix.eliminate_zeros()
    matrix = matrix[:, model.feature_keep]
    cell_sums = np.asarray(matrix.sum(axis=1)).ravel()
    zero_cells = cell_sums == 0
    if model.keep_zero_lsi:
        cell_sums[zero_cells] = 1.0
        valid = np.ones(matrix.shape[0], dtype=bool)
    else:
        valid = ~zero_cells

    coordinates = np.zeros((matrix.shape[0], int(n_components)), dtype=np.float64)
    if not np.any(valid):
        return coordinates
    transformed = _tfidf_transform(
        matrix[valid],
        method=model.lsi_method,
        scale_to=int(model.scale_to),
        feature_sums=model.feature_sums,
        n_documents=model.n_documents,
        cell_sums=cell_sums[valid],
    )
    projected = transformed @ model.components.T
    coordinates[valid, : projected.shape[1]] = projected
    return coordinates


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
    coordinates: np.ndarray,
    log_depth: np.ndarray,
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
    if result.ndim != 2 or result.shape[1] <= 1:
        return np.zeros_like(result)
    result -= result.mean(axis=1, keepdims=True)
    sd = result.std(axis=1, ddof=1, keepdims=True)
    sd[(sd == 0) | ~np.isfinite(sd)] = 1.0
    result /= sd
    return result


def _sample_cells_by_sample(
    adata: ad.AnnData,
    *,
    n_cells: int,
    sample_limit: int | None,
    outlier_quantiles: tuple[float, float] | None,
    log_depth: np.ndarray,
    seed: int,
) -> np.ndarray:
    if sample_limit is None or int(sample_limit) >= n_cells:
        return np.arange(n_cells, dtype=int)
    rng = np.random.default_rng(int(seed))
    if "sample" in adata.obs:
        sample_labels = adata.obs["sample"].astype(str).to_numpy()
    else:
        sample_labels = np.full(n_cells, "sample", dtype=object)
    selected: list[np.ndarray] = []
    for label in np.unique(sample_labels):
        indices = np.flatnonzero(sample_labels == label)
        target = int(
            np.ceil((float(sample_limit) / float(n_cells)) * indices.size)
        )
        target = max(1, min(target, indices.size))
        candidates = indices
        if outlier_quantiles is not None:
            lower_q, upper_q = (float(value) for value in outlier_quantiles)
            q1, q2 = np.quantile(
                log_depth[indices],
                [
                    min(lower_q, upper_q) / 2.0,
                    1.0 - (1.0 - max(lower_q, upper_q)) / 2.0,
                ],
            )
            inside = indices[
                (log_depth[indices] >= q1) & (log_depth[indices] <= q2)
            ]
            if inside.size >= target:
                candidates = inside
        selected.append(
            rng.choice(candidates, size=target, replace=False)
        )
    return np.sort(np.concatenate(selected))


def _resolve_cluster_params(
    cluster_params: dict[str, Any] | None,
) -> dict[str, Any]:
    params = dict(_DEFAULT_CLUSTER_PARAMS)
    if cluster_params:
        params.update(cluster_params)
    explicit = params.get("nClusters", params.get("n_clusters"))
    max_clusters = params.get("maxClusters", params.get("max_clusters", 6))
    if explicit is not None:
        max_clusters = int(explicit)
    return {
        "resolution": float(params.get("resolution", 2.0)),
        "maxClusters": int(max_clusters) if max_clusters is not None else None,
        "nOutlier": int(params.get("nOutlier", params.get("n_outlier", 5))),
        "knnAssign": int(params.get("knnAssign", params.get("knn_assign", 10))),
        "nStart": int(params.get("nStart", params.get("n.start", 10))),
    }


def _archr_quick_clusters(
    coordinates: np.ndarray,
    *,
    cluster_params: dict[str, Any] | None = None,
    seed: int = 1,
    bias_values: np.ndarray | None = None,
    filter_bias: bool = True,
    threads: int = 1,
) -> np.ndarray:
    matrix = np.asarray(coordinates, dtype=np.float64)
    n_cells = matrix.shape[0]
    if n_cells < 2:
        return np.zeros(n_cells, dtype=int)
    params = _resolve_cluster_params(cluster_params)
    labels = _snn_louvain_clusters(
        matrix,
        resolution=params["resolution"],
        seed=int(seed),
        threads=int(threads),
    )
    if filter_bias and bias_values is not None:
        labels = _filter_biased_clusters(
            matrix,
            labels,
            np.asarray(bias_values, dtype=np.float64),
            seed=int(seed),
            knn_assign=params["knnAssign"],
        )
    labels = _reassign_small_clusters(
        matrix,
        labels,
        min_size=params["nOutlier"],
        knn_assign=params["knnAssign"],
    )
    if params["maxClusters"] is not None:
        labels = _merge_clusters(
            matrix,
            labels,
            target=int(params["maxClusters"]),
        )
    return _compact_labels(labels)


def _snn_louvain_clusters(
    coordinates: np.ndarray,
    *,
    resolution: float,
    seed: int,
    threads: int,
) -> np.ndarray:
    n_cells = coordinates.shape[0]
    k = min(20, n_cells - 1)
    neighbors = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        n_jobs=max(1, int(threads)),
    ).fit(coordinates)
    indices = neighbors.kneighbors(
        coordinates,
        return_distance=False,
    )[:, 1:]
    rows = np.repeat(np.arange(n_cells, dtype=int), k)
    cols = indices.ravel()
    adjacency = sparse.csr_matrix(
        (
            np.ones(rows.size, dtype=np.float64),
            (rows, cols),
        ),
        shape=(n_cells, n_cells),
    )
    shared = (adjacency @ adjacency.T).tocsr()
    shared.setdiag(0)
    shared.eliminate_zeros()
    coo = shared.tocoo()
    upper = coo.row < coo.col
    source = coo.row[upper]
    target = coo.col[upper]
    shared_counts = coo.data[upper]
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    union = degree[source] + degree[target] - shared_counts
    jaccard = np.divide(
        shared_counts,
        union,
        out=np.zeros_like(shared_counts),
        where=union > 0,
    )
    keep_edge = jaccard >= (1.0 / 15.0)
    source = source[keep_edge]
    target = target[keep_edge]
    weights = jaccard[keep_edge]
    if source.size == 0:
        return _fallback_kmeans_clusters(coordinates, seed=seed)
    try:
        import igraph as ig
    except ImportError:
        return _fallback_kmeans_clusters(coordinates, seed=seed)
    graph = ig.Graph(
        n=n_cells,
        edges=list(zip(source.tolist(), target.tolist(), strict=False)),
        directed=False,
    )
    graph.es["weight"] = weights.tolist()
    partition = graph.community_multilevel(
        weights="weight",
        resolution=float(resolution),
    )
    return np.asarray(partition.membership, dtype=int)


def _fallback_kmeans_clusters(
    coordinates: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    n_cells = coordinates.shape[0]
    n_clusters = min(
        6,
        n_cells,
        max(2, round(np.sqrt(max(n_cells, 2) / 2.0))),
    )
    return KMeans(
        n_clusters=n_clusters,
        random_state=int(seed),
        n_init=20,
    ).fit_predict(coordinates)


def _merge_clusters(
    coordinates: np.ndarray,
    labels: np.ndarray,
    *,
    target: int,
) -> np.ndarray:
    unique = np.unique(labels)
    if target < 1 or unique.size <= target:
        return labels
    if target == 1:
        return np.zeros(labels.size, dtype=int)
    centroids = np.vstack(
        [coordinates[labels == cluster].mean(axis=0) for cluster in unique]
    )
    tree = linkage(centroids, method="complete")
    merged = fcluster(tree, t=target, criterion="maxclust") - 1
    lookup = {
        int(cluster): int(merged[index])
        for index, cluster in enumerate(unique)
    }
    return np.asarray([lookup[int(cluster)] for cluster in labels], dtype=int)


def _reassign_small_clusters(
    coordinates: np.ndarray,
    labels: np.ndarray,
    *,
    min_size: int,
    knn_assign: int,
) -> np.ndarray:
    result = labels.copy()
    if min_size <= 1:
        return result
    for cluster in np.unique(labels):
        target = result == cluster
        if int(target.sum()) >= min_size:
            continue
        source = ~target
        if not np.any(source):
            continue
        result[target] = _nearest_majority_labels(
            coordinates,
            result,
            source=source,
            target=target,
            knn_assign=knn_assign,
        )
    return result


def _filter_biased_clusters(
    coordinates: np.ndarray,
    labels: np.ndarray,
    bias_values: np.ndarray,
    *,
    seed: int,
    knn_assign: int,
    n_permutations: int = 500,
    bias_cluster_proportion: float = 0.01,
    bias_quantiles: tuple[float, float] = (0.05, 0.95),
    bias_enrich: float = 10.0,
    bias_proportion: float = 0.5,
    bias_pval: float = 0.05,
) -> np.ndarray:
    result = labels.copy()
    n_cells = result.size
    if n_cells == 0 or bias_values.size != n_cells:
        return result
    rng = np.random.default_rng(int(seed))
    quantiles = np.trunc(rankdata(bias_values, method="average")) / n_cells
    upper_q = max(bias_quantiles)
    lower_q = min(bias_quantiles)
    for cluster, count in zip(*np.unique(result, return_counts=True)):
        if count / n_cells >= bias_cluster_proportion:
            continue
        target = result == cluster
        source = ~target
        if not np.any(source):
            continue
        target_values = quantiles[target]
        background = quantiles[source]
        draws = n_permutations * target_values.size
        sampled = rng.choice(
            background,
            size=draws,
            replace=draws > background.size,
        ).reshape(n_permutations, target_values.size)
        n_upper = np.sum(sampled >= upper_q, axis=1)
        n_lower = np.sum(sampled <= lower_q, axis=1)
        observed_upper = int(np.sum(target_values >= upper_q))
        observed_lower = int(np.sum(target_values <= lower_q))
        p_upper = max(int(np.sum(observed_upper < n_upper)) * 2, 1) / n_permutations
        p_lower = max(int(np.sum(observed_lower < n_lower)) * 2, 1) / n_permutations
        enrich_upper = observed_upper / max(float(np.median(n_upper)), 1.0)
        enrich_lower = observed_lower / max(float(np.median(n_lower)), 1.0)
        if enrich_upper > enrich_lower:
            enrichment = enrich_upper
            pvalue = min(p_upper, 1.0)
            proportion = observed_upper / target_values.size
        else:
            enrichment = enrich_lower
            pvalue = min(p_lower, 1.0)
            proportion = observed_lower / target_values.size
        if (
            enrichment > bias_enrich
            and proportion > bias_proportion
            and pvalue <= bias_pval
        ):
            result[target] = _nearest_majority_labels(
                coordinates,
                result,
                source=source,
                target=target,
                knn_assign=knn_assign,
            )
    return result


def _nearest_majority_labels(
    coordinates: np.ndarray,
    labels: np.ndarray,
    *,
    source: np.ndarray,
    target: np.ndarray,
    knn_assign: int,
) -> np.ndarray:
    source_labels = labels[source]
    k = min(int(knn_assign), source_labels.size)
    model = NearestNeighbors(
        n_neighbors=k,
        metric="euclidean",
    ).fit(coordinates[source])
    _, neighbors = model.kneighbors(coordinates[target])
    assigned = np.empty(int(target.sum()), dtype=labels.dtype)
    for row, neighbor_rows in enumerate(neighbors):
        neighbor_labels = source_labels[neighbor_rows]
        values, counts = np.unique(neighbor_labels, return_counts=True)
        assigned[row] = values[int(np.argmax(counts))]
    return assigned


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    values, inverse = np.unique(labels, return_inverse=True)
    del values
    return inverse.astype(int)


__all__ = ["add_iterative_lsi"]
