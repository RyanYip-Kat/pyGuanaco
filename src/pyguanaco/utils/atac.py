"""Private AnnData helpers shared by the scATAC analysis subpackages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


class AtacDataError(ValueError):
    """Raised when an AnnData object does not satisfy a scATAC contract."""


def require_atac_anndata(adata: Any) -> ad.AnnData:
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise AtacDataError("AnnData object is empty")
    return adata


def resolve_atac_matrix(
    adata: ad.AnnData,
    use_matrix: str | None = "PeakMatrix",
    *,
    dense: bool = False,
    binarize: bool = False,
) -> tuple[sparse.spmatrix | np.ndarray, pd.Index]:
    """Resolve a cells x features scATAC matrix and aligned feature names."""
    require_atac_anndata(adata)
    requested = "X" if use_matrix in (None, "", "X", "PeakMatrix", "peakmatrix") else str(use_matrix)

    if requested in adata.layers:
        matrix = adata.layers[requested]
        feature_names = adata.var_names.copy()
    elif requested in {"MotifMatrix", "motifmatrix", "DeviationsMatrix", "deviationsmatrix"}:
        base = "MotifMatrix" if requested.lower() == "motifmatrix" else "DeviationsMatrix"
        candidate_keys = (
            ("MotifMatrix_z", "MotifMatrix_deviations")
            if base == "MotifMatrix"
            else (
                "DeviationsMatrix_deviations",
                "MotifMatrix_deviations",
                "DeviationsMatrix_z",
                "MotifMatrix_z",
            )
        )
        obsm_key = next((key for key in candidate_keys if key in adata.obsm), None)
        if obsm_key is None:
            raise AtacDataError(
                f"Matrix {use_matrix!r} was not found in layers or obsm; "
                f"available layers={list(adata.layers.keys())}, "
                f"obsm={list(adata.obsm.keys())}"
            )
        matrix = adata.obsm[obsm_key]
        names = np.asarray(adata.uns.get(f"{base}_names", []), dtype=str)
        matrix_shape = getattr(matrix, "shape", np.asarray(matrix).shape)
        if names.size and names.size != matrix_shape[1]:
            names = np.asarray([], dtype=str)
        feature_names = (
            pd.Index(names)
            if names.size
            else pd.Index([f"feature_{index}" for index in range(matrix_shape[1])])
        )
    elif requested == "X":
        matrix = adata.X
        feature_names = adata.var_names.copy()
    else:
        available = ["X", "PeakMatrix", *[str(key) for key in adata.layers.keys()]]
        if any(
            str(key).lower().startswith(("motifmatrix", "deviationsmatrix"))
            for key in adata.obsm
        ):
            available.extend(["MotifMatrix", "DeviationsMatrix"])
        raise AtacDataError(
            f"Unknown scATAC matrix {use_matrix!r}; available: {available}"
        )

    matrix_shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    if len(matrix_shape) != 2 or matrix_shape[0] != adata.n_obs:
        raise AtacDataError(
            f"scATAC matrix must have shape ({adata.n_obs}, n_features); "
            f"got {matrix_shape}"
        )
    if len(feature_names) != matrix_shape[1]:
        raise AtacDataError(
            f"Feature names ({len(feature_names)}) do not match matrix columns "
            f"({matrix_shape[1]})"
        )

    if sparse.issparse(matrix):
        result: sparse.spmatrix = sparse.csr_matrix(matrix, copy=True)
        if binarize:
            result = result.copy()
            result.data = (result.data > 0).astype(result.dtype)
            result.eliminate_zeros()
        if dense:
            return result.toarray(), feature_names
        return result, feature_names

    result_dense = np.asarray(matrix)
    if binarize:
        result_dense = (result_dense > 0).astype(float)
    return (result_dense.copy() if not dense else result_dense), feature_names


def resolve_embedding(
    adata: ad.AnnData,
    embedding: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return a 2-D cell embedding and its obsm key."""
    require_atac_anndata(adata)
    candidates: list[str]
    if embedding is None:
        candidates = ["X_umap", "UMAP", "umap", "X_tsne", "TSNE", "tsne"]
    elif embedding in adata.obsm:
        candidates = [embedding]
    else:
        candidates = [embedding, f"X_{embedding.lower()}", f"X_{embedding}"]

    key = next((candidate for candidate in candidates if candidate in adata.obsm), None)
    if key is None:
        raise AtacDataError(
            f"Embedding {embedding!r} not found in obsm; "
            f"available: {list(adata.obsm.keys())}"
        )
    coords = np.asarray(adata.obsm[key], dtype=float)
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs:
        raise AtacDataError(
            f"Embedding {key!r} must have shape ({adata.n_obs}, d), got {coords.shape}"
        )
    return coords, key


def resolve_reduced_dims(
    adata: ad.AnnData,
    name: str,
    dims_to_use: Sequence[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float | None = None,
) -> np.ndarray:
    """Resolve and optionally filter/scale reduced dimensions from ``obsm``."""
    require_atac_anndata(adata)
    if name not in adata.obsm:
        raise AtacDataError(
            f"Reduced dimensions {name!r} not found in obsm; "
            f"available: {list(adata.obsm.keys())}"
        )
    matrix = np.asarray(adata.obsm[name], dtype=float)
    full_width = matrix.shape[1] if matrix.ndim == 2 else 0
    if matrix.ndim != 2 or matrix.shape[0] != adata.n_obs:
        raise AtacDataError(
            f"Reduced dimensions {name!r} must have shape ({adata.n_obs}, d), "
            f"got {matrix.shape}"
        )

    if dims_to_use is not None:
        indices = np.asarray(list(dims_to_use), dtype=int)
        if indices.ndim != 1 or indices.size == 0:
            raise AtacDataError("dims_to_use must contain at least one index")
        if np.any(indices < 0) or np.any(indices >= matrix.shape[1]):
            raise AtacDataError(
                f"dims_to_use must be 0-based indices in [0, {matrix.shape[1] - 1}]"
            )
        if len(set(indices.tolist())) != len(indices):
            raise AtacDataError("dims_to_use must not contain duplicates")
        matrix = matrix[:, indices]
        original_indices = indices
    else:
        original_indices = np.arange(matrix.shape[1], dtype=int)

    params = adata.uns.get(f"{name}_params", {})
    if not isinstance(params, dict):
        params = {}
    if scale_dims is None:
        scale_dims = bool(params.get("scaleDims", False))

    depth_correlations = adata.uns.get(f"{name}_depth_correlations")
    if cor_cutoff is not None and depth_correlations is not None:
        correlation_array = np.asarray(depth_correlations, dtype=float)
        correlations = np.zeros(matrix.shape[1], dtype=float)
        if correlation_array.ndim == 2:
            row = 1 if scale_dims and correlation_array.shape[0] > 1 else 0
            full = correlation_array[row]
            if full.shape[0] == full_width:
                correlations = full[original_indices]
            elif full.shape[0] == matrix.shape[1]:
                correlations = full
        elif correlation_array.ndim == 1:
            if correlation_array.shape[0] == full_width:
                correlations = correlation_array[original_indices]
            elif correlation_array.shape[0] == matrix.shape[1]:
                correlations = correlation_array
        keep = np.abs(correlations) <= float(cor_cutoff)
        matrix = matrix[:, keep]
        if matrix.shape[1] == 0:
            raise AtacDataError(
                f"All dimensions exceeded cor_cutoff={cor_cutoff} for {name!r}"
            )

    if scale_dims:
        matrix = matrix.copy()
        matrix -= matrix.mean(axis=0, keepdims=True)
        sd = matrix.std(axis=0, ddof=1, keepdims=True)
        sd[sd == 0] = 1.0
        matrix /= sd
    return matrix


def ordered_observed_levels(series: pd.Series) -> list[Any]:
    """Return non-missing observed levels, preserving categorical order."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


__all__ = [
    "AtacDataError",
    "ordered_observed_levels",
    "require_atac_anndata",
    "resolve_atac_matrix",
    "resolve_embedding",
    "resolve_reduced_dims",
]
