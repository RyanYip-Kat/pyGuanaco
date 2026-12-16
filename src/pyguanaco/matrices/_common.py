"""Shared AnnData matrix resolution for the matrices subpackage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def resolve_cell_feature_matrix(
    adata: ad.AnnData,
    matrix_name: str | None = "X",
    *,
    assay: str | None = None,
) -> tuple[sparse.spmatrix | np.ndarray, pd.Index, str]:
    """Resolve a cells x features matrix from X, layers, or obsm."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    requested = "X" if matrix_name is None else str(matrix_name)
    lower = requested.lower()

    if lower in {"motifmatrix", "motifmatrix_z"} and assay != "deviations":
        key = "MotifMatrix_z"
        if key not in adata.obsm:
            raise KeyError("obsm['MotifMatrix_z'] is not available")
        matrix = adata.obsm[key]
        names = _obsm_feature_names(adata, key, fallback="MotifMatrix_names")
        return matrix, names, key
    if lower in {"motifmatrix_deviations", "deviationsmatrix", "motifmatrix"}:
        key = "MotifMatrix_deviations"
        if key not in adata.obsm:
            raise KeyError("obsm['MotifMatrix_deviations'] is not available")
        matrix = adata.obsm[key]
        names = _obsm_feature_names(adata, key, fallback="MotifMatrix_names")
        return matrix, names, key

    if requested in adata.obsm:
        matrix = adata.obsm[requested]
        names = _obsm_feature_names(adata, requested)
        return matrix, names, requested
    if requested in adata.layers:
        return adata.layers[requested], adata.var_names.copy(), requested
    if lower == "peakmatrix" and "PeakMatrix" in adata.layers:
        return adata.layers["PeakMatrix"], adata.var_names.copy(), "PeakMatrix"
    if lower in {"x", "peakmatrix", "tilematrix"}:
        return adata.X, adata.var_names.copy(), "X"

    raise KeyError(
        f"Matrix {matrix_name!r} not found in X, layers, or obsm; "
        f"layers={list(adata.layers.keys())}, obsm={list(adata.obsm.keys())}"
    )


def _obsm_feature_names(
    adata: ad.AnnData,
    key: str,
    *,
    fallback: str | None = None,
) -> pd.Index:
    candidates = [
        f"{key}_names",
        f"{key}_genes",
        f"{key}_features",
    ]
    if key.endswith("_imputed"):
        candidates.append(f"{key[:-8]}_names")
    if fallback is not None:
        candidates.append(fallback)
    candidates.append("gene_score_varnames")
    for option in candidates:
        value = adata.uns.get(option)
        if value is None:
            continue
        names = [str(item) for item in np.asarray(value, dtype=str).tolist()]
        if names:
            return pd.Index(names)
    shape = getattr(adata.obsm[key], "shape", np.asarray(adata.obsm[key]).shape)
    return pd.Index([f"feature_{index}" for index in range(shape[1])])


def require_shape(
    matrix: sparse.spmatrix | np.ndarray,
    *,
    n_cells: int,
    n_features: int,
    label: str,
) -> None:
    shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    if len(shape) != 2 or shape != (n_cells, n_features):
        raise ValueError(
            f"{label} must have shape ({n_cells}, {n_features}), got {shape}"
        )


def as_csr(matrix: sparse.spmatrix | np.ndarray) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        return sparse.csr_matrix(matrix)
    return sparse.csr_matrix(np.asarray(matrix))


__all__ = [
    "as_csr",
    "require_shape",
    "resolve_cell_feature_matrix",
]
