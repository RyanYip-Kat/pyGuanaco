"""AnnData-native MAGIC diffusion imputation for scATAC matrices."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from ..utils.atac import resolve_reduced_dims
from ._common import as_csr, require_shape, resolve_cell_feature_matrix


def add_impute_weights(
    adata: ad.AnnData,
    reduced_dims: str = "IterativeLSI",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float | None = 0.75,
    *,
    td: int = 3,
    ka: int = 4,
    k: int = 15,
    epsilon: float = 1.0,
    name: str = "MAGIC",
    seed: int = 1,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Build a global sparse MAGIC transition matrix in ``adata.obsp``."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    weight_key = f"{name}_weights"
    if weight_key in adata.obsp and not force:
        return adata
    if td < 1 or k < 2 or epsilon <= 0:
        raise ValueError("td and k must be positive and epsilon must be > 0")
    if ka < 0:
        raise ValueError("ka must be non-negative")

    coordinates = resolve_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=dims_to_use,
        scale_dims=scale_dims,
        cor_cutoff=cor_cutoff,
    )
    n_cells = coordinates.shape[0]
    if n_cells < 3:
        raise ValueError("MAGIC weights require at least three cells")
    k_use = min(int(k), n_cells - 1)
    ka_use = min(int(ka), k_use)

    tree = NearestNeighbors(
        n_neighbors=min(k_use + 1, n_cells),
        metric="euclidean",
    )
    tree.fit(coordinates)
    distances, neighbors = tree.kneighbors(coordinates)
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for row in range(n_cells):
        mask = neighbors[row] != row
        neighbor_row = neighbors[row][mask][:k_use]
        distance_row = distances[row][mask][:k_use].astype(float)
        if neighbor_row.size == 0:
            continue
        if ka_use > 0 and ka_use <= distance_row.size:
            reference = max(float(distance_row[ka_use - 1]), 1e-12)
            distance_row = distance_row / reference
        affinity = np.exp(-((distance_row / float(epsilon)) ** 2))
        rows.extend([row] * neighbor_row.size)
        cols.extend(int(value) for value in neighbor_row)
        values.extend(float(value) for value in affinity)

    affinity = sparse.csr_matrix(
        (values, (rows, cols)),
        shape=(n_cells, n_cells),
    )
    affinity = affinity.maximum(affinity.T).tocsr()
    row_sums = np.asarray(affinity.sum(axis=1)).ravel().astype(float)
    if np.any(row_sums <= 0):
        raise ValueError("MAGIC affinity graph contains isolated cells")
    weights = sparse.diags(1.0 / row_sums) @ affinity
    weights = sparse.csr_matrix(weights)

    adata.obsp[weight_key] = weights
    adata.uns[f"{name}_params"] = {
        "reduced_dims": str(reduced_dims),
        "dims_to_use": np.asarray(
            dims_to_use if dims_to_use is not None else [], dtype=np.int32
        ),
        "td": int(td),
        "ka": int(ka_use),
        "k": int(k_use),
        "epsilon": float(epsilon),
        "seed": int(seed),
        "n_cells": int(n_cells),
    }
    if verbose:
        print(
            f"Stored MAGIC weights in adata.obsp[{weight_key!r}] "
            f"with {weights.nnz} non-zero entries"
        )
    return adata


def get_impute_weights(
    adata: ad.AnnData,
    name: str = "MAGIC",
) -> sparse.csr_matrix:
    """Return stored MAGIC transition weights."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    key = f"{name}_weights"
    if key not in adata.obsp:
        raise KeyError(
            f"Imputation weights {key!r} not found. Run add_impute_weights() first."
        )
    return sparse.csr_matrix(adata.obsp[key])


def impute_matrix(
    matrix: sparse.spmatrix | np.ndarray,
    weights: sparse.spmatrix,
    *,
    td: int = 3,
    feature_axis: Literal["rows", "columns"] = "rows",
) -> sparse.spmatrix | np.ndarray:
    """Apply ``W**td`` diffusion to a feature-by-cell or cell-by-feature matrix."""
    if td < 0:
        raise ValueError("td must be non-negative")
    weight_matrix = sparse.csr_matrix(weights)
    if weight_matrix.ndim != 2 or weight_matrix.shape[0] != weight_matrix.shape[1]:
        raise ValueError("weights must be a square sparse matrix")
    if feature_axis not in {"rows", "columns"}:
        raise ValueError("feature_axis must be 'rows' or 'columns'")
    n_cells = weight_matrix.shape[0]
    shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    if feature_axis == "rows":
        if len(shape) != 2 or shape[1] != n_cells:
            raise ValueError(
                f"matrix with features x cells must have {n_cells} columns, got {shape}"
            )
        values: sparse.spmatrix | np.ndarray = (
            sparse.csr_matrix(matrix).T.tocsr()
            if sparse.issparse(matrix)
            else np.asarray(matrix, dtype=float).T
        )
    else:
        if len(shape) != 2 or shape[0] != n_cells:
            raise ValueError(
                f"matrix with cells x features must have {n_cells} rows, got {shape}"
            )
        values = (
            sparse.csr_matrix(matrix)
            if sparse.issparse(matrix)
            else np.asarray(matrix, dtype=float)
        )

    result: Any = values
    for _ in range(int(td)):
        result = weight_matrix @ result
    if sparse.issparse(result):
        result = result.tocsr()
    else:
        result = np.asarray(result, dtype=float)
    return result.T if feature_axis == "rows" else result


def impute_gene_scores(
    adata: ad.AnnData,
    matrix_name: str = "GeneScoreMatrix",
    weights_name: str = "MAGIC",
    *,
    output_name: str | None = None,
    td: int | None = None,
    store: bool = True,
    force: bool = False,
    verbose: bool = False,
) -> sparse.spmatrix | np.ndarray:
    """Impute a gene-score matrix and optionally store it in ``obsm``."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    weights = get_impute_weights(adata, weights_name)
    params = adata.uns.get(f"{weights_name}_params", {})
    if not isinstance(params, Mapping):
        params = {}
    resolved_td = int(td if td is not None else params.get("td", 3))
    matrix, names, resolved_key = resolve_cell_feature_matrix(adata, matrix_name)
    require_shape(
        matrix,
        n_cells=adata.n_obs,
        n_features=len(names),
        label=f"Matrix {matrix_name!r}",
    )
    if not sparse.issparse(matrix):
        matrix = sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    else:
        matrix = sparse.csr_matrix(matrix)
    result = matrix
    for _ in range(resolved_td):
        result = weights @ result
    if sparse.issparse(result):
        result = result.tocsr()
    else:
        result = np.asarray(result, dtype=float)

    output_key = (
        output_name
        if output_name is not None
        else (
            resolved_key
            if resolved_key.endswith("_imputed")
            else f"{resolved_key}_imputed"
        )
    )
    if store:
        adata.obsm[output_key] = result
        adata.uns[f"{output_key}_names"] = np.asarray(
            [str(name) for name in names],
            dtype=str,
        )
        adata.uns[f"{output_key}_params"] = {
            "source_matrix": str(resolved_key),
            "weights": str(weights_name),
            "td": int(resolved_td),
            "n_cells": int(adata.n_obs),
            "n_features": int(len(names)),
        }
    if verbose:
        print(
            f"Imputed {resolved_key!r} with W^{resolved_td} and stored "
            f"{output_key!r} in adata.obsm"
        )
    return result


__all__ = [
    "add_impute_weights",
    "get_impute_weights",
    "impute_gene_scores",
    "impute_matrix",
]
