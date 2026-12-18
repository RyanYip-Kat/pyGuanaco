"""AnnData-native GeneIntegrationMatrix construction from scRNA and scATAC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..matrices._common import as_csr, require_shape, resolve_cell_feature_matrix
from ..matrices.imputation import (
    add_impute_weights,
    get_impute_weights,
)
from ..utils.atac import ordered_observed_levels
from .cca import canonical_correlation_analysis, mutual_knn_anchor_weights


def add_gene_integration_matrix(
    atac_adata: ad.AnnData,
    rna_adata: ad.AnnData,
    *,
    use_matrix: str = "GeneScoreMatrix",
    matrix_name: str = "GeneIntegrationMatrix",
    reduced_dims: str = "X_lsi",
    group_rna: str | None = "agg",
    group_atac: str | None = None,
    group_list: Any = None,
    sample_cells_atac: int | None = 10_000,
    sample_cells_rna: int | None = 10_000,
    n_genes: int = 2_000,
    use_imputation: bool = True,
    scale_to: float = 10_000.0,
    genes_use: Sequence[str] | None = None,
    name_cell: str = "predictedCell",
    name_group: str = "predictedGroup",
    name_score: str = "predictedScore",
    k_anchor: int = 5,
    n_components: int = 30,
    seed: int = 1,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Integrate scRNA reference expression onto scATAC cells.

    RNA counts are normalized to ``scale_to`` and log-transformed. Variable
    genes are selected on the RNA/ATAC overlap, CCA creates joint canonical
    coordinates, mutual-kNN anchors transfer cell identity and group labels,
    and anchor-weighted RNA log-normalized expression is converted back with
    ``expm1`` and normalized per ATAC cell to ``scale_to``. The resulting
    ArchR-style ``NormCounts`` matrix is stored in
    ``atac_adata.obsm[matrix_name]``.
    """
    if not isinstance(atac_adata, ad.AnnData):
        raise TypeError("atac_adata must be an AnnData object")
    if not isinstance(rna_adata, ad.AnnData):
        raise TypeError("rna_adata must be an AnnData object")
    if matrix_name in atac_adata.obsm and not force:
        return atac_adata
    if int(n_genes) < 1:
        raise ValueError("n_genes must be at least 1")
    if int(n_components) < 1:
        raise ValueError("n_components must be at least 1")
    if int(k_anchor) < 1:
        raise ValueError("k_anchor must be at least 1")
    if float(scale_to) <= 0:
        raise ValueError("scale_to must be positive")
    for label, value in (
        ("sample_cells_atac", sample_cells_atac),
        ("sample_cells_rna", sample_cells_rna),
    ):
        if value is not None and int(value) < 1:
            raise ValueError(f"{label} must be at least 1 or None")
    if atac_adata.n_obs < 2 or rna_adata.n_obs < 2:
        raise ValueError("RNA-ATAC integration requires at least two cells per modality")

    rna_counts, counts_source = _resolve_rna_counts(rna_adata)
    rna_log = _normalize_rna_log(rna_counts, scale_to=float(scale_to))
    atac_matrix, atac_names, resolved_atac_matrix = resolve_cell_feature_matrix(
        atac_adata,
        use_matrix,
    )
    require_shape(
        atac_matrix,
        n_cells=atac_adata.n_obs,
        n_features=len(atac_names),
        label=f"ATAC matrix {use_matrix!r}",
    )

    output_pairs = _overlapping_gene_pairs(
        [str(name) for name in atac_names],
        [str(name) for name in rna_adata.var_names],
    )
    if len(output_pairs) < 2:
        raise ValueError(
            "At least two overlapping genes are required between the ATAC "
            "matrix and RNA var_names"
        )
    output_genes = [pair[2] for pair in output_pairs]
    output_atac_columns = [pair[0] for pair in output_pairs]
    output_rna_columns = [pair[1] for pair in output_pairs]

    selected_positions = _select_integration_features(
        rna_log,
        output_rna_columns=output_rna_columns,
        output_genes=output_genes,
        n_genes=int(n_genes),
        genes_use=genes_use,
    )
    selected_atac_columns = [
        output_atac_columns[position] for position in selected_positions
    ]
    selected_rna_columns = [
        output_rna_columns[position] for position in selected_positions
    ]

    weights, td = _resolve_imputation(
        atac_adata,
        use_imputation=bool(use_imputation),
        reduced_dims=reduced_dims,
        verbose=bool(verbose),
    )
    atac_features = _subset_columns(atac_matrix, selected_atac_columns)
    if weights is not None:
        atac_features = _apply_weights(
            atac_features,
            weights=weights,
            td=td,
        )
    atac_log = _log1p_matrix(atac_features)

    rna_groups, rna_group_order = _resolve_groups(
        rna_adata,
        column=group_rna,
        default_label="RNA",
    )
    atac_groups = (
        _resolve_group_values(atac_adata, group_atac)
        if group_atac is not None
        else None
    )
    blocks = _build_integration_blocks(
        atac_adata,
        rna_adata,
        group_list=group_list,
        atac_groups=atac_groups,
        rna_groups=rna_groups,
        sample_cells_atac=sample_cells_atac,
        sample_cells_rna=sample_cells_rna,
        seed=int(seed),
    )

    n_atac = atac_adata.n_obs
    n_output = len(output_genes)
    predicted_cell = np.full(n_atac, "", dtype=object)
    predicted_group = np.full(n_atac, "", dtype=object)
    predicted_score = np.zeros(n_atac, dtype=np.float64)
    matrix_rows: list[np.ndarray] = []
    matrix_cols: list[np.ndarray] = []
    matrix_values: list[np.ndarray] = []

    rna_log_features = _subset_columns(rna_log, selected_rna_columns)
    rna_log_output = _subset_columns(rna_log, output_rna_columns)
    rna_block_group_codes = {
        str(label): index for index, label in enumerate(rna_group_order)
    }
    all_rna_group_codes = np.asarray(
        [rna_block_group_codes[str(label)] for label in rna_groups],
        dtype=np.int64,
    )

    for block_name, atac_indices, rna_indices in blocks:
        atac_block = _dense_block(atac_log, atac_indices)
        rna_block = _dense_block(rna_log_features, rna_indices)
        if atac_block.shape[0] < 2 or rna_block.shape[0] < 2:
            raise ValueError(
                f"Integration block {block_name!r} must contain at least two "
                "ATAC and two RNA cells"
            )
        cca = canonical_correlation_analysis(
            rna_block,
            atac_block,
            n_components=int(n_components),
            seed=int(seed),
        )
        anchor_weights = mutual_knn_anchor_weights(
            cca.rna_coordinates,
            cca.atac_coordinates,
            k_anchor=int(k_anchor),
        )

        sampled_groups = all_rna_group_codes[rna_indices]
        group_onehot = sparse.csr_matrix(
            (
                np.ones(len(rna_indices), dtype=np.float64),
                (np.arange(len(rna_indices)), sampled_groups),
            ),
            shape=(len(rna_indices), len(rna_group_order)),
        )
        group_weights = np.asarray(
            (anchor_weights @ group_onehot).toarray(),
            dtype=np.float64,
        )
        group_totals = group_weights.sum(axis=1)
        selected_group_codes = np.argmax(group_weights, axis=1)
        scores = np.divide(
            group_weights[np.arange(len(atac_indices)), selected_group_codes],
            group_totals,
            out=np.zeros(len(atac_indices), dtype=np.float64),
            where=group_totals > 0,
        )
        nearest_rna_positions = np.asarray(
            anchor_weights.argmax(axis=1)
        ).ravel().astype(np.int64)
        transferred_cells = rna_adata.obs_names[
            rna_indices[nearest_rna_positions]
        ].astype(str).to_numpy()
        transferred_groups = np.asarray(rna_group_order, dtype=object)[
            selected_group_codes
        ]
        predicted_cell[atac_indices] = transferred_cells
        predicted_group[atac_indices] = transferred_groups
        predicted_score[atac_indices] = scores

        rna_reference = sparse.csr_matrix(
            rna_log_output[rna_indices, :],
            dtype=np.float64,
        )
        predicted_log = sparse.csr_matrix(
            anchor_weights @ rna_reference,
            dtype=np.float64,
        )
        predicted_log.sum_duplicates()
        predicted_log.eliminate_zeros()
        predicted = _back_transform_and_normalize_transfer(
            predicted_log,
            scale_to=float(scale_to),
        )
        coordinates = predicted.tocoo()
        if coordinates.nnz:
            matrix_rows.append(atac_indices[coordinates.row])
            matrix_cols.append(coordinates.col)
            matrix_values.append(coordinates.data)

    if matrix_rows:
        integration_matrix = sparse.coo_matrix(
            (
                np.concatenate(matrix_values),
                (
                    np.concatenate(matrix_rows),
                    np.concatenate(matrix_cols),
                ),
            ),
            shape=(n_atac, n_output),
            dtype=np.float64,
        ).tocsr()
        integration_matrix.sum_duplicates()
    else:
        integration_matrix = sparse.csr_matrix(
            (n_atac, n_output),
            dtype=np.float64,
        )

    atac_adata.obsm[matrix_name] = integration_matrix
    atac_adata.uns[f"{matrix_name}_names"] = np.asarray(output_genes, dtype=str)
    gene_ids = _resolve_gene_ids(rna_adata, output_rna_columns, output_genes)
    atac_adata.uns[f"{matrix_name}_gene_ids"] = np.asarray(gene_ids, dtype=str)
    group_categories = list(dict.fromkeys(str(value) for value in rna_group_order))
    atac_adata.obs[name_cell] = predicted_cell.astype(str)
    atac_adata.obs[name_group] = pd.Categorical(
        predicted_group.astype(str),
        categories=group_categories,
    )
    atac_adata.obs[name_score] = predicted_score.astype(np.float64)
    atac_adata.uns[f"{matrix_name}_params"] = {
        "method": "CCA",
        "use_matrix": str(resolved_atac_matrix),
        "rna_counts": str(counts_source),
        "reduced_dims": str(reduced_dims),
        "group_rna": "" if group_rna is None else str(group_rna),
        "group_atac": "" if group_atac is None else str(group_atac),
        "n_cells": int(n_atac),
        "n_genes": len(selected_positions),
        "requested_n_genes": int(n_genes),
        "n_output_genes": int(n_output),
        "use_imputation": bool(use_imputation),
        "td": int(td),
        "scale_to": float(scale_to),
        "rna_normalization": "LogNormalize",
        "output_space": "norm_counts",
        "seed": int(seed),
        "n_components": int(n_components),
        "k_anchor": int(k_anchor),
        "n_blocks": len(blocks),
        "block_names": np.asarray([block[0] for block in blocks], dtype=str),
    }
    if verbose:
        print(
            f"Stored {matrix_name!r} in adata.obsm with shape "
            f"({n_atac}, {n_output}) using {len(selected_positions)} CCA genes "
            f"and {len(blocks)} integration block(s)"
        )
    return atac_adata


def get_gene_integration_matrix(
    adata: ad.AnnData,
    genes: Sequence[str] | str | None = None,
    *,
    matrix_name: str = "GeneIntegrationMatrix",
) -> pd.DataFrame:
    """Return an integrated gene matrix as a cells-by-genes DataFrame."""
    matrix, available, resolved_key = resolve_cell_feature_matrix(
        adata,
        matrix_name,
    )
    require_shape(
        matrix,
        n_cells=adata.n_obs,
        n_features=len(available),
        label=f"Matrix {matrix_name!r}",
    )
    names = [str(name) for name in available]
    if genes is None:
        selected_names = names
        indices = list(range(len(names)))
    else:
        requested = [genes] if isinstance(genes, str) else list(genes)
        lookup: dict[str, int] = {}
        for index, name in enumerate(names):
            lookup.setdefault(name, index)
        missing = [str(gene) for gene in requested if str(gene) not in lookup]
        if missing:
            raise KeyError(
                f"Genes {missing} were not found in matrix {resolved_key!r}"
            )
        selected_names = [str(gene) for gene in requested]
        indices = [lookup[name] for name in selected_names]

    if sparse.issparse(matrix):
        dense = matrix[:, indices].toarray()
    else:
        dense = np.asarray(matrix, dtype=np.float64)[:, indices]
    return pd.DataFrame(
        np.asarray(dense, dtype=np.float64),
        index=adata.obs_names.copy(),
        columns=selected_names,
    )


def _resolve_rna_counts(
    rna_adata: ad.AnnData,
) -> tuple[sparse.csr_matrix, str]:
    if "counts" in rna_adata.layers:
        source = rna_adata.layers["counts"]
        source_name = "layers['counts']"
    else:
        source = rna_adata.X
        source_name = "X"
    matrix = as_csr(source).astype(np.float64)
    if matrix.data.size:
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"RNA {source_name} contains non-finite values")
        if np.any(matrix.data < 0):
            raise ValueError(
                f"RNA {source_name} contains negative values. Provide raw "
                "non-negative counts in rna_adata.layers['counts'] before "
                "scRNA-scATAC integration."
            )
    return matrix, source_name


def _normalize_rna_log(
    counts: sparse.csr_matrix,
    *,
    scale_to: float,
) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    factors = np.divide(
        float(scale_to),
        totals,
        out=np.zeros_like(totals, dtype=np.float64),
        where=totals > 0,
    )
    normalized = sparse.csr_matrix(sparse.diags(factors) @ counts)
    normalized.data = np.log1p(normalized.data)
    return normalized


def _back_transform_and_normalize_transfer(
    predicted_log: sparse.csr_matrix,
    *,
    scale_to: float,
) -> sparse.csr_matrix:
    """Match ArchR's expm1 back-transform and column normalization.

    ArchR transfers reference RNA data in log-normalized space, converts the
    result back to counts with ``exp(x) - 1``, and calls ``.normalizeCols``
    before storing the matrix as ``NormCounts``.
    """
    counts = sparse.csr_matrix(predicted_log, dtype=np.float64, copy=True)
    counts.data = np.expm1(np.maximum(counts.data, 0.0))
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    factors = np.divide(
        float(scale_to),
        totals,
        out=np.zeros_like(totals, dtype=np.float64),
        where=totals > 0,
    )
    normalized = sparse.csr_matrix(sparse.diags(factors) @ counts)
    normalized.eliminate_zeros()
    return normalized


def _overlapping_gene_pairs(
    atac_names: Sequence[str],
    rna_names: Sequence[str],
) -> list[tuple[int, int, str]]:
    rna_lookup: dict[str, int] = {}
    for index, name in enumerate(rna_names):
        rna_lookup.setdefault(name, index)
    pairs: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for atac_index, name in enumerate(atac_names):
        if name in seen or name not in rna_lookup:
            continue
        seen.add(name)
        pairs.append((atac_index, rna_lookup[name], name))
    return pairs


def _select_integration_features(
    rna_log: sparse.csr_matrix,
    *,
    output_rna_columns: Sequence[int],
    output_genes: Sequence[str],
    n_genes: int,
    genes_use: Sequence[str] | None,
) -> list[int]:
    if genes_use is not None:
        requested = (
            [genes_use] if isinstance(genes_use, str) else list(genes_use)
        )
        lookup = {gene: index for index, gene in enumerate(output_genes)}
        missing = [str(gene) for gene in requested if str(gene) not in lookup]
        if missing:
            raise KeyError(
                f"genes_use entries were not found in the RNA/ATAC overlap: {missing}"
            )
        selected = {lookup[str(gene)] for gene in requested}
        if not selected:
            raise ValueError("genes_use must contain at least one overlapping gene")
        return sorted(selected)

    if n_genes >= len(output_genes):
        return list(range(len(output_genes)))
    subset = sparse.csr_matrix(
        rna_log[:, list(output_rna_columns)],
        dtype=np.float64,
    )
    n_cells = subset.shape[0]
    means = np.asarray(subset.mean(axis=0)).ravel().astype(np.float64)
    squared = subset.copy()
    squared.data = np.square(squared.data)
    mean_squares = np.asarray(squared.mean(axis=0)).ravel().astype(np.float64)
    variances = np.maximum(mean_squares - np.square(means), 0.0)
    if n_cells > 1:
        variances *= n_cells / (n_cells - 1.0)

    valid = (means > 0) & (variances > 0)
    scores = np.full(len(output_genes), -np.inf, dtype=np.float64)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size:
        sorted_indices = valid_indices[
            np.argsort(means[valid_indices], kind="mergesort")
        ]
        n_bins = min(20, max(2, int(np.sqrt(len(sorted_indices)))))
        for bin_indices in np.array_split(sorted_indices, n_bins):
            if bin_indices.size == 0:
                continue
            log_variances = np.log10(variances[bin_indices] + 1.0)
            scores[bin_indices] = log_variances - np.median(log_variances)

    ranked = sorted(
        range(len(output_genes)),
        key=lambda index: (
            -float(scores[index]),
            -float(variances[index]),
            index,
        ),
    )
    return sorted(ranked[: int(n_genes)])


def _resolve_imputation(
    atac_adata: ad.AnnData,
    *,
    use_imputation: bool,
    reduced_dims: str,
    verbose: bool,
) -> tuple[sparse.csr_matrix | None, int]:
    if not use_imputation:
        return None, 0
    if "MAGIC_weights" not in atac_adata.obsp:
        add_impute_weights(
            atac_adata,
            reduced_dims=reduced_dims,
            verbose=verbose,
        )
    weights = get_impute_weights(atac_adata, "MAGIC")
    if weights.shape != (atac_adata.n_obs, atac_adata.n_obs):
        raise ValueError(
            f"MAGIC_weights must have shape ({atac_adata.n_obs}, "
            f"{atac_adata.n_obs}), got {weights.shape}"
        )
    params = atac_adata.uns.get("MAGIC_params", {})
    td = int(params.get("td", 3)) if isinstance(params, Mapping) else 3
    return weights, td


def _subset_columns(
    matrix: sparse.spmatrix | np.ndarray,
    columns: Sequence[int],
) -> sparse.spmatrix | np.ndarray:
    if sparse.issparse(matrix):
        return sparse.csr_matrix(matrix, dtype=np.float64)[:, list(columns)]
    return np.asarray(matrix, dtype=np.float64)[:, list(columns)]


def _apply_weights(
    matrix: sparse.spmatrix | np.ndarray,
    *,
    weights: sparse.csr_matrix,
    td: int,
) -> sparse.spmatrix | np.ndarray:
    result: Any = (
        sparse.csr_matrix(matrix, dtype=np.float64)
        if sparse.issparse(matrix)
        else np.asarray(matrix, dtype=np.float64)
    )
    for _ in range(int(td)):
        result = weights @ result
    return result.tocsr() if sparse.issparse(result) else np.asarray(result)


def _log1p_matrix(
    matrix: sparse.spmatrix | np.ndarray,
) -> sparse.csr_matrix | np.ndarray:
    if sparse.issparse(matrix):
        result = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        result.data = np.log1p(np.maximum(result.data, 0.0))
        return result
    return np.log1p(np.maximum(np.asarray(matrix, dtype=np.float64), 0.0))


def _dense_block(
    matrix: sparse.spmatrix | np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix[indices, :].toarray(), dtype=np.float64)
    return np.asarray(matrix[indices, :], dtype=np.float64)


def _resolve_groups(
    adata: ad.AnnData,
    *,
    column: str | None,
    default_label: str,
) -> tuple[np.ndarray, list[str]]:
    if column is None:
        return (
            np.full(adata.n_obs, str(default_label), dtype=object),
            [str(default_label)],
        )
    resolved_column = _find_column(adata.obs.columns, column)
    if resolved_column is None:
        raise KeyError(
            f"group_rna column {column!r} was not found in rna.obs; "
            f"available: {list(adata.obs.columns)}"
        )
    series = adata.obs[resolved_column]
    if series.isna().any():
        raise ValueError(f"rna.obs[{resolved_column!r}] contains missing values")
    ordered = [str(value) for value in ordered_observed_levels(series)]
    return series.astype(str).to_numpy(dtype=object), ordered


def _resolve_group_values(
    adata: ad.AnnData,
    column: str,
) -> np.ndarray:
    resolved_column = _find_column(adata.obs.columns, column)
    if resolved_column is None:
        raise KeyError(
            f"group_atac column {column!r} was not found in atac.obs; "
            f"available: {list(adata.obs.columns)}"
        )
    series = adata.obs[resolved_column]
    if series.isna().any():
        raise ValueError(f"atac.obs[{resolved_column!r}] contains missing values")
    return series.astype(str).to_numpy(dtype=object)


def _find_column(columns: Sequence[str], requested: str) -> str | None:
    if requested in columns:
        return str(requested)
    matches = [
        str(column)
        for column in columns
        if str(column).casefold() == str(requested).casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def _normalize_group_list(
    group_list: Any,
) -> list[tuple[str, Any, Any]]:
    if isinstance(group_list, Mapping):
        lower_keys = {str(key).casefold(): key for key in group_list}
        if {"atac", "rna"}.issubset(lower_keys):
            entries = [("group_1", group_list)]
        else:
            entries = [(str(name), specification) for name, specification in group_list.items()]
    elif isinstance(group_list, Sequence) and not isinstance(group_list, (str, bytes)):
        entries = []
        for index, specification in enumerate(group_list, start=1):
            name = f"group_{index}"
            if isinstance(specification, Mapping):
                for key in specification:
                    if str(key).casefold() == "name":
                        name = str(specification[key])
                        break
            entries.append((name, specification))
    else:
        raise TypeError(
            "group_list must be a mapping or sequence of ATAC/RNA group blocks"
        )
    if not entries:
        raise ValueError("group_list must contain at least one integration block")

    parsed: list[tuple[str, Any, Any]] = []
    for name, specification in entries:
        if isinstance(specification, Mapping):
            lookup = {str(key).casefold(): value for key, value in specification.items()}
            if "atac" not in lookup or "rna" not in lookup:
                raise ValueError(
                    f"group_list block {name!r} must contain ATAC and RNA entries"
                )
            parsed.append((name, lookup["atac"], lookup["rna"]))
        elif (
            isinstance(specification, Sequence)
            and not isinstance(specification, (str, bytes))
            and len(specification) == 2
        ):
            parsed.append((name, specification[0], specification[1]))
        else:
            raise ValueError(
                f"group_list block {name!r} must contain ATAC and RNA entries"
            )
    return parsed


def _expand_group_members(
    values: Any,
    *,
    cell_lookup: Mapping[str, int],
    group_values: np.ndarray | None,
    role: str,
) -> np.ndarray:
    if isinstance(values, str):
        requested = [values]
    else:
        requested = list(values)
    result: list[int] = []
    seen: set[int] = set()
    for requested_value in requested:
        text = str(requested_value)
        if text in cell_lookup:
            indices = [cell_lookup[text]]
        elif group_values is not None and np.any(group_values == text):
            indices = np.flatnonzero(group_values == text).tolist()
        else:
            raise KeyError(
                f"group_list {role} entry {requested_value!r} was not found "
                f"as a cell name or group label"
            )
        for index in indices:
            if index not in seen:
                seen.add(index)
                result.append(int(index))
    if not result:
        raise ValueError(f"group_list {role} entries resolved to no cells")
    return np.asarray(result, dtype=np.int64)


def _build_integration_blocks(
    atac_adata: ad.AnnData,
    rna_adata: ad.AnnData,
    *,
    group_list: Any,
    atac_groups: np.ndarray | None,
    rna_groups: np.ndarray,
    sample_cells_atac: int | None,
    sample_cells_rna: int | None,
    seed: int,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    all_atac = np.arange(atac_adata.n_obs, dtype=np.int64)
    all_rna = np.arange(rna_adata.n_obs, dtype=np.int64)
    if group_list is None:
        specifications = [("all", all_atac, all_rna)]
    else:
        atac_lookup = {
            str(name): index
            for index, name in enumerate(atac_adata.obs_names)
        }
        rna_lookup = {
            str(name): index
            for index, name in enumerate(rna_adata.obs_names)
        }
        parsed = _normalize_group_list(group_list)
        coverage = np.zeros(atac_adata.n_obs, dtype=np.int64)
        specifications = []
        for name, atac_values, rna_values in parsed:
            atac_indices = _expand_group_members(
                atac_values,
                cell_lookup=atac_lookup,
                group_values=atac_groups,
                role="ATAC",
            )
            rna_indices = _expand_group_members(
                rna_values,
                cell_lookup=rna_lookup,
                group_values=rna_groups,
                role="RNA",
            )
            np.add.at(coverage, atac_indices, 1)
            specifications.append((name, atac_indices, rna_indices))
        missing = int(np.sum(coverage == 0))
        overlapping = int(np.sum(coverage > 1))
        if missing or overlapping:
            raise ValueError(
                "group_list must account for every ATAC cell exactly once; "
                f"found {missing} missing and {overlapping} overlapping ATAC cells"
            )

    blocks: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, atac_indices, rna_indices in specifications:
        if atac_indices.size == 0 or rna_indices.size == 0:
            raise ValueError(
                f"group_list block {name!r} requires ATAC and RNA cells"
            )
        atac_chunks: list[np.ndarray]
        if (
            sample_cells_atac is not None
            and atac_indices.size > int(sample_cells_atac)
        ):
            permutation = rng.permutation(atac_indices)
            n_chunks = int(np.ceil(atac_indices.size / int(sample_cells_atac)))
            atac_chunks = [
                np.asarray(chunk, dtype=np.int64)
                for chunk in np.array_split(permutation, n_chunks)
            ]
        else:
            atac_chunks = [np.asarray(atac_indices, dtype=np.int64)]

        for chunk_index, atac_chunk in enumerate(atac_chunks, start=1):
            if (
                sample_cells_rna is not None
                and rna_indices.size > int(sample_cells_rna)
            ):
                rna_chunk = np.sort(
                    rng.choice(
                        rna_indices,
                        size=int(sample_cells_rna),
                        replace=False,
                    ).astype(np.int64)
                )
            else:
                rna_chunk = np.asarray(rna_indices, dtype=np.int64)
            block_name = (
                f"{name}_{chunk_index}"
                if len(atac_chunks) > 1
                else str(name)
            )
            blocks.append((block_name, atac_chunk, rna_chunk))
    return blocks


def _resolve_gene_ids(
    rna_adata: ad.AnnData,
    rna_columns: Sequence[int],
    fallback: Sequence[str],
) -> list[str]:
    id_column = next(
        (
            column
            for column in ("gene_ids", "gene_id")
            if column in rna_adata.var.columns
        ),
        None,
    )
    if id_column is None:
        return [str(gene) for gene in fallback]
    values = rna_adata.var.iloc[list(rna_columns)][id_column]
    return [str(value) for value in values.tolist()]


__all__ = [
    "add_gene_integration_matrix",
    "get_gene_integration_matrix",
]
