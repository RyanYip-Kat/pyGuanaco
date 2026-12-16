"""AnnData-native differential analysis for RNA and ATAC data."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, norm, ttest_ind


class DifferentialExpressionError(ValueError):
    """Raised when AnnData fields or differential analysis inputs are invalid."""


def get_marker_features(
    adata: ad.AnnData,
    group_by: str = "Clusters",
    use_groups: list[str] | None = None,
    bgd_groups: list[str] | None = None,
    use_matrix: str | None = None,
    bias: list[str] | None = None,
    norm_by: str | None = None,
    test_method: str = "wilcoxon",
    max_cells: int = 500,
    scale_to: float = 10_000.0,
    k: int = 100,
    buffer_ratio: float = 0.8,
    binarize: bool = False,
    use_seqnames: list[str] | None = None,
    closest: bool = False,
    threads: int | None = None,
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Identify differentially represented features between cell groups."""
    _require_anndata(adata)
    del buffer_ratio, closest, threads
    if group_by not in adata.obs:
        raise DifferentialExpressionError(
            f"group_by column {group_by!r} not found in obs; "
            f"available: {list(adata.obs.columns)}"
        )
    method = str(test_method).lower()
    if method not in {"wilcoxon", "ttest", "binomial"}:
        raise DifferentialExpressionError(
            "test_method must be 'wilcoxon', 'ttest', or 'binomial'"
        )
    if max_cells < 1 or k < 1 or scale_to <= 0:
        raise DifferentialExpressionError(
            "max_cells, k, and scale_to must be positive"
        )

    matrix_raw, feature_names, resolved_matrix, is_motif = _resolve_matrix(
        adata, use_matrix
    )
    feature_table = _feature_table(
        adata,
        feature_names=feature_names,
        is_motif=is_motif,
    )
    feature_indices = _select_feature_indices(
        feature_table,
        use_seqnames=use_seqnames,
        is_motif=is_motif,
    )
    if feature_indices.size < 1:
        raise DifferentialExpressionError(
            "No features remain after matrix and seqname selection"
        )
    feature_names = feature_names[feature_indices]
    feature_table = feature_table[feature_indices]
    raw_matrix = sparse.csr_matrix(matrix_raw)[:, feature_indices]

    labels = adata.obs[group_by]
    valid_mask = ~labels.isna().to_numpy()
    valid_cells = np.flatnonzero(valid_mask)
    if valid_cells.size == 0:
        raise DifferentialExpressionError(
            f"No non-missing cells found in obs[{group_by!r}]"
        )
    valid_labels = labels.iloc[valid_cells].to_numpy()
    observed_groups = _ordered_observed_levels(labels)
    groups = _resolve_requested_groups(observed_groups, use_groups)
    if not groups:
        raise DifferentialExpressionError("No requested cell groups were found")
    backgrounds = _resolve_requested_groups(
        observed_groups,
        bgd_groups,
        default=observed_groups,
    )
    if not backgrounds:
        raise DifferentialExpressionError("No background groups were found")

    if binarize:
        raw_matrix = raw_matrix.copy()
        raw_matrix.data = (raw_matrix.data > 0).astype(float)
        raw_matrix.eliminate_zeros()
    count_like = bool(binarize) or _matrix_is_count_like(raw_matrix)
    log2fc_mode = (
        "ratio" if count_like and not is_motif else "difference"
    )
    selected_matrix = raw_matrix[valid_cells].tocsr().astype(np.float64)

    rng = np.random.default_rng(int(seed))
    bias_columns = _bias_columns(adata, bias)
    bias_matrix = _bias_matrix(adata, bias_columns, valid_cells)
    match_info = _match_background_cells(
        adata,
        valid_cells=valid_cells,
        valid_labels=valid_labels,
        groups=groups,
        backgrounds=backgrounds,
        bias_matrix=bias_matrix,
        max_cells=int(max_cells),
        k=int(k),
        rng=rng,
    )

    normalization, norm_label = _normalization_factors(
        adata,
        selected_matrix,
        valid_cells=valid_cells,
        norm_by=norm_by,
        is_motif=is_motif,
        count_like=count_like,
        method=method,
        scale_to=float(scale_to),
    )
    if normalization is not None:
        selected_matrix = sparse.diags(normalization) @ selected_matrix

    valid_lookup = {
        int(global_index): local_index
        for local_index, global_index in enumerate(valid_cells)
    }
    n_features = len(feature_names)
    n_groups = len(groups)
    log2fc = np.zeros((n_features, n_groups), dtype=np.float64)
    mean_foreground = np.zeros_like(log2fc)
    mean_background = np.zeros_like(log2fc)
    pvalues = np.ones_like(log2fc)
    auc = np.full_like(log2fc, np.nan)

    for group_index, group in enumerate(groups):
        matched = match_info["match_list"][group]
        fg_indices = np.asarray(
            [valid_lookup[int(cell)] for cell in matched["cells"]],
            dtype=np.int64,
        )
        bg_indices = np.asarray(
            [valid_lookup[int(cell)] for cell in matched["bgd"]],
            dtype=np.int64,
        )
        if fg_indices.size == 0 or bg_indices.size == 0:
            continue
        (
            log2fc[:, group_index],
            mean_foreground[:, group_index],
            mean_background[:, group_index],
            pvalues[:, group_index],
            auc[:, group_index],
        ) = _test_matrix_groups(
            selected_matrix,
            fg_indices,
            bg_indices,
            method=method,
            log2fc_mode=log2fc_mode,
        )

    fdr = np.ones_like(pvalues)
    for group_index in range(n_groups):
        fdr[:, group_index] = _bh_fdr(pvalues[:, group_index])
    assays = {
        "Log2FC": log2fc,
        "Mean": mean_foreground,
        "MeanBGD": mean_background,
        "MeanDiff": mean_foreground - mean_background,
        "Pval": pvalues,
        "FDR": fdr,
        "AUC": auc,
    }
    if verbose:
        print(
            f"Computed {n_features} differentially represented features "
            f"across {n_groups} groups using {method}"
        )
    return {
        "features": feature_table,
        "groups": list(groups),
        "assays": assays,
        "match_info": match_info,
        "params": {
            "groupBy": str(group_by),
            "useMatrix": str(resolved_matrix),
            "testMethod": method,
            "scaleTo": float(scale_to),
            "maxCells": int(max_cells),
            "k": int(k),
            "binarize": bool(binarize),
            "normBy": norm_label,
            "log2fcMode": log2fc_mode,
            "bias": bias_columns,
        },
    }


def get_marker_genes(
    marker_features: dict[str, Any],
    group_name: str,
    fdr_threshold: float = 0.01,
    log2fc_threshold: float = 1.0,
    top_n: int | None = None,
    direction: str = "up",
    min_mean: float = 0.0,
) -> pd.DataFrame:
    """Extract significant marker features for one group."""
    groups = marker_features["groups"]
    if group_name not in groups:
        string_matches = [group for group in groups if str(group) == str(group_name)]
        if len(string_matches) != 1:
            raise DifferentialExpressionError(
                f"Group {group_name!r} not found; available: {groups}"
            )
        group_name = string_matches[0]
    group_index = groups.index(group_name)
    features = marker_features["features"]
    assays = marker_features["assays"]
    n_features = len(features)
    log2fc = np.asarray(assays.get("Log2FC", np.zeros(n_features)))[:, group_index]
    fdr = np.asarray(assays.get("FDR", np.ones(n_features)))[:, group_index]
    mean = np.asarray(assays.get("Mean", np.zeros(n_features)))[:, group_index]
    mean_bgd = np.asarray(
        assays.get("MeanBGD", np.zeros(n_features))
    )[:, group_index]
    auc = np.asarray(assays.get("AUC", np.full(n_features, np.nan)))[:, group_index]
    has_auc = bool(np.isfinite(auc).any())
    direction_key = str(direction).lower()
    if direction_key not in {"up", "down", "both"}:
        raise DifferentialExpressionError("direction must be 'up', 'down', or 'both'")

    significant = ~np.isnan(fdr) & (fdr <= fdr_threshold)
    if direction_key == "up":
        mask = significant & (log2fc >= log2fc_threshold) & (mean >= min_mean)
        if has_auc:
            mask &= auc > 0.5
    elif direction_key == "down":
        mask = significant & (log2fc <= -log2fc_threshold) & (
            mean_bgd >= min_mean
        )
        if has_auc:
            mask &= auc < 0.5
    else:
        mask = significant & (np.abs(log2fc) >= log2fc_threshold)
    indices = np.flatnonzero(mask)
    columns = ["name", "seqnames", "Log2FC", "FDR", "Mean", "MeanBGD", "AUC"]
    if indices.size == 0:
        return pd.DataFrame(columns=columns)

    names, seqnames = _feature_name_arrays(features)
    frame = pd.DataFrame(
        {
            "name": names[indices],
            "seqnames": seqnames[indices],
            "Log2FC": log2fc[indices],
            "FDR": fdr[indices],
            "Mean": mean[indices],
            "MeanBGD": mean_bgd[indices],
            "AUC": auc[indices],
        }
    )
    if direction_key == "down":
        frame = frame.sort_values(["FDR", "Log2FC"], ascending=[True, True])
    else:
        frame = frame.sort_values(["FDR", "Log2FC"], ascending=[True, False])
    if top_n is not None:
        frame = frame.head(int(top_n))
    return frame.reset_index(drop=True)


def _require_anndata(adata: Any) -> ad.AnnData:
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise DifferentialExpressionError("AnnData object is empty")
    return adata


def _resolve_matrix(
    adata: ad.AnnData,
    use_matrix: str | None,
) -> tuple[sparse.spmatrix | np.ndarray, pd.Index, str, bool]:
    requested = "X" if use_matrix is None else str(use_matrix)
    lower = requested.lower()
    if lower in {"motifmatrix", "deviationsmatrix"}:
        base = "MotifMatrix" if lower == "motifmatrix" else "DeviationsMatrix"
        candidates = (
            ("MotifMatrix_z", "MotifMatrix_deviations")
            if base == "MotifMatrix"
            else (
                "DeviationsMatrix_deviations",
                "MotifMatrix_deviations",
                "DeviationsMatrix_z",
                "MotifMatrix_z",
            )
        )
        key = next((candidate for candidate in candidates if candidate in adata.obsm), None)
        if key is None:
            raise DifferentialExpressionError(
                f"Matrix {use_matrix!r} was not found in obsm; "
                f"available: {list(adata.obsm.keys())}"
            )
        matrix = adata.obsm[key]
        matrix_shape = getattr(matrix, "shape", np.asarray(matrix).shape)
        names = np.asarray(adata.uns.get(f"{base}_names", []), dtype=str)
        if names.size != matrix_shape[1]:
            motif_base = "MotifMatrix" if "MotifMatrix" in key else "DeviationsMatrix"
            names = np.asarray(adata.uns.get(f"{motif_base}_names", []), dtype=str)
        if names.size != matrix_shape[1]:
            names = np.asarray(
                [f"feature_{index}" for index in range(matrix_shape[1])],
                dtype=str,
            )
        return matrix, pd.Index(names), base, True

    if requested in adata.layers:
        matrix = adata.layers[requested]
        feature_names = adata.var_names.copy()
        resolved = requested
    elif requested in adata.obsm:
        matrix = adata.obsm[requested]
        matrix_shape = getattr(matrix, "shape", np.asarray(matrix).shape)
        candidates = [
            f"{requested}_names",
            f"{requested}_genes",
            f"{requested}_features",
        ]
        if requested.endswith("_imputed"):
            candidates.append(f"{requested[:-8]}_names")
        candidates.append("gene_score_varnames")
        names = next(
            (
                np.asarray(adata.uns[option], dtype=str)
                for option in candidates
                if adata.uns.get(option) is not None
                and len(np.asarray(adata.uns[option])) == matrix_shape[1]
            ),
            None,
        )
        if names is None:
            names = np.asarray(
                [f"feature_{index}" for index in range(matrix_shape[1])],
                dtype=str,
            )
        return matrix, pd.Index(names), requested, False
    elif lower in {
        "x",
        "rna",
        "expressionmatrix",
        "genescorematrix",
        "peakmatrix",
        "tilematrix",
    }:
        matrix = adata.X
        feature_names = adata.var_names.copy()
        resolved = "X"
    else:
        available = [
            "X",
            *[str(key) for key in adata.layers.keys()],
            *[str(key) for key in adata.obsm.keys()],
            "MotifMatrix",
            "DeviationsMatrix",
        ]
        raise DifferentialExpressionError(
            f"Unknown matrix {use_matrix!r}; available: {available}"
        )

    shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    if len(shape) != 2 or shape[0] != adata.n_obs:
        raise DifferentialExpressionError(
            f"Matrix must have shape ({adata.n_obs}, n_features), got {shape}"
        )
    if len(feature_names) != shape[1]:
        raise DifferentialExpressionError(
            f"Feature names ({len(feature_names)}) do not match columns ({shape[1]})"
        )
    return matrix, feature_names, resolved, False


def _feature_table(
    adata: ad.AnnData,
    *,
    feature_names: pd.Index,
    is_motif: bool,
) -> np.ndarray:
    dtype = [
        ("seqnames", object),
        ("start", np.int64),
        ("end", np.int64),
        ("strand", object),
        ("name", object),
        ("idx", np.int32),
    ]
    table = np.empty(len(feature_names), dtype=dtype)
    table["name"] = feature_names.astype(str).to_numpy()
    table["idx"] = np.arange(len(feature_names), dtype=np.int32)
    if is_motif:
        table["seqnames"] = "motif"
        table["start"] = 0
        table["end"] = 0
        table["strand"] = "*"
        return table

    aligned = adata.var.reindex(feature_names)
    chrom_column = next(
        (
            column
            for column in ("chrom", "chromosome", "seqnames")
            if column in aligned.columns
        ),
        None,
    )
    table["seqnames"] = (
        aligned[chrom_column]
        .astype("string")
        .fillna("feature")
        .astype(str)
        .to_numpy()
        if chrom_column
        else "feature"
    )
    table["start"] = (
        pd.to_numeric(aligned["start"], errors="coerce").fillna(0).to_numpy(
            dtype=np.int64
        )
        if "start" in aligned
        else 0
    )
    table["end"] = (
        pd.to_numeric(aligned["end"], errors="coerce").fillna(0).to_numpy(
            dtype=np.int64
        )
        if "end" in aligned
        else 0
    )
    table["strand"] = (
        aligned["strand"]
        .astype("string")
        .fillna("*")
        .astype(str)
        .to_numpy()
        if "strand" in aligned
        else "*"
    )
    return table


def _select_feature_indices(
    feature_table: np.ndarray,
    *,
    use_seqnames: list[str] | None,
    is_motif: bool,
) -> np.ndarray:
    if use_seqnames is None or is_motif:
        return np.arange(len(feature_table), dtype=np.int64)
    requested = {str(value) for value in use_seqnames}
    indices = np.asarray(
        [
            index
            for index, chrom in enumerate(feature_table["seqnames"])
            if str(chrom) in requested
        ],
        dtype=np.int64,
    )
    if indices.size == 0:
        raise DifferentialExpressionError(
            f"No features matched use_seqnames={list(use_seqnames)}"
        )
    return indices


def _ordered_observed_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


def _resolve_requested_groups(
    observed_groups: list[Any],
    requested: Sequence[Any] | None,
    *,
    default: list[Any] | None = None,
) -> list[Any]:
    if requested is None:
        return list(observed_groups if default is None else default)
    string_lookup = {str(value): value for value in observed_groups}
    result: list[Any] = []
    for value in requested:
        resolved: Any = value
        if value not in observed_groups:
            resolved = string_lookup.get(str(value))
        if resolved is not None and resolved not in result:
            result.append(resolved)
    return result


def _matrix_is_count_like(matrix: sparse.spmatrix) -> bool:
    data = matrix.data
    if data.size == 0:
        return True
    if data.size > 1_000_000:
        step = data.size // 1_000_000 + 1
        data = data[::step]
    if not np.isfinite(data).all() or np.any(data < 0):
        return False
    return bool(np.allclose(data, np.rint(data), atol=1e-8))


def _bias_columns(adata: ad.AnnData, bias: list[str] | None) -> list[str]:
    if bias == []:
        return []
    if bias is not None:
        resolved: list[str] = []
        for column in bias:
            name = str(column)
            if _bias_available(adata, name):
                resolved.append(name)
            else:
                raise DifferentialExpressionError(
                    f"Bias column {name!r} is not available in obs"
                )
        return resolved

    groups = [
        ("TSSEnrichment", ("TSSEnrichment", "tss_fraction")),
        ("log10(nFrags)", ("nFrags", "n_fragments")),
        ("log10(n_counts)", ("n_counts",)),
    ]
    selected: list[str] = []
    for canonical, sources in groups:
        if any(source in adata.obs for source in sources):
            selected.append(canonical)
    return selected[:2]


def _bias_available(adata: ad.AnnData, column: str) -> bool:
    if column in adata.obs:
        return True
    lower = column.lower()
    if lower == "tssenrichment":
        return "tss_fraction" in adata.obs
    if lower.startswith("log10(") and lower.endswith(")"):
        source = column[6:-1]
        aliases = {
            "nfrags": ("nFrags", "n_fragments", "n_counts"),
            "n_fragments": ("n_fragments", "nFrags", "n_counts"),
            "n_counts": ("n_counts",),
        }
        return any(name in adata.obs for name in aliases.get(source.lower(), (source,)))
    return False


def _bias_matrix(
    adata: ad.AnnData,
    columns: list[str],
    valid_cells: np.ndarray,
) -> np.ndarray | None:
    if not columns:
        return None
    values: list[np.ndarray] = []
    for column in columns:
        vector: np.ndarray | None = None
        if column in adata.obs:
            vector = pd.to_numeric(
                adata.obs[column].iloc[valid_cells], errors="coerce"
            ).to_numpy(dtype=float)
        lower = column.lower()
        if lower == "tssenrichment" and "tss_fraction" in adata.obs:
            vector = pd.to_numeric(
                adata.obs["tss_fraction"].iloc[valid_cells], errors="coerce"
            ).to_numpy(dtype=float)
        elif lower.startswith("log10(") and lower.endswith(")"):
            source = column[6:-1]
            aliases = {
                "nfrags": ("nFrags", "n_fragments", "n_counts"),
                "n_fragments": ("n_fragments", "nFrags", "n_counts"),
                "n_counts": ("n_counts",),
            }
            source_name = next(
                (name for name in aliases.get(source.lower(), (source,)) if name in adata.obs),
                None,
            )
            if source_name is not None:
                raw = pd.to_numeric(
                    adata.obs[source_name].iloc[valid_cells], errors="coerce"
                ).fillna(0).to_numpy(dtype=float)
                vector = np.log10(np.maximum(raw, 0.0) + 1.0)
        if vector is not None:
            values.append(np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0))
    if not values:
        return None
    matrix = np.column_stack(values)
    sd = matrix.std(axis=0)
    sd[sd == 0] = 1.0
    return (matrix - matrix.mean(axis=0)) / sd


def _match_background_cells(
    adata: ad.AnnData,
    *,
    valid_cells: np.ndarray,
    valid_labels: np.ndarray,
    groups: list[Any],
    backgrounds: list[Any],
    bias_matrix: np.ndarray | None,
    max_cells: int,
    k: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    match_list: dict[Any, dict[str, list[int]]] = {}
    for group in groups:
        fg_local = np.flatnonzero(valid_labels == group)
        if fg_local.size == 0:
            continue
        if fg_local.size > max_cells:
            fg_local = np.sort(
                rng.choice(fg_local, size=max_cells, replace=False)
            )
        bgd_local = np.flatnonzero(
            np.isin(valid_labels, backgrounds) & (valid_labels != group)
        )
        if bgd_local.size == 0:
            bgd_local = np.flatnonzero(valid_labels != group)
        if bgd_local.size == 0:
            bgd_local = fg_local

        if bias_matrix is not None and bgd_local.size > 0:
            from sklearn.neighbors import NearestNeighbors

            neighbor_count = min(k, bgd_local.size)
            model = NearestNeighbors(n_neighbors=neighbor_count)
            model.fit(bias_matrix[bgd_local])
            _, neighbor_indices = model.kneighbors(bias_matrix[fg_local])
            bgd_local = bgd_local[neighbor_indices[:, 0]]
        else:
            replace = bgd_local.size < fg_local.size
            bgd_local = rng.choice(
                bgd_local,
                size=fg_local.size,
                replace=replace,
            )
        match_list[group] = {
            "cells": valid_cells[fg_local].astype(int).tolist(),
            "bgd": valid_cells[bgd_local].astype(int).tolist(),
        }
    return {
        "match_list": match_list,
        "cells": adata.obs_names.astype(str).tolist(),
    }


def _normalization_factors(
    adata: ad.AnnData,
    matrix: sparse.csr_matrix,
    *,
    valid_cells: np.ndarray,
    norm_by: str | None,
    is_motif: bool,
    count_like: bool,
    method: str,
    scale_to: float,
) -> tuple[np.ndarray | None, str]:
    if is_motif or method == "binomial":
        return None, "none"
    if norm_by is not None and str(norm_by).lower() == "none":
        return None, "none"
    if norm_by in adata.obs:
        values = pd.to_numeric(
            adata.obs[norm_by].iloc[valid_cells], errors="coerce"
        ).to_numpy(dtype=float)
        finite = values[np.isfinite(values) & (values > 0)]
        target = float(np.median(finite)) if finite.size else 1.0
        factors = target / np.maximum(np.nan_to_num(values, nan=0.0), 1e-12)
        return factors, str(norm_by)

    if norm_by in {None, "library", "library_size", "counts"} and count_like:
        library_size = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
        factors = scale_to / np.maximum(library_size, 1e-12)
        return factors, "library_size"
    if norm_by is not None:
        raise DifferentialExpressionError(
            f"norm_by {norm_by!r} is neither an obs column nor a valid normalization mode"
        )
    return None, "none"


def _test_matrix_groups(
    matrix: sparse.csr_matrix,
    fg_indices: np.ndarray,
    bg_indices: np.ndarray,
    *,
    method: str,
    log2fc_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_features = matrix.shape[1]
    log2fc = np.zeros(n_features, dtype=float)
    mean1 = np.zeros(n_features, dtype=float)
    mean2 = np.zeros(n_features, dtype=float)
    pvalues = np.ones(n_features, dtype=float)
    auc = np.full(n_features, np.nan, dtype=float)
    chunk_size = 2_000

    for start in range(0, n_features, chunk_size):
        stop = min(start + chunk_size, n_features)
        foreground = matrix[fg_indices, start:stop].toarray().T
        background = matrix[bg_indices, start:stop].toarray().T
        chunk_mean1 = foreground.mean(axis=1)
        chunk_mean2 = background.mean(axis=1)
        mean1[start:stop] = chunk_mean1
        mean2[start:stop] = chunk_mean2
        if log2fc_mode == "ratio":
            chunk_log = np.log2(
                (foreground.sum(axis=1) + 1.0)
                / (background.sum(axis=1) + 1.0)
            )
        else:
            chunk_log = chunk_mean1 - chunk_mean2
        log2fc[start:stop] = chunk_log

        if method == "wilcoxon":
            try:
                result = mannwhitneyu(
                    foreground,
                    background,
                    axis=1,
                    alternative="two-sided",
                    method="asymptotic",
                )
                chunk_p = np.asarray(result.pvalue, dtype=float)
                u_stat = np.asarray(result.statistic, dtype=float)
                chunk_auc = u_stat / max(
                    1.0,
                    float(foreground.shape[1] * background.shape[1]),
                )
            except ValueError:
                chunk_p = np.ones(stop - start, dtype=float)
                chunk_auc = np.full(stop - start, 0.5, dtype=float)
            auc[start:stop] = np.where(np.isfinite(chunk_auc), chunk_auc, 0.5)
        elif method == "ttest":
            result = ttest_ind(
                foreground,
                background,
                axis=1,
                equal_var=False,
            )
            chunk_p = np.asarray(result.pvalue, dtype=float)
        else:
            n1 = foreground.shape[1]
            n2 = background.shape[1]
            fg_detected = foreground > 0
            bg_detected = background > 0
            pooled = (fg_detected.sum(axis=1) + bg_detected.sum(axis=1)) / (
                n1 + n2
            )
            standard_error = np.sqrt(
                pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)
            )
            difference = (
                fg_detected.mean(axis=1) - bg_detected.mean(axis=1)
            )
            z_score = np.divide(
                difference,
                standard_error,
                out=np.zeros_like(difference),
                where=standard_error > 0,
            )
            chunk_p = 2.0 * norm.sf(np.abs(z_score))
            chunk_p[(standard_error == 0) & (difference == 0)] = 1.0
            chunk_p[(standard_error == 0) & (difference != 0)] = 0.0
        pvalues[start:stop] = np.where(
            np.isfinite(chunk_p),
            np.clip(chunk_p, 0.0, 1.0),
            1.0,
        )
    return log2fc, mean1, mean2, pvalues, auc


def _bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    adjusted = np.ones_like(values)
    finite = np.isfinite(values)
    if not finite.any():
        return adjusted
    selected = values[finite]
    order = np.argsort(selected)
    ranked = selected[order]
    raw = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    result = np.empty_like(ranked)
    result[order] = np.minimum(monotone, 1.0)
    adjusted[finite] = result
    return adjusted


def _feature_name_arrays(features: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(features, pd.DataFrame):
        names = features["name"].astype(str).to_numpy()
        seqnames = (
            features["seqnames"].astype(str).to_numpy()
            if "seqnames" in features
            else np.full(len(names), "feature", dtype=object)
        )
        return names, seqnames
    if "name" in features.dtype.names:
        names = np.asarray(
            [
                value.decode() if isinstance(value, bytes) else str(value)
                for value in features["name"]
            ],
            dtype=object,
        )
    else:
        seqnames_raw = np.asarray(
            [
                value.decode() if isinstance(value, bytes) else str(value)
                for value in features["seqnames"]
            ],
            dtype=object,
        )
        names = np.asarray(
            [
                f"{seqnames_raw[index]}:{features['start'][index]}-{features['end'][index]}"
                for index in range(len(features))
            ],
            dtype=object,
        )
    seqnames = np.asarray(
        [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in features["seqnames"]
        ],
        dtype=object,
    )
    return names, seqnames


__all__ = [
    "DifferentialExpressionError",
    "get_marker_features",
    "get_marker_genes",
]
