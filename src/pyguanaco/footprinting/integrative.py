"""AnnData-native peak–gene linkage using GTF gene models."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

from ._core import (
    DimensionError,
    Timer,
    ValidationError,
    get_peak_coordinates,
    get_peak_matrix,
    get_reduced_dims,
    log_elapsed,
    log_message,
    require_anndata,
)
from .genes import (
    annotate_peaks_with_genes,
)
from .motifs import _bh_fdr, _observed_levels


def add_peak2gene_links(
    adata: ad.AnnData,
    *,
    gene_adata: ad.AnnData | None = None,
    gtf_path: Any | None = None,
    groupby: str | None = None,
    reduced_dims: str = "X_pca",
    max_dist: int = 250_000,
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    log2_norm: bool = True,
    seed: int = 1,
    layer: str | None = None,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Correlate peak accessibility with gene expression near gene TSSs."""
    require_anndata(adata)
    if "peak2gene_links" in adata.uns and not force:
        return adata
    timer = Timer()

    peak_matrix = get_peak_matrix(adata, layer=layer)
    candidate_links = annotate_peaks_with_genes(
        adata,
        gtf_path=gtf_path,
        max_dist=max_dist,
    )
    if candidate_links.empty:
        raise ValidationError(
            f"No peak–gene pairs were found within {max_dist} bp of a TSS"
        )

    gene_matrix, gene_names, peak_cell_indices, gene_cell_indices = (
        _resolve_gene_matrix(adata, gene_adata)
    )
    if peak_cell_indices is not None:
        peak_matrix = peak_matrix[peak_cell_indices]
    if gene_cell_indices is not None:
        gene_matrix = gene_matrix[gene_cell_indices]
    if peak_matrix.shape[0] != gene_matrix.shape[0]:
        raise DimensionError(
            "Peak and gene matrices have different cell counts after alignment"
        )

    lookup = _gene_expression_lookup(gene_names)
    expression_indices: list[int] = []
    kept_rows: list[int] = []
    for row_index, row in candidate_links.iterrows():
        expr_index = lookup.get(str(row["geneName"]))
        if expr_index is None:
            expr_index = lookup.get(str(row["gene_id"]))
        if expr_index is None:
            expr_index = lookup.get(str(row["gene_id"]).split(".")[0])
        if expr_index is not None:
            kept_rows.append(row_index)
            expression_indices.append(expr_index)
    if not kept_rows:
        raise ValidationError(
            "No candidate genes match the gene-expression matrix"
        )
    candidate_links = candidate_links.loc[kept_rows].reset_index(drop=True)
    candidate_links["gene_idx_expression"] = expression_indices

    groups = _resolve_cell_groups(
        adata,
        n_cells=peak_matrix.shape[0],
        cell_indices=peak_cell_indices,
        groupby=groupby,
        reduced_dims=reduced_dims,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )
    peak_group = _group_means(peak_matrix, groups)
    gene_group = _group_means(gene_matrix, groups)
    if log2_norm:
        if peak_group.size and np.nanmin(peak_group) >= 0:
            peak_group = np.log2(peak_group + 1.0)
        if gene_group.size and np.nanmin(gene_group) >= 0:
            gene_group = np.log2(gene_group + 1.0)

    peak_indices = candidate_links["peak_idx"].to_numpy(dtype=np.int32)
    gene_indices = np.asarray(expression_indices, dtype=np.int32)
    correlations = _row_correlations(
        peak_indices,
        gene_indices,
        peak_group,
        gene_group,
    )
    n_groups = len(groups)
    if n_groups < 3:
        raise ValidationError(
            "Peak-to-gene correlation requires at least three cell groups"
        )
    degrees = n_groups - 2
    clipped = np.clip(correlations, -0.999999, 0.999999)
    t_stat = clipped * np.sqrt(degrees / np.maximum(1.0 - clipped**2, 1e-15))
    pvalues = 2.0 * student_t.sf(np.abs(t_stat), degrees)
    pvalues = np.where(np.isfinite(correlations), pvalues, np.nan)
    fdr = _bh_fdr(pvalues)

    result = candidate_links.copy()
    result["correlation"] = correlations
    result["Pval"] = pvalues
    result["FDR"] = fdr
    result = result.sort_values(
        ["FDR", "distance", "peakName", "geneName"],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    adata.uns["peak2gene_links"] = result.to_dict(orient="list")
    adata.uns["peak2gene_links_params"] = {
        "groupby": groupby,
        "reduced_dims": reduced_dims,
        "n_groups": int(n_groups),
        "max_dist": int(max_dist),
        "log2_norm": bool(log2_norm),
        "layer": layer,
    }
    if verbose:
        log_message(
            f"Computed {len(result)} peak–gene correlations across {n_groups} groups",
            verbose=True,
        )
        log_elapsed("Peak-to-gene linkage complete", timer, verbose=True)
    return adata


def get_peak2gene_links(
    adata: ad.AnnData,
    *,
    cor_cutoff: float = 0.45,
    resolution: int = 1,
    return_loops: bool = True,
) -> pd.DataFrame:
    """Retrieve stored peak–gene links, optionally filtered by correlation."""
    require_anndata(adata)
    stored = adata.uns.get("peak2gene_links")
    if stored is None:
        raise ValidationError(
            "No peak-to-gene links found. Run add_peak2gene_links() first."
        )
    frame = (
        stored.copy()
        if isinstance(stored, pd.DataFrame)
        else pd.DataFrame(stored)
    )
    if "correlation" not in frame:
        raise ValidationError("Stored peak2gene_links has no correlation column")
    filtered = frame.loc[
        frame["correlation"].astype(float) >= float(cor_cutoff)
    ].copy()
    if return_loops and not filtered.empty:
        if "start1" not in filtered:
            filtered["start1"] = (
                filtered["peak_start"].astype(int) // int(resolution)
            ) * int(resolution)
        if "end1" not in filtered:
            filtered["end1"] = (
                filtered["peak_end"].astype(int) // int(resolution)
            ) * int(resolution)
    return filtered.reset_index(drop=True)


def add_co_accessibility(
    adata: ad.AnnData,
    reduced_dims: str = "X_pca",
    *,
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    cells_to_use: list[str] | None = None,
    exclude_chr: list[str] | None = None,
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    max_dist: int = 100_000,
    scale_to: float = 1e4,
    log2_norm: bool = True,
    seed: int = 1,
    threads: int | None = None,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Compute peak–peak co-accessibility across low-overlap cell aggregates."""
    require_anndata(adata)
    if "co_accessibility" in adata.uns and not force:
        return adata
    timer = Timer()
    del threads

    coords = get_reduced_dims(adata, reduced_dims)
    if dims_to_use is not None:
        dimensions = [dims_to_use] if isinstance(dims_to_use, int) else list(dims_to_use)
        coords = coords[:, dimensions]
    cell_positions = np.arange(adata.n_obs, dtype=np.int64)
    peak_matrix = get_peak_matrix(adata)
    if cells_to_use is not None:
        lookup = {str(name): index for index, name in enumerate(adata.obs_names)}
        missing = [name for name in cells_to_use if str(name) not in lookup]
        if missing:
            raise KeyError(f"Cells not found in AnnData: {missing}")
        cell_positions = np.asarray(
            [lookup[str(name)] for name in cells_to_use],
            dtype=np.int64,
        )
        coords = coords[cell_positions]
        peak_matrix = peak_matrix[cell_positions]
    if scale_dims:
        means = coords.mean(axis=0)
        stds = coords.std(axis=0)
        stds[stds == 0] = 1.0
        coords = (coords - means) / stds

    groups = _build_cell_aggregates_from_coords(
        coords,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )
    peak_group = _group_means(peak_matrix, groups)
    group_totals = np.asarray(
        [
            float(np.asarray(peak_matrix[rows, :].sum()).ravel()[0])
            for rows in groups
        ],
        dtype=float,
    )
    peak_group = peak_group * (
        float(scale_to) / np.maximum(group_totals, 1e-9)
    )[None, :]
    if log2_norm and peak_group.size and np.nanmin(peak_group) >= 0:
        peak_group = np.log2(peak_group + 1.0)

    coordinates = get_peak_coordinates(adata)
    chroms = coordinates["chrom"].to_numpy()
    summits = (
        coordinates["start"].to_numpy(dtype=np.int64)
        + coordinates["end"].to_numpy(dtype=np.int64)
    ) // 2
    excluded = set(exclude_chr or [])
    p1_parts: list[np.ndarray] = []
    p2_parts: list[np.ndarray] = []
    for chrom in sorted(set(chroms.tolist()) - excluded):
        peak_indices = np.flatnonzero(chroms == chrom)
        if peak_indices.size < 2:
            continue
        order = peak_indices[np.argsort(summits[peak_indices])]
        sorted_summits = summits[order]
        right = 0
        local_p1: list[int] = []
        local_p2: list[int] = []
        for left in range(len(order)):
            right = max(right, left + 1)
            while (
                right < len(order)
                and sorted_summits[right] - sorted_summits[left] <= max_dist
            ):
                right += 1
            for other in range(left + 1, right):
                local_p1.append(int(order[left]))
                local_p2.append(int(order[other]))
        if local_p1:
            p1_parts.append(np.asarray(local_p1, dtype=np.int32))
            p2_parts.append(np.asarray(local_p2, dtype=np.int32))
    if not p1_parts:
        raise ValidationError("No peak pairs were found within max_dist")
    p1 = np.concatenate(p1_parts)
    p2 = np.concatenate(p2_parts)

    correlations = _row_correlations(p1, p2, peak_group, peak_group)
    degrees = max(len(groups) - 2, 1)
    clipped = np.clip(correlations, -0.999999, 0.999999)
    t_stat = clipped * np.sqrt(degrees / np.maximum(1.0 - clipped**2, 1e-15))
    pvalues = 2.0 * student_t.sf(np.abs(t_stat), degrees)
    pvalues = np.where(np.isfinite(correlations), pvalues, np.nan)
    fdr = _bh_fdr(pvalues)
    variability = (
        peak_group.var(axis=1, ddof=1)
        if peak_group.shape[1] > 1
        else np.zeros(peak_group.shape[0], dtype=float)
    )
    quantiles = _rank_quantiles(variability)

    frame = pd.DataFrame(
        {
            "seqnames": chroms[p1],
            "start1": coordinates["start"].to_numpy(dtype=np.int64)[p1],
            "end1": coordinates["end"].to_numpy(dtype=np.int64)[p1],
            "start2": coordinates["start"].to_numpy(dtype=np.int64)[p2],
            "end2": coordinates["end"].to_numpy(dtype=np.int64)[p2],
            "correlation": correlations,
            "TStat": t_stat,
            "Pval": pvalues,
            "FDR": fdr,
            "Variability1": variability[p1],
            "Variability2": variability[p2],
            "VarQuantile1": quantiles[p1],
            "VarQuantile2": quantiles[p2],
        }
    ).sort_values(["FDR", "correlation"], ascending=[True, False], na_position="last")
    adata.uns["co_accessibility"] = frame.reset_index(drop=True).to_dict(orient="list")
    adata.uns["co_accessibility_params"] = {
        "reduced_dims": reduced_dims,
        "max_dist": int(max_dist),
        "cor_cutoff": float(cor_cutoff),
        "n_groups": len(groups),
        "k": int(k),
        "overlap_cutoff": float(overlap_cutoff),
    }
    if verbose:
        log_message(
            f"Computed {len(frame)} peak–peak correlations across {len(groups)} groups",
            verbose=True,
        )
        log_elapsed("Co-accessibility complete", timer, verbose=True)
    return adata


def get_co_accessibility(
    adata: ad.AnnData,
    *,
    cor_cutoff: float = 0.5,
    resolution: int = 1,
    return_loops: bool = True,
) -> pd.DataFrame:
    """Retrieve stored peak–peak co-accessibility links."""
    require_anndata(adata)
    stored = adata.uns.get("co_accessibility")
    if stored is None:
        raise ValidationError(
            "No co-accessibility result found. Run add_co_accessibility() first."
        )
    frame = stored.copy() if isinstance(stored, pd.DataFrame) else pd.DataFrame(stored)
    if "correlation" not in frame:
        raise ValidationError("Stored co_accessibility has no correlation column")
    filtered = frame.loc[
        frame["correlation"].astype(float) >= float(cor_cutoff)
    ].copy()
    if return_loops and not filtered.empty:
        for column in ("start1", "end1", "start2", "end2"):
            filtered[column] = (
                filtered[column].astype(int) // int(resolution)
            ) * int(resolution)
    return filtered.reset_index(drop=True)


def get_group_se(
    adata: ad.AnnData,
    use_matrix: str,
    group_by: str,
) -> pd.DataFrame:
    """Return feature-by-group means for ``X``, layers, or ``obsm`` matrices.

    Motif matrix aliases such as ``"MotifMatrix"`` resolve to
    ``adata.obsm["MotifMatrix_z"]`` and use the aligned motif names in
    ``adata.uns``. This is the AnnData-native counterpart of ArchR's
    ``getGroupSE`` group means.
    """
    require_anndata(adata)
    if group_by not in adata.obs:
        raise KeyError(f"group_by column {group_by!r} not found")
    matrix, names = _matrix_and_names(adata, use_matrix)
    groups = _observed_levels(adata.obs[group_by])
    group_values = adata.obs[group_by].to_numpy()
    columns: dict[str, np.ndarray] = {}
    for group in groups:
        rows = np.flatnonzero(group_values == group)
        columns[str(group)] = np.asarray(
            matrix[rows].mean(axis=0)
        ).ravel()
    return pd.DataFrame(columns, index=names)


def correlate_matrices(
    adata: ad.AnnData,
    use_matrix1: str,
    use_matrix2: str,
    *,
    groupby: str | None = None,
    reduced_dims: str = "X_pca",
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    seed: int = 1,
    log2_norm1: bool = True,
    log2_norm2: bool = True,
    motif_tf_names: Sequence[str] | Mapping[str, str] | None = None,
    match_by: Literal["auto", "name", "tf"] = "auto",
    padj_method: Literal["bonferroni", "bh"] = "bonferroni",
) -> pd.DataFrame:
    """Correlate features across two AnnData matrices.

    Exact feature-name matching is used when possible. For a gene matrix and a
    motif matrix, ``match_by="auto"`` falls back to matching each motif variant
    to its TF symbol and then to the corresponding gene feature. This makes
    ``CEBPA_1`` / ``CEBPA_2`` correlate against the ``CEBPA`` gene without
    depending on ArchPy or ArchRProject objects.
    """
    require_anndata(adata)
    if match_by not in {"auto", "name", "tf"}:
        raise ValidationError("match_by must be 'auto', 'name', or 'tf'")
    if padj_method not in {"bonferroni", "bh"}:
        raise ValidationError("padj_method must be 'bonferroni' or 'bh'")
    matrix1, names1, key1 = _resolve_matrix_and_names(adata, use_matrix1)
    matrix2, names2, key2 = _resolve_matrix_and_names(adata, use_matrix2)
    motif_side = _motif_matrix_side(key1, key2)
    resolved_match = _resolve_match_mode(
        match_by,
        names1,
        names2,
        motif_side=motif_side,
    )
    if resolved_match == "name":
        idx1, idx2, matched_names = _match_feature_names(names1, names2)
    else:
        if motif_side is None:
            raise ValidationError(
                "TF-based matching requires one gene matrix and one motif matrix"
            )
        motif_names = names1 if motif_side == "first" else names2
        tf_names = _resolve_motif_tf_names(
            adata,
            key1 if motif_side == "first" else key2,
            motif_names,
            motif_tf_names,
        )
        if motif_side == "first":
            gene_indices, motif_indices, matched_names = _match_tf_to_genes(
                motif_names,
                names2,
                tf_names,
            )
            idx1 = motif_indices
            idx2 = gene_indices
        else:
            gene_indices, motif_indices, matched_names = _match_tf_to_genes(
                motif_names,
                names1,
                tf_names,
            )
            idx1 = gene_indices
            idx2 = motif_indices
    if idx1.size == 0:
        raise ValidationError("No matching feature names between matrices")
    groups = _resolve_cell_groups(
        adata,
        n_cells=adata.n_obs,
        groupby=groupby,
        reduced_dims=reduced_dims,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )
    if len(groups) < 3:
        raise ValidationError(
            "Matrix correlation requires at least three cell groups"
        )
    grouped1 = _group_means(_columns(matrix1, idx1), groups)
    grouped2 = _group_means(_columns(matrix2, idx2), groups)
    if log2_norm1 and grouped1.size and np.nanmin(grouped1) >= 0:
        grouped1 = np.log2(grouped1 + 1.0)
    if log2_norm2 and grouped2.size and np.nanmin(grouped2) >= 0:
        grouped2 = np.log2(grouped2 + 1.0)
    correlations = _row_correlations(
        np.arange(len(idx1), dtype=np.int32),
        np.arange(len(idx2), dtype=np.int32),
        grouped1,
        grouped2,
    )
    pvalues, padj = _correlation_pvalues(
        correlations,
        len(groups),
        method=padj_method,
    )
    frame = pd.DataFrame(
        {
            "name": matched_names,
            "feature1": [names1[index] for index in idx1],
            "feature2": [names2[index] for index in idx2],
            "cor": correlations,
            "pval": pvalues,
            "padj": padj,
            "matrix1": key1,
            "matrix2": key2,
        }
    )
    frame.attrs["n_groups"] = int(len(groups))
    frame.attrs["correlation_grouping"] = (
        "knn_metacells" if groupby is None else f"obs:{groupby}"
    )
    frame.attrs["padj_method"] = padj_method
    return frame


def identify_positive_tf_regulators(
    adata: ad.AnnData,
    *,
    group_by: str | None = "Clusters",
    gene_matrix: str = "GeneScoreMatrix",
    motif_matrix: str = "MotifMatrix",
    reduced_dims: str = "IterativeLSI",
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    seed: int = 1,
    cor_threshold: float = 0.5,
    padj_threshold: float = 0.01,
    delta_quantile: float = 0.75,
    log2_norm_gene: bool = True,
    log2_norm_motif: bool = True,
    motif_tf_names: Sequence[str] | Mapping[str, str] | None = None,
    name: str = "PositiveTFRegulators",
    force: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Identify positive TF regulators from motif activity and gene scores.

    The workflow follows the ArchR logic without using ArchPy:

    1. compute motif z-score ``group_by`` means and each motif's max delta;
    2. correlate every motif variant with its TF gene across non-overlapping
       KNN metacells from ``reduced_dims``, using Bonferroni adjustment;
    3. retain the strongest motif variant for each TF;
    4. call a TF positive when ``cor > cor_threshold``,
       ``padj < padj_threshold``, and ``max_delta`` is above the requested
       delta quantile.
    """
    require_anndata(adata)
    if not force and name in adata.uns:
        return get_positive_tf_regulators(adata, name=name)
    if not 0 < delta_quantile < 1:
        raise ValidationError("delta_quantile must be between 0 and 1")
    if not -1 <= cor_threshold <= 1:
        raise ValidationError("cor_threshold must be between -1 and 1")
    if not 0 < padj_threshold <= 1:
        raise ValidationError("padj_threshold must be in (0, 1]")
    if group_by is not None and group_by not in adata.obs:
        raise KeyError(f"group_by column {group_by!r} not found")

    motif_values, motif_names, motif_key = _resolve_matrix_and_names(
        adata,
        motif_matrix,
    )
    if not _is_motif_matrix_key(motif_key):
        raise ValidationError(
            f"motif_matrix {motif_matrix!r} did not resolve to a motif matrix "
            f"(resolved key: {motif_key!r})"
        )
    tf_names = _resolve_motif_tf_names(
        adata,
        motif_key,
        motif_names,
        motif_tf_names,
    )
    max_delta_groups = _resolve_cell_groups(
        adata,
        n_cells=adata.n_obs,
        groupby=group_by,
        reduced_dims=reduced_dims,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )
    if len(max_delta_groups) < 3:
        raise ValidationError(
            "Positive TF-regulator identification requires at least three groups"
        )
    motif_group = _group_means(motif_values, max_delta_groups)
    row_ranges = _row_ranges(motif_group)
    delta_lookup: dict[str, float] = {}
    for index, motif in enumerate(motif_names):
        if motif not in delta_lookup:
            delta_lookup[motif] = float(row_ranges[index])

    correlations = correlate_matrices(
        adata,
        gene_matrix,
        motif_matrix,
        groupby=None,
        reduced_dims=reduced_dims,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
        log2_norm1=log2_norm_gene,
        log2_norm2=log2_norm_motif,
        motif_tf_names=tf_names,
        match_by="tf",
        padj_method="bonferroni",
    )
    if correlations.empty:
        raise ValidationError(
            "No motif variants matched gene features for Positive TF analysis"
        )
    n_correlation_groups = int(correlations.attrs.get("n_groups", 0))
    correlation_grouping = str(
        correlations.attrs.get("correlation_grouping", "knn_metacells")
    )
    correlations = correlations.copy()
    gene_features = correlations["feature1"].astype(str)
    motif_features = correlations["feature2"].astype(str)
    correlations["gene"] = gene_features.to_numpy()
    correlations["motif"] = motif_features.to_numpy()
    correlations["tf"] = correlations["name"].astype(str)
    correlations["max_delta"] = [
        delta_lookup.get(motif, np.nan) for motif in motif_features
    ]
    correlations["_abs_cor"] = np.abs(
        correlations["cor"].to_numpy(dtype=float)
    )
    correlations = (
        correlations.sort_values("_abs_cor", ascending=False, kind="stable")
        .drop_duplicates("tf", keep="first")
        .drop(columns="_abs_cor")
        .reset_index(drop=True)
    )
    finite_delta = correlations["max_delta"].to_numpy(dtype=float)
    finite_delta = finite_delta[np.isfinite(finite_delta)]
    delta_threshold = (
        float(np.quantile(finite_delta, float(delta_quantile)))
        if finite_delta.size
        else np.inf
    )
    is_regulator = (
        (correlations["cor"].to_numpy(dtype=float) > float(cor_threshold))
        & (correlations["padj"].to_numpy(dtype=float) < float(padj_threshold))
        & (correlations["max_delta"].to_numpy(dtype=float) > delta_threshold)
    )
    correlations["TFRegulator"] = np.where(is_regulator, "YES", "NO")
    result = correlations[
        [
            "tf",
            "motif",
            "gene",
            "cor",
            "pval",
            "padj",
            "max_delta",
            "TFRegulator",
        ]
    ].copy()
    adata.uns[name] = {
        column: result[column].to_numpy().tolist()
        for column in result.columns
    }
    adata.uns[f"{name}_params"] = {
        "group_by": str(group_by) if group_by is not None else "KNN_metacells",
        "gene_matrix": str(gene_matrix),
        "motif_matrix": str(motif_key),
        "reduced_dims": str(reduced_dims),
        "n_groups": int(len(max_delta_groups)),
        "n_max_delta_groups": int(len(max_delta_groups)),
        "n_correlation_groups": n_correlation_groups,
        "max_delta_grouping": (
            f"obs:{group_by}" if group_by is not None else "knn_metacells"
        ),
        "correlation_grouping": correlation_grouping,
        "padj_method": "bonferroni",
        "k": int(k),
        "knn_iteration": int(knn_iteration),
        "overlap_cutoff": float(overlap_cutoff),
        "seed": int(seed),
        "n_tfs": int(len(result)),
        "cor_threshold": float(cor_threshold),
        "padj_threshold": float(padj_threshold),
        "delta_quantile": float(delta_quantile),
        "max_delta_threshold": float(delta_threshold),
        "log2_norm_gene": bool(log2_norm_gene),
        "log2_norm_motif": bool(log2_norm_motif),
    }
    if verbose:
        log_message(
            f"Identified {int((result['TFRegulator'] == 'YES').sum())} "
            f"positive TF regulators from {len(result)} matched TFs",
            verbose=True,
        )
    return result


def get_positive_tf_regulators(
    adata: ad.AnnData,
    *,
    name: str = "PositiveTFRegulators",
    only_positive: bool = False,
) -> pd.DataFrame:
    """Retrieve Positive TF-regulator results stored in ``adata.uns``."""
    require_anndata(adata)
    stored = adata.uns.get(name)
    if stored is None:
        raise ValidationError(
            "No Positive TF-regulator result found. "
            "Run identify_positive_tf_regulators() first."
        )
    frame = (
        stored.copy()
        if isinstance(stored, pd.DataFrame)
        else pd.DataFrame(stored)
    )
    required = {
        "tf",
        "motif",
        "gene",
        "cor",
        "pval",
        "padj",
        "max_delta",
        "TFRegulator",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValidationError(
            f"Stored Positive TF result is missing columns: {sorted(missing)}"
        )
    if only_positive:
        frame = frame.loc[
            frame["TFRegulator"].astype(str).str.upper() == "YES"
        ]
    return frame.reset_index(drop=True)


def _resolve_gene_matrix(
    adata: ad.AnnData,
    gene_adata: ad.AnnData | None,
) -> tuple[sparse.csr_matrix, list[str], np.ndarray | None, np.ndarray | None]:
    if gene_adata is not None:
        require_anndata(gene_adata)
        gene_matrix = get_peak_matrix(gene_adata)
        gene_names = [str(name) for name in gene_adata.var_names]
        if adata.obs_names.equals(gene_adata.obs_names):
            return gene_matrix, gene_names, None, None
        common = [name for name in adata.obs_names if name in set(gene_adata.obs_names)]
        if len(common) < 3:
            raise ValidationError(
                "Peak and gene AnnData objects must share at least three cells"
            )
        peak_positions = adata.obs_names.get_indexer(common)
        gene_positions = gene_adata.obs_names.get_indexer(common)
        return (
            gene_matrix,
            gene_names,
            np.asarray(peak_positions, dtype=np.int64),
            np.asarray(gene_positions, dtype=np.int64),
        )

    candidates = [
        ("GeneIntegrationMatrix", ("GeneIntegrationMatrix_genes", "GeneIntegrationMatrix_names")),
        ("GeneExpressionMatrix", ("GeneExpressionMatrix_genes", "GeneExpressionMatrix_names")),
        ("GeneScoreMatrix", ("GeneScoreMatrix_genes", "GeneScoreMatrix_names", "gene_score_varnames")),
    ]
    for key, uns_options in candidates:
        if key not in adata.obsm:
            continue
        names = next(
            (adata.uns.get(option) for option in uns_options if adata.uns.get(option) is not None),
            None,
        )
        if names is None:
            raise ValidationError(
                f"obsm[{key!r}] exists but no gene names were found in uns"
            )
        matrix = np.asarray(adata.obsm[key], dtype=np.float64)
        if matrix.shape[0] != adata.n_obs:
            raise DimensionError(
                f"obsm[{key!r}] must have {adata.n_obs} rows, got {matrix.shape}"
            )
        return (
            sparse.csr_matrix(matrix),
            [str(name) for name in names],
            None,
            None,
        )
    raise ValidationError(
        "No gene-expression matrix found. Pass gene_adata or provide "
        "obsm['GeneIntegrationMatrix'] / obsm['GeneScoreMatrix'] with gene names in uns."
    )


def _gene_expression_lookup(gene_names: list[str]) -> dict[str, int]:
    lookup = {name: index for index, name in enumerate(gene_names)}
    for index, name in enumerate(gene_names):
        lookup.setdefault(name.split(".")[0], index)
    return lookup


def _resolve_cell_groups(
    adata: ad.AnnData,
    *,
    n_cells: int,
    cell_indices: np.ndarray | None = None,
    groupby: str | None,
    reduced_dims: str,
    k: int,
    knn_iteration: int,
    overlap_cutoff: float,
    seed: int,
) -> list[np.ndarray]:
    obs = (
        adata.obs
        if cell_indices is None
        else adata.obs.iloc[np.asarray(cell_indices, dtype=np.int64)]
    )
    if groupby is not None:
        if groupby not in obs:
            raise KeyError(f"groupby column {groupby!r} not found")
        values = obs[groupby].iloc[:n_cells].to_numpy()
        if pd.isna(values).any():
            raise ValidationError(f"obs[{groupby!r}] contains missing values")
        groups = [
            np.flatnonzero(values == level)
            for level in _observed_levels(obs[groupby].iloc[:n_cells])
        ]
        if len(groups) < 3:
            raise ValidationError(
                "At least three groups are required for correlation analysis"
            )
        return groups

    coords = get_reduced_dims(adata, reduced_dims)
    if cell_indices is not None:
        coords = coords[np.asarray(cell_indices, dtype=np.int64)]
    if coords.shape[0] != n_cells:
        raise DimensionError(
            f"Reduced dimensions have {coords.shape[0]} cells, expected {n_cells}"
        )
    return _build_cell_aggregates_from_coords(
        coords,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )


def _build_cell_aggregates_from_coords(
    coords: np.ndarray,
    *,
    k: int,
    knn_iteration: int,
    overlap_cutoff: float,
    seed: int,
) -> list[np.ndarray]:
    n_cells = coords.shape[0]
    if n_cells < 3:
        raise ValidationError(
            "At least three cells are required to construct aggregates"
        )
    k_effective = min(max(2, int(k)), n_cells)
    iteration_count = max(1, int(knn_iteration))
    tree = cKDTree(coords)
    rng = np.random.default_rng(int(seed))
    query_indices = rng.choice(
        n_cells,
        size=iteration_count,
        replace=n_cells < iteration_count,
    )
    _, neighbors = tree.query(coords[query_indices], k=k_effective)
    neighbors = np.asarray(neighbors, dtype=np.int32)
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    cutoff = int(overlap_cutoff * k_effective)
    kept: list[np.ndarray] = []
    for candidate in neighbors:
        if all(
            np.intersect1d(candidate, existing, assume_unique=True).size <= cutoff
            for existing in kept
        ):
            kept.append(candidate)
    if len(kept) < 3:
        return [np.asarray([index], dtype=np.int64) for index in range(n_cells)]
    return [np.asarray(group, dtype=np.int64) for group in kept]


def _rank_quantiles(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    result = np.full(array.shape, np.nan, dtype=float)
    finite = np.isfinite(array)
    if not np.any(finite):
        return result
    order = np.argsort(array[finite])
    ranks = np.empty(order.size, dtype=float)
    ranks[order] = (np.arange(order.size) + 0.5) / order.size
    result[finite] = ranks
    return result


def _group_means(
    matrix: sparse.spmatrix | np.ndarray,
    groups: list[np.ndarray],
) -> np.ndarray:
    csr = (
        matrix.tocsr()
        if sparse.issparse(matrix)
        else sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    )
    output = np.zeros((csr.shape[1], len(groups)), dtype=np.float64)
    for group_index, rows in enumerate(groups):
        output[:, group_index] = np.asarray(
            csr[rows, :].mean(axis=0)
        ).ravel()
    return output


def _row_correlations(
    index_x: np.ndarray,
    index_y: np.ndarray,
    matrix_x: np.ndarray,
    matrix_y: np.ndarray,
) -> np.ndarray:
    index_x = np.ascontiguousarray(index_x, dtype=np.int32)
    index_y = np.ascontiguousarray(index_y, dtype=np.int32)
    matrix_x = np.ascontiguousarray(matrix_x, dtype=np.float64)
    matrix_y = np.ascontiguousarray(matrix_y, dtype=np.float64)
    try:
        from .pwmscan import _scan_cy

        return np.asarray(
            _scan_cy.row_cor(
                index_x,
                index_y,
                matrix_x,
                matrix_y,
                n_threads=max(1, (os.cpu_count() or 2) // 2),
            ),
            dtype=float,
        )
    except ImportError:
        return _row_correlations_numpy(
            index_x, index_y, matrix_x, matrix_y
        )


def _row_correlations_numpy(
    index_x: np.ndarray,
    index_y: np.ndarray,
    matrix_x: np.ndarray,
    matrix_y: np.ndarray,
) -> np.ndarray:
    x = matrix_x[index_x]
    y = matrix_y[index_y]
    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)
    numerator = np.sum(x_centered * y_centered, axis=1)
    denominator = np.sqrt(
        np.sum(x_centered**2, axis=1) * np.sum(y_centered**2, axis=1)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(index_x), np.nan, dtype=float),
        where=denominator > 0,
    )


def _matrix_and_names(
    adata: ad.AnnData,
    use_matrix: str,
) -> tuple[sparse.spmatrix | np.ndarray, list[str]]:
    matrix, names, _ = _resolve_matrix_and_names(adata, use_matrix)
    return matrix, names


def _resolve_matrix_and_names(
    adata: ad.AnnData,
    use_matrix: str,
) -> tuple[sparse.spmatrix | np.ndarray, list[str], str]:
    requested = "X" if use_matrix in (None, "") else str(use_matrix)
    lower = requested.lower()
    if lower in {"motifmatrix", "motifmatrix_z"}:
        key = "MotifMatrix_z"
        if key not in adata.obsm:
            raise ValidationError("obsm['MotifMatrix_z'] is not available")
        matrix = adata.obsm[key]
    elif lower in {"motifmatrix_deviations", "deviationsmatrix"}:
        key = "MotifMatrix_deviations"
        if key not in adata.obsm:
            raise ValidationError(
                "obsm['MotifMatrix_deviations'] is not available"
            )
        matrix = adata.obsm[key]
    elif requested in adata.obsm:
        key = requested
        matrix = adata.obsm[key]
    elif requested in adata.layers:
        key = requested
        matrix = get_peak_matrix(adata, layer=key)
    elif lower in {"x", "peakmatrix", "tilematrix"}:
        key = "X"
        matrix = get_peak_matrix(adata)
    else:
        raise ValidationError(
            f"Matrix {use_matrix!r} not found in X, layers, or obsm"
        )

    shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    if len(shape) != 2 or shape[0] != adata.n_obs:
        raise DimensionError(
            f"Matrix {requested!r} must have {adata.n_obs} rows, got {shape}"
        )
    if not sparse.issparse(matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
    names = _feature_names_for_uns(adata, key, fallback_names=shape[1])
    if len(names) != shape[1]:
        raise DimensionError(
            f"Matrix {key!r} has {shape[1]} features but "
            f"{len(names)} feature names were resolved"
        )
    return matrix, names, key


def _feature_names_for_uns(
    adata: ad.AnnData,
    key: str,
    *,
    fallback_names: int,
) -> list[str]:
    candidates = [
        f"{key}_names",
        f"{key}_genes",
        f"{key}_features",
    ]
    suffix_stripped = re.sub(
        r"(?:_z|_deviations|_imputed)$",
        "",
        key,
    )
    if suffix_stripped != key:
        candidates.extend(
            [
                f"{suffix_stripped}_names",
                f"{suffix_stripped}_genes",
                f"{suffix_stripped}_features",
            ]
        )
    if _is_motif_matrix_key(key):
        candidates.extend(["MotifMatrix_names", "Motif_motif_names"])
    if key in {"GeneScoreMatrix", "GeneScoreMatrix_imputed"}:
        candidates.append("gene_score_varnames")
    for option in candidates:
        values = adata.uns.get(option)
        if values is None:
            continue
        names = [str(value) for value in np.asarray(values).ravel().tolist()]
        if names:
            return names
    return [f"feature_{index}" for index in range(int(fallback_names))]


def _columns(
    matrix: sparse.spmatrix | np.ndarray,
    indices: np.ndarray,
) -> sparse.spmatrix | np.ndarray:
    if sparse.issparse(matrix):
        return matrix.tocsr()[:, indices]
    return np.asarray(matrix, dtype=np.float64)[:, indices]


def _is_motif_matrix_key(key: str) -> bool:
    lower = str(key).lower()
    return "motif" in lower or "deviation" in lower


def _motif_matrix_side(
    key1: str,
    key2: str,
) -> Literal["first", "second"] | None:
    first = _is_motif_matrix_key(key1)
    second = _is_motif_matrix_key(key2)
    if first and not second:
        return "first"
    if second and not first:
        return "second"
    if first and second:
        return None
    return None


def _resolve_match_mode(
    match_by: Literal["auto", "name", "tf"],
    names1: list[str],
    names2: list[str],
    *,
    motif_side: Literal["first", "second"] | None,
) -> Literal["name", "tf"]:
    if match_by != "auto":
        return match_by
    if set(names1).intersection(names2):
        return "name"
    return "tf" if motif_side is not None else "name"


def _match_feature_names(
    names1: list[str],
    names2: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    lookup2: dict[str, int] = {}
    for index, name in enumerate(names2):
        lookup2.setdefault(str(name), index)
    index1: list[int] = []
    index2: list[int] = []
    matched: list[str] = []
    for first_index, name in enumerate(names1):
        second_index = lookup2.get(str(name))
        if second_index is None:
            continue
        index1.append(first_index)
        index2.append(second_index)
        matched.append(str(name))
    return (
        np.asarray(index1, dtype=np.int32),
        np.asarray(index2, dtype=np.int32),
        matched,
    )


def _match_tf_to_genes(
    motif_names: list[str],
    gene_names: list[str],
    tf_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return ``(gene_indices, motif_indices, matched_tf_names)``."""
    if len(motif_names) != len(tf_names):
        raise ValidationError(
            "motif_tf_names must align one-to-one with motif features"
        )
    gene_lookup: dict[str, int] = {}
    for index, gene in enumerate(gene_names):
        text = str(gene)
        gene_lookup.setdefault(text, index)
        gene_lookup.setdefault(text.upper(), index)
        gene_lookup.setdefault(text.split(".")[0], index)
        gene_lookup.setdefault(text.split(".")[0].upper(), index)
    gene_indices: list[int] = []
    motif_indices: list[int] = []
    matched: list[str] = []
    for motif_index, (motif, tf) in enumerate(zip(motif_names, tf_names)):
        tf_text = str(tf).strip()
        if not tf_text:
            tf_text = _clean_motif_variant(str(motif))
        gene_index = gene_lookup.get(tf_text)
        if gene_index is None:
            gene_index = gene_lookup.get(tf_text.upper())
        if gene_index is None:
            continue
        gene_indices.append(gene_index)
        motif_indices.append(motif_index)
        matched.append(tf_text)
    return (
        np.asarray(gene_indices, dtype=np.int32),
        np.asarray(motif_indices, dtype=np.int32),
        matched,
    )


def _resolve_motif_tf_names(
    adata: ad.AnnData,
    matrix_key: str,
    motif_names: list[str],
    provided: Sequence[str] | Mapping[str, str] | None,
) -> list[str]:
    if provided is not None:
        if isinstance(provided, Mapping):
            return [
                str(
                    provided.get(
                        motif,
                        provided.get(
                            _clean_motif_variant(motif),
                            _clean_motif_variant(motif),
                        ),
                    )
                )
                for motif in motif_names
            ]
        values = [str(value) for value in provided]
        if len(values) != len(motif_names):
            raise ValidationError(
                "motif_tf_names must contain one TF name per motif feature"
            )
        return values

    base = re.sub(r"(?:_z|_deviations|_imputed)$", "", matrix_key)
    candidates = [
        f"{matrix_key}_tf_names",
        f"{matrix_key}_motif_tf_names",
        f"{base}_tf_names",
        f"{base}_motif_tf_names",
        "MotifMatrix_tf_names",
        "Motif_motif_tf_names",
    ]
    seen: set[str] = set()
    for option in candidates:
        if option in seen:
            continue
        seen.add(option)
        values = adata.uns.get(option)
        if values is None:
            continue
        resolved = [str(value) for value in np.asarray(values).ravel().tolist()]
        if len(resolved) != len(motif_names):
            raise ValidationError(
                f"uns[{option!r}] has {len(resolved)} values but the motif "
                f"matrix has {len(motif_names)} features"
            )
        return resolved
    return [_clean_motif_variant(name) for name in motif_names]


def _clean_motif_variant(name: str) -> str:
    cleaned = re.sub(r"_\d+$", "", str(name).strip())
    cleaned = re.sub(r"\(var\.?\s*\d+\)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned or str(name)


def _correlation_pvalues(
    correlations: np.ndarray,
    n_groups: int,
    *,
    method: Literal["bonferroni", "bh"] = "bonferroni",
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(correlations, dtype=float)
    degrees = int(n_groups) - 2
    if degrees < 1:
        raise ValidationError(
            "Correlation inference requires at least three cell groups"
        )
    pvalues = np.ones_like(values, dtype=float)
    finite = np.isfinite(values)
    clipped = np.clip(values[finite], -0.999999, 0.999999)
    t_stat = clipped * np.sqrt(
        degrees / np.maximum(1.0 - clipped**2, 1e-15)
    )
    pvalues[finite] = 2.0 * student_t.sf(np.abs(t_stat), degrees)
    pvalues[~finite] = np.nan
    if method == "bh":
        return pvalues, _bh_fdr(pvalues)
    if method != "bonferroni":
        raise ValidationError("method must be 'bonferroni' or 'bh'")
    adjusted = np.full_like(pvalues, np.nan, dtype=float)
    total_count = int(values.size)
    adjusted[finite] = np.minimum(
        pvalues[finite] * total_count,
        1.0,
    )
    return pvalues, adjusted


def _row_ranges(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    ranges = np.full(values.shape[0], np.nan, dtype=float)
    for row_index, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if finite.size:
            ranges[row_index] = float(np.max(finite) - np.min(finite))
    return ranges


__all__ = [
    "add_co_accessibility",
    "add_peak2gene_links",
    "correlate_matrices",
    "get_co_accessibility",
    "get_group_se",
    "get_peak2gene_links",
    "get_positive_tf_regulators",
    "identify_positive_tf_regulators",
]
