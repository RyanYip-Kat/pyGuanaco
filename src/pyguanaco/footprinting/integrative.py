"""AnnData-native peak–gene linkage using GTF gene models."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.stats import t as student_t

from ..utils.atac import resolve_reduced_dims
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
    get_gene_annotation,
)
from .motifs import _bh_fdr, _observed_levels


def add_peak2gene_links(
    adata: ad.AnnData,
    *,
    gene_adata: ad.AnnData | None = None,
    gtf_path: Any | None = None,
    use_matrix: str = "GeneIntegrationMatrix",
    groupby: str | None = None,
    reduced_dims: str = "X_lsi",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    cells_to_use: list[str] | None = None,
    exclude_chr: list[str] | None = None,
    max_dist: int = 250_000,
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    scale_to: float = 10_000.0,
    log2_norm: bool = True,
    prediction_cutoff: float | None = 0.4,
    seed: int = 1,
    layer: str | None = None,
    threads: int | None = None,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Compute ArchR-aligned peak-to-gene correlations across KNN metacells."""
    require_anndata(adata)
    if "peak2gene_links" in adata.uns and not force:
        return adata
    timer = Timer()
    del threads

    peak_matrix_full = get_peak_matrix(adata, layer=layer)
    gene_matrix_full, gene_names, peak_cell_indices, gene_cell_indices = (
        _resolve_gene_matrix(
            adata,
            gene_adata,
            use_matrix=use_matrix,
        )
    )
    if peak_cell_indices is None:
        common_cell_indices = np.arange(adata.n_obs, dtype=np.int64)
        gene_matrix = gene_matrix_full
    else:
        common_cell_indices = np.asarray(peak_cell_indices, dtype=np.int64)
        gene_matrix = gene_matrix_full[
            np.asarray(gene_cell_indices, dtype=np.int64)
        ]
    peak_matrix = peak_matrix_full[common_cell_indices]
    if peak_matrix.shape[0] != gene_matrix.shape[0]:
        raise DimensionError(
            "Peak and gene matrices have different cell counts after alignment"
        )

    keep_cells = np.ones(common_cell_indices.size, dtype=bool)
    prediction_filtered = 0
    if (
        gene_adata is None
        and prediction_cutoff is not None
        and "predictedScore" in adata.obs
    ):
        scores = pd.to_numeric(
            adata.obs["predictedScore"],
            errors="coerce",
        ).to_numpy(dtype=float)
        score_keep = np.isfinite(scores) & (
            scores > float(prediction_cutoff)
        )
        keep_cells &= score_keep[common_cell_indices]
        prediction_filtered = int((~keep_cells).sum())
    if cells_to_use is not None:
        requested_cells = {str(name) for name in cells_to_use}
        available = adata.obs_names[common_cell_indices].astype(str)
        missing = sorted(requested_cells - set(available.tolist()))
        if missing:
            raise KeyError(f"Cells not found in AnnData: {missing}")
        keep_cells &= np.isin(available, list(requested_cells))
    selected = np.flatnonzero(keep_cells)
    common_cell_indices = common_cell_indices[selected]
    peak_matrix = peak_matrix[selected]
    gene_matrix = gene_matrix[selected]
    n_cells = int(common_cell_indices.size)
    if n_cells < 3:
        raise ValidationError(
            "Peak-to-gene correlation requires at least three cells"
        )

    dims_used: list[int] = []
    resolved_scale_dims = bool(scale_dims) if scale_dims is not None else False
    if groupby is not None:
        groups = _resolve_cell_groups(
            adata,
            n_cells=n_cells,
            cell_indices=common_cell_indices,
            groupby=groupby,
            reduced_dims=reduced_dims,
            k=k,
            knn_iteration=knn_iteration,
            overlap_cutoff=overlap_cutoff,
            seed=seed,
        )
    else:
        coordinates, dims_used, resolved_scale_dims = (
            _resolve_archr_reduced_dims(
                adata,
                reduced_dims,
                dims_to_use=dims_to_use,
                scale_dims=scale_dims,
                cor_cutoff=cor_cutoff,
            )
        )
        groups = _build_cell_aggregates_from_coords(
            coordinates[common_cell_indices],
            k=k,
            knn_iteration=knn_iteration,
            overlap_cutoff=overlap_cutoff,
            seed=seed,
        )
    if len(groups) < 3:
        raise ValidationError(
            "Peak-to-gene correlation requires at least three cell groups"
        )
    group_cell_parts: list[np.ndarray] = []
    group_offsets = [0]
    for group in groups:
        mapped_cells = common_cell_indices[
            np.asarray(group, dtype=np.int64)
        ]
        group_cell_parts.append(mapped_cells)
        group_offsets.append(
            group_offsets[-1] + int(mapped_cells.size)
        )
    adata.uns["peak2gene_links_group_offsets"] = np.asarray(
        group_offsets,
        dtype=np.int32,
    )
    adata.uns["peak2gene_links_group_cells"] = np.concatenate(
        group_cell_parts
    ).astype(np.int32)

    coordinates = get_peak_coordinates(adata)
    chroms = coordinates["chrom"].astype(str).to_numpy()
    excluded = {str(chrom) for chrom in (exclude_chr or [])}
    included_peaks = np.flatnonzero(~np.isin(chroms, list(excluded)))
    if included_peaks.size == 0:
        raise ValidationError("No peaks remain after exclude_chr filtering")
    gene_chroms = _gene_feature_chroms(
        adata,
        gene_names,
        gene_adata=gene_adata,
        gtf_path=gtf_path,
    )
    if excluded and gene_chroms is not None:
        included_genes = np.flatnonzero(
            ~np.isin(gene_chroms, list(excluded))
        )
    else:
        included_genes = np.arange(len(gene_names), dtype=int)
    if included_genes.size == 0:
        raise ValidationError("No genes remain after exclude_chr filtering")

    peak_group = _normalized_group_matrix(
        peak_matrix[:, included_peaks],
        groups,
        scale_to=scale_to,
        log2_norm=log2_norm,
    )
    gene_group = _normalized_group_matrix(
        gene_matrix[:, included_genes],
        groups,
        scale_to=scale_to,
        log2_norm=log2_norm,
    )
    peak_lookup = np.full(adata.n_vars, -1, dtype=np.int32)
    peak_lookup[included_peaks] = np.arange(
        included_peaks.size,
        dtype=np.int32,
    )
    gene_lookup = np.full(len(gene_names), -1, dtype=np.int32)
    gene_lookup[included_genes] = np.arange(
        included_genes.size,
        dtype=np.int32,
    )

    expression_annotation = _expression_gene_annotation(
        adata,
        gene_names,
        gtf_path=gtf_path,
    )
    candidate_links = annotate_peaks_with_genes(
        adata,
        gtf_path=gtf_path,
        max_dist=max_dist,
        genes=expression_annotation,
    )
    if candidate_links.empty:
        raise ValidationError(
            f"No peak–gene pairs were found within {max_dist} bp of a TSS"
        )
    lookup = _gene_expression_lookup(gene_names)
    expression_indices = np.full(len(candidate_links), -1, dtype=np.int32)
    for column in ("geneName", "gene_id"):
        unresolved = expression_indices < 0
        if not unresolved.any():
            break
        mapped = candidate_links[column].astype(str).map(lookup)
        expression_indices[unresolved] = (
            mapped.loc[unresolved].fillna(-1).to_numpy(dtype=np.int32)
        )
    unresolved = expression_indices < 0
    if unresolved.any():
        base_ids = (
            candidate_links["gene_id"]
            .astype(str)
            .str.split(".")
            .str[0]
        )
        mapped = base_ids.map(lookup)
        expression_indices[unresolved] = (
            mapped.loc[unresolved].fillna(-1).to_numpy(dtype=np.int32)
        )

    candidate_links["gene_idx_expression"] = expression_indices
    peak_positions = peak_lookup[
        candidate_links["peak_idx"].to_numpy(dtype=np.int32)
    ]
    gene_positions = gene_lookup[expression_indices]
    kept = (
        (expression_indices >= 0)
        & (peak_positions >= 0)
        & (gene_positions >= 0)
        & (~candidate_links["chrom"].astype(str).isin(excluded).to_numpy())
    )
    candidate_links = candidate_links.loc[kept].reset_index(drop=True)
    peak_positions = peak_positions[kept]
    gene_positions = gene_positions[kept]
    if candidate_links.empty:
        raise ValidationError(
            "No candidate genes match the gene-expression matrix"
        )

    correlations = _row_correlations(
        peak_positions,
        gene_positions,
        peak_group,
        gene_group,
    )
    n_groups = len(groups)
    degrees = n_groups - 2
    clipped = np.clip(correlations, -0.999999, 0.999999)
    t_stat = clipped * np.sqrt(degrees / np.maximum(1.0 - clipped**2, 1e-15))
    pvalues = 2.0 * student_t.sf(np.abs(t_stat), degrees)
    pvalues = np.where(np.isfinite(correlations), pvalues, np.nan)
    fdr = _bh_fdr(pvalues)
    variance_atac = (
        peak_group.var(axis=1, ddof=1)
        if peak_group.shape[1] > 1
        else np.zeros(peak_group.shape[0], dtype=float)
    )
    variance_rna = (
        gene_group.var(axis=1, ddof=1)
        if gene_group.shape[1] > 1
        else np.zeros(gene_group.shape[0], dtype=float)
    )
    quantile_atac = _rank_quantiles(variance_atac)
    quantile_rna = _rank_quantiles(variance_rna)

    result = candidate_links.copy()
    result["correlation"] = correlations
    result["TStat"] = t_stat
    result["Pval"] = pvalues
    result["FDR"] = fdr
    result["VarATAC"] = variance_atac[peak_positions]
    result["VarRNA"] = variance_rna[gene_positions]
    result["VarQATAC"] = quantile_atac[peak_positions]
    result["VarQRNA"] = quantile_rna[gene_positions]
    result = result.sort_values(
        ["FDR", "distance", "peakName", "geneName"],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    adata.uns["peak2gene_links"] = result.to_dict(orient="list")
    adata.uns["peak2gene_links_params"] = {
        "groupby": groupby,
        "reduced_dims": reduced_dims,
        "dims_used": [int(dimension) for dimension in dims_used],
        "scale_dims": bool(resolved_scale_dims),
        "cor_cutoff": float(cor_cutoff),
        "n_groups": int(n_groups),
        "max_dist": int(max_dist),
        "scale_to": float(scale_to),
        "log2_norm": bool(log2_norm),
        "layer": layer,
        "use_matrix": str(use_matrix),
        "k": int(k),
        "knn_iteration": int(knn_iteration),
        "overlap_cutoff": float(overlap_cutoff),
        "prediction_cutoff": (
            float(prediction_cutoff)
            if prediction_cutoff is not None
            else None
        ),
        "prediction_filtered": prediction_filtered,
        "n_cells": n_cells,
        "exclude_chr": sorted(excluded),
        "seed": int(seed),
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
    fdr_cutoff: float | None = 1e-4,
    var_cutoff_atac: float | None = 0.25,
    var_cutoff_rna: float | None = 0.25,
    resolution: int = 1,
    return_loops: bool = True,
) -> pd.DataFrame:
    """Retrieve stored peak–gene links using ArchR-compatible filters."""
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
    correlations = frame["correlation"].astype(float)
    if float(cor_cutoff) >= 0:
        keep = correlations >= float(cor_cutoff)
    else:
        keep = correlations <= float(cor_cutoff)
    if fdr_cutoff is not None and "FDR" in frame:
        keep &= frame["FDR"].astype(float) <= float(fdr_cutoff)
    if var_cutoff_atac is not None and "VarQATAC" in frame:
        keep &= frame["VarQATAC"].astype(float) > float(var_cutoff_atac)
    if var_cutoff_rna is not None and "VarQRNA" in frame:
        keep &= frame["VarQRNA"].astype(float) > float(var_cutoff_rna)
    filtered = frame.loc[keep].copy()
    if return_loops and not filtered.empty:
        if {"peak_start", "peak_end"}.issubset(filtered.columns):
            peak_positions = (
                filtered["peak_start"].astype(np.int64).to_numpy()
                + filtered["peak_end"].astype(np.int64).to_numpy()
            ) // 2
        elif {"start1", "end1"}.issubset(filtered.columns):
            peak_positions = (
                filtered["start1"].astype(np.int64).to_numpy()
                + filtered["end1"].astype(np.int64).to_numpy()
            ) // 2
        else:
            raise ValidationError(
                "Peak-to-gene links require peak_start/peak_end coordinates"
            )
        if "gene_tss" in filtered:
            gene_positions = filtered["gene_tss"].astype(np.int64).to_numpy()
        elif {"start2", "end2"}.issubset(filtered.columns):
            gene_positions = (
                filtered["start2"].astype(np.int64).to_numpy()
                + filtered["end2"].astype(np.int64).to_numpy()
            ) // 2
        else:
            raise ValidationError(
                "Peak-to-gene links require gene_tss coordinates"
            )
        if resolution is not None:
            resolution_value = int(resolution)
            peak_anchors = (
                peak_positions // resolution_value
            ) * resolution_value + resolution_value // 2
            gene_anchors = (
                gene_positions // resolution_value
            ) * resolution_value + resolution_value // 2
        else:
            peak_anchors = peak_positions
            gene_anchors = gene_positions
        lower = np.minimum(peak_anchors, gene_anchors)
        upper = np.maximum(peak_anchors, gene_anchors)
        filtered["start1"] = peak_anchors
        filtered["end1"] = peak_anchors
        filtered["start2"] = gene_anchors
        filtered["end2"] = gene_anchors
        filtered["start"] = lower
        filtered["end"] = upper
        filtered["value"] = filtered["correlation"].astype(float)
        filtered = filtered.loc[filtered["end"] > filtered["start"]]
        chromosome_column = (
            "chrom" if "chrom" in filtered.columns else "seqnames"
        )
        filtered = (
            filtered.sort_values(
                ["correlation", "start", "end"],
                ascending=[False, True, True],
                kind="stable",
            )
            .drop_duplicates(
                [chromosome_column, "start", "end"],
                keep="first",
            )
            .reset_index(drop=True)
        )
    return filtered.reset_index(drop=True)


def add_co_accessibility(
    adata: ad.AnnData,
    reduced_dims: str = "X_lsi",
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

    coords, dims_used, resolved_scale_dims = _resolve_archr_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=dims_to_use,
        scale_dims=scale_dims,
        cor_cutoff=cor_cutoff,
    )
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

    groups = _build_cell_aggregates_from_coords(
        coords,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        seed=seed,
    )
    coordinates = get_peak_coordinates(adata)
    chroms = coordinates["chrom"].to_numpy()
    excluded = set(exclude_chr or [])
    included_peaks = np.flatnonzero(
        ~np.isin(chroms.astype(str), list(excluded))
    )
    if included_peaks.size < 2:
        raise ValidationError("No peaks remain after exclude_chr filtering")
    peak_group = _normalized_group_matrix(
        peak_matrix[:, included_peaks],
        groups,
        scale_to=scale_to,
        log2_norm=log2_norm,
    )
    summits = (
        coordinates["start"].to_numpy(dtype=np.int64)
        + coordinates["end"].to_numpy(dtype=np.int64)
    ) // 2
    p1_parts: list[np.ndarray] = []
    p2_parts: list[np.ndarray] = []
    for chrom in sorted(set(chroms[included_peaks].tolist())):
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

    peak_lookup = np.full(adata.n_vars, -1, dtype=np.int32)
    peak_lookup[included_peaks] = np.arange(included_peaks.size, dtype=np.int32)
    correlations = _row_correlations(
        peak_lookup[p1],
        peak_lookup[p2],
        peak_group,
        peak_group,
    )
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
    variability1 = variability[peak_lookup[p1]]
    variability2 = variability[peak_lookup[p2]]
    quantile1 = quantiles[peak_lookup[p1]]
    quantile2 = quantiles[peak_lookup[p2]]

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
            "Variability1": variability1,
            "Variability2": variability2,
            "VarQuantile1": quantile1,
            "VarQuantile2": quantile2,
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
        "dims_used": [int(dimension) for dimension in dims_used],
        "scale_dims": bool(resolved_scale_dims),
        "scale_to": float(scale_to),
        "log2_norm": bool(log2_norm),
        "exclude_chr": sorted(excluded),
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
        summit1 = (
            filtered["start1"].astype(np.int64).to_numpy()
            + filtered["end1"].astype(np.int64).to_numpy()
        ) // 2
        summit2 = (
            filtered["start2"].astype(np.int64).to_numpy()
            + filtered["end2"].astype(np.int64).to_numpy()
        ) // 2
        if resolution is not None:
            resolution_value = int(resolution)
            anchor1 = (
                summit1 // resolution_value
            ) * resolution_value + resolution_value // 2
            anchor2 = (
                summit2 // resolution_value
            ) * resolution_value + resolution_value // 2
        else:
            anchor1 = summit1
            anchor2 = summit2
        lower = np.minimum(anchor1, anchor2)
        upper = np.maximum(anchor1, anchor2)
        filtered["start1"] = anchor1
        filtered["end1"] = anchor1
        filtered["start2"] = anchor2
        filtered["end2"] = anchor2
        filtered["start"] = lower
        filtered["end"] = upper
        filtered["value"] = filtered["correlation"].astype(float)
        filtered = filtered.loc[filtered["end"] > filtered["start"]]
        if "seqnames" in filtered.columns:
            deduplicate = ["seqnames", "start", "end"]
        else:
            deduplicate = ["start", "end"]
        filtered = (
            filtered.sort_values(
                ["correlation", "start", "end"],
                ascending=[False, True, True],
                kind="stable",
            )
            .drop_duplicates(deduplicate, keep="first")
            .reset_index(drop=True)
        )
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
    frame.attrs["n_groups"] = len(groups)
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
    gene_values, gene_names, gene_key = _resolve_matrix_and_names(
        adata,
        gene_matrix,
    )
    input_signature = {
        "group_by": str(group_by) if group_by is not None else None,
        "gene_matrix": gene_key,
        "motif_matrix": motif_key,
        "reduced_dims": str(reduced_dims),
        "k": int(k),
        "knn_iteration": int(knn_iteration),
        "overlap_cutoff": float(overlap_cutoff),
        "seed": int(seed),
        "cor_threshold": float(cor_threshold),
        "padj_threshold": float(padj_threshold),
        "delta_quantile": float(delta_quantile),
        "log2_norm_gene": bool(log2_norm_gene),
        "log2_norm_motif": bool(log2_norm_motif),
        "gene_matrix_digest": _matrix_cache_digest(
            gene_values,
            gene_names,
        ),
        "motif_matrix_digest": _matrix_cache_digest(
            motif_values,
            motif_names,
        ),
        "motif_tf_names_digest": _names_cache_digest(tf_names),
    }
    if not force and name in adata.uns:
        stored_params = adata.uns.get(f"{name}_params")
        if (
            isinstance(stored_params, Mapping)
            and stored_params.get("input_signature") == input_signature
        ):
            return get_positive_tf_regulators(adata, name=name)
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
        "n_groups": len(max_delta_groups),
        "n_max_delta_groups": len(max_delta_groups),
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
        "n_tfs": len(result),
        "cor_threshold": float(cor_threshold),
        "padj_threshold": float(padj_threshold),
        "delta_quantile": float(delta_quantile),
        "max_delta_threshold": float(delta_threshold),
        "log2_norm_gene": bool(log2_norm_gene),
        "log2_norm_motif": bool(log2_norm_motif),
        "input_signature": input_signature,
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
    *,
    use_matrix: str = "GeneIntegrationMatrix",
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

    key = str(use_matrix)
    if key not in adata.obsm:
        raise ValidationError(
            f"Gene-expression matrix {key!r} is not available in adata.obsm"
        )
    options = [f"{key}_genes", f"{key}_names", f"{key}_features"]
    if key == "GeneScoreMatrix":
        options.append("gene_score_varnames")
    names = next(
        (
            adata.uns.get(option)
            for option in options
            if adata.uns.get(option) is not None
        ),
        None,
    )
    if names is None:
        raise ValidationError(
            f"obsm[{key!r}] exists but no gene names were found in uns"
        )
    raw_matrix = adata.obsm[key]
    if sparse.issparse(raw_matrix):
        matrix = sparse.csr_matrix(raw_matrix, dtype=np.float64)
    else:
        matrix = np.asarray(raw_matrix, dtype=np.float64)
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


def _gene_feature_chroms(
    adata: ad.AnnData,
    gene_names: list[str],
    *,
    gene_adata: ad.AnnData | None,
    gtf_path: Any | None,
) -> np.ndarray | None:
    if gene_adata is not None and "chrom" in gene_adata.var:
        chroms = gene_adata.var.reindex(gene_names)["chrom"].astype(str)
        if chroms.notna().any():
            return chroms.fillna("").to_numpy()
    try:
        annotation = get_gene_annotation(adata, gtf_path)
    except (ValidationError, FileNotFoundError, ValueError):
        return None
    if "chrom" not in annotation:
        return None
    lookup: dict[str, str] = {}
    for _, row in annotation.iterrows():
        chrom = str(row["chrom"])
        gene_name = str(row.get("gene_name", ""))
        gene_id = str(row.get("gene_id", ""))
        if gene_name:
            lookup.setdefault(gene_name, chrom)
        if gene_id:
            lookup.setdefault(gene_id, chrom)
            lookup.setdefault(gene_id.split(".")[0], chrom)
    return np.asarray(
        [lookup.get(str(name), "") for name in gene_names],
        dtype=str,
    )


def _expression_gene_annotation(
    adata: ad.AnnData,
    gene_names: list[str],
    *,
    gtf_path: Any | None,
) -> pd.DataFrame | None:
    try:
        annotation = get_gene_annotation(adata, gtf_path)
    except (ValidationError, FileNotFoundError, ValueError):
        return None
    required = {"chrom", "gene_name", "gene_id", "tss"}
    if not required.issubset(annotation.columns):
        return None
    names = {str(name) for name in gene_names}
    bases = {name.split(".")[0] for name in names}
    mask = (
        annotation["gene_name"].astype(str).isin(names)
        | annotation["gene_id"].astype(str).isin(names)
        | annotation["gene_id"].astype(str).str.split(".").str[0].isin(bases)
    )
    subset = annotation.loc[mask].copy()
    return subset if not subset.empty else None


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


def _resolve_archr_reduced_dims(
    adata: ad.AnnData,
    reduced_dims: str,
    *,
    dims_to_use: list[int] | int | None,
    scale_dims: bool | None,
    cor_cutoff: float | None,
) -> tuple[np.ndarray, list[int], bool]:
    if reduced_dims not in adata.obsm:
        raise ValidationError(
            f"Reduced dimensions {reduced_dims!r} not found in obsm; "
            f"available: {list(adata.obsm.keys())}"
        )
    full_width = int(np.asarray(adata.obsm[reduced_dims]).shape[1])
    if dims_to_use is None:
        requested = list(range(min(30, full_width)))
    elif isinstance(dims_to_use, (int, np.integer)):
        requested = [int(dims_to_use)]
    else:
        requested = [int(dimension) for dimension in dims_to_use]
    if not requested:
        raise ValidationError("dims_to_use must contain at least one dimension")
    if len(set(requested)) != len(requested):
        raise ValidationError("dims_to_use must not contain duplicates")
    if any(dimension < 0 or dimension >= full_width for dimension in requested):
        raise ValidationError(
            f"dims_to_use must be 0-based indices in [0, {full_width - 1}]"
        )

    params = adata.uns.get(f"{reduced_dims}_params", {})
    if not isinstance(params, dict):
        params = {}
    resolved_scale_dims = (
        bool(params.get("scaleDims", False))
        if scale_dims is None
        else bool(scale_dims)
    )
    depth_correlations = adata.uns.get(f"{reduced_dims}_depth_correlations")
    if cor_cutoff is not None and depth_correlations is not None:
        correlation_array = np.asarray(depth_correlations, dtype=float)
        if correlation_array.ndim == 2:
            row = (
                1
                if resolved_scale_dims and correlation_array.shape[0] > 1
                else 0
            )
            correlations = correlation_array[row]
        else:
            correlations = correlation_array
        if correlations.shape[0] != full_width:
            correlations = np.zeros(full_width, dtype=float)
        kept_dimensions = [
            dimension
            for dimension in requested
            if abs(float(correlations[dimension])) <= float(cor_cutoff)
        ]
        if not kept_dimensions:
            raise ValidationError(
                f"All requested dimensions exceeded cor_cutoff={cor_cutoff} "
                f"for {reduced_dims!r}"
            )
    else:
        kept_dimensions = requested

    coordinates = resolve_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=requested,
        scale_dims=resolved_scale_dims,
        cor_cutoff=cor_cutoff,
    )
    return coordinates, kept_dimensions, resolved_scale_dims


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
    ranks = rankdata(array[finite], method="average")
    result[finite] = np.trunc(ranks) / float(array[finite].size)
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


def _group_sums(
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
            csr[rows, :].sum(axis=0)
        ).ravel()
    return output


def _normalized_group_matrix(
    matrix: sparse.spmatrix | np.ndarray,
    groups: list[np.ndarray],
    *,
    scale_to: float,
    log2_norm: bool,
) -> np.ndarray:
    group_sums = _group_sums(matrix, groups)
    totals = group_sums.sum(axis=0, keepdims=True)
    normalized = group_sums * (
        float(scale_to) / np.maximum(totals, 1e-9)
    )
    if log2_norm:
        normalized = np.log2(normalized + 1.0)
    return normalized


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


def _names_cache_digest(names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        encoded = str(name).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _matrix_cache_digest(
    matrix: sparse.spmatrix | np.ndarray,
    names: Sequence[str],
) -> str:
    digest = hashlib.sha256()
    digest.update(_names_cache_digest(names).encode("ascii"))
    digest.update(str(matrix.shape).encode("ascii"))
    if sparse.issparse(matrix):
        digest.update(str(matrix.nnz).encode("ascii"))
        column_sums = np.asarray(matrix.sum(axis=0)).ravel()
    else:
        column_sums = np.nansum(
            np.asarray(matrix, dtype=np.float64),
            axis=0,
        )
    digest.update(
        np.ascontiguousarray(column_sums, dtype="<f8").tobytes()
    )
    n_rows = int(matrix.shape[0])
    sample_rows = np.unique(
        np.linspace(
            0,
            max(n_rows - 1, 0),
            num=min(32, n_rows),
            dtype=np.int64,
        )
    )
    if sample_rows.size:
        sample = matrix[sample_rows]
        if sparse.issparse(sample):
            sample = sample.toarray()
        digest.update(
            np.ascontiguousarray(sample, dtype="<f8").tobytes()
        )
    return digest.hexdigest()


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
