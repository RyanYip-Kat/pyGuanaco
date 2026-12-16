"""AnnData-native gene activity scores from scATAC accessibility."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..footprinting._core import get_peak_coordinates
from ..footprinting.genes import get_gene_annotation
from ._common import as_csr, require_shape, resolve_cell_feature_matrix


def add_gene_score_matrix(
    adata: ad.AnnData,
    *,
    use_matrix: str = "PeakMatrix",
    gene_annotation: pd.DataFrame | None = None,
    gtf_path: str | Path | None = None,
    max_dist: int = 100_000,
    distance_decay: float = 25_000.0,
    gene_types: Sequence[str] | None = None,
    name: str = "GeneScoreMatrix",
    force: bool = False,
) -> ad.AnnData:
    """Compute distance-weighted gene activity scores from peak accessibility.

    Peak weights decay exponentially with summit-to-TSS distance. The result is
    a sparse cells x genes matrix stored in ``adata.obsm[name]``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if name in adata.obsm and not force:
        return adata
    if max_dist < 0 or distance_decay <= 0:
        raise ValueError("max_dist must be >= 0 and distance_decay must be positive")

    peak_matrix, peak_names, resolved_matrix = resolve_cell_feature_matrix(
        adata, use_matrix
    )
    peak_matrix = as_csr(peak_matrix)
    require_shape(
        peak_matrix,
        n_cells=adata.n_obs,
        n_features=len(peak_names),
        label="Peak matrix",
    )
    coordinates = get_peak_coordinates(adata).reindex(peak_names)
    if coordinates.isna().any().any():
        raise ValueError("Peak coordinates could not be aligned to the selected matrix")

    genes = (
        gene_annotation.copy()
        if gene_annotation is not None
        else get_gene_annotation(adata, gtf_path)
    )
    required = {"chrom", "tss", "gene_name"}
    missing = required - set(genes.columns)
    if missing:
        raise ValueError(f"Gene annotation is missing columns: {sorted(missing)}")
    if gene_types is not None and "gene_type" in genes.columns:
        requested_types = {str(value) for value in gene_types}
        genes = genes.loc[genes["gene_type"].astype(str).isin(requested_types)]
    genes = genes.reset_index(drop=True)
    if genes.empty:
        raise ValueError("No genes remain for GeneScoreMatrix construction")

    peak_centers = (
        coordinates["start"].to_numpy(dtype=np.float64)
        + coordinates["end"].to_numpy(dtype=np.float64)
    ) / 2.0
    peak_chroms = coordinates["chrom"].astype(str).to_numpy()
    gene_chroms = genes["chrom"].astype(str).to_numpy()
    gene_tss = np.asarray(genes["tss"], dtype=np.float64)

    row_indices: list[int] = []
    col_indices: list[int] = []
    weights: list[float] = []
    for chrom in sorted(set(gene_chroms)):
        gene_positions = np.flatnonzero(gene_chroms == chrom)
        peak_positions = np.flatnonzero(peak_chroms == chrom)
        if gene_positions.size == 0 or peak_positions.size == 0:
            continue
        centers = peak_centers[peak_positions]
        order = np.argsort(centers)
        sorted_centers = centers[order]
        sorted_peak_positions = peak_positions[order]
        for gene_position in gene_positions:
            tss = float(gene_tss[gene_position])
            left = np.searchsorted(sorted_centers, tss - max_dist, side="left")
            right = np.searchsorted(sorted_centers, tss + max_dist, side="right")
            if left >= right:
                continue
            nearby_peaks = sorted_peak_positions[left:right]
            nearby_distances = np.abs(peak_centers[nearby_peaks] - tss)
            nearby_weights = np.exp(-nearby_distances / float(distance_decay))
            row_indices.extend([int(gene_position)] * len(nearby_peaks))
            col_indices.extend(int(index) for index in nearby_peaks)
            weights.extend(float(value) for value in nearby_weights)

    if not weights:
        raise ValueError(
            f"No peaks were found within {max_dist} bp of any gene TSS"
        )
    gene_by_peak = sparse.csr_matrix(
        (weights, (row_indices, col_indices)),
        shape=(len(genes), len(peak_names)),
    )
    scores = (peak_matrix @ gene_by_peak.T).tocsr()
    gene_names = genes["gene_name"].astype(str).tolist()
    gene_ids = (
        genes["gene_id"].astype(str).tolist()
        if "gene_id" in genes.columns
        else gene_names
    )
    adata.obsm[name] = scores
    adata.uns[f"{name}_names"] = np.asarray(gene_names, dtype=str)
    adata.uns[f"{name}_gene_ids"] = np.asarray(gene_ids, dtype=str)
    adata.uns[f"{name}_params"] = {
        "use_matrix": str(resolved_matrix),
        "max_dist": int(max_dist),
        "distance_decay": float(distance_decay),
        "n_genes": int(len(genes)),
        "n_peaks": int(len(peak_names)),
    }
    if name == "GeneScoreMatrix":
        adata.uns["gene_score_varnames"] = np.asarray(gene_names, dtype=str)
    return adata


def get_gene_names(
    adata: ad.AnnData,
    matrix_name: str = "GeneScoreMatrix",
) -> list[str]:
    """Return gene names aligned to a gene-level matrix."""
    _, names, _ = resolve_cell_feature_matrix(adata, matrix_name)
    return [str(name) for name in names]


def get_gene_indices(
    adata: ad.AnnData,
    gene_names: Sequence[str] | str,
    matrix_name: str = "GeneScoreMatrix",
) -> dict[str, int]:
    """Map requested gene symbols to column indices."""
    requested = [gene_names] if isinstance(gene_names, str) else list(gene_names)
    names = get_gene_names(adata, matrix_name)
    lookup = {name: index for index, name in enumerate(names)}
    return {
        str(gene): lookup[str(gene)]
        for gene in requested
        if str(gene) in lookup
    }


def get_gene_scores(
    adata: ad.AnnData,
    gene_names: Sequence[str] | str,
    matrix_name: str = "GeneScoreMatrix",
    imputed: bool = False,
    log_norm: bool = True,
    scale_to: float = 10_000.0,
) -> pd.DataFrame:
    """Retrieve selected genes from a stored gene-score matrix."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    key = matrix_name
    if imputed and not key.endswith("_imputed"):
        key = f"{key}_imputed"
    matrix, available, _ = resolve_cell_feature_matrix(adata, key)
    matrix = as_csr(matrix) if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
    shape = getattr(matrix, "shape", np.asarray(matrix).shape)
    require_shape(
        matrix,
        n_cells=adata.n_obs,
        n_features=len(available),
        label=f"Gene matrix {key!r}",
    )
    requested = [gene_names] if isinstance(gene_names, str) else list(gene_names)
    lookup = {str(name): index for index, name in enumerate(available)}
    selected_names = [str(gene) for gene in requested if str(gene) in lookup]
    if not selected_names:
        raise KeyError(
            f"None of the requested genes were found in {key!r}: {requested[:5]}"
        )
    indices = [lookup[name] for name in selected_names]
    totals = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    subset = matrix[:, indices]
    if sparse.issparse(subset):
        dense = subset.toarray().astype(float)
    else:
        dense = np.asarray(subset, dtype=float)
    if log_norm:
        if not np.isfinite(dense).all():
            raise ValueError("Gene score matrix contains non-finite values")
        if dense.min() >= 0:
            denominators = np.maximum(totals, 1e-12)
            dense = np.log2(
                dense / denominators[:, np.newaxis] * float(scale_to) + 1.0
            )
    return pd.DataFrame(dense, index=adata.obs_names, columns=selected_names)


def get_marker_gene_scores(
    adata: ad.AnnData,
    markers: dict[str, Sequence[str]],
    matrix_name: str = "GeneScoreMatrix",
    imputed: bool = False,
    log_norm: bool = True,
) -> pd.DataFrame:
    """Retrieve a combined marker-gene score table."""
    all_genes = sorted(
        {
            str(gene)
            for values in markers.values()
            for gene in values
        }
    )
    return get_gene_scores(
        adata,
        all_genes,
        matrix_name=matrix_name,
        imputed=imputed,
        log_norm=log_norm,
    )


def color_by_gene_score(
    adata: ad.AnnData,
    gene_name: str,
    embedding: str = "UMAP",
    imputed: bool = False,
    log_norm: bool = True,
    scale_to: float = 10_000.0,
) -> np.ndarray:
    """Return one gene's activity vector for embedding coloring."""
    del embedding
    frame = get_gene_scores(
        adata,
        [gene_name],
        imputed=imputed,
        log_norm=log_norm,
        scale_to=scale_to,
    )
    if str(gene_name) not in frame.columns:
        raise KeyError(f"Gene {gene_name!r} not found")
    return frame[str(gene_name)].to_numpy(dtype=float)


__all__ = [
    "add_gene_score_matrix",
    "color_by_gene_score",
    "get_gene_indices",
    "get_gene_names",
    "get_gene_scores",
    "get_marker_gene_scores",
]
