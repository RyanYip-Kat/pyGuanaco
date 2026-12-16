"""Shared computation helpers for matrix-like single-cell views."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import sparse

from ..data import CellSelection, SingleCellView
from ._perceptual import standardize_by_gene, standardize_by_group

ScaleBy = Literal["gene", "group", "none"]


def ensure_view(
    data: SingleCellView | Any,
    *,
    modality: str | None = None,
    embedding_key: str = "X_umap",
) -> SingleCellView:
    """Return a view, wrapping raw AnnData/MuData inputs when necessary."""
    if isinstance(data, SingleCellView):
        return data
    return SingleCellView(data, modality=modality, embedding_key=embedding_key)


def normalize_genes(genes: str | Iterable[str]) -> list[str]:
    requested = [genes] if isinstance(genes, str) else list(genes)
    if not requested:
        raise ValueError("At least one gene/feature is required")
    normalized = [str(gene) for gene in requested]
    duplicates = sorted({gene for gene in normalized if normalized.count(gene) > 1})
    if duplicates:
        raise ValueError(f"Duplicate genes are not supported: {', '.join(duplicates)}")
    return normalized


def resolve_gene_order(genes: list[str], gene_order: Iterable[str] | None) -> list[str]:
    if gene_order is None:
        return genes
    requested = [str(gene) for gene in gene_order]
    if len(set(requested)) != len(requested):
        raise ValueError("gene_order contains duplicate gene names")
    if set(requested) != set(genes):
        missing = [gene for gene in genes if gene not in requested]
        extra = [gene for gene in requested if gene not in genes]
        raise ValueError(
            "gene_order must contain every requested gene exactly once"
            f" (missing={missing}, extra={extra})"
        )
    return requested


def aggregate_group_statistics(
    view: SingleCellView | Any,
    genes: str | Iterable[str],
    groupby: str,
    *,
    group_order: Iterable[Any] | None = None,
    selection: CellSelection | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute group mean expression and detection fraction without densifying unselected genes."""
    cell_view = ensure_view(view)
    gene_names = normalize_genes(genes)
    if groupby not in cell_view.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")

    raw_groups = cell_view.obs[groupby]
    selected_mask = (
        selection.mask_for(cell_view)
        if selection is not None
        else np.ones(cell_view.n_obs, dtype=bool)
    )
    selected_group_values = raw_groups.iloc[np.flatnonzero(selected_mask)]
    if selected_group_values.isna().any():
        raise ValueError(f"obs[{groupby!r}] contains missing values among selected cells")

    if isinstance(raw_groups.dtype, pd.CategoricalDtype):
        all_levels = list(raw_groups.cat.categories)
    else:
        all_levels = list(pd.unique(raw_groups.dropna()))

    if group_order is None:
        observed_set = set(selected_group_values.tolist())
        levels = [level for level in all_levels if level in observed_set]
    else:
        levels = list(group_order)
        if not levels:
            raise ValueError("group_order must contain at least one group")
        if len(set(levels)) != len(levels):
            raise ValueError("group_order contains duplicate group labels")
        unknown = [level for level in levels if level not in set(all_levels)]
        if unknown:
            raise ValueError(f"Unknown group labels in group_order: {unknown}")

    if not levels:
        raise ValueError("No cells remain after applying the selection")

    expression = cell_view.expression(gene_names)
    matrix_kind: type[sparse.spmatrix | sparse.sparray] | None = None
    if sparse.issparse(expression):
        matrix = expression.tocsr()
        matrix_kind = type(matrix)
        if matrix.shape != (cell_view.n_obs, len(gene_names)):
            raise ValueError(
                f"Expression matrix shape {matrix.shape} does not match "
                f"({cell_view.n_obs}, {len(gene_names)})"
            )
        if matrix.data.size and not np.isfinite(matrix.data).all():
            raise ValueError("Expression values must be finite")
    else:
        matrix = np.asarray(expression, dtype=float)
        if matrix.shape != (cell_view.n_obs, len(gene_names)):
            raise ValueError(
                f"Expression matrix shape {matrix.shape} does not match "
                f"({cell_view.n_obs}, {len(gene_names)})"
            )
        if matrix.size and not np.isfinite(matrix).all():
            raise ValueError("Expression values must be finite")

    group_array = raw_groups.to_numpy()
    mean_rows: list[np.ndarray] = []
    fraction_rows: list[np.ndarray] = []
    n_genes = len(gene_names)
    for level in levels:
        rows = np.flatnonzero(selected_mask & (group_array == level))
        if rows.size == 0:
            mean_rows.append(np.full(n_genes, np.nan))
            fraction_rows.append(np.full(n_genes, np.nan))
            continue
        if matrix_kind is not None:
            block = matrix[rows, :]
            sums = np.asarray(block.sum(axis=0)).ravel().astype(float)
            nonzero = np.asarray(block.getnnz(axis=0)).ravel().astype(float)
        else:
            block = matrix[rows, :]
            sums = block.sum(axis=0)
            nonzero = np.count_nonzero(block, axis=0).astype(float)
        mean_rows.append(sums / rows.size)
        fraction_rows.append(nonzero / rows.size)

    means = pd.DataFrame(
        mean_rows,
        index=pd.Index(levels, name=groupby),
        columns=pd.Index(gene_names, name="gene"),
    )
    fractions = pd.DataFrame(
        fraction_rows,
        index=pd.Index(levels, name=groupby),
        columns=pd.Index(gene_names, name="gene"),
    )
    return means, fractions


def compute_color_values(
    group_means: pd.DataFrame,
    scale_by: ScaleBy,
    color_clip: float | None,
) -> pd.DataFrame:
    if scale_by == "gene":
        return standardize_by_gene(group_means, clip=color_clip)
    if scale_by == "group":
        return standardize_by_group(group_means, clip=color_clip)
    if scale_by == "none":
        return group_means.copy()
    raise ValueError(f"Unknown scale_by value: {scale_by!r}")


def color_range(
    values: pd.DataFrame,
    *,
    scale_by: ScaleBy,
    color_clip: float | None,
) -> tuple[float, float]:
    array = values.to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    if scale_by in {"gene", "group"}:
        if color_clip is not None:
            return -float(color_clip), float(color_clip)
        if finite.size == 0:
            return -1.0, 1.0
        limit = float(np.max(np.abs(finite)))
        return -limit, limit
    if finite.size == 0:
        return 0.0, 1.0
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if minimum == maximum:
        return minimum - 0.5, maximum + 0.5
    return minimum, maximum
