"""Expression-matrix heatmap primitive."""

from __future__ import annotations

from typing import Any, Literal

import plotly.graph_objects as go

from ..data import CellSelection, SingleCellView
from ..palettes import to_plotly_colorscale
from ._common import (
    aggregate_group_statistics,
    color_range,
    compute_color_values,
    ensure_view,
    normalize_genes,
    resolve_gene_order,
)
from .style import apply_plotly_theme


def plot_matrix(
    view: SingleCellView | Any,
    genes: list[str],
    groupby: str,
    *,
    scale_by: Literal["gene", "group", "none"] = "gene",
    cmap: str = "pyguanaco_zscore",
    color_clip: float | None = 2.5,
    group_order: list[Any] | None = None,
    gene_order: list[str] | None = None,
    selection: CellSelection | None = None,
    **kwargs,
) -> go.Figure:
    """Create a gene-by-group mean-expression heatmap."""
    cell_view = ensure_view(view)
    gene_names = resolve_gene_order(normalize_genes(genes), gene_order)
    group_means, _ = aggregate_group_statistics(
        cell_view,
        gene_names,
        groupby,
        group_order=group_order,
        selection=selection,
    )
    color_values = compute_color_values(group_means, scale_by, color_clip)
    cmin, cmax = color_range(color_values, scale_by=scale_by, color_clip=color_clip)

    groups = group_means.index.tolist()
    colorbar_title = "z-score" if scale_by != "none" else "平均表达"
    trace = go.Heatmap(
        x=groups,
        y=gene_names,
        z=color_values.to_numpy().T,
        customdata=group_means.to_numpy().T,
        colorscale=to_plotly_colorscale(cmap),
        zmin=cmin,
        zmax=cmax,
        colorbar={"title": colorbar_title},
        xgap=1,
        ygap=1,
        hovertemplate=(
            "分组: %{x}<br>"
            "基因: %{y}<br>"
            "平均表达: %{customdata:.4g}<br>"
            "颜色映射值: %{z:.4g}"
            "<extra></extra>"
        ),
    )
    figure = go.Figure(data=[trace])
    figure.update_layout(
        template="plotly_white",
        width=max(480, 50 * len(groups) + 160),
        height=max(340, 28 * len(gene_names) + 130),
        xaxis={
            "title": groupby,
            "type": "category",
            "categoryorder": "array",
            "categoryarray": groups,
        },
        yaxis={
            "title": "基因",
            "type": "category",
            "categoryorder": "array",
            "categoryarray": gene_names,
            "autorange": "reversed",
        },
        margin={"l": 90, "r": 30, "t": 50, "b": 70},
    )
    apply_plotly_theme(figure, base_size=10)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure
