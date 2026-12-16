"""Perception-aware dot plot primitive."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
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
from ._perceptual import scale_dot_radius
from .style import apply_plotly_theme


def plot_dot(
    view: SingleCellView | Any,
    genes: list[str],
    groupby: str,
    *,
    scale_by: Literal["gene", "group", "none"] = "gene",
    dot_scale: Literal["linear", "sqrt", "log1p"] = "sqrt",
    color_clip: float | None = 2.5,
    cmap: str = "pyguanaco_zscore",
    show_values: bool = False,
    group_order: list[Any] | None = None,
    gene_order: list[str] | None = None,
    selection: CellSelection | None = None,
    **kwargs,
) -> go.Figure:
    """Create a dot plot with optional perceptual size/color transforms."""
    cell_view = ensure_view(view)
    gene_names = resolve_gene_order(normalize_genes(genes), gene_order)
    group_means, fractions = aggregate_group_statistics(
        cell_view,
        gene_names,
        groupby,
        group_order=group_order,
        selection=selection,
    )
    color_values = compute_color_values(group_means, scale_by, color_clip)
    cmin, cmax = color_range(color_values, scale_by=scale_by, color_clip=color_clip)
    radii = scale_dot_radius(fractions.to_numpy(), method=dot_scale)

    groups = group_means.index.tolist()
    x_values = gene_names * len(groups)
    y_values = [group for group in groups for _ in gene_names]
    means_flat = group_means.to_numpy().ravel()
    fractions_flat = fractions.to_numpy().ravel()
    colors_flat = color_values.to_numpy().ravel()
    customdata = np.column_stack([means_flat, fractions_flat, colors_flat])

    colorbar_title = "z-score" if scale_by != "none" else "平均表达"
    marker = {
        "size": radii.ravel(),
        "color": colors_flat,
        "colorscale": to_plotly_colorscale(cmap),
        "cmin": cmin,
        "cmax": cmax,
        "showscale": True,
        "colorbar": {"title": colorbar_title},
        "line": {"width": 0.5, "color": "rgba(255,255,255,0.75)"},
        "opacity": 0.95,
    }
    trace = go.Scatter(
        x=x_values,
        y=y_values,
        mode="markers",
        marker=marker,
        customdata=customdata,
        hovertemplate=(
            "基因: %{x}<br>"
            "分组: %{y}<br>"
            "平均表达: %{customdata[0]:.4g}<br>"
            "检出比例: %{customdata[1]:.2%}<br>"
            "颜色映射值: %{customdata[2]:.4g}"
            "<extra></extra>"
        ),
        name="",
        showlegend=False,
    )
    figure = go.Figure(data=[trace])

    annotations: list[dict[str, Any]] = []
    if show_values:
        for group_index, group in enumerate(groups):
            for gene_index, gene in enumerate(gene_names):
                mean = group_means.iat[group_index, gene_index]
                fraction = fractions.iat[group_index, gene_index]
                mean_text = "NA" if np.isnan(mean) else f"{mean:.2g}"
                fraction_text = "NA" if np.isnan(fraction) else f"{fraction:.0%}"
                annotations.append(
                    {
                        "x": gene,
                        "y": group,
                        "text": f"{mean_text}\n{fraction_text}",
                        "showarrow": False,
                        "font": {"size": 7, "color": "#111827"},
                        "align": "center",
                        "xref": "x",
                        "yref": "y",
                    }
                )

    default_width = max(520, 56 * len(gene_names) + 150)
    default_height = max(340, 32 * len(groups) + 130)
    figure.update_layout(
        template="plotly_white",
        width=default_width,
        height=default_height,
        annotations=annotations,
        xaxis={
            "title": "基因",
            "type": "category",
            "categoryorder": "array",
            "categoryarray": gene_names,
        },
        yaxis={
            "title": groupby,
            "type": "category",
            "categoryorder": "array",
            "categoryarray": groups,
            "autorange": "reversed",
        },
        margin={"l": 90, "r": 30, "t": 50, "b": 70},
        hovermode="closest",
    )
    apply_plotly_theme(figure, base_size=10)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure
