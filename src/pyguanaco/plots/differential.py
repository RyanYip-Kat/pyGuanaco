"""Differential-analysis and group-comparison plotting functions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage

from ..data import CellSelection, SingleCellView
from ..palettes import get_discrete_colors, to_plotly_colorscale
from ._common import aggregate_group_statistics, ensure_view
from .style import apply_plotly_theme


def marker_heatmap(
    se_marker: dict[str, Any],
    cut_off: str = "FDR <= 0.01 & Log2FC >= 0.5",
    log2_norm: bool = True,
    scale_to: float = 1e4,
    scale_rows: bool = True,
    plot_log2fc: bool = False,
    limits: tuple[float, float] = (-2, 2),
    pal: str | None = None,
    binary_cluster_rows: bool = True,
    cluster_cols: bool = True,
    n_label: int = 15,
    n_top: int | None = None,
    label_rows: bool = False,
    return_matrix: bool = False,
    transpose: bool = False,
    base_size: int = 8,
    return_plot: bool = True,
    feature_labels: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> Any:
    """Render a marker-feature heatmap from a differential-analysis result.

    When ``n_top`` is provided, features are ranked independently within each
    group, preferring features that pass ``cut_off`` and then ordering by FDR
    and Log2FC. If a group has fewer passing features than ``n_top``, remaining
    ranked features fill that group's block. Blocks are concatenated in group
    order while preserving the first occurrence of duplicate features.
    """
    assays = se_marker["assays"]
    groups = [str(group) for group in se_marker["groups"]]
    features = se_marker["features"]
    use_matrix = str(se_marker.get("params", {}).get("useMatrix", ""))
    n_features, n_groups = len(features), len(groups)
    if n_top is not None and int(n_top) < 1:
        raise ValueError("n_top must be positive or None")

    pass_matrix = _evaluate_cutoff(assays, cut_off, n_features, n_groups)
    pass_matrix[np.isnan(pass_matrix)] = False
    if plot_log2fc:
        matrix = np.asarray(
            assays.get("Log2FC", np.zeros((n_features, n_groups))),
            dtype=float,
        )
    else:
        matrix = np.asarray(
            assays.get("Mean", np.zeros((n_features, n_groups))),
            dtype=float,
        )
        if log2_norm and np.nanmin(matrix) >= 0:
            column_sums = np.maximum(np.nansum(matrix, axis=0), 1e-9)
            matrix = np.log2(
                (matrix / column_sums[None, :]) * float(scale_to) + 1.0
            )
        if scale_rows:
            row_mean = np.nanmean(matrix, axis=1, keepdims=True)
            row_sd = np.nanstd(matrix, axis=1, keepdims=True)
            row_sd[row_sd == 0] = 1.0
            matrix = (matrix - row_mean) / row_sd
    if limits is not None:
        matrix = np.clip(
            np.nan_to_num(matrix, nan=0.0),
            float(limits[0]),
            float(limits[1]),
        )
    else:
        matrix = np.nan_to_num(matrix, nan=0.0)

    row_pass = (pass_matrix > 0).sum(axis=1) > 0
    row_variance = np.nanvar(matrix, axis=1)
    row_variable = row_variance != 0
    valid_rows = row_pass & row_variable
    if n_top is None:
        selected = np.flatnonzero(valid_rows)
    else:
        selected = _select_top_markers_by_group(
            assays,
            pass_matrix,
            row_variable,
            n_top=int(n_top),
        )
    if selected.size == 0:
        raise ValueError("No markers found for the given cutOff")
    matrix = matrix[selected, :]
    pass_matrix = pass_matrix[selected, :]
    names, _ = _feature_names(features)
    row_names = [
        str(
            feature_labels.get(str(names[index]), names[index])
            if feature_labels is not None
            else names[index]
        )
        for index in selected
    ]
    if len(set(row_names)) != len(row_names):
        row_names = [f"{name} [{index}]" for index, name in enumerate(row_names)]

    if return_matrix:
        return pd.DataFrame(matrix, index=row_names, columns=groups)

    row_order = np.arange(matrix.shape[0], dtype=int)
    col_order: np.ndarray | None = None
    if n_top is not None:
        row_order = np.arange(matrix.shape[0], dtype=int)
    elif matrix.shape[0] > 1 and binary_cluster_rows:
        row_order, col_order = _binary_sort(
            matrix, pass_matrix.astype(float), cluster_cols
        )
    elif cluster_cols and matrix.shape[1] > 1:
        col_order = leaves_list(
            linkage(np.nan_to_num(matrix.T), method="complete")
        )
    matrix = matrix[row_order, :]
    row_names = [row_names[index] for index in row_order]
    pass_matrix = pass_matrix[row_order, :]
    if col_order is not None:
        matrix = matrix[:, col_order]
        groups = [groups[index] for index in col_order]
        pass_matrix = pass_matrix[:, col_order]

    if n_top is not None:
        label_positions = list(range(len(row_names)))
    else:
        label_indices: list[int] = []
        for group_index in range(len(groups)):
            scores = pass_matrix[:, group_index]
            order = np.argsort(scores)[::-1][: max(1, int(n_label))]
            label_indices.extend(
                int(index) for index in order if scores[index] > 0
            )
        label_positions = sorted(set(label_indices))

    cmap = pal or (
        "blueYellow"
        if use_matrix in {"GeneScoreMatrix", "ExpressionMatrix", "RNA", "X"}
        else "solarExtra"
    )
    if transpose:
        z = matrix.T
        x = row_names
        y = groups
        y_axis: dict[str, Any] = {"title": "Groups", "autorange": "reversed"}
    else:
        z = matrix
        x = groups
        y = row_names
        if label_rows or not label_positions:
            y_axis = {"title": "Features", "autorange": "reversed"}
        else:
            y_axis = {
                "title": "Features",
                "autorange": "reversed",
                "tickmode": "array",
                "tickvals": label_positions,
                "ticktext": [row_names[index] for index in label_positions],
            }
    colorbar_title = (
        "Log2FC"
        if plot_log2fc
        else ("Row Z-score" if scale_rows else "Value")
    )
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=to_plotly_colorscale(cmap),
            zmin=limits[0] if limits is not None else None,
            zmax=limits[1] if limits is not None else None,
            colorbar={"title": colorbar_title},
            hovertemplate=(
                "%{x}<br>%{y}<br>Value: %{z:.4g}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_layout(
        title="Marker heatmap",
        width=max(480, 60 * len(groups) + 180),
        height=max(420, 20 * len(row_names) + 160),
        xaxis={"title": "Groups" if not transpose else "Features"},
        yaxis=y_axis,
        margin={"l": 110, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    if not return_plot:
        figure.show()
        return None
    return figure


def plot_marker_heatmap(
    view: SingleCellView | Any,
    features: list[str] | None = None,
    groupby: str = "Clusters",
    *,
    selection: CellSelection | None = None,
    group_order: list[Any] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    scale_rows: bool = True,
    cluster_rows: bool = False,
    cluster_columns: bool = False,
    cmap: str = "solarExtra",
    title: str | None = None,
    base_size: int = 8,
    **kwargs: Any,
) -> go.Figure:
    """Expression/accessibility marker heatmap for an AnnData or view."""
    cell_view = ensure_view(view)
    if features is None:
        features = cell_view.var_names[:20].astype(str).tolist()
    elif isinstance(features, str):
        features = [features]
    else:
        features = [str(feature) for feature in features]
    means, _ = aggregate_group_statistics(
        cell_view,
        features,
        groupby,
        group_order=group_order,
        selection=selection,
    )
    matrix = means.to_numpy(dtype=float).T
    row_names = [
        str(
            feature_labels.get(feature, feature)
            if feature_labels is not None
            else feature
        )
        for feature in features
    ]
    col_names = [str(group) for group in means.index]
    if scale_rows and matrix.shape[1] > 1:
        row_mean = np.nanmean(matrix, axis=1, keepdims=True)
        row_sd = np.nanstd(matrix, axis=1, keepdims=True)
        row_sd[row_sd == 0] = 1.0
        matrix = (matrix - row_mean) / row_sd
    if cluster_rows and matrix.shape[0] > 2:
        order = leaves_list(linkage(np.nan_to_num(matrix), method="ward"))
        matrix = matrix[order, :]
        row_names = [row_names[index] for index in order]
    if cluster_columns and matrix.shape[1] > 2:
        order = leaves_list(linkage(np.nan_to_num(matrix.T), method="ward"))
        matrix = matrix[:, order]
        col_names = [col_names[index] for index in order]

    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=col_names,
            y=row_names,
            colorscale=to_plotly_colorscale(cmap),
            colorbar={"title": "Row Z-score" if scale_rows else "Value"},
            hovertemplate=(
                "%{x}<br>%{y}<br>Value: %{z:.4g}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=title or f"Marker heatmap by {groupby}",
        width=max(480, 65 * len(col_names) + 180),
        height=max(380, 24 * len(row_names) + 150),
        xaxis={"title": groupby, "type": "category"},
        yaxis={"title": "Features", "autorange": "reversed"},
        margin={"l": 100, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_enrich_heatmap(
    matrix: pd.DataFrame,
    scale_rows: bool = True,
    pal: str = "RdBu_r",
    title: str = "Enrichment Heatmap",
    base_size: int = 8,
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    return_matrix: bool = False,
    **kwargs: Any,
) -> Any:
    """Plot a clustered enrichment heatmap from a DataFrame."""
    data = np.asarray(matrix, dtype=float).copy()
    row_names = [str(name) for name in matrix.index]
    col_names = [str(name) for name in matrix.columns]
    if scale_rows:
        row_mean = np.nanmean(data, axis=1, keepdims=True)
        row_sd = np.nanstd(data, axis=1, keepdims=True)
        row_sd[row_sd == 0] = 1.0
        data = (data - row_mean) / row_sd
    if cluster_rows and data.shape[0] > 2:
        order = leaves_list(linkage(np.nan_to_num(data), method="ward"))
        data = data[order, :]
        row_names = [row_names[index] for index in order]
    if cluster_cols and data.shape[1] > 2:
        order = leaves_list(linkage(np.nan_to_num(data.T), method="ward"))
        data = data[:, order]
        col_names = [col_names[index] for index in order]
    if return_matrix:
        return pd.DataFrame(data, index=row_names, columns=col_names)

    figure = go.Figure(
        go.Heatmap(
            z=data,
            x=col_names,
            y=row_names,
            colorscale=to_plotly_colorscale(pal),
            zmid=0 if scale_rows else None,
            colorbar={"title": "Row Z-score" if scale_rows else "Value"},
            hovertemplate=(
                "%{x}<br>%{y}<br>Value: %{z:.4g}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=title,
        width=max(480, 60 * len(col_names) + 180),
        height=max(420, 24 * len(row_names) + 160),
        xaxis={"title": "Group", "type": "category"},
        yaxis={"title": "Feature", "autorange": "reversed"},
        margin={"l": 110, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_enrichment_scatter(
    enr: Mapping[str, Any],
    group: str,
    top_n: int = 30,
    base_size: int = 10,
    return_plot: bool = True,
    **kwargs: Any,
) -> Any:
    """Plot rank-sorted enrichment scores for one group."""
    mlog10 = np.asarray(enr["assays"]["mlog10Padj"], dtype=float)
    groups = [str(value) for value in enr["groups"]]
    motif_names = [str(value) for value in enr["motif_names"]]
    if str(group) not in groups:
        raise ValueError(f"Group {group!r} not in enrichment result: {groups}")
    group_index = groups.index(str(group))
    scores = mlog10[:, group_index]
    order = np.argsort(np.nan_to_num(scores, nan=-np.inf))[::-1]
    scores_sorted = scores[order]
    names_sorted = [motif_names[index] for index in order]
    ranks = np.arange(1, len(scores) + 1)

    figure = go.Figure(
        go.Scatter(
            x=ranks,
            y=scores_sorted,
            mode="markers",
            marker={"size": 6, "color": "#3361A5", "opacity": 0.75},
            customdata=np.asarray(names_sorted, dtype=object),
            hovertemplate=(
                "%{customdata}<br>Rank: %{x}<br>-log10(FDR): %{y:.3g}"
                "<extra></extra>"
            ),
            name=str(group),
        )
    )
    for rank, score, motif in zip(
        ranks[: min(int(top_n), len(ranks))],
        scores_sorted[: min(int(top_n), len(ranks))],
        names_sorted[: min(int(top_n), len(ranks))],
    ):
        if not np.isfinite(score):
            continue
        figure.add_annotation(
            x=float(rank),
            y=float(score),
            text=motif,
            showarrow=True,
            arrowhead=0,
            arrowwidth=0.6,
            arrowcolor="#555555",
            ax=25,
            ay=0,
            font={"size": max(7, base_size - 3)},
        )
    figure.update_layout(
        title=str(group),
        width=620,
        height=520,
        xaxis={"title": "Rank Sorted TFs Enriched"},
        yaxis={"title": "-log10(FDR) Motif Enrichment"},
        margin={"l": 80, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    if not return_plot:
        figure.show()
        return None
    return figure


def _binary_sort(
    matrix: np.ndarray,
    pass_matrix: np.ndarray,
    cluster_cols: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    transposed = matrix.T.copy()
    pass_transposed = pass_matrix.T.copy()
    col_order: np.ndarray | None = None
    if cluster_cols and transposed.shape[0] > 2:
        col_order = leaves_list(
            linkage(np.nan_to_num(transposed), method="complete")
        )
        transposed = transposed[col_order, :]
        pass_transposed = pass_transposed[col_order, :]
    keys = [
        -pass_transposed[row, :]
        for row in range(pass_transposed.shape[0])
    ]
    row_order = np.lexsort(tuple(keys[::-1]))
    return row_order, col_order


def _select_top_markers_by_group(
    assays: Mapping[str, np.ndarray],
    pass_matrix: np.ndarray,
    valid_rows: np.ndarray,
    n_top: int,
) -> np.ndarray:
    """Select per-group top markers and return their stable group-block order."""
    n_groups = pass_matrix.shape[1]
    fdr = np.asarray(
        assays.get("FDR", assays.get("Pval", np.zeros(pass_matrix.shape))),
        dtype=float,
    )
    log2fc = np.asarray(
        assays.get("Log2FC", np.zeros(pass_matrix.shape)),
        dtype=float,
    )
    selected: list[int] = []
    seen: set[int] = set()
    for group_index in range(n_groups):
        eligible = np.flatnonzero(valid_rows)
        if eligible.size == 0:
            continue
        pass_key = np.where(
            pass_matrix[eligible, group_index] > 0,
            0,
            1,
        )
        fdr_values = fdr[eligible, group_index]
        fdr_key = np.where(np.isfinite(fdr_values), fdr_values, np.inf)
        lfc_values = log2fc[eligible, group_index]
        lfc_key = np.where(np.isfinite(lfc_values), -lfc_values, np.inf)
        order = np.lexsort(
            (eligible, lfc_key, fdr_key, pass_key)
        )
        for feature_index in eligible[order[:n_top]]:
            index = int(feature_index)
            if index in seen:
                continue
            seen.add(index)
            selected.append(index)
    return np.asarray(selected, dtype=int)


def plot_motif_enrich_heatmap(
    enr: Mapping[str, Any],
    n: int = 10,
    cut_off: float = 20,
    p_max: float | None = None,
    cluster_cols: bool = True,
    binary_cluster_rows: bool = True,
    label_rows: bool = True,
    transpose: bool = False,
    return_matrix: bool = False,
    base_size: int = 8,
    pal: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a motif enrichment heatmap from an enrichment result."""
    mlog10 = np.asarray(enr["assays"]["mlog10Padj"], dtype=float)
    motif_names = [str(value) for value in enr["motif_names"]]
    group_names = [str(value) for value in enr["groups"]]
    keep: set[int] = set()
    for group_index in range(mlog10.shape[1]):
        column = mlog10[:, group_index]
        order = np.argsort(np.nan_to_num(column, nan=-np.inf))[::-1][: int(n)]
        keep.update(
            int(index)
            for index in order
            if np.isfinite(column[index]) and column[index] > cut_off
        )
    selected = sorted(keep)
    if not selected:
        raise ValueError("No enrichments found for the given cutoff")
    matrix = mlog10[selected, :]
    names = [motif_names[index] for index in selected]
    row_max = np.nanmax(matrix, axis=1, keepdims=True)
    row_max[~np.isfinite(row_max)] = 1.0
    pass_matrix = (matrix >= 0.9 * row_max).astype(float)
    if p_max is not None:
        matrix = np.minimum(matrix, float(p_max))
    matrix = np.divide(
        matrix,
        row_max,
        out=np.zeros_like(matrix),
        where=row_max > 0,
    ) * 100.0
    row_order = np.arange(matrix.shape[0], dtype=int)
    col_order: np.ndarray | None = None
    if matrix.shape[0] > 1 and matrix.shape[1] > 1:
        if binary_cluster_rows:
            row_order, col_order = _binary_sort(
                matrix, pass_matrix, cluster_cols
            )
        else:
            row_order = leaves_list(
                linkage(np.nan_to_num(matrix), method="ward")
            )
    matrix = matrix[row_order, :]
    names = [names[index] for index in row_order]
    if col_order is not None:
        matrix = matrix[:, col_order]
        group_names = [group_names[index] for index in col_order]
    if return_matrix:
        return pd.DataFrame(matrix, index=names, columns=group_names)
    if transpose:
        z = matrix.T
        x = names
        y = group_names
    else:
        z = matrix
        x = group_names
        y = names
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            colorscale=to_plotly_colorscale(pal or "comet"),
            colorbar={"title": "Norm. enrichment [0-100]"},
            hovertemplate=(
                "%{x}<br>%{y}<br>Value: %{z:.2f}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_layout(
        title="Motif enrichment",
        width=max(480, 65 * len(x) + 180),
        height=max(420, 24 * len(y) + 160),
        xaxis={"title": "Motif" if transpose else "Group"},
        yaxis={
            "title": "Group" if transpose else "Motif",
            "autorange": "reversed",
            "showticklabels": bool(label_rows or transpose),
        },
        margin={"l": 110, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_var_deviations(
    row_vars: pd.DataFrame,
    n: int = 25,
    base_size: int = 10,
    return_plot: bool = True,
    **kwargs: Any,
) -> Any:
    """Plot ranked feature variability."""
    ranks = row_vars["rank"].to_numpy(dtype=float)
    variability = row_vars["combinedVars"].to_numpy(dtype=float)
    names = row_vars["name"].astype(str).to_numpy()
    figure = go.Figure(
        go.Scatter(
            x=ranks,
            y=variability,
            mode="markers",
            marker={
                "size": 6,
                "color": variability,
                "colorscale": to_plotly_colorscale("comet"),
                "colorbar": {"title": "Variability"},
            },
            text=names,
            hovertemplate=(
                "%{text}<br>Rank: %{x}<br>Variability: %{y:.4g}<extra></extra>"
            ),
        )
    )
    for index in range(min(int(n), len(row_vars))):
        figure.add_annotation(
            x=float(ranks[index]),
            y=float(variability[index]),
            text=str(names[index]),
            showarrow=True,
            arrowhead=0,
            arrowwidth=0.5,
            arrowcolor="#555555",
            ax=20,
            ay=0,
            font={"size": max(7, base_size - 3)},
        )
    figure.update_layout(
        title="Variable features",
        width=620,
        height=520,
        xaxis={"title": "Rank Sorted Annotations"},
        yaxis={"title": "Variability"},
        margin={"l": 80, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    if not return_plot:
        figure.show()
        return None
    return figure


def plot_sequence_logo(
    pwm: np.ndarray,
    motif_name: str = "",
    base_size: int = 10,
    colors: dict[str, str] | None = None,
    return_plot: bool = True,
    **kwargs: Any,
) -> Any:
    """Draw a DNA sequence logo as a Plotly figure."""
    matrix = np.asarray(pwm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 4:
        raise ValueError("PWM must be a 4 x width matrix (rows A, C, G, T)")
    column_sums = np.maximum(matrix.sum(axis=0), 1e-12)
    frequencies = matrix / column_sums[None, :]
    width = matrix.shape[1]
    bits = 2.0 + np.sum(
        frequencies * np.log2(np.maximum(frequencies, 1e-12)),
        axis=0,
    )
    bits = np.maximum(bits, 0.0)
    base_colors = {
        "A": "#109648",
        "C": "#255C99",
        "G": "#F7B32B",
        "T": "#D62839",
    }
    if colors:
        base_colors.update(colors)
    bases = ["A", "C", "G", "T"]
    figure = go.Figure()
    for position in range(width):
        y = 0.0
        for base_index, base in enumerate(bases):
            height = float(frequencies[base_index, position] * bits[position])
            if height <= 1e-6:
                continue
            figure.add_shape(
                type="rect",
                x0=position,
                x1=position + 0.9,
                y0=y,
                y1=y + height,
                line={"width": 0},
                fillcolor=base_colors[base],
            )
            figure.add_annotation(
                x=position + 0.45,
                y=y + height / 2.0,
                text=base,
                showarrow=False,
                font={"color": "white", "size": max(8, base_size + 1)},
            )
            y += height
    figure.update_layout(
        title=motif_name or "Sequence logo",
        width=max(360, 48 * width + 100),
        height=360,
        xaxis={
            "range": [-0.2, width],
            "tickvals": [position + 0.45 for position in range(width)],
            "ticktext": [str(position + 1) for position in range(width)],
            "title": "Position",
        },
        yaxis={"range": [0, 2.05], "title": "bits"},
        margin={"l": 70, "r": 30, "t": 55, "b": 60},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    if not return_plot:
        figure.show()
        return None
    return figure


def plot_groups(
    view: SingleCellView | Any,
    feature: str | list[str] | None = None,
    groupby: str = "Clusters",
    *,
    group_by: str | None = None,
    color_by: str | None = None,
    name: str | list[str] | None = None,
    plot_as: str = "violin",
    size: float = 0.2,
    base_size: int = 8,
    ylim: tuple[float, float] | None = None,
    return_plot: bool = True,
    **kwargs: Any,
) -> Any:
    """Plot per-group distributions from expression, obs, or motif values."""
    cell_view = ensure_view(view)
    if group_by is not None:
        groupby = group_by
    if feature is None:
        feature = name
    if feature is None:
        raise ValueError("feature or name must be specified")
    names = [feature] if isinstance(feature, str) else list(feature)
    if groupby not in cell_view.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")

    group_series = cell_view.obs[groupby]
    if group_series.isna().any():
        raise ValueError(f"obs[{groupby!r}] contains missing values")
    groups = _ordered_levels(group_series)
    group_values = group_series.astype(str).to_numpy()
    colors = get_discrete_colors("stallion", n=max(1, len(groups)))
    figures: list[go.Figure] = []

    for feature_name in names:
        values = _resolve_group_values(
            view=cell_view,
            feature=str(feature_name),
            color_by=color_by,
        )
        figure = go.Figure()
        for group_index, group in enumerate(groups):
            mask = group_values == str(group)
            group_array = np.asarray(values[mask], dtype=float)
            group_array = group_array[np.isfinite(group_array)]
            if plot_as.lower() == "box":
                figure.add_trace(
                    go.Box(
                        x=np.full(len(group_array), str(group), dtype=object),
                        y=group_array,
                        name=str(group),
                        marker_color=colors[group_index],
                        boxpoints="all",
                        jitter=0.3,
                        pointpos=0,
                        showlegend=False,
                        opacity=0.8,
                    )
                )
            else:
                figure.add_trace(
                    go.Violin(
                        x=np.full(len(group_array), str(group), dtype=object),
                        y=group_array,
                        name=str(group),
                        line_color=colors[group_index],
                        fillcolor=_rgba(colors[group_index], 0.3),
                        opacity=0.8,
                        points=False,
                        box_visible=False,
                        meanline_visible=False,
                        showlegend=False,
                    )
                )
        figure.update_layout(
            title=str(feature_name),
            width=max(480, 85 * len(groups) + 160),
            height=440,
            xaxis={
                "title": groupby,
                "type": "category",
                "categoryorder": "array",
                "categoryarray": [str(group) for group in groups],
            },
            yaxis={"title": str(feature_name)},
            margin={"l": 80, "r": 30, "t": 55, "b": 65},
        )
        if ylim is not None:
            figure.update_yaxes(range=list(ylim))
        apply_plotly_theme(figure, base_size=base_size)
        if kwargs:
            figure.update_layout(**kwargs)
        figures.append(figure)

    output = figures[0] if len(figures) == 1 else figures
    if not return_plot:
        if isinstance(output, list):
            for figure in output:
                figure.show()
        else:
            output.show()
        return None
    return output


def _evaluate_cutoff(
    assays: Mapping[str, np.ndarray],
    expression: str,
    n_features: int,
    n_groups: int,
) -> np.ndarray:
    namespace: dict[str, Any] = {"__builtins__": {}}
    for name, values in assays.items():
        array = np.asarray(values, dtype=float)
        if array.shape != (n_features, n_groups):
            raise ValueError(
                f"Assay {name!r} has shape {array.shape}, expected "
                f"({n_features}, {n_groups})"
            )
        namespace[str(name)] = array
    rewritten = re.sub(
        r"([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?)\s*"
        r"(<=|>=|==|!=|<|>)\s*"
        r"([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?)",
        r"(\1 \2 \3)",
        expression,
    )
    try:
        result = eval(rewritten, namespace, {})
    except Exception as error:
        raise ValueError(f"Invalid cut_off expression: {expression!r}") from error
    return np.asarray(result, dtype=bool)


def _feature_names(features: Any) -> tuple[list[str], list[str]]:
    if isinstance(features, pd.DataFrame):
        names = features["name"].astype(str).tolist()
        seqnames = (
            features["seqnames"].astype(str).tolist()
            if "seqnames" in features
            else ["feature"] * len(names)
        )
        return names, seqnames
    if "name" in features.dtype.names:
        names = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in features["name"]
        ]
    else:
        names = [
            f"{features['seqnames'][index]}:{features['start'][index]}-{features['end'][index]}"
            for index in range(len(features))
        ]
    seqnames = [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in features["seqnames"]
    ]
    return names, seqnames


def _ordered_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


def _resolve_group_values(
    *,
    view: SingleCellView,
    feature: str,
    color_by: str | None,
) -> np.ndarray:
    source = (color_by or "").lower()
    if source in {"obs", "coldata", "cellcoldata"}:
        if feature not in view.obs:
            raise KeyError(f"Column {feature!r} not found in obs")
        return pd.to_numeric(view.obs[feature], errors="coerce").to_numpy(dtype=float)
    if source in {"motifmatrix", "deviationsmatrix"}:
        adata = view.data
        if not isinstance(adata, ad.AnnData):
            raise TypeError("Motif group plots require an AnnData view")
        from ..footprinting.deviations import get_motif_deviations

        assay = "z"
        motif = feature
        if ":" in feature:
            prefix, motif = feature.split(":", 1)
            if prefix not in {"z", "deviations"}:
                motif = feature
            else:
                assay = prefix
        frame = get_motif_deviations(
            adata,
            motifs=[motif],
            assay=assay,
            matrix_name="MotifMatrix",
        )
        return frame[motif].to_numpy(dtype=float)
    if color_by is not None and source not in {"", "x", "expressionmatrix", "peakmatrix"}:
        adata = view.data
        if isinstance(adata, ad.AnnData):
            if color_by in adata.layers:
                matrix = sparse.csr_matrix(adata.layers[color_by])
                names = adata.var_names.astype(str).tolist()
            elif color_by in adata.obsm:
                matrix = adata.obsm[color_by]
                names = np.asarray(
                    adata.uns.get(f"{color_by}_names", []), dtype=str
                ).tolist()
            else:
                raise KeyError(f"Matrix {color_by!r} not found")
            if feature not in names:
                raise KeyError(f"Feature {feature!r} not found in {color_by!r}")
            column = matrix[:, names.index(feature)]
            return (
                column.toarray().ravel()
                if sparse.issparse(column)
                else np.asarray(column, dtype=float).ravel()
            )
    if feature in view.obs:
        return pd.to_numeric(view.obs[feature], errors="coerce").to_numpy(dtype=float)
    values = view.expression([feature])
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=float).ravel()


def _rgba(color: str, alpha: float) -> str:
    from matplotlib.colors import to_rgba

    red, green, blue, _ = to_rgba(color)
    return f"rgba({red * 255:.0f},{green * 255:.0f},{blue * 255:.0f},{alpha})"


__all__ = [
    "marker_heatmap",
    "plot_enrich_heatmap",
    "plot_enrichment_scatter",
    "plot_groups",
    "plot_marker_heatmap",
    "plot_motif_enrich_heatmap",
    "plot_sequence_logo",
    "plot_var_deviations",
]
