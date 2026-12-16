"""Embedding scatter plot with shared cell-selection highlighting."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import sparse

from ..data import CellSelection, SingleCellView
from ..palettes import (
    DISCRETE_COLORMAPS,
    get_discrete_colors,
    to_plotly_colorscale,
)
from ._common import ensure_view
from .style import apply_plotly_theme


@dataclass
class _ResolvedColor:
    title: str
    categorical: bool
    codes: np.ndarray
    hover_values: list[Any]
    colorscale: list[list[float | str]]
    cmin: float
    cmax: float
    tickvals: list[float] | None = None
    ticktext: list[str] | None = None


def plot_embedding(
    view: SingleCellView | Any,
    color: str | np.ndarray | pd.Series,
    *,
    cmap: str = "solarExtra",
    point_size: float = 3.0,
    selection: CellSelection | None = None,
    **kwargs,
) -> go.Figure:
    """Render a 2-D embedding colored by a gene, metadata column, or vector."""
    cell_view = ensure_view(view)
    embedding = cell_view.embedding
    resolved = _resolve_color(cell_view, color, cmap=cmap)

    def make_trace(
        indices: np.ndarray,
        *,
        name: str,
        opacity: float,
        showscale: bool,
        line_width: float,
        showlegend: bool,
    ) -> go.Scatter:
        customdata = np.empty((indices.size, 2), dtype=object)
        customdata[:, 0] = cell_view.obs_names.to_numpy()[indices].astype(str)
        customdata[:, 1] = [resolved.hover_values[index] for index in indices]
        marker: dict[str, Any] = {
            "size": point_size,
            "opacity": opacity,
            "color": resolved.codes[indices],
            "colorscale": resolved.colorscale,
            "cmin": resolved.cmin,
            "cmax": resolved.cmax,
            "showscale": showscale,
            "line": {"width": line_width, "color": "rgba(17,24,39,0.85)"},
        }
        if showscale:
            colorbar: dict[str, Any] = {"title": escape(resolved.title)}
            if resolved.categorical:
                colorbar.update(
                    {
                        "tickmode": "array",
                        "tickvals": resolved.tickvals,
                        "ticktext": resolved.ticktext,
                    }
                )
            marker["colorbar"] = colorbar
        value_template = (
            "%{customdata[1]}" if resolved.categorical else "%{customdata[1]:.4g}"
        )
        return go.Scatter(
            x=embedding[indices, 0],
            y=embedding[indices, 1],
            mode="markers",
            marker=marker,
            customdata=customdata,
            name=name,
            showlegend=showlegend,
            hovertemplate=(
                "细胞: %{customdata[0]}<br>"
                f"{escape(resolved.title)}: {value_template}"
                "<extra></extra>"
            ),
        )

    all_indices = np.arange(cell_view.n_obs)
    traces: list[go.Scatter] = []
    if selection is None:
        traces.append(
            make_trace(
                all_indices,
                name="",
                opacity=0.9,
                showscale=True,
                line_width=0.0,
                showlegend=False,
            )
        )
    else:
        selected_mask = selection.mask_for(cell_view)
        selected_indices = np.flatnonzero(selected_mask)
        background_indices = np.flatnonzero(~selected_mask)
        if background_indices.size:
            traces.append(
                make_trace(
                    background_indices,
                    name="未选细胞",
                    opacity=0.18,
                    showscale=selected_indices.size == 0,
                    line_width=0.0,
                    showlegend=True,
                )
            )
        if selected_indices.size:
            traces.append(
                make_trace(
                    selected_indices,
                    name=selection.label or "已选细胞",
                    opacity=0.96,
                    showscale=True,
                    line_width=0.8,
                    showlegend=True,
                )
            )

    figure = go.Figure(data=traces)
    x_title, y_title = _embedding_axis_titles(cell_view.embedding_key)
    figure.update_layout(
        template="plotly_white",
        width=620,
        height=520,
        xaxis={"title": x_title},
        yaxis={"title": y_title},
        margin={"l": 65, "r": 30, "t": 45, "b": 60},
        hovermode="closest",
        legend={"itemsizing": "constant"},
    )
    apply_plotly_theme(figure, base_size=10)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_color(
    view: SingleCellView,
    color: str | np.ndarray | pd.Series,
    *,
    cmap: str,
) -> _ResolvedColor:
    if isinstance(color, str):
        if color in view.obs:
            return _resolve_series(view.obs[color], title=color, cmap=cmap)
        expression = view.expression([color])
        if sparse.issparse(expression):
            values = np.asarray(expression.toarray()).ravel()
        else:
            values = np.asarray(expression).ravel()
        return _resolve_numeric(values, title=color, cmap=cmap)

    if isinstance(color, pd.Series):
        series = color
        if len(series) != view.n_obs:
            raise ValueError(
                f"color vector length ({len(series)}) must match number of cells ({view.n_obs})"
            )
        if (
            series.index.is_unique
            and set(series.index) == set(view.obs_names)
        ):
            series = series.reindex(view.obs_names)
        else:
            series = series.reset_index(drop=True)
        return _resolve_series(series, title=series.name or "value", cmap=cmap)

    array = np.asarray(color)
    if array.ndim != 1 or len(array) != view.n_obs:
        raise ValueError(
            f"color vector length ({array.size}) must match number of cells ({view.n_obs})"
        )
    series = pd.Series(array)
    return _resolve_series(series, title="value", cmap=cmap)


def _resolve_series(series: pd.Series, *, title: str, cmap: str) -> _ResolvedColor:
    dtype = series.dtype
    categorical = (
        isinstance(dtype, pd.CategoricalDtype)
        or not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    )
    if categorical:
        return _resolve_categorical(series.to_numpy(), title=title, cmap=cmap)
    return _resolve_numeric(series.to_numpy(dtype=float), title=title, cmap=cmap)


def _resolve_numeric(values: np.ndarray, *, title: str, cmap: str) -> _ResolvedColor:
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    if finite.size:
        cmin = float(np.min(finite))
        cmax = float(np.max(finite))
        if cmin == cmax:
            cmin -= 0.5
            cmax += 0.5
    else:
        cmin, cmax = 0.0, 1.0
    return _ResolvedColor(
        title=title,
        categorical=False,
        codes=array,
        hover_values=array.tolist(),
        colorscale=to_plotly_colorscale(cmap),
        cmin=cmin,
        cmax=cmax,
    )


def _resolve_categorical(values: np.ndarray, *, title: str, cmap: str) -> _ResolvedColor:
    values = np.asarray(values, dtype=object)
    nonmissing = [value for value in values if not _is_missing(value)]
    levels: list[Any] = []
    seen: set[Any] = set()
    for value in nonmissing:
        if value not in seen:
            seen.add(value)
            levels.append(value)
    all_missing = not levels
    if not levels:
        levels = ["NA"]

    lookup = {value: index for index, value in enumerate(levels)}
    codes = np.full(values.size, np.nan, dtype=float)
    hover_values: list[Any] = []
    for index, value in enumerate(values):
        if _is_missing(value):
            if all_missing:
                codes[index] = 0.0
            hover_values.append("NA")
        else:
            codes[index] = lookup[value]
            hover_values.append(str(value))

    discrete_cmap = cmap if cmap in DISCRETE_COLORMAPS else "stallion"
    colors = get_discrete_colors(discrete_cmap, n=len(levels))
    if len(colors) == 1:
        colorscale = [[0.0, colors[0]], [1.0, colors[0]]]
    else:
        colorscale = [
            [index / (len(colors) - 1), color] for index, color in enumerate(colors)
        ]
    tickvals = [float(index) for index in range(len(levels))]
    ticktext = [str(level) for level in levels]
    return _ResolvedColor(
        title=title,
        categorical=True,
        codes=codes,
        hover_values=hover_values,
        colorscale=colorscale,
        cmin=0.0,
        cmax=max(float(len(levels) - 1), 1.0),
        tickvals=tickvals,
        ticktext=ticktext,
    )


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.ndim(result) == 0 else False


def _embedding_axis_titles(embedding_key: str) -> tuple[str, str]:
    upper = embedding_key.upper()
    if "UMAP" in upper:
        return "UMAP 1", "UMAP 2"
    if "TSNE" in upper or "T-SNE" in upper:
        return "t-SNE 1", "t-SNE 2"
    if "PCA" in upper:
        return "PC 1", "PC 2"
    return "Embedding 1", "Embedding 2"
