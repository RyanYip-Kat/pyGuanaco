"""Embedding scatter plot with shared cell-selection highlighting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import sparse

from ..data import CellSelection, SingleCellView
from ..matrices import get_impute_weights
from ..matrices._common import require_shape, resolve_cell_feature_matrix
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


@dataclass
class _FeatureMatrixData:
    resolved_key: str
    names: list[str]
    raw: sparse.spmatrix | np.ndarray
    imputed: sparse.spmatrix | np.ndarray | None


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


def plot_embedding_features(
    view_or_adata: SingleCellView | ad.AnnData,
    features: str | Sequence[str],
    *,
    matrix: str = "GeneScoreMatrix",
    embedding: str = "X_umap",
    impute_weights: str | bool | sparse.spmatrix | None = None,
    td: int | None = None,
    log2_norm: bool | None = None,
    quant_cut: tuple[float, float] | None = (0.01, 0.99),
    cmap: str = "horizonExtra",
    selection: CellSelection | None = None,
    point_size: float = 3.0,
    **layout_kwargs: Any,
) -> go.Figure | dict[str, go.Figure]:
    """Plot one embedding per requested marker from a gene-level matrix.

    Only the requested feature columns are read. When imputation weights are
    supplied, ``W**td`` is applied to that selected subset without creating or
    modifying an imputed matrix in ``adata``.
    """
    cell_view, adata = _feature_view(view_or_adata, embedding=embedding)
    requested = _normalize_features(features)
    weights, resolved_td, impute_label = _resolve_imputation(
        adata,
        impute_weights,
        td=td,
    )
    _validate_quant_cut(quant_cut)
    data = _load_feature_matrix(
        adata,
        requested,
        matrix=matrix,
        weights=weights,
        td=resolved_td,
    )
    source = data.imputed if weights is not None else data.raw
    if source is None:
        raise RuntimeError("No feature matrix is available for plotting")

    use_log2 = (
        _default_log2_norm(data.resolved_key)
        if log2_norm is None
        else bool(log2_norm)
    )
    figures: dict[str, go.Figure] = {}
    for column, feature in enumerate(requested):
        values = _matrix_column(source, column)
        transformed = _transform_feature_values(
            values,
            quant_cut=quant_cut,
            log2_norm=use_log2,
        )
        label = _feature_color_title(
            feature,
            data.resolved_key,
            impute_label=impute_label,
        )
        options = dict(layout_kwargs)
        options.setdefault("title", f"{feature} | {data.resolved_key}")
        figures[feature] = _make_feature_embedding_figure(
            cell_view,
            adata.obs_names,
            transformed,
            title=label,
            cmap=cmap,
            selection=selection,
            point_size=point_size,
            layout_kwargs=options,
        )

    return figures[requested[0]] if isinstance(features, str) else figures


def plot_embedding_comparison(
    view_or_adata: SingleCellView | ad.AnnData,
    features: str | Sequence[str],
    *,
    matrices: str | Sequence[str] = (
        "GeneScoreMatrix",
        "GeneIntegrationMatrix",
    ),
    embedding: str = "X_umap",
    impute_weights: str | bool | sparse.spmatrix | None = "MAGIC",
    td: int | None = None,
    compare_imputed: bool = False,
    log2_norm: bool | None = None,
    quant_cut: tuple[float, float] | None = (0.01, 0.99),
    cmap: str = "horizonExtra",
    selection: CellSelection | None = None,
    point_size: float = 3.0,
    ncols: int = 2,
    **layout_kwargs: Any,
) -> go.Figure | dict[str, go.Figure]:
    """Compare embedding feature plots across matrices and imputation states.

    Each feature is rendered as its own multi-panel figure. For a single
    feature one figure is returned; for multiple features a dictionary keyed
    by feature name is returned.
    """
    cell_view, adata = _feature_view(view_or_adata, embedding=embedding)
    requested = _normalize_features(features)
    matrix_names = _normalize_matrices(matrices)
    if int(ncols) < 1:
        raise ValueError("ncols must be at least 1")
    _validate_quant_cut(quant_cut)
    if compare_imputed and (
        impute_weights is None or impute_weights is False
    ):
        raise ValueError("impute_weights must be provided when compare_imputed=True")

    weights, resolved_td, impute_label = _resolve_imputation(
        adata,
        impute_weights,
        td=td,
    )
    loaded: dict[str, _FeatureMatrixData] = {}
    for matrix_name in matrix_names:
        loaded[matrix_name] = _load_feature_matrix(
            adata,
            requested,
            matrix=matrix_name,
            weights=weights,
            td=resolved_td,
        )

    state_labels: list[tuple[str, str]] = []
    if compare_imputed:
        state_labels.append(("raw", "raw"))
    if weights is not None:
        state_labels.append(("imputed", impute_label))
    if not state_labels:
        state_labels.append(("raw", "raw"))

    panel_count = len(matrix_names) * len(state_labels)
    resolved_ncols = min(int(ncols), panel_count)
    resolved_nrows = int(np.ceil(panel_count / resolved_ncols))
    x_title, y_title = _embedding_axis_titles(cell_view.embedding_key)

    figures: dict[str, go.Figure] = {}
    for feature_index, feature in enumerate(requested):
        titles: list[str] = []
        panel_figures: list[go.Figure] = []
        for matrix_index, matrix_name in enumerate(matrix_names):
            data = loaded[matrix_name]
            state_values: list[tuple[str, np.ndarray]] = []
            for state, state_label in state_labels:
                source = data.raw if state == "raw" else data.imputed
                if source is None:
                    continue
                state_values.append(
                    (state_label, _matrix_column(source, feature_index))
                )
            bounds = _shared_quantile_bounds(
                [values for _, values in state_values],
                quant_cut=quant_cut,
            )
            use_log2 = (
                _default_log2_norm(data.resolved_key)
                if log2_norm is None
                else bool(log2_norm)
            )
            for state_label, values in state_values:
                transformed = _transform_feature_values(
                    values,
                    quant_cut=None,
                    log2_norm=use_log2,
                    clip_bounds=bounds,
                )
                color_title = _feature_color_title(
                    feature,
                    data.resolved_key,
                    impute_label=(
                        state_label if state_label != "raw" else None
                    ),
                )
                panel_figures.append(
                    _make_feature_embedding_figure(
                        cell_view,
                        adata.obs_names,
                        transformed,
                        title=color_title,
                        cmap=cmap,
                        selection=selection,
                        point_size=point_size,
                    )
                )
                titles.append(f"{data.resolved_key} ({state_label})")

        figure = make_subplots(
            rows=resolved_nrows,
            cols=resolved_ncols,
            subplot_titles=titles,
            horizontal_spacing=0.12 if resolved_ncols > 1 else 0.06,
            vertical_spacing=0.16 if resolved_nrows > 1 else 0.06,
        )
        for panel_index, panel_figure in enumerate(panel_figures):
            row = panel_index // resolved_ncols + 1
            col = panel_index % resolved_ncols + 1
            for trace in panel_figure.data:
                figure.add_trace(trace, row=row, col=col)
                _position_subplot_colorbar(
                    trace,
                    row=row,
                    col=col,
                    nrows=resolved_nrows,
                    ncols=resolved_ncols,
                )
            figure.update_xaxes(
                title_text=x_title if row == resolved_nrows else None,
                showticklabels=row == resolved_nrows,
                row=row,
                col=col,
            )
            figure.update_yaxes(
                title_text=y_title if col == 1 else None,
                row=row,
                col=col,
            )

        options = dict(layout_kwargs)
        options.setdefault("height", max(430, 360 * resolved_nrows))
        options.setdefault("width", max(620, 520 * resolved_ncols))
        options.setdefault("margin", {"l": 70, "r": 55 + 25 * resolved_ncols, "t": 70, "b": 65})
        apply_plotly_theme(figure, base_size=10)
        if options:
            figure.update_layout(**options)
        figures[feature] = figure

    return figures[requested[0]] if isinstance(features, str) else figures


def _feature_view(
    view_or_adata: SingleCellView | ad.AnnData,
    *,
    embedding: str,
) -> tuple[SingleCellView, ad.AnnData]:
    if isinstance(view_or_adata, SingleCellView):
        cell_view = SingleCellView(
            view_or_adata.data,
            modality=view_or_adata.modality,
            embedding_key=embedding,
        )
    else:
        cell_view = SingleCellView(view_or_adata, embedding_key=embedding)

    data = cell_view.data
    if isinstance(data, ad.AnnData):
        adata = data
    elif hasattr(data, "mod") and cell_view.modality in data.mod:
        adata = data.mod[cell_view.modality]
    else:
        raise TypeError("Feature embedding plots require AnnData or MuData modalities")
    return cell_view, adata


def _normalize_features(features: str | Sequence[str]) -> list[str]:
    requested = [features] if isinstance(features, str) else list(features)
    requested = [str(feature) for feature in requested]
    if not requested:
        raise ValueError("At least one feature is required")
    if len(set(requested)) != len(requested):
        raise ValueError("Requested features must not contain duplicates")
    return requested


def _normalize_matrices(matrices: str | Sequence[str]) -> list[str]:
    requested = [matrices] if isinstance(matrices, str) else list(matrices)
    requested = [str(matrix) for matrix in requested]
    if not requested:
        raise ValueError("At least one matrix is required")
    if len(set(requested)) != len(requested):
        raise ValueError("Requested matrices must not contain duplicates")
    return requested


def _resolve_imputation(
    adata: ad.AnnData,
    impute_weights: str | bool | sparse.spmatrix | None,
    *,
    td: int | None,
) -> tuple[sparse.csr_matrix | None, int, str | None]:
    if impute_weights is None or impute_weights is False:
        return None, 0, None

    if isinstance(impute_weights, str):
        weight_name = impute_weights
        weights = get_impute_weights(adata, weight_name)
        label: str | None = weight_name
    elif impute_weights is True:
        weight_name = "MAGIC"
        weights = get_impute_weights(adata, weight_name)
        label = weight_name
    elif sparse.issparse(impute_weights):
        weights = sparse.csr_matrix(impute_weights)
        weight_name = ""
        label = "imputed"
    else:
        raise TypeError(
            "impute_weights must be None, a boolean, a stored weight name, "
            "or a sparse matrix"
        )

    if weights.shape != (adata.n_obs, adata.n_obs):
        raise ValueError(
            f"Imputation weights must have shape ({adata.n_obs}, {adata.n_obs}), "
            f"got {weights.shape}"
        )
    if td is None:
        params = adata.uns.get(f"{weight_name}_params", {}) if weight_name else {}
        resolved_td = int(params.get("td", 3)) if isinstance(params, Mapping) else 3
    else:
        resolved_td = int(td)
    if resolved_td < 0:
        raise ValueError("td must be non-negative")
    return weights, resolved_td, label


def _validate_quant_cut(
    quant_cut: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if quant_cut is None:
        return None
    if isinstance(quant_cut, (str, bytes)):
        raise TypeError("quant_cut must be a pair of quantiles")
    values = tuple(float(value) for value in quant_cut)
    if len(values) != 2 or not (0.0 <= values[0] < values[1] <= 1.0):
        raise ValueError(
            "quant_cut must contain two increasing quantiles between 0 and 1"
        )
    return values


def _load_feature_matrix(
    adata: ad.AnnData,
    requested: Sequence[str],
    *,
    matrix: str,
    weights: sparse.csr_matrix | None,
    td: int,
) -> _FeatureMatrixData:
    full_matrix, available, resolved_key = resolve_cell_feature_matrix(
        adata, matrix
    )
    names = [str(name) for name in available]
    require_shape(
        full_matrix,
        n_cells=adata.n_obs,
        n_features=len(names),
        label=f"Feature matrix {matrix!r}",
    )
    lookup: dict[str, int] = {}
    for index, name in enumerate(names):
        lookup.setdefault(name, index)
    missing = [feature for feature in requested if feature not in lookup]
    if missing:
        raise KeyError(
            f"Features {missing} were not found in matrix {resolved_key!r}"
        )
    indices = [lookup[feature] for feature in requested]
    if sparse.issparse(full_matrix):
        raw: sparse.spmatrix | np.ndarray = sparse.csr_matrix(
            full_matrix, dtype=np.float64
        )[:, indices]
    else:
        raw = np.asarray(full_matrix, dtype=np.float64)[:, indices]

    imputed: sparse.spmatrix | np.ndarray | None = None
    if weights is not None:
        imputed = raw
        for _ in range(int(td)):
            imputed = weights @ imputed
        if sparse.issparse(imputed):
            imputed = imputed.tocsr()
        else:
            imputed = np.asarray(imputed, dtype=np.float64)
    return _FeatureMatrixData(
        resolved_key=resolved_key,
        names=names,
        raw=raw,
        imputed=imputed,
    )


def _matrix_column(matrix: sparse.spmatrix | np.ndarray, column: int) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix[:, column].toarray(), dtype=np.float64).ravel()
    return np.asarray(matrix[:, column], dtype=np.float64).ravel()


def _shared_quantile_bounds(
    arrays: Sequence[np.ndarray],
    *,
    quant_cut: tuple[float, float] | None,
) -> tuple[float, float] | None:
    validated = _validate_quant_cut(quant_cut)
    if validated is None or not arrays:
        return None
    pooled = np.concatenate([np.asarray(values, dtype=float).ravel() for values in arrays])
    finite = pooled[np.isfinite(pooled)]
    if finite.size == 0:
        return None
    low, high = np.quantile(finite, validated)
    return float(low), float(high)


def _transform_feature_values(
    values: np.ndarray,
    *,
    quant_cut: tuple[float, float] | None,
    log2_norm: bool,
    clip_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).ravel().copy()
    finite_mask = np.isfinite(array)
    bounds = clip_bounds
    if bounds is None:
        bounds = _shared_quantile_bounds(
            [array[finite_mask]] if finite_mask.any() else [],
            quant_cut=quant_cut,
        )
    if bounds is not None:
        if not finite_mask.any():
            return array
        array[finite_mask] = np.clip(
            array[finite_mask],
            bounds[0],
            bounds[1],
        )
    if log2_norm:
        if np.any(array[finite_mask] < 0):
            raise ValueError(
                "log2_norm requires non-negative feature values after quantile clipping"
            )
        array[finite_mask] = np.log2(array[finite_mask] + 1.0)
    return array


def _default_log2_norm(matrix_key: str) -> bool:
    return matrix_key.lower().startswith("genescorematrix")


def _feature_color_title(
    feature: str,
    matrix_key: str,
    *,
    impute_label: str | None,
) -> str:
    suffix = f" ({impute_label})" if impute_label else ""
    return f"{feature} · {matrix_key}{suffix}"


def _make_feature_embedding_figure(
    cell_view: SingleCellView,
    obs_names: pd.Index,
    values: np.ndarray,
    *,
    title: str,
    cmap: str,
    selection: CellSelection | None,
    point_size: float,
    layout_kwargs: Mapping[str, Any] | None = None,
) -> go.Figure:
    series = pd.Series(
        np.asarray(values, dtype=float),
        index=obs_names,
        name=title,
    )
    options = dict(layout_kwargs) if layout_kwargs is not None else {}
    return plot_embedding(
        cell_view,
        series,
        cmap=cmap,
        point_size=point_size,
        selection=selection,
        **options,
    )


def _position_subplot_colorbar(
    trace: Any,
    *,
    row: int,
    col: int,
    nrows: int,
    ncols: int,
) -> None:
    marker = getattr(trace, "marker", None)
    if marker is None or not getattr(marker, "showscale", False):
        return
    colorbar = getattr(marker, "colorbar", None)
    if colorbar is None:
        return
    colorbar.update(
        {
            "x": col / ncols + 0.012,
            "y": 1.0 - (row - 0.5) / nrows,
            "len": max(0.16, 0.48 / nrows),
            "thickness": 8,
            "xpad": 0,
        }
    )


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
