"""Violin plot primitive with inline statistical annotations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_rgba
from plotly.subplots import make_subplots
from scipy import sparse

from .._plotly_compat import (
    layout_axis_key as _layout_axis_key,
)
from .._plotly_compat import (
    subplot_axis_refs,
)
from ..data import CellSelection, SingleCellView
from ..palettes import get_discrete_colors
from ..stats.inline import (
    StatResult,
    format_p_value,
    pairwise_tests,
    run_test,
)
from ._common import ensure_view
from .style import apply_plotly_theme


@dataclass
class _ViolinData:
    values: np.ndarray
    obs: pd.DataFrame
    groups: np.ndarray
    group_order: list[Any]
    facets: list[Any] | None
    facet_values: np.ndarray | None


def plot_violin(
    view: SingleCellView | Any,
    gene: str,
    groupby: str,
    *,
    stats_mode: Literal["none", "mode1", "mode2", "mode3", "mode4"] = "none",
    selection: CellSelection | None = None,
    group_order: list[Any] | None = None,
    cmap: str = "stallion",
    facet_by: str | None = None,
    sample_key: str | None = None,
    pseudo_bulk: bool = False,
    covariates: pd.DataFrame | dict[str, Any] | list[str] | None = None,
    formula: str | None = None,
    random_effect: str | None = None,
    correction: str = "holm",
    **kwargs,
) -> go.Figure:
    """Render single-cell expression distributions with optional inline tests."""
    if stats_mode not in {"none", "mode1", "mode2", "mode3", "mode4"}:
        raise ValueError(f"Unknown stats_mode: {stats_mode!r}")
    if stats_mode == "mode2" and facet_by is None:
        raise ValueError("stats_mode='mode2' requires facet_by")
    if facet_by is not None and stats_mode in {"mode3", "mode4"}:
        raise ValueError("mode3 and mode4 annotations do not support facet_by")

    cell_view = ensure_view(view)
    data = _prepare_violin_data(
        cell_view,
        gene=gene,
        groupby=groupby,
        selection=selection,
        group_order=group_order,
        facet_by=facet_by,
    )

    colors = get_discrete_colors(cmap, n=max(1, len(data.group_order)))
    color_by_group = {
        group: colors[index % len(colors)] for index, group in enumerate(data.group_order)
    }

    if data.facets is None:
        figure = go.Figure()
        _draw_group_traces(
            figure,
            values=data.values,
            groups=data.groups,
            group_order=data.group_order,
            color_by_group=color_by_group,
            row=None,
            col=None,
            showlegend=True,
        )
        x_ref, y_ref = "x", "y"
        figure.update_layout(
            template="plotly_white",
            width=620,
            height=480,
            xaxis={
                "title": groupby,
                "type": "category",
                "categoryorder": "array",
                "categoryarray": data.group_order,
            },
            yaxis={"title": f"{gene} 表达量"},
            margin={"l": 75, "r": 30, "t": 50, "b": 70},
        )
        bracket_sets: list[tuple[list[StatResult], str, tuple[float, float]]] = []
        if stats_mode in {"mode1", "mode2"}:
            comparisons = _pairwise_for_slice(
                data.values,
                data.groups,
                data.obs,
                group_order=data.group_order,
                sample_key=sample_key,
                pseudo_bulk=pseudo_bulk,
                correction=correction,
            )
            domain = figure.layout.xaxis.domain or (0.0, 1.0)
            x_domain = tuple(float(value) for value in domain)
            bracket_sets.append((comparisons, y_ref, x_domain))
        elif stats_mode in {"mode3", "mode4"}:
            result = _run_model_for_slice(
                data,
                mode=stats_mode,
                groupby=groupby,
                covariates=covariates,
                formula=formula,
                random_effect=random_effect,
            )
            _add_model_annotation(figure, result)
        if bracket_sets:
            _add_bracket_sets(
                figure,
                bracket_sets,
                group_order=data.group_order,
                y_values=data.values,
                axes_to_update=[y_ref],
            )
    else:
        n_facets = len(data.facets)
        ncols = min(2, n_facets)
        nrows = math.ceil(n_facets / ncols)
        figure = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=[str(facet) for facet in data.facets],
            shared_yaxes=True,
            horizontal_spacing=0.08,
            vertical_spacing=0.14,
        )
        present_groups_by_facet: dict[Any, list[Any]] = {}
        for facet_index, facet in enumerate(data.facets):
            row = facet_index // ncols + 1
            col = facet_index % ncols + 1
            mask = data.facet_values == facet
            facet_groups = data.groups[mask]
            present = [
                group for group in data.group_order if np.any(facet_groups == group)
            ]
            present_groups_by_facet[facet] = present
            if not present:
                continue
            _draw_group_traces(
                figure,
                values=data.values[mask],
                groups=facet_groups,
                group_order=present,
                color_by_group=color_by_group,
                row=row,
                col=col,
                showlegend=facet_index == 0,
            )

        graph_axes: list[str] = []
        bracket_sets = []
        for facet_index, facet in enumerate(data.facets):
            row = facet_index // ncols + 1
            col = facet_index % ncols + 1
            x_ref, y_ref = _subplot_axis_names(figure, row, col)
            graph_axes.append(y_ref)
            x_layout = figure.layout[_layout_axis_key(x_ref)]
            x_domain = tuple(float(value) for value in x_layout.domain)
            axis_properties: dict[str, Any] = {
                "type": "category",
                "categoryorder": "array",
                "categoryarray": data.group_order,
            }
            if row == nrows:
                axis_properties["title"] = groupby
            x_layout.update(axis_properties)
            if col == 1:
                figure.layout[_layout_axis_key(y_ref)].update(title=f"{gene} 表达量")

            if stats_mode in {"mode1", "mode2"} and present_groups_by_facet[facet]:
                mask = data.facet_values == facet
                comparisons = _pairwise_for_slice(
                    data.values[mask],
                    data.groups[mask],
                    data.obs.iloc[np.flatnonzero(mask)],
                    group_order=present_groups_by_facet[facet],
                    sample_key=sample_key,
                    pseudo_bulk=pseudo_bulk,
                    correction=correction,
                )
                if comparisons:
                    bracket_sets.append((comparisons, y_ref, x_domain))

        if bracket_sets:
            _add_bracket_sets(
                figure,
                bracket_sets,
                group_order=data.group_order,
                y_values=data.values,
                axes_to_update=graph_axes,
            )
        figure.update_layout(
            template="plotly_white",
            width=max(620, 320 * ncols),
            height=max(430, 340 * nrows),
            margin={"l": 75, "r": 30, "t": 70, "b": 70},
        )

    apply_plotly_theme(figure, base_size=10)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _prepare_violin_data(
    view: SingleCellView,
    *,
    gene: str,
    groupby: str,
    selection: CellSelection | None,
    group_order: list[Any] | None,
    facet_by: str | None,
) -> _ViolinData:
    if groupby not in view.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")
    if facet_by is not None and facet_by not in view.obs:
        raise KeyError(f"facet_by column {facet_by!r} not found in obs")

    expression = view.expression([gene])
    if sparse.issparse(expression):
        values = np.asarray(expression.toarray()).ravel()
    else:
        values = np.asarray(expression, dtype=float).ravel()
    if values.size != view.n_obs:
        raise ValueError("Expression extraction did not return one value per cell")

    selection_mask = (
        selection.mask_for(view)
        if selection is not None
        else np.ones(view.n_obs, dtype=bool)
    )
    raw_groups = view.obs[groupby]
    keep = selection_mask & np.isfinite(values) & ~raw_groups.isna().to_numpy()
    if not np.any(keep):
        raise ValueError("No cells remain after applying the selection")

    obs = view.obs.iloc[np.flatnonzero(keep)].copy()
    values = values[keep]
    groups = obs[groupby].to_numpy()
    all_levels = _ordered_levels(raw_groups)
    if group_order is None:
        resolved_order = [level for level in all_levels if level in set(groups.tolist())]
    else:
        resolved_order = list(group_order)
        if len(set(resolved_order)) != len(resolved_order):
            raise ValueError("group_order contains duplicate labels")
        unknown = [level for level in resolved_order if level not in set(all_levels)]
        if unknown:
            raise ValueError(f"Unknown group labels in group_order: {unknown}")
        allowed = set(resolved_order)
        keep_group = np.asarray([value in allowed for value in groups], dtype=bool)
        if not np.any(keep_group):
            raise ValueError("No cells remain after applying group_order")
        obs = obs.iloc[np.flatnonzero(keep_group)].copy()
        values = values[keep_group]
        groups = groups[keep_group]

    facets: list[Any] | None = None
    facet_values: np.ndarray | None = None
    if facet_by is not None:
        raw_facets = view.obs[facet_by].loc[obs.index]
        if raw_facets.isna().any():
            raise ValueError(f"obs[{facet_by!r}] contains missing values among selected cells")
        facet_values = raw_facets.to_numpy()
        facets = [
            level
            for level in _ordered_levels(raw_facets)
            if level in set(facet_values.tolist())
        ]

    return _ViolinData(
        values=values,
        obs=obs.reset_index(drop=True),
        groups=groups,
        group_order=resolved_order,
        facets=facets,
        facet_values=facet_values,
    )


def _ordered_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return list(series.cat.categories)
    return list(pd.unique(series.dropna()))


def _draw_group_traces(
    figure: go.Figure,
    *,
    values: np.ndarray,
    groups: np.ndarray,
    group_order: list[Any],
    color_by_group: dict[Any, str],
    row: int | None,
    col: int | None,
    showlegend: bool,
) -> None:
    for group in group_order:
        group_values = values[groups == group]
        if group_values.size == 0:
            continue
        color = color_by_group[group]
        trace = go.Violin(
            x=[str(group)] * group_values.size,
            y=group_values,
            name=str(group),
            line={"color": color, "width": 1.5},
            fillcolor=_rgba(color, 0.35),
            opacity=0.9,
            points=False,
            width=0.72,
            box={"visible": True, "width": 0.22, "line": {"color": color}},
            meanline={"visible": True, "color": color},
            showlegend=showlegend,
            hovertemplate=(
                f"分组: {group}<br>"
                "表达值: %{y:.4g}"
                "<extra></extra>"
            ),
        )
        if row is None or col is None:
            figure.add_trace(trace)
        else:
            figure.add_trace(trace, row=row, col=col)


def _pairwise_for_slice(
    values: np.ndarray,
    groups: np.ndarray,
    obs: pd.DataFrame,
    *,
    group_order: list[Any],
    sample_key: str | None,
    pseudo_bulk: bool,
    correction: str,
) -> list[StatResult]:
    samples = None
    if pseudo_bulk:
        if sample_key is None:
            raise ValueError("pseudo_bulk=True requires sample_key")
        if sample_key not in obs:
            raise KeyError(f"sample_key {sample_key!r} not found in obs")
        samples = obs[sample_key].to_numpy()
    return pairwise_tests(
        values,
        groups,
        group_order=group_order,
        sample_id=samples,
        pseudo_bulk=pseudo_bulk,
        correction=correction,
    )


def _run_model_for_slice(
    data: _ViolinData,
    *,
    mode: str,
    groupby: str,
    covariates: pd.DataFrame | dict[str, Any] | list[str] | None,
    formula: str | None,
    random_effect: str | None,
) -> StatResult:
    model_frame = data.obs.copy()
    model_frame["expression"] = data.values
    if formula is not None:
        return run_test(
            data=model_frame,
            formula=formula,
            mode=mode,
            random_effect=random_effect,
        )

    if isinstance(covariates, list) and all(isinstance(item, str) for item in covariates):
        missing = [column for column in covariates if column not in model_frame]
        if missing:
            raise KeyError(f"Covariate columns not found: {missing}")
        cov_frame: pd.DataFrame | dict[str, Any] | None = model_frame[covariates].copy()
    elif isinstance(covariates, pd.DataFrame):
        if len(covariates) != len(model_frame):
            raise ValueError("covariates length must match selected cells")
        cov_frame = covariates.reset_index(drop=True).copy()
    else:
        cov_frame = covariates

    if random_effect is not None:
        if random_effect not in model_frame:
            raise KeyError(f"random_effect column {random_effect!r} not found in obs")
        if cov_frame is None:
            cov_frame = model_frame[[random_effect]].copy()
        elif isinstance(cov_frame, dict):
            cov_frame = pd.DataFrame(cov_frame)
            if random_effect not in cov_frame:
                cov_frame[random_effect] = model_frame[random_effect].to_numpy()
        elif random_effect not in cov_frame:
            cov_frame[random_effect] = model_frame[random_effect].to_numpy()

    return run_test(
        data.values,
        model_frame[groupby].to_numpy(),
        mode=mode,
        covariates=cov_frame,
        random_effect=random_effect,
    )


def _add_model_annotation(figure: go.Figure, result: StatResult) -> None:
    lines = [result.formula or f"{result.test}"]
    for name, pvalue in list(result.pvalues.items())[:6]:
        lines.append(f"{name}: {format_p_value(pvalue)}")
    if len(result.pvalues) > 6:
        lines.append("…")
    figure.add_annotation(
        x=0.01,
        y=0.99,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        align="left",
        showarrow=False,
        text="<br>".join(lines),
        font={"size": 9, "color": "#111827"},
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor="rgba(55,65,81,0.35)",
        borderwidth=1,
        borderpad=4,
    )


def _add_bracket_sets(
    figure: go.Figure,
    bracket_sets: list[tuple[list[StatResult], str, tuple[float, float]]],
    *,
    group_order: list[Any],
    y_values: np.ndarray,
    axes_to_update: list[str],
) -> None:
    finite = y_values[np.isfinite(y_values)]
    if finite.size == 0:
        return
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    span = max(maximum - minimum, 1.0)
    max_brackets = max(len(results) for results, _, _ in bracket_sets)
    for results, y_ref, x_domain in bracket_sets:
        base = maximum + 0.09 * span
        step = 0.11 * span
        for bracket_index, result in enumerate(results):
            if result.comparison is None:
                continue
            first, second = result.comparison
            if first not in group_order or second not in group_order:
                continue
            left_index = group_order.index(first)
            right_index = group_order.index(second)
            left = min(left_index, right_index)
            right = max(left_index, right_index)
            n_groups = max(len(group_order), 1)
            xspan = x_domain[1] - x_domain[0]
            x0 = x_domain[0] + (left + 0.5) / n_groups * xspan
            x1 = x_domain[0] + (right + 0.5) / n_groups * xspan
            top = base + bracket_index * step
            leg = 0.035 * span

            for xa, xb, ya, yb in [
                (x0, x0, top - leg, top),
                (x0, x1, top, top),
                (x1, x1, top, top - leg),
            ]:
                figure.add_shape(
                    type="line",
                    x0=xa,
                    x1=xb,
                    y0=ya,
                    y1=yb,
                    xref="paper",
                    yref=y_ref,
                    line={"color": "#374151", "width": 1.2},
                )

            pvalue = (
                result.pvalue_corrected
                if result.pvalue_corrected is not None
                else result.pvalue
            )
            if (
                result.pvalue_corrected is not None
                and result.pvalue is not None
                and not math.isclose(result.pvalue_corrected, result.pvalue, rel_tol=1e-12)
            ):
                label = _format_adjusted_p(pvalue)
            else:
                label = format_p_value(pvalue)
            figure.add_annotation(
                x=(x0 + x1) / 2.0,
                y=top + 0.012 * span,
                xref="paper",
                yref=y_ref,
                text=label,
                showarrow=False,
                font={"size": 9, "color": "#111827"},
            )

    lower = minimum - 0.09 * span
    upper = maximum + (0.17 + max_brackets * 0.11) * span
    for y_ref in axes_to_update:
        figure.layout[_layout_axis_key(y_ref)].update(range=[lower, upper])


def _format_adjusted_p(pvalue: float | None) -> str:
    if pvalue is None or not math.isfinite(float(pvalue)):
        return "p_adj = NA"
    numeric = float(pvalue)
    if numeric < 1e-4:
        return f"p_adj = {numeric:.2e}"
    return f"p_adj = {numeric:.3f}"


def _subplot_axis_names(figure: go.Figure, row: int, col: int) -> tuple[str, str]:
    return subplot_axis_refs(figure, row, col)


def _rgba(color: str, alpha: float) -> str:
    red, green, blue, _ = to_rgba(color)
    return f"rgba({int(red * 255)},{int(green * 255)},{int(blue * 255)},{alpha})"
