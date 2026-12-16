"""Figure composition helpers."""

from __future__ import annotations

import copy
import math
import re
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .._plotly_compat import (
    axis_ref_from_layout_key as _axis_ref_from_layout_key,
)
from .._plotly_compat import (
    subplot_axis_layout_keys,
)

_AXIS_PROPS = (
    "type",
    "categoryorder",
    "categoryarray",
    "autorange",
    "range",
    "rangemode",
    "showgrid",
    "zeroline",
    "zerolinecolor",
    "gridcolor",
    "tickangle",
    "tickformat",
    "hoverformat",
    "mirror",
    "linecolor",
    "showticklabels",
)


def stack(
    figures: list[go.Figure],
    *,
    ncols: int = 1,
    shared_legend: bool = True,
    **kwargs,
) -> go.Figure:
    """Place multiple single-subplot Plotly figures into one subplot grid."""
    figure_list = list(figures)
    if not figure_list:
        raise ValueError("stack requires at least one figure")
    if not all(isinstance(figure, go.Figure) for figure in figure_list):
        raise TypeError("stack expects plotly.graph_objects.Figure instances")
    if not isinstance(ncols, int) or ncols < 1:
        raise ValueError("ncols must be a positive integer")
    for figure in figure_list:
        if _subplot_count(figure) > 1:
            raise ValueError(
                "stack does not support source figures that already contain multiple subplots"
            )

    nrows = math.ceil(len(figure_list) / ncols)
    titles = [
        getattr(figure.layout.title, "text", None) or f"Figure {index + 1}"
        for index, figure in enumerate(figure_list)
    ]
    subplot_options = dict(kwargs)
    shared_xaxes = subplot_options.pop("shared_xaxes", False)
    shared_yaxes = subplot_options.pop("shared_yaxes", False)
    start_cell = subplot_options.pop("start_cell", "top-left")
    vertical_spacing = subplot_options.pop(
        "vertical_spacing", 0.08 if nrows > 1 else None
    )
    horizontal_spacing = subplot_options.pop(
        "horizontal_spacing", 0.06 if ncols > 1 else None
    )

    make_kwargs: dict[str, Any] = {
        "rows": nrows,
        "cols": ncols,
        "subplot_titles": titles,
        "shared_xaxes": shared_xaxes,
        "shared_yaxes": shared_yaxes,
        "start_cell": start_cell,
    }
    if vertical_spacing is not None:
        make_kwargs["vertical_spacing"] = vertical_spacing
    if horizontal_spacing is not None:
        make_kwargs["horizontal_spacing"] = horizontal_spacing
    combined = make_subplots(**make_kwargs)
    _copy_figure_style(figure_list[0], combined)

    seen_legends: set[str] = set()
    for index, source in enumerate(figure_list):
        row = index // ncols + 1
        col = index % ncols + 1
        x_key, y_key, x_domain, y_domain = _target_subplot_geometry(
            combined, row=row, col=col
        )
        x_ref = _axis_ref_from_layout_key(x_key)
        y_ref = _axis_ref_from_layout_key(y_key)

        for source_trace in source.data:
            trace = copy.deepcopy(source_trace)
            if (
                shared_legend
                and trace.name
                and getattr(trace, "showlegend", None) is not False
            ):
                key = str(trace.legendgroup or trace.name)
                if key in seen_legends:
                    trace.showlegend = False
                else:
                    seen_legends.add(key)
                    trace.showlegend = True
                    if not trace.legendgroup:
                        trace.legendgroup = key
            combined.add_trace(trace, row=row, col=col)

        _copy_axis(source.layout.xaxis, combined.layout[x_key], is_x=True)
        _copy_axis(source.layout.yaxis, combined.layout[y_key], is_x=False)

        for annotation in source.layout.annotations:
            combined.add_annotation(
                _remap_annotation(
                    annotation,
                    x_ref=x_ref,
                    y_ref=y_ref,
                    x_domain=x_domain,
                    y_domain=y_domain,
                )
            )
        for shape in source.layout.shapes:
            combined.add_shape(
                _remap_shape(
                    shape,
                    x_ref=x_ref,
                    y_ref=y_ref,
                    x_domain=x_domain,
                    y_domain=y_domain,
                )
            )

    widths = [
        figure.layout.width
        if figure.layout.width is not None and figure.layout.width > 0
        else 600
        for figure in figure_list
    ]
    heights = [
        figure.layout.height
        if figure.layout.height is not None and figure.layout.height > 0
        else 420
        for figure in figure_list
    ]
    column_widths = [
        max(
            widths[index]
            for index in range(len(widths))
            if index % ncols == column
        )
        for column in range(ncols)
    ]
    row_heights = [
        max(
            heights[index]
            for index in range(len(heights))
            if index // ncols == row
        )
        for row in range(nrows)
    ]
    combined.update_layout(width=sum(column_widths), height=sum(row_heights))
    if subplot_options:
        combined.update_layout(**subplot_options)
    return combined


def _subplot_count(figure: go.Figure) -> int:
    return sum(
        1
        for key in figure.layout.to_plotly_json()
        if re.fullmatch(r"xaxis\d*", key)
    )


def _copy_figure_style(source: go.Figure, target: go.Figure) -> None:
    for prop in ("template", "font", "colorway", "paper_bgcolor", "plot_bgcolor"):
        value = getattr(source.layout, prop, None)
        if value is not None:
            setattr(target.layout, prop, copy.deepcopy(value))


def _target_subplot_geometry(
    figure: go.Figure,
    *,
    row: int,
    col: int,
) -> tuple[str, str, tuple[float, float], tuple[float, float]]:
    x_key, y_key = subplot_axis_layout_keys(figure, row, col)
    x_domain = tuple(float(value) for value in figure.layout[x_key].domain)
    y_domain = tuple(float(value) for value in figure.layout[y_key].domain)
    return x_key, y_key, x_domain, y_domain


def _copy_axis(source_axis: Any, target_axis: Any, *, is_x: bool) -> None:
    title = getattr(getattr(source_axis, "title", None), "text", None)
    if title is not None:
        target_axis.title.update(text=copy.deepcopy(title))
    for prop in _AXIS_PROPS:
        value = getattr(source_axis, prop, None)
        if value is None:
            continue
        if prop == "type" and value == "-":
            continue
        setattr(target_axis, prop, copy.deepcopy(value))


def _remap_annotation(
    annotation: go.layout.Annotation,
    *,
    x_ref: str,
    y_ref: str,
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
) -> go.layout.Annotation:
    copied = copy.deepcopy(annotation)
    source_xref = copied.xref or "x"
    source_yref = copied.yref or "y"
    if copied.x is not None:
        copied.x, copied.xref = _remap_coordinate(
            copied.x, source_xref, x_ref, x_domain
        )
    else:
        copied.xref = x_ref
    if copied.y is not None:
        copied.y, copied.yref = _remap_coordinate(
            copied.y, source_yref, y_ref, y_domain
        )
    else:
        copied.yref = y_ref
    return copied


def _remap_shape(
    shape: go.layout.Shape,
    *,
    x_ref: str,
    y_ref: str,
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
) -> go.layout.Shape:
    copied = copy.deepcopy(shape)
    source_xref = copied.xref or "x"
    source_yref = copied.yref or "y"
    if copied.x0 is not None:
        copied.x0, copied.xref = _remap_coordinate(
            copied.x0, source_xref, x_ref, x_domain
        )
    else:
        copied.xref = x_ref
    if copied.x1 is not None:
        x1, xref1 = _remap_coordinate(copied.x1, source_xref, x_ref, x_domain)
        copied.x1 = x1
        copied.xref = xref1
    if copied.y0 is not None:
        copied.y0, copied.yref = _remap_coordinate(
            copied.y0, source_yref, y_ref, y_domain
        )
    else:
        copied.yref = y_ref
    if copied.y1 is not None:
        y1, yref1 = _remap_coordinate(copied.y1, source_yref, y_ref, y_domain)
        copied.y1 = y1
        copied.yref = yref1
    return copied


def _remap_coordinate(
    value: Any,
    source_ref: str,
    target_data_ref: str,
    target_domain: tuple[float, float],
) -> tuple[Any, str]:
    if source_ref in {"paper", "x domain", "y domain"}:
        fraction = float(value)
        return (
            target_domain[0] + fraction * (target_domain[1] - target_domain[0]),
            "paper",
        )
    if source_ref in {"x", "y"} or re.fullmatch(r"[xy]\d+", source_ref):
        return value, target_data_ref
    return value, source_ref
