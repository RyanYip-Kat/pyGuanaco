"""Compatibility helpers across supported Plotly releases."""

from __future__ import annotations

import re
from typing import Any

import plotly.graph_objects as go


def subplot_axis_layout_keys(
    figure: go.Figure,
    row: int,
    col: int,
) -> tuple[str, str]:
    """Return layout keys such as ``xaxis2`` across Plotly 5.x through 7.x."""
    subplot = figure.get_subplot(row, col)
    return (
        _normalize_axis_name(subplot.xaxis, "x"),
        _normalize_axis_name(subplot.yaxis, "y"),
    )


def subplot_axis_refs(
    figure: go.Figure,
    row: int,
    col: int,
) -> tuple[str, str]:
    x_key, y_key = subplot_axis_layout_keys(figure, row, col)
    return axis_ref_from_layout_key(x_key), axis_ref_from_layout_key(y_key)


def axis_ref_from_layout_key(layout_key: str) -> str:
    normalized = layout_axis_key(layout_key)
    if normalized.startswith("xaxis"):
        return f"x{normalized[5:]}"
    return f"y{normalized[5:]}"


def layout_axis_key(axis_ref: str) -> str:
    if re.fullmatch(r"[xy]axis\d*", axis_ref):
        return axis_ref
    if re.fullmatch(r"[xy]\d*", axis_ref):
        return f"{axis_ref[0]}axis{axis_ref[1:]}"
    raise ValueError(f"Unrecognized Plotly axis reference: {axis_ref!r}")


def _normalize_axis_name(axis: Any, expected: str) -> str:
    name = getattr(axis, "plotly_name", None)
    if name is None:
        name = str(axis)
    name = str(name)
    if re.fullmatch(rf"{expected}\d*", name):
        return f"{expected}axis{name[1:]}"
    if re.fullmatch(rf"{expected}axis\d*", name):
        return name
    raise ValueError(f"Unexpected {expected}-axis descriptor: {name!r}")
