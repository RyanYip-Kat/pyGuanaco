"""Export Plotly figures and statistical audit records."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import plotly.graph_objects as go

from ..stats.inline import StatResult


def save(
    fig: go.Figure,
    path: str | Path,
    *,
    format: Literal["svg", "png", "pdf", "html"] = "svg",
    dpi: int = 300,
    **kwargs,
) -> None:
    """Save a figure as vector, raster, or interactive HTML output."""
    if not isinstance(fig, go.Figure):
        raise TypeError("fig must be a plotly.graph_objects.Figure")
    output_format = format.lower()
    if output_format not in {"svg", "png", "pdf", "html"}:
        raise ValueError(
            "format must be one of 'svg', 'png', 'pdf', or 'html'; "
            f"got {format!r}"
        )
    if dpi <= 0:
        raise ValueError("dpi must be positive")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    include_plotlyjs = kwargs.pop("include_plotlyjs", "cdn")
    if output_format == "html":
        fig.write_html(
            destination,
            include_plotlyjs=include_plotlyjs,
            **kwargs,
        )
        return

    if importlib.util.find_spec("kaleido") is None:
        raise ImportError(
            "Static figure export requires kaleido. "
            "Install it with: pip install 'pyguanaco[export]'"
        )
    scale = kwargs.pop("scale", dpi / 72.0)
    fig.write_image(
        destination,
        format=output_format,
        scale=scale,
        **kwargs,
    )
    return


def export_stats(
    results: StatResult | Sequence[StatResult] | Mapping[str, StatResult],
    path: str | Path,
) -> Path:
    """Write one or more statistical results as strict, deterministic JSON."""
    if isinstance(results, StatResult):
        payload: Any = results.to_dict()
    elif isinstance(results, Mapping):
        payload = {
            str(name): result.to_dict()
            if isinstance(result, StatResult)
            else result
            for name, result in results.items()
        }
    else:
        payload = [
            result.to_dict() if isinstance(result, StatResult) else result
            for result in results
        ]

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return destination
