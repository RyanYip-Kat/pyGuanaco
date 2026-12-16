"""Lightweight HTML report generation."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from ..stats.inline import StatResult


def build_report(
    figures: Mapping[str, go.Figure] | Sequence[go.Figure],
    *,
    title: str = "pyGuanaco Report",
    descriptions: Mapping[str, str] | Sequence[str] | None = None,
    stat_results: StatResult | Sequence[StatResult] | None = None,
) -> str:
    """Build a self-contained HTML report with optional statistics audit data."""
    entries = _normalize_figures(figures)
    description_list = _normalize_descriptions(
        descriptions,
        [name for name, _ in entries],
    )
    sections: list[str] = []
    for index, (name, figure) in enumerate(entries):
        include_plotlyjs: bool | str = "inline" if index == 0 else False
        plot_html = figure.to_html(
            full_html=False,
            include_plotlyjs=include_plotlyjs,
            div_id=f"pyguanaco-figure-{index + 1}",
        )
        description = description_list[index]
        description_html = (
            f"<p>{html.escape(description)}</p>" if description else ""
        )
        sections.append(
            "<section>"
            f"<h2>{html.escape(name)}</h2>"
            f"{description_html}"
            f"{plot_html}"
            "</section>"
        )

    audit_html = ""
    if stat_results is not None:
        payload = _serialize_stats(stat_results)
        audit_json = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
        audit_html = (
            "<section class='audit'><details>"
            "<summary>Statistical audit</summary>"
            f"<pre>{html.escape(audit_json)}</pre>"
            "</details></section>"
        )

    return (
        "<!DOCTYPE html>"
        "<html lang='zh-CN'>"
        "<head>"
        "<meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;"
        "margin:0;background:#f8fafc;color:#111827;}"
        "main{max-width:1200px;margin:0 auto;padding:32px;}"
        "section{background:#fff;border:1px solid #e5e7eb;border-radius:10px;"
        "padding:20px;margin:20px 0;box-shadow:0 2px 8px rgba(15,23,42,.04);}"
        "h1{margin-top:0;}h2{margin-top:0;}"
        "p{color:#4b5563;}"
        "pre{white-space:pre-wrap;background:#111827;color:#e5e7eb;"
        "padding:16px;border-radius:8px;overflow:auto;}"
        "</style>"
        "</head>"
        "<body><main>"
        f"<h1>{html.escape(title)}</h1>"
        f"{''.join(sections)}"
        f"{audit_html}"
        "</main></body></html>"
    )


def write_report(
    output: str | Path,
    figures: Mapping[str, go.Figure] | Sequence[go.Figure],
    **kwargs,
) -> Path:
    """Write an HTML report and return its path."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(figures, **kwargs), encoding="utf-8")
    return path


def _normalize_figures(
    figures: Mapping[str, go.Figure] | Sequence[go.Figure],
) -> list[tuple[str, go.Figure]]:
    if isinstance(figures, Mapping):
        entries = [(str(name), figure) for name, figure in figures.items()]
    else:
        entries = [(f"Figure {index + 1}", figure) for index, figure in enumerate(figures)]
    for _, figure in entries:
        if not isinstance(figure, go.Figure):
            raise TypeError("All report entries must be Plotly Figure objects")
    return entries


def _normalize_descriptions(
    descriptions: Mapping[str, str] | Sequence[str] | None,
    names: Sequence[str],
) -> list[str | None]:
    if descriptions is None:
        return [None] * len(names)
    if isinstance(descriptions, Mapping):
        return [
            str(descriptions[name])
            if name in descriptions and descriptions[name] is not None
            else None
            for name in names
        ]
    else:
        values = list(descriptions)
    if len(values) != len(names):
        raise ValueError(
            f"descriptions length ({len(values)}) must match figure count ({len(names)})"
        )
    return [str(value) if value is not None else None for value in values]


def _serialize_stats(
    stats_results: StatResult | Sequence[StatResult],
) -> Any:
    if isinstance(stats_results, StatResult):
        return stats_results.to_dict()
    return [
        item.to_dict() if isinstance(item, StatResult) else item
        for item in stats_results
    ]
