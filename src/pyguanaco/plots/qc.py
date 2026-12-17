"""ATAC quality-control visualizations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..palettes import get_discrete_colors, to_plotly_colorscale
from ..qc.atac import get_atac_qc_metrics, summarize_atac_qc
from .style import apply_plotly_theme

_DEFAULT_DISTRIBUTION_METRICS = (
    "nFrags",
    "TSSEnrichment",
    "NucleosomeRatio",
    "PromoterRatio",
    "BlacklistRatio",
    "nPeaks",
)


def plot_atac_qc_scatter(
    adata_or_metrics: ad.AnnData | pd.DataFrame | Mapping[str, Any],
    *,
    x: str = "nFrags",
    y: str = "TSSEnrichment",
    color_by: str = "density",
    log_x: bool = True,
    thresholds: Mapping[str, float] | bool | None = None,
    max_points: int = 50_000,
    seed: int = 1,
    pal: str = "solarExtra",
    pass_col: str = "PassQC",
    base_size: int = 10,
    **kwargs: Any,
) -> go.Figure:
    """Plot fragment yield against TSS enrichment with ArchR-style thresholds."""
    if max_points < 1:
        raise ValueError("max_points must be positive")
    frame, uns = _resolve_qc_frame(adata_or_metrics)
    if x not in frame or y not in frame:
        raise KeyError(
            f"QC scatter columns ({x!r}, {y!r}) are unavailable; "
            f"available: {list(frame.columns)}"
        )
    x_values = pd.to_numeric(frame[x], errors="coerce").to_numpy(
        dtype=np.float64
    )
    y_values = pd.to_numeric(frame[y], errors="coerce").to_numpy(
        dtype=np.float64
    )
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    if not finite.any():
        raise ValueError(
            f"No finite observations are available for {x} and {y}"
        )

    indices = np.flatnonzero(finite)
    if indices.size > max_points:
        rng = np.random.default_rng(int(seed))
        indices = np.sort(
            rng.choice(indices, size=int(max_points), replace=False)
        )
    x_values = x_values[indices]
    y_values = y_values[indices]
    x_display = (
        np.log10(np.clip(x_values, 1.0, None))
        if log_x
        else x_values
    )
    pass_values = (
        frame[pass_col].fillna(False).to_numpy(dtype=bool)[indices]
        if pass_col in frame
        else None
    )
    hover = _qc_hover_text(
        x_values,
        y_values,
        pass_values,
        x=x,
        y=y,
        pass_col=pass_col,
    )

    optional_uns = uns.get("ATAC_QC", {})
    resolved_thresholds = _resolve_plot_thresholds(
        thresholds,
        optional_uns.get("thresholds", {})
        if isinstance(optional_uns, Mapping)
        else {},
    )

    figure = go.Figure()
    if color_by == "density":
        figure.add_trace(
            _density_scatter_trace(
                x_values=x_display,
                y_values=y_values,
                hover_text=hover,
                pal=pal,
            )
        )
    elif color_by == pass_col:
        if pass_values is None:
            raise KeyError(
                f"color_by={pass_col!r} requires a {pass_col!r} column; "
                "run flag_atac_qc() first"
            )
        colors = get_discrete_colors("stallion", n=2)
        for mask, name, color in (
            (~pass_values, "Fail", "#8C8C8C"),
            (pass_values, "Pass", colors[0]),
        ):
            if not mask.any():
                continue
            figure.add_trace(
                go.Scattergl(
                    x=x_display[mask],
                    y=y_values[mask],
                    mode="markers",
                    name=name,
                    marker={
                        "color": color,
                        "size": 5,
                        "opacity": 0.72,
                        "line": {"width": 0},
                    },
                    text=[
                        hover[index]
                        for index in np.flatnonzero(mask)
                    ],
                    hovertemplate="%{text}<extra></extra>",
                )
            )
    else:
        if color_by not in frame:
            raise KeyError(
                f"color_by column {color_by!r} is unavailable"
            )
        color_values = pd.to_numeric(
            frame[color_by],
            errors="coerce",
        ).to_numpy(dtype=np.float64)[indices]
        color_finite = np.isfinite(color_values)
        if color_finite.any():
            figure.add_trace(
                go.Scattergl(
                    x=x_display[color_finite],
                    y=y_values[color_finite],
                    mode="markers",
                    marker={
                        "color": color_values[color_finite],
                        "colorscale": to_plotly_colorscale(pal),
                        "size": 5,
                        "opacity": 0.75,
                        "colorbar": {"title": color_by},
                    },
                    text=[
                        hover[index]
                        for index in np.flatnonzero(color_finite)
                    ],
                    hovertemplate="%{text}<extra></extra>",
                )
            )
        else:
            raise ValueError(
                f"color_by column {color_by!r} has no finite numeric values"
            )

    _add_qc_scatter_thresholds(
        figure,
        resolved_thresholds,
        x=x,
        y=y,
        log_x=log_x,
    )

    title = f"ATAC QC: {'log10(' + x + ')' if log_x else x} vs {y}"
    if pass_values is not None:
        title += (
            f" ({int(pass_values.sum())}/{pass_values.size} cells pass)"
        )
    figure.update_layout(
        title=title,
        width=720,
        height=540,
        xaxis={
            "title": f"log10({x})" if log_x else x,
            "zeroline": False,
        },
        yaxis={"title": y, "zeroline": False},
        margin={"l": 85, "r": 45, "t": 65, "b": 70},
        hovermode="closest",
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_atac_qc_distributions(
    adata_or_metrics: ad.AnnData | pd.DataFrame | Mapping[str, Any],
    metrics: Sequence[str] | None = None,
    *,
    thresholds: Mapping[str, float] | bool | None = None,
    pass_col: str = "PassQC",
    ncols: int = 2,
    pal: str | None = None,
    base_size: int = 10,
    **kwargs: Any,
) -> go.Figure:
    """Plot QC metric distributions split by PassQC with threshold markers."""
    if ncols < 1:
        raise ValueError("ncols must be positive")
    frame, uns = _resolve_qc_frame(adata_or_metrics)
    if metrics is None:
        selected_metrics = [
            metric
            for metric in _DEFAULT_DISTRIBUTION_METRICS
            if metric in frame
        ]
    else:
        selected_metrics = [str(metric) for metric in metrics]
        missing = [
            metric
            for metric in selected_metrics
            if metric not in frame
        ]
        if missing:
            raise KeyError(
                f"QC metrics are unavailable: {missing}; "
                f"available: {list(frame.columns)}"
            )
    if not selected_metrics:
        raise ValueError(
            "No ATAC QC metrics are available; run add_atac_qc_metrics() first"
        )

    optional_uns = uns.get("ATAC_QC", {})
    resolved_thresholds = _resolve_plot_thresholds(
        thresholds,
        optional_uns.get("thresholds", {})
        if isinstance(optional_uns, Mapping)
        else {},
    )
    nrows = (len(selected_metrics) + int(ncols) - 1) // int(ncols)
    titles = [
        _display_metric_name(metric)
        for metric in selected_metrics
    ]
    figure = make_subplots(
        rows=nrows,
        cols=int(ncols),
        subplot_titles=titles,
        horizontal_spacing=0.1,
        vertical_spacing=0.14 if nrows > 1 else 0.0,
    )

    has_pass = pass_col in frame
    pass_values = (
        frame[pass_col].fillna(False).to_numpy(dtype=bool)
        if has_pass
        else None
    )
    colors = get_discrete_colors(
        "stallion" if pal is None else str(pal),
        n=2,
    )
    pass_color = colors[0]
    fail_color = "#8C8C8C"

    for index, metric in enumerate(selected_metrics):
        row = index // int(ncols) + 1
        column = index % int(ncols) + 1
        values = pd.to_numeric(
            frame[metric],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        finite = np.isfinite(values)
        if not finite.any():
            continue
        display_values = _display_metric_values(metric, values)
        if pass_values is None:
            figure.add_trace(
                go.Histogram(
                    x=display_values[finite],
                    name=metric,
                    histnorm="percent",
                    marker_color=colors[0],
                    opacity=0.72,
                    showlegend=(index == 0),
                ),
                row=row,
                col=column,
            )
        else:
            for mask, name, color in (
                (finite & pass_values, "Pass", pass_color),
                (finite & ~pass_values, "Fail", fail_color),
            ):
                if not mask.any():
                    continue
                figure.add_trace(
                    go.Histogram(
                        x=display_values[mask],
                        name=name,
                        histnorm="percent",
                        marker_color=color,
                        opacity=0.68,
                        showlegend=(index == 0),
                        legendgroup=name,
                    ),
                    row=row,
                    col=column,
                )
        _add_distribution_thresholds(
            figure,
            metric,
            resolved_thresholds,
            row=row,
            col=column,
        )
        figure.update_xaxes(
            title_text=_display_metric_name(metric),
            row=row,
            col=column,
        )
        figure.update_yaxes(
            title_text="Percent",
            row=row,
            col=column,
        )

    figure.update_layout(
        title="ATAC QC Metric Distributions",
        width=960,
        height=max(360, 245 * nrows + 80),
        legend={"title": "QC status"},
        margin={"l": 75, "r": 35, "t": 75, "b": 55},
        bargap=0.05,
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_atac_qc_summary(
    adata_or_summary: ad.AnnData | pd.DataFrame,
    *,
    group_by: str | None = None,
    pass_col: str = "PassQC",
    return_df: bool = False,
    pal: str | None = None,
    base_size: int = 10,
    **kwargs: Any,
) -> go.Figure | pd.DataFrame:
    """Plot passing and failing cell counts, optionally grouped by sample."""
    if isinstance(adata_or_summary, ad.AnnData):
        summary = summarize_atac_qc(
            adata_or_summary,
            group_by=group_by,
            pass_col=pass_col,
        )
    elif isinstance(adata_or_summary, pd.DataFrame):
        summary = adata_or_summary.copy()
    else:
        summary = pd.DataFrame(adata_or_summary)
    required = {"group", "n_pass", "n_fail"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            "ATAC QC summary is missing columns: "
            f"{sorted(missing)}. Run flag_atac_qc() first."
        )
    if return_df:
        return summary

    groups = summary["group"].astype(str).tolist()
    colors = get_discrete_colors(
        "stallion" if pal is None else str(pal),
        n=2,
    )
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=groups,
            y=summary["n_pass"].to_numpy(dtype=float),
            name="Pass",
            marker_color=colors[0],
            text=(
                [
                    f"{float(value):.1%}"
                    for value in summary.get(
                        "pass_rate",
                        pd.Series(np.nan, index=summary.index),
                    )
                ]
                if "pass_rate" in summary
                else None
            ),
            textposition="inside",
            hovertemplate=(
                "%{x}<br>Passing cells: %{y:,.0f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Bar(
            x=groups,
            y=summary["n_fail"].to_numpy(dtype=float),
            name="Fail",
            marker_color="#8C8C8C",
            hovertemplate=(
                "%{x}<br>Failed cells: %{y:,.0f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="ATAC QC Pass Summary",
        barmode="stack",
        width=680,
        height=450,
        xaxis={"title": group_by or "Group"},
        yaxis={"title": "Cells"},
        margin={"l": 75, "r": 30, "t": 60, "b": 65},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_qc_frame(
    source: ad.AnnData | pd.DataFrame | Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if isinstance(source, ad.AnnData):
        frame = get_atac_qc_metrics(source)
        uns = dict(source.uns) if hasattr(source, "uns") else {}
        return frame, uns
    if isinstance(source, pd.DataFrame):
        return source.copy(), {}
    return pd.DataFrame(source), {}


def _resolve_plot_thresholds(
    thresholds: Mapping[str, float] | bool | None,
    stored: Mapping[str, Any],
) -> dict[str, float]:
    if thresholds is False:
        return {}
    source = stored if thresholds is None or thresholds is True else thresholds
    if not isinstance(source, Mapping):
        raise TypeError(
            "thresholds must be a mapping, True, False, or None"
        )
    return {
        str(key): float(value)
        for key, value in source.items()
        if value is not None and np.isfinite(float(value))
    }


def _density_scatter_trace(
    *,
    x_values: np.ndarray,
    y_values: np.ndarray,
    hover_text: list[str],
    pal: str,
) -> go.Scattergl:
    bins = max(20, min(90, int(np.sqrt(x_values.size))))
    density, x_edges, y_edges = np.histogram2d(
        x_values,
        y_values,
        bins=bins,
    )
    x_bins = np.clip(
        np.searchsorted(x_edges, x_values, side="right") - 1,
        0,
        density.shape[0] - 1,
    )
    y_bins = np.clip(
        np.searchsorted(y_edges, y_values, side="right") - 1,
        0,
        density.shape[1] - 1,
    )
    point_density = density[x_bins, y_bins]
    order = np.argsort(point_density, kind="stable")
    return go.Scattergl(
        x=x_values[order],
        y=y_values[order],
        mode="markers",
        name="Cells",
        marker={
            "color": np.log1p(point_density[order]),
            "colorscale": to_plotly_colorscale(pal),
            "size": 5,
            "opacity": 0.78,
            "line": {"width": 0},
            "colorbar": {"title": "log(1 + density)"},
        },
        text=[hover_text[index] for index in order],
        hovertemplate="%{text}<extra></extra>",
    )


def _qc_hover_text(
    x_values: np.ndarray,
    y_values: np.ndarray,
    pass_values: np.ndarray | None,
    *,
    x: str,
    y: str,
    pass_col: str,
) -> list[str]:
    lines: list[str] = []
    for index, (x_value, y_value) in enumerate(
        zip(x_values, y_values, strict=False)
    ):
        parts = [
            f"{x}: {float(x_value):,.3g}",
            f"{y}: {float(y_value):,.3g}",
        ]
        if pass_values is not None:
            parts.append(f"{pass_col}: {bool(pass_values[index])}")
        lines.append("<br>".join(parts))
    return lines


def _add_qc_scatter_thresholds(
    figure: go.Figure,
    thresholds: Mapping[str, float],
    *,
    x: str,
    y: str,
    log_x: bool,
) -> None:
    if x == "nFrags":
        for key, label in (
            ("min_frags", "min frags"),
            ("max_frags", "max frags"),
        ):
            if key in thresholds:
                value = thresholds[key]
                x_value = (
                    np.log10(max(value, 1.0)) if log_x else value
                )
                figure.add_vline(
                    x=float(x_value),
                    line={"color": "#7A7A7A", "width": 1, "dash": "dash"},
                    annotation_text=label,
                    annotation_position="top",
                )
    elif x == "nPeaks" and "min_peaks" in thresholds:
        value = thresholds["min_peaks"]
        figure.add_vline(
            x=float(np.log10(max(value, 1.0)) if log_x else value),
            line={"color": "#7A7A7A", "width": 1, "dash": "dash"},
            annotation_text="min peaks",
            annotation_position="top",
        )
    if y == "TSSEnrichment" and "min_tss" in thresholds:
        figure.add_hline(
            y=float(thresholds["min_tss"]),
            line={"color": "#7A7A7A", "width": 1, "dash": "dash"},
            annotation_text="min TSS",
        )


def _add_distribution_thresholds(
    figure: go.Figure,
    metric: str,
    thresholds: Mapping[str, float],
    *,
    row: int,
    col: int,
) -> None:
    candidates: list[tuple[float, str]] = []
    if metric == "nFrags":
        for key, label in (
            ("min_frags", "min frags"),
            ("max_frags", "max frags"),
        ):
            if key in thresholds:
                candidates.append(
                    (
                        float(
                            np.log10(max(float(thresholds[key]), 1.0))
                        ),
                        label,
                    )
                )
    elif metric == "TSSEnrichment" and "min_tss" in thresholds:
        candidates.append(
            (float(thresholds["min_tss"]), "min TSS")
        )
    elif metric == "nPeaks" and "min_peaks" in thresholds:
        candidates.append(
            (
                float(
                    np.log10(max(float(thresholds["min_peaks"]), 1.0))
                ),
                "min peaks",
            )
        )
    elif (
        metric == "NucleosomeRatio"
        and "max_nucleosome_ratio" in thresholds
    ):
        candidates.append(
            (
                float(thresholds["max_nucleosome_ratio"]),
                "max ratio",
            )
        )
    elif (
        metric == "BlacklistRatio"
        and "max_blacklist_ratio" in thresholds
    ):
        candidates.append(
            (
                float(thresholds["max_blacklist_ratio"]),
                "max ratio",
            )
        )

    for value, label in candidates:
        figure.add_vline(
            x=value,
            line={"color": "#6A6A6A", "width": 1, "dash": "dash"},
            annotation_text=label,
            annotation_position="top",
            row=row,
            col=col,
        )


def _display_metric_name(metric: str) -> str:
    if metric in {"nFrags", "nPeaks"}:
        return f"log10({metric})"
    return metric


def _display_metric_values(
    metric: str,
    values: np.ndarray,
) -> np.ndarray:
    if metric in {"nFrags", "nPeaks"}:
        return np.log10(np.clip(values, 1.0, None))
    return values


__all__ = [
    "plot_atac_qc_distributions",
    "plot_atac_qc_scatter",
    "plot_atac_qc_summary",
]
