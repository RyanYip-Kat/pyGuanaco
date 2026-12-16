"""Regulatory-linkage heatmaps."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..palettes import get_discrete_colors, to_plotly_colorscale
from .style import apply_plotly_theme


def plot_peak2gene_heatmap(
    adata_or_links: ad.AnnData | pd.DataFrame | dict[str, Any],
    gene_name: str | None = None,
    n_links: int = 30,
    pal: str = "RdBu_r",
    base_size: int = 8,
    return_matrix: bool = False,
    **kwargs: Any,
) -> Any:
    """Plot stored or supplied peak-to-gene links."""
    if isinstance(adata_or_links, ad.AnnData):
        stored = adata_or_links.uns.get("peak2gene_links")
        if stored is None:
            raise ValueError(
                "No peak-to-gene links found. Run add_peak2gene_links() first."
            )
        frame = stored.copy() if isinstance(stored, pd.DataFrame) else pd.DataFrame(stored)
    elif isinstance(adata_or_links, pd.DataFrame):
        frame = adata_or_links.copy()
    else:
        frame = pd.DataFrame(adata_or_links)
    if "correlation" not in frame:
        raise ValueError("Peak-to-gene links must contain a 'correlation' column")

    if "peakName" not in frame:
        if {"seqname", "PeakStart", "PeakEnd"} <= set(frame.columns):
            frame["peakName"] = (
                frame["seqname"].astype(str)
                + ":"
                + frame["PeakStart"].astype(str)
                + "-"
                + frame["PeakEnd"].astype(str)
            )
        elif {"chrom", "start", "end"} <= set(frame.columns):
            frame["peakName"] = (
                frame["chrom"].astype(str)
                + ":"
                + frame["start"].astype(str)
                + "-"
                + frame["end"].astype(str)
            )
    if "geneName" not in frame and "GeneName" in frame:
        frame = frame.rename(columns={"GeneName": "geneName"})
    if "peakName" not in frame or "geneName" not in frame:
        raise ValueError(
            "Peak-to-gene links must contain peakName and geneName columns"
        )

    if gene_name is not None:
        frame = frame.loc[frame["geneName"].astype(str) == str(gene_name)]
    frame = frame.sort_values("correlation", ascending=False).head(int(n_links))
    if frame.empty:
        raise ValueError("No links to display")
    peak_order = frame["peakName"].astype(str).drop_duplicates().tolist()
    gene_order = frame["geneName"].astype(str).drop_duplicates().tolist()
    matrix = frame.pivot_table(
        index="peakName",
        columns="geneName",
        values="correlation",
        aggfunc="max",
        fill_value=0.0,
    ).reindex(index=peak_order, columns=gene_order, fill_value=0.0)
    if return_matrix:
        return matrix

    figure = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(dtype=float),
            x=matrix.columns.astype(str).tolist(),
            y=matrix.index.astype(str).tolist(),
            colorscale=to_plotly_colorscale(pal),
            zmin=-1.0,
            zmax=1.0,
            colorbar={"title": "Correlation"},
            hovertemplate=(
                "Peak: %{y}<br>Gene: %{x}<br>Correlation: %{z:.3f}"
                "<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Peak-to-Gene Links{f': {gene_name}' if gene_name else ''}",
        width=max(440, 85 * len(gene_order) + 180),
        height=max(420, 24 * len(peak_order) + 160),
        xaxis={"title": "Gene", "type": "category"},
        yaxis={"title": "Peak", "autorange": "reversed"},
        margin={"l": 125, "r": 40, "t": 55, "b": 70},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_tf_regulators(
    result_or_adata: ad.AnnData | pd.DataFrame | dict[str, Any],
    *,
    x: str = "cor",
    y: str = "max_delta",
    label_positive: bool = True,
    label_column: str = "tf",
    show_thresholds: bool = True,
    max_labels: int | None = None,
    title: str | None = None,
    base_size: int = 8,
    **kwargs: Any,
) -> go.Figure:
    """Plot Positive TF-regulator correlations and direct-label significant TFs.

    ``x="neg_log10_padj"`` produces a volcano-style view. Significant TFs are
    distinguished by both marker shape/color and direct text annotations, so
    labels remain readable without relying on color alone.
    """
    frame, params = _resolve_tf_regulator_frame(result_or_adata)
    if "TFRegulator" not in frame:
        raise ValueError(
            "Positive TF-regulator result must contain a 'TFRegulator' column"
        )
    if x == "neg_log10_padj":
        if "padj" not in frame:
            raise ValueError(
                "x='neg_log10_padj' requires a 'padj' column"
            )
        padj = frame["padj"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            frame["neg_log10_padj"] = -np.log10(
                np.clip(padj, np.finfo(float).tiny, 1.0)
            )
    if x not in frame or y not in frame:
        raise ValueError(
            f"Requested axes ({x!r}, {y!r}) are not present in the result"
        )
    if label_positive and label_column not in frame:
        raise ValueError(
            f"label_column {label_column!r} is not present in the result"
        )

    x_values = pd.to_numeric(frame[x], errors="coerce").to_numpy(dtype=float)
    y_values = pd.to_numeric(frame[y], errors="coerce").to_numpy(dtype=float)
    positive = frame["TFRegulator"].astype(str).str.upper().to_numpy() == "YES"
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    positive &= finite
    hover_text = _tf_regulator_hover(frame)
    positive_color = get_discrete_colors("stallion", n=2)[0]
    other_color = "#A7A7A7"

    figure = go.Figure()
    for mask, name, color, symbol, size, opacity in (
        (
            ~positive & finite,
            "Other TFs",
            other_color,
            "circle",
            8,
            0.65,
        ),
        (
            positive,
            "Positive TF regulators",
            positive_color,
            "diamond",
            11,
            0.95,
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=x_values[mask],
                y=y_values[mask],
                mode="markers",
                name=name,
                text=[hover_text[index] for index in np.flatnonzero(mask)],
                hovertemplate="%{text}<extra></extra>",
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": size,
                    "opacity": opacity,
                    "line": {"color": "#FFFFFF", "width": 0.8},
                },
            )
        )

    if label_positive:
        label_indices = np.flatnonzero(positive)
        if max_labels is not None:
            if max_labels < 0:
                raise ValueError("max_labels must be non-negative")
            if "padj" in frame:
                order = np.argsort(
                    pd.to_numeric(frame["padj"], errors="coerce")
                    .to_numpy(dtype=float)[label_indices],
                    kind="stable",
                )
                label_indices = label_indices[order][: int(max_labels)]
            else:
                label_indices = label_indices[: int(max_labels)]
        for index in label_indices:
            figure.add_annotation(
                x=float(x_values[index]),
                y=float(y_values[index]),
                text=_tf_regulator_annotation_text(
                    frame.iloc[index],
                    primary_column=label_column,
                ),
                showarrow=False,
                xshift=8,
                yshift=8,
                font={
                    "family": "sans-serif",
                    "size": max(8, int(base_size) + 1),
                    "color": "#272E6A",
                },
                bgcolor="rgba(255,255,255,0.86)",
                bordercolor="rgba(0,0,0,0)",
                borderpad=1,
                captureevents=False,
            )

    if show_thresholds:
        _add_tf_threshold_lines(
            figure,
            frame,
            params=params,
            x=x,
            y=y,
        )

    x_titles = {
        "cor": "Correlation",
        "neg_log10_padj": "-log10(FDR)",
        "padj": "Adjusted P-value",
        "pval": "P-value",
        "max_delta": "Max group delta",
    }
    y_titles = {
        "cor": "Correlation",
        "neg_log10_padj": "-log10(FDR)",
        "padj": "Adjusted P-value",
        "pval": "P-value",
        "max_delta": "Max group delta",
    }
    figure.update_layout(
        title=title or "Positive TF regulators",
        width=680,
        height=500,
        xaxis={"title": x_titles.get(x, x)},
        yaxis={"title": y_titles.get(y, y)},
        margin={"l": 85, "r": 55, "t": 60, "b": 70},
        hovermode="closest",
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_tf_regulator_frame(
    result_or_adata: ad.AnnData | pd.DataFrame | dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    params: dict[str, Any] = {}
    if isinstance(result_or_adata, ad.AnnData):
        stored = result_or_adata.uns.get("PositiveTFRegulators")
        if stored is None:
            raise ValueError(
                "No Positive TF-regulator result found. Run "
                "identify_positive_tf_regulators() first."
            )
        frame = (
            stored.copy()
            if isinstance(stored, pd.DataFrame)
            else pd.DataFrame(stored)
        )
        raw_params = result_or_adata.uns.get("PositiveTFRegulators_params", {})
        if isinstance(raw_params, dict):
            params = dict(raw_params)
    elif isinstance(result_or_adata, pd.DataFrame):
        frame = result_or_adata.copy()
    else:
        frame = pd.DataFrame(result_or_adata)
    return frame, params


def _tf_regulator_hover(frame: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for _, row in frame.iterrows():
        parts = [
            f"TF: {row.get('tf', '')}",
            f"Motif: {row.get('motif', '')}",
            f"Gene: {row.get('gene', '')}",
        ]
        for label, column, digits in (
            ("Correlation", "cor", 3),
            ("Padj", "padj", 3),
            ("Max delta", "max_delta", 3),
        ):
            if column in row and pd.notna(row[column]):
                parts.append(f"{label}: {float(row[column]):.{digits}g}")
        parts.append(f"TFRegulator: {row.get('TFRegulator', '')}")
        lines.append("<br>".join(parts))
    return lines


def _tf_regulator_annotation_text(
    row: pd.Series,
    *,
    primary_column: str,
) -> str:
    """Build a multiline label with TF, motif, and gene identifiers."""
    primary = row.get(primary_column)
    if primary is None or pd.isna(primary) or not str(primary).strip():
        return ""
    lines = [str(primary).strip()]
    for column, title in (
        ("tf", "TF"),
        ("motif", "Motif"),
        ("gene", "Gene"),
    ):
        if column == primary_column:
            continue
        value = row.get(column)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            lines.append(f"{title}: {text}")
    return "<br>".join(lines)


def _add_tf_threshold_lines(
    figure: go.Figure,
    frame: pd.DataFrame,
    *,
    params: dict[str, Any],
    x: str,
    y: str,
) -> None:
    cor_threshold = float(params.get("cor_threshold", 0.5))
    padj_threshold = float(params.get("padj_threshold", 0.01))
    if x == "cor":
        figure.add_vline(
            x=cor_threshold,
            line={"color": "#666666", "width": 0.9, "dash": "dash"},
        )
    elif x == "neg_log10_padj":
        figure.add_vline(
            x=float(-np.log10(max(padj_threshold, np.finfo(float).tiny))),
            line={"color": "#666666", "width": 0.9, "dash": "dash"},
        )
    elif x == "padj":
        figure.add_vline(
            x=padj_threshold,
            line={"color": "#666666", "width": 0.9, "dash": "dash"},
        )

    if y == "max_delta":
        delta_threshold = params.get("max_delta_threshold")
        if delta_threshold is None and "max_delta" in frame:
            values = pd.to_numeric(
                frame["max_delta"], errors="coerce"
            ).to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            delta_threshold = (
                float(np.quantile(values, 0.75))
                if values.size
                else None
            )
        if delta_threshold is not None and np.isfinite(delta_threshold):
            figure.add_hline(
                y=float(delta_threshold),
                line={"color": "#666666", "width": 0.9, "dash": "dash"},
            )


__all__ = ["plot_peak2gene_heatmap", "plot_tf_regulators"]
