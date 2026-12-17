"""Visualizations for peak-to-GO enrichment and pathway activity."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import sparse

from ..enrich import get_peak2go_results
from ..palettes import to_plotly_colorscale
from .style import apply_plotly_theme


def plot_peak2go_enrichment(
    result_or_adata: ad.AnnData | pd.DataFrame | Mapping[str, Any],
    *,
    n: int = 20,
    group: str | None = None,
    module: str | None = None,
    pal: str = "solarExtra",
    base_size: int = 10,
    **kwargs: Any,
) -> go.Figure:
    """Plot top Peak2GO enrichment results as a compact dot/effect plot."""
    if n < 1:
        raise ValueError("n must be positive")
    frame = _resolve_enrichment_frame(result_or_adata)
    required = {"group", "module", "term_name", "overlap", "NES", "padj"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Peak2GO enrichment is missing columns: {sorted(missing)}"
        )
    if group is not None:
        frame = frame.loc[frame["group"].astype(str) == str(group)]
    if module is not None:
        frame = frame.loc[
            frame["module"].fillna("").astype(str) == str(module)
        ]
    if frame.empty:
        raise ValueError("No Peak2GO enrichment rows match the selection")

    frame = frame.copy()
    frame["_program"] = [
        f"{group_value}|{module_value}"
        if str(module_value or "")
        else str(group_value)
        for group_value, module_value in zip(
            frame["group"],
            frame["module"].fillna(""),
            strict=False,
        )
    ]
    program_order = sorted(
        frame["_program"].astype(str).unique().tolist(),
        key=_natural_sort_key,
    )
    frame = frame.sort_values(
        ["padj", "NES"],
        ascending=[True, False],
        kind="stable",
    )
    top_terms = frame["term_name"].drop_duplicates().head(int(n)).tolist()
    frame = frame.loc[frame["term_name"].isin(top_terms)].copy()
    frame["_label"] = [
        term
        if count == 1
        else f"{term} [{collection}]"
        for term, collection, count in zip(
            frame["term_name"].astype(str),
            frame.get(
                "collection",
                pd.Series("", index=frame.index),
            ).astype(str),
            frame.groupby("term_name")["term_name"].transform("size"),
            strict=False,
        )
    ]
    frame["_neglog10"] = -np.log10(
        np.clip(frame["padj"].to_numpy(dtype=float), 1e-300, 1.0)
    )

    figure = go.Figure()
    if frame["_program"].nunique() == 1:
        ordered = frame.sort_values("NES", ascending=False, kind="stable")
        figure.add_trace(
            go.Scatter(
                x=ordered["NES"].to_numpy(dtype=float),
                y=ordered["_label"].tolist(),
                mode="markers",
                marker={
                    "size": _scaled_marker_sizes(
                        ordered["overlap"],
                        min_size=6.0,
                        max_size=16.0,
                    ),
                    "color": ordered["_neglog10"].to_numpy(dtype=float),
                    "colorscale": to_plotly_colorscale(pal),
                    "colorbar": {"title": "-log10(FDR)"},
                    "line": {"color": "#FFFFFF", "width": 0.6},
                },
                customdata=np.column_stack(
                    [
                        ordered["term_id"].astype(str),
                        ordered["overlap"].to_numpy(dtype=float),
                        ordered["padj"].to_numpy(dtype=float),
                    ]
                ),
                hovertemplate=(
                    "Term: %{y}<br>ID: %{customdata[0]}"
                    "<br>NES: %{x:.3f}<br>Overlap: %{customdata[1]:.0f}"
                    "<br>FDR: %{customdata[2]:.3g}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        figure.update_xaxes(title_text="Normalized enrichment score")
    else:
        term_order = (
            frame.groupby("_label")["padj"]
            .min()
            .sort_values()
            .index.tolist()
        )
        figure.add_trace(
            go.Scatter(
                x=frame["_program"].astype(str),
                y=frame["_label"],
                mode="markers",
                marker={
                    "size": _scaled_marker_sizes(
                        frame["overlap"],
                        min_size=6.0,
                        max_size=16.0,
                    ),
                    "color": frame["NES"].to_numpy(dtype=float),
                    "colorscale": to_plotly_colorscale(pal),
                    "colorbar": {"title": "NES"},
                    "line": {"color": "#FFFFFF", "width": 0.6},
                },
                customdata=np.column_stack(
                    [
                        frame["term_id"].astype(str),
                        frame["padj"].to_numpy(dtype=float),
                    ]
                ),
                hovertemplate=(
                    "Program: %{x}<br>Term: %{y}"
                    "<br>NES: %{marker.color:.3f}"
                    "<br>FDR: %{customdata[1]:.3g}"
                    "<br>ID: %{customdata[0]}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        figure.update_yaxes(
            categoryorder="array",
            categoryarray=list(reversed(term_order)),
        )
        figure.update_xaxes(
            categoryorder="array",
            categoryarray=program_order,
            tickangle=(
                -35
                if len(program_order) > 8
                or max(map(len, program_order)) > 10
                else 0
            ),
        )
    longest_label = max(
        (len(str(label)) for label in frame["_label"]),
        default=10,
    )
    left_margin = min(500, max(180, 6.2 * longest_label + 45))
    figure.update_layout(
        title="Peak-to-GO enrichment",
        width=max(700, 110 * frame["_program"].nunique() + 280),
        height=max(460, 28 * len(top_terms) + 160),
        xaxis={"automargin": True},
        yaxis={"title": "", "automargin": True},
        margin={
            "l": left_margin,
            "r": 90,
            "t": 60,
            "b": 70,
        },
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_peak2go_pathway_activity(
    adata: ad.AnnData,
    *,
    group_by: str | None = None,
    name: str = "Peak2GO",
    top_n: int = 25,
    max_cells: int = 250,
    pal: str = "pyguanaco_zscore",
    base_size: int = 10,
    **kwargs: Any,
) -> go.Figure:
    """Heatmap of inferred single-cell Peak2GO pathway activity."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if top_n < 1 or max_cells < 1:
        raise ValueError("top_n and max_cells must be positive")
    key = f"{name}PathwayActivity"
    if key not in adata.obsm:
        raise KeyError(
            f"{key!r} is unavailable. Run run_peak2go_enrichment() first."
        )
    matrix = adata.obsm[key]
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    values = np.asarray(matrix, dtype=np.float64)
    names = np.asarray(
        adata.uns.get(f"{name}Pathway_names", []),
        dtype=str,
    )
    if values.ndim != 2 or names.size != values.shape[1]:
        raise ValueError("Stored pathway activity and names are misaligned")
    keep_columns = np.argsort(
        -np.nanvar(values, axis=0),
        kind="stable",
    )[: min(int(top_n), values.shape[1])]
    values = values[:, keep_columns]
    selected_names = names[keep_columns]

    if group_by is not None:
        if group_by not in adata.obs:
            raise KeyError(
                f"group_by column {group_by!r} not found in adata.obs"
            )
        group_values = adata.obs[group_by].astype(str).to_numpy()
        groups = sorted(
            pd.unique(group_values).tolist(),
            key=_natural_sort_key,
        )
        display_matrix = np.vstack(
            [
                np.nanmean(values[group_values == group], axis=0)
                for group in groups
            ]
        )
        x_values = groups
        x_title = group_by
    else:
        count = min(int(max_cells), values.shape[0])
        cell_indices = np.linspace(
            0,
            values.shape[0] - 1,
            num=count,
            dtype=int,
        )
        display_matrix = values[cell_indices]
        x_values = adata.obs_names[cell_indices].astype(str).tolist()
        x_title = "Cell"

    figure = go.Figure(
        go.Heatmap(
            z=display_matrix.T,
            x=x_values,
            y=selected_names.tolist(),
            colorscale=to_plotly_colorscale(pal),
            zmid=0.0,
            colorbar={"title": "Pathway activity"},
            hovertemplate=(
                "%{x}<br>%{y}<br>Activity: %{z:.3f}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_layout(
        title="Peak2GO pathway activity",
        width=max(720, min(1600, 12 * len(x_values) + 300)),
        height=max(420, 24 * len(selected_names) + 160),
        xaxis={"title": x_title},
        yaxis={"title": "Pathway", "autorange": "reversed"},
        margin={"l": 180, "r": 45, "t": 60, "b": 80},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_enrichment_frame(
    source: ad.AnnData | pd.DataFrame | Mapping[str, Any],
) -> pd.DataFrame:
    if isinstance(source, ad.AnnData):
        return get_peak2go_results(source)["enrichment"].copy()
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, Mapping) and "enrichment" in source:
        enrichment = source["enrichment"]
        return (
            enrichment.copy()
            if isinstance(enrichment, pd.DataFrame)
            else pd.DataFrame(enrichment)
        )
    return pd.DataFrame(source)


def _natural_sort_key(value: Any) -> tuple[tuple[int, Any], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", str(value))
        if part
    )


def _scaled_marker_sizes(
    overlap: pd.Series,
    *,
    min_size: float,
    max_size: float,
) -> np.ndarray:
    values = pd.to_numeric(overlap, errors="coerce").fillna(0.0)
    array = np.maximum(values.to_numpy(dtype=float), 0.0)
    maximum = float(array.max(initial=0.0))
    if maximum <= 0:
        return np.full(array.size, min_size, dtype=float)
    relative = np.sqrt(array / maximum)
    return min_size + (max_size - min_size) * relative


__all__ = [
    "plot_peak2go_enrichment",
    "plot_peak2go_pathway_activity",
]
