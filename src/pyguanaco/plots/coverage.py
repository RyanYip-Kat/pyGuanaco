"""Fragment-derived coverage and TSS enrichment plots."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import uniform_filter1d

from ..data import SingleCellView
from ..footprinting._fragments import iter_fragment_chunks, iter_fragment_regions
from ..palettes import get_discrete_colors
from .style import apply_plotly_theme


def plot_fragment_sizes(
    view: SingleCellView | Any,
    group_by: str = "sample",
    max_size: int = 750,
    pal: str | list[str] | None = None,
    base_size: int = 10,
    return_df: bool = False,
    **kwargs: Any,
) -> Any:
    """Plot fragment-size distributions from 10x fragments."""
    _, obs, fragments = _fragment_context(view)
    if max_size < 1:
        raise ValueError("max_size must be positive")
    group_column = _resolve_group_column(obs, group_by)
    groups, _, group_lookup = _group_lookup(obs, group_column)
    heights = np.zeros((len(groups), int(max_size)), dtype=np.float64)

    selected_barcodes = set(group_lookup)
    for chunk in iter_fragment_chunks(
        fragments,
        barcodes=selected_barcodes,
    ):
        group_indices = np.fromiter(
            (
                group_lookup.get(str(barcode), -1)
                for barcode in chunk["barcode"]
            ),
            dtype=np.int64,
            count=len(chunk),
        )
        valid_group = group_indices >= 0
        if not valid_group.any():
            continue
        widths = (
            chunk["end"].to_numpy(dtype=np.int64)
            - chunk["start"].to_numpy(dtype=np.int64)
        )
        valid = valid_group & (widths >= 0) & (widths < int(max_size))
        if not valid.any():
            continue
        for group_index in range(len(groups)):
            selected = valid & (group_indices == group_index)
            if selected.any():
                heights[group_index] += np.bincount(
                    widths[selected],
                    minlength=int(max_size),
                )[: int(max_size)]

    totals = heights.sum(axis=1, keepdims=True)
    fractions = np.divide(
        heights * 100.0,
        totals,
        out=np.zeros_like(heights),
        where=totals > 0,
    )
    x_values = np.arange(int(max_size))
    if return_df:
        rows = []
        for group_index, group in enumerate(groups):
            rows.append(
                pd.DataFrame(
                    {"group": str(group), "size": x_values, "percent": fractions[group_index]}
                )
            )
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    colors = _resolve_colors(pal, len(groups))
    figure = go.Figure()
    for group_index, group in enumerate(groups):
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=fractions[group_index],
                mode="lines",
                name=str(group),
                line={"color": colors[group_index], "width": 1.8},
                hovertemplate=(
                    "Fragment size: %{x} bp<br>Percentage: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title="Fragment Size Distribution",
        width=650,
        height=450,
        xaxis={"title": "ATAC-seq Fragment Size (bp)"},
        yaxis={"title": "Percentage of Fragments"},
        margin={"l": 75, "r": 30, "t": 55, "b": 65},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def plot_tss_enrichment(
    view: SingleCellView | Any,
    group_by: str = "sample",
    flank: int = 2000,
    norm: int = 100,
    smooth: int = 11,
    pal: str | list[str] | None = None,
    base_size: int = 10,
    return_df: bool = False,
    **kwargs: Any,
) -> Any:
    """Compute and plot per-group TSS insertion enrichment from fragments."""
    source, obs, fragments = _fragment_context(view)
    if flank < 1 or norm < 1 or smooth < 1:
        raise ValueError("flank, norm, and smooth must be positive")
    tss_by_chrom = _tss_positions(source)
    group_column = _resolve_group_column(obs, group_by)
    groups, _, group_lookup = _group_lookup(obs, group_column)
    window = 2 * int(flank) + 1
    profile = np.zeros((len(groups), window), dtype=np.float64)

    selected_barcodes = set(group_lookup)
    tss_regions = [
        (
            chrom,
            max(0, int(position) - int(flank) - 1),
            int(position) + int(flank) + 1,
        )
        for chrom, positions in tss_by_chrom.items()
        for position in positions
    ]
    for chunk in iter_fragment_regions(
        fragments,
        regions=tss_regions,
        barcodes=selected_barcodes,
        build_if_missing=True,
    ):
        group_indices = np.fromiter(
            (
                group_lookup.get(str(barcode), -1)
                for barcode in chunk["barcode"]
            ),
            dtype=np.int64,
            count=len(chunk),
        )
        if not np.any(group_indices >= 0):
            continue
        for chrom, chrom_frame in chunk.groupby("chrom", sort=False):
            tss = tss_by_chrom.get(str(chrom))
            if tss is None or len(tss) == 0:
                continue
            local_groups = group_indices[chrom_frame.index.to_numpy()]
            starts = chrom_frame["start"].to_numpy(dtype=np.int64)
            ends = chrom_frame["end"].to_numpy(dtype=np.int64)
            counts = chrom_frame["count"].to_numpy(dtype=np.float64)
            positions = np.concatenate([starts, ends])
            weights = np.concatenate([counts, counts])
            position_groups = np.concatenate([local_groups, local_groups])
            insertion = np.searchsorted(tss, positions)
            left = np.clip(insertion - 1, 0, len(tss) - 1)
            right = np.clip(insertion, 0, len(tss) - 1)
            choose_left = np.abs(positions - tss[left]) <= np.abs(
                positions - tss[right]
            )
            nearest = np.where(choose_left, tss[left], tss[right])
            relative = positions - nearest
            valid = (position_groups >= 0) & (np.abs(relative) <= int(flank))
            if not valid.any():
                continue
            bins = (relative[valid] + int(flank)).astype(np.int64)
            np.add.at(
                profile,
                (position_groups[valid], bins),
                weights[valid],
            )

    edge = min(int(norm), window // 2)
    if edge > 0:
        baseline = (
            profile[:, :edge].mean(axis=1)
            + profile[:, -edge:].mean(axis=1)
        ) / 2.0
    else:
        baseline = np.ones(len(groups), dtype=float)
    baseline = np.where(baseline > 0, baseline, 1.0)
    normalized = profile / baseline[:, None]
    smoothed = uniform_filter1d(
        normalized,
        size=min(int(smooth), window),
        axis=1,
        mode="nearest",
    )
    x_values = np.arange(window, dtype=np.int64) - int(flank)
    if return_df:
        frames = [
            pd.DataFrame(
                {
                    "group": str(group),
                    "x": x_values,
                    "value": profile[group_index],
                    "normValue": normalized[group_index],
                    "smoothValue": smoothed[group_index],
                }
            )
            for group_index, group in enumerate(groups)
        ]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    colors = _resolve_colors(pal, len(groups))
    figure = go.Figure()
    for group_index, group in enumerate(groups):
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=smoothed[group_index],
                mode="lines",
                name=str(group),
                line={"color": colors[group_index], "width": 1.8},
                hovertemplate=(
                    "Distance: %{x} bp<br>Normalized insertion: %{y:.3g}"
                    "<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title="TSS Enrichment",
        width=650,
        height=450,
        xaxis={"title": "Distance From Center (bp)"},
        yaxis={"title": "Normalized Insertion Profile"},
        margin={"l": 75, "r": 30, "t": 55, "b": 65},
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _fragment_context(
    view: SingleCellView | Any,
) -> tuple[Any, pd.DataFrame, Any]:
    cell_view = view if isinstance(view, SingleCellView) else SingleCellView(view)
    source = cell_view.data
    uns = getattr(source, "uns", {})
    fragments = uns.get("fragments_path")
    if fragments is None:
        genome = uns.get("genome", {})
        if isinstance(genome, dict):
            fragments = genome.get("fragments", genome.get("fragments_path"))
    if fragments is None:
        raise ValueError(
            "No fragments path found in uns['fragments_path']"
        )
    obs = cell_view.obs
    return source, obs, fragments


def _resolve_group_column(obs: pd.DataFrame, group_by: str) -> str:
    if group_by in obs:
        return group_by
    matches = [
        str(column)
        for column in obs.columns
        if str(column).lower() == str(group_by).lower()
    ]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(
        f"group_by column {group_by!r} not found in obs; "
        f"available: {list(obs.columns)}"
    )


def _group_lookup(
    obs: pd.DataFrame,
    group_column: str,
) -> tuple[list[Any], np.ndarray, dict[str, int]]:
    series = obs[group_column]
    if series.isna().any():
        raise ValueError(f"obs[{group_column!r}] contains missing values")
    if isinstance(series.dtype, pd.CategoricalDtype):
        groups = [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    else:
        groups = list(pd.unique(series))
    lookup = {
        str(cell_name): groups.index(group)
        for cell_name, group in series.items()
    }
    return groups, series.to_numpy(), lookup


def _tss_positions(source: Any) -> dict[str, np.ndarray]:
    uns = getattr(source, "uns", {})
    table = uns.get("gene_annotation")
    if table is None:
        genome = uns.get("genome", {})
        if isinstance(genome, dict):
            table = genome.get("genes", genome.get("gene_annotation"))
    if table is None:
        raise ValueError(
            "TSS enrichment requires uns['gene_annotation'] with TSS positions"
        )
    frame = table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    chrom_column = next(
        (
            column
            for column in ("chrom", "seqnames", "chromosome")
            if column in frame.columns
        ),
        None,
    )
    if chrom_column is None:
        raise ValueError("Gene annotation has no chromosome column")
    if "tss" in frame:
        tss = pd.to_numeric(frame["tss"], errors="coerce")
    elif {"start", "end", "strand"} <= set(frame.columns):
        is_minus = frame["strand"].astype(str) == "-"
        tss = np.where(
            is_minus,
            pd.to_numeric(frame["end"], errors="coerce") - 1,
            pd.to_numeric(frame["start"], errors="coerce"),
        )
        tss = pd.Series(tss)
    else:
        raise ValueError(
            "Gene annotation must contain tss or start/end/strand columns"
        )
    result: dict[str, np.ndarray] = {}
    for chrom, values in (
        pd.DataFrame({"chrom": frame[chrom_column].astype(str), "tss": tss})
        .dropna()
        .groupby("chrom")["tss"]
    ):
        result[str(chrom)] = np.unique(values.to_numpy(dtype=np.int64))
    return result


def _resolve_colors(
    pal: str | list[str] | None,
    n_groups: int,
) -> list[str]:
    if pal is None:
        return get_discrete_colors("stallion", n=max(1, n_groups))
    if isinstance(pal, str):
        return get_discrete_colors(pal, n=max(1, n_groups))
    colors = [str(color) for color in pal]
    if not colors:
        return get_discrete_colors("stallion", n=max(1, n_groups))
    return [colors[index % len(colors)] for index in range(max(1, n_groups))]


__all__ = ["plot_fragment_sizes", "plot_tss_enrichment"]
