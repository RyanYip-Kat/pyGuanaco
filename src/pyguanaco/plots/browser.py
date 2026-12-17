"""Archive-style multi-track genome browser plots implemented with Plotly."""

from __future__ import annotations

import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_rgba
from plotly.subplots import make_subplots
from scipy import sparse

from .._plotly_compat import layout_axis_key, subplot_axis_refs
from ..data import SingleCellView
from ..footprinting._fragments import iter_fragment_regions
from ..matrices._common import require_shape, resolve_cell_feature_matrix
from ..palettes import get_discrete_colors
from ._common import ensure_view
from .style import apply_plotly_theme

_TRACK_ALIASES = {
    "bulktrack": "bulkTrack",
    "sctrack": "scTrack",
    "featuretrack": "featureTrack",
    "looptrack": "loopTrack",
    "genetrack": "geneTrack",
}
_DEFAULT_TRACK_SIZES = {
    "bulkTrack": 10.0,
    "scTrack": 10.0,
    "featureTrack": 1.5,
    "loopTrack": 3.0,
    "geneTrack": 4.0,
}
_DEFAULT_SUMMARY = (
    "bulkTrack",
    "featureTrack",
    "loopTrack",
    "geneTrack",
)
_PLUS_COLOR = "#D51F26"
_MINUS_COLOR = "#2B6CB0"
_OTHER_STRAND_COLOR = "#4B5563"


@dataclass
class _GroupSelection:
    names: list[str]
    values: list[Any]
    cells: list[np.ndarray]


@dataclass
class _TilePresence:
    centers: np.ndarray
    starts: np.ndarray
    matrix: sparse.csr_matrix
    cell_lookup: dict[int, int]


def plot_browser_track(
    view_or_adata: SingleCellView | ad.AnnData | Any,
    region: str | tuple[str, int, int] | list[Any] | None = None,
    *,
    chrom: str | None = None,
    start: int | None = None,
    end: int | None = None,
    group_by: str | None = "Clusters",
    use_groups: Sequence[Any] | None = None,
    sample_labels: str = "sample",
    plot_summary: str | Sequence[str] = _DEFAULT_SUMMARY,
    sizes: Sequence[float] | None = (10, 1.5, 3, 4),
    features: Any = None,
    loops: Any = None,
    gene_symbol: str | Sequence[str] | None = None,
    use_matrix: str | None = None,
    log2_norm: bool = True,
    upstream: int = 50_000,
    downstream: int = 50_000,
    tile_size: int = 250,
    max_cells: int = 500,
    min_cells: int = 25,
    norm_method: str = "ReadsInTSS",
    highlight: Any = None,
    highlight_fill: str = "firebrick3",
    ylim: Sequence[float] | None = None,
    pal: Any = None,
    base_size: int = 7,
    sc_tile_size: float = 0.5,
    sc_cells_max: int = 100,
    border_width: float = 0.4,
    tick_width: float = 0.4,
    facet_base_size: int = 7,
    gene_annotation: Any = None,
    title: str = "",
    **layout_kwargs: Any,
) -> go.Figure | dict[str, go.Figure]:
    """Plot an ArchR-style stack of native Plotly genome browser tracks.

    Tracks include fragment-derived bulk and single-cell coverage, interval
    features, co-accessibility loops, and gene models. A gene-level matrix can
    be attached to the right of the first bulk/single-cell track.
    """
    requested_tracks = _normalize_plot_summary(plot_summary)
    if use_matrix is not None and gene_symbol is None:
        raise ValueError("use_matrix requires gene_symbol to select a feature")
    if int(tile_size) < 1:
        raise ValueError("tile_size must be a positive integer")
    if int(min_cells) < 0:
        raise ValueError("min_cells must be non-negative")
    if int(max_cells) < 1:
        raise ValueError("max_cells must be at least 1")
    if int(sc_cells_max) < 1:
        raise ValueError("sc_cells_max must be at least 1")
    if float(sc_tile_size) < 0:
        raise ValueError("sc_tile_size must be non-negative")
    if int(upstream) < 0 or int(downstream) < 0:
        raise ValueError("upstream and downstream must be non-negative")
    if float(border_width) < 0 or float(tick_width) < 0:
        raise ValueError("border_width and tick_width must be non-negative")
    validated_ylim = _validate_ylim(ylim)

    cell_view = ensure_view(view_or_adata)
    adata = _resolve_feature_adata(cell_view)
    gene_source = _resolve_gene_source(cell_view, adata, gene_annotation)
    targets = _resolve_targets(
        cell_view,
        adata,
        region=region,
        chrom=chrom,
        start=start,
        end=end,
        gene_symbol=gene_symbol,
        gene_source=gene_source,
        upstream=int(upstream),
        downstream=int(downstream),
    )
    track_sizes = _resolve_track_sizes(requested_tracks, sizes)
    highlights = _normalize_regions(highlight)

    figures: list[tuple[str | None, go.Figure]] = []
    for symbol, (chrom_value, start_value, end_value) in targets:
        figure = _render_browser_region(
            cell_view,
            adata,
            chrom=chrom_value,
            start=start_value,
            end=end_value,
            symbol=symbol,
            requested_tracks=requested_tracks,
            track_sizes=track_sizes,
            group_by=group_by,
            use_groups=use_groups,
            sample_labels=sample_labels,
            features=features,
            loops=loops,
            use_matrix=use_matrix,
            log2_norm=bool(log2_norm),
            tile_size=int(tile_size),
            max_cells=int(max_cells),
            min_cells=int(min_cells),
            norm_method=str(norm_method),
            highlights=highlights,
            highlight_fill=str(highlight_fill),
            ylim=validated_ylim,
            pal=pal,
            base_size=int(base_size),
            sc_tile_size=float(sc_tile_size),
            sc_cells_max=int(sc_cells_max),
            border_width=float(border_width),
            tick_width=float(tick_width),
            facet_base_size=int(facet_base_size),
            gene_source=gene_source,
            title=title,
            layout_kwargs=layout_kwargs,
        )
        figures.append((symbol, figure))

    if len(figures) == 1:
        return figures[0][1]
    result: dict[str, go.Figure] = {}
    for symbol, figure in figures:
        if symbol is None:
            raise RuntimeError("Multiple regions require named gene_symbol targets")
        result[symbol] = figure
    return result


def _render_browser_region(
    view: SingleCellView,
    adata: ad.AnnData,
    *,
    chrom: str,
    start: int,
    end: int,
    symbol: str | None,
    requested_tracks: list[str],
    track_sizes: dict[str, float],
    group_by: str | None,
    use_groups: Sequence[Any] | None,
    sample_labels: str,
    features: Any,
    loops: Any,
    use_matrix: str | None,
    log2_norm: bool,
    tile_size: int,
    max_cells: int,
    min_cells: int,
    norm_method: str,
    highlights: pd.DataFrame | None,
    highlight_fill: str,
    ylim: tuple[float, float] | None,
    pal: Any,
    base_size: int,
    sc_tile_size: float,
    sc_cells_max: int,
    border_width: float,
    tick_width: float,
    facet_base_size: int,
    gene_source: Any,
    title: str,
    layout_kwargs: dict[str, Any],
) -> go.Figure:
    del sample_labels
    observations = view.obs
    needs_groups = (
        "bulkTrack" in requested_tracks
        or "scTrack" in requested_tracks
        or use_matrix is not None
    )
    groups = (
        _select_groups(
            observations,
            group_by=group_by,
            use_groups=use_groups,
            min_cells=min_cells,
        )
        if needs_groups
        else None
    )

    needs_fragments = (
        "bulkTrack" in requested_tracks or "scTrack" in requested_tracks
    )
    fragments_path = _resolve_fragments_path(view, adata) if needs_fragments else None
    if needs_fragments and fragments_path is None:
        raise ValueError(
            "bulkTrack/scTrack require a fragments path in uns['fragments_path']"
        )

    bulk_cells: list[np.ndarray] = []
    sc_cells: list[np.ndarray] = []
    tile_presence: _TilePresence | None = None
    if groups is not None and needs_fragments:
        rng = np.random.default_rng(1)
        bulk_cells = [
            _sample_cell_indices(cells, max_cells, rng) for cells in groups.cells
        ]
        sc_cells = [
            _sample_cell_indices(cells, sc_cells_max, rng) for cells in groups.cells
        ]
        needed_cells: list[int] = []
        seen_cells: set[int] = set()
        for cells in [*bulk_cells, *sc_cells]:
            for cell_index in cells.tolist():
                if cell_index not in seen_cells:
                    seen_cells.add(cell_index)
                    needed_cells.append(cell_index)
        needed_cells.sort()
        tile_presence = _compute_tile_presence(
            observations,
            cell_indices=np.asarray(needed_cells, dtype=np.int64),
            fragments_path=fragments_path,
            chrom=chrom,
            start=start,
            end=end,
            tile_size=tile_size,
        )

    feature_groups = _resolve_feature_groups(view, features)
    loop_groups = _resolve_loop_groups(view, adata, loops)
    gene_rows = (
        _gene_rows_for_region(gene_source, chrom=chrom, start=start, end=end)
        if gene_source is not None
        else None
    )

    rows: list[dict[str, Any]] = []
    row_heights: list[float] = []
    for track_name in requested_tracks:
        size = float(track_sizes[track_name])
        if track_name == "bulkTrack":
            if groups is None or tile_presence is None:
                continue
            group_heights = [size / max(len(groups.names), 1)] * len(groups.names)
            for group_index, group_name in enumerate(groups.names):
                rows.append(
                    {
                        "kind": "bulk",
                        "group_index": group_index,
                        "group_name": group_name,
                    }
                )
                row_heights.append(group_heights[group_index])
        elif track_name == "scTrack":
            if groups is None or tile_presence is None:
                continue
            rows.append({"kind": "sc"})
            row_heights.append(size)
        elif track_name == "featureTrack":
            if feature_groups is None:
                continue
            rows.append({"kind": "feature", "groups": feature_groups})
            row_heights.append(size)
        elif track_name == "loopTrack":
            if loop_groups is None:
                continue
            group_count = max(len(loop_groups), 1)
            for loop_group_name, loop_table in loop_groups.items():
                rows.append(
                    {
                        "kind": "loop",
                        "groups": {loop_group_name: loop_table},
                        "group_name": loop_group_name,
                    }
                )
                row_heights.append(size / group_count)
        elif track_name == "geneTrack":
            if gene_rows is None:
                continue
            rows.append({"kind": "gene", "genes": gene_rows})
            row_heights.append(size)

    if not rows:
        raise ValueError(
            f"No browser tracks could be constructed at {chrom}:{start}-{end}"
        )

    group_colors = _resolve_group_colors(pal, groups.names if groups else [])
    feature_plot_start: int | None = None
    feature_plot_span = 0
    if use_matrix is not None:
        if groups is None:
            raise RuntimeError("Feature matrix panel requires observed cell groups")
        candidate = next(
            (
                index
                for index, row in enumerate(rows)
                if row["kind"] in {"bulk", "sc"}
            ),
            0,
        )
        feature_plot_start = candidate
        feature_plot_span = 1
        if rows[candidate]["kind"] == "bulk":
            while (
                candidate + feature_plot_span < len(rows)
                and rows[candidate + feature_plot_span]["kind"] == "bulk"
            ):
                feature_plot_span += 1

    nrows = len(rows)
    ncols = 2 if feature_plot_start is not None else 1
    normalized_heights = np.asarray(row_heights, dtype=float)
    normalized_heights = normalized_heights / max(normalized_heights.sum(), 1e-12)
    subplot_kwargs: dict[str, Any] = {
        "rows": nrows,
        "cols": ncols,
        "shared_xaxes": True,
        "row_heights": normalized_heights.tolist(),
        "vertical_spacing": 0.025 if nrows > 1 else 0.05,
    }
    if ncols == 2:
        subplot_kwargs["horizontal_spacing"] = 0.05
        subplot_kwargs["column_widths"] = [0.78, 0.22]
        specs: list[list[dict[str, Any] | None]] = [
            [{}, None] for _ in range(nrows)
        ]
        specs[feature_plot_start][1] = {"rowspan": feature_plot_span}
        subplot_kwargs["specs"] = specs
    figure = make_subplots(**subplot_kwargs)

    bulk_arrays: list[np.ndarray] = []
    if any(row["kind"] == "bulk" for row in rows):
        assert groups is not None
        assert tile_presence is not None
        for group_index, cells in enumerate(bulk_cells):
            bulk_arrays.append(
                _bulk_group_signal(
                    tile_presence,
                    cells,
                    observations,
                    norm_method=norm_method,
                    group_name=str(groups.names[group_index]),
                )
            )
    clipped_bulk, bulk_range = _clip_bulk_arrays(bulk_arrays, ylim=ylim)
    bulk_array_lookup = dict(enumerate(clipped_bulk))
    loop_value_range = _loop_value_range(loop_groups)

    for row_index, row in enumerate(rows, start=1):
        kind = row["kind"]
        if kind == "bulk":
            assert groups is not None
            assert tile_presence is not None
            group_index = int(row["group_index"])
            group_name = str(row["group_name"])
            color = group_colors[group_index]
            values = bulk_array_lookup[group_index]
            figure.add_trace(
                go.Scatter(
                    x=tile_presence.centers,
                    y=values,
                    mode="lines",
                    fill="tozeroy",
                    name=group_name,
                    showlegend=False,
                    line={"color": color, "width": 1.2},
                    fillcolor=_rgba(color, 0.35),
                    hovertemplate=(
                        f"{group_name}<br>Position: %{{x}} bp<br>"
                        "Normalized signal: %{y:.4g}<extra></extra>"
                    ),
                ),
                row=row_index,
                col=1,
            )
            if bulk_range is not None:
                figure.update_yaxes(
                    range=list(bulk_range),
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    row=row_index,
                    col=1,
                )
            else:
                figure.update_yaxes(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    row=row_index,
                    col=1,
                )
            _add_group_lane_label(
                figure,
                row=row_index,
                col=1,
                text=group_name,
                font_size=facet_base_size,
            )
        elif kind == "sc":
            assert groups is not None
            assert tile_presence is not None
            _draw_sc_track(
                figure,
                tile_presence,
                sc_cells,
                observations,
                groups,
                group_colors,
                row=row_index,
                sc_tile_size=sc_tile_size,
            )
        elif kind == "feature":
            _draw_feature_track(
                figure,
                row["groups"],
                chrom=chrom,
                start=start,
                end=end,
                colors=_resolve_group_colors(
                    pal, list(row["groups"].keys())
                ),
                row=row_index,
            )
        elif kind == "loop":
            row_loop_range = (
                loop_value_range
                if loop_value_range is not None
                else (None, None)
            )
            _draw_loop_track(
                figure,
                row["groups"],
                chrom=chrom,
                start=start,
                end=end,
                row=row_index,
                title=str(row.get("group_name", "Loops")),
                value_min=row_loop_range[0],
                value_max=row_loop_range[1],
            )
        elif kind == "gene":
            _draw_browser_gene_track(
                figure,
                row["genes"],
                row=row_index,
            )

        x_ref, _ = subplot_axis_refs(figure, row_index, 1)
        figure.layout[layout_axis_key(x_ref)].update(
            range=[float(start), float(end)],
            showticklabels=(row_index == nrows),
            title=(
                "Genomic coordinate (bp)"
                if row_index == nrows
                else None
            ),
        )
        if highlights is not None and not highlights.empty:
            _add_highlights(
                figure,
                highlights,
                row=row_index,
                col=1,
                fill=highlight_fill,
            )

    if use_matrix is not None and feature_plot_start is not None:
        assert symbol is not None
        assert groups is not None
        _draw_feature_matrix_panel(
            figure,
            adata,
            use_matrix=use_matrix,
            feature=symbol,
            groups=groups,
            group_colors=group_colors,
            row=feature_plot_start + 1,
            log2_norm=log2_norm,
            base_size=base_size,
        )

    coord_title = f"{chrom}:{start}-{end}"
    resolved_title = f"{coord_title} {title}".strip() if title else coord_title
    figure_height = max(400, int(sum(row_heights) * 34 + 95))
    figure_width = 1020 if ncols == 2 else 880
    figure.update_layout(
        template="plotly_white",
        width=figure_width,
        height=figure_height,
        title=resolved_title,
        margin={
            "l": 72,
            "r": 105 if ncols == 2 else 55,
            "t": 68,
            "b": 56,
        },
        hovermode="closest",
        showlegend=False,
    )
    apply_plotly_theme(figure, base_size=base_size, legend=False)
    for key in list(figure.layout.to_plotly_json()):
        if re.fullmatch(r"[xy]axis\d*", key):
            figure.layout[key].update(
                linewidth=border_width,
                tickwidth=tick_width,
            )
    if layout_kwargs:
        figure.update_layout(**layout_kwargs)
    return figure


def _normalize_plot_summary(
    plot_summary: str | Sequence[str],
) -> list[str]:
    values = [plot_summary] if isinstance(plot_summary, str) else list(plot_summary)
    if not values:
        raise ValueError("plot_summary must contain at least one track")
    result: list[str] = []
    for value in values:
        key = str(value).lower()
        if key not in _TRACK_ALIASES:
            raise ValueError(
                f"Unknown plot_summary track {value!r}; "
                f"choose from {sorted(_TRACK_ALIASES.values())}"
            )
        canonical = _TRACK_ALIASES[key]
        if canonical not in result:
            result.append(canonical)
    return result


def _resolve_track_sizes(
    requested_tracks: Sequence[str],
    sizes: Sequence[float] | None,
) -> dict[str, float]:
    if sizes is None:
        return {track: _DEFAULT_TRACK_SIZES[track] for track in requested_tracks}
    values = [float(value) for value in sizes]
    if any(not np.isfinite(value) or value <= 0 for value in values):
        raise ValueError("sizes must contain positive finite values")
    if len(values) == len(requested_tracks) and (
        tuple(values) != (10.0, 1.5, 3.0, 4.0)
        or tuple(requested_tracks) == _DEFAULT_SUMMARY
    ):
        return dict(zip(requested_tracks, values))
    if tuple(values) == (10.0, 1.5, 3.0, 4.0):
        return {track: _DEFAULT_TRACK_SIZES[track] for track in requested_tracks}
    raise ValueError(
        "sizes must have one value per requested plot_summary track"
    )


def _validate_ylim(
    ylim: Sequence[float] | None,
) -> tuple[float, float] | None:
    if ylim is None:
        return None
    if isinstance(ylim, (str, bytes)):
        raise TypeError("ylim must contain two quantiles between 0 and 1")
    values = tuple(float(value) for value in ylim)
    if len(values) != 2 or not (0.0 <= values[0] < values[1] <= 1.0):
        raise ValueError("ylim must contain two increasing quantiles between 0 and 1")
    return values


def _resolve_targets(
    view: SingleCellView,
    adata: ad.AnnData,
    *,
    region: str | tuple[str, int, int] | list[Any] | None,
    chrom: str | None,
    start: int | None,
    end: int | None,
    gene_symbol: str | Sequence[str] | None,
    gene_source: Any,
    upstream: int,
    downstream: int,
) -> list[tuple[str | None, tuple[str, int, int]]]:
    if region is not None:
        chrom_value, start_value, end_value = _parse_region(region)
        symbols = _normalize_symbols(gene_symbol)
        if symbols:
            return [
                (symbol, (chrom_value, start_value, end_value))
                for symbol in symbols
            ]
        return [(None, (chrom_value, start_value, end_value))]

    if chrom is not None or start is not None or end is not None:
        if chrom is None or start is None or end is None:
            raise ValueError("chrom, start, and end must be supplied together")
        chrom_value, start_value, end_value = _parse_region(
            (str(chrom), int(start), int(end))
        )
        symbols = _normalize_symbols(gene_symbol)
        if symbols:
            return [
                (symbol, (chrom_value, start_value, end_value))
                for symbol in symbols
            ]
        return [(None, (chrom_value, start_value, end_value))]

    symbols = _normalize_symbols(gene_symbol)
    if not symbols:
        raise ValueError(
            "Specify region, chrom/start/end, or gene_symbol for plot_browser_track"
        )
    if gene_source is None:
        raise ValueError("gene_symbol requires a gene annotation or GTF file")
    if upstream + downstream <= 0:
        raise ValueError("upstream + downstream must be positive")
    gene_table = _gene_lookup_table(gene_source)
    if gene_table.empty:
        raise ValueError("Gene annotation contains no genes")
    return _resolve_regions_from_gene_table(
        gene_table,
        symbols,
        upstream=upstream,
        downstream=downstream,
    )


def _parse_region(
    region: str | tuple[str, int, int] | list[Any],
) -> tuple[str, int, int]:
    from .track import parse_locus

    return parse_locus(region)


def _normalize_symbols(
    gene_symbol: str | Sequence[str] | None,
) -> list[str]:
    if gene_symbol is None:
        return []
    symbols = (
        [gene_symbol] if isinstance(gene_symbol, str) else list(gene_symbol)
    )
    result = [str(symbol) for symbol in symbols]
    if any(not symbol for symbol in result):
        raise ValueError("gene_symbol values must be non-empty")
    return result


def _resolve_feature_adata(view: SingleCellView) -> ad.AnnData:
    data = view.data
    if isinstance(data, ad.AnnData):
        return data
    modalities = getattr(data, "mod", {})
    candidates = []
    if view.modality is not None:
        candidates.append(view.modality)
    candidates.extend(["atac", "peaks", "rna"])
    for candidate in candidates:
        if candidate in modalities and isinstance(
            modalities[candidate], ad.AnnData
        ):
            return modalities[candidate]
    raise TypeError("plot_browser_track requires AnnData or a MuData peak modality")


def _select_groups(
    obs: pd.DataFrame,
    *,
    group_by: str | None,
    use_groups: Sequence[Any] | None,
    min_cells: int,
) -> _GroupSelection:
    if group_by is None:
        values = np.full(len(obs), "All cells", dtype=object)
        series = pd.Series(values, index=obs.index)
        column_name = None
    else:
        column_name = _find_column(obs.columns, group_by)
        if column_name is None:
            raise KeyError(
                f"group_by column {group_by!r} not found in obs; "
                f"available: {list(obs.columns)}"
            )
        series = obs[column_name]
    if series.isna().any():
        raise ValueError(f"obs[{column_name or 'group_by'!r}] contains missing values")

    observed = _ordered_unique(series)
    selected_values: list[Any] = []
    if use_groups is not None:
        requested = list(use_groups)
        if not requested:
            raise ValueError("use_groups must contain at least one group")
        for requested_group in requested:
            match = _match_group_value(observed, requested_group)
            if match is None:
                raise ValueError(
                    f"Unknown group {requested_group!r} in use_groups; "
                    f"available: {[str(value) for value in observed]}"
                )
            if match not in selected_values:
                selected_values.append(match)
    else:
        selected_values = observed

    names: list[str] = []
    values: list[Any] = []
    cells_by_group: list[np.ndarray] = []
    for value in selected_values:
        mask = (series == value).to_numpy()
        indices = np.flatnonzero(mask).astype(np.int64)
        if indices.size < int(min_cells):
            continue
        names.append(str(value))
        values.append(value)
        cells_by_group.append(indices)
    if not names:
        raise ValueError(
            f"No groups meet min_cells={min_cells} in obs[{column_name or 'group_by'!r}]"
        )
    return _GroupSelection(names=names, values=values, cells=cells_by_group)


def _find_column(
    columns: Sequence[str],
    requested: str,
) -> str | None:
    if requested in columns:
        return str(requested)
    matches = [
        str(column)
        for column in columns
        if str(column).lower() == str(requested).lower()
    ]
    return matches[0] if len(matches) == 1 else None


def _ordered_unique(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            value
            for value in series.cat.categories.tolist()
            if bool((series == value).any())
        ]
    return list(pd.unique(series))


def _match_group_value(
    available: Sequence[Any],
    requested: Any,
) -> Any | None:
    for value in available:
        if value == requested:
            return value
    text = str(requested).casefold()
    matches = [value for value in available if str(value).casefold() == text]
    return matches[0] if len(matches) == 1 else None


def _sample_cell_indices(
    indices: np.ndarray,
    limit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if indices.size <= int(limit):
        return indices.copy()
    selected = rng.choice(indices, size=int(limit), replace=False)
    return np.sort(selected.astype(np.int64))


def _resolve_fragments_path(
    view: SingleCellView,
    adata: ad.AnnData,
) -> Path | None:
    sources: list[Any] = []
    for data in (adata, getattr(view.data, "uns", None)):
        if data is None:
            continue
        uns = data.uns if hasattr(data, "uns") else data
        if isinstance(uns, Mapping):
            sources.append(uns)
    for uns in sources:
        for key in ("fragments_path", "fragments"):
            value = uns.get(key)
            if value is not None:
                return Path(str(value))
        genome = uns.get("genome")
        if isinstance(genome, Mapping):
            for key in ("fragments_path", "fragments"):
                value = genome.get(key)
                if value is not None:
                    return Path(str(value))
    return None


def _compute_tile_presence(
    obs: pd.DataFrame,
    *,
    cell_indices: np.ndarray,
    fragments_path: str | Path,
    chrom: str,
    start: int,
    end: int,
    tile_size: int,
) -> _TilePresence:
    tile_origin = (int(start) // int(tile_size)) * int(tile_size)
    tile_stop = ((int(end) - 1) // int(tile_size) + 1) * int(tile_size)
    starts = np.arange(tile_origin, tile_stop, int(tile_size), dtype=np.int64)
    if starts.size == 0:
        starts = np.asarray([tile_origin], dtype=np.int64)
    centers = starts.astype(np.float64) + float(tile_size) / 2.0
    n_tiles = len(starts)

    ordered_cells = np.asarray(cell_indices, dtype=np.int64)
    cell_lookup = {
        int(original_index): row
        for row, original_index in enumerate(ordered_cells.tolist())
    }
    barcode_lookup = {
        str(obs.index[int(original_index)]): row
        for row, original_index in enumerate(ordered_cells.tolist())
    }
    selected_barcodes = set(barcode_lookup)
    all_rows: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    for chunk in iter_fragment_regions(
        fragments_path,
        regions=[(chrom, max(0, int(start) - 2000), int(end) + 2000)],
        barcodes=selected_barcodes,
        chunk_size=max(1000, len(selected_barcodes) * 20),
        build_if_missing=True,
    ):
        overlap = (
            (chunk["end"].to_numpy(dtype=np.int64) > int(start))
            & (chunk["start"].to_numpy(dtype=np.int64) < int(end))
        )
        if not overlap.any():
            continue
        subset = chunk.loc[overlap]
        fragment_barcodes = subset["barcode"].astype(str).tolist()
        local_rows = np.fromiter(
            (barcode_lookup.get(barcode, -1) for barcode in fragment_barcodes),
            dtype=np.int64,
            count=len(fragment_barcodes),
        )
        if not np.any(local_rows >= 0):
            continue
        positions = np.concatenate(
            [
                subset["start"].to_numpy(dtype=np.int64),
                subset["end"].to_numpy(dtype=np.int64),
            ]
        )
        repeated_rows = np.concatenate([local_rows, local_rows])
        tile_indices = (positions - tile_origin) // int(tile_size)
        valid = (
            (repeated_rows >= 0)
            & (tile_indices >= 0)
            & (tile_indices < n_tiles)
        )
        if valid.any():
            all_rows.append(repeated_rows[valid])
            all_cols.append(tile_indices[valid].astype(np.int64))

    if all_rows:
        row_values = np.concatenate(all_rows)
        col_values = np.concatenate(all_cols)
        matrix = sparse.coo_matrix(
            (
                np.ones(len(row_values), dtype=np.float64),
                (row_values, col_values),
            ),
            shape=(len(ordered_cells), n_tiles),
        ).tocsr()
        matrix.sum_duplicates()
        matrix.data[:] = 1.0
        matrix.sort_indices()
    else:
        matrix = sparse.csr_matrix(
            (len(ordered_cells), n_tiles),
            dtype=np.float64,
        )
    return _TilePresence(
        centers=centers,
        starts=starts,
        matrix=matrix,
        cell_lookup=cell_lookup,
    )


def _bulk_group_signal(
    presence: _TilePresence,
    sampled_cells: np.ndarray,
    obs: pd.DataFrame,
    *,
    norm_method: str,
    group_name: str,
) -> np.ndarray:
    matrix_rows = [
        presence.cell_lookup[int(cell_index)]
        for cell_index in sampled_cells.tolist()
        if int(cell_index) in presence.cell_lookup
    ]
    if matrix_rows:
        counts = np.asarray(
            presence.matrix[matrix_rows, :].sum(axis=0)
        ).ravel().astype(np.float64)
    else:
        counts = np.zeros(presence.matrix.shape[1], dtype=np.float64)
    factor = _group_normalization_factor(
        obs,
        sampled_cells,
        norm_method=norm_method,
        group_name=group_name,
    )
    return counts * (10000.0 / factor)


def _group_normalization_factor(
    obs: pd.DataFrame,
    cell_indices: np.ndarray,
    *,
    norm_method: str,
    group_name: str,
) -> float:
    normalized = re.sub(r"[_\s-]", "", str(norm_method)).lower()
    if normalized == "none":
        return 10000.0
    if normalized == "ncells":
        return float(max(len(cell_indices), 1))

    alias_map = {
        "readsintss": (
            "ReadsInTSS",
            "TSS_fragments",
            "tss_fragments",
            "TSSFragments",
        ),
        "readsinpromoter": (
            "ReadsInPromoter",
            "promoter_region_fragments",
            "PromoterFragments",
        ),
        "nfrags": (
            "NFrags",
            "n_fragments",
            "nFragments",
            "fragments",
        ),
    }
    candidates = alias_map.get(normalized, (str(norm_method),))
    resolved_column: str | None = None
    for candidate in candidates:
        resolved_column = _find_column(obs.columns, candidate)
        if resolved_column is not None:
            break
    if resolved_column is None:
        raise ValueError(
            f"norm_method {norm_method!r} was not found in obs; "
            f"available columns: {list(obs.columns)}"
        )
    values = pd.to_numeric(obs[resolved_column], errors="coerce")
    selected = values.iloc[np.asarray(cell_indices, dtype=int)].to_numpy(dtype=float)
    if not np.isfinite(selected).all() or np.any(selected < 0):
        raise ValueError(
            f"norm_method column {resolved_column!r} has invalid values "
            f"for group {group_name!r}"
        )
    factor = float(selected.sum())
    if factor <= 0:
        raise ValueError(
            f"norm_method column {resolved_column!r} sums to zero "
            f"for group {group_name!r}"
        )
    return factor


def _clip_bulk_arrays(
    arrays: Sequence[np.ndarray],
    *,
    ylim: tuple[float, float] | None,
) -> tuple[list[np.ndarray], tuple[float, float] | None]:
    if not arrays:
        return [], None
    pooled = np.concatenate(
        [np.asarray(values, dtype=np.float64).ravel() for values in arrays]
    )
    finite = pooled[np.isfinite(pooled)]
    if finite.size == 0:
        return [np.asarray(values, dtype=float).copy() for values in arrays], None
    quantiles = ylim if ylim is not None else (0.0, 0.999)
    low, high = np.quantile(finite, quantiles)
    low = float(low)
    high = float(high)
    if high <= low:
        high = low + 1e-12
    clipped = [
        np.clip(np.asarray(values, dtype=np.float64), low, high)
        for values in arrays
    ]
    return clipped, (low, high)


def _draw_sc_track(
    figure: go.Figure,
    presence: _TilePresence,
    sc_cells: Sequence[np.ndarray],
    obs: pd.DataFrame,
    groups: _GroupSelection,
    colors: Sequence[str],
    *,
    row: int,
    sc_tile_size: float,
) -> None:
    all_cell_names: list[str] = []
    gaps = float(sc_tile_size)
    for group_index, (group_name, cells) in enumerate(
        zip(groups.names, sc_cells)
    ):
        matrix_rows = [
            presence.cell_lookup[int(cell_index)]
            for cell_index in cells.tolist()
            if int(cell_index) in presence.cell_lookup
        ]
        if matrix_rows:
            values = presence.matrix[matrix_rows, :].toarray()
            cell_names = [
                str(obs.index[int(cell_index)])
                for cell_index in cells.tolist()
                if int(cell_index) in presence.cell_lookup
            ]
        else:
            values = np.zeros((0, presence.matrix.shape[1]), dtype=float)
            cell_names = []
        all_cell_names.extend(cell_names)
        color = colors[group_index]
        figure.add_trace(
            go.Heatmap(
                x=presence.centers,
                y=cell_names,
                z=values,
                zmin=0.0,
                zmax=1.0,
                colorscale=[
                    [0.0, "rgba(255,255,255,0)"],
                    [1.0, color],
                ],
                xgap=gaps,
                ygap=gaps,
                showscale=False,
                name=group_name,
                hovertemplate=(
                    f"{group_name}<br>Cell: %{{y}}<br>"
                    "Position: %{x} bp<br>Accessible: %{z}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=all_cell_names,
        autorange="reversed",
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        title="Cells",
        row=row,
        col=1,
    )


def _resolve_feature_groups(
    view: SingleCellView,
    features: Any,
) -> dict[str, pd.DataFrame] | None:
    if features is None:
        coordinates = view.peak_coordinates()
        if coordinates is None or coordinates.empty:
            return None
        table = coordinates.reset_index().copy()
        return {"Peaks": _normalize_interval_table(table)}

    if isinstance(features, Mapping):
        if _mapping_looks_like_table(features):
            return {"Peaks": _normalize_interval_table(pd.DataFrame(features))}
        result: dict[str, pd.DataFrame] = {}
        for name, source in features.items():
            result[str(name)] = _normalize_interval_table(source)
        return result or None

    if isinstance(features, pd.DataFrame):
        if "feature" in features.columns:
            values = features["feature"].fillna("").astype(str)
            unique_values = [value for value in pd.unique(values) if value]
            if len(unique_values) > 1:
                return {
                    value: _normalize_interval_table(
                        features.loc[values == value].copy()
                    )
                    for value in unique_values
                }
        return {"Peaks": _normalize_interval_table(features)}

    return {"Peaks": _normalize_interval_table(features)}


def _normalize_interval_table(source: Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        table = source.copy()
    elif isinstance(source, Mapping):
        table = pd.DataFrame(source)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".gtf", ".gff", ".gff3"}:
            table = _read_gtf_records(path, features={"gene", "exon"})
        else:
            table = _read_bed_like(path)
    else:
        rows: list[dict[str, Any]] = []
        for item in list(source):
            if isinstance(item, str):
                chrom_value, start_value, end_value = _parse_region(item)
                rows.append(
                    {
                        "chrom": chrom_value,
                        "start": start_value,
                        "end": end_value,
                    }
                )
            elif isinstance(item, Mapping):
                rows.append(dict(item))
            else:
                values = list(item)
                if len(values) < 3:
                    raise ValueError(
                        "Feature intervals must contain chrom, start, and end"
                    )
                row = {
                    "chrom": values[0],
                    "start": values[1],
                    "end": values[2],
                }
                if len(values) >= 4:
                    row["name"] = values[3]
                rows.append(row)
        table = pd.DataFrame(rows)
    return _coerce_interval_table(table)


def _coerce_interval_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame(
            columns=["chrom", "start", "end", "name"]
        )
    rename_map = {}
    for candidate in ("chr", "seqnames", "chromosome"):
        if "chrom" not in table.columns and candidate in table.columns:
            rename_map[candidate] = "chrom"
    if rename_map:
        table = table.rename(columns=rename_map)
    required = {"chrom", "start", "end"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"Interval table is missing required columns: {sorted(missing)}"
        )
    table = table.copy()
    table["chrom"] = table["chrom"].astype(str)
    table["start"] = pd.to_numeric(
        table["start"], errors="raise"
    ).astype(np.int64)
    table["end"] = pd.to_numeric(
        table["end"], errors="raise"
    ).astype(np.int64)
    invalid = (table["start"] < 0) | (table["end"] <= table["start"])
    if invalid.any():
        raise ValueError("Interval features require 0 <= start < end")
    if "name" not in table.columns:
        table["name"] = [
            f"feature_{index + 1}" for index in range(len(table))
        ]
    return table.reset_index(drop=True)


def _draw_feature_track(
    figure: go.Figure,
    groups: Mapping[str, pd.DataFrame],
    *,
    chrom: str,
    start: int,
    end: int,
    colors: Sequence[str],
    row: int,
) -> None:
    group_names = list(groups)
    for group_index, group_name in enumerate(group_names):
        table = groups[group_name]
        overlap = (
            (table["chrom"] == chrom)
            & (table["end"] > int(start))
            & (table["start"] < int(end))
        )
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        for _, interval in table.loc[overlap].iterrows():
            x_values.extend([float(interval["start"]), float(interval["end"]), None])
            y_values.extend([float(group_index), float(group_index), None])
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line={"color": colors[group_index], "width": 3.0},
                showlegend=False,
                name=group_name,
                hoverinfo="skip",
                connectgaps=False,
            ),
            row=row,
            col=1,
        )
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=group_names,
        autorange="reversed",
        showgrid=False,
        zeroline=False,
        title="Features",
        row=row,
        col=1,
    )


def _resolve_loop_groups(
    view: SingleCellView,
    adata: ad.AnnData,
    loops: Any,
) -> dict[str, pd.DataFrame] | None:
    if loops is None:
        auto_groups = _resolve_automatic_loop_groups(view, adata, selector="auto")
        return auto_groups

    source_groups: dict[str, Any]
    if isinstance(loops, Mapping):
        if _mapping_looks_like_table(loops):
            source_groups = {"Loops": pd.DataFrame(loops)}
        else:
            source_groups = {str(key): value for key, value in loops.items()}
    elif isinstance(loops, pd.DataFrame):
        source_groups = {"Loops": loops}
    elif isinstance(loops, (str, Path)):
        selector = str(loops).strip().lower()
        if selector in {
            "co_accessibility",
            "co-accessibility",
            "coaccessibility",
            "peak2gene",
            "peak2gene_links",
            "peak2gene-linkage",
            "both",
        }:
            auto_groups = _resolve_automatic_loop_groups(
                view,
                adata,
                selector=selector,
            )
            if auto_groups is None:
                raise ValueError(
                    f"No stored links are available for loops={loops!r}"
                )
            return auto_groups
        source_groups = {"Loops": loops}
    else:
        source_groups = {"Loops": _loop_sequence_frame(list(loops))}

    result: dict[str, pd.DataFrame] = {}
    for name, source in source_groups.items():
        result[name] = _normalize_loop_table(source)
    return result


def _resolve_automatic_loop_groups(
    view: SingleCellView,
    adata: ad.AnnData,
    *,
    selector: str,
) -> dict[str, pd.DataFrame] | None:
    from ..footprinting.integrative import (
        get_co_accessibility,
        get_peak2gene_links,
    )

    def available(key: str) -> bool:
        if key in getattr(adata, "uns", {}):
            return True
        data = getattr(view, "data", None)
        return isinstance(data, ad.AnnData) and key in data.uns

    want_coaccessibility = selector in {
        "auto",
        "co_accessibility",
        "co-accessibility",
        "coaccessibility",
        "both",
    }
    want_peak2gene = selector in {
        "peak2gene",
        "peak2gene_links",
        "peak2gene-linkage",
        "both",
    }
    if selector == "auto":
        want_peak2gene = not available("co_accessibility")

    groups: dict[str, pd.DataFrame] = {}
    if want_coaccessibility and available("co_accessibility"):
        coaccessibility = get_co_accessibility(adata, return_loops=True)
        groups["CoAccessibility"] = _normalize_loop_table(coaccessibility)
    if want_peak2gene and available("peak2gene_links"):
        peak2gene = get_peak2gene_links(adata, return_loops=True)
        groups["Peak2GeneLinks"] = _normalize_loop_table(peak2gene)
    return groups or None


def _first_uns_value(
    view: SingleCellView,
    adata: ad.AnnData,
    keys: Sequence[str],
) -> Any:
    sources: list[Any] = []
    sources.append(getattr(adata, "uns", {}))
    if not isinstance(view.data, ad.AnnData):
        sources.append(getattr(view.data, "uns", {}))
    for uns in sources:
        if not isinstance(uns, Mapping):
            continue
        for key in keys:
            value = uns.get(key)
            if value is not None:
                return value
    return None


def _loop_sequence_frame(rows: Sequence[Any]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for item in rows:
        if isinstance(item, Mapping):
            records.append(dict(item))
            continue
        values = list(item)
        if len(values) == 3:
            records.append(
                {"chrom": values[0], "start": values[1], "end": values[2]}
            )
        elif len(values) >= 5:
            records.append(
                {
                    "chrom": values[0],
                    "start1": values[1],
                    "end1": values[2],
                    "start2": values[3],
                    "end2": values[4],
                }
            )
        else:
            raise ValueError(
                "Loop tuples must contain (chrom, start, end) or "
                "(chrom, start1, end1, start2, end2)"
            )
    return pd.DataFrame(records)


def _normalize_loop_table(source: Any) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        table = _read_bed_like(Path(source))
    elif isinstance(source, pd.DataFrame):
        table = source.copy()
    else:
        table = pd.DataFrame(source)
    if table.empty:
        return pd.DataFrame(columns=["chrom", "start", "end", "value"])
    rename_map = {}
    for candidate in ("chr", "seqnames", "chromosome"):
        if "chrom" not in table.columns and candidate in table.columns:
            rename_map[candidate] = "chrom"
    if rename_map:
        table = table.rename(columns=rename_map)
    if {"start1", "end1", "start2", "end2"}.issubset(table.columns):
        anchor1 = (
            pd.to_numeric(table["start1"], errors="raise")
            + pd.to_numeric(table["end1"], errors="raise")
        ) / 2.0
        anchor2 = (
            pd.to_numeric(table["start2"], errors="raise")
            + pd.to_numeric(table["end2"], errors="raise")
        ) / 2.0
    elif {"start", "end"}.issubset(table.columns):
        anchor1 = pd.to_numeric(table["start"], errors="raise")
        anchor2 = pd.to_numeric(table["end"], errors="raise")
    else:
        raise ValueError(
            "Loops require chrom/start/end or anchor interval columns"
        )
    if "chrom" not in table.columns:
        raise ValueError("Loops require a chromosome column")
    lower = np.minimum(anchor1, anchor2)
    upper = np.maximum(anchor1, anchor2)
    value = None
    for column in ("correlation", "value", "score"):
        if column in table.columns:
            value = pd.to_numeric(table[column], errors="coerce")
            break
    if value is None:
        value = pd.Series(np.ones(len(table)), index=table.index)
    result = pd.DataFrame(
        {
            "chrom": table["chrom"].astype(str),
            "start": lower.to_numpy(dtype=np.float64),
            "end": upper.to_numpy(dtype=np.float64),
            "value": value.fillna(1.0).to_numpy(dtype=np.float64),
        }
    )
    for column in ("peakName", "geneName", "FDR", "name"):
        if column in table:
            result[column] = table[column].to_numpy()
    return result.loc[result["end"] > result["start"]].reset_index(drop=True)


def _loop_value_range(
    groups: Mapping[str, pd.DataFrame] | None,
) -> tuple[float, float] | None:
    if not groups:
        return None
    arrays = [
        table["value"].to_numpy(dtype=float)
        for table in groups.values()
        if not table.empty
    ]
    if not arrays:
        return None
    values = np.concatenate(arrays)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.min(finite)), float(np.max(finite))


def _draw_loop_track(
    figure: go.Figure,
    groups: Mapping[str, pd.DataFrame],
    *,
    chrom: str,
    start: int,
    end: int,
    row: int,
    title: str = "Loops",
    value_min: float | None = None,
    value_max: float | None = None,
) -> None:
    filtered: list[pd.DataFrame] = []
    for table in groups.values():
        inside = (
            (table["chrom"] == chrom)
            & (table["start"] >= float(start))
            & (table["end"] <= float(end))
        )
        filtered.append(table.loc[inside].copy())
    nonempty = [table for table in filtered if not table.empty]
    if not nonempty:
        figure.update_yaxes(
            range=[-1.05, 0.05],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            title=title,
            row=row,
            col=1,
        )
        return

    if value_min is None or value_max is None:
        pooled_values = np.concatenate(
            [table["value"].to_numpy(dtype=float) for table in nonempty]
        )
        finite_values = pooled_values[np.isfinite(pooled_values)]
        value_min = float(np.min(finite_values)) if finite_values.size else 0.0
        value_max = float(np.max(finite_values)) if finite_values.size else 1.0
    max_width = max(
        float((table["end"] - table["start"]).max()) for table in nonempty
    )
    max_width = max(max_width, 1.0)
    colorscale = [
        (0.0, "#E6E7E8"),
        (1.0 / 3.0, "#3A97FF"),
        (2.0 / 3.0, "#8816A7"),
        (1.0, "#000000"),
    ]
    angles = np.linspace(np.pi, 2.0 * np.pi, 90)

    for group_name, table in zip(groups, filtered):
        for _, loop in table.iterrows():
            left = float(loop["start"])
            right = float(loop["end"])
            width = max(right - left, 1.0)
            height = width / max_width
            center = (left + right) / 2.0
            x_values = center + (width / 2.0) * np.cos(angles)
            y_values = height * np.sin(angles)
            y_values[0] = 0.0
            y_values[-1] = 0.0
            value = float(loop["value"])
            color = _sample_colorscale(
                colorscale,
                position=(
                    0.5
                    if value_max <= value_min
                    else (value - value_min) / (value_max - value_min)
                ),
            )
            hover_lines = [
                f"Loop: {chrom}:{left:.0f}-{right:.0f}",
                f"Value: {value:.4g}",
            ]
            for column, label in (
                ("geneName", "Gene"),
                ("peakName", "Peak"),
            ):
                if column in loop and pd.notna(loop[column]):
                    hover_lines.append(f"{label}: {loop[column]}")
            if "FDR" in loop and pd.notna(loop["FDR"]):
                hover_lines.append(f"FDR: {float(loop['FDR']):.3g}")
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines",
                    line={"color": color, "width": 1.5},
                    showlegend=False,
                    name=group_name,
                    hovertemplate="<br>".join(hover_lines) + "<extra></extra>",
                ),
                row=row,
                col=1,
            )
    figure.update_yaxes(
        range=[-1.05, 0.05],
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        title=title,
        row=row,
        col=1,
    )


def _sample_colorscale(
    colorscale: Sequence[Sequence[Any]],
    position: float,
) -> str:
    clipped = min(max(float(position), 0.0), 1.0)
    index = round(clipped * (len(colorscale) - 1))
    return str(colorscale[index][1])


def _resolve_gene_source(
    view: SingleCellView,
    adata: ad.AnnData,
    gene_annotation: Any,
) -> Any:
    if gene_annotation is not None:
        return gene_annotation
    info = view.genome_info() or {}
    for key in ("genes", "genes_bed", "gene_annotation", "gtf", "gff"):
        value = info.get(key)
        if value is not None:
            return value
    return _first_uns_value(
        view,
        adata,
        ("gene_annotation", "gtf", "genes"),
    )


def _gene_lookup_table(source: Any) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".gtf", ".gff", ".gff3"}:
            table = _read_gtf_records(path, features={"gene"})
            return _normalize_gene_table(table)
        return _normalize_gene_table(_read_bed_like(path))
    if isinstance(source, pd.DataFrame):
        table = source.copy()
    elif isinstance(source, Mapping):
        table = pd.DataFrame(source)
    else:
        table = pd.DataFrame(list(source))
    return _normalize_gene_table(table)


def _gene_rows_for_region(
    source: Any,
    *,
    chrom: str,
    start: int,
    end: int,
) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".gtf", ".gff", ".gff3"}:
            table = _read_gtf_records(
                path,
                chrom=chrom,
                start=start,
                end=end,
                features={"gene", "exon"},
            )
            return _filter_gene_region(
                _normalize_gene_table(table),
                chrom=chrom,
                start=start,
                end=end,
            )
        table = _read_bed_like(path)
    elif isinstance(source, pd.DataFrame):
        table = source.copy()
    elif isinstance(source, Mapping):
        table = pd.DataFrame(source)
    else:
        table = pd.DataFrame(list(source))
    return _filter_gene_region(
        _normalize_gene_table(table),
        chrom=chrom,
        start=start,
        end=end,
    )


def _normalize_gene_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame(
            columns=[
                "chrom",
                "start",
                "end",
                "name",
                "strand",
                "feature",
            ]
        )
    table = table.copy()
    rename_map = {}
    for candidate in ("chr", "seqnames", "chromosome"):
        if "chrom" not in table.columns and candidate in table.columns:
            rename_map[candidate] = "chrom"
    if rename_map:
        table = table.rename(columns=rename_map)
    required = {"chrom", "start", "end"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"Gene annotation is missing required columns: {sorted(missing)}"
        )
    name_column = next(
        (
            column
            for column in ("name", "gene_name", "symbol")
            if column in table.columns
        ),
        None,
    )
    if name_column is None:
        table["name"] = table.index.astype(str)
    else:
        table["name"] = table[name_column].fillna("").astype(str)
        fallback = table.index.astype(str)
        table.loc[table["name"].str.len() == 0, "name"] = fallback[
            table["name"].str.len() == 0
        ]
    table["chrom"] = table["chrom"].astype(str)
    table["start"] = pd.to_numeric(
        table["start"], errors="raise"
    ).astype(np.int64)
    table["end"] = pd.to_numeric(
        table["end"], errors="raise"
    ).astype(np.int64)
    if "strand" in table.columns:
        table["strand"] = table["strand"].fillna(".").astype(str)
    else:
        table["strand"] = "."
    if "feature" in table.columns:
        table["feature"] = (
            table["feature"].fillna("gene").astype(str).str.lower()
        )
    else:
        table["feature"] = "gene"
    if "tss" in table.columns:
        table["tss"] = pd.to_numeric(table["tss"], errors="coerce")
    return table.reset_index(drop=True)


def _filter_gene_region(
    table: pd.DataFrame,
    *,
    chrom: str,
    start: int,
    end: int,
) -> pd.DataFrame:
    overlap = (
        (table["chrom"] == chrom)
        & (table["end"] > int(start))
        & (table["start"] < int(end))
    )
    return table.loc[overlap].copy().reset_index(drop=True)


def _resolve_regions_from_gene_table(
    table: pd.DataFrame,
    symbols: Sequence[str],
    *,
    upstream: int,
    downstream: int,
) -> list[tuple[str, tuple[str, int, int]]]:
    candidates = table
    if (table["feature"] == "gene").any():
        candidates = table.loc[table["feature"] == "gene"].copy()
    targets: list[tuple[str, tuple[str, int, int]]] = []
    for symbol in symbols:
        mask = candidates["name"].astype(str).str.casefold() == symbol.casefold()
        matches = candidates.loc[mask]
        if matches.empty:
            raise KeyError(f"Gene symbol {symbol!r} was not found in gene annotation")
        spans = (
            matches["end"].astype(np.int64)
            - matches["start"].astype(np.int64)
        ).to_numpy()
        chosen = matches.iloc[int(np.argmax(spans))]
        if "tss" in matches.columns and np.isfinite(chosen["tss"]):
            tss = int(chosen["tss"])
        elif str(chosen["strand"]) == "-":
            tss = int(chosen["end"]) - 1
        else:
            tss = int(chosen["start"])
        region_start = max(0, tss - int(upstream))
        region_end = tss + int(downstream)
        if region_end <= region_start:
            raise ValueError(
                f"Gene symbol {symbol!r} produced an empty plotting region"
            )
        targets.append(
            (
                symbol,
                (str(chosen["chrom"]), region_start, region_end),
            )
        )
    return targets


def _read_gtf_records(
    path: Path,
    *,
    chrom: str | None = None,
    start: int | None = None,
    end: int | None = None,
    features: set[str] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    wanted_features = (
        {feature.lower() for feature in features}
        if features is not None
        else None
    )
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            feature = fields[2].lower()
            if wanted_features is not None and feature not in wanted_features:
                continue
            if chrom is not None and fields[0] != chrom:
                continue
            row_start = int(fields[3]) - 1
            row_end = int(fields[4])
            if start is not None and row_end <= int(start):
                continue
            if end is not None and row_start >= int(end):
                continue
            attributes = fields[8]
            gene_name = re.search(r'gene_name\s+"([^"]+)"', attributes)
            gene_id = re.search(r'gene_id\s+"([^"]+)"', attributes)
            name = (
                gene_name.group(1)
                if gene_name
                else gene_id.group(1)
                if gene_id
                else f"gene_{len(rows) + 1}"
            )
            rows.append(
                {
                    "chrom": fields[0],
                    "start": row_start,
                    "end": row_end,
                    "name": name,
                    "gene_name": name,
                    "strand": fields[6],
                    "feature": feature,
                }
            )
    return pd.DataFrame(rows)


def _read_bed_like(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    text = path.read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return pd.DataFrame()
    first_tokens = re.split(r"\s+", lines[0])
    has_header = (
        first_tokens[0].lower()
        in {"chrom", "chr", "seqnames", "chromosome"}
        and (len(first_tokens) < 2 or not first_tokens[1].isdigit())
    )
    standard = [
        "chrom",
        "start",
        "end",
        "name",
        "score",
        "strand",
    ]
    if has_header:
        return pd.read_csv(io.StringIO(text), sep=r"\s+", engine="python")
    width = len(first_tokens)
    names = standard[:width]
    if width > len(names):
        names.extend(f"column_{index}" for index in range(len(names), width))
    return pd.read_csv(
        io.StringIO(text),
        sep=r"\s+",
        engine="python",
        header=None,
        names=names,
    )


def _draw_browser_gene_track(
    figure: go.Figure,
    genes: pd.DataFrame,
    *,
    row: int,
) -> None:
    x_ref, y_ref = subplot_axis_refs(figure, row, 1)
    if genes.empty:
        figure.layout[layout_axis_key(y_ref)].update(
            range=[-0.5, 0.5],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            title="Genes",
        )
        return

    clipped = genes.copy()
    clipped["start"] = clipped["start"].astype(np.int64)
    clipped["end"] = clipped["end"].astype(np.int64)
    order = (
        clipped.groupby("name", sort=False)
        .agg({"start": "min", "end": "max"})
        .reset_index()
        .sort_values(["start", "end", "name"], kind="mergesort")
    )
    cluster_ends: list[int] = []
    cluster_names: list[list[str]] = []
    row_assignments: dict[str, int] = {}
    for _, gene in order.iterrows():
        gene_name = str(gene["name"])
        assigned = None
        for cluster_index, cluster_end in enumerate(cluster_ends):
            if int(gene["start"]) > int(cluster_end):
                assigned = cluster_index
                cluster_ends[cluster_index] = int(gene["end"])
                cluster_names[cluster_index].append(gene_name)
                break
        if assigned is None:
            assigned = len(cluster_ends)
            cluster_ends.append(int(gene["end"]))
            cluster_names.append([gene_name])
        row_assignments[gene_name] = assigned

    for gene_name in order["name"].astype(str):
        gene_rows = clipped.loc[clipped["name"].astype(str) == gene_name]
        gene_level = gene_rows.loc[gene_rows["feature"] == "gene"]
        body = gene_level.iloc[0] if not gene_level.empty else gene_rows.iloc[0]
        span_start = int(gene_rows["start"].min())
        span_end = int(gene_rows["end"].max())
        row_index = row_assignments[gene_name]
        strand = str(body.get("strand", "."))
        color = (
            _PLUS_COLOR
            if strand == "+"
            else _MINUS_COLOR
            if strand == "-"
            else _OTHER_STRAND_COLOR
        )
        figure.add_shape(
            type="line",
            x0=span_start,
            x1=span_end,
            y0=row_index,
            y1=row_index,
            xref=x_ref,
            yref=y_ref,
            line={"color": color, "width": 1.6},
        )
        exons = gene_rows.loc[
            gene_rows["feature"].astype(str).str.contains("exon", na=False)
        ]
        for _, exon in exons.iterrows():
            figure.add_shape(
                type="rect",
                x0=int(exon["start"]),
                x1=int(exon["end"]),
                y0=row_index - 0.22,
                y1=row_index + 0.22,
                xref=x_ref,
                yref=y_ref,
                fillcolor=color,
                line={"color": color, "width": 0.6},
            )
        figure.add_annotation(
            x=(span_start + span_end) / 2.0,
            y=row_index + 0.25,
            xref=x_ref,
            yref=y_ref,
            text=gene_name,
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font={"size": 9, "color": color},
            bgcolor="rgba(255,255,255,0)",
        )
        if strand in {"+", "-"}:
            arrow_x = span_end if strand == "+" else span_start
            figure.add_trace(
                go.Scatter(
                    x=[arrow_x],
                    y=[row_index],
                    mode="markers",
                    marker={
                        "size": 8,
                        "color": color,
                        "symbol": (
                            "triangle-right"
                            if strand == "+"
                            else "triangle-left"
                        ),
                    },
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )

    figure.layout[layout_axis_key(y_ref)].update(
        type="linear",
        showticklabels=False,
        ticks="",
        range=[len(cluster_names) - 0.35, -0.65],
        showgrid=False,
        zeroline=False,
        title="Genes",
    )


def _draw_feature_matrix_panel(
    figure: go.Figure,
    adata: ad.AnnData,
    *,
    use_matrix: str,
    feature: str,
    groups: _GroupSelection,
    group_colors: Sequence[str],
    row: int,
    log2_norm: bool,
    base_size: int,
) -> None:
    matrix, available, resolved_key = resolve_cell_feature_matrix(
        adata, use_matrix
    )
    require_shape(
        matrix,
        n_cells=adata.n_obs,
        n_features=len(available),
        label=f"Feature matrix {use_matrix!r}",
    )
    lookup: dict[str, int] = {}
    for index, name in enumerate(available):
        lookup.setdefault(str(name), index)
    column_index = lookup.get(feature)
    if column_index is None:
        lowered = {name.casefold(): index for name, index in lookup.items()}
        column_index = lowered.get(feature.casefold())
    if column_index is None:
        raise KeyError(
            f"Feature {feature!r} was not found in matrix {resolved_key!r}"
        )
    if sparse.issparse(matrix):
        values = np.asarray(
            matrix[:, column_index].toarray(), dtype=np.float64
        ).ravel()
    else:
        values = np.asarray(matrix[:, column_index], dtype=np.float64).ravel()
    if log2_norm:
        finite = values[np.isfinite(values)]
        if finite.size and np.any(finite < 0):
            raise ValueError(
                f"log2_norm requires non-negative values in {resolved_key!r}"
            )
        transformed = np.full_like(values, np.nan)
        mask = np.isfinite(values)
        transformed[mask] = np.log2(values[mask] + 1.0)
        values = transformed

    for group_index, (group_name, cells) in enumerate(
        zip(groups.names, groups.cells)
    ):
        group_values = values[np.asarray(cells, dtype=int)]
        color = group_colors[group_index]
        figure.add_trace(
            go.Violin(
                x=[group_name] * len(group_values),
                y=group_values,
                name=group_name,
                line={"color": color, "width": 1.0},
                fillcolor=_rgba(color, 0.45),
                opacity=0.8,
                box_visible=True,
                meanline_visible=True,
                points=False,
                showlegend=False,
                hovertemplate=(
                    f"{group_name}<br>{feature}: %{{y:.4g}}<extra></extra>"
                ),
            ),
            row=row,
            col=2,
        )
    prefix = "Log2" if log2_norm else "Raw"
    figure.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=groups.names,
        showticklabels=False,
        title=None,
        row=row,
        col=2,
    )
    figure.update_yaxes(
        title=f"{prefix} {resolved_key} : {feature}",
        title_font={"size": max(7, base_size - 1)},
        showgrid=False,
        zeroline=False,
        row=row,
        col=2,
    )


def _add_group_lane_label(
    figure: go.Figure,
    *,
    row: int,
    col: int,
    text: str,
    font_size: int,
) -> None:
    x_ref, y_ref = subplot_axis_refs(figure, row, col)
    figure.add_annotation(
        x=1.006,
        y=0.5,
        xref=f"{x_ref} domain",
        yref=f"{y_ref} domain",
        text=text,
        showarrow=False,
        xanchor="left",
        yanchor="middle",
        font={"size": font_size, "color": "#111827"},
        bgcolor="rgba(255,255,255,0)",
    )


def _normalize_regions(regions: Any) -> pd.DataFrame | None:
    if regions is None:
        return None
    if isinstance(regions, pd.DataFrame):
        table = _normalize_interval_table(regions)
    elif isinstance(regions, Mapping):
        table = _normalize_interval_table(pd.DataFrame(regions))
    elif isinstance(regions, (str, Path)):
        if isinstance(regions, str) and ":" in regions:
            chrom_value, start_value, end_value = _parse_region(regions)
            table = pd.DataFrame(
                [
                    {
                        "chrom": chrom_value,
                        "start": start_value,
                        "end": end_value,
                    }
                ]
            )
        else:
            table = _normalize_interval_table(regions)
    elif isinstance(regions, Sequence) and regions and all(
        isinstance(item, str) for item in regions
    ):
        rows = []
        for item in regions:
            chrom_value, start_value, end_value = _parse_region(item)
            rows.append(
                {
                    "chrom": chrom_value,
                    "start": start_value,
                    "end": end_value,
                }
            )
        table = pd.DataFrame(rows)
    else:
        table = _normalize_interval_table(regions)
    return table


def _add_highlights(
    figure: go.Figure,
    highlights: pd.DataFrame,
    *,
    row: int,
    col: int,
    fill: str,
) -> None:
    for _, region in highlights.iterrows():
        figure.add_vrect(
            x0=float(region["start"]),
            x1=float(region["end"]),
            row=row,
            col=col,
            fillcolor=fill,
            opacity=0.2,
            layer="below",
            line_width=0,
        )


def _resolve_group_colors(
    pal: Any,
    names: Sequence[str],
) -> list[str]:
    count = max(len(names), 1)
    if pal is None:
        return get_discrete_colors("stallion", n=count)
    if isinstance(pal, str):
        return get_discrete_colors(pal, n=count)
    colors = [str(color) for color in pal]
    if not colors:
        return get_discrete_colors("stallion", n=count)
    return [colors[index % len(colors)] for index in range(count)]


def _mapping_looks_like_table(mapping: Mapping[Any, Any]) -> bool:
    keys = {str(key) for key in mapping}
    table_markers = {
        "chrom",
        "chr",
        "seqnames",
        "start",
        "end",
        "start1",
        "start2",
    }
    return bool(keys & table_markers)


def _rgba(color: str, alpha: float) -> str:
    red, green, blue, _ = to_rgba(color)
    return (
        f"rgba({round(red * 255)},{round(green * 255)},"
        f"{round(blue * 255)},{float(alpha):.3f})"
    )


__all__ = ["plot_browser_track"]
