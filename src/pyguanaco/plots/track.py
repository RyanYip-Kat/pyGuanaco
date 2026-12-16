"""Static and optional interactive genome-track visualizations."""

from __future__ import annotations

import importlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import sparse

from .._plotly_compat import (
    layout_axis_key as _layout_axis_key,
)
from .._plotly_compat import (
    subplot_axis_refs,
)
from ..data import CellSelection, SingleCellView
from ..palettes import to_plotly_colorscale
from ._common import color_range, ensure_view
from ._perceptual import standardize_by_gene, standardize_by_group
from .style import apply_plotly_theme


@dataclass
class IgvComponentWrapper:
    """DashBio IGV component plus the configuration used to build it."""

    component: Any
    tracks: list[Any]
    locus: str
    genome: str | None = None


def parse_locus(
    locus: str | tuple[str, int, int] | list[Any],
) -> tuple[str, int, int]:
    """Parse a locus into a zero-based half-open ``(chrom, start, end)`` tuple."""
    if isinstance(locus, (tuple, list)):
        if len(locus) != 3:
            raise ValueError("locus tuple must contain (chrom, start, end)")
        chrom, start, end = locus
    elif isinstance(locus, str):
        match = re.match(
            r"^\s*([^:\s]+)\s*:\s*([\d,]+)\s*-\s*([\d,]+)\s*$",
            locus,
        )
        if match is None:
            raise ValueError(
                "locus string must use 'chrom:start-end', for example 'chr1:100-700'"
            )
        chrom = match.group(1)
        start = match.group(2).replace(",", "")
        end = match.group(3).replace(",", "")
    else:
        raise TypeError("locus must be a 'chrom:start-end' string or a 3-tuple")

    try:
        chrom_text = str(chrom).strip()
        start_int = int(start)
        end_int = int(end)
    except (TypeError, ValueError) as error:
        raise ValueError("locus coordinates must be integers") from error
    if not chrom_text:
        raise ValueError("locus chromosome must be non-empty")
    if start_int < 0 or end_int <= start_int:
        raise ValueError(
            f"locus must satisfy 0 <= start < end, got {chrom_text}:{start_int}-{end_int}"
        )
    return chrom_text, start_int, end_int


def plot_track(
    view: SingleCellView | Any,
    locus: str | tuple[str, int, int],
    *,
    mode: Literal["static", "interactive"] = "static",
    groupby: str | None = None,
    group_order: list[Any] | None = None,
    selection: CellSelection | None = None,
    scale_by: Literal["peak", "group", "none"] = "peak",
    color_clip: float | None = 2.5,
    cmap: str = "pyguanaco_zscore",
    **kwargs,
) -> go.Figure | IgvComponentWrapper:
    """Render a genomic locus as a static heatmap or an optional IGV wrapper."""
    if mode not in {"static", "interactive"}:
        raise ValueError(f"Unknown track mode: {mode!r}")
    chrom, start, end = parse_locus(locus)
    cell_view = ensure_view(view)
    if mode == "interactive":
        return _interactive_track(
            cell_view,
            chrom=chrom,
            start=start,
            end=end,
            kwargs=kwargs,
        )
    return _static_track(
        cell_view,
        chrom=chrom,
        start=start,
        end=end,
        groupby=groupby,
        group_order=group_order,
        selection=selection,
        scale_by=scale_by,
        color_clip=color_clip,
        cmap=cmap,
        kwargs=kwargs,
    )


def plot_browser_track(
    view: SingleCellView | Any,
    region: str | tuple[str, int, int] | None = None,
    chrom: str | None = None,
    start: int | None = None,
    end: int | None = None,
    *,
    group_by: str = "Clusters",
    upstream: int = 0,
    downstream: int = 0,
    gene_symbol: str | list[str] | None = None,
    loops: Any = None,
    pal: Any = None,
    base_size: int = 8,
    title: str = "",
    **kwargs: Any,
) -> go.Figure:
    """Compatibility wrapper around :func:`plot_track` for browser-style tracks."""
    del gene_symbol, loops, pal, base_size
    if region is not None:
        chrom_value, start_value, end_value = parse_locus(region)
    else:
        if chrom is None or start is None or end is None:
            raise ValueError(
                "Specify region or chrom/start/end for plot_browser_track"
            )
        chrom_value, start_value, end_value = str(chrom), int(start), int(end)
        if start_value < 0 or end_value <= start_value:
            raise ValueError("chrom/start/end must satisfy 0 <= start < end")
    if upstream < 0 or downstream < 0:
        raise ValueError("upstream and downstream must be non-negative")
    locus = (
        chrom_value,
        max(0, int(start_value) - int(upstream)),
        int(end_value) + int(downstream),
    )
    return plot_track(
        view,
        locus,
        groupby=group_by,
        title=title or f"ATAC accessibility at {chrom_value}:{locus[1]}-{locus[2]}",
        **kwargs,
    )


def _static_track(
    view: SingleCellView,
    *,
    chrom: str,
    start: int,
    end: int,
    groupby: str | None,
    group_order: list[Any] | None,
    selection: CellSelection | None,
    scale_by: str,
    color_clip: float | None,
    cmap: str,
    kwargs: dict[str, Any],
) -> go.Figure:
    if scale_by not in {"peak", "group", "none"}:
        raise ValueError(f"Unknown scale_by value for track: {scale_by!r}")
    peak_matrix = view.peak_matrix()
    peak_coordinates = view.peak_coordinates()
    if peak_matrix is None:
        raise ValueError("This view does not expose a peak matrix for genome tracks")
    if peak_coordinates is None:
        raise ValueError("This view does not expose peak coordinates for genome tracks")

    n_peaks = len(peak_coordinates)
    if peak_matrix.shape == (n_peaks, view.n_obs):
        feature_matrix = peak_matrix
    elif peak_matrix.shape == (view.n_obs, n_peaks):
        feature_matrix = peak_matrix.T
    else:
        raise ValueError(
            f"Peak matrix shape {peak_matrix.shape} is incompatible with "
            f"{n_peaks} peaks and {view.n_obs} cells"
        )

    overlap = (
        (peak_coordinates["chrom"] == chrom)
        & (peak_coordinates["end"] > start)
        & (peak_coordinates["start"] < end)
    )
    positions = np.flatnonzero(overlap.to_numpy())
    if positions.size == 0:
        raise ValueError(
            f"No peaks overlap locus {chrom}:{start}-{end}"
        )
    positions = positions[np.argsort(peak_coordinates.iloc[positions]["start"].to_numpy())]
    selected_coordinates = peak_coordinates.iloc[positions].copy()

    selection_mask = (
        selection.mask_for(view)
        if selection is not None
        else np.ones(view.n_obs, dtype=bool)
    )
    if groupby is None:
        group_values = np.full(view.n_obs, "All cells", dtype=object)
        levels = ["All cells"]
    else:
        if groupby not in view.obs:
            raise KeyError(f"groupby column {groupby!r} not found in obs")
        raw_groups = view.obs[groupby]
        if raw_groups.iloc[np.flatnonzero(selection_mask)].isna().any():
            raise ValueError(
                f"obs[{groupby!r}] contains missing values among selected cells"
            )
        group_values = raw_groups.to_numpy()
        all_levels = _ordered_levels(raw_groups)
        if group_order is None:
            observed = set(group_values[selection_mask].tolist())
            levels = [level for level in all_levels if level in observed]
        else:
            levels = list(group_order)
            if not levels:
                raise ValueError("group_order must contain at least one group")
            if len(set(levels)) != len(levels):
                raise ValueError("group_order contains duplicate labels")
            unknown = [level for level in levels if level not in set(all_levels)]
            if unknown:
                raise ValueError(f"Unknown group labels in group_order: {unknown}")
            selection_mask = selection_mask & np.isin(group_values, levels)

    if not np.any(selection_mask):
        raise ValueError("No cells remain after applying the selection")

    selected_peaks = feature_matrix[positions, :]
    means = _peak_group_means(
        selected_peaks,
        group_values=group_values,
        selection_mask=selection_mask,
        levels=levels,
    )
    means = pd.DataFrame(
        means,
        index=pd.Index(levels, name=groupby or "group"),
        columns=pd.Index(selected_coordinates.index, name="peak"),
    )

    effective_scale = scale_by
    if len(levels) == 1 and scale_by == "peak":
        effective_scale = "none"
    if effective_scale == "peak":
        color_values = standardize_by_gene(means, clip=color_clip)
        cmin, cmax = color_range(color_values, scale_by="gene", color_clip=color_clip)
        colorbar_title = "z-score"
    elif effective_scale == "group":
        color_values = standardize_by_group(means, clip=color_clip)
        cmin, cmax = color_range(color_values, scale_by="group", color_clip=color_clip)
        colorbar_title = "z-score"
    else:
        color_values = means.copy()
        cmin, cmax = color_range(color_values, scale_by="none", color_clip=None)
        colorbar_title = "平均可及性"

    midpoints = (
        (selected_coordinates["start"] + selected_coordinates["end"]).to_numpy(dtype=float)
        / 2.0
    )
    peak_descriptions = [
        f"{peak_name} ({chrom}:{row.start}-{row.end})"
        for peak_name, row in selected_coordinates.iterrows()
    ]
    hovertext = [
        [
            f"分组: {level}<br>"
            f"峰: {peak_descriptions[peak_index]}<br>"
            f"平均可及性: {means.iat[group_index, peak_index]:.4g}<br>"
            f"颜色映射值: {color_values.iat[group_index, peak_index]:.4g}"
            for peak_index in range(len(peak_descriptions))
        ]
        for group_index, level in enumerate(levels)
    ]
    heatmap = go.Heatmap(
        x=midpoints,
        y=levels,
        z=color_values.to_numpy(),
        colorscale=to_plotly_colorscale(cmap),
        zmin=cmin,
        zmax=cmax,
        colorbar={"title": colorbar_title},
        hovertext=hovertext,
        hovertemplate=f"<b>{chrom}:{start}-{end}</b><br>%{{hovertext}}<extra></extra>",
        xgap=1,
        ygap=1,
    )

    info = view.genome_info() or {}
    genes = _load_gene_annotations(
        _first_present(info, ("genes", "genes_bed", "gtf", "gff")),
        chrom=chrom,
        start=start,
        end=end,
    )
    motifs = _load_motif_annotations(
        info.get("motifs"),
        chrom=chrom,
        start=start,
        end=end,
    )
    has_genes = genes is not None and not genes.empty
    has_motifs = motifs is not None and not motifs.empty

    row_count = 1 + int(has_motifs) + int(has_genes)
    if row_count == 1:
        figure = go.Figure(data=[heatmap])
    else:
        heights = [0.68]
        if has_motifs:
            heights.append(0.12)
        if has_genes:
            heights.append(0.20)
        figure = make_subplots(
            rows=row_count,
            cols=1,
            shared_xaxes=True,
            row_heights=heights,
            vertical_spacing=0.05,
        )
        figure.add_trace(heatmap, row=1, col=1)

    for key in list(figure.layout.to_plotly_json()):
        if re.fullmatch(r"xaxis\d*", key):
            figure.layout[key].update(range=[float(start), float(end)], type="linear")
    if row_count == 1:
        main_y_ref = "y"
    else:
        main_y_ref = _subplot_axis_ref(figure, 1, 1, "y")
    figure.layout[_layout_axis_key(main_y_ref)].update(
        type="category",
        categoryorder="array",
        categoryarray=levels,
        autorange="reversed",
        title=groupby or "Group",
    )
    bottom_row = row_count
    if bottom_row == 1:
        bottom_x_ref = "x"
    else:
        bottom_x_ref = _subplot_axis_ref(figure, bottom_row, 1, "x")
    _set_axis_title(
        figure,
        bottom_x_ref,
        "Genomic coordinate (bp)",
    )

    current_row = 2
    if has_motifs:
        motif_x = ((motifs["start"] + motifs["end"]) / 2.0).to_numpy(dtype=float)
        motif_names = motifs["name"].tolist()
        motif_text = [
            f"{name} ({chrom}:{row.start}-{row.end})"
            for name, row in motifs.iterrows()
        ]
        figure.add_trace(
            go.Scatter(
                x=motif_x,
                y=np.zeros(len(motifs), dtype=float),
                mode="markers+text",
                text=motif_names,
                textposition="top center",
                marker={"symbol": "diamond", "size": 8, "color": "#111827"},
                hovertext=motif_text,
                hovertemplate="Motif: %{hovertext}<extra></extra>",
                showlegend=False,
            ),
            row=current_row,
            col=1,
        )
        figure.update_yaxes(
            visible=False,
            range=[-1.0, 1.0],
            row=current_row,
            col=1,
        )
        current_row += 1

    if has_genes:
        x_ref, y_ref = subplot_axis_refs(figure, current_row, 1)
        _draw_gene_track(figure, genes, x_ref=x_ref, y_ref=y_ref)

    default_height = 440 if row_count == 1 else 470 + 60 * (row_count - 1)
    figure.update_layout(
        template="plotly_white",
        width=760,
        height=default_height,
        margin={"l": 85, "r": 30, "t": 50, "b": 65},
    )
    apply_plotly_theme(figure, base_size=10)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _peak_group_means(
    peak_matrix: Any,
    *,
    group_values: np.ndarray,
    selection_mask: np.ndarray,
    levels: list[Any],
) -> np.ndarray:
    rows: list[np.ndarray] = []
    if sparse.issparse(peak_matrix):
        matrix = peak_matrix.tocsc()
        if matrix.data.size and not np.isfinite(matrix.data).all():
            raise ValueError("Peak accessibility values must be finite")
        n_peaks = matrix.shape[0]
        for level in levels:
            mask = selection_mask & (group_values == level)
            count = int(mask.sum())
            if count == 0:
                rows.append(np.full(n_peaks, np.nan))
                continue
            block = matrix[:, mask]
            sums = np.asarray(block.sum(axis=1)).ravel().astype(float)
            rows.append(sums / count)
    else:
        matrix = np.asarray(peak_matrix, dtype=float)
        if matrix.size and not np.isfinite(matrix).all():
            raise ValueError("Peak accessibility values must be finite")
        n_peaks = matrix.shape[0]
        for level in levels:
            mask = selection_mask & (group_values == level)
            count = int(mask.sum())
            if count == 0:
                rows.append(np.full(n_peaks, np.nan))
                continue
            rows.append(matrix[:, mask].mean(axis=1))
    return np.vstack(rows)


def _interactive_track(
    view: SingleCellView,
    *,
    chrom: str,
    start: int,
    end: int,
    kwargs: dict[str, Any],
) -> IgvComponentWrapper:
    try:
        dash_bio = importlib.import_module("dash_bio")
    except ImportError as error:
        raise ImportError(
            "Interactive genome tracks require dash-bio. "
            "Install it with: pip install 'pyguanaco[interactive]'"
        ) from error

    igv_class = getattr(dash_bio, "Igv", None)
    if igv_class is None:
        raise ImportError(
            "The installed dash_bio package does not expose Igv; "
            "install 'pyguanaco[interactive]'"
        )

    info = view.genome_info() or {}
    options = dict(kwargs)
    genome = options.pop("genome", info.get("genome"))
    if not genome:
        raise ValueError("Interactive tracks require genome info or genome=...")
    tracks = options.pop("tracks", info.get("tracks", []))
    if tracks is None:
        tracks = []
    locus_text = f"{chrom}:{start}-{end}"
    component = igv_class(
        genome=genome,
        locus=locus_text,
        tracks=list(tracks),
        **options,
    )
    return IgvComponentWrapper(
        component=component,
        tracks=list(tracks),
        locus=locus_text,
        genome=str(genome),
    )


def _ordered_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return list(series.cat.categories)
    return list(pd.unique(series.dropna()))


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _load_gene_annotations(
    source: Any,
    *,
    chrom: str,
    start: int,
    end: int,
) -> pd.DataFrame | None:
    if source is None:
        return None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in {".gtf", ".gff", ".gff3"}:
            table = _read_gtf(path, chrom=chrom, start=start, end=end)
        else:
            table = _read_bed_like(path)
    elif isinstance(source, pd.DataFrame):
        table = source.copy()
    else:
        table = pd.DataFrame(source)

    if table.empty:
        return table
    required = {"chrom", "start", "end"}
    if not required.issubset(table.columns):
        if "chr" in table.columns:
            table = table.rename(columns={"chr": "chrom"})
        else:
            raise ValueError(
                f"Gene annotations must include columns {sorted(required)}"
            )
    table = table[["chrom", "start", "end"] + [
        column
        for column in ("name", "gene_name", "strand", "feature", "gene_id")
        if column in table.columns
    ]].copy()
    table["chrom"] = table["chrom"].astype(str)
    table["start"] = pd.to_numeric(table["start"], errors="raise").astype(np.int64)
    table["end"] = pd.to_numeric(table["end"], errors="raise").astype(np.int64)
    if "name" not in table.columns and "gene_name" in table.columns:
        table["name"] = table["gene_name"]
    if "name" not in table.columns:
        index = table.index.astype(str)
        table["name"] = [
            value if value else f"gene_{position}" for position, value in enumerate(index)
        ]
    else:
        fallback = table.index.astype(str)
        names = table["name"].to_numpy(dtype=object)
        table["name"] = [
            str(value)
            if value is not None and not pd.isna(value) and str(value)
            else str(fallback[position])
            for position, value in enumerate(names)
        ]
    if "strand" not in table.columns:
        table["strand"] = "."
    else:
        table["strand"] = table["strand"].fillna(".").astype(str)
    if "feature" not in table.columns:
        table["feature"] = "gene"
    else:
        table["feature"] = table["feature"].fillna("gene").astype(str).str.lower()

    overlap = (table["chrom"] == chrom) & (table["end"] > start) & (table["start"] < end)
    return table.loc[overlap].reset_index(drop=True)


def _load_motif_annotations(
    source: Any,
    *,
    chrom: str,
    start: int,
    end: int,
) -> pd.DataFrame | None:
    if source is None:
        return None
    if isinstance(source, pd.DataFrame):
        table = source.copy()
    else:
        table = _read_bed_like(source)
    if table.empty:
        return table
    if "chr" in table.columns and "chrom" not in table.columns:
        table = table.rename(columns={"chr": "chrom"})
    required = {"chrom", "start", "end"}
    if not required.issubset(table.columns):
        raise ValueError(
            f"Motif annotations must include columns {sorted(required)}"
        )
    table["chrom"] = table["chrom"].astype(str)
    table["start"] = pd.to_numeric(table["start"], errors="raise").astype(np.int64)
    table["end"] = pd.to_numeric(table["end"], errors="raise").astype(np.int64)
    if "name" not in table.columns:
        table["name"] = [f"motif_{index + 1}" for index in range(len(table))]
    else:
        table["name"] = table["name"].fillna("").astype(str)
        table.loc[table["name"] == "", "name"] = [
            f"motif_{index + 1}" for index in table.index[table["name"] == ""]
        ]
    overlap = (table["chrom"] == chrom) & (table["end"] > start) & (table["start"] < end)
    return table.loc[overlap, ["chrom", "start", "end", "name"]].reset_index(drop=True)


def _read_bed_like(source: Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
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
    has_header = first_tokens[0].lower() in {
        "chrom",
        "chr",
        "seqnames",
        "chromosome",
    } and (len(first_tokens) < 2 or not first_tokens[1].isdigit())
    standard = [
        "chrom",
        "start",
        "end",
        "name",
        "score",
        "strand",
        "thickStart",
        "thickEnd",
        "itemRgb",
        "blockCount",
        "blockSizes",
        "blockStarts",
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


def _read_gtf(path: Path, *, chrom: str, start: int, end: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[0] != chrom:
                continue
            feature = fields[2].lower()
            if feature not in {"gene", "exon"}:
                continue
            row_start = int(fields[3]) - 1
            row_end = int(fields[4])
            if row_end <= start or row_start >= end:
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
                    "chrom": chrom,
                    "start": row_start,
                    "end": row_end,
                    "name": name,
                    "strand": fields[6],
                    "feature": feature,
                }
            )
    return pd.DataFrame(rows)


def _draw_gene_track(
    figure: go.Figure,
    genes: pd.DataFrame,
    *,
    x_ref: str,
    y_ref: str,
) -> None:
    gene_names = list(pd.unique(genes["name"]))
    for index, name in enumerate(gene_names):
        gene_rows = genes.loc[genes["name"] == name]
        span_start = int(gene_rows["start"].min())
        span_end = int(gene_rows["end"].max())
        figure.add_shape(
            type="line",
            x0=span_start,
            x1=span_end,
            y0=index,
            y1=index,
            xref=x_ref,
            yref=y_ref,
            line={"color": "#374151", "width": 1.6},
        )
        exons = gene_rows.loc[gene_rows["feature"].str.contains("exon", na=False)]
        if exons.empty:
            exons = gene_rows.iloc[[0]]
        for _, exon in exons.iterrows():
            figure.add_shape(
                type="rect",
                x0=int(exon["start"]),
                x1=int(exon["end"]),
                y0=index - 0.22,
                y1=index + 0.22,
                xref=x_ref,
                yref=y_ref,
                fillcolor="#4B5563",
                line={"color": "#374151", "width": 1},
            )

        strands = gene_rows["strand"].astype(str).tolist()
        strand = strands[0] if strands else "."
        if strand in {"+", "-"}:
            arrow_x = span_end if strand == "+" else span_start
            figure.add_trace(
                go.Scatter(
                    x=[arrow_x],
                    y=[index],
                    mode="markers",
                    marker={
                        "size": 7,
                        "color": "#374151",
                        "symbol": "triangle-right" if strand == "+" else "triangle-left",
                    },
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=_row_from_y_ref(y_ref),
                col=1,
            )

    y_layout = figure.layout[_layout_axis_key(y_ref)]
    y_layout.update(
        type="linear",
        tickmode="array",
        tickvals=list(range(len(gene_names))),
        ticktext=[str(name) for name in gene_names],
        range=[len(gene_names) - 0.5, -0.5],
        showgrid=False,
        zeroline=False,
        title="Genes",
    )


def _subplot_axis_ref(figure: go.Figure, row: int, col: int, axis: str) -> str:
    x_ref, y_ref = subplot_axis_refs(figure, row, col)
    return x_ref if axis == "x" else y_ref


def _row_from_y_ref(y_ref: str) -> int:
    suffix = y_ref[1:]
    return int(suffix) if suffix else 1


def _set_axis_title(figure: go.Figure, axis_ref: str, title: str) -> None:
    figure.layout[_layout_axis_key(axis_ref)].update(title=title)
