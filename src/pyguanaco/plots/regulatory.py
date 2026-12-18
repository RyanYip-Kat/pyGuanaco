"""Regulatory-linkage heatmaps."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from ..footprinting._core import get_peak_matrix
from ..footprinting.integrative import get_peak2gene_links
from ..palettes import get_discrete_colors, to_plotly_colorscale
from ..utils.sparse import row_z_scores
from .style import apply_plotly_theme


def plot_peak2gene_group_heatmap(
    adata: ad.AnnData,
    *,
    group_by: str | None = "Clusters",
    cor_cutoff: float = 0.45,
    fdr_cutoff: float | None = 1e-4,
    var_cutoff_atac: float | None = 0.25,
    var_cutoff_rna: float | None = 0.25,
    k: int = 25,
    n_plot: int = 25_000,
    max_plot_rows: int | None = 1_000,
    label_genes: int = 3,
    limits_atac: Sequence[float] = (-2.0, 2.0),
    limits_rna: Sequence[float] = (-2.0, 2.0),
    pal_atac: str = "solarExtra",
    pal_rna: str = "blueYellow",
    pal_group: str | Mapping[str, str] | None = None,
    seed: int = 1,
    base_size: int = 8,
    return_matrices: bool = False,
    **kwargs: Any,
) -> go.Figure | dict[str, Any]:
    """Plot an ArchR-style peak-to-gene group heatmap.

    The figure mirrors ``plotPeak2GeneHeatmap``: linked peaks and genes are
    summarized across KNN metacells, depth-normalized, row-z-scored, ordered
    by KMeans and binary patterns, and displayed as side-by-side ATAC and RNA
    heatmaps with a top group annotation. ``label_genes`` adds a dedicated
    column showing the primary genes for each KMeans block. Unless
    ``return_matrices=True``, the displayed matrices, group assignments, and
    block-gene annotations are stored in
    ``adata.uns["peak2gene_group_heatmap"]``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if k < 1:
        raise ValueError("k must be positive")
    if n_plot < 1:
        raise ValueError("n_plot must be positive")
    if max_plot_rows is not None and max_plot_rows < 1:
        raise ValueError("max_plot_rows must be positive or None")
    if (
        isinstance(label_genes, bool)
        or not isinstance(label_genes, (int, np.integer))
        or int(label_genes) < 0
    ):
        raise ValueError("label_genes must be a non-negative integer")
    label_genes = int(label_genes)
    limits_atac_tuple = _resolve_limits(limits_atac, "limits_atac")
    limits_rna_tuple = _resolve_limits(limits_rna, "limits_rna")
    if group_by is not None and group_by not in adata.obs:
        raise KeyError(f"group_by column {group_by!r} not found in adata.obs")

    links = get_peak2gene_links(
        adata,
        cor_cutoff=cor_cutoff,
        fdr_cutoff=fdr_cutoff,
        var_cutoff_atac=var_cutoff_atac,
        var_cutoff_rna=var_cutoff_rna,
        return_loops=False,
    )
    required_links = {
        "peak_idx",
        "gene_idx_expression",
        "peakName",
        "geneName",
    }
    missing = required_links - set(links.columns)
    if missing:
        raise ValueError(
            "Peak-to-gene links are missing required columns: "
            f"{sorted(missing)}. Re-run add_peak2gene_links()."
        )
    if links.empty:
        raise ValueError("No peak-to-gene links passed the requested cutoffs")

    offsets, group_cells, groups = _peak2gene_group_spans(adata)
    n_groups = len(groups)
    params = adata.uns.get("peak2gene_links_params", {})
    if not isinstance(params, dict):
        params = {}
    scale_to = float(params.get("scale_to", 10_000.0))
    log2_norm = bool(params.get("log2_norm", True))
    layer = params.get("layer")
    use_matrix = str(params.get("use_matrix", "GeneIntegrationMatrix"))

    if adata.isbacked:
        backed_peak = adata.X[:] if layer is None else adata.layers[layer][:]
        peak_matrix = sparse.csr_matrix(
            backed_peak,
            dtype=np.float64,
        )
    else:
        peak_matrix = get_peak_matrix(adata, layer=layer).tocsr()
    if use_matrix not in adata.obsm:
        raise ValueError(
            f"Gene-expression matrix {use_matrix!r} is not available"
        )
    raw_gene = adata.obsm[use_matrix]
    if sparse.issparse(raw_gene):
        gene_matrix: sparse.spmatrix | np.ndarray = sparse.csr_matrix(
            raw_gene,
            dtype=np.float64,
        )
    else:
        gene_matrix = np.asarray(raw_gene, dtype=np.float64)
    if gene_matrix.shape[0] != adata.n_obs:
        raise ValueError(
            f"obsm[{use_matrix!r}] has {gene_matrix.shape[0]} rows, "
            f"expected {adata.n_obs}"
        )

    peak_indices = links["peak_idx"].to_numpy(dtype=np.int32)
    gene_indices = links["gene_idx_expression"].to_numpy(dtype=np.int32)
    unique_peaks, peak_inverse = np.unique(
        peak_indices,
        return_inverse=True,
    )
    unique_genes, gene_inverse = np.unique(
        gene_indices,
        return_inverse=True,
    )
    indicator = sparse.csr_matrix(
        (
            np.ones(group_cells.size, dtype=np.float64),
            (
                np.repeat(
                    np.arange(n_groups, dtype=np.int32),
                    np.diff(offsets),
                ),
                group_cells,
            ),
        ),
        shape=(n_groups, adata.n_obs),
    )
    atac_group = _normalized_feature_group_matrix(
        peak_matrix,
        indicator,
        unique_features=unique_peaks,
        scale_to=scale_to,
        log2_norm=log2_norm,
    )
    rna_group = _normalized_feature_group_matrix(
        gene_matrix,
        indicator,
        unique_features=unique_genes,
        scale_to=scale_to,
        log2_norm=log2_norm,
    )
    atac_values = row_z_scores(atac_group[peak_inverse])
    rna_values = row_z_scores(rna_group[gene_inverse])

    cell_group_labels = _metacell_majority_labels(
        adata,
        groups=groups,
        group_by=group_by,
    )
    n_clusters = min(int(k), len(links), int(n_plot))
    if n_clusters > 1 and atac_values.shape[0] <= 500:
        n_clusters = min(
            n_clusters,
            np.unique(atac_values, axis=0).shape[0],
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        initial_clusters = KMeans(
            n_clusters=n_clusters,
            random_state=int(seed),
            n_init=10,
        ).fit_predict(atac_values)
    present_clusters = np.unique(initial_clusters)
    if present_clusters.size < n_clusters:
        remap = np.full(n_clusters, -1, dtype=np.int32)
        remap[present_clusters] = np.arange(
            present_clusters.size,
            dtype=np.int32,
        )
        initial_clusters = remap[initial_clusters]
        n_clusters = int(present_clusters.size)
    selected = _proportional_cluster_sample(
        initial_clusters,
        n_plot=int(n_plot),
        seed=int(seed),
    )
    selected_atac = atac_values[selected]
    selected_labels = initial_clusters[selected]

    cluster_means = np.vstack(
        [
            selected_atac[selected_labels == cluster].mean(axis=0)
            for cluster in range(n_clusters)
        ]
    )
    if n_groups > 1 and n_clusters > 1:
        column_tree = linkage(
            cluster_means.T,
            method="complete",
            metric="euclidean",
        )
        column_order = leaves_list(column_tree)
    else:
        column_order = np.arange(n_groups, dtype=int)
    ordered_means = cluster_means[:, column_order]
    binary = ordered_means >= 1.0
    cluster_order = sorted(
        range(n_clusters),
        key=lambda cluster: tuple(
            0 if bool(value) else 1 for value in binary[cluster]
        ),
    )
    final_cluster_rank = {
        cluster: rank + 1
        for rank, cluster in enumerate(cluster_order)
    }
    final_cluster_ids = np.asarray(
        [final_cluster_rank[int(label)] for label in selected_labels],
        dtype=np.int32,
    )
    row_order = np.argsort(final_cluster_ids, kind="stable")
    selected = selected[row_order]
    final_cluster_ids = final_cluster_ids[row_order]

    atac_plot = atac_values[selected][:, column_order]
    rna_plot = rna_values[selected][:, column_order]
    links_plot = links.iloc[selected].reset_index(drop=True)
    gene_labels = _summarize_peak2gene_block_genes(
        links_plot,
        final_cluster_ids,
        label_genes=label_genes,
    )
    column_groups = [cell_group_labels[index] for index in column_order]
    ordered_group_names = sorted(
        set(column_groups),
        key=_natural_sort_key,
    )
    group_codes = {
        label: index for index, label in enumerate(ordered_group_names)
    }
    column_group_codes = np.asarray(
        [group_codes[label] for label in column_groups],
        dtype=np.int32,
    )

    if return_matrices:
        return {
            "ATAC": atac_plot,
            "RNA": rna_plot,
            "kmeans_id": final_cluster_ids,
            "column_groups": column_groups,
            "group_names": ordered_group_names,
            "links": links_plot,
            "gene_labels": gene_labels,
        }

    display_atac, display_rna, display_cluster_ids = _downsample_link_rows(
        atac_plot,
        rna_plot,
        final_cluster_ids,
        max_rows=max_plot_rows,
    )
    adata.uns["peak2gene_group_heatmap"] = _peak2gene_group_heatmap_bundle(
        display_atac,
        display_rna,
        display_cluster_ids,
        column_groups=column_groups,
        group_names=ordered_group_names,
        gene_labels=gene_labels,
    )
    display_rows = display_atac.shape[0]
    group_colors = _group_colors(ordered_group_names, pal_group)
    group_colorscale = _discrete_colorscale(group_colors)
    atac_colorscale = to_plotly_colorscale(pal_atac)
    rna_colorscale = to_plotly_colorscale(pal_rna)
    annotation_z = np.asarray([column_group_codes], dtype=np.float32)
    annotation_customdata = np.asarray([column_groups], dtype=object)
    show_group_scale = len(ordered_group_names) <= 30
    show_gene_labels = label_genes > 0 and not gene_labels.empty
    n_columns = 3 if show_gene_labels else 2
    if show_gene_labels:
        subplot_titles: tuple[str, ...] = (
            "",
            "",
            "",
            f"ATAC Z-Scores ({len(links_plot)} links)",
            f"RNA Z-Scores ({len(links_plot)} links)",
            "Primary genes",
        )
        column_widths = [0.43, 0.43, 0.14]
        horizontal_spacing = 0.05
    else:
        subplot_titles = (
            "",
            "",
            f"ATAC Z-Scores ({len(links_plot)} links)",
            f"RNA Z-Scores ({len(links_plot)} links)",
        )
        column_widths = None
        horizontal_spacing = 0.08
    figure = make_subplots(
        rows=2,
        cols=n_columns,
        row_heights=[0.05, 0.95],
        vertical_spacing=0.025,
        horizontal_spacing=horizontal_spacing,
        shared_xaxes=True,
        subplot_titles=subplot_titles,
        column_widths=column_widths,
    )
    for column in (1, 2):
        figure.add_trace(
            go.Heatmap(
                z=annotation_z,
                x=np.arange(n_groups),
                y=[0],
                colorscale=group_colorscale,
                zmin=0,
                zmax=max(len(ordered_group_names) - 1, 1),
                showscale=(column == 1 and show_group_scale),
                customdata=annotation_customdata,
                hovertemplate=(
                    "Metacell group: %{customdata}<extra></extra>"
                ),
                colorbar={
                    "title": "Group",
                    "orientation": "h",
                    "x": 0.5,
                    "y": 1.08,
                    "len": 0.35,
                    "tickvals": list(range(len(ordered_group_names))),
                    "ticktext": ordered_group_names,
                },
            ),
            row=1,
            col=column,
        )
    figure.add_trace(
        go.Heatmap(
            z=display_atac.astype(np.float32),
            x=np.arange(n_groups),
            y=np.arange(display_rows),
            colorscale=atac_colorscale,
            zmin=limits_atac_tuple[0],
            zmax=limits_atac_tuple[1],
            colorbar={
                "title": "ATAC Z-score",
                "len": 0.45,
                "y": 0.44,
                "x": 0.395 if show_gene_labels else 0.455,
                "xanchor": "left",
            },
            hovertemplate=(
                "Link: %{y}<br>Metacell: %{x}<br>"
                "ATAC z-score: %{z:.2f}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Heatmap(
            z=display_rna.astype(np.float32),
            x=np.arange(n_groups),
            y=np.arange(display_rows),
            colorscale=rna_colorscale,
            zmin=limits_rna_tuple[0],
            zmax=limits_rna_tuple[1],
            colorbar={
                "title": "RNA Z-score",
                "len": 0.45,
                "y": 0.44,
                "x": 0.79 if show_gene_labels else 0.945,
                "xanchor": "left",
            },
            hovertemplate=(
                "Link: %{y}<br>Metacell: %{x}<br>"
                "RNA z-score: %{z:.2f}<extra></extra>"
            ),
        ),
        row=2,
        col=2,
    )

    if show_gene_labels:
        label_traces = _block_gene_label_trace(
            gene_labels,
            display_cluster_ids,
            base_size=base_size,
        )
        if label_traces is not None:
            figure.add_trace(
                label_traces,
                row=2,
                col=3,
            )

    cluster_counts = np.bincount(
        display_cluster_ids,
        minlength=n_clusters + 1,
    )[1:]
    boundaries = np.cumsum(cluster_counts)[:-1] - 0.5
    for boundary in boundaries:
        for column in (1, 2):
            figure.add_hline(
                y=float(boundary),
                line={"color": "#FFFFFF", "width": 1.0},
                row=2,
                col=column,
            )
    figure.update_xaxes(
        showticklabels=False,
        ticks="",
        showgrid=False,
        zeroline=False,
    )
    for column in (1, 2):
        figure.update_xaxes(
            range=(-0.5, n_groups - 0.5),
            col=column,
        )
    if show_gene_labels:
        figure.update_xaxes(range=(0.0, 1.0), col=3)
    figure.update_yaxes(
        showticklabels=False,
        ticks="",
        showgrid=False,
        zeroline=False,
    )
    for column in range(1, n_columns + 1):
        figure.update_yaxes(
            range=(display_rows - 0.5, -0.5),
            row=2,
            col=column,
        )
    figure.update_layout(
        title=(
            f"Peak-to-Gene Links ({len(links_plot)} links, "
            f"{n_groups} metacells"
            + (
                f", {display_rows} display rows"
                if display_rows < len(links_plot)
                else ""
            )
            + ")"
        ),
        width=1_400 if show_gene_labels else 1_250,
        height=(
            max(
                900,
                140
                + int(
                    n_clusters
                    * max(28, label_genes * 9 + 6)
                ),
            )
            if show_gene_labels
            else 900
        ),
        margin={
            "l": 75,
            "r": 60 if show_gene_labels else 130,
            "t": 95,
            "b": 45,
        },
        showlegend=False,
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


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
    label_column: str = "motif",
    show_thresholds: bool = True,
    max_labels: int | None = None,
    title: str | None = None,
    base_size: int = 8,
    **kwargs: Any,
) -> go.Figure:
    """Plot Positive TF-regulator correlations and direct-label significant TFs.

    ``x="neg_log10_padj"`` produces a volcano-style view. Significant TFs are
    distinguished by both marker shape/color and direct text annotations, so
    labels remain readable without relying on color alone. Labels default to
    motif names, avoid other labels and data points, and use a zero-correlation
    reference line for ``x="cor"``.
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
    figure_width = int(kwargs.get("width", 680))
    figure_height = int(kwargs.get("height", 500))
    figure_margin = {"l": 85, "r": 55, "t": 60, "b": 70}
    margin_override = kwargs.get("margin")
    if isinstance(margin_override, Mapping):
        figure_margin.update(
            {key: int(value) for key, value in margin_override.items()}
        )
    x_reference, y_reference = _tf_axis_reference_values(
        frame,
        params=params,
        x=x,
        y=y,
    )
    x_axis_range = _padded_axis_range(
        x_values[finite],
        include=() if x_reference is None else (x_reference,),
    )
    y_axis_range = _padded_axis_range(
        y_values[finite],
        include=() if y_reference is None else (y_reference,),
    )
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
        placements = _plan_tf_regulator_annotations(
            frame,
            label_indices,
            x_values=x_values,
            y_values=y_values,
            positive=positive,
            x_range=x_axis_range,
            y_range=y_axis_range,
            figure_width=figure_width,
            figure_height=figure_height,
            margin=figure_margin,
            label_column=label_column,
            base_size=base_size,
        )
        for placement in placements:
            index = int(placement["index"])
            figure.add_annotation(
                x=float(x_values[index]),
                y=float(y_values[index]),
                text=str(placement["text"]),
                showarrow=False,
                xshift=int(placement["xshift"]),
                yshift=int(placement["yshift"]),
                xanchor=str(placement["xanchor"]),
                yanchor=str(placement["yanchor"]),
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
        width=figure_width,
        height=figure_height,
        xaxis={
            "title": x_titles.get(x, x),
            "range": list(x_axis_range),
        },
        yaxis={
            "title": y_titles.get(y, y),
            "range": list(y_axis_range),
        },
        margin=figure_margin,
        hovermode="closest",
    )
    apply_plotly_theme(figure, base_size=base_size)
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_limits(values: Sequence[float], name: str) -> tuple[float, float]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must contain two numeric values")
    resolved = tuple(float(value) for value in values)
    if (
        len(resolved) != 2
        or not all(np.isfinite(value) for value in resolved)
        or resolved[0] >= resolved[1]
    ):
        raise ValueError(f"{name} must contain two increasing finite values")
    return resolved


def _peak2gene_group_spans(
    adata: ad.AnnData,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    stored_offsets = adata.uns.get("peak2gene_links_group_offsets")
    stored_cells = adata.uns.get("peak2gene_links_group_cells")
    if stored_offsets is None or stored_cells is None:
        raise ValueError(
            "Peak2Gene metacell membership is not available. "
            "Re-run add_peak2gene_links()."
        )
    offsets = np.asarray(stored_offsets, dtype=np.int64).ravel()
    cells = np.asarray(stored_cells, dtype=np.int64).ravel()
    if (
        offsets.size < 2
        or offsets[0] != 0
        or offsets[-1] != cells.size
        or np.any(np.diff(offsets) < 0)
        or np.any(cells < 0)
        or np.any(cells >= adata.n_obs)
    ):
        raise ValueError("Stored Peak2Gene metacell membership is invalid")
    groups = [
        cells[offsets[index] : offsets[index + 1]]
        for index in range(offsets.size - 1)
    ]
    return offsets, cells, groups


def _normalized_feature_group_matrix(
    matrix: sparse.spmatrix | np.ndarray,
    indicator: sparse.csr_matrix,
    *,
    unique_features: np.ndarray,
    scale_to: float,
    log2_norm: bool,
) -> np.ndarray:
    if sparse.issparse(matrix):
        csr = matrix.tocsr()
        cell_totals = np.asarray(csr.sum(axis=1)).ravel()
        subset = csr[:, unique_features]
        group_sums = (indicator @ subset).toarray().T
    else:
        dense = np.asarray(matrix, dtype=np.float64)
        cell_totals = dense.sum(axis=1)
        subset = dense[:, unique_features]
        group_sums = np.asarray(indicator @ subset).T
    group_totals = np.asarray(indicator @ cell_totals).ravel()
    normalized = group_sums * (
        float(scale_to) / np.maximum(group_totals, 1e-9)
    )[None, :]
    if log2_norm:
        normalized = np.log2(np.maximum(normalized, 0.0) + 1.0)
    return np.asarray(normalized, dtype=np.float64)


def _metacell_majority_labels(
    adata: ad.AnnData,
    *,
    groups: Sequence[np.ndarray],
    group_by: str | None,
) -> list[str]:
    if group_by is None:
        return ["All cells"] * len(groups)
    source = adata.obs[group_by]
    labels: list[str] = []
    for cells in groups:
        values = source.iloc[np.asarray(cells, dtype=int)].dropna().astype(str)
        if values.empty:
            labels.append("NA")
            continue
        counts = values.value_counts()
        maximum = counts.max()
        tied = sorted(
            (str(label) for label in counts[counts == maximum].index),
            key=_natural_sort_key,
        )
        labels.append(tied[0])
    return labels


def _proportional_cluster_sample(
    labels: np.ndarray,
    *,
    n_plot: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int32)
    n_links = labels.size
    if n_links <= n_plot:
        return np.arange(n_links, dtype=np.int32)
    n_clusters = int(labels.max()) + 1
    cluster_sizes = np.bincount(labels, minlength=n_clusters)
    quotas = np.floor(
        float(n_plot) * cluster_sizes / float(n_links)
    ).astype(np.int32)
    quotas = np.maximum(quotas, 1)
    while int(quotas.sum()) > n_plot:
        candidates = np.flatnonzero(quotas > 1)
        if candidates.size == 0:
            break
        index = int(candidates[np.argmax(quotas[candidates])])
        quotas[index] -= 1
    while int(quotas.sum()) < n_plot:
        remaining = cluster_sizes - quotas
        available = np.flatnonzero(remaining > 0)
        if available.size == 0:
            break
        index = int(available[np.argmax(remaining[available])])
        quotas[index] += 1

    rng = np.random.default_rng(int(seed))
    sampled: list[np.ndarray] = []
    for cluster in range(n_clusters):
        cluster_indices = np.flatnonzero(labels == cluster)
        take = min(int(quotas[cluster]), cluster_indices.size)
        if take > 0:
            sampled.append(
                rng.choice(cluster_indices, size=take, replace=False)
            )
    return np.concatenate(sampled).astype(np.int32)


def _downsample_link_rows(
    atac: np.ndarray,
    rna: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    max_rows: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rows = atac.shape[0]
    if max_rows is None or n_rows <= max_rows:
        return atac, rna, cluster_ids
    unique_clusters = np.unique(cluster_ids)
    target_rows = min(
        n_rows,
        max(int(max_rows), int(unique_clusters.size)),
    )
    counts = np.asarray(
        [np.count_nonzero(cluster_ids == cluster) for cluster in unique_clusters],
        dtype=np.int32,
    )
    quotas = np.floor(
        float(target_rows) * counts / float(n_rows)
    ).astype(np.int32)
    quotas = np.maximum(quotas, 1)
    while int(quotas.sum()) > target_rows:
        candidates = np.flatnonzero(quotas > 1)
        if candidates.size == 0:
            break
        index = int(candidates[np.argmax(quotas[candidates])])
        quotas[index] -= 1
    while int(quotas.sum()) < target_rows:
        remaining = counts - quotas
        available = np.flatnonzero(remaining > 0)
        if available.size == 0:
            break
        index = int(available[np.argmax(remaining[available])])
        quotas[index] += 1

    atac_parts: list[np.ndarray] = []
    rna_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    for cluster, quota in zip(unique_clusters, quotas, strict=False):
        rows = np.flatnonzero(cluster_ids == cluster)
        atac_parts.append(_block_average_rows(atac[rows], int(quota)))
        rna_parts.append(_block_average_rows(rna[rows], int(quota)))
        id_parts.append(
            np.full(int(quota), int(cluster), dtype=np.int32)
        )
    return (
        np.vstack(atac_parts),
        np.vstack(rna_parts),
        np.concatenate(id_parts),
    )


def _block_average_rows(matrix: np.ndarray, output_rows: int) -> np.ndarray:
    input_rows = matrix.shape[0]
    if output_rows >= input_rows:
        return np.asarray(matrix, dtype=np.float64).copy()
    output = np.empty(
        (output_rows, matrix.shape[1]),
        dtype=np.float64,
    )
    for index in range(output_rows):
        start = int(np.floor(index * input_rows / output_rows))
        end = int(np.floor((index + 1) * input_rows / output_rows))
        if end <= start:
            end = min(input_rows, start + 1)
        output[index] = matrix[start:end].mean(axis=0)
    return output


def _summarize_peak2gene_block_genes(
    links: pd.DataFrame,
    cluster_ids: np.ndarray,
    *,
    label_genes: int,
) -> pd.DataFrame:
    columns = [
        "cluster",
        "gene",
        "n_links",
        "max_correlation",
        "peakName",
        "FDR",
    ]
    if label_genes == 0 or links.empty:
        return pd.DataFrame(columns=columns)

    correlation = (
        pd.to_numeric(links["correlation"], errors="coerce").to_numpy(dtype=float)
        if "correlation" in links
        else np.full(len(links), np.nan, dtype=float)
    )
    frame = pd.DataFrame(
        {
            "cluster": np.asarray(cluster_ids, dtype=np.int32),
            "gene": links["geneName"].astype(str).to_numpy(),
            "peakName": links["peakName"].astype(str).to_numpy(),
            "correlation": correlation,
        }
    )
    if "FDR" in links:
        frame["FDR"] = pd.to_numeric(
            links["FDR"],
            errors="coerce",
        ).to_numpy(dtype=float)
    else:
        frame["FDR"] = np.nan
    frame = frame.loc[
        frame["gene"].str.strip().ne("")
        & frame["peakName"].str.strip().ne("")
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)

    grouped = frame.groupby(
        ["cluster", "gene"],
        sort=False,
        observed=True,
    )
    summary = grouped.agg(
        n_links=("gene", "size"),
        max_correlation=("correlation", "max"),
    ).reset_index()
    representatives = (
        frame.sort_values(
            ["cluster", "gene", "correlation"],
            ascending=[True, True, False],
            na_position="last",
            kind="stable",
        )
        .drop_duplicates(["cluster", "gene"], keep="first")
        [["cluster", "gene", "peakName", "FDR"]]
    )
    summary = summary.merge(
        representatives,
        on=["cluster", "gene"],
        how="left",
        sort=False,
    )

    selected: list[dict[str, Any]] = []
    for cluster in sorted(summary["cluster"].unique()):
        block = summary.loc[summary["cluster"] == cluster].to_dict(
            orient="records"
        )
        block.sort(
            key=lambda row: (
                -int(row["n_links"]),
                _correlation_sort_key(row["max_correlation"]),
                _natural_sort_key(row["gene"]),
            )
        )
        selected.extend(block[:label_genes])
    result = pd.DataFrame(selected, columns=columns)
    result["cluster"] = result["cluster"].astype(np.int32)
    result["n_links"] = result["n_links"].astype(np.int32)
    result["max_correlation"] = pd.to_numeric(
        result["max_correlation"],
        errors="coerce",
    ).astype(float)
    result["FDR"] = pd.to_numeric(
        result["FDR"],
        errors="coerce",
    ).astype(float)
    return result.reset_index(drop=True)


def _correlation_sort_key(value: Any) -> float:
    numeric = float(value)
    if np.isfinite(numeric):
        return -numeric
    return float("inf")


def _peak2gene_group_heatmap_bundle(
    atac: np.ndarray,
    rna: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    column_groups: Sequence[str],
    group_names: Sequence[str],
    gene_labels: pd.DataFrame,
) -> dict[str, np.ndarray]:
    return {
        "ATAC": np.asarray(atac, dtype=np.float32),
        "RNA": np.asarray(rna, dtype=np.float32),
        "kmeans_id": np.asarray(cluster_ids, dtype=np.int32),
        "column_groups": np.asarray(column_groups, dtype=str),
        "group_names": np.asarray(group_names, dtype=str),
        "block_gene": np.asarray(
            gene_labels.get("gene", []),
            dtype=str,
        ),
        "block_gene_cluster": np.asarray(
            gene_labels.get("cluster", []),
            dtype=np.int32,
        ),
        "block_gene_n_links": np.asarray(
            gene_labels.get("n_links", []),
            dtype=np.int32,
        ),
        "block_gene_max_correlation": np.asarray(
            gene_labels.get("max_correlation", []),
            dtype=np.float64,
        ),
        "block_gene_peakName": np.asarray(
            gene_labels.get("peakName", []),
            dtype=str,
        ),
        "block_gene_FDR": np.asarray(
            gene_labels.get("FDR", []),
            dtype=np.float64,
        ),
    }


def _block_gene_label_trace(
    gene_labels: pd.DataFrame,
    display_cluster_ids: np.ndarray,
    *,
    base_size: int,
) -> go.Scatter | None:
    texts: list[str] = []
    hover_texts: list[str] = []
    y_positions: list[float] = []
    for cluster in np.unique(display_cluster_ids):
        rows = np.flatnonzero(display_cluster_ids == cluster)
        block = gene_labels.loc[gene_labels["cluster"] == cluster]
        if rows.size == 0 or block.empty:
            continue
        texts.append(" · ".join(block["gene"].astype(str)))
        hover_lines: list[str] = []
        for _, record in block.iterrows():
            correlation = float(record["max_correlation"])
            correlation_text = (
                f"{correlation:.3f}" if np.isfinite(correlation) else "NA"
            )
            hover_lines.append(
                f"{record['gene']}<br>"
                f"Peak: {record['peakName']}<br>"
                f"Links: {int(record['n_links'])}<br>"
                f"Max correlation: {correlation_text}"
            )
        hover_texts.append("<br><br>".join(hover_lines))
        y_positions.append(
            0.5 * (float(rows.min()) + float(rows.max()))
        )
    if not texts:
        return None

    return go.Scatter(
        x=np.full(len(texts), 0.5, dtype=float),
        y=np.asarray(y_positions, dtype=float),
        mode="text",
        text=texts,
        textposition="middle center",
        textfont={
            "family": "sans-serif",
            "size": max(6, int(base_size)),
            "color": "#272E6A",
        },
        customdata=hover_texts,
        hovertemplate="%{customdata}<extra></extra>",
        cliponaxis=False,
        showlegend=False,
        name="Primary genes per KMeans block",
    )


def _natural_sort_key(value: Any) -> tuple[tuple[int, Any], ...]:
    parts = re.split(r"(\d+)", str(value))
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in parts
        if part
    )


def _group_colors(
    names: Sequence[str],
    pal_group: str | Mapping[str, str] | None,
) -> list[str]:
    if isinstance(pal_group, Mapping):
        provided = {str(key): str(value) for key, value in pal_group.items()}
        fallback = get_discrete_colors("stallion", len(names))
        return [
            provided.get(str(name), fallback[index])
            for index, name in enumerate(names)
        ]
    palette = "stallion" if pal_group is None else str(pal_group)
    return get_discrete_colors(palette, len(names))


def _discrete_colorscale(colors: Sequence[str]) -> list[list[Any]]:
    if len(colors) == 1:
        return [[0.0, colors[0]], [1.0, colors[0]]]
    denominator = float(len(colors) - 1)
    return [
        [index / denominator, str(color)]
        for index, color in enumerate(colors)
    ]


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
    """Return the selected single-line feature label."""
    primary = row.get(primary_column)
    if primary is None or pd.isna(primary) or not str(primary).strip():
        return ""
    return str(primary).strip()


def _padded_axis_range(
    values: Sequence[float] | np.ndarray,
    *,
    include: Sequence[float] = (),
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float).ravel()
    finite = array[np.isfinite(array)]
    included = np.asarray(include, dtype=float).ravel()
    included = included[np.isfinite(included)]
    if finite.size or included.size:
        combined = np.concatenate([finite, included])
        lower = float(np.min(combined))
        upper = float(np.max(combined))
    else:
        lower, upper = -1.0, 1.0
    span = upper - lower
    if span <= 0:
        span = max(abs(lower) * 0.2, 0.2)
    padding = span * 0.12
    return lower - padding, upper + padding


def _plan_tf_regulator_annotations(
    frame: pd.DataFrame,
    label_indices: np.ndarray,
    *,
    x_values: np.ndarray,
    y_values: np.ndarray,
    positive: np.ndarray,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    figure_width: int,
    figure_height: int,
    margin: Mapping[str, float],
    label_column: str,
    base_size: int,
) -> list[dict[str, Any]]:
    """Place positive labels without dropping them or overlapping labels/markers."""
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    if not finite.any() or label_indices.size == 0:
        return []

    plot_left = float(margin.get("l", 85.0)) + 8.0
    plot_right = float(figure_width) - float(margin.get("r", 55.0)) - 8.0
    plot_bottom = float(margin.get("b", 70.0)) + 8.0
    plot_top = float(figure_height) - float(margin.get("t", 60.0)) - 8.0
    if plot_right <= plot_left:
        plot_left, plot_right = 0.0, float(max(figure_width, 1))
    if plot_top <= plot_bottom:
        plot_bottom, plot_top = 0.0, float(max(figure_height, 1))

    def to_pixels(x_values_part: np.ndarray, y_values_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_span = max(float(x_range[1] - x_range[0]), np.finfo(float).eps)
        y_span = max(float(y_range[1] - y_range[0]), np.finfo(float).eps)
        px = plot_left + (
            (np.asarray(x_values_part, dtype=float) - float(x_range[0]))
            / x_span
        ) * (plot_right - plot_left)
        py = plot_bottom + (
            (np.asarray(y_values_part, dtype=float) - float(y_range[0]))
            / y_span
        ) * (plot_top - plot_bottom)
        return px, py

    all_px, all_py = to_pixels(x_values[finite], y_values[finite])
    occupied: list[tuple[float, float, float, float]] = []
    finite_indices = np.flatnonzero(finite)
    for local_index, original_index in enumerate(finite_indices):
        radius = 6.0 if positive[original_index] else 5.0
        center_x = float(all_px[local_index])
        center_y = float(all_py[local_index])
        occupied.append(
            (
                center_x - radius,
                center_x + radius,
                center_y - radius,
                center_y + radius,
            )
        )

    font_size = max(8, int(base_size) + 1)
    base_distance = max(10.0, float(font_size) * 0.85)
    ring_step = max(22.0, float(font_size) * 2.5)
    candidates: list[tuple[int, int, str, str]] = []
    for ring in range(12):
        distance = round(base_distance + ring * ring_step)
        candidates.extend(
            [
                (distance, distance, "left", "bottom"),
                (distance, -distance, "left", "top"),
                (-distance, distance, "right", "bottom"),
                (-distance, -distance, "right", "top"),
                (0, distance + 2, "center", "bottom"),
                (0, -distance - 2, "center", "top"),
                (distance, 0, "left", "middle"),
                (-distance, 0, "right", "middle"),
            ]
        )

    def box_for(
        point_x: float,
        point_y: float,
        xshift: int,
        yshift: int,
        xanchor: str,
        yanchor: str,
        text_width: float,
        text_height: float,
    ) -> tuple[float, float, float, float]:
        anchor_x = point_x + float(xshift)
        anchor_y = point_y + float(yshift)
        if xanchor == "right":
            left, right = anchor_x - text_width, anchor_x
        elif xanchor == "center":
            left = anchor_x - text_width / 2.0
            right = anchor_x + text_width / 2.0
        else:
            left, right = anchor_x, anchor_x + text_width
        if yanchor == "top":
            bottom, top = anchor_y - text_height, anchor_y
        elif yanchor == "middle":
            bottom = anchor_y - text_height / 2.0
            top = anchor_y + text_height / 2.0
        else:
            bottom, top = anchor_y, anchor_y + text_height
        return left, right, bottom, top

    def overlap_area(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        overlap_x = min(first[1], second[1]) - max(first[0], second[0])
        overlap_y = min(first[3], second[3]) - max(first[2], second[2])
        if overlap_x <= 0 or overlap_y <= 0:
            return 0.0
        return float(overlap_x * overlap_y)

    selected_px, selected_py = to_pixels(
        x_values[label_indices],
        y_values[label_indices],
    )
    placements: list[dict[str, Any]] = []
    for local_index, index in enumerate(label_indices):
        text = _tf_regulator_annotation_text(
            frame.iloc[int(index)],
            primary_column=label_column,
        )
        if not text:
            continue
        point_x = float(selected_px[local_index])
        point_y = float(selected_py[local_index])
        text_width = max(24.0, len(text) * float(font_size) * 0.62 + 8.0)
        text_height = float(font_size) + 8.0
        chosen: tuple[int, int, str, str] | None = None
        chosen_box: tuple[float, float, float, float] | None = None
        best_score = np.inf
        for candidate in candidates:
            box = box_for(
                point_x,
                point_y,
                *candidate,
                text_width,
                text_height,
            )
            outside = (
                max(0.0, plot_left - box[0])
                + max(0.0, box[1] - plot_right)
                + max(0.0, plot_bottom - box[2])
                + max(0.0, box[3] - plot_top)
            )
            overlap = sum(overlap_area(box, other) for other in occupied)
            score = overlap + outside * 10_000.0
            if score < best_score:
                best_score = score
                chosen = candidate
                chosen_box = box
            if score == 0.0:
                break
        if chosen is None or chosen_box is None:
            continue
        xshift, yshift, xanchor, yanchor = chosen
        placements.append(
            {
                "index": int(index),
                "text": text,
                "xshift": xshift,
                "yshift": yshift,
                "xanchor": xanchor,
                "yanchor": yanchor,
            }
        )
        occupied.append(chosen_box)
    return placements


def _tf_axis_reference_values(
    frame: pd.DataFrame,
    *,
    params: Mapping[str, Any],
    x: str,
    y: str,
) -> tuple[float | None, float | None]:
    padj_threshold = float(params.get("padj_threshold", 0.01))
    x_reference: float | None = None
    if x == "cor":
        x_reference = 0.0
    elif x == "neg_log10_padj":
        x_reference = float(
            -np.log10(max(padj_threshold, np.finfo(float).tiny))
        )
    elif x == "padj":
        x_reference = padj_threshold

    y_reference: float | None = None
    if y == "max_delta":
        delta_threshold = params.get("max_delta_threshold")
        if delta_threshold is None and "max_delta" in frame:
            values = pd.to_numeric(
                frame["max_delta"],
                errors="coerce",
            ).to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            delta_threshold = (
                float(np.quantile(values, 0.75))
                if values.size
                else None
            )
        if delta_threshold is not None and np.isfinite(delta_threshold):
            y_reference = float(delta_threshold)
    return x_reference, y_reference


def _add_tf_threshold_lines(
    figure: go.Figure,
    frame: pd.DataFrame,
    *,
    params: dict[str, Any],
    x: str,
    y: str,
) -> None:
    x_reference, y_reference = _tf_axis_reference_values(
        frame,
        params=params,
        x=x,
        y=y,
    )
    if x_reference is not None:
        figure.add_vline(
            x=x_reference,
            line={"color": "#666666", "width": 0.9, "dash": "dash"},
        )
    if y_reference is not None:
        figure.add_hline(
            y=y_reference,
            line={"color": "#666666", "width": 0.9, "dash": "dash"},
        )


__all__ = [
    "plot_peak2gene_group_heatmap",
    "plot_peak2gene_heatmap",
    "plot_tf_regulators",
]
