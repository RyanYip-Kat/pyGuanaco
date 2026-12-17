#!/usr/bin/env python3
"""Run marker-peak driven Peak2GO enrichment with three methods."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from pyguanaco import (
    apply_plotly_theme,
    get_marker_features,
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
    run_peak2go_enrichment,
    save,
    to_plotly_colorscale,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "output"
    / "atac"
    / "co2p2g"
    / "co2p2g_atac.h5ad"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "atac" / "enrich"

METHOD_SPECS = (
    (
        "BAG",
        "BAG-Peak2GO",
        "Peak2GO_BAG",
        "bag",
        {},
    ),
    (
        "Module",
        "Module-Peak2GO",
        "Peak2GO_Module",
        "module",
        {},
    ),
    (
        "TF",
        "TF-mediated",
        "Peak2GO_TF",
        "tf",
        {
            "motif_annotation": "Motif",
            "use_positive_tfs": True,
        },
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input scATAC H5AD (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--database-dir",
        type=Path,
        default=None,
        help="Optional msigmetabolismdb directory or preprocessed database",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help=(
            "Gene-set collections, e.g. BP CC MF KEGG REACTOME "
            "(default: all available for species)"
        ),
    )
    parser.add_argument(
        "--species",
        default="auto",
        help="Species for the pathway database (default: auto)",
    )
    parser.add_argument(
        "--groupby",
        default="Clusters",
        help="Observation grouping column (default: Clusters)",
    )
    parser.add_argument(
        "--n-peaks",
        type=int,
        default=100,
        help="Top ranked peak markers per group (default: 100)",
    )
    parser.add_argument(
        "--n-modules",
        type=int,
        default=3,
        help="Module count for Module-Peak2GO (default: 3)",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=100,
        help="Permutation count for enrichment null (default: 100)",
    )
    parser.add_argument(
        "--max-cells-de",
        type=int,
        default=200,
        help="Maximum group/background cells for peak marker DE (default: 200)",
    )
    parser.add_argument(
        "--min-set-size",
        type=int,
        default=5,
        help="Minimum gene-set overlap (default: 5)",
    )
    parser.add_argument(
        "--max-set-size",
        type=int,
        default=500,
        help="Maximum gene-set overlap (default: 500)",
    )
    parser.add_argument(
        "--max-dist",
        type=int,
        default=100_000,
        help="Maximum peak-to-TSS distance (default: 100000)",
    )
    parser.add_argument(
        "--distance-decay",
        type=float,
        default=10_000.0,
        help="General peak-to-TSS distance decay (default: 10000)",
    )
    parser.add_argument(
        "--metabolic-distance-decay",
        type=float,
        default=20_000.0,
        help="Metabolic gene distance decay (default: 20000)",
    )
    parser.add_argument(
        "--fragment-threads",
        type=int,
        default=4,
        help="Workers for indexed fragment-region queries (default: 4)",
    )
    parser.add_argument(
        "--top-terms",
        type=int,
        default=20,
        help="Top terms used in plots and comparison tables (default: 20)",
    )
    parser.add_argument(
        "--figure-format",
        choices=("png", "svg", "pdf", "html"),
        default="png",
        help="Figure format (default: png)",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    return parser


def run_peak_enrich_go(
    input_path: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    database_dir: str | Path | None = None,
    categories: list[str] | None = None,
    species: str = "auto",
    groupby: str = "Clusters",
    n_peaks: int = 100,
    n_modules: int = 3,
    n_permutations: int = 100,
    max_cells_de: int = 200,
    min_set_size: int = 5,
    max_set_size: int = 500,
    max_dist: int = 100_000,
    distance_decay: float = 10_000.0,
    metabolic_distance_decay: float = 20_000.0,
    fragment_threads: int = 4,
    top_terms: int = 20,
    figure_format: str = "png",
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run peak-marker DE, three Peak2GO methods, comparison, and exports."""
    if n_peaks < 1:
        raise ValueError("n_peaks must be positive")
    if n_modules < 1:
        raise ValueError("n_modules must be positive")
    if top_terms < 1:
        raise ValueError("top_terms must be positive")
    if figure_format not in {"png", "svg", "pdf", "html"}:
        raise ValueError("figure_format must be png, svg, pdf, or html")

    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")

    if verbose:
        print(f"Reading {input_path}")
    adata = ad.read_h5ad(input_path)
    if groupby not in adata.obs:
        raise KeyError(
            f"groupby column {groupby!r} not found; "
            f"available: {list(adata.obs.columns)}"
        )

    markers, marker_summary, peak_weights = _select_peak_markers(
        adata,
        groupby=groupby,
        n_peaks=n_peaks,
        max_cells=max_cells_de,
        seed=seed,
        verbose=verbose,
    )
    marker_path = output_dir / f"peak_markers_top{n_peaks}.csv"
    marker_summary_path = output_dir / "peak_markers_summary.csv"
    markers.to_csv(marker_path, index=False)
    marker_summary.to_csv(marker_summary_path, index=False)

    tables: dict[str, str] = {
        f"peak_markers_top{n_peaks}": marker_path.name,
        "peak_markers_summary": marker_summary_path.name,
    }
    figures: dict[str, str] = {}
    marker_figure = _plot_peak_markers(
        markers,
        n=min(n_peaks, top_terms),
        base_size=10,
    )
    marker_figure_rel = Path("figures") / (
        f"peak_markers_top{min(n_peaks, top_terms)}.{figure_format}"
    )
    save(
        marker_figure,
        output_dir / marker_figure_rel,
        format=figure_format,
    )
    figures["peak_markers"] = marker_figure_rel.as_posix()

    common_kwargs: dict[str, Any] = {
        "peaks": peak_weights,
        "database_dir": database_dir,
        "species": species,
        "categories": categories,
        "min_set_size": min_set_size,
        "max_set_size": max_set_size,
        "max_dist": max_dist,
        "distance_decay": distance_decay,
        "metabolic_distance_decay": metabolic_distance_decay,
        "fragment_threads": fragment_threads,
        "n_permutations": n_permutations,
        "n_modules": n_modules,
        "compute_cell_activity": True,
        "max_pathway_terms": top_terms,
        "seed": seed,
        "verbose": verbose,
    }
    results: dict[str, dict[str, Any]] = {}
    method_labels: list[str] = []
    for key, label, storage_name, method, extra in METHOD_SPECS:
        if verbose:
            print(f"Running {label}")
        result = run_peak2go_enrichment(
            adata,
            method=method,
            name=storage_name,
            **common_kwargs,
            **extra,
        )
        results[key] = result
        method_labels.append(label)
        table_path = output_dir / f"enrichment_{key.lower()}.csv"
        result["enrichment"].to_csv(table_path, index=False)
        tables[f"enrichment_{key.lower()}"] = table_path.name

        dotplot = plot_peak2go_enrichment(
            result,
            n=top_terms,
            base_size=10,
        )
        dotplot_rel = Path("figures") / (
            f"peak2go_{key.lower()}_dotplot.{figure_format}"
        )
        save(
            dotplot,
            output_dir / dotplot_rel,
            format=figure_format,
        )
        figures[f"peak2go_{key.lower()}_dotplot"] = dotplot_rel.as_posix()

        activity_figure = plot_peak2go_pathway_activity(
            adata,
            group_by=groupby,
            name=storage_name,
            top_n=top_terms,
            base_size=10,
        )
        activity_rel = Path("figures") / (
            f"peak2go_{key.lower()}_pathway_activity.{figure_format}"
        )
        save(
            activity_figure,
            output_dir / activity_rel,
            format=figure_format,
        )
        figures[f"peak2go_{key.lower()}_pathway_activity"] = (
            activity_rel.as_posix()
        )

    comparison, top_comparison = _compare_methods(
        results,
        top_terms=top_terms,
    )
    comparison_path = output_dir / "method_comparison.csv"
    top_comparison_path = output_dir / "top_terms_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    top_comparison.to_csv(top_comparison_path, index=False)
    tables["method_comparison"] = comparison_path.name
    tables["top_terms_comparison"] = top_comparison_path.name

    comparison_figure = _plot_method_comparison(
        comparison,
        top_terms=top_terms,
        base_size=10,
    )
    comparison_rel = (
        Path("figures") / f"peak2go_method_comparison.{figure_format}"
    )
    save(
        comparison_figure,
        output_dir / comparison_rel,
        format=figure_format,
    )
    figures["peak2go_method_comparison"] = comparison_rel.as_posix()

    comparison_payload = {
        "table": _frame_to_uns(comparison),
        "top_terms": _frame_to_uns(top_comparison),
        "params": {
            "groupby": str(groupby),
            "n_peaks": int(n_peaks),
            "n_modules": int(n_modules),
            "top_terms": int(top_terms),
            "methods": list(method_labels),
        },
    }
    adata.uns["Peak2GO_Comparison"] = comparison_payload
    adata.uns["Peak2GO_Markers"] = _frame_to_uns(markers)
    final_h5ad = output_dir / "peak_enrich_go.h5ad"
    if verbose:
        print(f"Writing {final_h5ad}")
    adata.write_h5ad(final_h5ad, compression="gzip")

    manifest = {
        "status": "success",
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "input": str(input_path),
        "h5ad": final_h5ad.name,
        "groupby": str(groupby),
        "n_peaks_per_group": int(n_peaks),
        "groups": marker_summary["group"].astype(str).tolist(),
        "methods": method_labels,
        "database": results["BAG"]["database"],
        "marker_summary": marker_summary.to_dict(orient="records"),
        "tables": tables,
        "figures": figures,
    }
    manifest_path = output_dir / "peak_enrich_go_manifest.json"
    manifest_path.write_text(
        json.dumps(
            _json_safe(manifest),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    if verbose:
        print(f"Manifest: {manifest_path}")
        print(f"Runtime: {manifest['runtime_seconds']:.3f}s")
    return manifest


def _select_peak_markers(
    adata: ad.AnnData,
    *,
    groupby: str,
    n_peaks: int,
    max_cells: int,
    seed: int,
    verbose: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    de = get_marker_features(
        adata,
        group_by=groupby,
        use_matrix="PeakMatrix",
        test_method="wilcoxon",
        max_cells=int(max_cells),
        k=100,
        seed=int(seed),
        verbose=False,
    )
    features = de["features"]
    assays = de["assays"]
    names = np.asarray(features["name"], dtype=str)
    peak_indices = np.asarray(features["idx"], dtype=np.int64)
    chroms = np.asarray(features["seqnames"], dtype=str)
    starts = np.asarray(features["start"], dtype=np.int64)
    ends = np.asarray(features["end"], dtype=np.int64)
    log2fc = np.asarray(assays["Log2FC"], dtype=float)
    fdr = np.asarray(assays["FDR"], dtype=float)
    mean = np.asarray(assays["Mean"], dtype=float)
    mean_bgd = np.asarray(assays["MeanBGD"], dtype=float)
    auc = np.asarray(
        assays.get("AUC", np.full(log2fc.shape, np.nan)),
        dtype=float,
    )
    var = adata.var.iloc[peak_indices].reset_index(drop=True)
    obs_groups = adata.obs[groupby].astype(str).to_numpy()

    marker_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    weights_by_group: dict[str, dict[str, float]] = {}
    for group_index, group in enumerate(de["groups"]):
        group_name = str(group)
        base = pd.DataFrame(
            {
                "peak": names,
                "peak_index": peak_indices,
                "chrom": chroms,
                "start": starts,
                "end": ends,
                "Log2FC": log2fc[:, group_index],
                "FDR": fdr[:, group_index],
                "Mean": mean[:, group_index],
                "MeanBGD": mean_bgd[:, group_index],
                "AUC": auc[:, group_index],
            }
        )
        for column in ("nearest_gene", "gene_distance", "peak_type"):
            if column in var.columns:
                base[column] = var[column].astype(str).to_numpy()
        finite = np.isfinite(base["Log2FC"]) & np.isfinite(base["FDR"])
        base = base.loc[finite].copy()
        positive = base.loc[base["Log2FC"] > 0].copy()
        ranked_positive = positive.sort_values(
            ["FDR", "Log2FC", "Mean"],
            ascending=[True, False, False],
            kind="stable",
            na_position="last",
        )
        selected = ranked_positive.head(n_peaks).copy()
        if len(selected) < n_peaks:
            remaining = base.drop(index=selected.index).sort_values(
                ["FDR", "Log2FC", "Mean"],
                ascending=[True, False, False],
                kind="stable",
                na_position="last",
            )
            selected = pd.concat(
                [selected, remaining.head(n_peaks - len(selected))],
                axis=0,
            )
        if selected.empty:
            continue
        selected["group"] = group_name
        selected["rank"] = np.arange(1, len(selected) + 1, dtype=np.int32)
        selected["weight"] = np.maximum(
            selected["Log2FC"].to_numpy(dtype=float),
            0.05,
        )
        selected = selected.reset_index(drop=True)
        marker_parts.append(selected)
        weights_by_group[group_name] = {
            str(peak): float(weight)
            for peak, weight in zip(
                selected["peak"],
                selected["weight"],
                strict=False,
            )
        }
        summary_rows.append(
            {
                "group": group_name,
                "n_cells": int((obs_groups == group_name).sum()),
                "n_total_peaks": len(base),
                "n_positive_markers": len(positive),
                "n_significant_positive_markers": int(
                    (
                        (positive["FDR"] <= 0.05)
                        & (positive["Log2FC"] > 0)
                    ).sum()
                ),
                "n_selected": len(selected),
                "top_peak": str(selected.iloc[0]["peak"]),
                "top_log2fc": float(selected.iloc[0]["Log2FC"]),
                "median_selected_log2fc": float(
                    selected["Log2FC"].median()
                ),
            }
        )

    marker_columns = [
        "group",
        "rank",
        "peak",
        "peak_index",
        "chrom",
        "start",
        "end",
        "nearest_gene",
        "gene_distance",
        "peak_type",
        "Log2FC",
        "FDR",
        "Mean",
        "MeanBGD",
        "AUC",
        "weight",
    ]
    markers = (
        pd.concat(marker_parts, ignore_index=True)
        if marker_parts
        else pd.DataFrame()
    )
    if not markers.empty:
        for column in marker_columns:
            if column not in markers:
                markers[column] = ""
        markers = markers[marker_columns]
    summary = pd.DataFrame(summary_rows)
    if verbose:
        print(
            f"Selected {len(markers)} marker peaks across "
            f"{len(summary)} groups"
        )
    return markers, summary, weights_by_group


def _collapse_module_enrichment(enrichment: pd.DataFrame) -> pd.DataFrame:
    frame = enrichment.copy()
    frame["group"] = frame["group"].astype(str)
    return (
        frame.sort_values(
            ["group", "term_id", "padj", "NES", "module"],
            ascending=[True, True, True, False, True],
            kind="stable",
            na_position="last",
        )
        .drop_duplicates(["group", "term_id"], keep="first")
        .reset_index(drop=True)
    )


def _compare_methods(
    results: dict[str, dict[str, Any]],
    *,
    top_terms: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = {"BAG": "BAG", "Module": "Module", "TF": "TF"}
    tables: dict[str, pd.DataFrame] = {}
    for key, label in labels.items():
        enrichment = results[key]["enrichment"].copy()
        enrichment["group"] = enrichment["group"].astype(str)
        if key == "Module":
            enrichment = _collapse_module_enrichment(enrichment)
        enrichment = enrichment.sort_values(
            ["group", "padj", "NES", "term_id"],
            ascending=[True, True, False, True],
            kind="stable",
        ).reset_index(drop=True)
        enrichment["_method_rank"] = (
            enrichment.groupby("group").cumcount() + 1
        )
        tables[label] = enrichment

    groups = sorted(
        set.intersection(
            *[
                set(table["group"].astype(str))
                for table in tables.values()
            ]
        ),
        key=_natural_sort_key,
    )
    pair_labels = (
        ("BAG", "Module"),
        ("BAG", "TF"),
        ("Module", "TF"),
    )
    top_rows: list[dict[str, Any]] = []
    for label, table in tables.items():
        top = table.loc[table["_method_rank"] <= int(top_terms)]
        for record in top.to_dict(orient="records"):
            top_rows.append(
                {
                    "group": str(record["group"]),
                    "method": label,
                    "rank": int(record["_method_rank"]),
                    "term_id": str(record["term_id"]),
                    "term_name": str(record["term_name"]),
                    "collection": str(record["collection"]),
                    "module": str(record.get("module", "")),
                    "NES": float(record["NES"]),
                    "ES": float(record["ES"]),
                    "pvalue": float(record["pvalue"]),
                    "padj": float(record["padj"]),
                    "leading_edge_genes": str(
                        record["leading_edge_genes"]
                    ),
                    "tf_names": str(record.get("tf_names", "")),
                }
            )
    top_frame = pd.DataFrame(top_rows)

    comparison_rows: list[dict[str, Any]] = []
    for group in groups:
        row: dict[str, Any] = {"group": group}
        top_ids: dict[str, set[str]] = {}
        group_tables: dict[str, pd.DataFrame] = {}
        for label, table in tables.items():
            block = table.loc[table["group"] == group].copy()
            group_tables[label] = block
            row[f"n_terms_{label}"] = len(block)
            row[f"n_sig_{label}"] = int((block["padj"] <= 0.05).sum())
            min_padj = block["padj"].to_numpy(dtype=float)
            min_padj = min_padj[np.isfinite(min_padj)]
            row[f"min_padj_{label}"] = (
                float(min_padj.min()) if min_padj.size else 1.0
            )
            top_ids[label] = set(
                block.loc[
                    block["_method_rank"] <= int(top_terms),
                    "term_id",
                ].astype(str)
            )
        for first, second in pair_labels:
            first_ids = top_ids[first]
            second_ids = top_ids[second]
            union = first_ids | second_ids
            intersection = first_ids & second_ids
            row[f"top{top_terms}_jaccard_{first}_{second}"] = (
                len(intersection) / len(union) if union else 1.0
            )
            row[f"shared_terms_{first}_{second}"] = len(intersection)
            merged = group_tables[first][["term_id", "NES"]].merge(
                group_tables[second][["term_id", "NES"]],
                on="term_id",
                suffixes=("_first", "_second"),
            )
            if (
                len(merged) >= 2
                and merged["NES_first"].nunique() > 1
                and merged["NES_second"].nunique() > 1
            ):
                correlation = spearmanr(
                    merged["NES_first"],
                    merged["NES_second"],
                ).statistic
                row[f"nes_spearman_{first}_{second}"] = float(correlation)
            else:
                row[f"nes_spearman_{first}_{second}"] = float("nan")
        comparison_rows.append(row)
    return pd.DataFrame(comparison_rows), top_frame


def _plot_peak_markers(
    markers: pd.DataFrame,
    *,
    n: int,
    base_size: int,
) -> go.Figure:
    groups = sorted(
        markers["group"].astype(str).unique(),
        key=_natural_sort_key,
    )
    values = np.full((len(groups), int(n)), np.nan, dtype=float)
    peak_labels = np.full((len(groups), int(n)), "", dtype=object)
    for group_index, group in enumerate(groups):
        selected = markers.loc[
            markers["group"].astype(str) == group
        ].sort_values("rank").head(int(n))
        values[group_index, : len(selected)] = selected["Log2FC"].to_numpy(
            dtype=float
        )
        peak_labels[group_index, : len(selected)] = selected[
            "peak"
        ].astype(str).to_numpy()
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=np.arange(1, int(n) + 1),
            y=groups,
            text=peak_labels,
            colorscale=to_plotly_colorscale("solarExtra"),
            zmid=0.0,
            colorbar={"title": "Log2FC"},
            hovertemplate=(
                "Group: %{y}<br>Rank: %{x}<br>Peak: %{text}"
                "<br>Log2FC: %{z:.3f}<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    figure.update_layout(
        title=f"Top {n} peak markers per group",
        width=max(680, 24 * int(n) + 260),
        height=max(330, 38 * len(groups) + 150),
        xaxis={"title": "Marker rank"},
        yaxis={"title": "Group", "autorange": "reversed"},
        margin={"l": 90, "r": 40, "t": 65, "b": 65},
    )
    apply_plotly_theme(figure, base_size=base_size)
    return figure


def _plot_method_comparison(
    comparison: pd.DataFrame,
    *,
    top_terms: int,
    base_size: int,
) -> go.Figure:
    groups = comparison["group"].astype(str).tolist()
    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Best term significance (-log10 FDR)",
            f"Top-{top_terms} term Jaccard",
            "NES Spearman",
        ),
        horizontal_spacing=0.09,
    )
    for method in ("BAG", "Module", "TF"):
        column = f"min_padj_{method}"
        if column in comparison:
            pvalues = np.clip(
                comparison[column].to_numpy(dtype=float),
                1e-300,
                1.0,
            )
            figure.add_trace(
                go.Bar(
                    x=groups,
                    y=-np.log10(pvalues),
                    name=method,
                    hovertemplate=(
                        "%{x}<br>%{fullData.name}<br>"
                        "-log10(FDR): %{y:.3f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )
    pairs = (("BAG", "Module"), ("BAG", "TF"), ("Module", "TF"))
    pair_labels = [
        f"{first} vs {second}" for first, second in pairs
    ]
    jaccard = np.vstack(
        [
            comparison[
                f"top{top_terms}_jaccard_{first}_{second}"
            ].to_numpy(dtype=float)
            for first, second in pairs
        ]
    )
    spearman = np.vstack(
        [
            comparison[
                f"nes_spearman_{first}_{second}"
            ].to_numpy(dtype=float)
            for first, second in pairs
        ]
    )
    figure.add_trace(
        go.Heatmap(
            z=jaccard,
            x=groups,
            y=pair_labels,
            zmin=0.0,
            zmax=1.0,
            colorscale=to_plotly_colorscale("solarExtra"),
            texttemplate="%{z:.2f}",
            textfont={"size": 9},
            showscale=False,
            hovertemplate=(
                "%{x}<br>%{y}<br>Jaccard: %{z:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Heatmap(
            z=spearman,
            x=groups,
            y=pair_labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=to_plotly_colorscale("pyguanaco_zscore"),
            texttemplate="%{z:.2f}",
            textfont={"size": 9},
            colorbar={
                "len": 0.72,
                "thickness": 12,
                "tickformat": ".2f",
                "title": "",
            },
            hovertemplate=(
                "%{x}<br>%{y}<br>Spearman rho: %{z:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=3,
    )
    figure.update_layout(
        title="Peak2GO method comparison",
        barmode="group",
        width=1_320,
        height=520,
        legend={
            "title": {"text": "Method"},
            "orientation": "h",
            "x": 0.02,
            "y": -0.15,
            "xanchor": "left",
            "yanchor": "top",
        },
        margin={"l": 70, "r": 40, "t": 75, "b": 95},
    )
    figure.update_yaxes(autorange="reversed", row=1, col=2)
    figure.update_yaxes(autorange="reversed", row=1, col=3)
    figure.update_yaxes(rangemode="tozero", row=1, col=1)
    apply_plotly_theme(figure, base_size=base_size)
    return figure


def _frame_to_uns(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series.dtype):
            output[str(column)] = series.to_numpy()
        else:
            output[str(column)] = series.fillna("").astype(str).to_numpy()
    return output


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def _natural_sort_key(value: Any) -> tuple[tuple[int, Any], ...]:
    import re

    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", str(value))
        if part
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_peak_enrich_go(
        args.input,
        args.output_dir,
        database_dir=args.database_dir,
        categories=args.categories,
        species=args.species,
        groupby=args.groupby,
        n_peaks=args.n_peaks,
        n_modules=args.n_modules,
        n_permutations=args.n_permutations,
        max_cells_de=args.max_cells_de,
        min_set_size=args.min_set_size,
        max_set_size=args.max_set_size,
        max_dist=args.max_dist,
        distance_decay=args.distance_decay,
        metabolic_distance_decay=args.metabolic_distance_decay,
        fragment_threads=args.fragment_threads,
        top_terms=args.top_terms,
        figure_format=args.figure_format,
        seed=args.seed,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
