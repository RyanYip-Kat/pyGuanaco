#!/usr/bin/env python3
"""Run the complete pyGuanaco 10x ATAC analysis and reporting workflow."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import pyguanaco
from pyguanaco import (
    SingleCellView,
    StatResult,
    export_stats,
    pairwise_tests,
    plot_dot,
    plot_embedding,
    plot_matrix,
    plot_track,
    plot_violin,
    run_test,
    save,
    stack,
    write_report,
)
from pyguanaco.clustering import (
    add_clusters,
    get_marker_features,
    get_marker_genes,
)
from pyguanaco.footprinting import (
    add_bgd_peaks,
    add_deviations_matrix,
    add_footprints,
    add_motif_annotations,
    attach_motif_positions,
    get_footprints,
    get_matches,
    get_motif_deviations,
    get_peak_annotation,
    get_var_deviations,
    motif_group_enrichment,
    plot_footprints,
)
from pyguanaco.reduction import add_iterative_lsi, add_umap
from pyguanaco.trajectory import (
    add_trajectory,
    get_trajectory,
    plot_trajectory,
    plot_trajectory_heatmap,
)

DEFAULT_INPUT = Path("testdata/atac/UVR-17-Q-ATAC.h5ad")
DEFAULT_OUTPUT = Path("output/atac")
DEFAULT_MOTIF_SET = "cisbp"
DEFAULT_MOTIFS = (
    "GATA1",
    "CEBPA",
    "SPI1",
    "PAX5",
    "IRF4",
    "STAT1",
    "NFKB1",
    "EBF1",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"ATAC AnnData H5AD path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--groupby",
        default="Clusters",
        help="Observation grouping column (default: Clusters)",
    )
    parser.add_argument(
        "--embedding-key",
        default="X_umap",
        help="Two-dimensional embedding in obsm (default: X_umap)",
    )
    parser.add_argument(
        "--motif-set",
        default=DEFAULT_MOTIF_SET,
        help=(
            "Built-in motif database (cisbp, jaspar, homer, encode) or a local "
            "PFM/JASPAR/NPZ file"
        ),
    )
    parser.add_argument(
        "--species",
        default="human",
        help="Species used for built-in CIS-BP selection (default: human)",
    )
    parser.add_argument(
        "--motifs",
        nargs="+",
        default=None,
        help="TF/motif names to scan; defaults to a curated PBMC motif panel",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=7,
        help="Minimum motif width (default: 7)",
    )
    parser.add_argument(
        "--cut-off",
        type=float,
        default=1e-4,
        help="Per-window motif match p-value cutoff (default: 1e-4)",
    )
    parser.add_argument(
        "--n-background",
        type=int,
        default=20,
        help="Number of GC/accessibility-matched background peak sets (default: 20)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Threads for motif scanning and deviations",
    )
    parser.add_argument(
        "--top-n-motifs",
        type=int,
        default=8,
        help="Motifs included in summary figures (default: 8)",
    )
    parser.add_argument(
        "--enrichment-top-n",
        type=int,
        default=20,
        help="Top enriched motifs retained per cluster (default: 20)",
    )
    parser.add_argument(
        "--gene",
        default="CEBPA",
        help="Gene used to center the default genomic track locus (default: CEBPA)",
    )
    parser.add_argument(
        "--locus",
        default=None,
        help="Explicit track locus, e.g. chr19:33250000-33350000",
    )
    parser.add_argument(
        "--force-motifs",
        action="store_true",
        help="Recompute motif matches, background peaks, and deviations",
    )
    parser.add_argument(
        "--footprint-flank",
        type=int,
        default=250,
        help="Footprint half-window around motif centers in bp (default: 250)",
    )
    parser.add_argument(
        "--footprint-bin-size",
        type=int,
        default=1,
        help="Footprint aggregation bin size in bp (default: 1)",
    )
    parser.add_argument(
        "--footprint-kmer-length",
        type=int,
        default=6,
        help="Tn5 sequence-bias k-mer length (default: 6)",
    )
    parser.add_argument(
        "--footprint-min-cells",
        type=int,
        default=25,
        help="Minimum cells per group for footprinting (default: 25)",
    )
    parser.add_argument(
        "--footprint-max-cells",
        type=int,
        default=500,
        help="Maximum cells per group for footprinting (default: 500)",
    )
    parser.add_argument(
        "--footprint-normalization",
        choices=("None", "Subtract", "Divide"),
        default="Subtract",
        help="Tn5 bias normalization method (default: Subtract)",
    )
    parser.add_argument(
        "--skip-footprints",
        action="store_true",
        help="Skip motif footprinting even when a fragments file is available",
    )
    parser.add_argument(
        "--title",
        default="10x ATAC Pipeline Report",
        help="Title used for the HTML report",
    )
    return parser


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    groupby: str = "Clusters",
    embedding_key: str = "X_umap",
    motif_set: str | Path = DEFAULT_MOTIF_SET,
    species: str = "human",
    motif_names: Sequence[str] | None = None,
    width: int = 7,
    cut_off: float = 1e-4,
    n_background: int = 20,
    threads: int | None = None,
    top_n_motifs: int = 8,
    enrichment_top_n: int = 20,
    gene: str = "CEBPA",
    locus: str | None = None,
    force_motifs: bool = False,
    footprint_flank: int = 250,
    footprint_bin_size: int = 1,
    footprint_kmer_length: int = 6,
    footprint_min_cells: int = 25,
    footprint_max_cells: int = 500,
    footprint_normalization: str = "Subtract",
    skip_footprints: bool = False,
    title: str = "10x ATAC Pipeline Report",
) -> dict[str, Any]:
    """Run motif analysis, cell-level summaries, figures, report, and manifest."""
    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")
    if width < 1 or n_background < 1 or top_n_motifs < 1:
        raise ValueError("width, n_background, and top_n_motifs must be positive")
    if cut_off is not None and not 0.0 < cut_off < 1.0:
        raise ValueError("cut_off must be between 0 and 1")
    if footprint_flank < 1 or footprint_bin_size < 1:
        raise ValueError("footprint_flank and footprint_bin_size must be positive")
    if not 1 <= footprint_kmer_length <= 8:
        raise ValueError("footprint_kmer_length must be between 1 and 8")
    if footprint_min_cells < 1 or footprint_max_cells < footprint_min_cells:
        raise ValueError(
            "footprint_max_cells must be >= footprint_min_cells >= 1"
        )
    if footprint_normalization not in {"None", "Subtract", "Divide"}:
        raise ValueError(
            "footprint_normalization must be 'None', 'Subtract', or 'Divide'"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(input_path)
    if "X_umap" not in adata.obsm:
        from pyguanaco.reduction import add_umap
        add_umap(
                adata,
                reduced_dims="X_lsi",
                name="UMAP",
                force=True,
                verbose=True,)


    return _run_pipeline_with_data(
        adata,
        input_path=input_path,
        output_dir=output_dir,
        figure_dir=figure_dir,
        groupby=groupby,
        embedding_key=embedding_key,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        width=width,
        cut_off=cut_off,
        n_background=n_background,
        threads=threads,
        top_n_motifs=top_n_motifs,
        enrichment_top_n=enrichment_top_n,
        gene=gene,
        locus=locus,
        force_motifs=force_motifs,
        footprint_flank=footprint_flank,
        footprint_bin_size=footprint_bin_size,
        footprint_kmer_length=footprint_kmer_length,
        footprint_min_cells=footprint_min_cells,
        footprint_max_cells=footprint_max_cells,
        footprint_normalization=footprint_normalization,
        skip_footprints=skip_footprints,
        title=title,
        started=started,
    )


def _run_pipeline_with_data(
    adata: ad.AnnData,
    *,
    input_path: Path,
    output_dir: Path,
    figure_dir: Path,
    groupby: str,
    embedding_key: str,
    motif_set: str | Path,
    species: str,
    motif_names: Sequence[str] | None,
    width: int,
    cut_off: float | None,
    n_background: int,
    threads: int | None,
    top_n_motifs: int,
    enrichment_top_n: int,
    gene: str,
    locus: str | None,
    force_motifs: bool,
    footprint_flank: int,
    footprint_bin_size: int,
    footprint_kmer_length: int,
    footprint_min_cells: int,
    footprint_max_cells: int,
    footprint_normalization: str,
    skip_footprints: bool,
    title: str,
    started: float,
) -> dict[str, Any]:
    view = SingleCellView(adata, embedding_key=embedding_key)
    if not view.obs_names.is_unique:
        raise ValueError("Observation names must be unique")
    if groupby not in view.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")
    if view.peak_coordinates() is None:
        raise ValueError(
            "ATAC H5AD must contain peak coordinates in var: chrom/start/end"
        )
    _ = view.embedding
    group_series = view.obs[groupby]
    if group_series.isna().any():
        raise ValueError(f"obs[{groupby!r}] contains missing values")
    group_order = _observed_levels(group_series)
    if len(group_order) < 2:
        raise ValueError(f"obs[{groupby!r}] must contain at least two groups")
    fasta_path = _require_genome_fasta(adata)

    custom_motif_source = Path(str(motif_set)).expanduser().exists()
    requested_motifs = (
        list(motif_names)
        if motif_names is not None
        else (None if custom_motif_source else list(DEFAULT_MOTIFS))
    )
    if force_motifs or "Motif_matches" not in adata.varm:
        add_motif_annotations(
            adata,
            motif_set=str(motif_set),
            name="Motif",
            species=species,
            motif_names=requested_motifs,
            width=width,
            cut_off=cut_off,
            genome_fasta=str(fasta_path),
            threads=threads,
            force=True,
            verbose=False,
        )
    annotation = get_peak_annotation(adata, "Motif")
    resolved_motifs = annotation["motif_names"]
    if not resolved_motifs:
        raise ValueError("No motif annotation was produced")
    matches = get_matches(adata, "Motif")

    existing_background = adata.uns.get("background_peaks")
    background_needs_update = (
        force_motifs
        or existing_background is None
        or np.asarray(existing_background).shape
        != (adata.n_vars, n_background)
    )
    add_bgd_peaks(
        adata,
        genome_fasta=str(fasta_path),
        n_iterations=n_background,
        force=background_needs_update,
        verbose=False,
    )
    saved_deviation_names = adata.uns.get("MotifMatrix_names")
    deviations_need_update = (
        force_motifs
        or "MotifMatrix_z" not in adata.obsm
        or "MotifMatrix_deviations" not in adata.obsm
        or saved_deviation_names is None
        or list(saved_deviation_names) != list(resolved_motifs)
    )
    add_deviations_matrix(
        adata,
        peak_annotation="Motif",
        matrix_name="MotifMatrix",
        force=deviations_need_update,
        threads=threads,
        verbose=False,
    )

    enrichment = motif_group_enrichment(
        adata,
        groupby=groupby,
        peak_annotation="Motif",
        top_n=enrichment_top_n,
    )
    variable_motifs = get_var_deviations(adata, plot=False)
    zscores = get_motif_deviations(adata, assay="z")
    if not isinstance(variable_motifs, pd.DataFrame):
        raise TypeError("get_var_deviations(plot=False) must return a DataFrame")
    top_motifs = variable_motifs["name"].head(top_n_motifs).astype(str).tolist()
    if not top_motifs:
        raise ValueError("No variable motifs were available for plotting")
    focus_motif = top_motifs[0]

    cluster_summary = _cluster_summary(group_series, group_order)
    cluster_summary_path = output_dir / "cluster_summary.csv"
    cluster_summary.to_csv(cluster_summary_path, index=False)

    cluster_qc = _cluster_qc_summary(view.obs, groupby, group_order)
    cluster_qc_path = output_dir / "cluster_qc_summary.csv"
    cluster_qc.to_csv(cluster_qc_path, index=False)

    variable_motifs_path = output_dir / "top_variable_motifs.csv"
    variable_motifs.to_csv(variable_motifs_path, index=False)

    deviations_path = output_dir / "motif_deviation_z.csv"
    zscores.to_csv(deviations_path, index=True, index_label="cell_id")

    motif_cluster_means = zscores.groupby(group_series, observed=True).mean().T
    motif_cluster_means.index.name = "motif"
    motif_cluster_means_path = output_dir / "motif_cluster_means.csv"
    motif_cluster_means.to_csv(motif_cluster_means_path)

    enrichment_path = output_dir / "motif_cluster_enrichment.csv"
    enrichment.to_csv(enrichment_path, index=False)

    top_values = zscores[focus_motif].to_numpy(dtype=float)
    finite_mask = np.isfinite(top_values) & group_series.notna().to_numpy()
    valid_values = top_values[finite_mask]
    valid_groups = group_series.to_numpy()[finite_mask]
    if valid_values.size and np.unique(valid_values).size > 1:
        kruskal_result = run_test(valid_values, valid_groups, mode="mode1")
    else:
        kruskal_result = StatResult(
            mode="mode1",
            test="Kruskal-Wallis",
            statistic=0.0,
            pvalue=1.0,
            pvalue_corrected=1.0,
            n_obs=int(valid_values.size),
            metadata={"note": "constant motif activity"},
        )
    violin_groups = _select_violin_groups(group_order, group_series)
    if valid_values.size and np.unique(valid_values).size > 1:
        pairwise_results = pairwise_tests(
            valid_values,
            valid_groups,
            group_order=violin_groups,
            correction="holm",
        )
    else:
        pairwise_results = []
    pairwise_path = output_dir / "top_motif_pairwise_statistics.csv"
    _pairwise_table(pairwise_results).to_csv(pairwise_path, index=False)
    statistics_path = output_dir / "top_motif_statistics.json"
    export_stats({"kruskal_wallis": kruskal_result}, statistics_path)

    peak_type_path: Path | None = None
    if "peak_type" in adata.var:
        peak_types = (
            adata.var["peak_type"]
            .value_counts(dropna=False)
            .rename_axis("peak_type")
            .reset_index(name="n_peaks")
        )
        peak_type_path = output_dir / "peak_type_summary.csv"
        peak_types.to_csv(peak_type_path, index=False)

    lsi_variance_path: Path | None = None
    if "LSA_variance" in adata.uns:
        lsi_variance = adata.uns["LSA_variance"]
        if not isinstance(lsi_variance, pd.DataFrame):
            lsi_variance = pd.DataFrame(lsi_variance)
        lsi_variance_path = output_dir / "lsi_variance.csv"
        lsi_variance.to_csv(lsi_variance_path, index=False)

    motif_adata = ad.AnnData(
        X=zscores[top_motifs].to_numpy(dtype=np.float32),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=pd.Index(top_motifs, name=None)),
    )
    motif_view = SingleCellView(motif_adata)
    qc_metric = _select_qc_metric(view.obs)

    embedding_clusters_figure = plot_embedding(
        view,
        groupby,
        cmap="pyguanaco_discrete_01",
        title=f"{embedding_key}: {groupby}",
    )
    embedding_qc_figure = plot_embedding(
        view,
        qc_metric,
        cmap="pyguanaco_continuous",
        title=f"{embedding_key}: {qc_metric}",
    )
    focus_vector = pd.Series(
        zscores[focus_motif].to_numpy(),
        index=adata.obs_names,
        name=focus_motif,
    )
    embedding_motif_figure = plot_embedding(
        view,
        focus_vector,
        cmap="pyguanaco_zscore",
        title=f"{embedding_key}: {focus_motif} motif activity",
    )
    motif_dot_figure = plot_dot(
        motif_view,
        top_motifs,
        groupby,
        scale_by="gene",
        dot_scale="sqrt",
        color_clip=2.5,
        show_values=True,
        group_order=group_order,
        title=f"{groupby}: top motif activity",
    )
    motif_matrix_figure = plot_matrix(
        motif_view,
        top_motifs,
        groupby,
        scale_by="gene",
        color_clip=2.5,
        group_order=group_order,
        title=f"{groupby}: motif activity matrix",
    )
    motif_violin_figure = plot_violin(
        motif_view,
        focus_motif,
        groupby,
        group_order=violin_groups,
        stats_mode="mode1",
        correction="holm",
        title=f"{focus_motif} motif activity by {groupby}",
    )

    locus_text = _resolve_locus(adata, locus=locus, gene=gene)
    attach_motif_positions(
        adata,
        name="Motif",
        motifs=top_motifs[:2],
        genome_fasta=str(fasta_path),
        force=True,
    )
    track_view = SingleCellView(adata, embedding_key=embedding_key)
    track_figure = plot_track(
        track_view,
        locus_text,
        groupby=groupby,
        title=f"ATAC accessibility at {locus_text}",
    )
    overview_figure = stack(
        [
            embedding_clusters_figure,
            embedding_motif_figure,
            motif_dot_figure,
            motif_violin_figure,
        ],
        ncols=2,
        shared_legend=True,
        title="pyGuanaco ATAC analysis overview",
    )
    module_results = _run_analysis_modules(
        adata,
        output_dir=output_dir,
        groupby=groupby,
        group_order=group_order,
        embedding_key=embedding_key,
        top_motifs=top_motifs,
        focus_motif=focus_motif,
        fasta_path=fasta_path,
        footprint_flank=footprint_flank,
        footprint_bin_size=footprint_bin_size,
        footprint_kmer_length=footprint_kmer_length,
        footprint_min_cells=footprint_min_cells,
        footprint_max_cells=footprint_max_cells,
        footprint_normalization=footprint_normalization,
        skip_footprints=skip_footprints,
    )
    module_table_paths: dict[str, Path] = {}
    for filename, table in module_results["tables"].items():
        if table is None:
            continue
        path = output_dir / filename
        table.to_csv(path, index=False)
        module_table_paths[filename] = path

    figure_files = {
        "embedding_clusters.png": embedding_clusters_figure,
        "embedding_qc.png": embedding_qc_figure,
        "embedding_motif.png": embedding_motif_figure,
        "motif_dotplot.png": motif_dot_figure,
        "motif_matrix.png": motif_matrix_figure,
        "motif_violin.png": motif_violin_figure,
        "track_locus.png": track_figure,
        "overview_combined.png": overview_figure,
    }
    figure_files.update(module_results["figures"])
    for filename, figure in figure_files.items():
        save(
            figure,
            figure_dir / filename,
            format="png",
            include_plotlyjs=True,
        )

    report_figures = {
        f"Embedding: {groupby}": embedding_clusters_figure,
        f"Embedding: {qc_metric}": embedding_qc_figure,
        f"Embedding: {focus_motif}": embedding_motif_figure,
        "Motif activity dot plot": motif_dot_figure,
        "Motif activity matrix": motif_matrix_figure,
        f"Motif violin: {focus_motif}": motif_violin_figure,
        f"Genomic track: {locus_text}": track_figure,
        "Combined overview": overview_figure,
    }
    report_descriptions = {
        f"Embedding: {groupby}": f"{embedding_key} colored by {groupby}.",
        f"Embedding: {qc_metric}": f"Continuous QC coloring by {qc_metric}.",
        f"Embedding: {focus_motif}": (
            f"Single-cell chromVAR-style activity for the most variable motif, "
            f"{focus_motif}."
        ),
        "Motif activity dot plot": "Top motif activity and non-zero fraction by cluster.",
        "Motif activity matrix": "Cluster-by-motif mean activity matrix.",
        f"Motif violin: {focus_motif}": (
            f"{focus_motif} activity across representative clusters with "
            "Holm-corrected pairwise annotations."
        ),
        f"Genomic track: {locus_text}": (
            "Cluster-level peak accessibility with motif sites and GTF gene models."
        ),
        "Combined overview": "A 2x2 composition of cluster, motif, and violin views.",
    }
    for label, filename, description in module_results["report_entries"]:
        report_figures[label] = figure_files[filename]
        report_descriptions[label] = description
    report_path = output_dir / "report.png"
    write_report(
        report_path,
        report_figures,
        title=title,
        descriptions=report_descriptions,
        stat_results=[kruskal_result, *pairwise_results],
    )

    result_paths = [
        cluster_summary_path,
        cluster_qc_path,
        variable_motifs_path,
        deviations_path,
        motif_cluster_means_path,
        enrichment_path,
        pairwise_path,
        statistics_path,
    ]
    if peak_type_path is not None:
        result_paths.append(peak_type_path)
    if lsi_variance_path is not None:
        result_paths.append(lsi_variance_path)
    result_paths.extend(module_table_paths.values())
    result_paths.append(report_path)
    output_figures = [
        _file_record(output_dir, figure_dir / filename)
        for filename in figure_files
    ]
    output_results = [
        _file_record(output_dir, path) for path in result_paths
    ]
    manifest_path = output_dir / "pipeline_manifest.json"
    manifest = {
        "status": "success",
        "pipeline": Path(__file__).name,
        "title": title,
        "input": {
            "path": str(input_path),
            "size_bytes": input_path.stat().st_size,
        },
        "dataset": {
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "groupby": groupby,
            "n_groups": len(group_order),
            "embedding_key": embedding_key,
            "obsm": list(adata.obsm.keys()),
        },
        "parameters": {
            "motif_set": str(motif_set),
            "species": species,
            "motifs_requested": requested_motifs,
            "width": int(width),
            "cut_off": cut_off,
            "n_background": int(n_background),
            "threads": threads,
            "top_n_motifs": int(top_n_motifs),
            "enrichment_top_n": int(enrichment_top_n),
            "gene": gene,
            "locus": locus_text,
            "force_motifs": bool(force_motifs),
            "footprint_flank": int(footprint_flank),
            "footprint_bin_size": int(footprint_bin_size),
            "footprint_kmer_length": int(footprint_kmer_length),
            "footprint_min_cells": int(footprint_min_cells),
            "footprint_max_cells": int(footprint_max_cells),
            "footprint_normalization": footprint_normalization,
            "skip_footprints": bool(skip_footprints),
            "qc_metric": qc_metric,
            "violin_groups": violin_groups,
        },
        "motif_analysis": {
            "motif_set_used": annotation.get("motif_set"),
            "motif_names": resolved_motifs,
            "n_motifs": len(resolved_motifs),
            "motif_matches_nnz": int(matches.nnz),
            "top_variable_motifs": top_motifs,
            "focus_motif": focus_motif,
            "background_peaks": list(
                np.asarray(adata.uns["background_peaks"]).shape
            ),
            "deviation_shape": list(zscores.shape),
            "cluster_enrichment_rows": len(enrichment),
        },
        "statistics": {
            "focus_motif": focus_motif,
            "overall_test": kruskal_result.test,
            "overall_pvalue": _json_float(kruskal_result.pvalue),
            "pairwise_comparisons": len(pairwise_results),
        },
        "reduction_clustering": module_results["manifest"]["reduction_clustering"],
        "trajectory": module_results["manifest"]["trajectory"],
        "footprints": module_results["manifest"]["footprints"],
        "outputs": {
            "figures": output_figures,
            "results": output_results,
            "manifest": manifest_path.name,
        },
        "versions": _environment_versions(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    _print_summary(manifest, report_path, manifest_path)
    return manifest


def _run_analysis_modules(
    adata: ad.AnnData,
    *,
    output_dir: Path,
    groupby: str,
    group_order: list[Any],
    embedding_key: str,
    top_motifs: list[str],
    focus_motif: str,
    fasta_path: Path,
    footprint_flank: int,
    footprint_bin_size: int,
    footprint_kmer_length: int,
    footprint_min_cells: int,
    footprint_max_cells: int,
    footprint_normalization: str,
    skip_footprints: bool,
) -> dict[str, Any]:
    """Run the AnnData-native reduction, clustering, trajectory, and footprint modules."""
    del output_dir
    add_iterative_lsi(
        adata,
        use_matrix="PeakMatrix",
        name="PipelineLSI",
        iterations=2,
        var_features=int(adata.n_vars),
        force=True,
        verbose=False,
    )
    lsi_coordinates = np.asarray(adata.obsm["PipelineLSI"], dtype=float)
    if lsi_coordinates.shape[0] > 1:
        lsi_variance = lsi_coordinates.var(axis=0, ddof=1)
    else:
        lsi_variance = np.zeros(lsi_coordinates.shape[1], dtype=float)
    total_variance = float(lsi_variance.sum())
    if total_variance > 0:
        lsi_fraction = lsi_variance / total_variance
    else:
        lsi_fraction = np.full(
            lsi_coordinates.shape[1],
            1.0 / max(lsi_coordinates.shape[1], 1),
            dtype=float,
        )
    lsi_table = pd.DataFrame(
        {
            "component": [
                f"LSI{index + 1}" for index in range(lsi_coordinates.shape[1])
            ],
            "variance": lsi_variance,
            "fraction": lsi_fraction,
        }
    )

    add_umap(
        adata,
        reduced_dims="PipelineLSI",
        name="X_pipeline_umap",
        dims_to_use=None,
        scale_dims=None,
        cor_cutoff=0.75,
        n_neighbors=min(30, max(2, int(adata.n_obs) - 1)),
        min_dist=0.3,
        metric="cosine",
        seed=1,
        force=True,
        verbose=False,
    )
    pipeline_embedding_key = "X_pipeline_umap"

    max_clusters = min(10, max(2, len(group_order)))
    add_clusters(
        adata,
        reduced_dims="PipelineLSI",
        name="PipelineClusters",
        max_clusters=max_clusters,
        resolution=2.0,
        cor_cutoff=0.75,
        seed=1,
        force=True,
        verbose=False,
    )
    cluster_series = adata.obs["PipelineClusters"]
    cluster_order = _observed_levels(cluster_series)
    cluster_summary = _cluster_summary(cluster_series, cluster_order)
    pipeline_view = SingleCellView(adata, embedding_key=pipeline_embedding_key)
    reduction_cluster_figure = plot_embedding(
        pipeline_view,
        "PipelineClusters",
        cmap="pyguanaco_discrete_01",
        title=f"{pipeline_embedding_key}: PipelineClusters",
    )

    marker_result = get_marker_features(
        adata,
        group_by="PipelineClusters",
        use_matrix="PeakMatrix",
        bias=None,
        test_method="wilcoxon",
        max_cells=min(200, int(adata.n_obs)),
        seed=1,
        verbose=False,
    )
    marker_frames: list[pd.DataFrame] = []
    for group in marker_result["groups"]:
        frame = get_marker_genes(
            marker_result,
            str(group),
            fdr_threshold=0.1,
            log2fc_threshold=0.5,
            top_n=10,
            direction="up",
        )
        if frame.empty:
            frame = _fallback_marker_table(marker_result, str(group), top_n=5)
        if not frame.empty:
            frame.insert(0, "group", str(group))
            marker_frames.append(frame)
    marker_columns = [
        "group",
        "name",
        "seqnames",
        "Log2FC",
        "FDR",
        "Mean",
        "MeanBGD",
        "AUC",
    ]
    marker_table = (
        pd.concat(marker_frames, ignore_index=True)
        if marker_frames
        else pd.DataFrame(columns=marker_columns)
    )
    marker_features = (
        marker_table["name"].astype(str).drop_duplicates().tolist()
        if not marker_table.empty
        else []
    )
    if len(marker_features) < 2:
        for feature in _top_variable_peak_names(adata, n=10):
            if feature not in marker_features:
                marker_features.append(feature)
            if len(marker_features) >= 10:
                break
    marker_dot_figure = plot_dot(
        SingleCellView(adata),
        marker_features[:50],
        "PipelineClusters",
        scale_by="gene",
        dot_scale="sqrt",
        color_clip=2.5,
        show_values=True,
        group_order=cluster_order,
        title="Peak markers by PipelineClusters",
    )

    trajectory_groupby = (
        "PipelineClusters" if len(cluster_order) >= 2 else groupby
    )
    trajectory_groups = (
        cluster_order
        if trajectory_groupby == "PipelineClusters"
        else group_order
    )
    trajectory_order = _order_groups_by_embedding(
        adata.obs[trajectory_groupby],
        trajectory_groups,
        np.asarray(adata.obsm[pipeline_embedding_key], dtype=float),
    )
    add_trajectory(
        adata,
        name="PipelineTrajectory",
        trajectory=[str(group) for group in trajectory_order],
        group_by=trajectory_groupby,
        embedding=pipeline_embedding_key,
        use_all=True,
        force=True,
        verbose=False,
    )
    trajectory_features = [
        f"z:{motif}" for motif in top_motifs[: max(1, min(8, len(top_motifs)))]
    ]
    trajectory_matrix = get_trajectory(
        adata,
        name="PipelineTrajectory",
        use_matrix="MotifMatrix",
        features=trajectory_features,
        log2_norm=False,
        smooth_window=min(11, max(1, int(adata.n_obs // 2))),
        verbose=False,
    )
    trajectory_figure = plot_trajectory(
        adata,
        trajectory="PipelineTrajectory",
        embedding=pipeline_embedding_key,
        color_by="MotifMatrix",
        name=focus_motif,
        log2_norm=False,
        title=f"PipelineTrajectory: {focus_motif}",
    )
    heatmap_bins = min(100, max(2, int(adata.n_obs // 2)))
    trajectory_heatmap_figure = plot_trajectory_heatmap(
        trajectory_matrix,
        max_bins=heatmap_bins,
        var_cut_off=0,
        title="PipelineTrajectory motif profile",
    )
    trajectory_heatmap_table = plot_trajectory_heatmap(
        trajectory_matrix,
        max_bins=heatmap_bins,
        var_cut_off=0,
        return_mat=True,
    )
    trajectory_heatmap_table.index.name = "feature"
    trajectory_heatmap_table = trajectory_heatmap_table.reset_index()
    pseudotime_table = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "PipelineTrajectory": np.asarray(
                adata.obs["PipelineTrajectory"], dtype=float
            ),
            trajectory_groupby: adata.obs[trajectory_groupby].astype(str).to_numpy(),
        }
    )
    if (
        trajectory_groupby != "PipelineClusters"
        and "PipelineClusters" in adata.obs
    ):
        pseudotime_table["PipelineClusters"] = (
            adata.obs["PipelineClusters"].astype(str).to_numpy()
        )

    footprints_figure: Any | None = None
    footprints_table: pd.DataFrame | None = None
    footprints_manifest: dict[str, Any]
    fragments_value = adata.uns.get("fragments_path")
    fragments_path = (
        Path(str(fragments_value)).expanduser()
        if fragments_value is not None
        else None
    )
    if skip_footprints:
        footprints_manifest = {
            "status": "skipped",
            "reason": "disabled by --skip-footprints",
        }
    elif fragments_path is None or not fragments_path.exists():
        footprints_manifest = {
            "status": "skipped",
            "reason": "fragments_path is not available",
        }
    else:
        footprint_motifs = list(top_motifs)
        add_footprints(
            adata,
            motifs=footprint_motifs,
            group_by=groupby,
            flank=footprint_flank,
            bin_size=footprint_bin_size,
            fragments_path=fragments_path,
            genome_fasta=fasta_path,
            peak_annotation="Motif",
            kmer_length=footprint_kmer_length,
            min_cells=footprint_min_cells,
            max_cells=footprint_max_cells,
            normalization=footprint_normalization,
            flank_norm=min(50, footprint_flank),
            name="Footprints",
            force=True,
            verbose=False,
        )
        footprint_result = get_footprints(
            adata,
            motifs=footprint_motifs,
            name="Footprints",
        )
        footprints_table = _footprints_table(footprint_result)
        footprints_figure = plot_footprints(
            adata,
            motifs=footprint_motifs,
            norm_method=footprint_normalization,
            name="Footprints",
            title="Motif footprints with Tn5 bias correction",
        )
        footprints_manifest = {
            "status": "success",
            "name": "Footprints",
            "motifs": footprint_motifs,
            "groups": footprint_result["groups"],
            "n_positions": int(len(footprint_result["x"])),
            "normalization": footprint_normalization,
            "fragments_path": str(fragments_path),
        }

    tables: dict[str, pd.DataFrame | None] = {
        "pipeline_lsi_variance.csv": lsi_table,
        "pipeline_cluster_summary.csv": cluster_summary,
        "peak_markers.csv": marker_table,
        "trajectory_pseudotime.csv": pseudotime_table,
        "trajectory_heatmap.csv": trajectory_heatmap_table,
        "motif_footprints.csv": footprints_table,
    }
    figures: dict[str, Any] = {
        "pipeline_reduction_clusters.png": reduction_cluster_figure,
        "peak_marker_dotplot.png": marker_dot_figure,
        "trajectory_embedding.png": trajectory_figure,
        "trajectory_heatmap.png": trajectory_heatmap_figure,
    }
    report_entries = [
        (
            "Pipeline reduction and clusters",
            "pipeline_reduction_clusters.png",
            "New IterativeLSI + UMAP embedding colored by graph clusters.",
        ),
        (
            "Peak marker dot plot",
            "peak_marker_dotplot.png",
            "Top peak markers across PipelineClusters.",
        ),
        (
            "Pipeline trajectory",
            "trajectory_embedding.png",
            "Supervised pseudotime on the pipeline embedding.",
        ),
        (
            "Pipeline trajectory profile",
            "trajectory_heatmap.png",
            "Top-variable motif activity along the inferred trajectory.",
        ),
    ]
    if footprints_figure is not None:
        figures["motif_footprints.png"] = footprints_figure
        report_entries.append(
            (
                "Motif footprints",
                "motif_footprints.png",
                "Strand-aware Tn5 insertion profiles with sequence-bias normalization.",
            )
        )
    return {
        "tables": tables,
        "figures": figures,
        "report_entries": report_entries,
        "manifest": {
            "reduction_clustering": {
                "status": "success",
                "lsi_name": "PipelineLSI",
                "lsi_shape": list(lsi_coordinates.shape),
                "embedding_key": pipeline_embedding_key,
                "embedding_method": "UMAP",
                "baseline_embedding_key": embedding_key,
                "lsi_selected_features": int(
                    np.asarray(adata.uns["PipelineLSI_feature_selection"]).size
                ),
                "depth_correlation_cutoff": 0.75,
                "cluster_name": "PipelineClusters",
                "n_clusters": len(cluster_order),
                "marker_rows": int(len(marker_table)),
            },
            "trajectory": {
                "status": "success",
                "name": "PipelineTrajectory",
                "embedding_key": pipeline_embedding_key,
                "group_by": trajectory_groupby,
                "ordered_groups": [str(group) for group in trajectory_order],
                "n_assigned": int(adata.obs["PipelineTrajectory"].notna().sum()),
                "n_features": int(trajectory_matrix.n_features),
            },
            "footprints": footprints_manifest,
        },
    }


def _top_variable_peak_names(adata: ad.AnnData, *, n: int) -> list[str]:
    matrix = adata.X
    if sparse.issparse(matrix):
        means = np.asarray(matrix.mean(axis=0)).ravel()
        mean_squares = np.asarray(matrix.multiply(matrix).mean(axis=0)).ravel()
        variance = np.maximum(mean_squares - means**2, 0.0)
    else:
        variance = np.var(np.asarray(matrix, dtype=float), axis=0)
    order = np.argsort(variance)[::-1][: max(1, int(n))]
    return adata.var_names[order].astype(str).tolist()


def _order_groups_by_embedding(
    group_series: pd.Series,
    groups: list[Any],
    embedding: np.ndarray,
) -> list[Any]:
    labels = group_series.astype(str).to_numpy()
    coordinates = np.asarray(embedding, dtype=float)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    scores: list[float] = []
    for group in groups:
        mask = labels == str(group)
        if mask.any():
            scores.append(float(np.nanmean(coordinates[mask, 0])))
        else:
            scores.append(float("inf"))
    return [groups[index] for index in np.argsort(scores, kind="stable")]


def _fallback_marker_table(
    marker_result: dict[str, Any],
    group: str,
    *,
    top_n: int,
) -> pd.DataFrame:
    if group not in marker_result["groups"]:
        return pd.DataFrame()
    group_index = marker_result["groups"].index(group)
    features = marker_result["features"]
    assays = marker_result["assays"]
    mean_diff = np.asarray(assays["MeanDiff"])[:, group_index]
    order = np.argsort(mean_diff)[::-1][: max(1, int(top_n))]
    return pd.DataFrame(
        {
            "name": np.asarray(features["name"], dtype=str)[order],
            "seqnames": np.asarray(features["seqnames"], dtype=str)[order],
            "Log2FC": np.asarray(assays["Log2FC"])[order, group_index],
            "FDR": np.asarray(assays["FDR"])[order, group_index],
            "Mean": np.asarray(assays["Mean"])[order, group_index],
            "MeanBGD": np.asarray(assays["MeanBGD"])[order, group_index],
            "AUC": np.asarray(assays["AUC"])[order, group_index],
        }
    )


def _footprints_table(result: dict[str, Any]) -> pd.DataFrame:
    motifs = [str(value) for value in result["motifs"]]
    groups = [str(value) for value in result["groups"]]
    positions = np.asarray(result["x"], dtype=np.int64)
    raw = np.asarray(result["raw"], dtype=float)
    bias = np.asarray(result["bias"], dtype=float)
    normalized = np.asarray(result["normalized"], dtype=float)
    frames: list[pd.DataFrame] = []
    for motif_index, motif in enumerate(motifs):
        for group_index, group in enumerate(groups):
            frames.append(
                pd.DataFrame(
                    {
                        "motif": motif,
                        "group": group,
                        "position": positions,
                        "raw": raw[motif_index, group_index],
                        "bias": bias[motif_index, group_index],
                        "normalized": normalized[motif_index, group_index],
                    }
                )
            )
    if not frames:
        return pd.DataFrame(
            columns=["motif", "group", "position", "raw", "bias", "normalized"]
        )
    return pd.concat(frames, ignore_index=True)


def _require_genome_fasta(adata: ad.AnnData) -> Path:
    genome = adata.uns.get("genome", {})
    fasta = genome.get("fasta") if isinstance(genome, dict) else None
    if fasta is None:
        raise ValueError(
            "Motif analysis requires adata.uns['genome']['fasta']"
        )
    path = Path(str(fasta)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Genome FASTA not found: {path}")
    return path


def _cluster_summary(
    group_series: pd.Series,
    group_order: list[Any],
) -> pd.DataFrame:
    n_cells = len(group_series)
    counts = [int((group_series == level).sum()) for level in group_order]
    return pd.DataFrame(
        {
            "group": group_order,
            "n_cells": counts,
            "fraction": [count / n_cells for count in counts],
        }
    )


def _cluster_qc_summary(
    obs: pd.DataFrame,
    groupby: str,
    group_order: list[Any],
) -> pd.DataFrame:
    metrics = [
        metric
        for metric in ("n_fragments", "n_counts", "n_peaks", "tss_fraction")
        if metric in obs
    ]
    rows: list[dict[str, Any]] = []
    labels = obs[groupby].to_numpy()
    for group in group_order:
        mask = labels == group
        row: dict[str, Any] = {
            "group": group,
            "n_cells": int(mask.sum()),
        }
        for metric in metrics:
            values = pd.to_numeric(obs.loc[mask, metric], errors="coerce")
            row[f"{metric}_mean"] = _json_float(values.mean())
            row[f"{metric}_median"] = _json_float(values.median())
        rows.append(row)
    return pd.DataFrame(rows)


def _select_qc_metric(obs: pd.DataFrame) -> str:
    for metric in ("n_fragments", "n_counts", "n_peaks", "tss_fraction"):
        if metric in obs and pd.api.types.is_numeric_dtype(obs[metric].dtype):
            return metric
    for column in obs.columns:
        if pd.api.types.is_numeric_dtype(obs[column].dtype):
            return str(column)
    raise ValueError("No numeric QC metric is available in obs")


def _select_violin_groups(
    group_order: list[Any],
    group_series: pd.Series,
) -> list[Any]:
    counts = group_series.value_counts()
    ranked = sorted(
        group_order,
        key=lambda group: (-int(counts.get(group, 0)), str(group)),
    )
    return ranked[: min(4, len(ranked))]


def _resolve_locus(
    adata: ad.AnnData,
    *,
    locus: str | None,
    gene: str,
) -> str:
    if locus:
        return str(locus)
    gene_table = adata.uns.get("gene_annotation")
    chrom: str | None = None
    target_tss: int | None = None
    if isinstance(gene_table, pd.DataFrame) and "gene_name" in gene_table:
        matches = gene_table.loc[gene_table["gene_name"].astype(str) == str(gene)]
        if not matches.empty:
            row = matches.iloc[0]
            chrom = str(row["chrom"])
            target_tss = int(row["tss"])
    if chrom is None or chrom not in set(adata.var["chrom"].astype(str)):
        chrom = str(adata.var["chrom"].value_counts().idxmax())
    coordinates = adata.var.loc[adata.var["chrom"].astype(str) == chrom]
    midpoints = (
        coordinates["start"].to_numpy(dtype=np.int64)
        + coordinates["end"].to_numpy(dtype=np.int64)
    ) // 2
    if midpoints.size == 0:
        start, end = 0, 100_000
    else:
        if target_tss is not None:
            if np.any(np.abs(midpoints - target_tss) <= 50_000):
                center = target_tss
            else:
                center = int(midpoints[np.argmin(np.abs(midpoints - target_tss))])
        else:
            center = int(np.median(midpoints))
        start = max(0, center - 50_000)
        end = center + 50_000
    return f"{chrom}:{start}-{end}"


def _pairwise_table(results: Sequence[StatResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        if result.comparison is None:
            continue
        first, second = result.comparison
        rows.append(
            {
                "comparison": f"{first} vs {second}",
                "test": result.test,
                "statistic": result.statistic,
                "pvalue": result.pvalue,
                "pvalue_corrected": result.pvalue_corrected,
                "effect_size": result.effect_size,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "comparison",
            "test",
            "statistic",
            "pvalue",
            "pvalue_corrected",
            "effect_size",
        ],
    )


def _observed_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


def _file_record(base: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(base).as_posix(),
        "bytes": path.stat().st_size,
    }


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _environment_versions() -> dict[str, str]:
    packages = ("anndata", "numpy", "pandas", "plotly")
    versions = {
        "python": platform.python_version(),
        "pyguanaco": pyguanaco.__version__,
    }
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _print_summary(
    manifest: dict[str, Any],
    report_path: Path,
    manifest_path: Path,
) -> None:
    dataset = manifest["dataset"]
    motif = manifest["motif_analysis"]
    outputs = manifest["outputs"]
    print(
        f"Loaded {dataset['n_obs']} cells x {dataset['n_vars']} peaks; "
        f"{dataset['n_groups']} groups in {dataset['groupby']!r}"
    )
    print(
        f"Motifs: {motif['n_motifs']} scanned; {motif['motif_matches_nnz']} "
        "peak-motif matches"
    )
    print(f"Focus motif: {motif['focus_motif']}")
    print(f"Track locus: {manifest['parameters']['locus']}")
    print(f"Wrote {len(outputs['figures'])} figures to {report_path.parent / 'figures'}")
    print(f"Wrote {len(outputs['results'])} result files to {report_path.parent}")
    print(f"Report: {report_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Runtime: {manifest['runtime_seconds']:.3f}s")
    print("Pipeline completed successfully.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(
        args.input,
        args.output_dir,
        groupby=args.groupby,
        embedding_key=args.embedding_key,
        motif_set=args.motif_set,
        species=args.species,
        motif_names=args.motifs,
        width=args.width,
        cut_off=args.cut_off,
        n_background=args.n_background,
        threads=args.threads,
        top_n_motifs=args.top_n_motifs,
        enrichment_top_n=args.enrichment_top_n,
        gene=args.gene,
        locus=args.locus,
        force_motifs=args.force_motifs,
        footprint_flank=args.footprint_flank,
        footprint_bin_size=args.footprint_bin_size,
        footprint_kmer_length=args.footprint_kmer_length,
        footprint_min_cells=args.footprint_min_cells,
        footprint_max_cells=args.footprint_max_cells,
        footprint_normalization=args.footprint_normalization,
        skip_footprints=args.skip_footprints,
        title=args.title,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
