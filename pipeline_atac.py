#!/usr/bin/env python3
"""Run the unified scATAC, RNA-integration, DE, plotting, and report workflow."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
import warnings
from collections.abc import Mapping, Sequence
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
    add_gene_integration_matrix,
    add_gene_score_matrix,
    add_impute_weights,
    export_stats,
    get_gene_names,
    identify_positive_tf_regulators,
    marker_heatmap,
    pairwise_tests,
    plot_browser_track,
    plot_dot,
    plot_embedding,
    plot_embedding_comparison,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_fragment_sizes,
    plot_groups,
    plot_marker_heatmap,
    plot_matrix,
    plot_motif_enrich_heatmap,
    plot_sequence_logo,
    plot_tf_regulators,
    plot_track,
    plot_tss_enrichment,
    plot_var_deviations,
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
    FootprintingError,
    add_bgd_peaks,
    add_deviations_matrix,
    add_footprints,
    add_motif_annotations,
    annotate_peak_genes,
    annotate_peak_table,
    attach_motif_positions,
    get_footprints,
    get_matches,
    get_motif_deviations,
    get_motif_pwm_matrix,
    get_peak_annotation,
    get_var_deviations,
    motif_group_enrichment,
    peak_anno_enrichment,
    plot_footprints,
)
from pyguanaco.matrices.genescores import (
    ARCHR_EXCLUDED_CHROMOSOMES,
    ARCHR_GENE_TYPES,
)
from pyguanaco.reduction import add_harmony, add_iterative_lsi, add_umap
from pyguanaco.trajectory import (
    add_trajectory,
    get_trajectory,
    plot_trajectory,
    plot_trajectory_heatmap,
)

DEFAULT_INPUT = Path("testdata/atac/UVR-17-Q-ATAC.h5ad")
DEFAULT_OUTPUT = Path("output/atac/pipeline")
DEFAULT_RNA_INPUT = Path("testdata/pbmc3k_refdata.h5ad")
DEFAULT_MOTIF_SET = "cisbp"
CURATED_PBMC_MOTIFS = (
    "GATA1",
    "CEBPA",
    "SPI1",
    "PAX5",
    "IRF4",
    "STAT1",
    "NFKB1",
    "EBF1",
)
DEFAULT_MOTIFS = CURATED_PBMC_MOTIFS


def _resolve_requested_motifs(
    motif_names: Sequence[str] | None,
    *,
    motif_panel: str = "all",
) -> list[str] | None:
    """Resolve an explicit motif filter, curated panel, or full database scan."""
    if motif_panel not in {"all", "curated"}:
        raise ValueError("motif_panel must be 'all' or 'curated'")
    if motif_names is not None:
        names = [
            str(name).strip()
            for name in motif_names
            if str(name).strip()
        ]
        if not names:
            raise ValueError("motif_names must contain at least one name")
        return names
    if motif_panel == "curated":
        return list(CURATED_PBMC_MOTIFS)
    return None


def _motif_request_signature(
    *,
    motif_set: str | Path,
    species: str,
    width: int,
    cut_off: float | None,
    requested_motifs: Sequence[str] | None,
) -> dict[str, Any]:
    source = Path(str(motif_set)).expanduser()
    if source.is_file():
        stat = source.stat()
        source_signature: dict[str, Any] = {
            "kind": "file",
            "path": str(source.resolve()),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    else:
        source_signature = {
            "kind": "builtin",
            "name": str(motif_set),
            "species": str(species),
        }
    names = (
        None
        if requested_motifs is None
        else sorted({str(name) for name in requested_motifs})
    )
    return {
        "source": source_signature,
        "width": int(width),
        "cut_off": None if cut_off is None else float(cut_off),
        "motif_names": names,
    }


def _motif_annotation_matches_request(
    adata: ad.AnnData,
    signature: Mapping[str, Any],
) -> bool:
    if "Motif_matches" not in adata.varm:
        return False
    params = adata.uns.get("Motif_motif_params")
    if not isinstance(params, Mapping):
        return False
    return params.get("pipeline_signature") == dict(signature)


def _ensure_motif_annotation(
    adata: ad.AnnData,
    *,
    motif_set: str | Path,
    species: str,
    motif_names: Sequence[str] | None,
    motif_panel: str,
    width: int,
    cut_off: float | None,
    genome_fasta: str | Path,
    force_motifs: bool,
    threads: int | None,
    verbose: bool,
) -> tuple[dict[str, Any], bool]:
    requested = _resolve_requested_motifs(
        motif_names,
        motif_panel=motif_panel,
    )
    signature = _motif_request_signature(
        motif_set=motif_set,
        species=species,
        width=width,
        cut_off=cut_off,
        requested_motifs=requested,
    )
    refreshed = bool(force_motifs) or not _motif_annotation_matches_request(
        adata,
        signature,
    )
    if refreshed:
        add_motif_annotations(
            adata,
            motif_set=str(motif_set),
            name="Motif",
            species=species,
            motif_names=requested,
            width=width,
            cut_off=cut_off,
            genome_fasta=str(genome_fasta),
            threads=threads,
            force=True,
            verbose=verbose,
        )
        params = dict(adata.uns.get("Motif_motif_params", {}))
        params["pipeline_signature"] = signature
        adata.uns["Motif_motif_params"] = params
    annotation = get_peak_annotation(adata, "Motif")
    if not annotation["motif_names"]:
        raise ValueError("No motif annotation was produced")
    return annotation, refreshed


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
        "--rna-input",
        type=Path,
        default=DEFAULT_RNA_INPUT,
        help=(
            "scRNA reference AnnData H5AD for cross-platform integration "
            f"(default: {DEFAULT_RNA_INPUT})"
        ),
    )
    parser.add_argument(
        "--rna-groupby",
        default="agg",
        help="RNA observation grouping column for predictedGroup (default: agg)",
    )
    parser.add_argument(
        "--skip-integration",
        action="store_true",
        help="Skip scATAC-scRNA GeneIntegrationMatrix construction",
    )
    parser.add_argument(
        "--integration-n-genes",
        type=int,
        default=2000,
        help="Number of RNA variable genes used for CCA integration (default: 2000)",
    )
    parser.add_argument(
        "--integration-markers",
        nargs="+",
        default=None,
        help="Genes shown in GeneScore vs GeneIntegrationMatrix UMAP comparisons",
    )
    parser.add_argument(
        "--top-n-markers",
        type=int,
        default=10,
        help="Top markers retained per cell group for differential analysis (default: 10)",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=200,
        help="Maximum cells sampled per group for differential analysis (default: 200)",
    )
    parser.add_argument(
        "--include-fragment-plots",
        action="store_true",
        help="Also plot fragment-size and TSS-enrichment QC figures",
    )
    parser.add_argument(
        "--browser-min-cells",
        type=int,
        default=25,
        help="Minimum cells per group for plotBrowserTrack (default: 25)",
    )
    parser.add_argument(
        "--browser-tile-size",
        type=int,
        default=250,
        help="Tile size in bp for plotBrowserTrack coverage tracks (default: 250)",
    )
    parser.add_argument(
        "--h5ad-output",
        type=Path,
        default=None,
        help="Final H5AD path (default: <output-dir>/pipeline_atac.h5ad)",
    )
    parser.add_argument(
        "--figure-format",
        choices=("png", "svg", "pdf", "html"),
        default="png",
        help=(
            "Figure output format (default: png). Use html when headless "
            "Kaleido static export is unavailable."
        ),
    )
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Recompute obsm['X_lsi'] and obsm['X_umap'] even when they "
            "already exist"
        ),
    )
    parser.add_argument(
        "--run-harmony",
        action="store_true",
        help=(
            "Run ArchR-aligned Harmony correction on X_lsi using "
            "--batch-column when multiple batches are present"
        ),
    )
    parser.add_argument(
        "--batch-column",
        "--batch_column",
        default="sample",
        help=(
            "Observation column containing batch labels for Harmony "
            "(default: sample)"
        ),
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
        help=(
            "Optional TF/motif names to scan. When omitted, "
            "--motif-panel controls whether the full database or the "
            "curated PBMC panel is used"
        ),
    )
    parser.add_argument(
        "--motif-panel",
        choices=("all", "curated"),
        default="all",
        help=(
            "Motif panel when --motifs is omitted: scan all available "
            "motifs (default) or the 8-TF PBMC panel"
        ),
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


def _clear_legacy_pipeline_reductions(adata: ad.AnnData) -> None:
    """Remove the deprecated PipelineLSI/X_pipeline_umap outputs."""
    for key in ("PipelineLSI", "X_pipeline_umap"):
        if key in adata.obsm:
            del adata.obsm[key]
    for key in list(adata.uns.keys()):
        if key.startswith(("PipelineLSI", "X_pipeline_umap")):
            del adata.uns[key]


def _ensure_lsi_umap(
    adata: ad.AnnData,
    *,
    force: bool = False,
    seed: int = 1,
    threads: int | None = None,
    verbose: bool = True,
    run_harmony: bool = False,
    batch_column: str = "sample",
) -> dict[str, Any]:
    """Compute ArchR-aligned X_lsi, optional Harmony, and X_umap."""
    _clear_legacy_pipeline_reductions(adata)
    if force or "X_lsi" not in adata.obsm:
        add_iterative_lsi(
            adata,
            use_matrix="PeakMatrix",
            name="X_lsi",
            iterations=2,
            var_features=25_000,
            dims_to_use=None,
            lsi_method=2,
            scale_dims_flag=True,
            cor_cutoff=0.75,
            binarize=True,
            outlier_quantiles=(0.02, 0.98),
            filter_bias=True,
            sample_cells_pre=10_000,
            project_cells_pre=False,
            sample_cells_final=None,
            selection_method="var",
            scale_to=10_000,
            total_features=500_000,
            filter_quantile=0.995,
            keep_zero_lsi=False,
            seed=int(seed),
            threads=threads,
            force=True,
            verbose=verbose,
        )
    harmony_result = _ensure_pipeline_harmony(
        adata,
        run_harmony=run_harmony,
        batch_column=batch_column,
        seed=seed,
        verbose=verbose,
    )
    reduced_dims = str(harmony_result["effective_reduced_dims"])
    if force or run_harmony or "X_umap" not in adata.obsm:
        add_umap(
            adata,
            reduced_dims=reduced_dims,
            name="UMAP",
            n_neighbors=40,
            min_dist=0.4,
            metric="cosine",
            dims_to_use=None,
            scale_dims=None,
            cor_cutoff=0.75,
            seed=int(seed),
            force=True,
            verbose=verbose,
        )
    return harmony_result


def _ensure_pipeline_harmony(
    adata: ad.AnnData,
    *,
    run_harmony: bool,
    batch_column: str,
    seed: int,
    verbose: bool,
) -> dict[str, Any]:
    """Run ArchR-aligned Harmony only when multiple batches are observed."""
    base: dict[str, Any] = {
        "requested": bool(run_harmony),
        "applied": False,
        "status": "disabled",
        "reason": None,
        "batch_column": str(batch_column),
        "n_batches": 0,
        "effective_reduced_dims": "X_lsi",
    }
    if not run_harmony:
        adata.uns["pipeline_harmony"] = base
        return base
    if batch_column not in adata.obs:
        raise KeyError(
            f"batch_column {batch_column!r} not found in adata.obs; "
            f"available: {list(adata.obs.columns)}"
        )
    batch_values = adata.obs[batch_column]
    if batch_values.isna().any():
        raise ValueError(
            f"batch_column {batch_column!r} contains missing values"
        )
    unique_batches = pd.unique(batch_values.astype(str))
    n_batches = len(unique_batches)
    if n_batches <= 1:
        result = {
            **base,
            "status": "skipped",
            "reason": "single_batch",
            "n_batches": n_batches,
        }
        adata.uns["pipeline_harmony"] = result
        return result

    add_harmony(
        adata,
        reduced_dims="X_lsi",
        dims_to_use=None,
        scale_dims=None,
        cor_cutoff=0.75,
        name="Harmony",
        group_by=str(batch_column),
        theta=2.0,
        lamb=1.0,
        sigma=0.1,
        nclust=None,
        tau=0.0,
        block_size=0.05,
        max_iter_harmony=10,
        max_iter_kmeans=20,
        epsilon_cluster=1e-3,
        epsilon_harmony=1e-2,
        alpha=0.2,
        batch_prop_cutoff=1e-5,
        seed=int(seed),
        force=True,
        verbose=verbose,
    )
    harmony_params = dict(adata.uns.get("Harmony_params", {}))
    harmony_params.update(
        {
            "max_iter_kmeans": 20,
            "archr_aligned": True,
        }
    )
    adata.uns["Harmony_params"] = harmony_params
    result = {
        **base,
        "applied": True,
        "status": "applied",
        "n_batches": n_batches,
        "effective_reduced_dims": "Harmony",
    }
    adata.uns["pipeline_harmony"] = result
    return result


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    rna_input: str | Path | None = DEFAULT_RNA_INPUT,
    rna_groupby: str | None = "agg",
    skip_integration: bool = False,
    integration_n_genes: int = 2000,
    integration_markers: Sequence[str] | None = None,
    h5ad_output: str | Path | None = None,
    figure_format: str = "png",
    groupby: str = "Clusters",
    embedding_key: str = "X_umap",
    run_harmony: bool = False,
    batch_column: str = "sample",
    motif_set: str | Path = DEFAULT_MOTIF_SET,
    species: str = "human",
    motif_names: Sequence[str] | None = None,
    motif_panel: str = "all",
    width: int = 7,
    cut_off: float = 1e-4,
    n_background: int = 20,
    threads: int | None = None,
    top_n_motifs: int = 8,
    enrichment_top_n: int = 20,
    top_n_markers: int = 10,
    max_cells: int = 200,
    include_fragment_plots: bool = False,
    browser_min_cells: int = 25,
    browser_tile_size: int = 250,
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
    force: bool = False,
    seed: int = 1,
    verbose: bool = True,
    title: str = "10x ATAC Pipeline Report",
) -> dict[str, Any]:
    """Run the unified ATAC, RNA-integration, DE, plotting, and report pipeline."""
    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    final_h5ad = (
        Path(h5ad_output)
        if h5ad_output is not None
        else output_dir / "pipeline_atac.h5ad"
    )
    rna_path = Path(rna_input) if rna_input is not None else None
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")
    if (
        width < 1
        or n_background < 1
        or top_n_motifs < 1
        or top_n_markers < 1
        or max_cells < 1
        or integration_n_genes < 1
        or browser_min_cells < 1
        or browser_tile_size < 1
    ):
        raise ValueError(
            "width, n_background, top_n_motifs, top_n_markers, max_cells, "
            "integration_n_genes, browser_min_cells, and browser_tile_size "
            "must be positive"
        )
    if cut_off is not None and not 0.0 < cut_off < 1.0:
        raise ValueError("cut_off must be between 0 and 1")
    if motif_panel not in {"all", "curated"}:
        raise ValueError("motif_panel must be 'all' or 'curated'")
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
    if figure_format not in {"png", "svg", "pdf", "html"}:
        raise ValueError(
            "figure_format must be one of 'png', 'svg', 'pdf', or 'html'"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(input_path)
    harmony_result = _ensure_lsi_umap(
        adata,
        force=force,
        seed=seed,
        threads=threads,
        verbose=verbose,
        run_harmony=run_harmony,
        batch_column=batch_column,
    )
    reduction_dims = str(harmony_result["effective_reduced_dims"])
    if embedding_key not in adata.obsm:
        add_umap(
            adata,
            reduced_dims=reduction_dims,
            name=embedding_key,
            force=True,
            verbose=verbose,
        )

    return _run_pipeline_with_data(
        adata,
        input_path=input_path,
        output_dir=output_dir,
        figure_dir=figure_dir,
        final_h5ad=final_h5ad,
        figure_format=figure_format,
        rna_path=rna_path,
        rna_groupby=rna_groupby,
        skip_integration=skip_integration,
        integration_n_genes=integration_n_genes,
        integration_markers=integration_markers,
        groupby=groupby,
        embedding_key=embedding_key,
        run_harmony=run_harmony,
        batch_column=batch_column,
        reduction_dims=reduction_dims,
        harmony_result=harmony_result,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        motif_panel=motif_panel,
        width=width,
        cut_off=cut_off,
        n_background=n_background,
        threads=threads,
        top_n_motifs=top_n_motifs,
        enrichment_top_n=enrichment_top_n,
        top_n_markers=top_n_markers,
        max_cells=max_cells,
        include_fragment_plots=include_fragment_plots,
        browser_min_cells=browser_min_cells,
        browser_tile_size=browser_tile_size,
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
        seed=seed,
        verbose=verbose,
        title=title,
        started=started,
    )


def _run_pipeline_with_data(
    adata: ad.AnnData,
    *,
    input_path: Path,
    output_dir: Path,
    figure_dir: Path,
    final_h5ad: Path,
    figure_format: str,
    rna_path: Path | None,
    rna_groupby: str | None,
    skip_integration: bool,
    integration_n_genes: int,
    integration_markers: Sequence[str] | None,
    groupby: str,
    embedding_key: str,
    run_harmony: bool,
    batch_column: str,
    reduction_dims: str,
    harmony_result: Mapping[str, Any],
    motif_set: str | Path,
    species: str,
    motif_names: Sequence[str] | None,
    motif_panel: str,
    width: int,
    cut_off: float | None,
    n_background: int,
    threads: int | None,
    top_n_motifs: int,
    enrichment_top_n: int,
    top_n_markers: int,
    max_cells: int,
    include_fragment_plots: bool,
    browser_min_cells: int,
    browser_tile_size: int,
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
    seed: int,
    verbose: bool,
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

    requested_motifs = _resolve_requested_motifs(
        motif_names,
        motif_panel=motif_panel,
    )
    annotation, motif_annotation_refreshed = _ensure_motif_annotation(
        adata,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        motif_panel=motif_panel,
        width=width,
        cut_off=cut_off,
        genome_fasta=fasta_path,
        force_motifs=force_motifs,
        threads=threads,
        verbose=False,
    )
    resolved_motifs = annotation["motif_names"]
    matches = get_matches(adata, "Motif")
    if motif_annotation_refreshed:
        adata.uns.pop("PositiveTFRegulators", None)
        adata.uns.pop("PositiveTFRegulators_params", None)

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
        motif_annotation_refreshed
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

    _ensure_gene_score_matrix(adata, threads=threads)
    imputation_result = _run_imputation_stage(
        adata,
        reduced_dims=reduction_dims,
    )
    integration_result = _run_integration_stage(
        adata,
        rna_path=rna_path,
        rna_groupby=rna_groupby,
        skip_integration=skip_integration,
        integration_n_genes=integration_n_genes,
        seed=seed,
        verbose=verbose,
        reduced_dims=reduction_dims,
    )
    gene_score_analysis = _run_gene_score_de_analysis(
        adata,
        groupby=groupby,
        top_n_markers=top_n_markers,
        max_cells=max_cells,
        seed=seed,
    )
    peak_de = get_marker_features(
        adata,
        group_by=groupby,
        use_matrix="PeakMatrix",
        bias=None,
        norm_by=None,
        test_method="wilcoxon",
        max_cells=max_cells,
        scale_to=10_000.0,
        seed=seed,
        verbose=verbose,
    )
    peak_de_markers = _collect_marker_table(
        peak_de,
        top_n=top_n_markers,
        fdr_threshold=0.1,
        log2fc_threshold=0.5,
    )
    peak_de_markers = annotate_peak_table(
        adata,
        peak_de_markers,
        peak_column="name",
        max_dist=100_000,
        max_genes=3,
    )
    peak_de_summary = _de_group_summary(peak_de)

    motif_de = get_marker_features(
        adata,
        group_by=groupby,
        use_matrix="MotifMatrix",
        bias=[],
        norm_by="none",
        test_method="wilcoxon",
        max_cells=max_cells,
        seed=seed,
        verbose=False,
    )
    motif_names_all = [str(value) for value in resolved_motifs]
    motif_de_markers = _collect_marker_table(
        motif_de,
        top_n=min(top_n_markers, len(motif_names_all)),
        fdr_threshold=0.2,
        log2fc_threshold=0.25,
    )
    motif_de_significance = _significance_table(motif_de)
    motif_de_summary = _de_group_summary(motif_de)
    regulatory_result = _run_regulatory_analysis(
        adata,
        groupby=groupby,
        reduced_dims=reduction_dims,
    )
    peak_annotation_enrichment = _compute_motif_enrichment(adata, peak_de)
    peak_annotation_enrichment_table = _enrichment_table(
        peak_annotation_enrichment
    )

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
    embedding_samples_figure = (
        plot_embedding(
            view,
            "sample",
            cmap="pyguanaco_discrete_01",
            title=f"{embedding_key}: sample",
        )
        if "sample" in view.obs
        else None
    )
    embedding_pclusters_figure = None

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

    feature_limit = top_n_markers * max(len(group_order), 1)
    peak_feature_order = (
        peak_de_markers["name"].astype(str).drop_duplicates().tolist()
        if not peak_de_markers.empty
        else []
    )
    if not peak_feature_order:
        peak_feature_order = _top_variable_peak_names(
            adata,
            n=feature_limit,
        )
    peak_features = peak_feature_order[:feature_limit]
    if not peak_features:
        peak_features = adata.var_names[: min(feature_limit, adata.n_vars)].astype(
            str
        ).tolist()
    peak_feature_labels = _peak_heatmap_labels(adata, peak_features)
    motif_features = _marker_feature_names(
        motif_de_markers,
        fallback=motif_names_all,
        limit=min(feature_limit, len(motif_names_all)),
    )
    gene_score_features = gene_score_analysis["features"]

    motif_groups_figure = plot_groups(
        adata,
        feature=f"z:{focus_motif}",
        groupby=groupby,
        color_by="MotifMatrix",
        plot_as="violin",
    )
    peak_groups_figure = plot_groups(
        SingleCellView(adata, embedding_key=embedding_key),
        feature=peak_features[0],
        groupby=groupby,
        plot_as="box",
    )
    var_deviations_figure = plot_var_deviations(
        variable_motifs,
        n=min(top_n_motifs, len(variable_motifs)),
    )
    pwm = get_motif_pwm_matrix(adata, focus_motif, name="Motif")
    sequence_logo_figure = plot_sequence_logo(
        pwm,
        motif_name=focus_motif,
    )

    peak_heatmap_result = _subset_marker_result(peak_de, peak_features)
    peak_marker_heatmap_figure = _safe_marker_heatmap(
        peak_heatmap_result,
        log2_norm=True,
        scale_rows=True,
        pal="solarExtra",
        title="Peak differential markers",
        n_label=top_n_markers,
        n_top=top_n_markers,
        cut_off="FDR <= 0.1 & Log2FC >= 0.5",
        feature_labels=peak_feature_labels,
    )
    peak_marker_matrix_heatmap_figure = plot_marker_heatmap(
        adata,
        features=peak_features,
        groupby=groupby,
        feature_labels=peak_feature_labels,
        scale_rows=True,
        cluster_rows=False,
        cluster_columns=False,
        cmap="solarExtra",
        title="Peak marker accessibility",
    )

    gene_score_figures: dict[str, Any] = {}
    if gene_score_analysis["status"] == "success":
        gene_score_heatmap_result = _subset_marker_result(
            gene_score_analysis["result"],
            gene_score_features,
        )
        gene_score_figures["genescore_marker_heatmap.png"] = _safe_marker_heatmap(
            gene_score_heatmap_result,
            log2_norm=True,
            scale_rows=True,
            pal="solarExtra",
            title="GeneScore differential markers",
            n_label=top_n_markers,
            n_top=top_n_markers,
            cut_off="FDR <= 0.1 & Log2FC >= 0.5",
        )
        gene_score_view_adata = _matrix_heatmap_adata(
            adata,
            adata.obsm["GeneScoreMatrix"],
            get_gene_names(adata, "GeneScoreMatrix"),
            groupby=groupby,
        )
        gene_score_figures["genescore_marker_matrix_heatmap.png"] = (
            plot_marker_heatmap(
                gene_score_view_adata,
                features=gene_score_features,
                groupby=groupby,
                scale_rows=True,
                cluster_rows=False,
                cluster_columns=False,
                cmap="solarExtra",
                title="GeneScore marker activity",
            )
        )

    motif_heatmap_result = _subset_marker_result(motif_de, motif_features)
    motif_marker_heatmap_figure = _safe_marker_heatmap(
        motif_heatmap_result,
        log2_norm=False,
        scale_rows=True,
        pal="solarExtra",
        title="Motif differential markers",
        n_label=top_n_markers,
        n_top=top_n_markers,
        cut_off="FDR <= 0.2 & Log2FC >= 0.25",
    )
    motif_marker_view_adata = _matrix_heatmap_adata(
        adata,
        zscores.to_numpy(dtype=np.float32),
        zscores.columns.astype(str).tolist(),
        groupby=groupby,
    )
    motif_marker_matrix_heatmap_figure = plot_marker_heatmap(
        motif_marker_view_adata,
        features=motif_features,
        groupby=groupby,
        scale_rows=True,
        cluster_rows=False,
        cluster_columns=False,
        cmap="solarExtra",
        title="Motif marker activity",
    )
    motif_significance_display = motif_de_significance.reindex(
        [
            motif
            for motif in motif_features
            if motif in motif_de_significance.index
        ]
    )
    motif_de_heatmap_figure = plot_enrich_heatmap(
        motif_significance_display,
        scale_rows=False,
        pal="blueYellow",
        title="Motif DE -log10(FDR)",
        cluster_rows=False,
        cluster_cols=False,
    )
    motif_enrichment_heatmap_figure = plot_motif_enrich_heatmap(
        peak_annotation_enrichment,
        n=max(int(enrichment_top_n), 1),
        cut_off=-1.0,
        pal="comet",
        cluster_cols=False,
        binary_cluster_rows=False,
        label_rows=True,
    )
    enrichment_group = _focus_enrichment_group(peak_annotation_enrichment)
    motif_enrichment_scatter_figure = plot_enrichment_scatter(
        peak_annotation_enrichment,
        enrichment_group,
        top_n=min(15, len(motif_names_all)),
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
    browser_result = _run_browser_track_figure(
        adata,
        locus_text=locus_text,
        groupby=groupby,
        min_cells=browser_min_cells,
        max_cells=max_cells,
        tile_size=browser_tile_size,
    )
    embedding_imputation_figures, embedding_imputation_markers = (
        _build_imputation_embedding_figures(
            adata,
            embedding_key=embedding_key,
            requested_markers=integration_markers,
            integration_result=integration_result,
            imputation_result=imputation_result,
            gene_score_analysis=gene_score_analysis,
        )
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
        threads=threads,
        reduced_dims=reduction_dims,
    )
    embedding_pclusters_figure = module_results["figures"].get(
        "pipeline_reduction_clusters.png",
        embedding_pclusters_figure,
    )
    module_table_paths: dict[str, Path] = {}
    for filename, table in module_results["tables"].items():
        if table is None:
            continue
        path = output_dir / filename
        table.to_csv(path, index=False)
        module_table_paths[filename] = path

    skipped_outputs: list[dict[str, str]] = []
    extra_fragment_figures: dict[str, Any] = {}
    if include_fragment_plots:
        for filename, plotter in (
            (
                "fragment_sizes.png",
                lambda: plot_fragment_sizes(
                    SingleCellView(adata, embedding_key=embedding_key),
                    group_by=groupby,
                    max_size=750,
                ),
            ),
            (
                "tss_enrichment.png",
                lambda: plot_tss_enrichment(
                    SingleCellView(adata, embedding_key=embedding_key),
                    group_by=groupby,
                    flank=2000,
                    norm=100,
                    smooth=11,
                ),
            ),
        ):
            try:
                extra_fragment_figures[filename] = plotter()
            except (ValueError, FileNotFoundError) as error:
                skipped_outputs.append(
                    {"output": filename, "reason": str(error)}
                )
    else:
        skipped_outputs.append(
            {
                "output": "fragment plots",
                "reason": "disabled; pass --include-fragment-plots to enable",
            }
        )

    if "peak2gene_links" in adata.uns:
        from pyguanaco import plot_peak2gene_heatmap

        try:
            extra_fragment_figures["peak2gene_heatmap.png"] = (
                plot_peak2gene_heatmap(adata)
            )
        except ValueError as error:
            skipped_outputs.append(
                {"output": "peak2gene_heatmap.png", "reason": str(error)}
            )

    figure_files = {
        "embedding_clusters.png": embedding_clusters_figure,
        "embedding_qc.png": embedding_qc_figure,
        "embedding_motif.png": embedding_motif_figure,
        "motif_dotplot.png": motif_dot_figure,
        "motif_matrix.png": motif_matrix_figure,
        "motif_violin.png": motif_violin_figure,
        "motif_groups.png": motif_groups_figure,
        "peak_groups.png": peak_groups_figure,
        "var_deviations.png": var_deviations_figure,
        "sequence_logo.png": sequence_logo_figure,
        "peak_marker_heatmap.png": peak_marker_heatmap_figure,
        "peak_marker_matrix_heatmap.png": peak_marker_matrix_heatmap_figure,
        "motif_marker_heatmap.png": motif_marker_heatmap_figure,
        "motif_marker_matrix_heatmap.png": motif_marker_matrix_heatmap_figure,
        "motif_de_heatmap.png": motif_de_heatmap_figure,
        "motif_enrichment_heatmap.png": motif_enrichment_heatmap_figure,
        "motif_enrichment_scatter.png": motif_enrichment_scatter_figure,
        "track_locus.png": track_figure,
        "overview_combined.png": overview_figure,
    }
    if embedding_pclusters_figure is not None:
        figure_files["embedding_pipelineclusters.png"] = (
            embedding_pclusters_figure
        )
    if embedding_samples_figure is not None:
        figure_files["embedding_samples.png"] = embedding_samples_figure
    figure_files.update(gene_score_figures)
    figure_files.update(regulatory_result.get("figures", {}))
    figure_files.update(embedding_imputation_figures)
    if browser_result.get("figure_obj") is not None:
        figure_files["browser_track.png"] = browser_result["figure_obj"]
    figure_files.update(module_results["figures"])
    figure_files.update(extra_fragment_figures)
    figure_paths = _save_figure_collection(
        figure_files,
        figure_dir,
        format=figure_format,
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
    if browser_result.get("figure_obj") is not None:
        report_figures["ArchR-style browser track"] = browser_result["figure_obj"]
        report_descriptions["ArchR-style browser track"] = (
            f"Fragment-derived bulk coverage, features, loops, and genes at {locus_text}."
        )
    for marker, figure in embedding_imputation_figures.items():
        label = f"GeneScore/GIM imputation: {Path(marker).stem}"
        report_figures[label] = figure
        report_descriptions[label] = (
            "UMAP comparison of raw and MAGIC-imputed GeneScoreMatrix and "
            "GeneIntegrationMatrix values."
        )
    for label, filename, description in module_results["report_entries"]:
        report_figures[label] = figure_files[filename]
        report_descriptions[label] = description
    report_path = output_dir / "report.html"
    write_report(
        report_path,
        report_figures,
        title=title,
        descriptions=report_descriptions,
        stat_results=[kruskal_result, *pairwise_results],
    )

    de_tables: dict[str, pd.DataFrame] = {
        "peak_de_markers.csv": peak_de_markers,
        "peak_de_summary.csv": peak_de_summary,
        "motif_de_markers.csv": motif_de_markers,
        "motif_de_summary.csv": motif_de_summary,
        "motif_de_significance.csv": motif_de_significance.reset_index().rename(
            columns={"index": "motif"}
        ),
        "motif_enrichment.csv": peak_annotation_enrichment_table,
    }
    if gene_score_analysis["status"] == "success":
        de_tables["genescore_de_markers.csv"] = gene_score_analysis["markers"]
        de_tables["genescore_de_summary.csv"] = gene_score_analysis["summary"]
    if regulatory_result["result"] is not None:
        de_tables["positive_tf_regulators.csv"] = regulatory_result["result"]
    de_table_paths: dict[str, Path] = {}
    for filename, frame in de_tables.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        de_table_paths[filename] = path

    _store_de_result(adata, peak_de, "PeakDE")
    if gene_score_analysis["status"] == "success":
        _store_de_result(
            adata,
            gene_score_analysis["result"],
            "GeneScoreDE",
        )
    _store_de_result(adata, motif_de, "MotifDE")
    adata.uns["de_plots_scatac"] = {
        "groupby": str(groupby),
        "embedding_key": str(embedding_key),
        "motif_set": str(motif_set),
        "focus_motif": str(focus_motif),
        "top_motifs": np.asarray(top_motifs, dtype=str),
        "peak_de_prefix": "PeakDE",
        "genescore_de_prefix": "GeneScoreDE",
        "motif_de_prefix": "MotifDE",
    }
    _write_h5ad_atomic(adata, final_h5ad)

    if browser_result["status"] == "success":
        browser_path = figure_paths.get("browser_track.png")
        if browser_path is not None:
            browser_result["figure"] = browser_path.relative_to(
                output_dir
            ).as_posix()
    imputation_result["embedding_markers"] = list(
        embedding_imputation_markers
    )
    imputation_result["embedding_comparable"] = bool(
        embedding_imputation_figures
    )
    imputation_result["embedding_figures"] = [
        path.relative_to(output_dir).as_posix()
        for path in (
            figure_paths[filename]
            for filename in embedding_imputation_figures
            if filename in figure_paths
        )
    ]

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
    result_paths.extend(de_table_paths.values())
    result_paths.append(final_h5ad)
    result_paths.append(report_path)
    output_figures = [
        _file_record(output_dir, path)
        for path in figure_paths.values()
    ]
    output_results = [
        _file_record(output_dir, path) for path in result_paths
    ]
    manifest_path = output_dir / "pipeline_manifest.json"
    browser_manifest = {
        key: value
        for key, value in browser_result.items()
        if key != "figure_obj"
    }
    manifest = {
        "status": "success",
        "pipeline": Path(__file__).name,
        "title": title,
        "input": {
            "path": str(input_path),
            "size_bytes": input_path.stat().st_size,
        },
        "rna_input": (
            {
                "path": str(rna_path),
                "exists": rna_path.exists(),
            }
            if rna_path is not None
            else {"path": None, "exists": False}
        ),
        "dataset": {
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "groupby": groupby,
            "n_groups": len(group_order),
            "embedding_key": embedding_key,
            "reduction_dims": str(reduction_dims),
            "obsm": list(adata.obsm.keys()),
        },
        "harmony": _json_safe(harmony_result),
        "parameters": {
            "rna_groupby": rna_groupby,
            "skip_integration": bool(skip_integration),
            "integration_n_genes": int(integration_n_genes),
            "integration_markers": (
                [str(marker) for marker in integration_markers]
                if integration_markers is not None
                else None
            ),
            "run_harmony": bool(run_harmony),
            "batch_column": str(batch_column),
            "reduction_dims": str(reduction_dims),
            "motif_set": str(motif_set),
            "species": species,
            "motifs_requested": requested_motifs,
            "motif_panel": str(motif_panel),
            "width": int(width),
            "cut_off": cut_off,
            "n_background": int(n_background),
            "threads": threads,
            "top_n_motifs": int(top_n_motifs),
            "enrichment_top_n": int(enrichment_top_n),
            "top_n_markers": int(top_n_markers),
            "max_cells": int(max_cells),
            "include_fragment_plots": bool(include_fragment_plots),
            "browser_min_cells": int(browser_min_cells),
            "browser_tile_size": int(browser_tile_size),
            "figure_format": figure_format,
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
            "seed": int(seed),
            "qc_metric": qc_metric,
            "violin_groups": violin_groups,
        },
        "motif_analysis": {
            "motif_set_used": annotation.get("motif_set"),
            "motif_panel": str(motif_panel),
            "motifs_requested": requested_motifs,
            "annotation_refreshed": bool(motif_annotation_refreshed),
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
        "integration": integration_result,
        "imputation": imputation_result,
        "browser_track": browser_manifest,
        "differential_analysis": {
            "peaks": {
                "n_features": len(peak_de["features"]),
                "groups": len(peak_de["groups"]),
                "marker_rows": len(peak_de_markers),
                "params": _json_safe(peak_de.get("params", {})),
                "summary": peak_de_summary.to_dict(orient="records"),
            },
            "motifs": {
                "n_features": len(motif_de["features"]),
                "groups": len(motif_de["groups"]),
                "marker_rows": len(motif_de_markers),
                "params": _json_safe(motif_de.get("params", {})),
                "summary": motif_de_summary.to_dict(orient="records"),
            },
            "genescore": {
                "status": gene_score_analysis["status"],
                "reason": gene_score_analysis["reason"],
                "n_features": (
                    len(gene_score_analysis["result"]["features"])
                    if gene_score_analysis["result"] is not None
                    else 0
                ),
                "groups": (
                    len(gene_score_analysis["result"]["groups"])
                    if gene_score_analysis["result"] is not None
                    else 0
                ),
                "marker_rows": len(gene_score_analysis["markers"]),
                "params": _json_safe(
                    gene_score_analysis["result"].get("params", {})
                    if gene_score_analysis["result"] is not None
                    else {}
                ),
                "summary": gene_score_analysis["summary"].to_dict(
                    orient="records"
                ),
            },
        },
        "positive_tf_regulators": {
            "status": regulatory_result["status"],
            "reason": regulatory_result["reason"],
            "n_tfs": (
                len(regulatory_result["result"])
                if regulatory_result["result"] is not None
                else 0
            ),
            "n_positive": (
                int(
                    (
                        regulatory_result["result"]["TFRegulator"].astype(
                            str
                        )
                        == "YES"
                    ).sum()
                )
                if regulatory_result["result"] is not None
                else 0
            ),
            "params": _json_safe(
                adata.uns.get("PositiveTFRegulators_params", {})
            ),
        },
        "reduction_clustering": module_results["manifest"]["reduction_clustering"],
        "trajectory": module_results["manifest"]["trajectory"],
        "footprints": module_results["manifest"]["footprints"],
        "h5ad": {
            "path": str(final_h5ad),
            "bytes": final_h5ad.stat().st_size,
        },
        "outputs": {
            "figures": output_figures,
            "results": output_results,
            "skipped": skipped_outputs,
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
    if verbose:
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
    threads: int | None = None,
    reduced_dims: str = "X_lsi",
) -> dict[str, Any]:
    """Run the AnnData-native reduction, clustering, trajectory, and footprint modules."""
    del output_dir
    if "X_lsi" not in adata.obsm:
        raise KeyError(
            "Reduction modules require obsm['X_lsi']; run _ensure_lsi_umap first"
        )
    if reduced_dims not in adata.obsm:
        raise KeyError(
            f"Reduction matrix {reduced_dims!r} is required by the reduction modules"
        )
    if embedding_key not in adata.obsm:
        raise KeyError(
            f"Embedding {embedding_key!r} is required by the reduction modules"
        )
    lsi_coordinates = np.asarray(adata.obsm["X_lsi"], dtype=float)
    lsi_params = adata.uns.get("X_lsi_params", {})
    lsi_selected_count = int(
        np.asarray(adata.uns.get("X_lsi_feature_selection", [])).size
    )
    depth_correlation_cutoff = (
        float(lsi_params.get("corCutOff", 0.75))
        if isinstance(lsi_params, dict)
        else 0.75
    )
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

    pipeline_embedding_key = embedding_key

    max_clusters = min(10, max(2, len(group_order)))
    add_clusters(
        adata,
        reduced_dims=reduced_dims,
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
            threads=threads,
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
            "n_positions": len(footprint_result["x"]),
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
                "lsi_name": "X_lsi",
                "lsi_shape": list(lsi_coordinates.shape),
                "reduced_dims": str(reduced_dims),
                "embedding_key": pipeline_embedding_key,
                "embedding_method": "UMAP",
                "lsi_selected_features": lsi_selected_count,
                "depth_correlation_cutoff": depth_correlation_cutoff,
                "cluster_name": "PipelineClusters",
                "n_clusters": len(cluster_order),
                "marker_rows": len(marker_table),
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
    try:
        relative = path.relative_to(base).as_posix()
    except ValueError:
        relative = str(path)
    return {
        "path": relative,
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


def _save_figure_collection(
    figures: Mapping[str, Any],
    figure_dir: Path,
    *,
    format: str = "png",
) -> dict[str, Path]:
    output_format = str(format).lower()
    if output_format not in {"png", "svg", "pdf", "html"}:
        raise ValueError(
            "format must be one of 'png', 'svg', 'pdf', or 'html'"
        )
    paths: dict[str, Path] = {}
    for filename, figure in figures.items():
        destination = figure_dir / Path(filename).with_suffix(
            f".{output_format}"
        ).name
        include_plotlyjs: bool | str = (
            "cdn" if output_format == "html" else True
        )
        try:
            save(
                figure,
                destination,
                format=output_format,
                include_plotlyjs=include_plotlyjs,
            )
        except ImportError:
            if output_format == "html":
                raise
            destination = destination.with_suffix(".html")
            save(
                figure,
                destination,
                format="html",
                include_plotlyjs="cdn",
            )
        paths[filename] = destination
    return paths


def _write_h5ad_atomic(adata: ad.AnnData, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    adata.write_h5ad(temporary, compression="gzip")
    temporary.replace(destination)


def _resolve_imputation_reduced_dims(adata: ad.AnnData) -> str | None:
    for key in ("Harmony", "IterativeLSI", "X_lsi", "X_pca"):
        if key not in adata.obsm:
            continue
        coordinates = np.asarray(adata.obsm[key])
        if (
            coordinates.ndim == 2
            and coordinates.shape[0] == adata.n_obs
            and coordinates.shape[1] >= 2
        ):
            return key
    return None


def _run_imputation_stage(
    adata: ad.AnnData,
    *,
    reduced_dims: str | None = None,
) -> dict[str, Any]:
    try:
        _ensure_gene_score_matrix(adata)
    except (FootprintingError, KeyError, ValueError) as error:
        return {
            "status": "skipped",
            "reason": str(error),
            "weights_key": "MAGIC_weights",
            "reduced_dims": None,
            "td": 0,
        }
    resolved_reduced_dims = reduced_dims or _resolve_imputation_reduced_dims(adata)
    if resolved_reduced_dims is None:
        return {
            "status": "skipped",
            "reason": "no usable reduced dimensions for MAGIC weights",
            "weights_key": "MAGIC_weights",
            "reduced_dims": None,
            "td": 0,
        }
    n_cells = int(adata.n_obs)
    if n_cells < 3:
        return {
            "status": "skipped",
            "reason": "MAGIC weights require at least three cells",
            "weights_key": "MAGIC_weights",
            "reduced_dims": resolved_reduced_dims,
            "td": 0,
        }
    params = adata.uns.get("MAGIC_params", {})
    if not isinstance(params, Mapping):
        params = {}
    existing = adata.obsp.get("MAGIC_weights")
    valid_existing = (
        existing is not None
        and getattr(existing, "shape", None) == (n_cells, n_cells)
        and str(params.get("reduced_dims", "")) == str(resolved_reduced_dims)
    )
    if not valid_existing:
        k = min(15, n_cells - 1)
        add_impute_weights(
            adata,
            reduced_dims=resolved_reduced_dims,
            td=3,
            k=k,
            ka=min(4, k),
            epsilon=1.0,
            name="MAGIC",
            seed=1,
            force=True,
            verbose=False,
        )
        params = adata.uns.get("MAGIC_params", {})
        if not isinstance(params, Mapping):
            params = {}
    weights = sparse.csr_matrix(adata.obsp["MAGIC_weights"])
    return {
        "status": "success",
        "reason": None,
        "weights_key": "MAGIC_weights",
        "reduced_dims": resolved_reduced_dims,
        "td": int(params.get("td", 3)),
        "k": int(params.get("k", min(15, n_cells - 1))),
        "ka": int(params.get("ka", min(4, n_cells - 1))),
        "nnz": int(weights.nnz),
    }


def _run_integration_stage(
    adata: ad.AnnData,
    *,
    rna_path: Path | None,
    rna_groupby: str | None,
    skip_integration: bool,
    integration_n_genes: int,
    seed: int,
    verbose: bool,
    reduced_dims: str | None = None,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "skipped",
        "reason": None,
        "matrix_name": "GeneIntegrationMatrix",
        "shape": None,
        "n_output_genes": 0,
        "n_cca_genes": 0,
        "predicted_group_counts": {},
    }
    if skip_integration:
        base["reason"] = "disabled by --skip-integration"
        return base
    if rna_path is None:
        base["reason"] = "no scRNA input was provided"
        return base
    if not rna_path.exists():
        base["reason"] = f"scRNA input not found: {rna_path}"
        return base
    try:
        _ensure_gene_score_matrix(adata)
    except (FootprintingError, KeyError, ValueError) as error:
        base["reason"] = str(error)
        return base

    resolved_reduced_dims = (
        reduced_dims or _resolve_imputation_reduced_dims(adata) or "X_lsi"
    )
    use_imputation = "MAGIC_weights" in adata.obsp
    try:
        rna = ad.read_h5ad(rna_path)
        add_gene_integration_matrix(
            adata,
            rna,
            use_matrix="GeneScoreMatrix",
            matrix_name="GeneIntegrationMatrix",
            reduced_dims=resolved_reduced_dims,
            group_rna=rna_groupby,
            n_genes=int(integration_n_genes),
            use_imputation=use_imputation,
            seed=int(seed),
            force=True,
            verbose=verbose,
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        return {
            **base,
            "status": "failed",
            "reason": str(error),
        }

    params = adata.uns.get("GeneIntegrationMatrix_params", {})
    if not isinstance(params, Mapping):
        params = {}
    matrix = adata.obsm["GeneIntegrationMatrix"]
    group_counts = {
        str(key): int(value)
        for key, value in adata.obs["predictedGroup"]
        .astype(str)
        .value_counts()
        .to_dict()
        .items()
    }
    return {
        "status": "success",
        "reason": None,
        "matrix_name": "GeneIntegrationMatrix",
        "shape": list(matrix.shape),
        "n_output_genes": int(params.get("n_output_genes", matrix.shape[1])),
        "n_cca_genes": int(params.get("n_genes", 0)),
        "predicted_group_counts": group_counts,
        "params": _json_safe(params),
    }


def _resolve_integration_markers(
    adata: ad.AnnData,
    *,
    requested_markers: Sequence[str] | None,
    gene_score_analysis: Mapping[str, Any],
) -> list[str]:
    gene_score_names = get_gene_names(adata, "GeneScoreMatrix")
    gim_names = get_gene_names(adata, "GeneIntegrationMatrix")
    common = set(gene_score_names) & set(gim_names)
    if requested_markers is not None:
        selected: list[str] = []
        for marker in requested_markers:
            marker_text = str(marker)
            if marker_text in common and marker_text not in selected:
                selected.append(marker_text)
        return selected

    selected = []
    markers = gene_score_analysis.get("markers")
    if isinstance(markers, pd.DataFrame) and not markers.empty and "name" in markers:
        for marker in markers["name"].astype(str):
            if marker in common and marker not in selected:
                selected.append(marker)
            if len(selected) >= 4:
                break
    if selected:
        return selected
    for marker in ("CD3D", "MS4A1", "CD14", "NKG7"):
        if marker in common:
            selected.append(marker)
        if len(selected) >= 4:
            break
    if selected:
        return selected
    return [name for name in gene_score_names if name in common][:4]


def _safe_slug(value: str) -> str:
    slug = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(value)
    )
    return slug.strip("_") or "feature"


def _build_imputation_embedding_figures(
    adata: ad.AnnData,
    *,
    embedding_key: str,
    requested_markers: Sequence[str] | None,
    integration_result: Mapping[str, Any],
    imputation_result: Mapping[str, Any],
    gene_score_analysis: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    if (
        integration_result.get("status") != "success"
        or imputation_result.get("status") != "success"
        or "GeneIntegrationMatrix" not in adata.obsm
        or "MAGIC_weights" not in adata.obsp
    ):
        return {}, []
    markers = _resolve_integration_markers(
        adata,
        requested_markers=requested_markers,
        gene_score_analysis=gene_score_analysis,
    )
    figures: dict[str, Any] = {}
    for marker in markers:
        figure = plot_embedding_comparison(
            adata,
            marker,
            matrices=("GeneScoreMatrix", "GeneIntegrationMatrix"),
            embedding=embedding_key,
            impute_weights="MAGIC",
            compare_imputed=True,
            cmap="horizonExtra",
        )
        figures[f"embedding_imputation_{_safe_slug(marker)}.png"] = figure
    return figures, markers


def _run_browser_track_figure(
    adata: ad.AnnData,
    *,
    locus_text: str,
    groupby: str,
    min_cells: int,
    max_cells: int,
    tile_size: int,
) -> dict[str, Any]:
    fragments_value = adata.uns.get("fragments_path")
    if fragments_value is None:
        genome = adata.uns.get("genome", {})
        if isinstance(genome, Mapping):
            fragments_value = genome.get(
                "fragments_path",
                genome.get("fragments"),
            )
    fragments_path = (
        Path(str(fragments_value)).expanduser()
        if fragments_value is not None
        else None
    )
    tracks: list[str] = []
    if fragments_path is not None and fragments_path.exists():
        tracks.append("bulkTrack")
    tracks.extend(["featureTrack", "loopTrack", "geneTrack"])
    if "ReadsInTSS" in adata.obs or "TSS_fragments" in adata.obs:
        norm_method = "ReadsInTSS"
    elif "n_fragments" in adata.obs:
        norm_method = "NFrags"
    else:
        norm_method = "nCells"
    try:
        figure = plot_browser_track(
            adata,
            region=locus_text,
            group_by=groupby,
            plot_summary=tuple(tracks),
            sizes=(10, 1.5, 3, 4),
            tile_size=int(tile_size),
            max_cells=int(max_cells),
            min_cells=int(min_cells),
            norm_method=norm_method,
            title=f"ATAC accessibility at {locus_text}",
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        return {
            "status": "skipped",
            "reason": str(error),
            "region": locus_text,
            "tracks": tracks,
            "figure_obj": None,
        }
    return {
        "status": "success",
        "reason": None,
        "region": locus_text,
        "tracks": tracks,
        "min_cells": int(min_cells),
        "tile_size": int(tile_size),
        "figure_obj": figure,
    }


def _peak_heatmap_labels(
    adata: ad.AnnData,
    peaks: Sequence[str],
) -> dict[str, str]:
    """Build display-only peak labels with linked gene symbols appended."""
    annotation = annotate_peak_genes(
        adata,
        peaks,
        max_dist=100_000,
        max_genes=3,
    )
    labels: dict[str, str] = {}
    for _, row in annotation.iterrows():
        peak = str(row["peak"])
        gene = "" if pd.isna(row["gene"]) else str(row["gene"]).strip()
        labels[peak] = f"{peak} ({gene})" if gene else peak
    return labels


def _marker_feature_names(
    markers: pd.DataFrame,
    *,
    fallback: Sequence[str] = (),
    limit: int,
) -> list[str]:
    """Return ordered, deduplicated marker names or a fallback subset."""
    if limit < 1:
        return []
    if not markers.empty and "name" in markers.columns:
        names = markers["name"].astype(str).drop_duplicates().tolist()
    else:
        names = []
    if not names:
        names = [str(name) for name in fallback]
    return names[: int(limit)]


def _has_fragments_file(adata: ad.AnnData) -> bool:
    candidates: list[Any] = []
    for key in ("fragments_path", "fragments"):
        value = adata.uns.get(key)
        if value:
            candidates.append(value)
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        for key in ("fragments_path", "fragments"):
            value = genome.get(key)
            if value:
                candidates.append(value)
    return any(
        Path(str(candidate)).expanduser().exists()
        for candidate in candidates
    )


def _gene_score_matrix_is_current(adata: ad.AnnData) -> bool:
    if "GeneScoreMatrix" not in adata.obsm:
        return False
    names = adata.uns.get("GeneScoreMatrix_names")
    matrix = adata.obsm["GeneScoreMatrix"]
    if names is None:
        return False
    name_values = np.asarray(names, dtype=str).ravel()
    if (
        name_values.size != matrix.shape[1]
        or len(set(name_values.tolist())) != name_values.size
    ):
        return False
    params = adata.uns.get("GeneScoreMatrix_params")
    if not isinstance(params, Mapping):
        return False
    expected_method = (
        "archr_fragments"
        if _has_fragments_file(adata)
        else "peak_matrix_fallback"
    )
    return (
        params.get("method") == expected_method
        and params.get("gene_types") == list(ARCHR_GENE_TYPES)
        and params.get("excluded_chromosomes")
        == sorted(ARCHR_EXCLUDED_CHROMOSOMES)
        and params.get("deduplicate_gene_symbols") is True
    )


def _ensure_gene_score_matrix(
    adata: ad.AnnData,
    *,
    threads: int | None = None,
    force: bool = False,
) -> bool:
    if not force and _gene_score_matrix_is_current(adata):
        return False
    add_gene_score_matrix(
        adata,
        use_matrix="PeakMatrix",
        max_dist=100_000,
        distance_decay=5_000.0,
        threads=max(1, int(threads or 1)),
        force=True,
    )
    return True


def _matrix_heatmap_adata(
    adata: ad.AnnData,
    matrix: Any,
    feature_names: Sequence[str],
    *,
    groupby: str,
) -> ad.AnnData:
    """Wrap an ``obsm`` matrix as an AnnData view for feature heatmaps."""
    if groupby not in adata.obs:
        raise KeyError(f"groupby column {groupby!r} not found")
    names = [str(name) for name in feature_names]
    shape = getattr(matrix, "shape", None)
    if shape != (adata.n_obs, len(names)):
        raise ValueError(
            f"Matrix shape {shape} does not match "
            f"({adata.n_obs}, {len(names)})"
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Variable names are not unique.*",
            category=UserWarning,
        )
        return ad.AnnData(
            X=matrix,
            obs=adata.obs.copy(),
            var=pd.DataFrame(index=pd.Index(names, name="feature")),
        )


def _run_gene_score_de_analysis(
    adata: ad.AnnData,
    *,
    groupby: str,
    top_n_markers: int,
    max_cells: int,
    seed: int,
) -> dict[str, Any]:
    """Run GeneScoreMatrix DE and return markers, summary, and heatmap order."""
    try:
        matrix_created = _ensure_gene_score_matrix(adata)
        result = get_marker_features(
            adata,
            group_by=groupby,
            use_matrix="GeneScoreMatrix",
            bias=None,
            norm_by=None,
            test_method="wilcoxon",
            max_cells=max_cells,
            scale_to=10_000.0,
            seed=seed,
            verbose=False,
        )
    except (FootprintingError, KeyError, ValueError) as error:
        return {
            "status": "skipped",
            "reason": str(error),
            "matrix_created": False,
            "result": None,
            "markers": pd.DataFrame(),
            "summary": pd.DataFrame(),
            "features": [],
        }

    markers = _collect_marker_table(
        result,
        top_n=top_n_markers,
        fdr_threshold=0.1,
        log2fc_threshold=0.5,
    )
    summary = _de_group_summary(result)
    feature_limit = top_n_markers * max(adata.obs[groupby].nunique(), 1)
    features = _marker_feature_names(
        markers,
        fallback=get_gene_names(adata, "GeneScoreMatrix"),
        limit=feature_limit,
    )
    return {
        "status": "success",
        "reason": None,
        "matrix_created": matrix_created,
        "result": result,
        "markers": markers,
        "summary": summary,
        "features": features,
    }


def _run_regulatory_analysis(
    adata: ad.AnnData,
    *,
    groupby: str,
    reduced_dims: str | None = None,
) -> dict[str, Any]:
    """Run Positive TF-Regulator analysis and return tables and figures."""
    reduced_dims = reduced_dims or _resolve_regulatory_reduced_dims(adata)
    if reduced_dims is None:
        return {
            "status": "skipped",
            "reason": (
                "No reduced dimensions found for KNN metacell correlation "
                "(expected Harmony, IterativeLSI, X_lsi, or X_pca)"
            ),
            "result": None,
            "figures": {},
        }
    try:
        _ensure_gene_score_matrix(adata)
        result = identify_positive_tf_regulators(
            adata,
            group_by=groupby,
            gene_matrix="GeneScoreMatrix",
            motif_matrix="MotifMatrix",
            reduced_dims=reduced_dims,
            log2_norm_gene=True,
            log2_norm_motif=True,
            force=True,
            verbose=False,
        )
    except (FootprintingError, KeyError, ValueError) as error:
        return {
            "status": "skipped",
            "reason": str(error),
            "result": None,
            "figures": {},
        }

    return {
        "status": "success",
        "reason": None,
        "result": result,
        "figures": {
            "positive_tf_regulators.png": plot_tf_regulators(
                adata,
                x="cor",
                title="Positive TF regulators",
            ),
            "positive_tf_regulators_volcano.png": plot_tf_regulators(
                adata,
                x="neg_log10_padj",
                title="Positive TF regulators volcano plot",
            ),
        },
    }


def _resolve_regulatory_reduced_dims(adata: ad.AnnData) -> str | None:
    for key in ("Harmony", "IterativeLSI", "X_lsi", "X_pca"):
        if key not in adata.obsm:
            continue
        coordinates = np.asarray(adata.obsm[key])
        if (
            coordinates.ndim == 2
            and coordinates.shape[0] == adata.n_obs
            and coordinates.shape[1] >= 2
        ):
            return key
    return None


def _collect_marker_table(
    result: dict[str, Any],
    *,
    top_n: int,
    fdr_threshold: float,
    log2fc_threshold: float,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for group in result["groups"]:
        candidates = [
            get_marker_genes(
                result,
                group,
                fdr_threshold=fdr_threshold,
                log2fc_threshold=log2fc_threshold,
                top_n=top_n,
                direction="up",
            )
        ]
        if len(candidates[0]) < top_n:
            candidates.append(
                get_marker_genes(
                    result,
                    group,
                    fdr_threshold=0.5,
                    log2fc_threshold=0.0,
                    top_n=top_n,
                    direction="up",
                )
            )
        frame = _merge_marker_frames(candidates, top_n=top_n)
        if len(frame) < top_n:
            candidates.append(
                _fallback_top_markers(
                    result,
                    group,
                    top_n=top_n,
                )
            )
            frame = _merge_marker_frames(candidates, top_n=top_n)
        if not frame.empty:
            frame = frame.copy()
            mean_diff = frame.get("Mean", 0.0) - frame.get("MeanBGD", 0.0)
            if "MeanDiff" in frame.columns:
                frame["MeanDiff"] = mean_diff
            else:
                mean_position = (
                    frame.columns.get_loc("MeanBGD") + 1
                    if "MeanBGD" in frame.columns
                    else len(frame.columns)
                )
                frame.insert(mean_position, "MeanDiff", mean_diff)
            frame.insert(0, "group", str(group))
            frames.append(frame)
    columns = [
        "group",
        "name",
        "seqnames",
        "Log2FC",
        "FDR",
        "Mean",
        "MeanBGD",
        "MeanDiff",
        "AUC",
    ]
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=columns)
    )


def _merge_marker_frames(
    frames: Sequence[pd.DataFrame],
    *,
    top_n: int,
) -> pd.DataFrame:
    nonempty = [frame for frame in frames if not frame.empty]
    if not nonempty:
        return pd.DataFrame()
    merged = pd.concat(nonempty, ignore_index=True)
    if "name" in merged.columns:
        merged = merged.drop_duplicates("name", keep="first")
    return merged.head(max(1, int(top_n))).reset_index(drop=True)


def _fallback_top_markers(
    result: dict[str, Any],
    group: Any,
    *,
    top_n: int,
) -> pd.DataFrame:
    groups = result["groups"]
    if group not in groups:
        return pd.DataFrame()
    group_index = groups.index(group)
    assays = result["assays"]
    mean_diff = np.asarray(assays["MeanDiff"], dtype=float)[:, group_index]
    order = np.argsort(mean_diff)[::-1][: max(1, int(top_n))]
    names, seqnames = _result_feature_names(result)
    return pd.DataFrame(
        {
            "name": np.asarray(names, dtype=str)[order],
            "seqnames": np.asarray(seqnames, dtype=str)[order],
            "Log2FC": np.asarray(assays["Log2FC"])[order, group_index],
            "FDR": np.asarray(assays["FDR"])[order, group_index],
            "Mean": np.asarray(assays["Mean"])[order, group_index],
            "MeanBGD": np.asarray(assays["MeanBGD"])[order, group_index],
            "MeanDiff": mean_diff[order],
            "AUC": np.asarray(assays["AUC"])[order, group_index],
        }
    )


def _de_group_summary(result: dict[str, Any]) -> pd.DataFrame:
    groups = [str(group) for group in result["groups"]]
    fdr = np.asarray(result["assays"]["FDR"], dtype=float)
    log2fc = np.asarray(result["assays"]["Log2FC"], dtype=float)
    rows: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        significant = np.isfinite(fdr[:, group_index]) & (
            fdr[:, group_index] <= 0.1
        )
        up = significant & (log2fc[:, group_index] >= 0.5)
        down = significant & (log2fc[:, group_index] <= -0.5)
        rows.append(
            {
                "group": group,
                "n_features": int(fdr.shape[0]),
                "n_significant": int(significant.sum()),
                "n_up": int(up.sum()),
                "n_down": int(down.sum()),
            }
        )
    return pd.DataFrame(rows)


def _significance_table(result: dict[str, Any]) -> pd.DataFrame:
    names, _ = _result_feature_names(result)
    fdr = np.clip(
        np.asarray(result["assays"]["FDR"], dtype=float),
        1e-300,
        1.0,
    )
    return pd.DataFrame(
        -np.log10(fdr),
        index=pd.Index(names, name="motif"),
        columns=[str(group) for group in result["groups"]],
    )


def _subset_marker_result(
    result: dict[str, Any],
    feature_names: Sequence[str],
) -> dict[str, Any]:
    names, _ = _result_feature_names(result)
    lookup: dict[str, int] = {}
    for index, name in enumerate(names):
        lookup.setdefault(str(name), index)
    indices: list[int] = []
    seen: set[int] = set()
    for name in feature_names:
        index = lookup.get(str(name))
        if index is None or index in seen:
            continue
        seen.add(index)
        indices.append(index)
    if not indices:
        indices = list(range(min(len(names), 10)))
    features = result["features"]
    if isinstance(features, pd.DataFrame):
        subset_features = features.iloc[indices].copy()
    else:
        subset_features = features[indices].copy()
    assays = {
        name: np.asarray(values)[indices, :].copy()
        for name, values in result["assays"].items()
    }
    return {
        "features": subset_features,
        "groups": list(result["groups"]),
        "assays": assays,
        "match_info": result.get("match_info", {}),
        "params": dict(result.get("params", {})),
    }


def _safe_marker_heatmap(
    result: dict[str, Any],
    *,
    log2_norm: bool,
    scale_rows: bool,
    pal: str,
    title: str,
    n_label: int,
    n_top: int | None = None,
    cut_off: str | None = None,
    feature_labels: Mapping[str, str] | None = None,
) -> Any:
    candidates = ([cut_off] if cut_off is not None else []) + [
        "FDR <= 0.2 & Log2FC >= 0",
        "FDR <= 1.0",
    ]
    candidates = list(dict.fromkeys(candidates))
    for cutoff in candidates:
        try:
            return marker_heatmap(
                result,
                cut_off=cutoff,
                log2_norm=log2_norm,
                scale_rows=scale_rows,
                pal=pal,
                n_label=n_label,
                n_top=n_top,
                title=title,
                feature_labels=feature_labels,
            )
        except ValueError:
            continue
    raise ValueError(f"Could not construct {title!r} from the DE result")


def _compute_motif_enrichment(
    adata: ad.AnnData,
    peak_result: dict[str, Any],
) -> dict[str, Any]:
    aligned = _align_marker_result_to_var(adata, peak_result)
    return peak_anno_enrichment(
        adata,
        aligned,
        peak_annotation="Motif",
        cut_off="FDR <= 0.5 & Log2FC >= 0.0",
        background="all",
        verbose=False,
    )


def _align_marker_result_to_var(
    adata: ad.AnnData,
    result: dict[str, Any],
) -> dict[str, Any]:
    target = [str(name) for name in adata.var_names]
    current, _ = _result_feature_names(result)
    if current == target:
        order = np.arange(len(target), dtype=np.int64)
    else:
        lookup = {str(name): index for index, name in enumerate(current)}
        missing = [name for name in target if name not in lookup]
        if missing:
            raise ValueError(
                f"Peak DE result is missing {len(missing)} AnnData features"
            )
        order = np.asarray([lookup[name] for name in target], dtype=np.int64)
    assays = {
        name: np.asarray(values)[order, :]
        for name, values in result["assays"].items()
    }
    return {
        "features": np.asarray(target, dtype=object),
        "groups": list(result["groups"]),
        "assays": assays,
        "match_info": result.get("match_info", {}),
        "params": dict(result.get("params", {})),
    }


def _enrichment_table(enrichment: dict[str, Any]) -> pd.DataFrame:
    groups = [str(group) for group in enrichment["groups"]]
    motifs = [str(motif) for motif in enrichment["motif_names"]]
    rows: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        for motif_index, motif in enumerate(motifs):
            row: dict[str, Any] = {"group": group, "motif": motif}
            for assay, values in enrichment["assays"].items():
                array = np.asarray(values, dtype=float)
                if array.ndim == 2:
                    row[str(assay)] = array[motif_index, group_index]
            rows.append(row)
    return pd.DataFrame(rows)


def _focus_enrichment_group(enrichment: dict[str, Any]) -> str:
    scores = np.asarray(enrichment["assays"]["mlog10Padj"], dtype=float)
    groups = [str(group) for group in enrichment["groups"]]
    best_group = groups[0]
    best_score = -np.inf
    for group_index, group in enumerate(groups):
        column = scores[:, group_index]
        finite = column[np.isfinite(column)]
        if finite.size and float(finite.max()) > best_score:
            best_score = float(finite.max())
            best_group = group
    return best_group


def _result_feature_names(
    result: dict[str, Any],
) -> tuple[list[str], list[str]]:
    features = result["features"]
    if isinstance(features, pd.DataFrame):
        names = features["name"].astype(str).tolist()
        seqnames = (
            features["seqnames"].astype(str).tolist()
            if "seqnames" in features
            else ["feature"] * len(names)
        )
        return names, seqnames
    if "name" in features.dtype.names:
        names = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in features["name"]
        ]
    else:
        names = [
            f"{features['seqnames'][index]}:{features['start'][index]}-{features['end'][index]}"
            for index in range(len(features))
        ]
    seqnames = [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in features["seqnames"]
    ]
    return names, seqnames


def _store_de_result(
    adata: ad.AnnData,
    result: dict[str, Any],
    prefix: str,
) -> None:
    names, _ = _result_feature_names(result)
    adata.uns[f"{prefix}_features"] = np.asarray(names, dtype=str)
    adata.uns[f"{prefix}_groups"] = np.asarray(
        [str(group) for group in result["groups"]],
        dtype=str,
    )
    for assay, values in result["assays"].items():
        adata.uns[f"{prefix}_{assay}"] = np.asarray(values, dtype=np.float32)
    adata.uns[f"{prefix}_params"] = _json_safe(result.get("params", {}))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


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
    integration = manifest.get("integration", {})
    print(f"Integration: {integration.get('status', 'skipped')}")
    imputation = manifest.get("imputation", {})
    print(
        f"Imputation: {imputation.get('status', 'skipped')} "
        f"({len(imputation.get('embedding_markers', []))} embedding markers)"
    )
    browser = manifest.get("browser_track", {})
    print(f"Browser track: {browser.get('status', 'skipped')}")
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
        rna_input=args.rna_input,
        rna_groupby=args.rna_groupby,
        skip_integration=args.skip_integration,
        integration_n_genes=args.integration_n_genes,
        integration_markers=args.integration_markers,
        h5ad_output=args.h5ad_output,
        figure_format=args.figure_format,
        groupby=args.groupby,
        embedding_key=args.embedding_key,
        run_harmony=args.run_harmony,
        batch_column=args.batch_column,
        motif_set=args.motif_set,
        species=args.species,
        motif_names=args.motifs,
        motif_panel=args.motif_panel,
        width=args.width,
        cut_off=args.cut_off,
        n_background=args.n_background,
        threads=args.threads,
        top_n_motifs=args.top_n_motifs,
        enrichment_top_n=args.enrichment_top_n,
        top_n_markers=args.top_n_markers,
        max_cells=args.max_cells,
        include_fragment_plots=args.include_fragment_plots,
        browser_min_cells=args.browser_min_cells,
        browser_tile_size=args.browser_tile_size,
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
        force=args.force,
        seed=args.seed,
        verbose=not args.quiet,
        title=args.title,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
