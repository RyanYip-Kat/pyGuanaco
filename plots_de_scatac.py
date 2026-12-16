#!/usr/bin/env python3
"""Exercise scATAC differential analysis and plotting APIs on an H5AD dataset."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from pyguanaco import (
    SingleCellView,
    add_gene_score_matrix,
    get_gene_names,
    identify_positive_tf_regulators,
    marker_heatmap,
    plot_browser_track,
    plot_dot,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_embedding,
    plot_fragment_sizes,
    plot_groups,
    plot_marker_heatmap,
    plot_matrix,
    plot_motif_enrich_heatmap,
    plot_sequence_logo,
    plot_tf_regulators,
    plot_tss_enrichment,
    plot_var_deviations,
    plot_violin,
    save,
)
from pyguanaco.de import get_marker_features, get_marker_genes
from pyguanaco.footprinting import (
    FootprintingError,
    add_bgd_peaks,
    add_deviations_matrix,
    add_motif_annotations,
    annotate_peak_genes,
    annotate_peak_table,
    attach_motif_positions,
    get_motif_deviations,
    get_motif_pwm_matrix,
    get_peak_annotation,
    get_var_deviations,
    peak_anno_enrichment,
)
from pyguanaco.reduction import add_tsne

DEFAULT_INPUT = Path("testdata/atac/UVR-17-Q-ATAC.h5ad")
DEFAULT_OUTPUT = Path("output/atac/de_plots")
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
        "--h5ad-output",
        type=Path,
        default=None,
        help="Final H5AD path (default: <output-dir>/plots_de_scatac.h5ad)",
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
        help="Built-in motif database or local PFM/JASPAR/NPZ file",
    )
    parser.add_argument(
        "--species",
        default="human",
        help="Species for built-in motif databases (default: human)",
    )
    parser.add_argument(
        "--motifs",
        nargs="+",
        default=None,
        help="Motif/TF names to scan; defaults to a curated PBMC panel",
    )
    parser.add_argument("--width", type=int, default=7, help="Minimum motif width")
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
        help="GC/accessibility-matched background peak sets (default: 20)",
    )
    parser.add_argument(
        "--top-n-motifs",
        type=int,
        default=8,
        help="Top variable motifs included in visualizations (default: 8)",
    )
    parser.add_argument(
        "--top-n-markers",
        type=int,
        default=10,
        help="Top markers retained per cell group (default: 10)",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=200,
        help="Maximum cells sampled per group for DE (default: 200)",
    )
    parser.add_argument(
        "--include-fragment-plots",
        action="store_true",
        help="Also stream fragments for fragment-size and TSS enrichment plots",
    )
    parser.add_argument(
        "--force-motifs",
        action="store_true",
        help="Recompute motif matches, backgrounds, and deviations",
    )
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages",
    )
    return parser


def run_analysis(
    input_path: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    h5ad_output: str | Path | None = None,
    groupby: str = "Clusters",
    embedding_key: str = "X_umap",
    motif_set: str | Path = DEFAULT_MOTIF_SET,
    species: str = "human",
    motif_names: Sequence[str] | None = None,
    width: int = 7,
    cut_off: float = 1e-4,
    n_background: int = 20,
    top_n_motifs: int = 8,
    top_n_markers: int = 10,
    max_cells: int = 200,
    include_fragment_plots: bool = False,
    force_motifs: bool = False,
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run peak/motif DE and visualization smoke tests, then save the H5AD."""
    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")
    if width < 1 or n_background < 1:
        raise ValueError("width and n_background must be positive")
    if top_n_motifs < 1 or top_n_markers < 1 or max_cells < 1:
        raise ValueError(
            "top_n_motifs, top_n_markers, and max_cells must be positive"
        )
    if cut_off is not None and not 0 < cut_off < 1:
        raise ValueError("cut_off must be between 0 and 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    final_h5ad = (
        Path(h5ad_output)
        if h5ad_output is not None
        else output_dir / "plots_de_scatac.h5ad"
    )
    adata = ad.read_h5ad(input_path)
    return _run_with_data(
        adata,
        input_path=input_path,
        output_dir=output_dir,
        figure_dir=figure_dir,
        final_h5ad=final_h5ad,
        groupby=groupby,
        requested_embedding=embedding_key,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        width=width,
        cut_off=cut_off,
        n_background=n_background,
        top_n_motifs=top_n_motifs,
        top_n_markers=top_n_markers,
        max_cells=max_cells,
        include_fragment_plots=include_fragment_plots,
        force_motifs=force_motifs,
        seed=seed,
        verbose=verbose,
        started=started,
    )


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


def _ensure_gene_score_matrix(adata: ad.AnnData) -> bool:
    if "GeneScoreMatrix" in adata.obsm:
        return False
    add_gene_score_matrix(
        adata,
        use_matrix="PeakMatrix",
        max_dist=100_000,
        distance_decay=25_000.0,
        force=False,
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
) -> dict[str, Any]:
    """Run Positive TF-Regulator analysis and return tables and figures."""
    reduced_dims = _resolve_regulatory_reduced_dims(adata)
    if reduced_dims is None:
        return {
            "status": "skipped",
            "reason": (
                "No reduced dimensions found for KNN metacell correlation "
                "(expected IterativeLSI, X_lsi, or X_pipeline_lsi)"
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

    figures = {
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
    }
    return {
        "status": "success",
        "reason": None,
        "result": result,
        "figures": figures,
    }


def _resolve_regulatory_reduced_dims(adata: ad.AnnData) -> str | None:
    for key in ("IterativeLSI", "X_lsi", "X_pipeline_lsi", "X_pca"):
        if key not in adata.obsm:
            continue
        coords = np.asarray(adata.obsm[key])
        if (
            coords.ndim == 2
            and coords.shape[0] == adata.n_obs
            and coords.shape[1] >= 2
        ):
            return key
    return None


def _run_with_data(
    adata: ad.AnnData,
    *,
    input_path: Path,
    output_dir: Path,
    figure_dir: Path,
    final_h5ad: Path,
    groupby: str,
    requested_embedding: str,
    motif_set: str | Path,
    species: str,
    motif_names: Sequence[str] | None,
    width: int,
    cut_off: float | None,
    n_background: int,
    top_n_motifs: int,
    top_n_markers: int,
    max_cells: int,
    include_fragment_plots: bool,
    force_motifs: bool,
    seed: int,
    verbose: bool,
    started: float,
) -> dict[str, Any]:
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("AnnData observation and feature names must be unique")
    if groupby not in adata.obs:
        raise KeyError(
            f"groupby column {groupby!r} not found; "
            f"available: {list(adata.obs.columns)}"
        )
    if adata.obs[groupby].isna().any():
        raise ValueError(f"obs[{groupby!r}] contains missing values")
    group_order = _observed_levels(adata.obs[groupby])
    if len(group_order) < 2:
        raise ValueError(f"obs[{groupby!r}] must contain at least two groups")

    embedding_key = _ensure_embedding(adata, requested_embedding)
    motif_annotation, fasta_path = _ensure_motifs(
        adata,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        width=width,
        cut_off=cut_off,
        n_background=n_background,
        force=force_motifs,
        verbose=verbose,
    )
    motif_names_all = [
        str(name) for name in motif_annotation.get("motif_names", [])
    ]
    if not motif_names_all:
        raise ValueError("Motif annotation produced no motifs")
    zscores = get_motif_deviations(adata, assay="z", matrix_name="MotifMatrix")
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
    peak_markers = _collect_marker_table(
        peak_de,
        top_n=top_n_markers,
        fdr_threshold=0.1,
        log2fc_threshold=0.5,
    )
    peak_markers = annotate_peak_table(
        adata,
        peak_markers,
        peak_column="name",
        max_dist=100_000,
        max_genes=3,
    )
    peak_summary = _de_group_summary(peak_de)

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
    motif_markers = _collect_marker_table(
        motif_de,
        top_n=min(top_n_markers, len(motif_names_all)),
        fdr_threshold=0.2,
        log2fc_threshold=0.25,
    )
    motif_de_significance = _significance_table(motif_de)
    motif_cluster_means = (
        zscores.groupby(adata.obs[groupby], observed=True).mean().T
    )
    motif_cluster_means.index.name = "motif"
    motif_summary = _de_group_summary(motif_de)

    variable_motifs = get_var_deviations(
        adata,
        name="MotifMatrix",
        plot=False,
    )
    if not isinstance(variable_motifs, pd.DataFrame):
        raise TypeError("get_var_deviations(plot=False) must return a DataFrame")
    top_motifs = variable_motifs["name"].astype(str).head(top_n_motifs).tolist()
    if not top_motifs:
        top_motifs = motif_names_all[:top_n_motifs]
    focus_motif = top_motifs[0]

    peak_feature_order = (
        peak_markers["name"].astype(str).drop_duplicates().tolist()
        if not peak_markers.empty
        else []
    )
    if not peak_feature_order:
        peak_feature_order = _top_variable_peak_names(
            adata,
            top_n_markers * max(len(group_order), 1),
        )
    peak_features = peak_feature_order[
        : top_n_markers * max(len(group_order), 1)
    ]
    if not peak_features:
        peak_features = (
            adata.var_names[
                : min(top_n_markers * max(len(group_order), 1), adata.n_vars)
            ]
            .astype(str)
            .tolist()
        )
    peak_feature_labels = _peak_heatmap_labels(adata, peak_features)
    feature_limit = top_n_markers * max(len(group_order), 1)
    motif_features = _marker_feature_names(
        motif_markers,
        fallback=motif_names_all,
        limit=min(feature_limit, len(motif_names_all)),
    )
    gene_score_features = gene_score_analysis["features"]
    regulatory = _run_regulatory_analysis(adata, groupby=groupby)

    figures: dict[str, Any] = {}
    figures.update(regulatory["figures"])
    view = SingleCellView(adata, embedding_key=embedding_key)
    figures["embedding_clusters.png"] = plot_embedding(
        view,
        groupby,
        cmap="stallion",
        title=f"{embedding_key}: {groupby}",
    )
    focus_vector = pd.Series(
        zscores[focus_motif].to_numpy(dtype=float),
        index=adata.obs_names,
        name=focus_motif,
    )
    figures["embedding_focus_motif.png"] = plot_embedding(
        view,
        focus_vector,
        cmap="solarExtra",
        title=f"{embedding_key}: {focus_motif} motif activity",
    )

    motif_adata = ad.AnnData(
        X=zscores[top_motifs].to_numpy(dtype=np.float32),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=pd.Index(top_motifs)),
    )
    motif_view = SingleCellView(motif_adata)
    figures["motif_dotplot.png"] = plot_dot(
        motif_view,
        top_motifs,
        groupby,
        scale_by="gene",
        dot_scale="sqrt",
        color_clip=2.5,
        show_values=True,
        group_order=group_order,
        title="Motif activity dot plot",
    )
    figures["motif_matrix.png"] = plot_matrix(
        motif_view,
        top_motifs,
        groupby,
        scale_by="gene",
        color_clip=2.5,
        group_order=group_order,
        title="Motif activity matrix",
    )
    violin_groups = _select_violin_groups(group_order, adata.obs[groupby])
    figures["motif_violin.png"] = plot_violin(
        motif_view,
        focus_motif,
        groupby,
        group_order=violin_groups,
        stats_mode="mode1",
        correction="holm",
        cmap="stallion",
        title=f"{focus_motif} motif activity by {groupby}",
    )
    figures["motif_groups.png"] = plot_groups(
        adata,
        feature=f"z:{focus_motif}",
        groupby=groupby,
        color_by="MotifMatrix",
        plot_as="violin",
    )
    figures["peak_groups.png"] = plot_groups(
        SingleCellView(adata, embedding_key=embedding_key),
        feature=peak_features[0],
        groupby=groupby,
        plot_as="box",
    )
    figures["var_deviations.png"] = plot_var_deviations(
        variable_motifs,
        n=min(top_n_motifs, len(variable_motifs)),
    )
    pwm = get_motif_pwm_matrix(adata, focus_motif, name="Motif")
    figures["sequence_logo.png"] = plot_sequence_logo(
        pwm,
        motif_name=focus_motif,
    )

    peak_heatmap_result = _subset_marker_result(peak_de, peak_features)
    figures["peak_marker_heatmap.png"] = _safe_marker_heatmap(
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
    figures["peak_marker_matrix_heatmap.png"] = plot_marker_heatmap(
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
    if gene_score_analysis["status"] == "success":
        gene_score_heatmap_result = _subset_marker_result(
            gene_score_analysis["result"],
            gene_score_features,
        )
        figures["genescore_marker_heatmap.png"] = _safe_marker_heatmap(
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
        figures["genescore_marker_matrix_heatmap.png"] = plot_marker_heatmap(
            gene_score_view_adata,
            features=gene_score_features,
            groupby=groupby,
            scale_rows=True,
            cluster_rows=False,
            cluster_columns=False,
            cmap="solarExtra",
            title="GeneScore marker activity",
        )
    motif_heatmap_result = _subset_marker_result(motif_de, motif_features)
    figures["motif_marker_heatmap.png"] = _safe_marker_heatmap(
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
    figures["motif_marker_matrix_heatmap.png"] = plot_marker_heatmap(
        motif_marker_view_adata,
        features=motif_features,
        groupby=groupby,
        scale_rows=True,
        cluster_rows=False,
        cluster_columns=False,
        cmap="solarExtra",
        title="Motif marker activity",
    )
    figures["motif_de_heatmap.png"] = plot_enrich_heatmap(
        motif_de_significance,
        scale_rows=False,
        pal="blueYellow",
        title="Motif DE -log10(FDR)",
        cluster_rows=False,
        cluster_cols=False,
    )

    enrichment = _compute_motif_enrichment(adata, peak_de)
    enrichment_table = _enrichment_table(enrichment)
    figures["motif_enrichment_heatmap.png"] = plot_motif_enrich_heatmap(
        enrichment,
        n=max(len(motif_names_all), 1),
        cut_off=-1.0,
        pal="comet",
        cluster_cols=False,
        binary_cluster_rows=False,
        label_rows=True,
    )
    enrichment_group = _focus_enrichment_group(enrichment)
    figures["motif_enrichment_scatter.png"] = plot_enrichment_scatter(
        enrichment,
        enrichment_group,
        top_n=min(15, len(motif_names_all)),
    )

    locus = _locus_from_peak(adata, peak_features[0])
    if fasta_path is not None:
        try:
            attach_motif_positions(
                adata,
                name="Motif",
                motifs=top_motifs[:2],
                genome_fasta=str(fasta_path),
                force=True,
            )
        except Exception:
            pass
    figures["browser_track.png"] = plot_browser_track(
        SingleCellView(adata, embedding_key=embedding_key),
        region=locus,
        group_by=groupby,
        title=f"ATAC accessibility at {locus[0]}:{locus[1]}-{locus[2]}",
    )

    skipped: list[dict[str, str]] = []
    if gene_score_analysis["status"] != "success":
        skipped.append(
            {
                "output": "genescore_marker_heatmap",
                "reason": str(gene_score_analysis["reason"]),
            }
        )
    if regulatory["status"] != "success":
        skipped.append(
            {
                "output": "positive_tf_regulators",
                "reason": str(regulatory["reason"]),
            }
        )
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
                figures[filename] = plotter()
            except (ValueError, FileNotFoundError) as error:
                skipped.append({"output": filename, "reason": str(error)})
    else:
        skipped.append(
            {
                "output": "fragment plots",
                "reason": "disabled; pass --include-fragment-plots to enable",
            }
        )

    if "peak2gene_links" in adata.uns:
        from pyguanaco import plot_peak2gene_heatmap

        try:
            figures["peak2gene_heatmap.png"] = plot_peak2gene_heatmap(adata)
        except ValueError as error:
            skipped.append({"output": "peak2gene_heatmap.png", "reason": str(error)})

    tables: dict[str, pd.DataFrame] = {
        "peak_de_markers.csv": peak_markers,
        "peak_de_summary.csv": peak_summary,
        "motif_de_summary.csv": motif_summary,
        "motif_de_markers.csv": motif_markers,
        "motif_de_significance.csv": motif_de_significance.reset_index().rename(
            columns={"index": "motif"}
        ),
        "motif_cluster_means.csv": motif_cluster_means.reset_index(),
        "top_variable_motifs.csv": variable_motifs,
        "motif_enrichment.csv": enrichment_table,
    }
    if gene_score_analysis["status"] == "success":
        tables["genescore_de_markers.csv"] = gene_score_analysis["markers"]
        tables["genescore_de_summary.csv"] = gene_score_analysis["summary"]
    if regulatory["result"] is not None:
        tables["positive_tf_regulators.csv"] = regulatory["result"]
    table_paths: dict[str, Path] = {}
    for filename, frame in tables.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        table_paths[filename] = path

    figure_paths: dict[str, Path] = {}
    for filename, figure in figures.items():
        path = figure_dir / filename
        save(figure, path, format="png", include_plotlyjs=True)
        figure_paths[filename] = path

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
    final_h5ad.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_h5ad.with_name(f"{final_h5ad.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    adata.write_h5ad(temporary, compression="gzip")
    temporary.replace(final_h5ad)

    manifest_path = output_dir / "plots_de_scatac_manifest.json"
    manifest = {
        "status": "success",
        "input": {
            "path": str(input_path),
            "size_bytes": input_path.stat().st_size,
        },
        "dataset": {
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "groupby": str(groupby),
            "groups": [str(group) for group in group_order],
            "embedding_key": str(embedding_key),
        },
        "motif_analysis": {
            "motif_set": str(motif_set),
            "motif_names": motif_names_all,
            "n_motifs": len(motif_names_all),
            "top_motifs": top_motifs,
            "focus_motif": focus_motif,
            "matrix_shape": list(zscores.shape),
        },
        "differential_analysis": {
            "peaks": {
                "n_features": int(len(peak_de["features"])),
                "groups": len(peak_de["groups"]),
                "marker_rows": int(len(peak_markers)),
                "params": _json_safe(peak_de["params"]),
                "summary": peak_summary.to_dict(orient="records"),
            },
            "motifs": {
                "n_features": int(len(motif_de["features"])),
                "groups": len(motif_de["groups"]),
                "marker_rows": int(len(motif_markers)),
                "params": _json_safe(motif_de["params"]),
                "summary": motif_summary.to_dict(orient="records"),
            },
            "genescore": {
                "status": gene_score_analysis["status"],
                "reason": gene_score_analysis["reason"],
                "n_features": (
                    int(len(gene_score_analysis["result"]["features"]))
                    if gene_score_analysis["result"] is not None
                    else 0
                ),
                "groups": (
                    len(gene_score_analysis["result"]["groups"])
                    if gene_score_analysis["result"] is not None
                    else 0
                ),
                "marker_rows": int(len(gene_score_analysis["markers"])),
                "params": _json_safe(
                    (
                        gene_score_analysis["result"]["params"]
                        if gene_score_analysis["result"] is not None
                        else {}
                    )
                ),
                "summary": gene_score_analysis["summary"].to_dict(
                    orient="records"
                ),
            },
        },
        "positive_tf_regulators": {
            "status": regulatory["status"],
            "reason": regulatory["reason"],
            "n_tfs": (
                int(len(regulatory["result"]))
                if regulatory["result"] is not None
                else 0
            ),
            "n_positive": (
                int(
                    (
                        regulatory["result"]["TFRegulator"].astype(str)
                        == "YES"
                    ).sum()
                )
                if regulatory["result"] is not None
                else 0
            ),
            "positive_tfs": (
                regulatory["result"]
                .loc[
                    regulatory["result"]["TFRegulator"].astype(str) == "YES",
                    "tf",
                ]
                .astype(str)
                .tolist()
                if regulatory["result"] is not None
                else []
            ),
            "params": _json_safe(
                adata.uns.get("PositiveTFRegulators_params", {})
            ),
        },
        "h5ad": {
            "path": str(final_h5ad),
            "bytes": final_h5ad.stat().st_size,
        },
        "outputs": {
            "figures": [
                _file_record(output_dir, path) for path in figure_paths.values()
            ],
            "tables": [
                _file_record(output_dir, path) for path in table_paths.values()
            ],
            "skipped": skipped,
            "manifest": manifest_path.name,
        },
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
        _print_summary(manifest, output_dir)
    return manifest


def _ensure_embedding(adata: ad.AnnData, requested: str) -> str:
    candidates = [requested, "X_umap", "X_tsne", "X_pipeline_umap"]
    for key in candidates:
        if key and key in adata.obsm:
            array = np.asarray(adata.obsm[key])
            if array.ndim == 2 and array.shape[0] == adata.n_obs and array.shape[1] >= 2:
                return key
    if "X_lsi" in adata.obsm and np.asarray(adata.obsm["X_lsi"]).shape[1] >= 2:
        add_tsne(
            adata,
            reduced_dims="X_lsi",
            name="X_de_tsne",
            dims_to_use=[0, 1],
            cor_cutoff=1.0,
            seed=1,
            force=True,
        )
        return "X_de_tsne"
    raise ValueError(
        "No usable 2-D embedding found. Expected X_umap, X_tsne, or X_lsi with >=2 dimensions."
    )


def _ensure_motifs(
    adata: ad.AnnData,
    *,
    motif_set: str | Path,
    species: str,
    motif_names: Sequence[str] | None,
    width: int,
    cut_off: float | None,
    n_background: int,
    force: bool,
    verbose: bool,
) -> tuple[dict[str, Any], Path | None]:
    motif_source_exists = Path(str(motif_set)).expanduser().exists()
    requested = (
        [str(name) for name in motif_names]
        if motif_names is not None
        else (None if motif_source_exists else list(DEFAULT_MOTIFS))
    )
    existing_names = (
        [str(value) for value in np.asarray(adata.uns.get("Motif_motif_names", []))]
    )
    can_reuse = (
        not force
        and "Motif_matches" in adata.varm
        and "MotifMatrix_z" in adata.obsm
        and bool(existing_names)
        and (requested is None or set(requested).issubset(set(existing_names)))
    )
    fasta_path = _optional_genome_fasta(adata)
    if can_reuse:
        return get_peak_annotation(adata, "Motif"), fasta_path

    if fasta_path is None:
        raise FileNotFoundError(
            "Motif analysis requires adata.uns['genome']['fasta']"
        )
    add_motif_annotations(
        adata,
        motif_set=str(motif_set),
        name="Motif",
        species=species,
        motif_names=requested,
        width=width,
        cut_off=cut_off,
        genome_fasta=str(fasta_path),
        force=True,
        verbose=verbose,
    )
    add_bgd_peaks(
        adata,
        genome_fasta=str(fasta_path),
        n_iterations=min(int(n_background), int(adata.n_vars)),
        force=True,
        verbose=False,
    )
    add_deviations_matrix(
        adata,
        peak_annotation="Motif",
        matrix_name="MotifMatrix",
        force=True,
        verbose=False,
    )
    return get_peak_annotation(adata, "Motif"), fasta_path


def _optional_genome_fasta(adata: ad.AnnData) -> Path | None:
    genome = adata.uns.get("genome", {})
    value = genome.get("fasta") if isinstance(genome, dict) else None
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    return path if path.exists() else None


def _collect_marker_table(
    result: dict[str, Any],
    *,
    top_n: int,
    fdr_threshold: float,
    log2fc_threshold: float,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for group in result["groups"]:
        frame = get_marker_genes(
            result,
            group,
            fdr_threshold=fdr_threshold,
            log2fc_threshold=log2fc_threshold,
            top_n=top_n,
            direction="up",
        )
        if frame.empty:
            frame = get_marker_genes(
                result,
                group,
                fdr_threshold=0.5,
                log2fc_threshold=0.0,
                top_n=top_n,
                direction="up",
            )
        if frame.empty:
            frame = _fallback_top_markers(result, group, top_n=top_n)
        if not frame.empty:
            frame = frame.copy()
            if "MeanDiff" not in frame:
                mean_position = (
                    frame.columns.get_loc("MeanBGD") + 1
                    if "MeanBGD" in frame
                    else len(frame.columns)
                )
                frame.insert(
                    mean_position,
                    "MeanDiff",
                    frame.get("Mean", 0.0) - frame.get("MeanBGD", 0.0),
                )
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
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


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
    features = result["features"]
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
        significant = np.isfinite(fdr[:, group_index]) & (fdr[:, group_index] <= 0.1)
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
    wanted = {str(name) for name in feature_names}
    indices = [index for index, name in enumerate(names) if str(name) in wanted]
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


def _top_variable_peak_names(adata: ad.AnnData, n: int) -> list[str]:
    values = pd.to_numeric(
        adata.var.get("lsi_normalized_dispersion", pd.Series(index=adata.var_names)),
        errors="coerce",
    )
    if values.notna().any():
        order = values.fillna(-np.inf).sort_values(ascending=False).index
        return [str(name) for name in order[:n]]
    scores = np.asarray(adata.X.sum(axis=0)).ravel()
    order = np.argsort(scores)[::-1][:n]
    return adata.var_names[order].astype(str).tolist()


def _locus_from_peak(
    adata: ad.AnnData,
    peak_name: str,
) -> tuple[str, int, int]:
    if peak_name not in adata.var_names:
        peak_name = str(adata.var_names[0])
    row = adata.var.loc[peak_name]
    chrom_value = next(
        (
            row[column]
            for column in ("chrom", "chromosome", "seqnames")
            if column in adata.var
        ),
        "chr1",
    )
    start = int(row.get("start", 0))
    end = int(row.get("end", start + 1))
    center = (start + end) // 2
    half_window = 50_000
    return str(chrom_value), max(0, center - half_window), center + half_window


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
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _observed_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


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


def _file_record(base: Path, path: Path) -> dict[str, Any]:
    try:
        relative = path.relative_to(base).as_posix()
    except ValueError:
        relative = str(path)
    return {
        "path": relative,
        "bytes": path.stat().st_size,
    }


def _print_summary(manifest: dict[str, Any], output_dir: Path) -> None:
    print(
        f"Loaded {manifest['dataset']['n_obs']} cells x "
        f"{manifest['dataset']['n_vars']} peaks"
    )
    print(
        f"Motifs: {manifest['motif_analysis']['n_motifs']} analyzed; "
        f"focus={manifest['motif_analysis']['focus_motif']}"
    )
    print(
        "Peak DE markers:",
        manifest["differential_analysis"]["peaks"]["marker_rows"],
    )
    genescore = manifest["differential_analysis"].get("genescore", {})
    if genescore.get("status") == "success":
        print(
            "GeneScore DE markers:",
            genescore.get("marker_rows", 0),
        )
    print(
        "Motif DE markers:",
        manifest["differential_analysis"]["motifs"]["marker_rows"],
    )
    print(
        f"Figures: {len(manifest['outputs']['figures'])}; "
        f"tables: {len(manifest['outputs']['tables'])}"
    )
    print(f"H5AD: {manifest['h5ad']['path']}")
    print(f"Output directory: {output_dir}")
    print(f"Runtime: {manifest['runtime_seconds']:.3f}s")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_analysis(
        args.input,
        args.output_dir,
        h5ad_output=args.h5ad_output,
        groupby=args.groupby,
        embedding_key=args.embedding_key,
        motif_set=args.motif_set,
        species=args.species,
        motif_names=args.motifs,
        width=args.width,
        cut_off=args.cut_off,
        n_background=args.n_background,
        top_n_motifs=args.top_n_motifs,
        top_n_markers=args.top_n_markers,
        max_cells=args.max_cells,
        include_fragment_plots=args.include_fragment_plots,
        force_motifs=args.force_motifs,
        seed=args.seed,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
