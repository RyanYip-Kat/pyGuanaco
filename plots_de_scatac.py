"""Compatibility entry point for the unified ``pipeline_atac.py`` workflow.

The scATAC differential-analysis, Positive TF-Regulator, imputation embedding,
and browser-track steps now live in :mod:`pipeline_atac`. This module retains
the historical entry point and helper attributes without duplicating logic.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pipeline_atac
from pipeline_atac import (
    DEFAULT_INPUT,
    DEFAULT_MOTIF_SET,
    DEFAULT_MOTIFS,
    DEFAULT_OUTPUT,
    DEFAULT_RNA_INPUT,
    run_pipeline,
)
from pyguanaco import plot_marker_heatmap

_marker_feature_names = pipeline_atac._marker_feature_names
_matrix_heatmap_adata = pipeline_atac._matrix_heatmap_adata
_peak_heatmap_labels = pipeline_atac._peak_heatmap_labels
_resolve_regulatory_reduced_dims = pipeline_atac._resolve_regulatory_reduced_dims
_run_gene_score_de_analysis = pipeline_atac._run_gene_score_de_analysis
_run_regulatory_analysis = pipeline_atac._run_regulatory_analysis


def build_parser():
    """Return the unified pipeline parser with historical compatibility flags."""
    parser = pipeline_atac.build_parser()
    parser.description = __doc__
    return parser


def run_analysis(
    input_path: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    h5ad_output: str | Path | None = None,
    figure_format: str = "png",
    groupby: str = "Clusters",
    embedding_key: str = "X_umap",
    motif_set: str | Path = DEFAULT_MOTIF_SET,
    species: str = "human",
    motif_names: Sequence[str] | None = None,
    motif_panel: str = "all",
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
    rna_input: str | Path | None = DEFAULT_RNA_INPUT,
    rna_groupby: str | None = "agg",
    skip_integration: bool = False,
    integration_n_genes: int = 2000,
    integration_markers: Sequence[str] | None = None,
    browser_min_cells: int = 25,
    browser_tile_size: int = 250,
    **kwargs: Any,
) -> dict[str, Any]:
    """Delegate historical differential-analysis calls to the merged pipeline."""
    return pipeline_atac.run_pipeline(
        input_path,
        output_dir,
        rna_input=rna_input,
        rna_groupby=rna_groupby,
        skip_integration=skip_integration,
        integration_n_genes=integration_n_genes,
        integration_markers=integration_markers,
        h5ad_output=h5ad_output,
        figure_format=figure_format,
        groupby=groupby,
        embedding_key=embedding_key,
        motif_set=motif_set,
        species=species,
        motif_names=motif_names,
        motif_panel=motif_panel,
        width=width,
        cut_off=cut_off,
        n_background=n_background,
        top_n_motifs=top_n_motifs,
        top_n_markers=top_n_markers,
        max_cells=max_cells,
        include_fragment_plots=include_fragment_plots,
        force_motifs=force_motifs,
        browser_min_cells=browser_min_cells,
        browser_tile_size=browser_tile_size,
        seed=seed,
        verbose=verbose,
        **kwargs,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the unified pipeline using the historical script entry point."""
    return pipeline_atac.main(argv)


__all__ = [
    "DEFAULT_INPUT",
    "DEFAULT_MOTIFS",
    "DEFAULT_MOTIF_SET",
    "DEFAULT_OUTPUT",
    "DEFAULT_RNA_INPUT",
    "build_parser",
    "main",
    "plot_marker_heatmap",
    "run_analysis",
    "run_pipeline",
]


if __name__ == "__main__":
    raise SystemExit(main())
