import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import pipeline_atac


def test_pipeline_integration_stage_skips_when_rna_input_is_missing(tmp_path):
    missing = tmp_path / "missing_rna.h5ad"

    result = pipeline_atac._run_integration_stage(
        object(),
        rna_path=missing,
        rna_groupby="agg",
        skip_integration=False,
        integration_n_genes=2000,
        seed=1,
        verbose=False,
    )

    assert result["status"] == "skipped"
    assert "not found" in result["reason"]


def test_pipeline_parser_preserves_merged_cli_options():
    args = pipeline_atac.build_parser().parse_args(
        [
            "--rna-input",
            "rna.h5ad",
            "--rna-groupby",
            "celltype.l2",
            "--skip-integration",
            "--integration-n-genes",
            "500",
            "--top-n-markers",
            "4",
            "--max-cells",
            "50",
            "--include-fragment-plots",
            "--browser-min-cells",
            "3",
            "--browser-tile-size",
            "100",
            "--h5ad-output",
            "final.h5ad",
            "--seed",
            "7",
            "--figure-format",
            "html",
            "--quiet",
        ]
    )

    assert args.rna_input == Path("rna.h5ad")
    assert args.rna_groupby == "celltype.l2"
    assert args.skip_integration is True
    assert args.integration_n_genes == 500
    assert args.top_n_markers == 4
    assert args.max_cells == 50
    assert args.include_fragment_plots is True
    assert args.browser_min_cells == 3
    assert args.browser_tile_size == 100
    assert args.h5ad_output == Path("final.h5ad")
    assert args.seed == 7
    assert args.figure_format == "html"
    assert args.quiet is True


def test_pipeline_can_save_figures_as_interactive_html(tmp_path):
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))

    paths = pipeline_atac._save_figure_collection(
        {"example.png": figure},
        tmp_path,
        format="html",
    )

    output = paths["example.png"]
    assert output == tmp_path / "example.html"
    assert output.exists()
    assert "<html>" in output.read_text(encoding="utf-8").lower()


def test_matrix_heatmap_view_keeps_duplicate_feature_names_without_warning():
    adata = ad.AnnData(
        X=np.ones((2, 2)),
        obs=pd.DataFrame({"group": ["A", "B"]}, index=["c1", "c2"]),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view = pipeline_atac._matrix_heatmap_adata(
            adata,
            np.ones((2, 2)),
            ["G1", "G1"],
            groupby="group",
        )

    assert view.var_names.tolist() == ["G1", "G1"]
