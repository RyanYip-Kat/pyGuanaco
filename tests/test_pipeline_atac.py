import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import sparse

import pipeline_atac


def _write_three_motif_pfm(path):
    records = []
    for name in ("CEBPA", "SPI1", "CUSTOMTF"):
        records.append(
            f">{name}\t{name}\n"
            "A [ 97 1 1 1 1 1 ]\n"
            "C [ 1 97 1 1 1 1 ]\n"
            "G [ 1 1 97 1 1 97 ]\n"
            "T [ 1 1 1 97 97 1 ]\n"
        )
    path.write_text("".join(records), encoding="utf-8")


def _motif_pipeline_adata(tmp_path):
    sequence = "A" * 200
    fasta = tmp_path / "motif_genome.fa"
    fasta.write_text(f">chr1\n{sequence}\n", encoding="utf-8")
    (tmp_path / "motif_genome.fa.fai").write_text(
        "chr1\t200\t6\t200\t201\n",
        encoding="utf-8",
    )
    adata = ad.AnnData(
        X=np.ones((4, 3), dtype=np.float32),
        var=pd.DataFrame(
            {
                "chrom": ["chr1"] * 3,
                "start": [10, 40, 70],
                "end": [30, 60, 90],
            },
            index=["p1", "p2", "p3"],
        ),
    )
    adata.uns["genome"] = {"fasta": str(fasta)}
    return adata, fasta


def test_pipeline_defaults_to_all_motifs_without_implicit_curated_panel():
    assert pipeline_atac._resolve_requested_motifs(
        None,
        motif_panel="all",
    ) is None


def test_pipeline_rescans_when_motif_panel_changes(tmp_path):
    adata, fasta = _motif_pipeline_adata(tmp_path)
    motif_file = tmp_path / "motifs.pfm"
    _write_three_motif_pfm(motif_file)

    annotation, refreshed = pipeline_atac._ensure_motif_annotation(
        adata,
        motif_set=motif_file,
        species="human",
        motif_names=None,
        motif_panel="all",
        width=6,
        cut_off=1e-4,
        genome_fasta=fasta,
        force_motifs=False,
        threads=1,
        verbose=False,
    )
    assert refreshed is True
    assert set(annotation["motif_names"]) == {
        "CEBPA",
        "SPI1",
        "CUSTOMTF",
    }

    second, refreshed = pipeline_atac._ensure_motif_annotation(
        adata,
        motif_set=motif_file,
        species="human",
        motif_names=None,
        motif_panel="curated",
        width=6,
        cut_off=1e-4,
        genome_fasta=fasta,
        force_motifs=False,
        threads=1,
        verbose=False,
    )
    assert refreshed is True
    assert set(second["motif_names"]) == {"CEBPA", "SPI1"}

    third, refreshed = pipeline_atac._ensure_motif_annotation(
        adata,
        motif_set=motif_file,
        species="human",
        motif_names=None,
        motif_panel="curated",
        width=6,
        cut_off=1e-4,
        genome_fasta=fasta,
        force_motifs=False,
        threads=1,
        verbose=False,
    )
    assert refreshed is False
    assert set(third["motif_names"]) == {"CEBPA", "SPI1"}


def test_collect_marker_table_fills_requested_top_n_per_group():
    fdr = np.array(
        [
            [0.001, 0.3],
            [0.2, 0.3],
            [0.3, 0.2],
            [0.9, 0.001],
        ]
    )
    log2fc = np.array(
        [
            [2.0, 0.3],
            [0.4, 0.4],
            [0.3, 2.0],
            [0.1, 3.0],
        ]
    )
    mean = np.array(
        [
            [3.0, 1.2],
            [2.0, 1.4],
            [1.8, 2.2],
            [1.1, 3.0],
        ]
    )
    mean_bgd = np.ones_like(mean)
    result = {
        "features": pd.DataFrame(
            {
                "name": ["F0", "F1", "F2", "F3"],
                "seqnames": ["feature"] * 4,
            }
        ),
        "groups": ["G1", "G2"],
        "assays": {
            "FDR": fdr,
            "Log2FC": log2fc,
            "Mean": mean,
            "MeanBGD": mean_bgd,
            "MeanDiff": mean - mean_bgd,
            "Pval": fdr,
            "AUC": np.array(
                [
                    [0.9, 0.4],
                    [0.7, 0.6],
                    [0.6, 0.8],
                    [0.4, 0.9],
                ]
            ),
        },
        "params": {"useMatrix": "MotifMatrix"},
    }

    markers = pipeline_atac._collect_marker_table(
        result,
        top_n=3,
        fdr_threshold=0.1,
        log2fc_threshold=0.5,
    )

    assert markers.groupby("group").size().to_dict() == {"G1": 3, "G2": 3}
    assert markers.loc[markers["group"] == "G1", "name"].tolist() == [
        "F0",
        "F1",
        "F2",
    ]
    assert markers.loc[markers["group"] == "G2", "name"].tolist() == [
        "F3",
        "F2",
        "F1",
    ]


def test_subset_marker_result_preserves_requested_group_order():
    result = {
        "features": pd.DataFrame(
            {
                "name": ["F0", "F1", "F2"],
                "seqnames": ["feature"] * 3,
            }
        ),
        "groups": ["G1", "G2"],
        "assays": {
            "Mean": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        },
        "params": {"useMatrix": "MotifMatrix"},
    }

    subset = pipeline_atac._subset_marker_result(
        result,
        ["F2", "F0"],
    )

    assert subset["features"]["name"].tolist() == ["F2", "F0"]
    assert subset["assays"]["Mean"].tolist() == [[5.0, 6.0], [1.0, 2.0]]


def test_ensure_gene_score_matrix_rebuilds_legacy_unfiltered_matrix():
    adata = ad.AnnData(
        X=np.ones((3, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["c1", "c2", "c3"]),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "start": [100, 500],
                "end": [200, 600],
            },
            index=["p1", "p2"],
        ),
    )
    adata.obsm["GeneScoreMatrix"] = sparse.csr_matrix(
        np.ones((3, 3), dtype=np.float32)
    )
    adata.uns["GeneScoreMatrix_names"] = np.asarray(["G1", "G2", "GP"])
    adata.uns["GeneScoreMatrix_params"] = {
        "method": "legacy",
        "n_genes": 3,
    }
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "ENSG_G1",
                "gene_name": "G1",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 100,
                "end": 600,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "ENSG_G2",
                "gene_name": "G2",
                "gene_type": "lncRNA",
                "chrom": "chr1",
                "start": 300,
                "end": 800,
                "strand": "-",
                "tss": 799,
            },
            {
                "gene_id": "ENSG_GP",
                "gene_name": "GP",
                "gene_type": "processed_pseudogene",
                "chrom": "chr1",
                "start": 300,
                "end": 800,
                "strand": "+",
                "tss": 300,
            },
        ]
    )

    rebuilt = pipeline_atac._ensure_gene_score_matrix(
        adata,
        threads=1,
    )

    assert rebuilt is True
    assert adata.obsm["GeneScoreMatrix"].shape == (3, 2)
    assert adata.uns["GeneScoreMatrix_names"].tolist() == ["G1", "G2"]
    assert adata.uns["GeneScoreMatrix_params"]["gene_types"] == [
        "protein_coding",
        "lncRNA",
    ]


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
            "--motif-panel",
            "curated",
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
    assert args.motif_panel == "curated"


def test_pipeline_parser_defaults_to_all_motif_panel():
    args = pipeline_atac.build_parser().parse_args([])

    assert args.motifs is None
    assert args.motif_panel == "all"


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
