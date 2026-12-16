import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "pipeline_atac.py"


@pytest.fixture
def atac_pipeline_input(tmp_path):
    groups = ["C1"] * 4 + ["C2"] * 4 + ["C3"] * 4 + ["C4"] * 4
    n_cells = len(groups)
    p1 = [8, 9, 8, 9, 5, 6, 5, 6, 2, 3, 2, 3, 0, 1, 0, 1]
    p2 = [1, 0, 1, 0, 3, 2, 3, 2, 6, 7, 6, 7, 9, 8, 9, 8]
    p3 = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    p4 = [7, 8, 7, 8, 4, 5, 4, 5, 2, 3, 2, 3, 0, 1, 0, 1]
    x = np.column_stack([p1, p2, p3, p4]).astype(np.int32)
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(
                groups,
                categories=["C1", "C2", "C3", "C4"],
            ),
            "n_fragments": np.linspace(100, 475, n_cells, dtype=np.int32),
            "tss_fraction": np.full(n_cells, 0.1, dtype=np.float32),
        },
        index=[f"cell_{index}" for index in range(n_cells)],
    )
    obs["n_counts"] = x.sum(axis=1)
    obs["n_peaks"] = np.count_nonzero(x, axis=1)
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [10, 50, 90, 130],
            "end": [30, 70, 110, 150],
            "width": [20, 20, 20, 20],
            "peak_type": pd.Categorical(
                ["promoter", "promoter", "distal", "distal"]
            ),
        },
        index=["p1", "p2", "p3", "p4"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(x),
        obs=obs,
        var=var,
    )
    adata.obsm["X_tsne"] = np.column_stack(
        [
            np.repeat(np.arange(4, dtype=np.float32), 4),
            np.tile(np.arange(4, dtype=np.float32), 4) * 0.5,
        ]
    )
    adata.obsm["X_lsi"] = np.column_stack(
        [adata.obsm["X_tsne"], adata.obsm["X_tsne"][:, 0] * 2]
    )

    sequence = list("A" * 200)
    sequence[12:18] = list("ACGTTG")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{''.join(sequence)}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t200\t6\t200\t201\n",
        encoding="utf-8",
    )
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\ttest\tgene\t21\t150\t.\t+\t.\tgene_id "CEBPAG"; gene_name "CEBPA";\n',
        encoding="utf-8",
    )
    adata.uns["genome"] = {
        "genome": "GRCh38",
        "fasta": str(fasta),
        "gtf": str(gtf),
    }
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "CEBPAG",
                "gene_name": "CEBPA",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 20,
                "end": 150,
                "strand": "+",
                "tss": 20,
                "width": 130,
                "feature": "gene",
            }
        ]
    )
    adata.uns["LSA_variance"] = {
        "PC": [1, 2],
        "Proportion.Variance.Explained": [0.7, 0.2],
    }
    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for index in range(n_cells):
            offset = index % 3
            handle.write(
                f"chr1\t{6 + offset}\t{24 + offset}\tcell_{index}\t1\n"
            )
    adata.uns["fragments_path"] = str(fragments)

    jaspar = tmp_path / "custom_motif.pfm"
    jaspar.write_text(
        ">TF_A\tTF_A\n"
        "A [ 97 1 1 1 1 1 ]\n"
        "C [ 1 97 1 1 1 1 ]\n"
        "G [ 1 1 97 1 1 97 ]\n"
        "T [ 1 1 1 97 97 1 ]\n",
        encoding="utf-8",
    )

    input_path = tmp_path / "atac.h5ad"
    adata.write_h5ad(input_path)
    return input_path, jaspar


def test_pipeline_atac_runs_complete_flow(atac_pipeline_input, tmp_path):
    input_path, jaspar = atac_pipeline_input
    output_dir = tmp_path / "output" / "atac"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--groupby",
            "Clusters",
            "--embedding-key",
            "X_tsne",
            "--motif-set",
            str(jaspar),
            "--width",
            "6",
            "--n-background",
            "3",
            "--top-n-motifs",
            "2",
            "--footprint-flank",
            "20",
            "--footprint-bin-size",
            "1",
            "--footprint-kmer-length",
            "4",
            "--footprint-min-cells",
            "1",
            "--footprint-max-cells",
            "4",
            "--locus",
            "chr1:10-150",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    expected_figures = {
        "embedding_clusters.html",
        "embedding_qc.html",
        "embedding_motif.html",
        "motif_dotplot.html",
        "motif_matrix.html",
        "motif_violin.html",
        "track_locus.html",
        "overview_combined.html",
        "pipeline_reduction_clusters.html",
        "peak_marker_dotplot.html",
        "trajectory_embedding.html",
        "trajectory_heatmap.html",
        "motif_footprints.html",
    }
    for filename in expected_figures:
        path = output_dir / "figures" / filename
        assert path.exists() and path.stat().st_size > 0, filename

    expected_results = {
        "cluster_summary.csv",
        "cluster_qc_summary.csv",
        "top_variable_motifs.csv",
        "motif_deviation_z.csv",
        "motif_cluster_means.csv",
        "motif_cluster_enrichment.csv",
        "top_motif_pairwise_statistics.csv",
        "top_motif_statistics.json",
        "peak_type_summary.csv",
        "lsi_variance.csv",
        "report.html",
        "pipeline_manifest.json",
        "pipeline_lsi_variance.csv",
        "pipeline_cluster_summary.csv",
        "peak_markers.csv",
        "trajectory_pseudotime.csv",
        "trajectory_heatmap.csv",
        "motif_footprints.csv",
    }
    for filename in expected_results:
        path = output_dir / filename
        assert path.exists() and path.stat().st_size > 0, filename

    cluster_summary = pd.read_csv(output_dir / "cluster_summary.csv")
    assert cluster_summary["group"].tolist() == ["C1", "C2", "C3", "C4"]
    assert cluster_summary["n_cells"].tolist() == [4, 4, 4, 4]

    top_motifs = pd.read_csv(output_dir / "top_variable_motifs.csv")
    assert top_motifs["name"].tolist() == ["TF_A"]
    deviations = pd.read_csv(output_dir / "motif_deviation_z.csv", index_col=0)
    assert deviations.shape == (16, 1)
    means = pd.read_csv(output_dir / "motif_cluster_means.csv", index_col=0)
    assert means.shape == (1, 4)

    lsi_variance = pd.read_csv(output_dir / "pipeline_lsi_variance.csv")
    assert {"component", "variance", "fraction"} <= set(lsi_variance.columns)
    assert len(lsi_variance) >= 1
    assert lsi_variance["fraction"].sum() == pytest.approx(1.0)

    pipeline_clusters = pd.read_csv(output_dir / "pipeline_cluster_summary.csv")
    assert pipeline_clusters["n_cells"].sum() == 16
    assert len(pipeline_clusters) >= 2

    peak_markers = pd.read_csv(output_dir / "peak_markers.csv")
    assert {"group", "name", "Log2FC", "FDR"} <= set(peak_markers.columns)
    assert not peak_markers.empty

    pseudotime = pd.read_csv(output_dir / "trajectory_pseudotime.csv")
    assert len(pseudotime) == 16
    assert "PipelineTrajectory" in pseudotime
    assert pseudotime["PipelineTrajectory"].notna().sum() >= 2

    trajectory_heatmap = pd.read_csv(output_dir / "trajectory_heatmap.csv")
    assert trajectory_heatmap.shape[0] >= 1
    assert trajectory_heatmap.shape[1] >= 1

    footprints = pd.read_csv(output_dir / "motif_footprints.csv")
    assert {
        "motif",
        "group",
        "position",
        "raw",
        "bias",
        "normalized",
    } <= set(footprints.columns)
    assert len(footprints) == 1 * 4 * 41

    manifest = json.loads((output_dir / "pipeline_manifest.json").read_text())
    assert manifest["status"] == "success"
    assert manifest["dataset"]["n_obs"] == 16
    assert manifest["dataset"]["n_vars"] == 4
    assert manifest["motif_analysis"]["motif_names"] == ["TF_A"]
    assert manifest["motif_analysis"]["motif_matches_nnz"] >= 1
    assert manifest["parameters"]["locus"] == "chr1:10-150"
    assert manifest["reduction_clustering"]["status"] == "success"
    assert manifest["reduction_clustering"]["embedding_method"] == "UMAP"
    assert manifest["reduction_clustering"]["embedding_key"] == "X_pipeline_umap"
    assert manifest["reduction_clustering"]["lsi_selected_features"] == 4
    assert manifest["trajectory"]["status"] == "success"
    assert manifest["trajectory"]["embedding_key"] == "X_pipeline_umap"
    assert manifest["footprints"]["status"] == "success"
    assert "X_pipeline_umap" in manifest["dataset"]["obsm"]
    assert "X_pipeline_tsne" not in manifest["dataset"]["obsm"]
    assert manifest["outputs"]["figures"]
    assert manifest["outputs"]["results"]
