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
SCRIPT = ROOT / "plots_de_scatac.py"


@pytest.fixture
def atac_de_input(tmp_path):
    groups = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    counts = np.array(
        [
            [8, 7, 0, 0, 0, 0, 1, 1],
            [9, 8, 0, 0, 0, 0, 1, 1],
            [7, 9, 1, 0, 0, 0, 1, 1],
            [8, 8, 0, 1, 0, 0, 1, 1],
            [0, 0, 8, 7, 0, 0, 1, 1],
            [0, 0, 9, 8, 0, 0, 1, 1],
            [1, 0, 7, 9, 0, 0, 1, 1],
            [0, 1, 8, 8, 0, 0, 1, 1],
            [0, 0, 0, 0, 8, 7, 1, 1],
            [0, 0, 0, 0, 9, 8, 1, 1],
            [0, 0, 0, 0, 7, 9, 1, 1],
            [0, 0, 0, 0, 8, 8, 1, 1],
        ],
        dtype=np.int32,
    )
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(
                groups,
                categories=["A", "B", "C"],
            ),
            "n_counts": counts.sum(axis=1),
            "n_peaks": np.count_nonzero(counts, axis=1),
            "n_fragments": np.linspace(100, 210, 12, dtype=np.int32),
            "tss_fraction": np.full(12, 0.2, dtype=np.float32),
        },
        index=[f"cell_{index}" for index in range(12)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 8,
            "start": [index * 100 for index in range(8)],
            "end": [(index + 1) * 100 for index in range(8)],
            "width": [100] * 8,
        },
        index=[f"p{index}" for index in range(8)],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=obs,
        var=var,
    )
    adata.obsm["X_tsne"] = np.column_stack(
        [
            np.repeat(np.arange(3, dtype=np.float32), 4),
            np.tile(np.linspace(0, 0.4, 4, dtype=np.float32), 3),
        ]
    )

    sequence = list("A" * 800)
    sequence[12:18] = list("ACGTTG")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{''.join(sequence)}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t800\t6\t800\t801\n",
        encoding="utf-8",
    )
    adata.uns["genome"] = {
        "genome": "toy",
        "fasta": str(fasta),
    }
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "G1",
                "gene_name": "G1",
                "chrom": "chr1",
                "start": 10,
                "end": 90,
                "strand": "+",
                "tss": 10,
            }
        ]
    )
    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for index in range(12):
            offset = index % 3
            handle.write(
                f"chr1\t{8 + offset}\t{160 + offset}\tcell_{index}\t1\n"
            )
    adata.uns["fragments_path"] = str(fragments)

    pfm = tmp_path / "motif.pfm"
    pfm.write_text(
        ">TF_A\tTF_A\n"
        "A [ 97 1 1 1 1 1 ]\n"
        "C [ 1 97 1 1 1 1 ]\n"
        "G [ 1 1 97 1 1 97 ]\n"
        "T [ 1 1 1 97 97 1 ]\n",
        encoding="utf-8",
    )
    input_path = tmp_path / "atac.h5ad"
    adata.write_h5ad(input_path)
    return input_path, pfm


def test_plots_de_scatac_runs_and_saves_results(atac_de_input, tmp_path):
    input_path, pfm = atac_de_input
    output_dir = tmp_path / "outputs" / "atac" / "de_plots"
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
            str(pfm),
            "--motifs",
            "TF_A",
            "--width",
            "6",
            "--n-background",
            "3",
            "--top-n-motifs",
            "1",
            "--top-n-markers",
            "3",
            "--max-cells",
            "4",
            "--include-fragment-plots",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    expected_figures = {
        "embedding_clusters.html",
        "embedding_focus_motif.html",
        "motif_dotplot.html",
        "motif_matrix.html",
        "motif_violin.html",
        "peak_marker_heatmap.html",
        "peak_marker_matrix_heatmap.html",
        "motif_marker_heatmap.html",
        "motif_de_heatmap.html",
        "motif_enrichment_heatmap.html",
        "motif_enrichment_scatter.html",
        "sequence_logo.html",
        "var_deviations.html",
        "motif_groups.html",
        "peak_groups.html",
        "browser_track.html",
        "fragment_sizes.html",
        "tss_enrichment.html",
    }
    for filename in expected_figures:
        path = output_dir / "figures" / filename
        assert path.exists() and path.stat().st_size > 0, (filename, result.stderr)

    expected_tables = {
        "peak_de_markers.csv",
        "peak_de_summary.csv",
        "motif_de_markers.csv",
        "motif_de_significance.csv",
        "motif_cluster_means.csv",
        "top_variable_motifs.csv",
        "motif_enrichment.csv",
        "plots_de_scatac_manifest.json",
        "plots_de_scatac.h5ad",
    }
    for filename in expected_tables:
        path = output_dir / filename
        assert path.exists() and path.stat().st_size > 0, filename

    peak_markers = pd.read_csv(output_dir / "peak_de_markers.csv")
    assert {"group", "name", "Log2FC", "FDR"} <= set(peak_markers.columns)
    assert not peak_markers.empty
    motif_markers = pd.read_csv(output_dir / "motif_de_markers.csv")
    assert {"group", "name", "MeanDiff", "FDR"} <= set(motif_markers.columns)
    assert not motif_markers.empty

    manifest = json.loads(
        (output_dir / "plots_de_scatac_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "success"
    assert manifest["dataset"]["n_obs"] == 12
    assert manifest["dataset"]["n_vars"] == 8
    assert manifest["motif_analysis"]["motif_names"] == ["TF_A"]
    assert manifest["h5ad"]["path"].endswith("plots_de_scatac.h5ad")

    saved = ad.read_h5ad(output_dir / "plots_de_scatac.h5ad")
    assert saved.obsm["X_tsne"].shape == (12, 2)
    assert "MotifMatrix_z" in saved.obsm
    assert saved.uns["PeakDE_groups"].tolist() == ["A", "B", "C"]
    assert saved.uns["MotifDE_groups"].tolist() == ["A", "B", "C"]
    assert saved.uns["PeakDE_FDR"].shape == (8, 3)
    assert saved.uns["MotifDE_FDR"].shape == (1, 3)
