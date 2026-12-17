import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco import SingleCellView, plot_embedding
from pyguanaco.footprinting import (
    PWMatrix,
    add_bgd_peaks,
    add_deviations_matrix,
    add_motif_annotations,
    get_matches,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "process_10x_atac.py"


def _write_10x_h5(
    path: Path,
    matrix_cells_by_features: np.ndarray,
    *,
    feature_ids: list[str],
    feature_names: list[str],
    feature_types: list[str],
    barcodes: list[str],
    genome: str = "GRCh38",
) -> None:
    matrix_features_by_cells = sparse.csc_matrix(matrix_cells_by_features.T)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("matrix")
        group.create_dataset(
            "barcodes",
            data=np.asarray(barcodes, dtype="S"),
        )
        group.create_dataset(
            "data",
            data=matrix_features_by_cells.data.astype(np.int32),
        )
        group.create_dataset(
            "indices",
            data=matrix_features_by_cells.indices.astype(np.int64),
        )
        group.create_dataset(
            "indptr",
            data=matrix_features_by_cells.indptr.astype(np.int64),
        )
        group.create_dataset(
            "shape",
            data=np.asarray(matrix_features_by_cells.shape, dtype=np.int32),
        )
        features = group.create_group("features")
        features.create_dataset("id", data=np.asarray(feature_ids, dtype="S"))
        features.create_dataset("name", data=np.asarray(feature_names, dtype="S"))
        features.create_dataset(
            "feature_type",
            data=np.asarray(feature_types, dtype="S"),
        )
        features.create_dataset(
            "genome",
            data=np.asarray([genome] * len(feature_ids), dtype="S"),
        )


@pytest.fixture
def tenx_outs(tmp_path):
    outs = tmp_path / "UVR-17-Q-ATAC" / "outs"
    outs.mkdir(parents=True)
    barcodes = ["AA-1", "CC-1", "GG-1", "TT-1"]
    peak_ids = [
        "chr1:10-30",
        "chr1:50-70",
        "chr1:90-110",
        "chr1:130-150",
    ]
    peak_counts = np.array(
        [
            [1, 0, 2, 0],
            [0, 1, 0, 3],
            [2, 0, 1, 0],
            [0, 2, 0, 1],
        ],
        dtype=np.int32,
    )
    _write_10x_h5(
        outs / "filtered_peak_bc_matrix.h5",
        peak_counts,
        feature_ids=peak_ids,
        feature_names=peak_ids,
        feature_types=["Peaks"] * 4,
        barcodes=barcodes,
    )

    (outs / "peaks.bed").write_text(
        "chr1\t10\t30\n"
        "chr1\t50\t70\n"
        "chr1\t90\t110\n"
        "chr1\t130\t150\n",
        encoding="utf-8",
    )

    pd.DataFrame(
        {
            "barcode": barcodes + ["ZZ-1"],
            "total": [100, 200, 300, 400, 5],
            "duplicate": [10, 20, 30, 40, 0],
            "passed_filters": [90, 180, 270, 360, 5],
            "cell_id": ["_cell_0", "_cell_1", "_cell_2", "_cell_3", ""],
            "is__cell_barcode": [1, 1, 1, 1, 0],
            "TSS_fragments": [9, 18, 27, 36, 0],
            "peak_region_fragments": [40, 80, 120, 160, 0],
        }
    ).to_csv(outs / "singlecell.csv", index=False)
    fragments = outs / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for start, end, barcode, count in (
            (95, 110, "AA-1", 1),
            (96, 112, "AA-1", 1),
            (97, 115, "AA-1", 1),
            (98, 120, "AA-1", 1),
            (99, 125, "AA-1", 1),
            (45, 70, "CC-1", 1),
            (46, 80, "CC-1", 1),
            (47, 90, "CC-1", 1),
            (500, 520, "GG-1", 1),
        ):
            handle.write(
                f"chr1\t{start}\t{end}\t{barcode}\t{count}\n"
            )

    (outs / "peak_annotation.tsv").write_text(
        "peak\tgene\tdistance\tpeak_type\n"
        "chr1_10_30\tG1\t0\tpromoter\n"
        "chr1_50_70\tG2\t10\tpromoter\n"
        "chr1_90_110\tG3\t20\tdistal\n"
        "chr1_130_150\tG4\t-30\tdistal\n",
        encoding="utf-8",
    )

    motif_counts = np.array(
        [
            [1, 0],
            [0, 1],
            [2, 0],
            [0, 2],
        ],
        dtype=np.int32,
    )
    _write_10x_h5(
        outs / "filtered_tf_bc_matrix.h5",
        motif_counts,
        feature_ids=["GATA1_MA0001", "CEBPA_MA0002"],
        feature_names=["GATA1", "CEBPA"],
        feature_types=["Motifs", "Motifs"],
        barcodes=barcodes,
    )

    lsa_dir = outs / "analysis" / "lsa" / "15_components"
    lsa_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "Barcode": barcodes,
            "PC-1": [1.0, 2.0, 3.0, 4.0],
            "PC-2": [2.0, 3.0, 5.0, 4.0],
        }
    ).to_csv(lsa_dir / "projection.csv", index=False)
    pd.DataFrame(
        {
            "PC": [1, 2],
            "Proportion.Variance.Explained": [0.7, 0.2],
        }
    ).to_csv(lsa_dir / "variance.csv", index=False)
    pd.DataFrame(
        {
            "Feature": peak_ids,
            "Normalized.Dispersion": [0.5, 1.5, 2.5, -1.0],
        }
    ).to_csv(lsa_dir / "dispersion.csv", index=False)
    pd.DataFrame({"Feature": [peak_ids[0], peak_ids[2]]}).to_csv(
        lsa_dir / "features_selected.csv",
        index=False,
    )
    pd.DataFrame(
        {
            "PC": [1, 2],
            peak_ids[0]: [1.0, -1.0],
            peak_ids[1]: [2.0, 0.0],
            peak_ids[2]: [3.0, 1.0],
            peak_ids[3]: [4.0, 2.0],
        }
    ).to_csv(lsa_dir / "components.csv", index=False)

    tsne_dir = outs / "analysis" / "tsne" / "2_components"
    tsne_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "Barcode": barcodes,
            "TSNE-1": [0.1, 1.1, 2.1, 3.1],
            "TSNE-2": [0.2, 1.2, 2.2, 3.2],
        }
    ).to_csv(tsne_dir / "projection.csv", index=False)

    graph_dir = outs / "analysis" / "clustering" / "graphclust"
    graph_dir.mkdir(parents=True)
    pd.DataFrame({"Barcode": barcodes, "Cluster": [1, 2, 1, 2]}).to_csv(
        graph_dir / "clusters.csv",
        index=False,
    )
    kmeans_dir = outs / "analysis" / "clustering" / "kmeans_2_clusters"
    kmeans_dir.mkdir(parents=True)
    pd.DataFrame({"Barcode": barcodes, "Cluster": [0, 0, 1, 1]}).to_csv(
        kmeans_dir / "clusters.csv",
        index=False,
    )

    (outs / "summary.json").write_text(
        json.dumps(
            {
                "reference_assembly": "GRCh38",
                "reference_annotation": "gencode.v28.basic",
                "cellranger-atac_version": "1.2.0",
                "cells_detected": 4,
                "total_peaks_detected": 4,
            }
        ),
        encoding="utf-8",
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
        'chr1\ttest\tgene\t11\t30\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n'
        'chr1\ttest\tgene\t51\t70\t.\t+\t.\tgene_id "G2"; gene_name "G2";\n'
        'chr1\ttest\tgene\t91\t110\t.\t-\t.\tgene_id "G3"; gene_name "G3";\n'
        'chr1\ttest\tgene\t131\t150\t.\t+\t.\tgene_id "G4"; gene_name "G4";\n',
        encoding="utf-8",
    )
    return outs, fasta, gtf, peak_counts, motif_counts


def test_process_10x_atac_builds_pyguanaco_ready_h5ad(tenx_outs, tmp_path):
    outs, fasta, gtf, peak_counts, motif_counts = tenx_outs
    output = tmp_path / "converted" / "UVR-17-Q-ATAC.h5ad"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(outs),
            "--output",
            str(output),
            "--gtf",
            str(gtf),
            "--genome-fasta",
            str(fasta),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.exists() and output.stat().st_size > 0

    adata = ad.read_h5ad(output)
    assert adata.shape == (4, 4)
    assert sparse.issparse(adata.X)
    assert np.array_equal(adata.X.toarray(), peak_counts)
    assert adata.var_names.tolist() == [
        "chr1:10-30",
        "chr1:50-70",
        "chr1:90-110",
        "chr1:130-150",
    ]
    assert adata.var["chrom"].tolist() == ["chr1"] * 4
    assert adata.var["start"].tolist() == [10, 50, 90, 130]
    assert adata.var["end"].tolist() == [30, 70, 110, 150]
    assert adata.var["nearest_gene"].tolist() == ["G1", "G2", "G3", "G4"]
    assert adata.var["gene_distance"].tolist() == [0, 10, 20, -30]
    assert adata.var["peak_type"].tolist() == ["promoter", "promoter", "distal", "distal"]
    assert adata.var["lsi_selected"].tolist() == [True, False, True, False]
    assert np.allclose(
        adata.var["lsi_normalized_dispersion"].to_numpy(),
        [0.5, 1.5, 2.5, -1.0],
    )

    assert adata.obs_names.tolist() == ["AA-1", "CC-1", "GG-1", "TT-1"]
    assert adata.obs["n_counts"].tolist() == [3, 4, 3, 3]
    assert adata.obs["n_peaks"].tolist() == [2, 2, 2, 2]
    assert adata.obs["n_fragments"].tolist() == [90, 180, 270, 360]
    assert adata.obs["tss_fraction"].tolist() == pytest.approx([0.1] * 4)
    assert adata.obs["Clusters"].astype(str).tolist() == ["1", "2", "1", "2"]
    assert adata.obs["kmeans_2"].astype(str).tolist() == ["0", "0", "1", "1"]
    assert adata.obs["sample"].astype(str).tolist() == ["UVR-17-Q-ATAC"] * 4

    assert adata.obsm["X_lsi"].shape == (4, 2)
    assert adata.obsm["X_tsne"].shape == (4, 2)
    assert np.array_equal(adata.obsm["X_cellranger_motifs"], motif_counts)
    assert adata.varm["LSA_components"].shape == (4, 2)
    assert np.allclose(
        adata.varm["LSA_components"],
        [[1, -1], [2, 0], [3, 1], [4, 2]],
    )
    assert adata.uns["CellRangerMotif_names"].tolist() == ["GATA1", "CEBPA"]
    assert adata.uns["genome"]["fasta"] == str(fasta)
    assert adata.uns["genome"]["gtf"] == str(gtf)
    assert len(adata.uns["gene_annotation"]) == 4
    assert adata.uns["cellranger_summary"]["reference_assembly"] == "GRCh38"

    view = SingleCellView(adata, embedding_key="X_tsne")
    assert view.peak_matrix().shape == (4, 4)
    assert view.peak_coordinates().index.tolist() == adata.var_names.tolist()
    assert plot_embedding(view, "Clusters").data

    pwm_matrix = np.full((4, 6), 0.01)
    for row, column in [(0, 0), (1, 1), (2, 2), (3, 3), (3, 4), (2, 5)]:
        pwm_matrix[row, column] = 0.97
    pwm_matrix /= pwm_matrix.sum(axis=0, keepdims=True)
    pwm = PWMatrix("M1", "M1", matrix=pwm_matrix)
    add_motif_annotations(
        adata,
        motif_pwms=[pwm],
        genome_fasta=str(fasta),
        force=True,
        verbose=False,
    )
    assert get_matches(adata, "Motif").toarray().tolist() == [[1.0], [0.0], [0.0], [0.0]]
    add_bgd_peaks(
        adata,
        genome_fasta=str(fasta),
        n_iterations=3,
        force=True,
        verbose=False,
    )
    add_deviations_matrix(adata, force=True, verbose=False)
    assert adata.obsm["MotifMatrix_z"].shape == (4, 1)


def test_process_10x_atac_run_qc_filters_and_writes_artifacts(
    tenx_outs,
    tmp_path,
):
    outs, fasta, gtf, _, _ = tenx_outs
    output = tmp_path / "converted" / "UVR-17-Q-ATAC.h5ad"
    qc_dir = tmp_path / "qc"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(outs),
            "--output",
            str(output),
            "--gtf",
            str(gtf),
            "--genome-fasta",
            str(fasta),
            "--run-qc",
            "--qc-dir",
            str(qc_dir),
            "--qc-figure-format",
            "html",
            "--qc-min-frags",
            "2",
            "--qc-max-frags",
            "100",
            "--qc-min-tss",
            "0.1",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    filtered = ad.read_h5ad(output)
    assert filtered.obs_names.tolist() == ["AA-1", "CC-1"]
    assert filtered.obs["PassQC"].tolist() == [True, True]
    assert "ATAC_QC" in filtered.uns
    assert (qc_dir / "atac_qc_metrics.csv").exists()
    assert (qc_dir / "atac_qc_summary.csv").exists()
    for figure_name in (
        "atac_qc_scatter.html",
        "atac_qc_distributions.html",
        "atac_qc_pass_summary.html",
    ):
        path = qc_dir / "figures" / figure_name
        assert path.exists() and path.stat().st_size > 0
