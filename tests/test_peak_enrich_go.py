import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "peak_enrich_go.py"


def _write_database(path: Path) -> None:
    payload = {
        "schema_version": 1,
        "source": "test_database",
        "manifest": {"source": "test_database"},
        "species": {
            "human": {
                "collections": {
                    "CUSTOM": [
                        [
                            "PATH_A",
                            "Planted pathway A",
                            "PATH_A",
                            ["G1", "G2", "G3"],
                        ],
                        [
                            "PATH_B",
                            "Planted pathway B",
                            "PATH_B",
                            ["G4", "G5", "G6"],
                        ],
                        [
                            "PATH_C",
                            "Background pathway C",
                            "PATH_C",
                            ["G7", "G8"],
                        ],
                    ]
                }
            }
        },
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _write_input_h5ad(tmp_path: Path) -> tuple[Path, Path]:
    from pyguanaco.footprinting import PWMatrix, add_motif_annotations

    gene_annotation = pd.DataFrame(
        [
            {
                "gene_id": f"ENSG{index + 1}",
                "gene_name": f"G{index + 1}",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 1000 + index * 2000,
                "end": 1800 + index * 2000,
                "strand": "+",
                "tss": 1000 + index * 2000,
            }
            for index in range(8)
        ]
    )
    peak_starts = [950, 2950, 4950, 7950, 9950, 11950, 13950, 15950, 19000, 21000]
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * len(peak_starts),
            "start": peak_starts,
            "end": [start + 100 for start in peak_starts],
            "nearest_gene": [
                f"G{index + 1}" if index < 8 else ""
                for index in range(len(peak_starts))
            ],
            "peak_type": [
                "promoter" if index < 8 else "distal"
                for index in range(len(peak_starts))
            ],
        },
        index=[f"p{index + 1}" for index in range(len(peak_starts))],
    )
    matrix = np.zeros((12, len(peak_starts)), dtype=np.float32)
    matrix[:6, 0:3] = [8.0, 6.0, 3.0]
    matrix[6:, 0:3] = [1.0, 0.0, 0.0]
    matrix[:6, 3:6] = [0.0, 0.0, 1.0]
    matrix[6:, 3:6] = [8.0, 6.0, 3.0]
    matrix[:, 6:10] = 1.0
    adata = ad.AnnData(
        X=sparse.csr_matrix(matrix),
        obs=pd.DataFrame(
            {
                "Clusters": pd.Categorical(
                    ["1"] * 6 + ["2"] * 6,
                    categories=["1", "2"],
                ),
                "n_fragments": np.linspace(500, 1600, 12),
                "tss_fraction": np.linspace(0.2, 0.35, 12),
            },
            index=[f"cell_{index}" for index in range(12)],
        ),
        var=var,
    )
    adata.uns["gene_annotation"] = gene_annotation

    fragments = tmp_path / "fragments.tsv.gz"
    rows = []
    for cell_index in range(12):
        barcode = f"cell_{cell_index}"
        for peak_start in peak_starts[:6]:
            rows.append(
                (
                    "chr1",
                    peak_start + 20,
                    peak_start + 70,
                    barcode,
                    1,
                )
            )
        rows.append(
            (
                "chr1",
                peak_starts[0] - 140,
                peak_starts[0] - 100,
                barcode,
                1,
            )
        )
    rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for chrom, start, end, barcode, count in rows:
            handle.write(
                f"{chrom}\t{start}\t{end}\t{barcode}\t{count}\n"
            )
    adata.uns["fragments_path"] = str(fragments)
    adata.uns["genome"] = {"genome": "GRCh38"}

    motif_matrix = np.full((4, 6), 0.01, dtype=float)
    motif = [0, 1, 2, 3, 0, 1]
    for position, base in enumerate(motif):
        motif_matrix[base, position] = 0.94
    motif_matrix /= motif_matrix.sum(axis=0, keepdims=True)
    pwm = PWMatrix(
        pwm_id="FOO_M1",
        name="FOO",
        tf_name="FOO",
        matrix=motif_matrix,
    )
    sequences = [
        "TTTTTACGTACTTTTTTTTTT" if index < 6 else "TTTTTTTTTTTTTTTTTTTT"
        for index in range(len(peak_starts))
    ]
    add_motif_annotations(
        adata,
        motif_pwms=[pwm],
        peak_sequences=sequences,
        cut_off=0.01,
        force=True,
        verbose=False,
    )
    input_path = tmp_path / "input.h5ad"
    adata.write_h5ad(input_path)
    return input_path, fragments


def test_peak_enrich_go_script_runs_three_methods(tmp_path):
    input_path, _ = _write_input_h5ad(tmp_path)
    database = tmp_path / "custom_db.json.gz"
    _write_database(database)
    output_dir = tmp_path / "enrich"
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
            "--database-dir",
            str(database),
            "--categories",
            "CUSTOM",
            "--groupby",
            "Clusters",
            "--n-peaks",
            "2",
            "--n-modules",
            "2",
            "--n-permutations",
            "4",
            "--min-set-size",
            "2",
            "--max-set-size",
            "20",
            "--max-dist",
            "1500",
            "--distance-decay",
            "1000",
            "--metabolic-distance-decay",
            "1000",
            "--top-terms",
            "5",
            "--max-cells-de",
            "20",
            "--figure-format",
            "html",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    markers = pd.read_csv(output_dir / "peak_markers_top2.csv")
    assert set(markers["group"].astype(str)) == {"1", "2"}
    assert markers.groupby("group").size().tolist() == [2, 2]
    for method in ("bag", "module", "tf"):
        path = output_dir / f"enrichment_{method}.csv"
        assert path.exists() and path.stat().st_size > 0
    comparison = pd.read_csv(output_dir / "method_comparison.csv")
    assert set(comparison["group"].astype(str)) == {"1", "2"}
    assert {
        "top5_jaccard_BAG_Module",
        "nes_spearman_BAG_TF",
    } <= set(comparison.columns)
    assert (output_dir / "top_terms_comparison.csv").exists()
    assert (output_dir / "peak_markers_summary.csv").exists()
    assert (output_dir / "peak_enrich_go.h5ad").exists()
    manifest = json.loads(
        (output_dir / "peak_enrich_go_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["status"] == "success"
    assert manifest["methods"] == ["BAG-Peak2GO", "Module-Peak2GO", "TF-mediated"]

    for figure_name in (
        "peak2go_bag_dotplot.html",
        "peak2go_module_dotplot.html",
        "peak2go_tf_dotplot.html",
        "peak2go_method_comparison.html",
        "peak2go_bag_pathway_activity.html",
    ):
        path = output_dir / "figures" / figure_name
        assert path.exists() and path.stat().st_size > 0

    saved = ad.read_h5ad(output_dir / "peak_enrich_go.h5ad")
    for key in (
        "Peak2GO_BAG",
        "Peak2GO_Module",
        "Peak2GO_TF",
        "Peak2GO_Comparison",
    ):
        assert key in saved.uns
    assert "Peak2GO_BAGPathwayActivity" in saved.obsm
