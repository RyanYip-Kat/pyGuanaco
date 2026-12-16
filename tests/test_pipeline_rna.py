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
SCRIPT = ROOT / "pipeline_rna.py"


@pytest.fixture
def pipeline_input(tmp_path):
    n_obs = 12
    groups = ["B"] * 4 + ["CD4_T"] * 4 + ["NK"] * 4
    obs = pd.DataFrame(
        {
            "agg": pd.Categorical(groups, categories=["B", "CD4_T", "NK"]),
            "orig.ident": ["S1", "S2", "S1", "S2"] * 3,
        },
        index=[f"cell_{index:02d}" for index in range(n_obs)],
    )
    cd3d = np.array([0, 0, 1, 2, 3, 4, 5, 6, 2, 3, 4, 5], dtype=float)
    matrix = np.column_stack(
        [
            cd3d,
            np.array([9, 8, 7, 6, 1, 1, 0, 0, 3, 2, 2, 1], dtype=float),
            np.array([0, 1, 2, 1, 2, 3, 2, 3, 8, 9, 7, 8], dtype=float),
            np.array([1, 0, 1, 2, 5, 7, 8, 6, 1, 2, 0, 1], dtype=float),
        ]
    )
    data = ad.AnnData(
        X=sparse.csr_matrix(matrix),
        obs=obs,
        var=pd.DataFrame(index=["CD3D", "MS4A1", "NKG7", "LYZ"]),
    )
    data.obsm["X_umap"] = np.column_stack([np.arange(n_obs), np.arange(n_obs) % 3]).astype(
        np.float32
    )
    path = tmp_path / "pipeline_input.h5ad"
    data.write_h5ad(path)
    return path


def test_pipeline_rna_runs_complete_flow(pipeline_input, tmp_path):
    output_dir = tmp_path / "output" / "rna"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(pipeline_input),
            "--output-dir",
            str(output_dir),
            "--groupby",
            "agg",
            "--embedding-key",
            "X_umap",
            "--top-n-selection",
            "3",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    figure_names = {
        "dotplot_markers.html",
        "matrix_markers.html",
        "embedding_cd3d_selection.html",
        "embedding_agg.html",
        "violin_cd3d_by_agg.html",
        "overview_combined.html",
    }
    for name in figure_names:
        path = output_dir / "figures" / name
        assert path.exists() and path.stat().st_size > 0, name

    expected_files = {
        "group_summary.csv",
        "marker_group_statistics.csv",
        "selected_cells.csv",
        "cd3d_pairwise_statistics.csv",
        "cd3d_statistics.json",
        "report.html",
        "pipeline_manifest.json",
    }
    for name in expected_files:
        path = output_dir / name
        assert path.exists() and path.stat().st_size > 0, name

    selected = pd.read_csv(output_dir / "selected_cells.csv")
    assert selected["cell_id"].tolist() == ["cell_07", "cell_06", "cell_11"]
    assert selected["expression"].tolist() == pytest.approx([6.0, 5.0, 5.0])

    pair_results = pd.read_csv(output_dir / "cd3d_pairwise_statistics.csv")
    assert len(pair_results) == 3
    assert {"comparison", "pvalue", "pvalue_corrected"} <= set(pair_results.columns)

    statistics = json.loads((output_dir / "cd3d_statistics.json").read_text())
    assert statistics["kruskal_wallis"]["test"] == "Kruskal-Wallis"
    assert statistics["ols_model"]["test"] == "OLS"

    manifest = json.loads((output_dir / "pipeline_manifest.json").read_text())
    assert manifest["status"] == "success"
    assert manifest["dataset"]["n_obs"] == 12
    assert manifest["parameters"]["focus_gene"] == "CD3D"
    assert manifest["parameters"]["top_n_selection"] == 3
    assert manifest["genome_track"]["available"] is False
    assert manifest["outputs"]["figures"]
    assert manifest["outputs"]["results"]
