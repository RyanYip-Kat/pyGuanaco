import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_testdata.py"


@pytest.fixture
def tiny_h5ad(tmp_path):
    rng = np.random.default_rng(7)
    n_obs, n_vars = 12, 8
    obs = pd.DataFrame(
        {"celltype": pd.Categorical(["A", "B"] * 6), "sample": ["s1", "s2"] * 6},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(
        {"highly_variable": [True, True, False, True, False, True, False, True]},
        index=[f"G{i}" for i in range(n_vars)],
    )
    counts = rng.poisson(1.0, size=(n_obs, n_vars)).astype(float)
    data = ad.AnnData(X=np.log1p(counts), obs=obs, var=var)
    data.layers["counts"] = counts
    data.obsm["X_umap"] = rng.normal(size=(n_obs, 2)).astype(np.float32)
    path = tmp_path / "input.h5ad"
    data.write_h5ad(path)
    return path


def test_validate_only_accepts_complete_dataset(tiny_h5ad):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(tiny_h5ad), "--validate-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "12 x 8" in result.stdout
    assert "X_umap" in result.stdout


def test_prepare_subset_writes_compact_h5ad(tiny_h5ad, tmp_path):
    output = tmp_path / "subset.h5ad"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(tiny_h5ad),
            "--output",
            str(output),
            "--n-cells",
            "4",
            "--n-genes",
            "3",
            "--seed",
            "11",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.exists()
    subset = ad.read_h5ad(output, backed="r")
    assert subset.n_obs == 4
    assert subset.n_vars == 3
    assert "counts" in subset.layers
    assert subset.obsm["X_umap"].shape == (4, 2)
