import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.reduction import (
    add_harmony,
    add_iterative_lsi,
    add_tsne,
    add_umap,
)
from pyguanaco.utils.atac import AtacDataError


@pytest.fixture
def atac_adata():
    counts = np.array(
        [
            [5, 2, 0, 1, 0, 0],
            [4, 3, 0, 1, 0, 0],
            [6, 1, 1, 0, 0, 0],
            [5, 0, 1, 1, 0, 0],
            [0, 0, 1, 0, 5, 2],
            [0, 1, 0, 0, 4, 3],
            [0, 0, 1, 0, 6, 1],
            [0, 0, 0, 1, 5, 2],
        ],
        dtype=np.int32,
    )
    obs = pd.DataFrame(
        {
            "sample": pd.Categorical(["s1"] * 4 + ["s2"] * 4),
            "n_fragments": [20, 22, 18, 24, 30, 32, 28, 35],
            "tss_fraction": [0.2, 0.22, 0.18, 0.24, 0.3, 0.32, 0.28, 0.35],
        },
        index=[f"c{i}" for i in range(8)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 6,
            "start": [0, 100, 200, 300, 400, 500],
            "end": [80, 180, 280, 380, 480, 580],
        },
        index=[f"p{i}" for i in range(6)],
    )
    adata = ad.AnnData(X=sparse.csr_matrix(counts), obs=obs, var=var)
    adata.layers["PeakCounts"] = sparse.csr_matrix(counts)
    return adata


def test_iterative_lsi_runs_on_anndata_and_writes_metadata(atac_adata):
    result = add_iterative_lsi(
        atac_adata,
        use_matrix="PeakCounts",
        name="IterativeLSI",
        iterations=2,
        var_features=4,
        dims_to_use=[0, 1],
        scale_dims_flag=True,
        outlier_quantiles=None,
        seed=1,
        force=True,
        verbose=False,
    )

    assert result is atac_adata
    coords = atac_adata.obsm["IterativeLSI"]
    assert coords.shape == (8, 2)
    assert np.isfinite(coords).all()
    assert atac_adata.uns["IterativeLSI_params"]["useMatrix"] == "PeakCounts"
    assert atac_adata.uns["IterativeLSI_params"]["iterations"] == 2
    assert atac_adata.uns["IterativeLSI_depth_correlations"].shape == (2, 2)
    assert len(atac_adata.uns["IterativeLSI_feature_selection"]) <= 4


def test_iterative_lsi_respects_force(atac_adata):
    add_iterative_lsi(
        atac_adata,
        var_features=4,
        dims_to_use=[0],
        outlier_quantiles=None,
        force=True,
        verbose=False,
    )
    original = atac_adata.obsm["IterativeLSI"].copy()
    add_iterative_lsi(
        atac_adata,
        var_features=3,
        dims_to_use=[0, 1],
        outlier_quantiles=None,
        force=False,
        verbose=False,
    )
    assert np.array_equal(atac_adata.obsm["IterativeLSI"], original)


def test_add_umap_and_tsne_store_two_dimensional_embeddings(atac_adata):
    add_iterative_lsi(
        atac_adata,
        var_features=4,
        dims_to_use=[0, 1],
        outlier_quantiles=None,
        force=True,
        verbose=False,
    )

    add_umap(
        atac_adata,
        reduced_dims="IterativeLSI",
        dims_to_use=[0, 1],
        n_neighbors=4,
        seed=1,
        force=True,
        verbose=False,
    )
    add_tsne(
        atac_adata,
        reduced_dims="IterativeLSI",
        dims_to_use=[0, 1],
        perplexity=2,
        seed=1,
        force=True,
    )

    assert atac_adata.obsm["X_umap"].shape == (8, 2)
    assert atac_adata.obsm["X_tsne"].shape == (8, 2)
    assert np.isfinite(atac_adata.obsm["X_umap"]).all()
    assert np.isfinite(atac_adata.obsm["X_tsne"]).all()
    assert atac_adata.uns["UMAP_params"]["reducedDims"] == "IterativeLSI"
    assert atac_adata.uns["TSNE_params"]["perplexity"] == 2


def test_harmony_requires_existing_reduced_dims(atac_adata):
    with pytest.raises(AtacDataError, match="IterativeLSI"):
        add_harmony(
            atac_adata,
            reduced_dims="IterativeLSI",
            group_by="sample",
            force=True,
            verbose=False,
        )


def test_harmony_reports_missing_optional_dependency(atac_adata, monkeypatch):
    atac_adata.obsm["IterativeLSI"] = np.arange(16, dtype=float).reshape(8, 2)
    monkeypatch.setitem(sys.modules, "harmonypy", None)

    with pytest.raises(ImportError, match="harmonypy"):
        add_harmony(
            atac_adata,
            reduced_dims="IterativeLSI",
            group_by="sample",
            force=True,
            verbose=False,
        )
