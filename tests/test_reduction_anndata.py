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
from pyguanaco.utils.atac import AtacDataError, resolve_reduced_dims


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


def test_iterative_lsi_applies_archr_top_feature_filter_quantile(atac_adata):
    counts = np.ones((6, 8), dtype=np.int32)
    counts[0, :] += np.arange(1, 9, dtype=np.int32)
    filtered = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(
            {"n_fragments": np.arange(10, 16, dtype=float)},
            index=[f"cell_{index}" for index in range(6)],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1"] * 8,
                "start": np.arange(8) * 10,
                "end": np.arange(8) * 10 + 5,
            },
            index=[f"p{index}" for index in range(8)],
        ),
    )

    add_iterative_lsi(
        filtered,
        name="FilteredLSI",
        var_features=2,
        total_features=8,
        filter_quantile=0.5,
        dims_to_use=[0],
        iterations=1,
        outlier_quantiles=None,
        force=True,
        verbose=False,
    )

    assert filtered.uns["FilteredLSI_feature_selection"].tolist() == ["p2", "p3"]


def test_iterative_lsi_excludes_requested_chromosomes(atac_adata):
    atac_adata.var.loc["p4", "chrom"] = "chrM"
    atac_adata.var.loc["p5", "chrom"] = "chrM"

    add_iterative_lsi(
        atac_adata,
        name="ExcludedLSI",
        var_features=5,
        dims_to_use=[0],
        iterations=1,
        outlier_quantiles=None,
        exclude_chr=["chrM"],
        force=True,
        verbose=False,
    )

    selected = atac_adata.uns["ExcludedLSI_feature_selection"].tolist()
    assert selected == ["p0", "p1", "p2", "p3"]


def test_iterative_lsi_selects_variable_features_with_archr_group_normalization():
    from pyguanaco.reduction.iterative_lsi import _select_iterative_features

    matrix = sparse.csr_matrix(
        np.array(
            [
                [100, 1, 100],
                [100, 1, 100],
                [10, 10, 1],
                [10, 10, 1],
            ],
            dtype=float,
        )
    )

    selected = _select_iterative_features(
        matrix,
        clusters=np.array([0, 0, 1, 1]),
        n_select=2,
        method="var",
        scale_to=100,
    )

    assert selected.tolist() == [1, 2]


def test_iterative_lsi_limits_iterative_features_to_archr_total_features():
    from pyguanaco.reduction.iterative_lsi import _select_iterative_features

    matrix = sparse.csr_matrix(
        np.array(
            [
                [500, 500, 1, 1],
                [500, 500, 1, 1],
                [1, 1, 100, 100],
                [1, 1, 100, 100],
            ],
            dtype=float,
        )
    )

    selected = _select_iterative_features(
        matrix,
        clusters=np.array([0, 0, 1, 1]),
        n_select=2,
        method="var",
        scale_to=100,
        first_selection="top",
        total_features=2,
    )

    assert selected.tolist() == [0, 1]


def test_tfidf_method_two_uses_archr_feature_sums_without_binarization():
    from pyguanaco.reduction.iterative_lsi import _tfidf_transform

    matrix = sparse.csr_matrix(np.array([[2.0, 1.0], [1.0, 0.0]]))
    transformed = _tfidf_transform(matrix, method=2, scale_to=1000)
    expected = np.array(
        [
            [
                np.log1p((2.0 / 3.0) * (2.0 / 3.0) * 1000.0),
                np.log1p((1.0 / 3.0) * 2.0 * 1000.0),
            ],
            [np.log1p((2.0 / 3.0) * 1000.0), 0.0],
        ]
    )

    assert np.allclose(transformed.toarray(), expected)


def test_archr_quick_clusters_respects_max_clusters():
    from pyguanaco.reduction.iterative_lsi import _archr_quick_clusters

    rng = np.random.default_rng(4)
    coordinates = np.vstack(
        [
            rng.normal(loc=np.array([0.0, 0.0]), scale=0.05, size=(12, 2)),
            rng.normal(loc=np.array([5.0, 5.0]), scale=0.05, size=(12, 2)),
            rng.normal(loc=np.array([10.0, 10.0]), scale=0.05, size=(12, 2)),
        ]
    )

    labels = _archr_quick_clusters(
        coordinates,
        cluster_params={"resolution": 2.0, "maxClusters": 2},
        seed=1,
        filter_bias=False,
        threads=1,
    )

    assert len(np.unique(labels)) == 2


def test_iterative_lsi_depth_correlations_use_archr_scaling(atac_adata):
    add_iterative_lsi(
        atac_adata,
        name="CorrelationLSI",
        iterations=1,
        var_features=4,
        dims_to_use=[0, 1],
        outlier_quantiles=None,
        force=True,
        verbose=False,
    )
    coordinates = np.asarray(atac_adata.obsm["CorrelationLSI"], dtype=float)
    row_scaled = coordinates - coordinates.mean(axis=1, keepdims=True)
    row_scaled /= row_scaled.std(axis=1, ddof=1, keepdims=True)
    log_depth = np.log10(atac_adata.obs["n_fragments"].to_numpy(dtype=float) + 1.0)
    expected = np.array(
        [
            abs(np.corrcoef(row_scaled[:, dimension], log_depth)[0, 1])
            for dimension in range(row_scaled.shape[1])
        ]
    )

    stored = np.abs(
        np.asarray(atac_adata.uns["CorrelationLSI_depth_correlations"], dtype=float)[
            1
        ]
    )
    assert np.allclose(stored, expected)


def test_iterative_lsi_records_archr_default_parameters(atac_adata):
    add_iterative_lsi(
        atac_adata,
        var_features=4,
        dims_to_use=[0, 1],
        force=True,
        verbose=False,
    )

    params = atac_adata.uns["IterativeLSI_params"]
    assert params["firstSelection"] == "top"
    assert params["selectionMethod"] == "var"
    assert params["scaleDims"] is True
    assert params["scaleTo"] == 10_000
    assert params["binarize"] is True
    assert params["outlierQuantiles"] == [0.02, 0.98]
    assert params["filterBias"] is True
    assert params["sampleCellsPre"] == 10_000
    assert params["projectCellsPre"] is False
    assert params["sampleCellsFinal"] is None
    assert params["totalFeatures"] == 500_000
    assert params["filterQuantile"] == pytest.approx(0.995)
    assert params["excludeChr"] == []
    assert params["keepZeroLSI"] is False


def test_iterative_lsi_filters_depth_outliers_and_projects_them_back():
    counts = np.zeros((10, 4), dtype=float)
    for index in range(10):
        counts[index, index % 4] = index + 1
    outliers = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(
            {"n_fragments": np.arange(1, 11, dtype=float)},
            index=[f"cell_{index}" for index in range(10)],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1"] * 4,
                "start": np.arange(4) * 10,
                "end": np.arange(4) * 10 + 5,
            },
            index=[f"p{index}" for index in range(4)],
        ),
    )

    add_iterative_lsi(
        outliers,
        name="OutlierLSI",
        iterations=1,
        var_features=4,
        dims_to_use=[0, 1],
        binarize=False,
        first_selection="var",
        outlier_quantiles=(0.1, 0.9),
        force=True,
        verbose=False,
    )

    assert outliers.uns["OutlierLSI_outliers"].tolist() == ["cell_0", "cell_9"]
    assert np.isfinite(outliers.obsm["OutlierLSI"]).all()


def test_resolve_reduced_dims_uses_archr_row_zscores(atac_adata):
    atac_adata.obsm["ScaledLSI"] = np.array(
        [
            [0.0, 1.0, 3.0],
            [1.0, 2.0, 6.0],
            [2.0, 1.0, 3.0],
            [4.0, 5.0, 6.0],
            [3.0, 2.0, 1.0],
            [8.0, 7.0, 6.0],
            [2.0, 4.0, 8.0],
            [1.0, 3.0, 5.0],
        ]
    )
    atac_adata.uns["ScaledLSI_params"] = {"scaleDims": True}

    scaled = resolve_reduced_dims(
        atac_adata,
        "ScaledLSI",
        scale_dims=None,
        cor_cutoff=None,
    )

    assert np.allclose(scaled.mean(axis=1), 0.0)
    assert np.allclose(scaled.std(axis=1, ddof=1), 1.0)


def test_resolve_reduced_dims_handles_single_surviving_dimension(atac_adata):
    atac_adata.obsm["OneDimLSI"] = np.arange(8, dtype=float)[:, None]
    atac_adata.uns["OneDimLSI_params"] = {"scaleDims": True}

    scaled = resolve_reduced_dims(
        atac_adata,
        "OneDimLSI",
        scale_dims=None,
        cor_cutoff=None,
    )

    assert scaled.shape == (8, 1)
    assert np.isfinite(scaled).all()
    assert np.allclose(scaled, 0.0)


def test_add_umap_and_tsne_store_two_dimensional_embeddings(atac_adata):
    atac_adata.obs["n_fragments"] = 1.0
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


def test_add_umap_records_archr_defaults_and_scaling_metadata(atac_adata):
    atac_adata.obs["n_fragments"] = 1.0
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
        seed=1,
        force=True,
        verbose=False,
    )

    params = atac_adata.uns["UMAP_params"]
    assert params["nNeighbors"] == 40
    assert params["effectiveNeighbors"] == 7
    assert params["minDist"] == pytest.approx(0.4)
    assert params["metric"] == "cosine"
    assert params["scaleDims"] is True
    assert params["corCutOff"] == pytest.approx(0.75)
    assert params["dimsToUse"] == [0, 1]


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
