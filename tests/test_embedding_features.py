import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.plots import embedding as embedding_plots
from pyguanaco.plotting import embedding as plotting_embedding


@pytest.fixture
def feature_adata():
    raw = np.array(
        [
            [0, 20, 1],
            [2, 18, 2],
            [4, 16, 3],
            [6, 14, 4],
            [8, 12, 5],
            [10, 10, 6],
        ],
        dtype=np.float64,
    )
    integration = np.array(
        [
            [10, 60, 1],
            [20, 50, 2],
            [30, 40, 3],
            [40, 30, 4],
            [50, 20, 5],
            [60, 10, 6],
        ],
        dtype=np.float64,
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(raw),
        obs=pd.DataFrame(
            {"group": pd.Categorical(["A", "A", "B", "B", "C", "C"])},
            index=[f"c{index}" for index in range(6)],
        ),
        var=pd.DataFrame(index=["CD3D", "MS4A1", "CD14"]),
    )
    adata.obsm["X_umap"] = np.arange(12, dtype=np.float32).reshape(6, 2)
    adata.obsm["GeneScoreMatrix"] = sparse.csr_matrix(raw)
    adata.uns["GeneScoreMatrix_names"] = np.asarray(["CD3D", "MS4A1", "CD14"])
    adata.obsm["GeneIntegrationMatrix"] = sparse.csr_matrix(integration)
    adata.uns["GeneIntegrationMatrix_names"] = np.asarray(
        ["CD3D", "MS4A1", "CD14"]
    )
    pairs = np.array(
        [
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    adata.obsp["MAGIC_weights"] = sparse.csr_matrix(pairs)
    adata.uns["MAGIC_params"] = {"td": 2}
    return adata


def test_plot_embedding_features_returns_one_figure_per_requested_marker(
    feature_adata,
):
    plot_embedding_features = getattr(
        embedding_plots, "plot_embedding_features", None
    )
    assert plot_embedding_features is not None

    figures = plot_embedding_features(
        feature_adata,
        ["CD3D", "MS4A1"],
        matrix="GeneScoreMatrix",
        embedding="X_umap",
        quant_cut=None,
        log2_norm=False,
    )

    assert list(figures) == ["CD3D", "MS4A1"]
    assert np.allclose(
        figures["CD3D"].data[0].marker.color,
        [0, 2, 4, 6, 8, 10],
    )
    assert np.allclose(
        figures["MS4A1"].data[0].marker.color,
        [20, 18, 16, 14, 12, 10],
    )
    assert "GeneScoreMatrix" in figures["CD3D"].data[0].marker.colorbar.title.text


def test_plot_embedding_features_returns_single_figure_for_scalar_marker(
    feature_adata,
):
    plot_embedding_features = getattr(
        embedding_plots, "plot_embedding_features", None
    )
    assert plot_embedding_features is not None

    figure = plot_embedding_features(
        feature_adata,
        "CD3D",
        matrix="GeneIntegrationMatrix",
        log2_norm=False,
        quant_cut=None,
    )

    assert not isinstance(figure, dict)
    assert np.allclose(
        figure.data[0].marker.color,
        [10, 20, 30, 40, 50, 60],
    )


def test_plot_embedding_features_diffuses_only_requested_columns(
    feature_adata,
):
    plot_embedding_features = getattr(
        embedding_plots, "plot_embedding_features", None
    )
    assert plot_embedding_features is not None
    original_x = feature_adata.X.toarray().copy()
    original_obsm = set(feature_adata.obsm)

    figures = plot_embedding_features(
        feature_adata,
        ["CD3D", "MS4A1"],
        matrix="GeneScoreMatrix",
        impute_weights="MAGIC",
        quant_cut=None,
        log2_norm=False,
    )

    assert np.allclose(figures["CD3D"].data[0].marker.color, [1, 1, 5, 5, 9, 9])
    assert np.allclose(
        figures["MS4A1"].data[0].marker.color,
        [19, 19, 15, 15, 11, 11],
    )
    assert "MAGIC" in figures["CD3D"].data[0].marker.colorbar.title.text
    assert np.array_equal(feature_adata.X.toarray(), original_x)
    assert set(feature_adata.obsm) == original_obsm


def test_plot_embedding_features_clips_quantiles_before_log2(feature_adata):
    plot_embedding_features = getattr(
        embedding_plots, "plot_embedding_features", None
    )
    assert plot_embedding_features is not None
    feature_adata.obsm["GeneScoreMatrix"] = sparse.csr_matrix(
        np.array([[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [100, 100]], dtype=float)
    )
    feature_adata.uns["GeneScoreMatrix_names"] = np.asarray(["CD3D", "MS4A1"])

    figure = plot_embedding_features(
        feature_adata,
        "CD3D",
        matrix="GeneScoreMatrix",
        quant_cut=(0.0, 0.5),
        log2_norm=True,
    )

    expected = np.log2(np.array([0, 1, 2, 2.5, 2.5, 2.5]) + 1.0)
    assert np.allclose(figure.data[0].marker.color, expected)


def test_plot_embedding_comparison_builds_matrix_and_imputation_panels(
    feature_adata,
):
    plot_embedding_comparison = getattr(
        embedding_plots, "plot_embedding_comparison", None
    )
    assert plot_embedding_comparison is not None

    figure = plot_embedding_comparison(
        feature_adata,
        "CD3D",
        matrices=("GeneScoreMatrix", "GeneIntegrationMatrix"),
        impute_weights="MAGIC",
        compare_imputed=True,
        quant_cut=None,
        log2_norm=False,
        ncols=2,
    )

    titles = [annotation.text for annotation in figure.layout.annotations]
    assert titles == [
        "GeneScoreMatrix (raw)",
        "GeneScoreMatrix (MAGIC)",
        "GeneIntegrationMatrix (raw)",
        "GeneIntegrationMatrix (MAGIC)",
    ]
    assert len(figure.data) == 4
    assert np.allclose(figure.data[0].marker.color, [0, 2, 4, 6, 8, 10])
    assert np.allclose(figure.data[1].marker.color, [1, 1, 5, 5, 9, 9])
    assert np.allclose(figure.data[2].marker.color, [10, 20, 30, 40, 50, 60])
    assert np.allclose(
        figure.data[3].marker.color,
        [15, 15, 35, 35, 55, 55],
    )


def test_plot_embedding_comparison_uses_matrix_specific_default_normalization(
    feature_adata,
):
    plot_embedding_comparison = getattr(
        embedding_plots, "plot_embedding_comparison", None
    )
    assert plot_embedding_comparison is not None

    figure = plot_embedding_comparison(
        feature_adata,
        "CD3D",
        matrices=("GeneScoreMatrix", "GeneIntegrationMatrix"),
        impute_weights=None,
        compare_imputed=False,
        quant_cut=None,
    )

    assert len(figure.data) == 2
    assert np.allclose(
        figure.data[0].marker.color,
        np.log2(np.array([0, 2, 4, 6, 8, 10], dtype=float) + 1.0),
    )
    assert np.allclose(
        figure.data[1].marker.color,
        [10, 20, 30, 40, 50, 60],
    )


def test_plot_embedding_comparison_validates_requested_inputs(feature_adata):
    plot_embedding_comparison = getattr(
        embedding_plots, "plot_embedding_comparison", None
    )
    assert plot_embedding_comparison is not None

    with pytest.raises(KeyError, match="NOT_A_GENE"):
        plot_embedding_comparison(
            feature_adata,
            "NOT_A_GENE",
            matrices="GeneScoreMatrix",
            impute_weights=None,
        )
    with pytest.raises(ValueError, match="impute_weights"):
        plot_embedding_comparison(
            feature_adata,
            "CD3D",
            matrices="GeneScoreMatrix",
            impute_weights=None,
            compare_imputed=True,
        )


def test_embedding_feature_plots_are_reexported():
    import pyguanaco

    assert plotting_embedding.plot_embedding_features is (
        embedding_plots.plot_embedding_features
    )
    assert pyguanaco.plot_embedding_features is embedding_plots.plot_embedding_features
    assert pyguanaco.plot_embedding_comparison is (
        embedding_plots.plot_embedding_comparison
    )
