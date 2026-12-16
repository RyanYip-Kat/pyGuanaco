import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.de import get_marker_features, get_marker_genes


@pytest.fixture
def rna_de_adata():
    counts = np.array(
        [
            [20, 18, 1, 0, 0, 0],
            [22, 19, 0, 1, 0, 0],
            [19, 20, 0, 0, 0, 0],
            [21, 17, 1, 1, 0, 0],
            [0, 0, 1, 0, 21, 19],
            [0, 1, 0, 1, 20, 18],
            [1, 0, 0, 0, 18, 22],
            [0, 0, 1, 1, 19, 20],
        ],
        dtype=np.int32,
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(["A"] * 4 + ["B"] * 4, categories=["A", "B"]),
            "n_counts": counts.sum(axis=1),
        },
        index=[f"cell_{index}" for index in range(8)],
    )
    var = pd.DataFrame(index=[f"g{index}" for index in range(6)])
    adata = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=obs,
        var=var,
    )
    adata.layers["scaled"] = counts.astype(float) / 10.0
    return adata


def test_de_finds_rna_group_markers_from_x(rna_de_adata):
    result = get_marker_features(
        rna_de_adata,
        group_by="group",
        use_matrix="X",
        bias=[],
        norm_by="none",
        test_method="wilcoxon",
        max_cells=10,
        verbose=False,
    )

    assert result["groups"] == ["A", "B"]
    assert list(result["features"]["name"]) == [f"g{index}" for index in range(6)]
    log2fc = result["assays"]["Log2FC"]
    assert log2fc[0, 0] > 2
    assert log2fc[4, 1] > 2
    assert result["assays"]["AUC"][0, 0] > 0.5
    assert result["assays"]["FDR"].shape == (6, 2)

    markers = get_marker_genes(
        result,
        "A",
        fdr_threshold=1.0,
        log2fc_threshold=0.5,
        top_n=2,
        direction="up",
    )
    assert set(markers["name"]) == {"g0", "g1"}


def test_de_gene_score_matrix_tolerates_categorical_peak_metadata(
    rna_de_adata,
):
    adata = rna_de_adata.copy()
    adata.var["chrom"] = pd.Categorical(["chr1"] * adata.n_vars)
    adata.obsm["GeneScoreMatrix"] = adata.X.copy()
    gene_names = np.asarray([f"Gene{index}" for index in range(adata.n_vars)])
    adata.uns["GeneScoreMatrix_names"] = gene_names

    result = get_marker_features(
        adata,
        group_by="group",
        use_matrix="GeneScoreMatrix",
        bias=[],
        norm_by="none",
        test_method="wilcoxon",
        verbose=False,
    )

    assert list(result["features"]["name"]) == gene_names.tolist()
    assert result["assays"]["FDR"].shape == (adata.n_vars, 2)


def test_de_supports_explicit_contrast_and_layer(rna_de_adata):
    contrast = get_marker_features(
        rna_de_adata,
        group_by="group",
        use_groups=["A"],
        bgd_groups=["B"],
        use_matrix="X",
        bias=[],
        norm_by="none",
        max_cells=10,
        verbose=False,
    )
    assert contrast["groups"] == ["A"]
    assert contrast["assays"]["Mean"][0, 0] == pytest.approx(20.5)
    assert contrast["assays"]["MeanBGD"][0, 0] == pytest.approx(0.25)
    assert contrast["assays"]["Mean"][4, 0] < contrast["assays"]["MeanBGD"][4, 0]

    layer_result = get_marker_features(
        rna_de_adata,
        group_by="group",
        use_matrix="scaled",
        bias=[],
        norm_by="none",
        max_cells=10,
        verbose=False,
    )
    assert layer_result["assays"]["Mean"][0, 0] == pytest.approx(2.05)
    assert layer_result["assays"]["Mean"][4, 1] == pytest.approx(1.95)


@pytest.mark.parametrize("method", ["wilcoxon", "ttest", "binomial"])
def test_de_supports_all_statistical_methods(rna_de_adata, method):
    result = get_marker_features(
        rna_de_adata,
        group_by="group",
        use_matrix="X",
        bias=[],
        norm_by="none",
        test_method=method,
        verbose=False,
    )

    assays = result["assays"]
    assert set(assays) >= {"Log2FC", "Mean", "MeanBGD", "Pval", "FDR"}
    assert np.isfinite(assays["Pval"]).all()
    assert np.all((assays["Pval"] >= 0) & (assays["Pval"] <= 1))


def test_de_uses_library_normalization_for_count_matrices(rna_de_adata):
    result = get_marker_features(
        rna_de_adata,
        group_by="group",
        use_matrix="X",
        bias=[],
        norm_by=None,
        scale_to=10_000,
        verbose=False,
    )

    assert result["assays"]["Mean"][0, 0] > 1_000
    assert result["params"]["normBy"] == "library_size"


def test_de_supports_motif_matrix_and_clustering_compatibility(rna_de_adata):
    motif_adata = rna_de_adata.copy()
    motif_adata.obsm["MotifMatrix_z"] = np.array(
        [
            [3.0, -1.0],
            [2.5, -1.5],
            [2.8, -1.2],
            [2.2, -1.8],
            [-1.0, 3.0],
            [-1.5, 2.5],
            [-1.2, 2.8],
            [-1.8, 2.2],
        ],
        dtype=np.float32,
    )
    motif_adata.uns["MotifMatrix_names"] = np.asarray(["TF_A", "TF_B"])

    motif_result = get_marker_features(
        motif_adata,
        group_by="group",
        use_matrix="MotifMatrix",
        bias=[],
        verbose=False,
    )
    assert list(motif_result["features"]["name"]) == ["TF_A", "TF_B"]
    assert motif_result["assays"]["MeanDiff"][0, 0] > 3
    assert np.allclose(
        motif_result["assays"]["Log2FC"],
        motif_result["assays"]["MeanDiff"],
    )

    from pyguanaco.clustering import get_marker_features as clustering_markers

    wrapped = clustering_markers(
        rna_de_adata,
        group_by="group",
        bias=[],
        norm_by="none",
        verbose=False,
    )
    assert list(wrapped["features"]["name"]) == [f"g{index}" for index in range(6)]
