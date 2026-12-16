import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco import footprinting, plots


@pytest.fixture
def tf_regulator_adata():
    group_values = {
        "g1": 0.0,
        "g2": 2.0,
        "g3": 4.0,
        "g4": 6.0,
        "g5": 8.0,
        "g6": 10.0,
    }
    groups = list(group_values)
    gene_profiles = {
        "CEBPA": np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
        "GATA1": np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        "IRF4": np.array([1.5, 1.9, 2.1, 2.5, 3.2, 4.0]),
    }
    motif_profiles = {
        "CEBPA_1": np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
        "CEBPA_2": np.array([0.0, 2.0, 3.9, 6.2, 8.0, 9.8]),
        "GATA1_1": np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        "IRF4_1": np.array([1.5, 1.9, 2.1, 2.5, 3.2, 4.0]),
    }

    repeated_groups = np.repeat(groups, 4)
    gene_rows = np.repeat(
        np.column_stack(list(gene_profiles.values())),
        4,
        axis=0,
    )
    motif_rows = np.repeat(
        np.column_stack(list(motif_profiles.values())),
        4,
        axis=0,
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(
                repeated_groups,
                categories=groups,
            )
        },
        index=[f"cell_{index}" for index in range(24)],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.zeros((24, 2))),
        obs=obs,
        var=pd.DataFrame(index=["p1", "p2"]),
    )
    group_index = np.repeat(np.arange(len(groups)), 4)
    pair_offset = (np.arange(24) // 2 % 2) * 10.0
    adata.obsm["X_lsi"] = np.column_stack(
        [group_index * 100.0 + pair_offset, np.zeros(24)]
    )
    adata.obsm["GeneScoreMatrix"] = sparse.csr_matrix(gene_rows)
    adata.uns["GeneScoreMatrix_names"] = np.asarray(list(gene_profiles))
    adata.obsm["MotifMatrix_z"] = motif_rows
    adata.uns["MotifMatrix_names"] = np.asarray(list(motif_profiles))
    adata.uns["MotifMatrix_tf_names"] = np.asarray(
        ["CEBPA", "CEBPA", "GATA1", "IRF4"]
    )
    return adata


def test_get_group_se_resolves_motif_matrix_and_returns_group_means(
    tf_regulator_adata,
):
    group_means = footprinting.get_group_se(
        tf_regulator_adata,
        "MotifMatrix",
        "group",
    )

    assert group_means.shape == (4, 6)
    assert group_means.columns.tolist() == ["g1", "g2", "g3", "g4", "g5", "g6"]
    assert group_means.loc["CEBPA_1", "g1"] == pytest.approx(0.0)
    assert group_means.loc["CEBPA_1", "g6"] == pytest.approx(10.0)
    assert group_means.loc["GATA1_1", "g6"] == pytest.approx(0.0)


def test_correlate_matrices_maps_motif_variants_to_tf_genes(
    tf_regulator_adata,
):
    correlated = footprinting.correlate_matrices(
        tf_regulator_adata,
        "GeneScoreMatrix",
        "MotifMatrix",
        groupby="group",
        log2_norm1=False,
        log2_norm2=False,
    )

    assert len(correlated) == 4
    assert {"name", "feature1", "feature2", "cor", "pval", "padj"} <= set(
        correlated.columns
    )
    assert correlated["name"].tolist() == [
        "CEBPA",
        "CEBPA",
        "GATA1",
        "IRF4",
    ]
    assert correlated["feature1"].tolist() == [
        "CEBPA",
        "CEBPA",
        "GATA1",
        "IRF4",
    ]
    assert correlated["feature2"].tolist() == [
        "CEBPA_1",
        "CEBPA_2",
        "GATA1_1",
        "IRF4_1",
    ]
    assert correlated.loc[0, "cor"] == pytest.approx(1.0)
    assert correlated["pval"].notna().all()
    assert correlated["padj"].notna().all()


def test_correlate_matrices_uses_archr_bonferroni_adjustment(
    tf_regulator_adata,
):
    correlated = footprinting.correlate_matrices(
        tf_regulator_adata,
        "GeneScoreMatrix",
        "MotifMatrix",
        groupby="group",
        log2_norm1=False,
        log2_norm2=False,
    )

    expected = np.minimum(
        correlated["pval"].to_numpy(dtype=float) * len(correlated),
        1.0,
    )
    assert np.allclose(correlated["padj"].to_numpy(dtype=float), expected)


def test_identify_positive_tf_regulators_deduplicates_variants_and_roundtrips(
    tf_regulator_adata,
    tmp_path,
):
    result = footprinting.identify_positive_tf_regulators(
        tf_regulator_adata,
        group_by="group",
        gene_matrix="GeneScoreMatrix",
        motif_matrix="MotifMatrix",
        reduced_dims="X_lsi",
        k=2,
        knn_iteration=24,
        overlap_cutoff=0.0,
        log2_norm_gene=False,
        log2_norm_motif=False,
    )

    assert result["tf"].tolist() == ["CEBPA", "GATA1", "IRF4"]
    assert result["motif"].tolist() == ["CEBPA_1", "GATA1_1", "IRF4_1"]
    assert result["gene"].tolist() == ["CEBPA", "GATA1", "IRF4"]
    assert result.loc[0, "max_delta"] == pytest.approx(10.0)
    assert result.loc[1, "max_delta"] == pytest.approx(5.0)
    assert result.loc[2, "max_delta"] == pytest.approx(2.5)
    assert result["TFRegulator"].tolist() == ["YES", "NO", "NO"]
    assert (result["padj"] < 0.01).all()
    params = tf_regulator_adata.uns["PositiveTFRegulators_params"]
    assert params["correlation_grouping"] == "knn_metacells"
    assert params["max_delta_grouping"] == "obs:group"
    assert params["n_max_delta_groups"] == 6
    assert params["n_correlation_groups"] > 6
    assert params["padj_method"] == "bonferroni"

    stored = footprinting.get_positive_tf_regulators(tf_regulator_adata)
    assert stored["tf"].tolist() == ["CEBPA", "GATA1", "IRF4"]
    positive = footprinting.get_positive_tf_regulators(
        tf_regulator_adata,
        only_positive=True,
    )
    assert positive["tf"].tolist() == ["CEBPA"]

    output = tmp_path / "tf_regulators.h5ad"
    tf_regulator_adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert footprinting.get_positive_tf_regulators(reloaded)["tf"].tolist() == [
        "CEBPA",
        "GATA1",
        "IRF4",
    ]


def test_identify_uses_archr_log2_normalization_defaults(tf_regulator_adata):
    footprinting.identify_positive_tf_regulators(
        tf_regulator_adata,
        group_by="group",
        gene_matrix="GeneScoreMatrix",
        motif_matrix="MotifMatrix",
        reduced_dims="X_lsi",
        k=2,
        knn_iteration=24,
        overlap_cutoff=0.0,
    )

    params = tf_regulator_adata.uns["PositiveTFRegulators_params"]
    assert params["log2_norm_gene"] is True
    assert params["log2_norm_motif"] is True


def test_plot_tf_regulators_labels_positive_tf_names_directly(
    tf_regulator_adata,
):
    footprinting.identify_positive_tf_regulators(
        tf_regulator_adata,
        group_by="group",
        gene_matrix="GeneScoreMatrix",
        motif_matrix="MotifMatrix",
        reduced_dims="X_lsi",
        k=2,
        knn_iteration=24,
        overlap_cutoff=0.0,
        log2_norm_gene=False,
        log2_norm_motif=False,
    )

    figure = plots.plot_tf_regulators(
        tf_regulator_adata,
        x="cor",
        label_positive=True,
    )
    volcano = plots.plot_tf_regulators(
        tf_regulator_adata,
        x="neg_log10_padj",
        label_positive=True,
        label_column="tf",
    )
    unlabeled = plots.plot_tf_regulators(
        tf_regulator_adata,
        x="cor",
        label_positive=False,
    )
    motif_labeled = plots.plot_tf_regulators(
        tf_regulator_adata,
        x="cor",
        label_column="motif",
    )

    assert figure.data[0].type == "scatter"
    annotation_text = {
        annotation.text for annotation in figure.layout.annotations
    }
    assert annotation_text == {
        "CEBPA<br>Motif: CEBPA_1<br>Gene: CEBPA"
    }
    assert {
        annotation.text for annotation in motif_labeled.layout.annotations
    } == {"CEBPA_1<br>TF: CEBPA<br>Gene: CEBPA"}
    assert all(
        np.isfinite(np.asarray(volcano.data[-1].x, dtype=float))
    )
    assert len(unlabeled.layout.annotations) == 0
