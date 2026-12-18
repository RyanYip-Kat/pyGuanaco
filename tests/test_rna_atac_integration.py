import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def _integration_package():
    from pyguanaco import integration

    return integration


@pytest.fixture
def paired_modalities():
    groups = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    rna_counts = np.array(
        [
            [30, 20, 1, 1, 1, 1, 5, 4],
            [20, 30, 1, 1, 1, 1, 4, 6],
            [25, 25, 1, 1, 1, 1, 6, 5],
            [28, 22, 1, 1, 1, 1, 5, 6],
            [1, 1, 30, 20, 1, 1, 6, 4],
            [1, 1, 20, 30, 1, 1, 4, 6],
            [1, 1, 25, 25, 1, 1, 5, 5],
            [1, 1, 28, 22, 1, 1, 6, 5],
            [1, 1, 1, 1, 30, 20, 4, 5],
            [1, 1, 1, 1, 20, 30, 6, 4],
            [1, 1, 1, 1, 25, 25, 5, 6],
            [1, 1, 1, 1, 28, 22, 4, 5],
        ],
        dtype=np.float64,
    )
    atac_scores = np.array(
        [
            [10, 8, 0.2, 0.2, 0.2, 0.2, 2, 2],
            [9, 10, 0.2, 0.2, 0.2, 0.2, 2, 2],
            [11, 7, 0.2, 0.2, 0.2, 0.2, 2, 2],
            [8, 9, 0.2, 0.2, 0.2, 0.2, 2, 2],
            [0.2, 0.2, 10, 8, 0.2, 0.2, 2, 2],
            [0.2, 0.2, 9, 10, 0.2, 0.2, 2, 2],
            [0.2, 0.2, 11, 7, 0.2, 0.2, 2, 2],
            [0.2, 0.2, 8, 9, 0.2, 0.2, 2, 2],
            [0.2, 0.2, 0.2, 0.2, 10, 8, 2, 2],
            [0.2, 0.2, 0.2, 0.2, 9, 10, 2, 2],
            [0.2, 0.2, 0.2, 0.2, 11, 7, 2, 2],
            [0.2, 0.2, 0.2, 0.2, 8, 9, 2, 2],
        ],
        dtype=np.float64,
    )
    gene_names = [f"G{index}" for index in range(1, 9)]
    rna = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(rna_counts)),
        layers={"counts": sparse.csr_matrix(rna_counts)},
        obs=pd.DataFrame(
            {"agg": pd.Categorical(groups), "cell_type": groups},
            index=[f"rna_{index}" for index in range(12)],
        ),
        var=pd.DataFrame(index=gene_names),
    )
    atac = ad.AnnData(
        X=sparse.csr_matrix(np.ones((12, 1), dtype=float)),
        obs=pd.DataFrame(
            {
                "Clusters": pd.Categorical(
                    ["A"] * 4 + ["B"] * 4 + ["C"] * 4
                ),
                "cluster": ["X"] * 4 + ["Y"] * 4 + ["Z"] * 4,
            },
            index=[f"atac_{index}" for index in range(12)],
        ),
        var=pd.DataFrame(index=["peak_1"]),
    )
    atac.obsm["GeneScoreMatrix"] = sparse.csr_matrix(atac_scores)
    atac.uns["GeneScoreMatrix_names"] = np.asarray(gene_names)
    atac.obsm["X_lsi"] = np.vstack(
        [
            np.tile([0.0, 0.0], (4, 1)),
            np.tile([5.0, 0.0], (4, 1)),
            np.tile([0.0, 5.0], (4, 1)),
        ]
    )
    return atac, rna


def test_add_gene_integration_matrix_recovers_groups_and_stores_matrix(
    paired_modalities,
):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    atac, rna = paired_modalities

    result = add_gene_integration_matrix(
        atac,
        rna,
        use_matrix="GeneScoreMatrix",
        matrix_name="GeneIntegrationMatrix",
        group_rna="agg",
        n_genes=6,
        use_imputation=False,
        scale_to=10_000,
        seed=1,
        verbose=False,
    )

    assert result is atac
    matrix = atac.obsm["GeneIntegrationMatrix"]
    assert sparse.issparse(matrix)
    assert matrix.shape == (12, 8)
    assert atac.uns["GeneIntegrationMatrix_names"].tolist() == [
        f"G{index}" for index in range(1, 9)
    ]
    assert {"predictedCell", "predictedGroup", "predictedScore"}.issubset(
        atac.obs.columns
    )
    assert atac.obs["predictedGroup"].astype(str).tolist() == (
        ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    )
    assert np.all(matrix.data >= 0)
    assert np.allclose(
        np.asarray(matrix.sum(axis=1)).ravel(),
        10_000,
        rtol=1e-5,
    )
    rna_group = dict(zip(rna.obs_names.astype(str), rna.obs["agg"].astype(str)))
    predicted_source_group = [
        rna_group[str(cell)] for cell in atac.obs["predictedCell"]
    ]
    assert predicted_source_group == atac.obs["predictedGroup"].astype(str).tolist()
    assert atac.obs["predictedScore"].between(0.0, 1.0).all()
    assert atac.obs["predictedScore"].mean() > 0.5

    dense = matrix.toarray()
    group_component = [0, 0, 1, 1, 2, 2]
    for group_index, cell_slice in enumerate((slice(0, 4), slice(4, 8), slice(8, 12))):
        marker_mean = dense[cell_slice, 2 * group_index : 2 * group_index + 2].mean()
        other_columns = [
            column
            for column in range(6)
            if column not in {2 * group_index, 2 * group_index + 1}
        ]
        assert marker_mean > dense[cell_slice][:, other_columns].mean()
    params = atac.uns["GeneIntegrationMatrix_params"]
    assert params["n_genes"] == 6
    assert params["n_output_genes"] == 8
    assert params["use_matrix"] == "GeneScoreMatrix"
    assert params["seed"] == 1
    assert params["rna_normalization"] == "LogNormalize"
    assert params["output_space"] == "norm_counts"
    assert "td" in params
    assert group_component == [0, 0, 1, 1, 2, 2]


def test_gene_integration_matrix_getter_and_h5ad_roundtrip(
    paired_modalities,
    tmp_path,
):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    get_gene_integration_matrix = getattr(
        integration, "get_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    assert get_gene_integration_matrix is not None
    atac, rna = paired_modalities
    add_gene_integration_matrix(
        atac,
        rna,
        group_rna="agg",
        n_genes=6,
        use_imputation=False,
        verbose=False,
    )

    selected = get_gene_integration_matrix(atac, ["G5", "G1"])
    assert selected.columns.tolist() == ["G5", "G1"]
    assert np.allclose(
        selected.to_numpy(),
        atac.obsm["GeneIntegrationMatrix"][:, [4, 0]].toarray(),
    )
    with pytest.raises(KeyError, match="NOT_A_GENE"):
        get_gene_integration_matrix(atac, ["NOT_A_GENE"])

    output = tmp_path / "integrated_atac.h5ad"
    atac.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert sparse.issparse(reloaded.obsm["GeneIntegrationMatrix"])
    assert reloaded.obsm["GeneIntegrationMatrix"].shape == (12, 8)
    assert reloaded.uns["GeneIntegrationMatrix_names"].tolist() == [
        f"G{index}" for index in range(1, 9)
    ]
    assert reloaded.obs["predictedGroup"].astype(str).tolist() == (
        ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    )


def test_group_list_restricts_matches_to_requested_rna_groups():
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    rna_counts = np.array(
        [
            [10, 1, 1],
            [9, 1, 1],
            [1, 10, 1],
            [1, 9, 1],
        ],
        dtype=float,
    )
    rna = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(rna_counts)),
        layers={"counts": sparse.csr_matrix(rna_counts)},
        obs=pd.DataFrame(
            {"agg": ["A", "A", "B", "B"]},
            index=["r0", "r1", "r2", "r3"],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    atac = ad.AnnData(
        X=sparse.csr_matrix(np.ones((4, 1))),
        obs=pd.DataFrame(
            {"cluster": ["X", "X", "Y", "Y"]},
            index=["a0", "a1", "a2", "a3"],
        ),
        var=pd.DataFrame(index=["peak"]),
    )
    atac.obsm["GeneScoreMatrix"] = sparse.csr_matrix(
        np.ones((4, 3), dtype=float)
    )
    atac.uns["GeneScoreMatrix_names"] = np.asarray(["G1", "G2", "G3"])
    group_list = {
        "left": {"ATAC": ["X"], "RNA": ["A"]},
        "right": {"ATAC": ["Y"], "RNA": ["B"]},
    }

    add_gene_integration_matrix(
        atac,
        rna,
        group_rna="agg",
        group_atac="cluster",
        group_list=group_list,
        n_genes=3,
        use_imputation=False,
        verbose=False,
    )

    predicted = atac.obs["predictedGroup"].astype(str).tolist()
    assert predicted == ["A", "A", "B", "B"]
    assert atac.obs["predictedScore"].to_numpy() == pytest.approx([1, 1, 1, 1])

    missing_atac = atac.copy()
    missing_atac.obsm.pop("GeneIntegrationMatrix", None)
    with pytest.raises(ValueError, match="ATAC cells"):
        add_gene_integration_matrix(
            missing_atac,
            rna,
            group_rna="agg",
            group_atac="cluster",
            group_list={"left": {"ATAC": ["X"], "RNA": ["A"]}},
            use_imputation=False,
            verbose=False,
        )


def test_integration_applies_existing_magic_weights_without_storing_full_imputation():
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    rna_counts = np.array(
        [
            [20, 1, 1],
            [18, 1, 1],
            [1, 20, 1],
            [1, 18, 1],
        ],
        dtype=float,
    )
    rna = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(rna_counts)),
        layers={"counts": sparse.csr_matrix(rna_counts)},
        obs=pd.DataFrame(
            {"agg": ["A", "A", "B", "B"]},
            index=["r0", "r1", "r2", "r3"],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    raw_scores = np.array(
        [
            [10, 0, 1],
            [0, 10, 1],
            [10, 0, 1],
            [0, 10, 1],
        ],
        dtype=float,
    )
    atac = ad.AnnData(
        X=sparse.csr_matrix(np.ones((4, 1))),
        obs=pd.DataFrame(
            {"Clusters": ["A", "A", "B", "B"]},
            index=["a0", "a1", "a2", "a3"],
        ),
        var=pd.DataFrame(index=["peak"]),
    )
    atac.obsm["GeneScoreMatrix"] = sparse.csr_matrix(raw_scores)
    atac.uns["GeneScoreMatrix_names"] = np.asarray(["G1", "G2", "G3"])
    weights = sparse.csr_matrix(
        np.array(
            [
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
    )
    atac.obsp["MAGIC_weights"] = weights
    atac.uns["MAGIC_params"] = {"td": 1}

    add_gene_integration_matrix(
        atac,
        rna,
        group_rna="agg",
        n_genes=2,
        use_imputation=True,
        verbose=False,
    )

    assert atac.obs["predictedGroup"].astype(str).tolist() == ["A", "A", "B", "B"]
    assert "GeneScoreMatrix_imputed" not in atac.obsm
    assert np.allclose(
        atac.obsm["GeneScoreMatrix"].toarray(),
        raw_scores,
    )
    assert atac.uns["GeneIntegrationMatrix_params"]["use_imputation"] is True
    assert atac.uns["GeneIntegrationMatrix_params"]["td"] == 1


def test_integration_requires_counts_for_scaled_rna(paired_modalities):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    atac, rna = paired_modalities
    rna_scaled = rna.copy()
    del rna_scaled.layers["counts"]
    rna_scaled.X = rna_scaled.X.toarray()
    rna_scaled.X[0, 0] = -2.0
    rna_scaled.X = sparse.csr_matrix(rna_scaled.X)

    with pytest.raises(ValueError, match="counts"):
        add_gene_integration_matrix(
            atac,
            rna_scaled,
            group_rna="agg",
            use_imputation=False,
            verbose=False,
        )


def test_integration_auto_builds_magic_weights_from_reduced_dims(paired_modalities):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    atac, rna = paired_modalities

    add_gene_integration_matrix(
        atac,
        rna,
        group_rna="agg",
        reduced_dims="X_lsi",
        n_genes=6,
        use_imputation=True,
        verbose=False,
    )

    assert sparse.issparse(atac.obsp["MAGIC_weights"])
    assert atac.obsp["MAGIC_weights"].shape == (12, 12)
    assert "GeneScoreMatrix_imputed" not in atac.obsm
    assert atac.uns["GeneIntegrationMatrix_params"]["td"] >= 1


def test_integration_genes_use_limits_cca_features_but_keeps_intersection_output(
    paired_modalities,
):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    atac, rna = paired_modalities

    add_gene_integration_matrix(
        atac,
        rna,
        group_rna="agg",
        genes_use=["G1", "G3", "G5"],
        n_genes=2,
        use_imputation=False,
        verbose=False,
    )

    assert atac.uns["GeneIntegrationMatrix_params"]["n_genes"] == 3
    assert atac.uns["GeneIntegrationMatrix_params"]["n_output_genes"] == 8
    assert atac.obsm["GeneIntegrationMatrix"].shape == (12, 8)


def test_integration_supports_unequal_rna_and_atac_cell_counts(
    paired_modalities,
):
    integration = _integration_package()
    add_gene_integration_matrix = getattr(
        integration, "add_gene_integration_matrix", None
    )
    assert add_gene_integration_matrix is not None
    atac, rna = paired_modalities
    rna_small = rna[:9].copy()

    add_gene_integration_matrix(
        atac,
        rna_small,
        group_rna="agg",
        n_genes=6,
        use_imputation=False,
        seed=1,
        verbose=False,
    )

    assert atac.obsm["GeneIntegrationMatrix"].shape == (12, 8)
    assert atac.obs["predictedGroup"].astype(str).tolist() == (
        ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    )


def test_cca_large_unequal_cell_blocks_use_valid_svds_start_vector():
    from pyguanaco.integration.cca import canonical_correlation_analysis

    rng = np.random.default_rng(7)
    rna = rng.normal(size=(2100, 10))
    atac = rng.normal(size=(2000, 10))

    result = canonical_correlation_analysis(
        rna,
        atac,
        n_components=3,
        seed=1,
    )

    assert result.rna_coordinates.shape == (2100, 3)
    assert result.atac_coordinates.shape == (2000, 3)
