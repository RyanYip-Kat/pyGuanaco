import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import plots_de_scatac


@pytest.fixture
def regulatory_adata():
    groups = ["g1", "g2", "g3", "g4", "g5", "g6"]
    gene_profiles = {
        "CEBPA": np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
        "GATA1": np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        "IRF4": np.array([1.5, 1.9, 2.1, 2.5, 3.2, 4.0]),
    }
    motif_profiles = {
        "CEBPA_1": np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
        "GATA1_1": np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        "IRF4_1": np.array([1.5, 1.9, 2.1, 2.5, 3.2, 4.0]),
    }
    repeated_groups = np.repeat(groups, 2)
    peak_matrix = np.repeat(
        np.column_stack(list(gene_profiles.values())),
        2,
        axis=0,
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(peak_matrix),
        obs=pd.DataFrame(
            {
                "Clusters": pd.Categorical(
                    repeated_groups,
                    categories=groups,
                )
            },
            index=[f"cell_{index}" for index in range(12)],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr2", "chr3"],
                "start": [100, 100, 100],
                "end": [120, 120, 120],
            },
            index=["p_cebpa", "p_gata1", "p_irf4"],
        ),
    )
    adata.obsm["X_lsi"] = np.column_stack(
        [np.arange(12, dtype=float), np.zeros(12)]
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "ENSG_CEBPA",
                "gene_name": "CEBPA",
                "chrom": "chr1",
                "start": 50,
                "end": 200,
                "strand": "+",
                "tss": 110,
            },
            {
                "gene_id": "ENSG_GATA1",
                "gene_name": "GATA1",
                "chrom": "chr2",
                "start": 50,
                "end": 200,
                "strand": "+",
                "tss": 110,
            },
            {
                "gene_id": "ENSG_IRF4",
                "gene_name": "IRF4",
                "chrom": "chr3",
                "start": 50,
                "end": 200,
                "strand": "+",
                "tss": 110,
            },
        ]
    )
    adata.obsm["MotifMatrix_z"] = np.repeat(
        np.column_stack(list(motif_profiles.values())),
        2,
        axis=0,
    )
    adata.uns["MotifMatrix_names"] = np.asarray(list(motif_profiles))
    adata.uns["MotifMatrix_tf_names"] = np.asarray(
        ["CEBPA", "GATA1", "IRF4"]
    )
    return adata


def test_peak_heatmap_labels_append_gene_names():
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 2))),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr2"],
                "start": [100, 200],
                "end": [200, 300],
                "nearest_gene": ["GeneA", "GeneB"],
            },
            index=["p1", "p2"],
        ),
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "GA",
                "gene_name": "GeneA",
                "chrom": "chr1",
                "start": 50,
                "end": 250,
                "strand": "+",
                "tss": 50,
            },
            {
                "gene_id": "GB",
                "gene_name": "GeneB",
                "chrom": "chr2",
                "start": 200,
                "end": 400,
                "strand": "-",
                "tss": 399,
            },
        ]
    )

    labels = plots_de_scatac._peak_heatmap_labels(
        adata,
        ["p1", "p2"],
    )

    assert labels == {
        "p1": "p1 (GeneA)",
        "p2": "p2 (GeneB)",
    }


def test_script_runs_positive_tf_analysis_and_returns_plots(regulatory_adata):
    report = plots_de_scatac._run_regulatory_analysis(
        regulatory_adata,
        groupby="Clusters",
    )

    assert report["status"] == "success"
    assert "GeneScoreMatrix" in regulatory_adata.obsm
    assert (
        regulatory_adata.uns["PositiveTFRegulators_params"]["reduced_dims"]
        == "X_lsi"
    )
    assert (
        regulatory_adata.uns["PositiveTFRegulators_params"][
            "correlation_grouping"
        ]
        == "knn_metacells"
    )
    assert report["result"]["tf"].tolist() == ["CEBPA", "GATA1", "IRF4"]
    assert report["result"]["TFRegulator"].tolist() == ["YES", "NO", "NO"]
    assert set(report["figures"]) == {
        "positive_tf_regulators.png",
        "positive_tf_regulators_volcano.png",
    }
    annotations = {
        annotation.text
        for annotation in report["figures"][
            "positive_tf_regulators.png"
        ].layout.annotations
    }
    assert annotations == {
        "CEBPA<br>Motif: CEBPA_1<br>Gene: CEBPA"
    }
    assert "PositiveTFRegulators" in regulatory_adata.uns
