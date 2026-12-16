import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.clustering import (
    add_clusters,
    get_marker_features,
    get_marker_genes,
)


@pytest.fixture
def clustered_atac():
    counts = np.array(
        [
            [8, 6, 0, 0, 0, 0],
            [7, 8, 1, 0, 0, 0],
            [9, 7, 0, 1, 0, 0],
            [6, 9, 0, 0, 0, 0],
            [0, 0, 0, 0, 7, 8],
            [0, 0, 1, 0, 8, 7],
            [0, 0, 0, 1, 9, 6],
            [0, 0, 0, 0, 6, 9],
        ],
        dtype=np.int32,
    )
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(
                ["C1"] * 4 + ["C2"] * 4, categories=["C1", "C2"]
            ),
            "n_fragments": [40, 42, 38, 44, 60, 62, 58, 65],
            "tss_fraction": [0.2, 0.21, 0.19, 0.22, 0.3, 0.31, 0.29, 0.32],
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
    adata.obsm["IterativeLSI"] = np.array(
        [
            [-2.0, 0.0],
            [-1.8, 0.1],
            [-2.1, -0.1],
            [-1.7, 0.0],
            [2.0, 0.0],
            [1.8, 0.1],
            [2.1, -0.1],
            [1.7, 0.0],
        ],
        dtype=np.float32,
    )
    return adata


def test_add_clusters_writes_categorical_obs(clustered_atac):
    result = add_clusters(
        clustered_atac,
        reduced_dims="IterativeLSI",
        name="GraphClusters",
        n_clusters=2,
        seed=1,
        force=True,
        verbose=False,
    )

    assert result is clustered_atac
    labels = clustered_atac.obs["GraphClusters"]
    assert isinstance(labels.dtype, pd.CategoricalDtype)
    assert set(labels.astype(str)) == {"C1", "C2"}
    assert clustered_atac.uns["GraphClusters_params"]["reducedDims"] == "IterativeLSI"


def test_add_clusters_accepts_matrix_and_respects_force(clustered_atac):
    labels = add_clusters(
        clustered_atac.obsm["IterativeLSI"],
        n_clusters=2,
        method="Spectral",
        seed=1,
        verbose=False,
    )
    assert len(np.unique(labels)) == 2

    add_clusters(
        clustered_atac,
        reduced_dims="IterativeLSI",
        name="GraphClusters",
        n_clusters=2,
        force=True,
        verbose=False,
    )
    original = clustered_atac.obs["GraphClusters"].copy()
    add_clusters(
        clustered_atac,
        reduced_dims="IterativeLSI",
        name="GraphClusters",
        n_clusters=3,
        force=False,
        verbose=False,
    )
    assert clustered_atac.obs["GraphClusters"].equals(original)


def test_get_marker_features_finds_group_specific_peaks(clustered_atac):
    markers = get_marker_features(
        clustered_atac,
        group_by="Clusters",
        use_matrix="PeakMatrix",
        test_method="wilcoxon",
        bias=[],
        max_cells=4,
        verbose=False,
    )

    assert markers["groups"] == ["C1", "C2"]
    assert list(markers["features"]["name"]) == [f"p{i}" for i in range(6)]
    assert set(markers["assays"]) >= {
        "Log2FC",
        "Mean",
        "MeanBGD",
        "MeanDiff",
        "Pval",
        "FDR",
        "AUC",
    }
    log2fc = markers["assays"]["Log2FC"]
    p0 = markers["assays"]["Pval"][0, 0]
    assert p0 < 0.05
    assert log2fc[0, 0] > 1
    assert log2fc[4, 1] > 1

    markers_c1 = get_marker_genes(
        markers,
        "C1",
        fdr_threshold=0.05,
        log2fc_threshold=0.5,
        top_n=2,
    )
    assert set(markers_c1["name"]) <= {"p0", "p1"}
    assert len(markers_c1) == 2


def test_get_marker_features_supports_motif_matrix(clustered_atac):
    clustered_atac.obsm["MotifMatrix_z"] = np.array(
        [
            [3, -1],
            [2, -1],
            [3, -2],
            [2, -1],
            [-1, 3],
            [-1, 2],
            [-2, 3],
            [-1, 2],
        ],
        dtype=np.float32,
    )
    clustered_atac.uns["MotifMatrix_names"] = np.asarray(["TF_A", "TF_B"])

    markers = get_marker_features(
        clustered_atac,
        group_by="Clusters",
        use_matrix="MotifMatrix",
        bias=[],
        max_cells=4,
        verbose=False,
    )

    assert list(markers["features"]["name"]) == ["TF_A", "TF_B"]
    assert markers["assays"]["MeanDiff"][0, 0] > 2
    assert markers["assays"]["MeanDiff"][1, 1] > 2
