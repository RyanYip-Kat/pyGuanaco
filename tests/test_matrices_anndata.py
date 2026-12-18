import gzip
import math
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.de import get_marker_features
from pyguanaco.matrices.genescores import (
    add_gene_score_matrix,
    color_by_gene_score,
    get_gene_indices,
    get_gene_names,
    get_gene_scores,
)
from pyguanaco.matrices.imputation import (
    add_impute_weights,
    impute_gene_scores,
    impute_matrix,
)


@pytest.fixture
def matrix_adata():
    raw = np.array(
        [
            [1, 0, 2, 1],
            [0, 2, 1, 0],
            [2, 1, 0, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {"group": pd.Categorical(["A", "A", "B", "B"])},
        index=[f"cell_{index}" for index in range(4)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [0, 90, 1000, 2000],
            "end": [100, 200, 1100, 2100],
        },
        index=["p0", "p1", "p2", "p3"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(raw),
        obs=obs,
        var=var,
    )
    adata.obsm["X_lsi"] = np.array(
        [[0.0, 0.0], [0.1, 0.0], [4.0, 0.0], [4.1, 0.0]],
        dtype=np.float32,
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "G1",
                "gene_name": "G1",
                "chrom": "chr1",
                "start": 40,
                "end": 160,
                "strand": "+",
                "tss": 50,
                "gene_type": "protein_coding",
            },
            {
                "gene_id": "G2",
                "gene_name": "G2",
                "chrom": "chr1",
                "start": 1940,
                "end": 2060,
                "strand": "-",
                "tss": 1950,
                "gene_type": "protein_coding",
            },
            {
                "gene_id": "G3",
                "gene_name": "G3",
                "chrom": "chr1",
                "start": 5000,
                "end": 5100,
                "strand": "+",
                "tss": 5000,
                "gene_type": "lncRNA",
            },
        ]
    )
    return adata


def test_gene_score_matrix_uses_distance_weights_and_roundtrips(
    matrix_adata,
    tmp_path,
):
    original_x = matrix_adata.X.toarray().copy()

    result = add_gene_score_matrix(
        matrix_adata,
        use_matrix="X",
        max_dist=200,
        distance_decay=100,
        force=True,
    )

    assert result is matrix_adata
    score = matrix_adata.obsm["GeneScoreMatrix"]
    assert sparse.issparse(score)
    assert score.shape == (4, 3)
    assert get_gene_names(matrix_adata) == ["G1", "G2", "G3"]
    assert get_gene_indices(
        matrix_adata, ["G2", "missing", "G1"]
    ) == {"G2": 1, "G1": 0}

    weight_g1_p1 = math.exp(-0.95)
    weight_g2_p3 = math.exp(-1.0)
    expected = np.column_stack(
        [
            original_x[:, 0] + original_x[:, 1] * weight_g1_p1,
            original_x[:, 3] * weight_g2_p3,
            np.zeros(4),
        ]
    )
    assert np.allclose(score.toarray(), expected)

    frame = get_gene_scores(
        matrix_adata,
        ["G2", "G1"],
        log_norm=False,
    )
    assert frame.columns.tolist() == ["G2", "G1"]
    assert np.allclose(frame.to_numpy(), expected[:, [1, 0]])

    normalized = get_gene_scores(
        matrix_adata,
        ["G1"],
        log_norm=True,
        scale_to=100,
    )
    totals = np.maximum(expected.sum(axis=1), 1e-12)
    expected_norm = np.log2(expected[:, 0] / totals * 100 + 1)
    assert np.allclose(normalized["G1"].to_numpy(), expected_norm)
    assert np.allclose(
        color_by_gene_score(matrix_adata, "G1", log_norm=False),
        expected[:, 0],
    )

    output = tmp_path / "gene_scores.h5ad"
    matrix_adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert sparse.issparse(reloaded.obsm["GeneScoreMatrix"])
    assert get_gene_names(reloaded) == ["G1", "G2", "G3"]
    assert np.allclose(
        reloaded.obsm["GeneScoreMatrix"].toarray(),
        expected,
    )


def test_gene_score_matrix_filters_and_deduplicates_archr_gene_universe():
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((3, 3), dtype=np.float32)),
        obs=pd.DataFrame(index=["c1", "c2", "c3"]),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1"],
                "start": [100, 500, 1000],
                "end": [200, 600, 1100],
            },
            index=["p1", "p2", "p3"],
        ),
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "ENSG_G1",
                "gene_name": "G1",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 100,
                "end": 600,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "ENSG_G1_DUP",
                "gene_name": "G1",
                "gene_type": "lncRNA",
                "chrom": "chr1",
                "start": 100,
                "end": 1000,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "ENSG_G2",
                "gene_name": "G2",
                "gene_type": "lncRNA",
                "chrom": "chr1",
                "start": 500,
                "end": 1100,
                "strand": "-",
                "tss": 1099,
            },
            {
                "gene_id": "ENSG_PSEUDO",
                "gene_name": "GP",
                "gene_type": "processed_pseudogene",
                "chrom": "chr1",
                "start": 100,
                "end": 500,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "ENSG_MT",
                "gene_name": "GMT",
                "gene_type": "protein_coding",
                "chrom": "chrM",
                "start": 100,
                "end": 500,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "ENSG_Y",
                "gene_name": "GY",
                "gene_type": "protein_coding",
                "chrom": "chrY",
                "start": 100,
                "end": 500,
                "strand": "+",
                "tss": 100,
            },
        ]
    )

    add_gene_score_matrix(
        adata,
        use_matrix="X",
        max_dist=200,
        distance_decay=100,
        force=True,
    )

    assert get_gene_names(adata) == ["G1", "G2"]
    assert adata.uns["GeneScoreMatrix_gene_ids"].tolist() == [
        "ENSG_G1",
        "ENSG_G2",
    ]
    params = adata.uns["GeneScoreMatrix_params"]
    assert params["gene_types"] == ["protein_coding", "lncRNA"]
    assert params["excluded_chromosomes"] == ["chrM", "chrY"]
    assert params["n_duplicate_symbols_removed"] == 1


def test_gene_score_matrix_matches_archr_fragment_tile_model(tmp_path):
    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for _ in range(3):
            handle.write("chr1\t500\t600\tc0\t1\n")
        handle.write("chr1\t21000\t21100\tc0\t1\n")

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.zeros((3, 1), dtype=np.float32)),
        obs=pd.DataFrame(index=["c0", "c1", "c2"]),
        var=pd.DataFrame(
            {
                "chrom": ["chr1"],
                "start": [0],
                "end": [100],
            },
            index=["p1"],
        ),
    )
    adata.uns["fragments_path"] = str(fragments)
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "ENSG_G1",
                "gene_name": "G1",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 1000,
                "end": 2000,
                "strand": "+",
                "tss": 1000,
            },
            {
                "gene_id": "ENSG_G2",
                "gene_name": "G2",
                "gene_type": "lncRNA",
                "chrom": "chr1",
                "start": 20000,
                "end": 30000,
                "strand": "+",
                "tss": 20000,
            },
        ]
    )

    add_gene_score_matrix(
        adata,
        use_matrix="X",
        fragments_path=fragments,
        force=True,
    )

    matrix = adata.obsm["GeneScoreMatrix"].toarray()
    assert matrix.shape == (3, 2)
    assert matrix[0] == pytest.approx([8070.17543859649, 1929.82456140351])
    assert np.allclose(matrix[1:], 0.0)
    params = adata.uns["GeneScoreMatrix_params"]
    assert params["method"] == "archr_fragments"
    assert params["tile_size"] == 500
    assert params["ceiling"] == 4
    assert params["gene_upstream"] == 5000
    assert params["scale_to"] == pytest.approx(10_000.0)


def test_gene_score_matrix_reads_tabix_indexed_fragments(tmp_path):
    plain = tmp_path / "fragments.tsv"
    plain.write_text(
        "chr1\t500\t600\tc0\t1\n"
        "chr1\t500\t600\tc0\t1\n"
        "chr1\t500\t600\tc0\t1\n",
        encoding="utf-8",
    )
    subprocess.run(["bgzip", "-f", str(plain)], check=True)
    indexed = tmp_path / "fragments.tsv.gz"
    subprocess.run(["tabix", "-p", "bed", str(indexed)], check=True)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.zeros((2, 1), dtype=np.float32)),
        obs=pd.DataFrame(index=["c0", "c1"]),
        var=pd.DataFrame(
            {"chrom": ["chr1"], "start": [0], "end": [100]},
            index=["p1"],
        ),
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "ENSG_G1",
                "gene_name": "G1",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 1000,
                "end": 2000,
                "strand": "+",
                "tss": 1000,
            }
        ]
    )

    add_gene_score_matrix(
        adata,
        use_matrix="X",
        fragments_path=indexed,
        threads=2,
        force=True,
    )

    matrix = adata.obsm["GeneScoreMatrix"].toarray()
    assert matrix.shape == (2, 1)
    assert matrix[0, 0] == pytest.approx(10_000.0)
    assert matrix[1, 0] == pytest.approx(0.0)
    assert adata.uns["GeneScoreMatrix_params"]["method"] == "archr_fragments"


def test_magic_weights_and_exact_diffusion_imputation(matrix_adata, tmp_path):
    add_gene_score_matrix(
        matrix_adata,
        use_matrix="X",
        max_dist=200,
        distance_decay=100,
        force=True,
    )
    add_impute_weights(
        matrix_adata,
        reduced_dims="X_lsi",
        k=3,
        ka=2,
        epsilon=1.0,
        td=2,
        name="MAGIC",
        force=True,
        verbose=False,
    )
    weights = matrix_adata.obsp["MAGIC_weights"]
    assert sparse.issparse(weights)
    assert weights.shape == (4, 4)
    assert np.allclose(weights.sum(axis=1).A1, 1.0)
    assert matrix_adata.uns["MAGIC_params"]["td"] == 2

    values = np.array([[1.0, 2.0, 3.0, 4.0]])
    expected = (weights @ (weights @ values.T)).T
    assert np.allclose(impute_matrix(values, weights, td=2), expected)

    raw_gene_score = matrix_adata.obsm["GeneScoreMatrix"].toarray()
    imputed = impute_gene_scores(
        matrix_adata,
        matrix_name="GeneScoreMatrix",
        weights_name="MAGIC",
        td=2,
        store=True,
    )
    expected_scores = weights @ (weights @ raw_gene_score)
    actual_scores = imputed.toarray() if sparse.issparse(imputed) else np.asarray(imputed)
    assert np.allclose(actual_scores, expected_scores)
    assert "GeneScoreMatrix_imputed" in matrix_adata.obsm
    assert matrix_adata.uns["GeneScoreMatrix_imputed_names"].tolist() == [
        "G1",
        "G2",
        "G3",
    ]
    assert np.array_equal(
        matrix_adata.X.toarray(),
        sparse.csr_matrix(
            [[1, 0, 2, 1], [0, 2, 1, 0], [2, 1, 0, 1], [1, 1, 1, 1]],
            dtype=np.float32,
        ).toarray(),
    )
    viewed = get_gene_scores(
        matrix_adata,
        ["G1"],
        matrix_name="GeneScoreMatrix",
        imputed=True,
        log_norm=False,
    )
    assert np.allclose(viewed["G1"].to_numpy(), expected_scores[:, 0])

    output = tmp_path / "matrices.h5ad"
    matrix_adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert sparse.issparse(reloaded.obsp["MAGIC_weights"])
    assert sparse.issparse(reloaded.obsm["GeneScoreMatrix_imputed"])
    assert get_gene_names(reloaded, "GeneScoreMatrix_imputed") == ["G1", "G2", "G3"]


def test_de_accepts_gene_score_matrices(matrix_adata):
    add_gene_score_matrix(
        matrix_adata,
        use_matrix="X",
        max_dist=200,
        distance_decay=100,
        force=True,
    )
    result = get_marker_features(
        matrix_adata,
        group_by="group",
        use_matrix="GeneScoreMatrix",
        bias=[],
        norm_by="none",
        test_method="wilcoxon",
        verbose=False,
    )

    assert list(result["features"]["name"]) == ["G1", "G2", "G3"]
    assert result["assays"]["FDR"].shape == (3, 2)


def test_add_tile_matrix_builds_anndata_sparse_matrix_from_fragments(tmp_path):
    from pyguanaco.matrices import tilematrix

    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        handle.write("chr1\t15\t45\tc1\t1\n")
        handle.write("chr1\t150\t190\tc1\t1\n")
        handle.write("chr1\t250\t270\tc2\t2\n")
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.zeros((2, 1), dtype=np.float32)),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(index=["p1"]),
    )

    tilematrix.add_tile_matrix(
        adata,
        chrom_lengths={"chr1": 500},
        fragments_path=fragments,
        tile_size=100,
        exclude_chr=[],
        force=True,
        verbose=False,
    )

    matrix = adata.obsm["TileMatrix"]
    assert sparse.issparse(matrix)
    assert matrix.shape == (2, 5)
    assert np.allclose(matrix.toarray()[0], [2.0, 2.0, 0.0, 0.0, 0.0])
    assert np.allclose(matrix.toarray()[1], [0.0, 0.0, 4.0, 0.0, 0.0])
    assert adata.uns["TileMatrix_names"].tolist() == [
        "chr1:0-100",
        "chr1:100-200",
        "chr1:200-300",
        "chr1:300-400",
        "chr1:400-500",
    ]

    output = tmp_path / "tile_matrix.h5ad"
    adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert sparse.issparse(reloaded.obsm["TileMatrix"])
    assert reloaded.obsm["TileMatrix"].shape == (2, 5)
