import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.footprinting.genes import (
    annotate_peak_genes,
    annotate_peak_table,
)


@pytest.fixture
def peak_gene_adata():
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [150, 250, 800, 5000],
            "end": [200, 350, 850, 5100],
            "nearest_gene": ["GeneA", "GeneA", "GeneB", "GeneFallback"],
        },
        index=["p_overlap", "p_multi", "p_near", "p_far"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 4), dtype=np.int32)),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=var,
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "GA",
                "gene_name": "GeneA",
                "chrom": "chr1",
                "start": 100,
                "end": 300,
                "strand": "+",
                "tss": 100,
                "gene_type": "protein_coding",
            },
            {
                "gene_id": "GB",
                "gene_name": "GeneB",
                "chrom": "chr1",
                "start": 280,
                "end": 500,
                "strand": "-",
                "tss": 499,
                "gene_type": "protein_coding",
            },
            {
                "gene_id": "GC",
                "gene_name": "GeneC",
                "chrom": "chr1",
                "start": 2000,
                "end": 2100,
                "strand": "+",
                "tss": 2000,
                "gene_type": "lncRNA",
            },
        ]
    )
    return adata


def test_annotate_peak_genes_prioritizes_overlapping_genes(peak_gene_adata):
    table = annotate_peak_genes(
        peak_gene_adata,
        ["p_overlap", "p_multi", "p_near", "p_far"],
        max_dist=1000,
        max_genes=2,
        promoter_upstream=50,
        promoter_downstream=50,
    )

    assert table["peak"].tolist() == [
        "p_overlap",
        "p_multi",
        "p_near",
        "p_far",
    ]
    assert table.loc[0, "gene"] == "GeneA"
    assert table.loc[0, "nearest_gene"] == "GeneA"
    assert table.loc[0, "gene_distance"] == pytest.approx(75.0)
    assert table.loc[1, "gene"] == "GeneB;GeneA"
    assert table.loc[1, "n_genes"] == 2
    assert table.loc[2, "gene"] == "GeneB;GeneA"
    assert table.loc[3, "gene"] == "GeneFallback"
    assert table.loc[3, "n_genes"] == 0


def test_annotate_peak_genes_limits_overlapping_gene_count(peak_gene_adata):
    table = annotate_peak_genes(
        peak_gene_adata,
        ["p_multi"],
        max_dist=1000,
        max_genes=1,
        promoter_upstream=50,
        promoter_downstream=50,
    )
    assert table.loc[0, "gene"] == "GeneB"


def test_annotate_peak_table_adds_gene_column_after_name(peak_gene_adata):
    markers = pd.DataFrame(
        {
            "group": ["A", "B"],
            "name": ["p_overlap", "p_multi"],
            "Log2FC": [2.0, 1.5],
        }
    )

    annotated = annotate_peak_table(
        peak_gene_adata,
        markers,
        peak_column="name",
        max_dist=1000,
        max_genes=2,
        promoter_upstream=50,
        promoter_downstream=50,
    )

    assert annotated.columns.tolist() == ["group", "name", "gene", "Log2FC"]
    assert annotated["gene"].tolist() == ["GeneA", "GeneB;GeneA"]


@pytest.mark.parametrize("with_annotation", [True, False])
def test_annotate_peak_genes_accepts_categorical_nearest_gene_fallback(
    peak_gene_adata,
    with_annotation,
):
    peak_gene_adata.var["nearest_gene"] = pd.Categorical(
        peak_gene_adata.var["nearest_gene"]
    )
    peak_gene_adata.var.loc["p_near", "nearest_gene"] = np.nan
    if not with_annotation:
        del peak_gene_adata.uns["gene_annotation"]

    table = annotate_peak_genes(
        peak_gene_adata,
        ["p_far", "p_near"],
        max_dist=1000,
    )

    assert table.loc[0, "gene"] == "GeneFallback"
    if with_annotation:
        assert table.loc[1, "gene"].startswith("GeneB")
    else:
        assert table.loc[1, "gene"] == ""
