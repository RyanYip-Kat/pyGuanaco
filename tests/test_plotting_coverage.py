import gzip

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse

from pyguanaco.data import SingleCellView
from pyguanaco.plots.coverage import (
    plot_fragment_sizes,
    plot_tss_enrichment,
)
from pyguanaco.plots.regulatory import plot_peak2gene_heatmap
from pyguanaco.plots.track import plot_browser_track


@pytest.fixture
def fragment_adata(tmp_path):
    obs = pd.DataFrame(
        {"group": pd.Categorical(["A", "B"])},
        index=["cell_A", "cell_B"],
    )
    var = pd.DataFrame(
        {"chrom": ["chr1"], "start": [100], "end": [200]},
        index=["p1"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix([[1], [2]]),
        obs=obs,
        var=var,
    )
    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        handle.write("chr1\t100\t150\tcell_A\t1\n")
        handle.write("chr1\t100\t280\tcell_A\t1\n")
        handle.write("chr1\t120\t300\tcell_B\t1\n")
        handle.write("chr1\t130\t310\tcell_B\t1\n")
    adata.uns["fragments_path"] = str(fragments)
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {"chrom": "chr1", "start": 154, "end": 250, "tss": 154, "gene_name": "G1"}
        ]
    )
    adata.obsm["X_umap"] = np.array([[0.0, 0.0], [1.0, 0.0]])
    return adata


def test_plot_fragment_sizes_streams_fragments(fragment_adata):
    figure = plot_fragment_sizes(
        fragment_adata,
        group_by="group",
        max_size=300,
    )

    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2
    assert all(trace.type == "scatter" for trace in figure.data)


def test_plot_tss_enrichment_uses_fragments_and_gene_annotation(fragment_adata):
    table = plot_tss_enrichment(
        fragment_adata,
        group_by="group",
        flank=50,
        norm=10,
        smooth=3,
        return_df=True,
    )
    figure = plot_tss_enrichment(
        fragment_adata,
        group_by="group",
        flank=50,
        norm=10,
        smooth=3,
    )

    assert isinstance(table, pd.DataFrame)
    assert {"group", "x", "value", "normValue", "smoothValue"} <= set(table.columns)
    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 2


def test_plot_peak2gene_heatmap_accepts_links_dataframe():
    links = pd.DataFrame(
        {
            "peakName": ["chr1:100-200", "chr1:200-300"],
            "geneName": ["G1", "G1"],
            "correlation": [0.8, 0.5],
        }
    )

    figure = plot_peak2gene_heatmap(links)
    matrix = plot_peak2gene_heatmap(links, return_matrix=True)

    assert isinstance(figure, go.Figure)
    assert figure.data[0].type == "heatmap"
    assert isinstance(matrix, pd.DataFrame)
    assert matrix.loc["chr1:100-200", "G1"] == pytest.approx(0.8)


def test_plot_browser_track_accepts_single_region(fragment_adata):
    figure = plot_browser_track(
        SingleCellView(fragment_adata),
        region="chr1:100-150",
        group_by="group",
        plot_summary=("bulkTrack",),
        sizes=(1,),
        min_cells=1,
        norm_method="nCells",
    )
    assert isinstance(figure, go.Figure)
    assert figure.data
    assert figure.data[0].type == "scatter"
