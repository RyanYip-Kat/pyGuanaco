import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse

from pyguanaco import add_peak2gene_links, plot_peak2gene_group_heatmap


@pytest.fixture
def peak2gene_adata():
    n_cells = 12
    x = np.linspace(0.0, 1.0, n_cells)
    peaks = np.column_stack(
        [
            1.0 + np.sin(np.pi * x),
            1.0 + np.cos(np.pi * x),
            1.0 + np.sin(2.0 * np.pi * x),
            1.0 + np.cos(2.0 * np.pi * x),
        ]
    )
    peaks = peaks + np.array([0.0, 0.5, 1.0, 1.5])[None, :]
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(
                ["C1"] * 6 + ["C2"] * 6,
                categories=["C1", "C2"],
            ),
            "n_fragments": np.linspace(100, 600, n_cells),
        },
        index=[f"cell_{index}" for index in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [10, 50, 90, 130],
            "end": [30, 70, 110, 150],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(peaks),
        obs=obs,
        var=var,
    )
    adata.obsm["X_lsi"] = np.column_stack(
        [x, np.sin(2.0 * np.pi * x), np.cos(2.0 * np.pi * x)]
    )
    adata.uns["X_lsi_params"] = {"scaleDims": True}
    adata.uns["X_lsi_depth_correlations"] = np.zeros((2, 3), dtype=float)
    adata.obsm["GeneIntegrationMatrix"] = sparse.csr_matrix(peaks.copy())
    adata.uns["GeneIntegrationMatrix_names"] = np.asarray(
        ["G1", "G2", "G3", "G4"]
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": f"ENSG{index + 1}",
                "gene_name": f"G{index + 1}",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 10 + index * 40,
                "end": 30 + index * 40,
                "strand": "+",
                "tss": 10 + index * 40,
                "width": 20,
                "feature": "gene",
            }
            for index in range(4)
        ]
    )
    add_peak2gene_links(
        adata,
        use_matrix="GeneIntegrationMatrix",
        reduced_dims="X_lsi",
        max_dist=50,
        k=3,
        knn_iteration=12,
        overlap_cutoff=0.8,
        force=True,
        verbose=False,
    )
    return adata


def test_plot_peak2gene_group_heatmap_matches_archr_layout(peak2gene_adata):
    figure = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
    )

    assert isinstance(figure, go.Figure)
    heatmaps = [trace for trace in figure.data if trace.type == "heatmap"]
    assert len(heatmaps) == 4
    annotations = [
        trace for trace in heatmaps if np.asarray(trace.z).shape[0] == 1
    ]
    main = [trace for trace in heatmaps if np.asarray(trace.z).shape[0] > 1]
    assert len(annotations) == 2
    assert len(main) == 2
    assert main[0].zmin == pytest.approx(-2.0)
    assert main[0].zmax == pytest.approx(2.0)
    assert main[1].zmin == pytest.approx(-2.0)
    assert main[1].zmax == pytest.approx(2.0)
    assert main[0].colorbar.x is not None
    assert main[1].colorbar.x is not None
    assert main[0].colorbar.x != main[1].colorbar.x
    n_groups = peak2gene_adata.uns["peak2gene_links_params"]["n_groups"]
    assert np.asarray(main[0].z).shape[1] == n_groups
    assert np.asarray(main[1].z).shape == np.asarray(main[0].z).shape
    assert figure.layout.shapes


def test_plot_peak2gene_group_heatmap_returns_ordered_matrices(
    peak2gene_adata,
):
    matrices = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        seed=7,
        return_matrices=True,
    )

    assert {
        "ATAC",
        "RNA",
        "kmeans_id",
        "column_groups",
        "links",
    } <= set(matrices)
    assert matrices["ATAC"].shape == matrices["RNA"].shape
    assert matrices["ATAC"].shape[0] == len(matrices["links"])
    assert matrices["ATAC"].shape[1] == len(matrices["column_groups"])
    assert np.all(np.diff(matrices["kmeans_id"]) >= 0)
    assert len(np.unique(matrices["kmeans_id"])) <= 2
    assert set(matrices["column_groups"]) <= {"C1", "C2"}
    assert {"peakName", "geneName"} <= set(matrices["links"])


def test_plot_peak2gene_group_heatmap_labels_genes_per_kmeans_block(
    peak2gene_adata,
):
    matrices = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        label_genes=2,
        return_matrices=True,
    )
    labels = matrices["gene_labels"]

    assert isinstance(labels, pd.DataFrame)
    assert {
        "cluster",
        "gene",
        "n_links",
        "max_correlation",
        "peakName",
    } <= set(labels)
    for _, group in labels.groupby("cluster"):
        assert len(group) <= 2
        assert set(group["gene"]) <= {"G1", "G2", "G3", "G4"}

    figure = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        label_genes=2,
    )
    text_traces = [
        trace
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "text"
    ]
    assert len(text_traces) == 1
    text_trace = text_traces[0]
    axis_name = text_trace.xaxis or "x"
    layout_axis = (
        f"xaxis{axis_name[1:]}"
        if axis_name.startswith("x") and len(axis_name) > 1
        else "xaxis"
    )
    visible_range = figure.layout[layout_axis].range
    assert visible_range is not None
    assert all(
        float(visible_range[0]) <= float(value) <= float(visible_range[1])
        for value in text_trace.x
    )
    text = " ".join(str(value) for value in text_trace.text)
    assert any(gene in text for gene in ("G1", "G2", "G3", "G4"))

    unlabeled = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        label_genes=0,
    )
    assert not any(
        trace.type == "scatter" and trace.mode == "text"
        for trace in unlabeled.data
    )


def test_plot_peak2gene_group_heatmap_stores_plot_matrices_in_anndata(
    peak2gene_adata,
    tmp_path,
):
    plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        max_plot_rows=2,
        label_genes=2,
    )

    bundle = peak2gene_adata.uns["peak2gene_group_heatmap"]
    assert bundle["ATAC"].shape[0] == 2
    assert bundle["RNA"].shape == bundle["ATAC"].shape
    assert bundle["kmeans_id"].shape == (2,)
    assert len(bundle["column_groups"]) == bundle["ATAC"].shape[1]
    assert len(bundle["group_names"]) >= 2
    assert bundle["block_gene"].size >= 1

    path = tmp_path / "stored_heatmap.h5ad"
    peak2gene_adata.write_h5ad(path)
    reloaded = ad.read_h5ad(path)
    restored = reloaded.uns["peak2gene_group_heatmap"]
    assert np.array_equal(restored["ATAC"], bundle["ATAC"])
    assert np.array_equal(restored["kmeans_id"], bundle["kmeans_id"])
    assert np.asarray(restored["column_groups"]).tolist() == np.asarray(
        bundle["column_groups"]
    ).tolist()


def test_plot_peak2gene_group_heatmap_subsamples_deterministically(
    peak2gene_adata,
):
    first = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=2,
        seed=11,
        return_matrices=True,
    )
    second = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=2,
        seed=11,
        return_matrices=True,
    )

    assert first["ATAC"].shape[0] == 2
    assert np.array_equal(first["ATAC"], second["ATAC"])
    assert first["links"]["peakName"].tolist() == second["links"]["peakName"].tolist()


def test_plot_peak2gene_group_heatmap_downsampled_display_rows(
    peak2gene_adata,
):
    figure = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        max_plot_rows=2,
    )
    main = [
        trace
        for trace in figure.data
        if trace.type == "heatmap" and np.asarray(trace.z).shape[0] > 1
    ]
    assert len(main) == 2
    assert all(np.asarray(trace.z).shape[0] <= 2 for trace in main)

    full = plot_peak2gene_group_heatmap(
        peak2gene_adata,
        group_by="Clusters",
        cor_cutoff=0.0,
        fdr_cutoff=None,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        k=2,
        n_plot=100,
        max_plot_rows=2,
        return_matrices=True,
    )
    assert full["ATAC"].shape[0] > 2


def test_plot_peak2gene_group_heatmap_supports_backed_anndata(
    peak2gene_adata,
    tmp_path,
):
    path = tmp_path / "peak2gene.h5ad"
    peak2gene_adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        matrices = plot_peak2gene_group_heatmap(
            backed,
            group_by="Clusters",
            cor_cutoff=0.0,
            fdr_cutoff=None,
            var_cutoff_atac=None,
            var_cutoff_rna=None,
            k=2,
            n_plot=100,
            return_matrices=True,
        )
    finally:
        backed.file.close()

    assert matrices["ATAC"].shape == matrices["RNA"].shape
    assert matrices["ATAC"].shape[0] >= 1


def test_plot_peak2gene_group_heatmap_is_publicly_exported():
    import pyguanaco
    import pyguanaco.plots
    import pyguanaco.plotting

    assert hasattr(pyguanaco, "plot_peak2gene_group_heatmap")
    assert hasattr(pyguanaco.plots, "plot_peak2gene_group_heatmap")
    assert hasattr(pyguanaco.plotting, "plot_peak2gene_group_heatmap")
