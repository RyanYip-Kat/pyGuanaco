import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from pyguanaco.data import SingleCellView
from pyguanaco.de import get_marker_features
from pyguanaco.plots.differential import (
    marker_heatmap,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_groups,
    plot_marker_heatmap,
    plot_motif_enrich_heatmap,
    plot_sequence_logo,
    plot_var_deviations,
)


@pytest.fixture
def enrichment_result():
    return {
        "groups": ["A", "B"],
        "motif_names": ["M1", "M2", "M3"],
        "assays": {
            "mlog10Padj": np.array([[6.0, 1.0], [2.0, 7.0], [0.2, 0.3]]),
            "Log2FC": np.array([[2.0, -1.0], [-1.0, 2.0], [0.1, -0.1]]),
        },
    }


def test_marker_heatmap_accepts_de_result(adata):
    markers = get_marker_features(
        adata,
        group_by="group",
        use_matrix="X",
        bias=[],
        norm_by="none",
        verbose=False,
    )

    figure = marker_heatmap(
        markers,
        cut_off="FDR <= 1.0 & Log2FC >= 0",
        limits=(-3, 3),
        n_label=2,
    )
    matrix = marker_heatmap(
        markers,
        cut_off="FDR <= 1.0 & Log2FC >= 0",
        return_matrix=True,
    )

    assert isinstance(figure, go.Figure)
    assert figure.data[0].type == "heatmap"
    assert isinstance(matrix, pd.DataFrame)
    assert not matrix.empty


def test_plot_marker_heatmap_accepts_view_and_features(adata):
    figure = plot_marker_heatmap(
        SingleCellView(adata),
        features=["G1", "G2"],
        groupby="group",
        cluster_rows=False,
        cluster_columns=False,
    )

    assert isinstance(figure, go.Figure)
    assert figure.data[0].type == "heatmap"
    assert np.asarray(figure.data[0].z).shape == (2, 3)


def test_enrichment_plots_are_plotly_figures(enrichment_result):
    matrix = pd.DataFrame(
        [[2.0, 0.0], [1.0, 3.0], [0.1, 0.2]],
        index=["M1", "M2", "M3"],
        columns=["A", "B"],
    )

    heatmap = plot_enrich_heatmap(matrix, scale_rows=False)
    scatter = plot_enrichment_scatter(enrichment_result, "A", top_n=2)
    motif_matrix = plot_motif_enrich_heatmap(
        enrichment_result,
        n=2,
        cut_off=1,
        return_matrix=True,
    )
    motif_figure = plot_motif_enrich_heatmap(
        enrichment_result,
        n=2,
        cut_off=1,
    )

    assert isinstance(heatmap, go.Figure)
    assert heatmap.data[0].type == "heatmap"
    assert isinstance(scatter, go.Figure)
    assert scatter.data[0].type == "scatter"
    assert isinstance(motif_matrix, pd.DataFrame)
    assert isinstance(motif_figure, go.Figure)


def test_var_deviations_and_sequence_logo_return_plotly(enrichment_result):
    variability = pd.DataFrame(
        {
            "name": ["M1", "M2", "M3"],
            "combinedVars": [3.0, 2.0, 1.0],
            "rank": [1, 2, 3],
        }
    )

    scatter = plot_var_deviations(variability, n=2)
    pwm = np.full((4, 4), 0.01)
    for position, base in enumerate([0, 1, 2, 3]):
        pwm[base, position] = 0.97
    logo = plot_sequence_logo(pwm, motif_name="ACGTT-like")

    assert isinstance(scatter, go.Figure)
    assert scatter.data[0].type == "scatter"
    assert isinstance(logo, go.Figure)
    assert len(logo.layout.shapes) >= 8
    assert logo.layout.title.text == "ACGTT-like"


def test_plot_groups_supports_expression_obs_and_motif_matrix(adata):
    box = plot_groups(
        adata,
        "G1",
        "group",
        plot_as="box",
        return_plot=True,
    )
    obs_plot = plot_groups(
        adata,
        feature="sample",
        groupby="group",
        color_by="obs",
    )
    assert isinstance(box, go.Figure)
    assert isinstance(obs_plot, go.Figure)

    motif = adata.copy()
    motif.obsm["MotifMatrix_z"] = np.arange(adata.n_obs * 2, dtype=float).reshape(
        adata.n_obs, 2
    )
    motif.uns["MotifMatrix_names"] = np.asarray(["TF_A", "TF_B"])
    motif_plot = plot_groups(
        motif,
        feature="z:TF_A",
        groupby="group",
        color_by="MotifMatrix",
    )
    assert isinstance(motif_plot, go.Figure)


def test_marker_heatmaps_accept_display_labels_without_changing_lookup(adata):
    labels = {
        "G1": "G1 (Gene One)",
        "G2": "G2 (Gene Two)",
    }
    view_figure = plot_marker_heatmap(
        adata,
        features=["G1", "G2"],
        groupby="group",
        feature_labels=labels,
    )
    markers = get_marker_features(
        adata,
        group_by="group",
        use_matrix="X",
        bias=[],
        norm_by="none",
        verbose=False,
    )
    result_figure = marker_heatmap(
        markers,
        cut_off="FDR <= 1.0",
        feature_labels=labels,
    )

    assert list(view_figure.data[0].y) == ["G1 (Gene One)", "G2 (Gene Two)"]
    assert any(
        name in {"G1 (Gene One)", "G2 (Gene Two)"}
        for name in result_figure.data[0].y
    )
    assert adata.var_names.tolist() == ["G1", "G2", "G3"]


def test_marker_heatmap_selects_n_top_per_group_and_preserves_group_order():
    n_groups = 8
    n_top = 10
    n_features = n_groups * n_top
    groups = [f"G{index + 1}" for index in range(n_groups)]
    names = [f"F{index:03d}" for index in range(n_features)]
    fdr = np.full((n_features, n_groups), 0.5, dtype=float)
    log2fc = np.full((n_features, n_groups), -1.0, dtype=float)
    mean = np.ones((n_features, n_groups), dtype=float)
    for group_index in range(n_groups):
        start = group_index * n_top
        stop = start + n_top
        fdr[start:stop, group_index] = np.linspace(
            0.001,
            0.010,
            n_top,
        )
        log2fc[start:stop, group_index] = 2.0
        mean[start:stop, group_index] = 3.0
    result = {
        "features": pd.DataFrame(
            {"name": names, "seqnames": ["feature"] * n_features}
        ),
        "groups": groups,
        "assays": {
            "FDR": fdr,
            "Log2FC": log2fc,
            "Mean": mean,
            "MeanBGD": np.ones_like(mean),
            "MeanDiff": mean - 1.0,
            "Pval": fdr,
            "AUC": np.full_like(mean, 0.8),
        },
        "params": {"useMatrix": "PeakMatrix"},
    }

    matrix = marker_heatmap(
        result,
        cut_off="FDR <= 0.05 & Log2FC >= 0.5",
        n_top=n_top,
        return_matrix=True,
    )
    figure = marker_heatmap(
        result,
        cut_off="FDR <= 0.05 & Log2FC >= 0.5",
        n_top=n_top,
    )

    assert matrix.shape == (n_groups * n_top, n_groups)
    assert matrix.index.tolist() == names
    assert matrix.columns.tolist() == groups
    assert np.asarray(figure.data[0].z).shape == (n_groups * n_top, n_groups)
    assert list(figure.data[0].y) == names


def test_marker_heatmap_fills_each_group_to_n_top_below_cutoff():
    n_groups = 8
    n_top = 10
    n_features = n_groups * n_top
    groups = [f"G{index + 1}" for index in range(n_groups)]
    names = [f"F{index:03d}" for index in range(n_features)]
    fdr = np.full((n_features, n_groups), 0.9, dtype=float)
    log2fc = np.full((n_features, n_groups), 0.1, dtype=float)
    mean = np.ones((n_features, n_groups), dtype=float)
    for group_index in range(n_groups):
        start = group_index * n_top
        stop = start + n_top
        fdr[start:stop, group_index] = np.array(
            [0.001, 0.005, *np.linspace(0.02, 0.09, n_top - 2)]
        )
        log2fc[start:stop, group_index] = 1.5
        mean[start:stop, group_index] = 3.0
    result = {
        "features": pd.DataFrame(
            {"name": names, "seqnames": ["feature"] * n_features}
        ),
        "groups": groups,
        "assays": {
            "FDR": fdr,
            "Log2FC": log2fc,
            "Mean": mean,
            "MeanBGD": np.ones_like(mean),
            "MeanDiff": mean - 1.0,
            "Pval": fdr,
            "AUC": np.full_like(mean, 0.8),
        },
        "params": {"useMatrix": "MotifMatrix"},
    }

    matrix = marker_heatmap(
        result,
        cut_off="FDR <= 0.01 & Log2FC >= 0.5",
        n_top=n_top,
        return_matrix=True,
    )
    figure = marker_heatmap(
        result,
        cut_off="FDR <= 0.01 & Log2FC >= 0.5",
        n_top=n_top,
    )

    assert matrix.shape == (n_groups * n_top, n_groups)
    assert matrix.index.tolist() == names
    assert matrix.columns.tolist() == groups
    assert np.asarray(figure.data[0].z).shape == (n_groups * n_top, n_groups)


def test_marker_heatmap_legacy_binary_sort_keeps_all_selected_features():
    n_groups = 8
    n_features = 24
    result = {
        "features": pd.DataFrame(
            {
                "name": [f"F{index:03d}" for index in range(n_features)],
                "seqnames": ["feature"] * n_features,
            }
        ),
        "groups": [f"G{index + 1}" for index in range(n_groups)],
        "assays": {
            "FDR": np.full((n_features, n_groups), 0.01),
            "Log2FC": np.full((n_features, n_groups), 1.0),
            "Mean": np.vstack(
                [
                    np.linspace(1.0, 4.0, n_groups)
                    + index * 0.01
                    for index in range(n_features)
                ]
            ),
        },
        "params": {"useMatrix": "PeakMatrix"},
    }

    matrix = marker_heatmap(
        result,
        cut_off="FDR <= 0.05 & Log2FC >= 0.5",
        return_matrix=True,
    )
    figure = marker_heatmap(
        result,
        cut_off="FDR <= 0.05 & Log2FC >= 0.5",
    )

    assert matrix.shape[0] == n_features
    assert np.asarray(figure.data[0].z).shape == (n_features, n_groups)


def test_motif_enrichment_heatmap_keeps_n_per_group():
    n_groups = 8
    per_group = 2
    n_motifs = n_groups * per_group
    values = np.zeros((n_motifs, n_groups), dtype=float)
    for group_index in range(n_groups):
        start = group_index * per_group
        values[start : start + per_group, group_index] = [20.0, 15.0]
    enrichment = {
        "groups": [f"G{index + 1}" for index in range(n_groups)],
        "motif_names": [f"M{index:02d}" for index in range(n_motifs)],
        "assays": {"mlog10Padj": values},
    }

    matrix = plot_motif_enrich_heatmap(
        enrichment,
        n=per_group,
        cut_off=1.0,
        return_matrix=True,
    )
    figure = plot_motif_enrich_heatmap(
        enrichment,
        n=per_group,
        cut_off=1.0,
    )

    assert matrix.shape == (n_groups * per_group, n_groups)
    assert np.asarray(figure.data[0].z).shape == (
        n_groups * per_group,
        n_groups,
    )
