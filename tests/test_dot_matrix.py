import numpy as np
import pandas as pd
import pytest

from pyguanaco.data import CellSelection, SingleCellView
from pyguanaco.plots._common import aggregate_group_statistics
from pyguanaco.plots._perceptual import (
    scale_dot_radius,
    standardize_by_gene,
    standardize_by_group,
)
from pyguanaco.plots.dot import plot_dot
from pyguanaco.plots.matrix import plot_matrix


def test_aggregate_group_statistics_returns_means_and_fractions(adata):
    means, fractions = aggregate_group_statistics(
        SingleCellView(adata),
        ["G1", "G2", "G3"],
        "group",
    )

    expected_means = pd.DataFrame(
        {"G1": [0.5, 1.0, 2.5], "G2": [0.5, 2.5, 0.5], "G3": [2.5, 0.5, 1.5]},
        index=["A", "B", "C"],
    )
    expected_fractions = pd.DataFrame(
        {"G1": [0.5, 0.5, 1.0], "G2": [0.5, 1.0, 0.5], "G3": [1.0, 0.5, 1.0]},
        index=["A", "B", "C"],
    )
    pd.testing.assert_frame_equal(means, expected_means, check_names=False)
    pd.testing.assert_frame_equal(fractions, expected_fractions, check_names=False)


def test_aggregate_respects_group_order_and_selection(adata):
    means, fractions = aggregate_group_statistics(
        SingleCellView(adata),
        ["G1"],
        "group",
        group_order=["C", "A"],
        selection=CellSelection(["c0", "c2", "c4"]),
    )

    assert means.index.tolist() == ["C", "A"]
    assert means["G1"].tolist() == [4.0, 0.0]
    assert fractions["G1"].tolist() == [1.0, 0.0]


def test_aggregate_rejects_unknown_inputs(adata):
    view = SingleCellView(adata)
    with pytest.raises(KeyError, match="missing_group"):
        aggregate_group_statistics(view, ["G1"], "missing_group")
    with pytest.raises(ValueError, match="Unknown group"):
        aggregate_group_statistics(view, ["G1"], "group", group_order=["Z"])


def test_plot_dot_encodes_sqrt_size_and_customdata(adata):
    view = SingleCellView(adata)
    fig = plot_dot(
        view,
        ["G1", "G2"],
        "group",
        group_order=["B", "A"],
        dot_scale="sqrt",
    )
    trace = fig.data[0]

    means, fractions = aggregate_group_statistics(
        view, ["G1", "G2"], "group", group_order=["B", "A"]
    )
    expected_radii = scale_dot_radius(fractions.to_numpy().ravel(), method="sqrt")
    assert np.allclose(trace.marker.size, expected_radii)
    assert list(trace.x) == ["G1", "G2", "G1", "G2"]
    assert list(trace.y) == ["B", "B", "A", "A"]
    assert list(fig.layout.yaxis.categoryarray) == ["B", "A"]
    assert fig.layout.yaxis.autorange == "reversed"
    assert np.allclose(trace.customdata[:, 0], means.to_numpy().ravel())
    assert np.allclose(trace.customdata[:, 1], fractions.to_numpy().ravel())
    assert "平均表达" in trace.hovertemplate
    assert "检出比例" in trace.hovertemplate


def test_plot_dot_standardizes_by_gene_and_clips(adata):
    view = SingleCellView(adata)
    fig = plot_dot(view, ["G1", "G2"], "group", scale_by="gene", color_clip=0.25)
    means, _ = aggregate_group_statistics(view, ["G1", "G2"], "group")
    expected = standardize_by_gene(means, clip=0.25)

    assert np.allclose(fig.data[0].marker.color, expected.to_numpy().ravel(), equal_nan=True)
    assert fig.data[0].marker.cmin == -0.25
    assert fig.data[0].marker.cmax == 0.25


def test_plot_dot_supports_group_scaling_and_no_scaling(adata):
    view = SingleCellView(adata)
    means, _ = aggregate_group_statistics(view, ["G1", "G2", "G3"], "group")

    group_fig = plot_dot(view, ["G1", "G2", "G3"], "group", scale_by="group", color_clip=None)
    expected_group = standardize_by_group(means, clip=None)
    assert np.allclose(
        group_fig.data[0].marker.color, expected_group.to_numpy().ravel(), equal_nan=True
    )

    raw_fig = plot_dot(view, ["G1", "G2", "G3"], "group", scale_by="none")
    assert np.allclose(raw_fig.data[0].marker.color, means.to_numpy().ravel())


def test_plot_dot_adds_exact_value_annotations(adata):
    fig = plot_dot(
        SingleCellView(adata),
        ["G1", "G2"],
        "group",
        group_order=["B", "A"],
        show_values=True,
    )
    assert len(fig.layout.annotations) == 4
    texts = [annotation.text for annotation in fig.layout.annotations]
    assert any("1" in text and "50%" in text for text in texts)


def test_plot_dot_reorders_genes_and_validates_requests(adata):
    fig = plot_dot(
        SingleCellView(adata),
        ["G1", "G2"],
        "group",
        gene_order=["G2", "G1"],
        title="Dot title",
    )

    assert list(fig.data[0].x[:2]) == ["G2", "G1"]
    assert fig.layout.title.text == "Dot title"
    with pytest.raises(ValueError, match="gene_order"):
        plot_dot(SingleCellView(adata), ["G1", "G2"], "group", gene_order=["G1"])
    with pytest.raises(KeyError, match="MISSING"):
        plot_dot(SingleCellView(adata), ["MISSING"], "group")


def test_plot_dot_applies_selection_before_group_statistics(adata):
    fig = plot_dot(
        SingleCellView(adata),
        ["G1"],
        "group",
        selection=CellSelection(["c0", "c2"]),
    )
    custom = np.asarray(fig.data[0].customdata)
    assert list(fig.data[0].y) == ["A", "B"]
    assert custom[:, 0].tolist() == [0.0, 2.0]
    assert custom[:, 1].tolist() == [0.0, 1.0]


def test_plot_matrix_uses_gene_by_group_heatmap(adata):
    view = SingleCellView(adata)
    fig = plot_matrix(
        view,
        ["G1", "G2"],
        "group",
        group_order=["B", "A"],
        scale_by="none",
    )
    means, _ = aggregate_group_statistics(
        view, ["G1", "G2"], "group", group_order=["B", "A"]
    )

    assert np.asarray(fig.data[0].z).shape == (2, 2)
    assert np.allclose(fig.data[0].z, means.to_numpy().T)
    assert list(fig.data[0].x) == ["B", "A"]
    assert list(fig.data[0].y) == ["G1", "G2"]
    assert fig.layout.yaxis.categoryorder == "array"
    assert fig.layout.yaxis.autorange == "reversed"


def test_plot_matrix_shares_color_standardization(adata):
    view = SingleCellView(adata)
    fig = plot_matrix(view, ["G1", "G2", "G3"], "group", scale_by="group")
    means, _ = aggregate_group_statistics(view, ["G1", "G2", "G3"], "group")
    expected = standardize_by_group(means, clip=2.5)

    assert np.allclose(fig.data[0].z, expected.to_numpy().T, equal_nan=True)
