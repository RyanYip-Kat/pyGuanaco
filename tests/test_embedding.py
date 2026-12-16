import numpy as np
import pandas as pd
import pytest

from pyguanaco.data import CellSelection, SingleCellView
from pyguanaco.palettes import to_plotly_colorscale
from pyguanaco.plots.embedding import plot_embedding


def test_embedding_accepts_gene_metadata_and_vector(adata):
    view = SingleCellView(adata)

    gene_fig = plot_embedding(view, "G1")
    meta_fig = plot_embedding(view, "group")
    vector_fig = plot_embedding(view, np.arange(adata.n_obs, dtype=float))

    assert np.allclose(gene_fig.data[0].marker.color, adata[:, "G1"].X.toarray().ravel())
    assert len(meta_fig.data[0].marker.colorbar.ticktext) == 3
    assert np.allclose(vector_fig.data[0].marker.color, np.arange(adata.n_obs))


def test_embedding_categorical_metadata_preserves_category_order(adata):
    fig = plot_embedding(SingleCellView(adata), "group")
    trace = fig.data[0]

    assert list(trace.marker.colorbar.ticktext) == ["A", "B", "C"]
    assert list(trace.marker.color) == [0, 0, 1, 1, 2, 2]
    assert trace.customdata[0][1] == "A"


def test_selection_splits_background_and_highlight(adata):
    selection = CellSelection(["c2", "c3"], label="B cells")
    fig = plot_embedding(SingleCellView(adata), "G1", selection=selection)

    assert len(fig.data) == 2
    background, highlighted = fig.data
    assert background.name == "未选细胞"
    assert background.marker.opacity < 0.5
    assert highlighted.name == "B cells"
    assert highlighted.marker.opacity > background.marker.opacity
    assert list(highlighted.customdata[:, 0]) == ["c2", "c3"]


def test_embedding_axes_use_embedding_key_and_accept_layout_kwargs(adata):
    fig = plot_embedding(
        SingleCellView(adata),
        "G2",
        title="Embedding",
        width=720,
    )

    assert fig.layout.xaxis.title.text == "UMAP 1"
    assert fig.layout.yaxis.title.text == "UMAP 2"
    assert fig.layout.title.text == "Embedding"
    assert fig.layout.width == 720


def test_embedding_rejects_bad_color_specifications(adata):
    view = SingleCellView(adata)
    with pytest.raises(KeyError, match="NOT_PRESENT"):
        plot_embedding(view, "NOT_PRESENT")
    with pytest.raises(ValueError, match="length"):
        plot_embedding(view, np.arange(adata.n_obs - 1))


def test_embedding_accepts_series_aligned_by_obs_names(adata):
    values = pd.Series(
        [10, 20, 30, 40, 50, 60],
        index=adata.obs_names[::-1],
    )
    fig = plot_embedding(SingleCellView(adata), values)
    assert fig.data[0].marker.color.tolist() == [60.0, 50.0, 40.0, 30.0, 20.0, 10.0]


def test_embedding_uses_requested_continuous_palette(adata):
    fig = plot_embedding(SingleCellView(adata), "G1", cmap="pyguanaco_zscore")
    actual = [(float(position), color) for position, color in fig.data[0].marker.colorscale]
    expected = to_plotly_colorscale("pyguanaco_zscore")
    assert actual == [(float(position), color) for position, color in expected]


def test_embedding_all_missing_categorical_values_remain_visible(adata):
    adata.obs["missing_category"] = pd.Categorical([None] * adata.n_obs)
    fig = plot_embedding(SingleCellView(adata), "missing_category")
    assert np.all(np.asarray(fig.data[0].marker.color, dtype=float) == 0.0)
