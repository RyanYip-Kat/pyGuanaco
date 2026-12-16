import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from pyguanaco.data import SingleCellView
from pyguanaco.palettes import (
    get_discrete_colors,
    list_colormaps,
    to_plotly_colorscale,
)
from pyguanaco.plots.embedding import plot_embedding
from pyguanaco.plots.style import (
    apply_plotly_theme,
    continuous_palette,
    stallion_palette,
    theme_pyguanaco,
)
from pyguanaco.plots.violin import plot_violin


def test_plotting_palettes_are_registered():
    names = set(list_colormaps())
    assert {"stallion", "solarExtra", "horizonExtra", "blueYellow", "comet"}.issubset(
        names
    )
    assert stallion_palette(3) == ["#D51F26", "#272E6A", "#208A42"]
    assert continuous_palette("solarExtra")[0] == "#3361A5"
    assert continuous_palette("solarExtra")[-1] == "#A31D1D"


def test_plotly_theme_uses_plotting_style():
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))

    styled = apply_plotly_theme(figure, base_size=9)

    assert styled is figure
    assert figure.layout.xaxis.showline is True
    assert figure.layout.xaxis.showgrid is False
    assert figure.layout.yaxis.showline is True
    assert figure.layout.xaxis.linecolor == "#333333"
    assert figure.layout.font.size == 9
    assert list(figure.layout.colorway[:3]) == [
        "#D51F26",
        "#272E6A",
        "#208A42",
    ]


def test_matplotlib_theme_matches_plotting_style():
    figure = plt.figure()
    axis = figure.add_subplot(111)

    theme_pyguanaco(axis, base_size=9, title="Example", xlabel="X", ylabel="Y")

    assert axis.spines["top"].get_visible() is False
    assert axis.spines["right"].get_visible() is False
    assert axis.get_title() == "Example"
    assert axis.get_xlabel() == "X"
    assert axis.get_ylabel() == "Y"
    plt.close(figure)


def test_existing_plots_adopt_plotting_defaults(adata):
    view = SingleCellView(adata)

    embedding = plot_embedding(view, "G1")
    violin = plot_violin(view, "G1", "group")

    assert np.asarray(embedding.data[0].marker.colorscale).shape[0] > 10
    actual_scale = [
        (float(position), color)
        for position, color in embedding.data[0].marker.colorscale
    ]
    expected_scale = [
        (float(position), color)
        for position, color in to_plotly_colorscale("solarExtra")
    ]
    assert actual_scale == expected_scale
    assert embedding.layout.xaxis.showgrid is False
    assert violin.data[0].line.color == get_discrete_colors("stallion", 3)[0]


def test_categorical_embedding_defaults_to_stallion(adata):
    embedding = plot_embedding(SingleCellView(adata), "group")
    colors = [str(color) for _, color in embedding.data[0].marker.colorscale]
    assert colors[0] == get_discrete_colors("stallion", 3)[0]
