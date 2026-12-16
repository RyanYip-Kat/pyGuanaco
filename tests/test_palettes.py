import matplotlib as mpl
import numpy as np
import pytest

from pyguanaco.palettes import (
    get_cmap,
    get_discrete_colors,
    list_colormaps,
    to_plotly_colorscale,
)


def test_palette_registry_exposes_required_names():
    names = set(list_colormaps())
    assert {
        "pyguanaco_zscore",
        "pyguanaco_continuous",
        "pyguanaco_diverging",
    }.issubset(names)
    assert {f"pyguanaco_discrete_{i:02d}" for i in range(1, 31)}.issubset(names)


def test_required_colormaps_are_registered_with_matplotlib():
    for name in [
        "pyguanaco_zscore",
        "pyguanaco_continuous",
        "pyguanaco_diverging",
        "pyguanaco_discrete_01",
        "pyguanaco_discrete_30",
    ]:
        assert isinstance(mpl.colormaps[name], mpl.colors.Colormap)


def test_get_cmap_returns_registered_colormap():
    cmap = get_cmap("pyguanaco_zscore")
    assert cmap.N > 2
    low = np.asarray(cmap(0.0))
    high = np.asarray(cmap(1.0))
    assert not np.allclose(low, high)


def test_unknown_colormap_raises_key_error():
    with pytest.raises(KeyError, match="missing"):
        get_cmap("missing")


def test_plotly_colorscale_spans_zero_to_one():
    scale = to_plotly_colorscale("pyguanaco_zscore", n=9)
    assert len(scale) == 9
    assert scale[0][0] == 0.0
    assert scale[-1][0] == 1.0
    assert isinstance(scale[0][1], str) and scale[0][1]


def test_discrete_colors_are_deterministic_and_cycle_when_needed():
    first = get_discrete_colors("pyguanaco_discrete_01", n=12)
    second = get_discrete_colors("pyguanaco_discrete_01", n=12)
    assert first == second
    assert len(first) == 12
    assert all(color.startswith("#") for color in first)
    assert len(set(first)) > 1


def test_preview_returns_matplotlib_figure():
    figure = list_colormaps(preview=True, kind="continuous")
    assert len(figure.axes) > 0
