"""Stable, colorblind-conscious Matplotlib and Plotly color palettes."""

from __future__ import annotations

from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex

_CONTINUOUS_COLOR_STOPS: dict[str, list[str]] = {
    "pyguanaco_zscore": ["#2166AC", "#67A9CF", "#F7F7F7", "#EF8A62", "#B2182B"],
    "pyguanaco_continuous": [
        "#440154",
        "#482878",
        "#3E4989",
        "#31688E",
        "#26828E",
        "#1F9E89",
        "#35B779",
        "#6DCD59",
        "#B4DE2C",
        "#FDE725",
    ],
    "pyguanaco_diverging": ["#5E3C99", "#B2ABD2", "#F7F7F7", "#FDB863", "#E66101"],
}

# Palettes adopted from the plotting style used by pyGuanaco.
_PLOTTING_CONTINUOUS_COLOR_STOPS: dict[str, list[str]] = {
    "solarExtra": [
        "#3361A5",
        "#248AF3",
        "#14B3FF",
        "#88CEEF",
        "#C1D5DC",
        "#EAD397",
        "#FDB31A",
        "#E42A2A",
        "#A31D1D",
    ],
    "horizonExtra": [
        "#000436",
        "#021EA9",
        "#1632FB",
        "#6E34FC",
        "#C732D5",
        "#FD619D",
        "#FF9965",
        "#FFD32B",
        "#FFFC5A",
    ],
    "sambaNight": [
        "#FCF6E3",
        "#F0C68F",
        "#E08A59",
        "#C94A4A",
        "#8B1C3F",
        "#3C0F28",
    ],
    "greyMagma": [
        "#C8C8C8",
        "#FB8861",
        "#B63679",
        "#51127C",
        "#000004",
    ],
    "beach": [
        "#FFF5EB",
        "#FDD8A4",
        "#FDB368",
        "#E88C3A",
        "#C15714",
        "#772D05",
    ],
    "comet": ["#E6E7E8", "#3A97FF", "#8816A7", "#000000"],
    "blueYellow": [
        "#352A86",
        "#343DAE",
        "#0262E0",
        "#1389D2",
        "#2DB7A3",
        "#F5C919",
        "#E8E11A",
        "#FCE317",
        "#FFFF00",
    ],
}
_CONTINUOUS_COLOR_STOPS.update(_PLOTTING_CONTINUOUS_COLOR_STOPS)

_DISCRETE_BASES: list[list[str]] = [
    ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"],
    ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB", "#000000"],
    ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666"],
    ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628", "#F781BF"],
    ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"],
    ["#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00"],
    ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255"],
    ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7"],
    ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"],
    ["#5F4690", "#1D6996", "#38A6A5", "#0F8554", "#73AF48", "#EDAD08", "#E17C05", "#CC503E"],
]

_DISCRETE_COLOR_STOPS: dict[str, list[str]] = {}
for index in range(30):
    base = _DISCRETE_BASES[index % len(_DISCRETE_BASES)]
    variant = index // len(_DISCRETE_BASES)
    if variant == 0:
        colors = base
    elif variant == 1:
        colors = base[3:] + base[:3]
    else:
        colors = list(reversed(base))
    _DISCRETE_COLOR_STOPS[f"pyguanaco_discrete_{index + 1:02d}"] = colors

_DISCRETE_COLOR_STOPS["stallion"] = [
    "#D51F26",
    "#272E6A",
    "#208A42",
    "#89288F",
    "#F47D2B",
    "#FEE500",
    "#8A9FD1",
    "#C06CAB",
    "#E6C2DC",
    "#90D5E4",
    "#89C75F",
    "#F37B7D",
    "#9983BD",
    "#D24B27",
    "#3BBCA8",
    "#6E4B9E",
    "#0C727C",
    "#7E1416",
    "#D8A767",
    "#3D3D3D",
]

CONTINUOUS_COLORMAPS = tuple(_CONTINUOUS_COLOR_STOPS)
DISCRETE_COLORMAPS = tuple(_DISCRETE_COLOR_STOPS)


def _register_colormaps() -> None:
    for name, colors in _CONTINUOUS_COLOR_STOPS.items():
        try:
            mpl.colormaps[name]
        except KeyError:
            cmap = LinearSegmentedColormap.from_list(name, colors, N=256)
            mpl.colormaps.register(cmap, name=name)
    for name, colors in _DISCRETE_COLOR_STOPS.items():
        try:
            mpl.colormaps[name]
        except KeyError:
            cmap = ListedColormap(colors, name=name)
            mpl.colormaps.register(cmap, name=name)


_register_colormaps()


def list_colormaps(
    kind: Literal["all", "continuous", "discrete"] = "all",
    preview: bool = False,
):
    """List registered palettes or render a compact Matplotlib preview."""
    if kind == "all":
        names = list(CONTINUOUS_COLORMAPS) + list(DISCRETE_COLORMAPS)
    elif kind == "continuous":
        names = list(CONTINUOUS_COLORMAPS)
    elif kind == "discrete":
        names = list(DISCRETE_COLORMAPS)
    else:
        raise ValueError(f"Unknown colormap kind: {kind!r}")
    if not preview:
        return names
    return _preview_palettes(names)


def get_cmap(name: str) -> mpl.colors.Colormap:
    """Return a registered Matplotlib colormap."""
    try:
        return mpl.colormaps[name]
    except KeyError as error:
        raise KeyError(f"Unknown pyGuanaco colormap: {name!r}") from error


def to_plotly_colorscale(name: str, n: int = 256) -> list[list[float | str]]:
    """Convert a registered Matplotlib colormap to a Plotly colorscale."""
    if n < 2:
        raise ValueError("n must be at least 2")
    cmap = get_cmap(name)
    positions = np.linspace(0.0, 1.0, n)
    return [
        [float(position), to_hex(cmap(float(position)), keep_alpha=False)]
        for position in positions
    ]


def get_discrete_colors(name: str, n: int | None = None) -> list[str]:
    """Return deterministic discrete colors, cycling if more are requested."""
    if n is not None and n < 0:
        raise ValueError("n must be non-negative")
    cmap = get_cmap(name)
    if name in _DISCRETE_COLOR_STOPS:
        colors = list(_DISCRETE_COLOR_STOPS[name])
    else:
        colors = [to_hex(cmap(position), keep_alpha=False) for position in np.linspace(0, 1, 8)]
    if n is None or n <= len(colors):
        return colors if n is None else colors[:n]
    return [colors[index % len(colors)] for index in range(n)]


def _preview_palettes(names: list[str]) -> plt.Figure:
    ncols = min(5, len(names))
    nrows = max(1, int(np.ceil(len(names) / ncols)))
    figure, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 0.55 * nrows), squeeze=False)
    for axis in axes.flat:
        axis.set_axis_off()
    gradient = np.linspace(0.0, 1.0, 256).reshape(1, -1)
    for axis, name in zip(axes.flat, names):
        axis.set_axis_on()
        axis.set_xticks([])
        axis.set_yticks([])
        if name in _CONTINUOUS_COLOR_STOPS:
            axis.imshow(gradient, aspect="auto", cmap=get_cmap(name))
        else:
            colors = get_discrete_colors(name)
            axis.imshow(
                np.arange(len(colors)).reshape(1, -1),
                aspect="auto",
                cmap=ListedColormap(colors),
                interpolation="nearest",
            )
        axis.set_title(name, fontsize=7)
    figure.tight_layout()
    return figure


__all__ = [
    "CONTINUOUS_COLORMAPS",
    "DISCRETE_COLORMAPS",
    "get_cmap",
    "get_discrete_colors",
    "list_colormaps",
    "to_plotly_colorscale",
]
