"""Shared visual style adopted from the plotting module.

The palette values and ggplot-like theme are kept in the canonical
``pyguanaco.plots`` namespace so both Plotly and Matplotlib helpers use the
same visual language.
"""

from __future__ import annotations

from typing import Any

from matplotlib import pyplot as plt

from ..palettes import (
    _CONTINUOUS_COLOR_STOPS,
    get_cmap,
    get_discrete_colors,
)

DEFAULT_DISCRETE_PALETTE = "stallion"
DEFAULT_CONTINUOUS_PALETTE = "solarExtra"
DEFAULT_DIVERGING_PALETTE = "pyguanaco_zscore"


def stallion_palette(n: int | None = None) -> list[str]:
    """Return the Stallion discrete palette used by the plotting style."""
    return get_discrete_colors("stallion", n=n)


def continuous_palette(name: str = DEFAULT_CONTINUOUS_PALETTE) -> list[str]:
    """Return the exact color stops for a plotting-style continuous palette."""
    if name not in _CONTINUOUS_COLOR_STOPS:
        raise KeyError(f"Unknown continuous palette: {name!r}")
    return list(_CONTINUOUS_COLOR_STOPS[name])


def continuous_cmap(name: str = DEFAULT_CONTINUOUS_PALETTE):
    """Return the Matplotlib colormap for a continuous palette."""
    return get_cmap(name)


def theme_pyguanaco(
    ax: plt.Axes | None = None,
    *,
    base_size: int = 10,
    base_family: str = "sans-serif",
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    legend: bool = True,
    grid: bool = False,
) -> None:
    """Apply the shared ggplot-like theme to a Matplotlib Axes."""
    if ax is None:
        plt.rcParams.update(
            {
                "font.family": base_family,
                "font.size": base_size,
                "axes.titlesize": base_size + 2,
                "axes.labelsize": base_size + 1,
                "axes.linewidth": 0.6,
                "axes.edgecolor": "#333333",
                "xtick.labelsize": max(7, base_size - 1),
                "ytick.labelsize": max(7, base_size - 1),
                "xtick.major.width": 0.5,
                "ytick.major.width": 0.5,
                "xtick.major.size": 3,
                "ytick.major.size": 3,
                "lines.linewidth": 0.8,
                "legend.fontsize": max(7, base_size - 1),
                "legend.frameon": False,
                "legend.title_fontsize": base_size,
                "figure.dpi": 150,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "image.interpolation": "none",
            }
        )
        return

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(
        labelsize=max(7, base_size - 1),
        width=0.5,
        length=3,
    )
    ax.grid(grid)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=base_size + 1)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=base_size + 1)
    if title:
        ax.set_title(title, fontsize=base_size + 2, fontweight="normal")
    if legend and ax.get_legend() is not None:
        ax.legend(frameon=False, fontsize=max(7, base_size - 1))


def apply_plotly_theme(
    figure: Any,
    *,
    base_size: int = 10,
    grid: bool = False,
    legend: bool = True,
    **layout_kwargs: Any,
) -> Any:
    """Apply the plotting style to a Plotly Figure in-place and return it."""
    figure.update_layout(
        template="plotly_white",
        colorway=stallion_palette(),
        font={
            "family": "sans-serif",
            "size": int(base_size),
            "color": "#333333",
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "font": {"size": max(7, int(base_size) - 1)},
            "title": {"font": {"size": int(base_size)}},
        },
    )
    if getattr(figure.layout.title, "text", None):
        figure.update_layout(title_font={"size": int(base_size) + 2})
    figure.update_xaxes(
        showline=True,
        linecolor="#333333",
        linewidth=0.7,
        showgrid=bool(grid),
        zeroline=False,
        ticks="outside",
        ticklen=3,
        tickfont={"size": max(7, int(base_size) - 1)},
    )
    figure.update_yaxes(
        showline=True,
        linecolor="#333333",
        linewidth=0.7,
        showgrid=bool(grid),
        zeroline=False,
        ticks="outside",
        ticklen=3,
        tickfont={"size": max(7, int(base_size) - 1)},
    )
    if not legend:
        figure.update_layout(showlegend=False)
    if layout_kwargs:
        figure.update_layout(**layout_kwargs)
    return figure


__all__ = [
    "DEFAULT_CONTINUOUS_PALETTE",
    "DEFAULT_DISCRETE_PALETTE",
    "DEFAULT_DIVERGING_PALETTE",
    "apply_plotly_theme",
    "continuous_cmap",
    "continuous_palette",
    "stallion_palette",
    "theme_pyguanaco",
]
