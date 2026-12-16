"""Compatibility export helpers for plotting figures."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any


def plot_pdf(
    plots: list[Any],
    name: str = "pyGuanacoPlots",
    out_dir: str | Path = "./",
    width: float = 6.0,
    height: float = 5.0,
    fmt: str = "pdf",
    dpi: int = 300,
    add_timestamp: bool = True,
) -> str:
    """Export Matplotlib figures; Plotly figures should use ``pyguanaco.save``."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if add_timestamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        basename = f"{name}-{timestamp}"
    else:
        basename = name

    if fmt == "pdf":
        out_path = output_dir / f"{basename}.pdf"
        with PdfPages(out_path) as pdf:
            for item in plots:
                if isinstance(item, tuple):
                    figure, title = item
                else:
                    figure, title = item, None
                if hasattr(figure, "write_image"):
                    raise TypeError(
                        "plot_pdf accepts Matplotlib figures; "
                        "use pyguanaco.save() for Plotly figures"
                    )
                if title:
                    figure.suptitle(title, fontsize=10)
                figure.set_size_inches(width, height)
                pdf.savefig(figure, dpi=dpi, bbox_inches="tight")
                plt.close(figure)
        return str(out_path)

    for index, item in enumerate(plots):
        if isinstance(item, tuple):
            figure, title = item
        else:
            figure, title = item, None
        if hasattr(figure, "write_image"):
            raise TypeError(
                "plot_pdf accepts Matplotlib figures; "
                "use pyguanaco.save() for Plotly figures"
            )
        suffix = f"_{title}" if title else ""
        out_path = output_dir / f"{basename}_{index + 1:02d}{suffix}.{fmt}"
        figure.set_size_inches(width, height)
        figure.savefig(out_path, dpi=dpi, bbox_inches="tight", format=fmt)
        plt.close(figure)
    return str(output_dir)


__all__ = ["plot_pdf"]
