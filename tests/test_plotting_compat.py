from pathlib import Path

import matplotlib.pyplot as plt

import pyguanaco.plotting as plotting
import pyguanaco.plots as plots
from pyguanaco.plotting.visualize import plot_groups as legacy_plot_groups
from pyguanaco.plots.export import plot_pdf


def test_plotting_namespace_reexports_fused_plots():
    assert plotting.plot_embedding is plots.plot_embedding
    assert plotting.plot_track is plots.plot_track
    assert plotting.plot_violin is plots.plot_violin
    assert plotting.marker_heatmap is plots.marker_heatmap
    assert legacy_plot_groups is plots.plot_groups
    assert "plot_fragment_sizes" in plotting.__all__
    assert "plot_tss_enrichment" in plotting.__all__


def test_plot_pdf_exports_matplotlib_figures(tmp_path):
    figure = plt.figure()
    axis = figure.add_subplot(111)
    axis.plot([0, 1], [0, 1])

    output = plot_pdf(
        [figure],
        name="example",
        out_dir=tmp_path,
        add_timestamp=False,
    )

    assert Path(output).exists()
    assert Path(output).suffix == ".pdf"
