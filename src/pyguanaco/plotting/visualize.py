"""Compatibility exports for the fused :mod:`pyguanaco.plots` package."""

from __future__ import annotations

from ..plots import (
    apply_plotly_theme,
    continuous_cmap,
    continuous_palette,
    marker_heatmap,
    plot_atac_qc_distributions,
    plot_atac_qc_scatter,
    plot_atac_qc_summary,
    plot_browser_track,
    plot_dot,
    plot_embedding,
    plot_embedding_comparison,
    plot_embedding_features,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_fragment_sizes,
    plot_groups,
    plot_marker_heatmap,
    plot_matrix,
    plot_motif_enrich_heatmap,
    plot_pdf,
    plot_peak2gene_group_heatmap,
    plot_peak2gene_heatmap,
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
    plot_sequence_logo,
    plot_tf_regulators,
    plot_track,
    plot_tss_enrichment,
    plot_var_deviations,
    plot_violin,
    stallion_palette,
    theme_pyguanaco,
)


def archr_discrete_palette(n: int | None = None) -> list[str]:
    """Backward-compatible alias for :func:`stallion_palette`."""
    return stallion_palette(n)


def archr_continuous_palette(name: str = "solarExtra") -> list[str]:
    """Backward-compatible alias for :func:`continuous_palette`."""
    return continuous_palette(name)


def archr_continuous_cmap(name: str = "solarExtra"):
    """Backward-compatible alias for :func:`continuous_cmap`."""
    return continuous_cmap(name)


def theme_archr(ax=None, base_size: int = 10, **kwargs):
    """Backward-compatible alias for :func:`theme_pyguanaco`."""
    return theme_pyguanaco(ax, base_size=base_size, **kwargs)


__all__ = [
    "apply_plotly_theme",
    "archr_continuous_cmap",
    "archr_continuous_palette",
    "archr_discrete_palette",
    "continuous_cmap",
    "continuous_palette",
    "marker_heatmap",
    "plot_atac_qc_distributions",
    "plot_atac_qc_scatter",
    "plot_atac_qc_summary",
    "plot_browser_track",
    "plot_dot",
    "plot_embedding",
    "plot_embedding_comparison",
    "plot_embedding_features",
    "plot_enrich_heatmap",
    "plot_enrichment_scatter",
    "plot_fragment_sizes",
    "plot_groups",
    "plot_marker_heatmap",
    "plot_matrix",
    "plot_motif_enrich_heatmap",
    "plot_pdf",
    "plot_peak2gene_group_heatmap",
    "plot_peak2gene_heatmap",
    "plot_peak2go_enrichment",
    "plot_peak2go_pathway_activity",
    "plot_sequence_logo",
    "plot_tf_regulators",
    "plot_track",
    "plot_tss_enrichment",
    "plot_var_deviations",
    "plot_violin",
    "stallion_palette",
    "theme_archr",
    "theme_pyguanaco",
]
