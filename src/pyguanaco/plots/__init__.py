"""Plotting primitives for pyGuanaco."""

from ._perceptual import scale_dot_radius, standardize_by_gene, standardize_by_group
from .coverage import plot_fragment_sizes, plot_tss_enrichment
from .differential import (
    marker_heatmap,
    plot_enrich_heatmap,
    plot_enrichment_scatter,
    plot_groups,
    plot_marker_heatmap,
    plot_motif_enrich_heatmap,
    plot_sequence_logo,
    plot_var_deviations,
)
from .dot import plot_dot
from .embedding import (
    plot_embedding,
    plot_embedding_comparison,
    plot_embedding_features,
)
from .enrich import (
    plot_peak2go_enrichment,
    plot_peak2go_pathway_activity,
)
from .export import plot_pdf
from .matrix import plot_matrix
from .qc import (
    plot_atac_qc_distributions,
    plot_atac_qc_scatter,
    plot_atac_qc_summary,
)
from .regulatory import (
    plot_peak2gene_group_heatmap,
    plot_peak2gene_heatmap,
    plot_tf_regulators,
)
from .style import (
    apply_plotly_theme,
    continuous_cmap,
    continuous_palette,
    stallion_palette,
    theme_pyguanaco,
)
from .track import plot_browser_track, plot_track
from .violin import plot_violin

__all__ = [
    "apply_plotly_theme",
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
    "scale_dot_radius",
    "stallion_palette",
    "standardize_by_gene",
    "standardize_by_group",
    "theme_pyguanaco",
]
