"""Pure-Python cross-platform integration for scATAC and scRNA AnnData."""

from .rna_atac import add_gene_integration_matrix, get_gene_integration_matrix

__all__ = [
    "add_gene_integration_matrix",
    "get_gene_integration_matrix",
]
