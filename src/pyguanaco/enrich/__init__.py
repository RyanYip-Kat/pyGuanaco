"""Gene-set enrichment and peak-to-GO analysis."""

from .database import (
    GeneSetCollection,
    gene_sets_from_mapping,
    load_msigmetabolismdb,
)
from .peak2go import get_peak2go_results, run_peak2go_enrichment

__all__ = [
    "GeneSetCollection",
    "gene_sets_from_mapping",
    "get_peak2go_results",
    "load_msigmetabolismdb",
    "run_peak2go_enrichment",
]
