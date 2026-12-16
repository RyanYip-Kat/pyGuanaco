"""AnnData-native matrices for scATAC gene scores and imputation."""

from .genescores import (
    add_gene_score_matrix,
    color_by_gene_score,
    get_gene_indices,
    get_gene_names,
    get_gene_scores,
    get_marker_gene_scores,
)
from .imputation import (
    add_impute_weights,
    get_impute_weights,
    impute_gene_scores,
    impute_matrix,
)
from .tilematrix import add_tile_matrix

__all__ = [
    "add_gene_score_matrix",
    "add_impute_weights",
    "add_tile_matrix",
    "color_by_gene_score",
    "get_gene_indices",
    "get_gene_names",
    "get_gene_scores",
    "get_impute_weights",
    "get_marker_gene_scores",
    "impute_gene_scores",
    "impute_matrix",
]
