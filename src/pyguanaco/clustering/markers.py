"""Compatibility wrappers for the canonical :mod:`pyguanaco.de` API."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np

from ..de import (
    DifferentialExpressionError,
    get_marker_features as _get_marker_features,
    get_marker_genes,
)


def get_marker_features(
    adata: ad.AnnData,
    group_by: str = "Clusters",
    use_groups: list[str] | None = None,
    bgd_groups: list[str] | None = None,
    use_matrix: str = "PeakMatrix",
    bias: list[str] | None = None,
    norm_by: str | None = None,
    test_method: str = "wilcoxon",
    max_cells: int = 500,
    scale_to: float = 10_000.0,
    k: int = 100,
    buffer_ratio: float = 0.8,
    binarize: bool = False,
    use_seqnames: list[str] | None = None,
    closest: bool = False,
    threads: int | None = None,
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run :func:`pyguanaco.de.get_marker_features` with PeakMatrix default."""
    return _get_marker_features(
        adata,
        group_by=group_by,
        use_groups=use_groups,
        bgd_groups=bgd_groups,
        use_matrix=use_matrix,
        bias=bias,
        norm_by=norm_by,
        test_method=test_method,
        max_cells=max_cells,
        scale_to=scale_to,
        k=k,
        buffer_ratio=buffer_ratio,
        binarize=binarize,
        use_seqnames=use_seqnames,
        closest=closest,
        threads=threads,
        seed=seed,
        verbose=verbose,
    )


def unique_groups_safe(groups: np.ndarray, subset: list[str]) -> list[str]:
    """Return requested groups that are present in ``groups``."""
    present = {str(value) for value in groups}
    return [str(group) for group in subset if str(group) in present]


__all__ = [
    "DifferentialExpressionError",
    "get_marker_features",
    "get_marker_genes",
    "unique_groups_safe",
]
