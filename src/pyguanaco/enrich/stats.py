"""Statistical helpers for regulatory-activity gene-set enrichment."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def bh_fdr(pvalues: np.ndarray | list[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, preserving input order."""
    values = np.asarray(pvalues, dtype=float)
    output = np.ones(values.shape, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return output
    indices = np.flatnonzero(finite)
    ordered = values[indices]
    order = np.argsort(ordered, kind="stable")
    sorted_values = ordered[order]
    n_tests = len(sorted_values)
    adjusted = np.empty(n_tests, dtype=float)
    running = 1.0
    for rank_index in range(n_tests - 1, -1, -1):
        rank = rank_index + 1
        candidate = sorted_values[rank_index] * n_tests / rank
        running = min(running, candidate)
        adjusted[rank_index] = running
    result = np.empty(n_tests, dtype=float)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    output[indices] = result
    return output


def rank_normalize(values: np.ndarray) -> np.ndarray:
    """Convert scores to mean-zero, approximately unit-variance rank scores."""
    array = np.asarray(values, dtype=float)
    n_values = array.size
    if n_values < 2:
        return np.zeros(n_values, dtype=float)
    ranks = rankdata(array, method="average")
    scale = np.sqrt((n_values * n_values - 1.0) / 12.0)
    return (ranks - (n_values + 1.0) / 2.0) / max(float(scale), 1e-12)


def weighted_ks_es(
    gene_scores: np.ndarray,
    member_indices: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute a positive weighted-KS enrichment score and leading edges."""
    scores = np.asarray(gene_scores, dtype=float)
    members = np.unique(
        np.asarray(member_indices, dtype=np.int64)
    )
    n_genes = scores.size
    if members.size == 0 or n_genes == 0:
        return 0.0, np.asarray([], dtype=np.int64)
    if members.min() < 0 or members.max() >= n_genes:
        raise IndexError("Gene-set member index is outside the ranked vector")
    order = np.argsort(-scores, kind="stable")
    rank_lookup = np.empty(n_genes, dtype=np.int64)
    rank_lookup[order] = np.arange(n_genes, dtype=np.int64)
    hit_ranks = np.sort(rank_lookup[members])
    hit_weights = np.abs(scores[order[hit_ranks]])
    if hit_weights.sum() <= 0:
        hit_weights = np.ones(hit_weights.size, dtype=float)
    hit_fraction = hit_weights / hit_weights.sum()
    n_misses = n_genes - hit_ranks.size
    running = np.cumsum(hit_fraction)
    if n_misses > 0:
        misses_before_hit = (
            hit_ranks - np.arange(hit_ranks.size, dtype=np.int64)
        )
        running -= misses_before_hit.astype(float) / float(n_misses)
    peak_index = int(np.argmax(running))
    enrichment_score = float(max(0.0, running[peak_index]))
    leading_ranks = hit_ranks[: peak_index + 1]
    leading_genes = order[leading_ranks]
    return enrichment_score, leading_genes.astype(np.int64)


__all__ = ["bh_fdr", "rank_normalize", "weighted_ks_es"]
