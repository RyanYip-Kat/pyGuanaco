"""Canonical correlation analysis and anchor discovery in pure Python."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, svds
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd


@dataclass(frozen=True)
class CCAResult:
    """Canonical coordinates and feature loadings for RNA and ATAC."""

    rna_coordinates: np.ndarray
    atac_coordinates: np.ndarray
    rna_loadings: np.ndarray
    atac_loadings: np.ndarray
    singular_values: np.ndarray


def standardize_features(matrix: np.ndarray) -> np.ndarray:
    """Center and unit-variance scale each feature column."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional")
    means = values.mean(axis=0, keepdims=True)
    stds = values.std(axis=0, ddof=1, keepdims=True)
    safe_stds = np.where(stds > 1e-10, stds, 1.0)
    return (values - means) / safe_stds


def canonical_correlation_analysis(
    rna_matrix: np.ndarray,
    atac_matrix: np.ndarray,
    *,
    n_components: int = 30,
    seed: int = 1,
) -> CCAResult:
    """Run Seurat-style CCA on feature-standardized cell blocks.

    RNA and ATAC matrices are standardized independently. Their top canonical
    vectors come from a truncated SVD of ``ATAC @ RNA.T``; feature loadings
    project each modality back into its canonical cell coordinates, which are
    L2 normalized for cosine anchor matching.
    """
    rna_scaled = standardize_features(rna_matrix)
    atac_scaled = standardize_features(atac_matrix)
    if rna_scaled.shape[1] != atac_scaled.shape[1]:
        raise ValueError(
            "RNA and ATAC CCA matrices must have the same number of features"
        )
    n_rna, n_features = rna_scaled.shape
    n_atac = atac_scaled.shape[0]
    if n_rna < 2 or n_atac < 2:
        raise ValueError("CCA requires at least two cells in each modality")
    if n_features < 1:
        raise ValueError("CCA requires at least one feature")
    if int(n_components) < 1:
        raise ValueError("n_components must be at least 1")

    max_components = min(
        n_features,
        max(n_rna - 1, 1),
        max(n_atac - 1, 1),
    )
    components = min(int(n_components), int(max_components))
    atac_left, singular_values, rna_right_t = _truncated_cell_svd(
        atac_scaled,
        rna_scaled,
        components=components,
        seed=int(seed),
    )
    rna_loadings = rna_scaled.T @ rna_right_t.T
    atac_loadings = atac_scaled.T @ atac_left
    rna_coordinates = _l2_normalize_rows(rna_scaled @ rna_loadings)
    atac_coordinates = _l2_normalize_rows(atac_scaled @ atac_loadings)
    return CCAResult(
        rna_coordinates=rna_coordinates,
        atac_coordinates=atac_coordinates,
        rna_loadings=rna_loadings,
        atac_loadings=atac_loadings,
        singular_values=np.asarray(singular_values, dtype=np.float64),
    )


def _truncated_cell_svd(
    atac_scaled: np.ndarray,
    rna_scaled: np.ndarray,
    *,
    components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_atac, n_rna = atac_scaled.shape[0], rna_scaled.shape[0]
    if n_atac * n_rna <= 4_000_000:
        cross_cells = atac_scaled @ rna_scaled.T
        if min(cross_cells.shape) <= 64 or components >= min(cross_cells.shape) - 1:
            left, singular_values, right_t = np.linalg.svd(
                cross_cells,
                full_matrices=False,
            )
            return (
                left[:, :components],
                singular_values[:components],
                right_t[:components, :],
            )
        left, singular_values, right_t = randomized_svd(
            cross_cells,
            n_components=components,
            n_oversamples=max(10, components),
            n_iter=5,
            random_state=seed,
        )
        return left, singular_values, right_t

    def matvec(vector: np.ndarray) -> np.ndarray:
        return atac_scaled @ (rna_scaled.T @ vector)

    def rmatvec(vector: np.ndarray) -> np.ndarray:
        return rna_scaled @ (atac_scaled.T @ vector)

    operator = LinearOperator(
        shape=(n_atac, n_rna),
        dtype=np.float64,
        matvec=matvec,
        rmatvec=rmatvec,
    )
    left, singular_values, right_t = svds(
        operator,
        k=components,
        which="LM",
        v0=np.random.default_rng(seed).standard_normal(
            min(n_atac, n_rna)
        ),
    )
    order = np.argsort(singular_values)[::-1]
    return left[:, order], singular_values[order], right_t[order, :]


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return array / safe


def mutual_knn_anchor_weights(
    rna_coordinates: np.ndarray,
    atac_coordinates: np.ndarray,
    *,
    k_anchor: int = 5,
    temperature: float = 0.2,
) -> sparse.csr_matrix:
    """Return row-normalized ATAC-to-RNA anchor weights.

    Candidate pairs must be mutual k-nearest neighbors. Pairs whose relative
    nearest-neighbor ranks disagree by more than half the neighborhood are
    filtered as inconsistent; cells without surviving anchors fall back to
    their closest RNA cell so every ATAC cell receives a prediction.
    """
    rna = np.asarray(rna_coordinates, dtype=np.float64)
    atac = np.asarray(atac_coordinates, dtype=np.float64)
    if rna.ndim != 2 or atac.ndim != 2 or rna.shape[1] != atac.shape[1]:
        raise ValueError("Anchor coordinates must be same-width 2-D matrices")
    if rna.shape[0] < 1 or atac.shape[0] < 1:
        raise ValueError("Anchor search requires cells in both modalities")
    if int(k_anchor) < 1:
        raise ValueError("k_anchor must be at least 1")
    if float(temperature) <= 0:
        raise ValueError("temperature must be positive")

    k_eff = min(int(k_anchor), rna.shape[0], atac.shape[0])
    rna_neighbors = NearestNeighbors(
        n_neighbors=k_eff,
        metric="euclidean",
    ).fit(rna)
    atac_neighbors = NearestNeighbors(
        n_neighbors=k_eff,
        metric="euclidean",
    ).fit(atac)
    atac_to_rna_distances, atac_to_rna = rna_neighbors.kneighbors(atac)
    _, rna_to_atac = atac_neighbors.kneighbors(rna)
    atac_to_rna = atac_to_rna.astype(np.int64)
    rna_to_atac = rna_to_atac.astype(np.int64)

    rna_rank_lookup = [
        {int(atac_index): rank for rank, atac_index in enumerate(row)}
        for row in rna_to_atac
    ]
    atac_to_rna_similarity = _cosine_from_euclidean(atac_to_rna_distances)
    max_rank_difference = max(1, k_eff // 2)

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for atac_cell in range(atac.shape[0]):
        candidates: dict[int, float] = {}
        for atac_rank, rna_cell in enumerate(atac_to_rna[atac_cell]):
            rna_cell_int = int(rna_cell)
            rna_rank = rna_rank_lookup[rna_cell_int].get(int(atac_cell))
            if rna_rank is None:
                continue
            if abs(int(atac_rank) - int(rna_rank)) > max_rank_difference:
                continue
            similarity = float(atac_to_rna_similarity[atac_cell, atac_rank])
            candidates[rna_cell_int] = max(
                candidates.get(rna_cell_int, -np.inf),
                similarity,
            )

        nearest_rna = int(atac_to_rna[atac_cell, 0])
        nearest_similarity = float(atac_to_rna_similarity[atac_cell, 0])
        nearest_is_mutual = atac_cell in rna_rank_lookup[nearest_rna]
        if nearest_is_mutual and nearest_rna not in candidates:
            candidates[nearest_rna] = nearest_similarity
        if not candidates:
            candidates[nearest_rna] = nearest_similarity

        best_similarity = max(candidates.values())
        for rna_cell, similarity in candidates.items():
            if (
                nearest_is_mutual
                and rna_cell != nearest_rna
                and similarity < best_similarity - 0.35
            ):
                continue
            rows.append(int(atac_cell))
            cols.append(int(rna_cell))
            values.append(
                float(np.exp(similarity / float(temperature)))
            )

    weights = sparse.csr_matrix(
        (values, (rows, cols)),
        shape=(atac.shape[0], rna.shape[0]),
        dtype=np.float64,
    )
    weights.sum_duplicates()
    row_sums = np.asarray(weights.sum(axis=1)).ravel()
    inverse = np.divide(
        1.0,
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float64),
        where=row_sums > 0,
    )
    return sparse.csr_matrix(sparse.diags(inverse) @ weights)


def _cosine_from_euclidean(distances: np.ndarray) -> np.ndarray:
    similarity = 1.0 - np.square(np.asarray(distances, dtype=np.float64)) / 2.0
    return np.clip(similarity, -1.0, 1.0)


__all__ = [
    "CCAResult",
    "canonical_correlation_analysis",
    "mutual_knn_anchor_weights",
    "standardize_features",
]
