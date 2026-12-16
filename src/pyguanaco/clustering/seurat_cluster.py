"""AnnData-native graph clustering for scATAC data."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from ..utils.atac import (
    AtacDataError,
    resolve_reduced_dims,
    require_atac_anndata,
)


def add_clusters(
    input_obj: ad.AnnData | np.ndarray,
    reduced_dims: str = "IterativeLSI",
    name: str = "Clusters",
    sample_cells: int | None = None,
    seed: int = 1,
    method: str = "Seurat",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    knn_assign: int = 10,
    n_outlier: int = 5,
    max_clusters: int = 25,
    test_bias: bool = True,
    filter_bias: bool = False,
    bias_clusters: float = 0.01,
    bias_col: str = "nFrags",
    bias_quantiles: tuple[float, float] = (0.05, 0.95),
    bias_enrich: float = 10.0,
    bias_proportion: float = 0.5,
    bias_pval: float = 0.05,
    n_perm: int = 500,
    prefix: str = "C",
    verbose: bool = True,
    force: bool = False,
    resolution: float = 2.0,
    n_clusters: int | None = None,
    **kwargs: Any,
) -> ad.AnnData | np.ndarray:
    """Cluster cells in a reduced-dimension matrix and optionally store labels."""
    del sample_cells, n_outlier, bias_clusters, knn_assign, kwargs
    if method.lower() not in {"seurat", "scran", "leiden", "spectral"}:
        raise AtacDataError(
            "method must be 'Seurat', 'Scran', 'Leiden', or 'Spectral'"
        )
    if resolution <= 0:
        raise AtacDataError("resolution must be positive")

    is_adata = isinstance(input_obj, ad.AnnData)
    if is_adata:
        require_atac_anndata(input_obj)
        if name in input_obj.obs and not force:
            return input_obj
        coordinates = resolve_reduced_dims(
            input_obj,
            reduced_dims,
            dims_to_use=dims_to_use,
            scale_dims=scale_dims,
            cor_cutoff=cor_cutoff,
        )
        depth = _depth_vector(input_obj, bias_col)
    else:
        coordinates = np.asarray(input_obj, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[0] < 2:
            raise AtacDataError("Clustering input must be a 2-D matrix with >= 2 rows")
        depth = None

    cluster_count = (
        int(n_clusters)
        if n_clusters is not None
        else _infer_cluster_count(
            coordinates.shape[0],
            max_clusters=max_clusters,
            resolution=resolution,
        )
    )
    cluster_count = max(1, min(coordinates.shape[0], cluster_count))
    clusters = _seurat_cluster(
        coordinates,
        n_clusters=cluster_count,
        resolution=resolution,
        method=method,
        seed=seed,
    )
    if test_bias and filter_bias and depth is not None:
        clusters = _filter_bias_clusters(
            clusters,
            depth,
            bias_quantiles=bias_quantiles,
            bias_enrich=bias_enrich,
            bias_proportion=bias_proportion,
            bias_pval=bias_pval,
            n_perm=n_perm,
            seed=seed,
        )

    unique = sorted(np.unique(clusters).tolist())
    label_map = {cluster: f"{prefix}{index + 1}" for index, cluster in enumerate(unique)}
    labels = np.asarray([label_map[cluster] for cluster in clusters], dtype=object)
    if not is_adata:
        return labels

    categories = [label_map[cluster] for cluster in unique]
    input_obj.obs[name] = pd.Categorical(labels, categories=categories)
    input_obj.uns[f"{name}_params"] = {
        "reducedDims": str(reduced_dims),
        "method": str(method),
        "resolution": float(resolution),
        "nClusters": int(len(unique)),
        "seed": int(seed),
    }
    if verbose:
        print(f"Stored {len(unique)} clusters in adata.obs[{name!r}]")
    return input_obj


def _infer_cluster_count(
    n_cells: int,
    *,
    max_clusters: int,
    resolution: float,
) -> int:
    if n_cells <= 2:
        return 1
    estimate = int(round(np.sqrt(n_cells / 2.0) * float(resolution) / 2.0))
    return max(2, min(int(max_clusters), n_cells, estimate))


def _seurat_cluster(
    coordinates: np.ndarray,
    *,
    n_clusters: int,
    resolution: float,
    method: str,
    seed: int,
) -> np.ndarray:
    if n_clusters == 1:
        return np.zeros(coordinates.shape[0], dtype=np.int64)
    if method.lower() in {"seurat", "leiden", "scran"}:
        try:
            import igraph as ig
            import leidenalg
        except ImportError:
            ig = None
            leidenalg = None
        if ig is not None and leidenalg is not None:
            snn = _build_snn(coordinates, k=min(20, coordinates.shape[0] - 1))
            sources, targets = snn.nonzero()
            graph = ig.Graph(
                n=coordinates.shape[0],
                edges=list(zip(sources.tolist(), targets.tolist())),
                directed=False,
            )
            graph.es["weight"] = snn[sources, targets].A1.tolist()
            partition = leidenalg.find_partition(
                graph,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=resolution,
                seed=seed,
            )
            labels = np.asarray(partition.membership, dtype=np.int64)
            if len(np.unique(labels)) == n_clusters:
                return labels
    if coordinates.shape[0] <= 1500:
        return _spectral_clusters(coordinates, n_clusters=n_clusters, seed=seed)
    return KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=10,
    ).fit_predict(coordinates)


def _spectral_clusters(
    coordinates: np.ndarray,
    *,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    from sklearn.cluster import SpectralClustering

    affinity = _build_snn(
        coordinates,
        k=min(max(2, 10), coordinates.shape[0] - 1),
    )
    affinity = affinity + sparse.eye(coordinates.shape[0], format="csr") * 1e-6
    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        random_state=seed,
        assign_labels="kmeans",
        n_init=10,
    )
    return model.fit_predict(affinity.toarray())


def _build_snn(coordinates: np.ndarray, *, k: int) -> sparse.csr_matrix:
    n_cells = coordinates.shape[0]
    k = max(1, min(int(k), n_cells - 1))
    metric = "cosine" if coordinates.shape[1] > 3 else "euclidean"
    neighbors = NearestNeighbors(n_neighbors=k, metric=metric)
    neighbors.fit(coordinates)
    indices = neighbors.kneighbors(coordinates, return_distance=False)
    rows = np.repeat(np.arange(n_cells, dtype=np.int64), k)
    cols = indices.ravel()
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=float), (rows, cols)),
        shape=(n_cells, n_cells),
    )
    intersection = (adjacency @ adjacency.T).toarray()
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    union = degrees[:, None] + degrees[None, :] - intersection
    snn = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=float),
        where=union > 0,
    )
    np.fill_diagonal(snn, 0.0)
    return sparse.csr_matrix(snn)


def _depth_vector(adata: ad.AnnData, bias_col: str) -> np.ndarray | None:
    for column in (bias_col, "nFrags", "n_fragments", "n_counts"):
        if column in adata.obs:
            return np.log10(
                np.maximum(np.asarray(adata.obs[column], dtype=float), 0.0) + 1.0
            )
    return None


def _filter_bias_clusters(
    clusters: np.ndarray,
    cell_depth: np.ndarray,
    *,
    bias_quantiles: tuple[float, float],
    bias_enrich: float,
    bias_proportion: float,
    bias_pval: float,
    n_perm: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    q_low, q_high = np.quantile(cell_depth, bias_quantiles)
    extreme = (cell_depth <= q_low) | (cell_depth >= q_high)
    if not extreme.any():
        return clusters
    baseline = float(extreme.mean())
    result = clusters.copy()
    for cluster in np.unique(clusters):
        mask = clusters == cluster
        n_cluster = int(mask.sum())
        n_extreme = int(extreme[mask].sum())
        observed = (n_extreme / n_cluster) / max(baseline, 1e-9)
        permutations = np.zeros(int(n_perm), dtype=float)
        for index in range(int(n_perm)):
            permuted = rng.permutation(extreme)
            permutations[index] = (
                permuted[mask].mean() / max(baseline, 1e-9)
            )
        pvalue = float((np.sum(permutations >= observed) + 1) / (n_perm + 1))
        if (
            observed > bias_enrich
            and pvalue < bias_pval
            and n_extreme / n_cluster > bias_proportion
        ):
            result[mask] = -1
    return result


__all__ = ["add_clusters"]
