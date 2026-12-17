"""AnnData-native UMAP and t-SNE embeddings for scATAC data."""

from __future__ import annotations

import inspect
from typing import Any

import anndata as ad
import numpy as np

from ..utils.atac import (
    AtacDataError,
    require_atac_anndata,
    resolve_reduced_dims,
)


def add_umap(
    adata: ad.AnnData,
    reduced_dims: str = "IterativeLSI",
    name: str = "UMAP",
    n_neighbors: int = 40,
    min_dist: float = 0.4,
    metric: str = "cosine",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    sample_cells: int | None = None,
    outlier_quantile: float = 0.9,
    save_model: bool = False,
    verbose: bool = True,
    seed: int = 1,
    force: bool = False,
    threads: int = 1,
    **kwargs: Any,
) -> ad.AnnData:
    """Compute a UMAP embedding from ``adata.obsm[reduced_dims]``."""
    require_atac_anndata(adata)
    del outlier_quantile, save_model
    emb_key = name if name.startswith("X_") else f"X_{name.lower()}"
    if emb_key in adata.obsm and not force:
        return adata
    coordinates = resolve_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=dims_to_use,
        scale_dims=scale_dims,
        cor_cutoff=cor_cutoff,
    )
    n_cells = coordinates.shape[0]
    if n_cells < 3:
        raise AtacDataError("UMAP requires at least three cells")
    if n_neighbors < 2:
        raise AtacDataError("n_neighbors must be at least 2")
    try:
        import umap
    except ImportError as error:
        raise ImportError(
            "umap-learn is required for add_umap(); install pyguanaco[atac] "
            "or `pip install umap-learn`"
        ) from error

    effective_neighbors = min(int(n_neighbors), n_cells - 1)
    reduced_params = adata.uns.get(f"{reduced_dims}_params", {})
    if not isinstance(reduced_params, dict):
        reduced_params = {}
    resolved_scale_dims = (
        bool(reduced_params.get("scaleDims", False))
        if scale_dims is None
        else bool(scale_dims)
    )
    model_kwargs = dict(kwargs)
    if (
        "compatibility_layout" in inspect.signature(umap.UMAP).parameters
        and "compatibility_layout" not in model_kwargs
    ):
        model_kwargs["compatibility_layout"] = True
    model = umap.UMAP(
        n_neighbors=effective_neighbors,
        min_dist=float(min_dist),
        metric=str(metric),
        random_state=int(seed),
        n_jobs=int(threads),
        verbose=bool(verbose),
        **model_kwargs,
    )
    if sample_cells is not None and 2 <= int(sample_cells) < n_cells:
        sample_size = int(sample_cells)
        rng = np.random.default_rng(int(seed))
        sample = np.sort(rng.choice(n_cells, size=sample_size, replace=False))
        remainder = np.setdiff1d(np.arange(n_cells), sample)
        model.fit(coordinates[sample])
        embedding = np.zeros((n_cells, 2), dtype=np.float64)
        embedding[sample] = model.embedding_
        embedding[remainder] = model.transform(coordinates[remainder])
    else:
        embedding = model.fit_transform(coordinates)

    adata.obsm[emb_key] = np.asarray(embedding, dtype=np.float32)
    adata.uns[f"{name}_params"] = {
        "reducedDims": str(reduced_dims),
        "nNeighbors": int(n_neighbors),
        "effectiveNeighbors": int(effective_neighbors),
        "minDist": float(min_dist),
        "metric": str(metric),
        "dimsToUse": (
            [int(dimension) for dimension in dims_to_use]
            if dims_to_use is not None
            else []
        ),
        "scaleDims": resolved_scale_dims,
        "corCutOff": float(cor_cutoff) if cor_cutoff is not None else None,
        "seed": int(seed),
    }
    if verbose:
        print(f"Stored UMAP embedding in adata.obsm[{emb_key!r}]")
    return adata


def add_tsne(
    adata: ad.AnnData,
    reduced_dims: str = "IterativeLSI",
    name: str = "TSNE",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    perplexity: float = 30.0,
    seed: int = 1,
    force: bool = False,
    **kwargs: Any,
) -> ad.AnnData:
    """Compute a t-SNE embedding from ``adata.obsm[reduced_dims]``."""
    require_atac_anndata(adata)
    emb_key = name if name.startswith("X_") else f"X_{name.lower()}"
    if emb_key in adata.obsm and not force:
        return adata
    coordinates = resolve_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=dims_to_use,
        scale_dims=scale_dims,
        cor_cutoff=cor_cutoff,
    )
    n_cells = coordinates.shape[0]
    if n_cells < 3:
        raise AtacDataError("t-SNE requires at least three cells")
    try:
        from sklearn.manifold import TSNE
    except ImportError as error:
        raise ImportError("scikit-learn is required for add_tsne()") from error

    effective_perplexity = min(
        float(perplexity),
        max(1.0, (n_cells - 1) / 3.0),
    )
    tsne_kwargs = dict(kwargs)
    if coordinates.shape[1] < 2 and "init" not in tsne_kwargs:
        tsne_kwargs["init"] = "random"
    tsne = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        random_state=int(seed),
        **tsne_kwargs,
    )
    embedding = tsne.fit_transform(coordinates)
    adata.obsm[emb_key] = np.asarray(embedding, dtype=np.float32)
    adata.uns[f"{name}_params"] = {
        "reducedDims": str(reduced_dims),
        "perplexity": float(perplexity),
        "effectivePerplexity": float(effective_perplexity),
    }
    return adata


__all__ = ["add_tsne", "add_umap"]
