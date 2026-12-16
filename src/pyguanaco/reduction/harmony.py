"""AnnData-native Harmony integration for scATAC reduced dimensions."""

from __future__ import annotations

import inspect
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from ..utils.atac import (
    AtacDataError,
    resolve_atac_matrix,
    resolve_reduced_dims,
    require_atac_anndata,
)


def add_harmony(
    adata: ad.AnnData,
    reduced_dims: str = "IterativeLSI",
    dims_to_use: list[int] | None = None,
    scale_dims: bool | None = None,
    cor_cutoff: float = 0.75,
    name: str = "Harmony",
    group_by: str = "Sample",
    theta: float | None = None,
    lamb: float | None = None,
    sigma: float = 0.1,
    nclust: int | None = None,
    tau: float = 0.0,
    block_size: float = 0.05,
    max_iter_harmony: int = 10,
    max_iter_kmeans: int = 4,
    epsilon_cluster: float = 1e-3,
    epsilon_harmony: float = 1e-2,
    alpha: float = 0.2,
    batch_prop_cutoff: float = 1e-5,
    seed: int = 0,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Correct an existing embedding for batch effects with Harmony."""
    require_atac_anndata(adata)
    if name in adata.obsm and not force:
        return adata
    column = _resolve_group_column(adata, group_by)
    matrix = resolve_reduced_dims(
        adata,
        reduced_dims,
        dims_to_use=dims_to_use,
        scale_dims=scale_dims,
        cor_cutoff=cor_cutoff,
    )
    corrected = _run_harmony(
        matrix,
        obs=adata.obs,
        group_column=column,
        theta=theta,
        lamb=lamb,
        sigma=sigma,
        nclust=nclust,
        tau=tau,
        block_size=block_size,
        max_iter_harmony=max_iter_harmony,
        max_iter_kmeans=max_iter_kmeans,
        epsilon_cluster=epsilon_cluster,
        epsilon_harmony=epsilon_harmony,
        alpha=alpha,
        batch_prop_cutoff=batch_prop_cutoff,
        seed=seed,
        verbose=verbose,
    )
    adata.obsm[name] = corrected.astype(np.float32)
    params: dict[str, Any] = {
        "reducedDims": str(reduced_dims),
        "dimsToUse": np.asarray(
            dims_to_use if dims_to_use is not None else [], dtype=np.int32
        ),
        "scaleDims": bool(scale_dims) if scale_dims is not None else False,
        "corCutOff": float(cor_cutoff),
        "groupBy": str(column),
        "sigma": float(sigma),
        "nclust": int(nclust) if nclust is not None else 0,
        "max_iter_harmony": int(max_iter_harmony),
        "seed": int(seed),
    }
    if theta is not None:
        params["theta"] = float(theta)
    if lamb is not None:
        params["lamb"] = float(lamb)
    adata.uns[f"{name}_params"] = params
    adata.uns[f"{name}_scaleDims"] = False
    if verbose:
        print(f"Stored Harmony correction in adata.obsm[{name!r}]")
    return adata


def add_opt_harmony(
    adata: ad.AnnData,
    use_matrix: str = "PeakMatrix",
    group_by: str = "Sample",
    n_lsi_components: int = 50,
    var_features: int = 25_000,
    corr_threshold: float = 0.6,
    name: str = "OptHarmony",
    theta: float = 1.0,
    lamb: float = 1.0,
    sigma: float = 0.1,
    nclust: int | None = None,
    tau: float = 0.0,
    block_size: float = 0.05,
    max_iter_harmony: int = 10,
    max_iter_kmeans: int = 4,
    epsilon_cluster: float = 1e-3,
    epsilon_harmony: float = 1e-2,
    alpha: float = 0.2,
    batch_prop_cutoff: float = 1e-5,
    seed: int = 42,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Run TF-IDF/SVD, drop depth-correlated SVD axes, then run Harmony."""
    require_atac_anndata(adata)
    obsm_key = name if name.startswith("X_") else f"X_{name}"
    if obsm_key in adata.obsm and not force:
        return adata
    column = _resolve_group_column(adata, group_by)
    matrix, _ = resolve_atac_matrix(adata, use_matrix, binarize=True)
    x_csr = sparse.csr_matrix(matrix, dtype=np.float64)
    n_cells, n_features = x_csr.shape
    if n_cells < 2 or n_features < 2:
        raise AtacDataError("Optimized Harmony requires at least two cells and features")
    feature_sums = np.asarray(x_csr.sum(axis=0)).ravel()
    nonzero = np.flatnonzero(feature_sums > 0)
    if nonzero.size == 0:
        raise AtacDataError("No accessible features remain for optimized Harmony")
    selected = nonzero[
        np.argsort(feature_sums[nonzero], kind="stable")[::-1]
    ][: min(int(var_features), len(nonzero))]
    selected = np.sort(selected)
    tfidf = TfidfTransformer(norm="l1", use_idf=True, sublinear_tf=False)
    transformed = tfidf.fit_transform(x_csr[:, selected])
    max_components = min(n_cells - 1, len(selected) - 1)
    if max_components < 1:
        raise AtacDataError("Too few features remain for optimized Harmony")
    n_components = min(int(n_lsi_components), max_components)
    svd = TruncatedSVD(n_components=n_components, random_state=int(seed))
    lsi = svd.fit_transform(transformed)
    depth = _depth_values(adata, x_csr)
    log_depth = np.log10(np.maximum(depth, 0.0) + 1.0)
    correlations = np.zeros(n_components, dtype=float)
    for dimension in range(n_components):
        values = lsi[:, dimension]
        if np.std(values) > 0 and np.std(log_depth) > 0:
            correlations[dimension] = float(np.corrcoef(values, log_depth)[0, 1])
    keep = np.flatnonzero(np.abs(correlations) < float(corr_threshold))
    if keep.size == 0:
        raise AtacDataError(
            "All LSI components were removed by the depth-correlation filter"
        )
    filtered = lsi[:, keep]
    corrected = _run_harmony(
        filtered,
        obs=adata.obs,
        group_column=column,
        theta=theta,
        lamb=lamb,
        sigma=sigma,
        nclust=nclust,
        tau=tau,
        block_size=block_size,
        max_iter_harmony=max_iter_harmony,
        max_iter_kmeans=max_iter_kmeans,
        epsilon_cluster=epsilon_cluster,
        epsilon_harmony=epsilon_harmony,
        alpha=alpha,
        batch_prop_cutoff=batch_prop_cutoff,
        seed=seed,
        verbose=verbose,
    )
    adata.obsm[obsm_key] = corrected.astype(np.float32)
    adata.obsm[f"{obsm_key}_lsi"] = lsi.astype(np.float32)
    adata.obsm[f"{obsm_key}_lsi_filtered"] = filtered.astype(np.float32)
    adata.uns[f"{obsm_key}_params"] = {
        "useMatrix": str(use_matrix),
        "varFeatures": int(len(selected)),
        "nLSIComponents": int(n_components),
        "corrThreshold": float(corr_threshold),
        "droppedComponents": np.flatnonzero(
            np.abs(correlations) >= float(corr_threshold)
        ).astype(np.int32),
        "correlations": correlations.astype(np.float32),
        "nKeep": int(len(keep)),
        "groupBy": str(column),
        "theta": float(theta),
        "lamb": float(lamb),
        "seed": int(seed),
    }
    if verbose:
        print(f"Stored optimized Harmony in adata.obsm[{obsm_key!r}]")
    return adata


def _resolve_group_column(adata: ad.AnnData, group_by: str) -> str:
    if group_by in adata.obs:
        return group_by
    matches = [
        str(column)
        for column in adata.obs.columns
        if str(column).lower() == str(group_by).lower()
    ]
    if len(matches) == 1:
        return matches[0]
    raise AtacDataError(
        f"Group column {group_by!r} not found in obs; "
        f"available: {list(adata.obs.columns)}"
    )


def _depth_values(adata: ad.AnnData, matrix: sparse.csr_matrix) -> np.ndarray:
    for column in ("nFrags", "n_fragments", "n_counts"):
        if column in adata.obs:
            return np.nan_to_num(np.asarray(adata.obs[column], dtype=float))
    return np.asarray(matrix.sum(axis=1)).ravel().astype(float)


def _run_harmony(
    matrix: np.ndarray,
    *,
    obs: pd.DataFrame,
    group_column: str,
    theta: float | None,
    lamb: float | None,
    sigma: float,
    nclust: int | None,
    tau: float,
    block_size: float,
    max_iter_harmony: int,
    max_iter_kmeans: int,
    epsilon_cluster: float,
    epsilon_harmony: float,
    alpha: float,
    batch_prop_cutoff: float,
    seed: int,
    verbose: bool,
) -> np.ndarray:
    try:
        import harmonypy
    except ImportError as error:
        raise ImportError(
            "harmonypy is required for add_harmony(); install pyguanaco[atac] "
            "or `pip install harmonypy`"
        ) from error
    if matrix.shape[0] != len(obs):
        raise AtacDataError("Reduced dimensions and obs have different row counts")
    metadata = pd.DataFrame(
        {group_column: obs[group_column].to_numpy()},
        index=obs.index,
    )
    arguments: dict[str, Any] = {
        "theta": theta,
        "lamb": lamb,
        "sigma": sigma,
        "nclust": nclust,
        "tau": tau,
        "block_size": block_size,
        "max_iter_harmony": max_iter_harmony,
        "max_iter_kmeans": max_iter_kmeans,
        "epsilon_cluster": epsilon_cluster,
        "epsilon_harmony": epsilon_harmony,
        "alpha": alpha,
        "batch_prop_cutoff": batch_prop_cutoff,
        "verbose": verbose,
        "random_state": seed,
    }
    supported = inspect.signature(harmonypy.run_harmony).parameters
    arguments = {
        key: value
        for key, value in arguments.items()
        if key in supported and value is not None
    }
    result = harmonypy.run_harmony(
        data_mat=np.asarray(matrix, dtype=float),
        meta_data=metadata,
        vars_use=[group_column],
        **arguments,
    )
    corrected = np.asarray(result.Z_corr, dtype=float)
    if corrected.shape == (matrix.shape[0], matrix.shape[1]):
        return corrected
    if corrected.shape == (matrix.shape[1], matrix.shape[0]):
        return corrected.T
    raise AtacDataError(
        f"Harmony returned unexpected shape {corrected.shape}; "
        f"expected {(matrix.shape[0], matrix.shape[1])}"
    )


__all__ = ["add_harmony", "add_opt_harmony"]
