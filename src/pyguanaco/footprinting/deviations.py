"""chromVAR-style motif deviations stored directly on AnnData."""

from __future__ import annotations

import os
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from ._core import (
    DimensionError,
    Timer,
    ValidationError,
    extract_peak_sequences,
    get_peak_coordinates,
    get_peak_matrix,
    log_elapsed,
    log_message,
    require_anndata,
    resolve_genome_fasta,
)
from .motifs import (
    PWMatrix,
    _get_motif_names,
    add_motif_annotations,
    get_matches,
    get_peak_annotation,
)


def add_bgd_peaks(
    adata: ad.AnnData,
    genome_fasta: str | None = None,
    *,
    n_iterations: int = 50,
    w: float = 0.1,
    bin_size: int = 50,
    seed: int = 1,
    method: str = "chromVAR",
    layer: str | None = None,
    peak_coordinates: Any | None = None,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Compute GC/depth-matched background peak sets in ``adata.uns``."""
    require_anndata(adata)
    del w, bin_size, seed  # accepted for compatibility; matching is deterministic
    if method.lower() not in {"chromvar", "archr"}:
        raise ValueError("method must be 'chromVAR' or 'archr'")
    if n_iterations < 1:
        raise ValueError("n_iterations must be positive")
    if n_iterations > adata.n_vars:
        raise ValueError(
            f"n_iterations ({n_iterations}) cannot exceed peak count ({adata.n_vars})"
        )
    existing = adata.uns.get("background_peaks")
    if existing is not None and not force:
        return adata

    timer = Timer()
    coordinates = get_peak_coordinates(adata, peak_coordinates)
    fasta_path = resolve_genome_fasta(adata, genome_fasta)
    sequences = extract_peak_sequences(coordinates, fasta_path)
    gc = np.asarray(
        [
            (sequence.count("G") + sequence.count("C")) / max(len(sequence), 1)
            for sequence in sequences
        ],
        dtype=float,
    )
    matrix = get_peak_matrix(adata, layer=layer)
    peak_sums = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
    background = _chromvar_background_peaks(
        gc,
        peak_sums,
        n_iterations=n_iterations,
    )
    adata.uns["background_peaks"] = background.astype(np.int32)
    adata.uns["background_peaks_params"] = {
        "method": method,
        "n_iterations": int(n_iterations),
        "layer": layer,
        "genome_fasta": str(fasta_path),
    }
    if verbose:
        log_elapsed(
            f"Background peaks: {adata.n_vars} peaks x {n_iterations} iterations",
            timer,
            verbose=True,
        )
    return adata


def add_deviations_matrix(
    adata: ad.AnnData,
    peak_annotation: str = "Motif",
    *,
    matches: sparse.spmatrix | None = None,
    bgd_peaks: np.ndarray | None = None,
    matrix_name: str | None = None,
    out: tuple[str, ...] = ("z", "deviations"),
    binarize: bool = False,
    version: int = 2,
    layer: str | None = None,
    threads: int | None = None,
    force: bool = False,
    verbose: bool = True,
    backend: Literal["auto", "cython", "numpy"] = "auto",
) -> ad.AnnData:
    """Compute per-cell motif deviations and z-scores into ``adata.obsm``."""
    require_anndata(adata)
    if version != 2:
        raise ValueError("Only version=2 deviations are supported")
    if backend not in {"auto", "cython", "numpy"}:
        raise ValueError("backend must be 'auto', 'cython', or 'numpy'")
    if matrix_name is None:
        matrix_name = f"{peak_annotation}Matrix"
    unknown_out = set(out) - {"z", "deviations"}
    if unknown_out:
        raise ValueError(f"Unsupported deviations outputs: {sorted(unknown_out)}")
    if (
        not force
        and all(f"{matrix_name}_{assay}" in adata.obsm for assay in out)
    ):
        return adata

    match_matrix = (
        get_matches(adata, peak_annotation)
        if matches is None
        else sparse.csr_matrix(matches)
    )
    match_matrix = match_matrix.tocsc()
    n_peaks, n_motifs = match_matrix.shape
    if n_peaks != adata.n_vars:
        raise DimensionError(
            f"Motif matches have {n_peaks} peaks but AnnData has {adata.n_vars}"
        )
    annotation = get_peak_annotation(adata, peak_annotation)
    motif_names = annotation["motif_names"]
    if len(motif_names) != n_motifs:
        motif_names = _get_motif_names(adata, peak_annotation)
    if len(motif_names) != n_motifs:
        motif_names = [f"motif_{index}" for index in range(n_motifs)]

    if bgd_peaks is None:
        bgd_peaks = adata.uns.get("background_peaks")
    if bgd_peaks is None:
        raise ValidationError(
            "No background peaks found. Run add_bgd_peaks() first."
        )
    background = np.asarray(bgd_peaks, dtype=np.int32)
    if background.ndim != 2 or background.shape[0] != n_peaks:
        raise DimensionError(
            f"background_peaks must have shape ({n_peaks}, n_iterations), "
            f"got {background.shape}"
        )
    if background.size and (
        background.min() < 0 or background.max() >= n_peaks
    ):
        raise ValidationError("background_peaks contains out-of-range peak indices")

    matrix = get_peak_matrix(adata, layer=layer, binarize=binarize)
    timer = Timer()
    if verbose:
        log_message(
            f"Computing deviations: {adata.n_obs} cells x {n_motifs} motifs x "
            f"{background.shape[1]} background iterations",
            verbose=True,
        )

    if matrix.nnz == 0 or match_matrix.nnz == 0:
        deviations = np.zeros((adata.n_obs, n_motifs), dtype=np.float64)
        zscores = np.zeros_like(deviations)
    else:
        deviations, zscores = _compute_deviations(
            matrix,
            match_matrix,
            background,
            threads=threads,
            backend=backend,
        )

    if "z" in out:
        adata.obsm[f"{matrix_name}_z"] = zscores.astype(np.float32)
    if "deviations" in out:
        adata.obsm[f"{matrix_name}_deviations"] = deviations.astype(np.float32)
    adata.uns[f"{matrix_name}_names"] = np.asarray(motif_names, dtype=str)
    motif_ids = annotation.get("motif_ids", motif_names)
    motif_tf_names = annotation.get("motif_tf_names", motif_names)
    adata.uns[f"{matrix_name}_ids"] = np.asarray(motif_ids, dtype=str)
    adata.uns[f"{matrix_name}_tf_names"] = np.asarray(
        motif_tf_names,
        dtype=str,
    )
    adata.uns[f"{matrix_name}_params"] = {
        "peak_annotation": peak_annotation,
        "binarize": bool(binarize),
        "n_iterations": int(background.shape[1]),
        "version": int(version),
        "layer": layer,
    }
    if verbose:
        log_elapsed(
            f"Stored {matrix_name} z-scores and deviations in adata.obsm",
            timer,
            verbose=True,
        )
    return adata


def compute_motif_deviations(
    adata: ad.AnnData,
    motifs: Any | None = None,
    genome_fasta: str | None = None,
    *,
    n_background: int = 50,
    seed: int = 1,
    peak_annotation: str = "Motif",
    matrix_name: str | None = None,
    force: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Convenience workflow: annotate if needed, background, deviations, and return z-scores."""
    require_anndata(adata)
    motif_pwms: list[PWMatrix] | None = None
    motif_names: list[str] | None = None
    if motifs is not None:
        values = list(motifs.values()) if isinstance(motifs, dict) else list(motifs)
        if values and isinstance(values[0], PWMatrix):
            motif_pwms = values
        else:
            motif_names = [str(value) for value in values]

    if f"{peak_annotation}_matches" not in adata.varm:
        add_motif_annotations(
            adata,
            name=peak_annotation,
            motif_pwms=motif_pwms,
            motif_names=motif_names,
            genome_fasta=genome_fasta,
            force=force,
            verbose=verbose,
        )
    add_bgd_peaks(
        adata,
        genome_fasta=genome_fasta,
        n_iterations=n_background,
        seed=seed,
        force=force,
        verbose=verbose,
    )
    resolved_matrix_name = matrix_name or f"{peak_annotation}Matrix"
    add_deviations_matrix(
        adata,
        peak_annotation=peak_annotation,
        matrix_name=resolved_matrix_name,
        force=force,
        verbose=verbose,
    )
    return get_motif_deviations(
        adata,
        motifs=motif_names,
        assay="z",
        matrix_name=resolved_matrix_name,
    )


def get_motif_deviations(
    adata: ad.AnnData,
    motifs: str | list[str] | None = None,
    *,
    assay: Literal["z", "deviations"] = "z",
    matrix_name: str = "MotifMatrix",
) -> pd.DataFrame:
    """Retrieve per-cell motif deviations as a DataFrame."""
    require_anndata(adata)
    if assay not in {"z", "deviations"}:
        raise ValueError("assay must be 'z' or 'deviations'")
    key = f"{matrix_name}_{assay}"
    if key not in adata.obsm:
        raise ValidationError(
            f"{key!r} not found in adata.obsm. Run add_deviations_matrix() first."
        )
    matrix = np.asarray(adata.obsm[key], dtype=float)
    names = [
        str(value)
        for value in np.asarray(adata.uns.get(f"{matrix_name}_names", []))
    ]
    if matrix.shape[1] != len(names):
        names = [f"motif_{index}" for index in range(matrix.shape[1])]

    if motifs is None:
        selected = names
    else:
        requested = [motifs] if isinstance(motifs, str) else list(motifs)
        missing = [motif for motif in requested if motif not in names]
        if missing:
            raise ValidationError(
                f"Motifs not found in {matrix_name}: {missing}"
            )
        selected = [str(motif) for motif in requested]
    indices = [names.index(name) for name in selected]
    return pd.DataFrame(
        matrix[:, indices],
        index=adata.obs_names,
        columns=selected,
    )


def get_var_deviations(
    adata: ad.AnnData,
    name: str = "MotifMatrix",
    *,
    plot: bool = False,
    n: int = 25,
) -> pd.DataFrame | Any:
    """Rank motifs by cross-cell variability of their z-scores."""
    zscores = get_motif_deviations(adata, assay="z", matrix_name=name)
    variability = zscores.var(axis=0, ddof=1)
    frame = pd.DataFrame(
        {
            "name": zscores.columns,
            "combinedVars": variability.to_numpy(),
        }
    ).sort_values("combinedVars", ascending=False).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    if not plot:
        return frame

    import plotly.graph_objects as go

    top = frame.head(n)
    figure = go.Figure(
        go.Scatter(
            x=frame["rank"],
            y=frame["combinedVars"],
            mode="markers",
            text=frame["name"],
            hovertemplate="Motif: %{text}<br>Rank: %{x}<br>Variance: %{y:.4g}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=top["rank"],
            y=top["combinedVars"],
            mode="markers+text",
            text=top["name"],
            textposition="top center",
            marker={"size": 8, "color": "#B2182B"},
            showlegend=False,
        )
    )
    figure.update_layout(
        template="plotly_white",
        xaxis_title="Rank",
        yaxis_title="Cross-cell variance",
        title=f"{name}: variable motif deviations",
    )
    return figure


def _chromvar_background_peaks(
    gc: np.ndarray,
    peak_sums: np.ndarray,
    *,
    n_iterations: int,
) -> np.ndarray:
    bias = np.column_stack(
        [
            np.asarray(gc, dtype=float),
            np.log10(np.maximum(np.asarray(peak_sums, dtype=float), 1.0) + 1.0),
        ]
    )
    std = bias.std(axis=0)
    std[std == 0] = 1.0
    standardized = (bias - bias.mean(axis=0)) / std
    tree = cKDTree(standardized)
    _, indices = tree.query(standardized, k=int(n_iterations))
    array = np.asarray(indices, dtype=np.int32)
    if array.ndim == 1:
        array = array[:, None]
    return array


def _compute_deviations(
    matrix: sparse.csr_matrix,
    matches: sparse.csc_matrix,
    background: np.ndarray,
    *,
    threads: int | None,
    backend: Literal["auto", "cython", "numpy"],
) -> tuple[np.ndarray, np.ndarray]:
    n_cells = matrix.shape[0]
    n_peaks = matrix.shape[1]
    n_motifs = matches.shape[1]
    x_csc = matrix.tocsc()
    x_csc.sort_indices()
    x_csc = sparse.csc_matrix(
        (
            np.ascontiguousarray(x_csc.data, dtype=np.float64),
            np.ascontiguousarray(x_csc.indices, dtype=np.int32),
            np.ascontiguousarray(x_csc.indptr, dtype=np.int32),
        ),
        shape=x_csc.shape,
    )
    matches = sparse.csc_matrix(
        (
            np.ascontiguousarray(matches.data, dtype=np.float64),
            np.ascontiguousarray(matches.indices, dtype=np.int32),
            np.ascontiguousarray(matches.indptr, dtype=np.int32),
        ),
        shape=matches.shape,
    )
    peak_sums = np.asarray(x_csc.sum(axis=0)).ravel()
    total = float(peak_sums.sum())
    expected = (
        peak_sums.astype(np.float64) / total
        if total > 0
        else np.zeros(n_peaks, dtype=np.float64)
    )
    cell_sums = np.asarray(x_csc.sum(axis=1)).ravel().astype(np.float64)
    n_threads = int(threads or max(1, (os.cpu_count() or 2) // 2))

    if backend in {"auto", "cython"}:
        try:
            from .devscan import _deviations_cy

            deviations, zscores = _deviations_cy.compute(
                x_csc.indptr,
                x_csc.indices,
                x_csc.data,
                int(n_cells),
                np.ascontiguousarray(background, dtype=np.int32),
                matches.indptr,
                matches.indices,
                int(n_motifs),
                np.ascontiguousarray(expected, dtype=np.float64),
                np.ascontiguousarray(cell_sums, dtype=np.float64),
                n_threads,
            )
            return np.asarray(deviations), np.asarray(zscores)
        except ImportError:
            if backend == "cython":
                raise

    return _deviations_numpy(
        x_csc,
        matches,
        background,
        expected,
        cell_sums,
    )


def _deviations_numpy(
    matrix: sparse.csc_matrix,
    matches: sparse.csc_matrix,
    background: np.ndarray,
    expected: np.ndarray,
    cell_sums: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_cells = matrix.shape[0]
    n_motifs = matches.shape[1]
    n_iterations = background.shape[1]
    deviations = np.zeros((n_cells, n_motifs), dtype=np.float64)
    zscores = np.zeros((n_cells, n_motifs), dtype=np.float64)

    for motif_index in range(n_motifs):
        start = int(matches.indptr[motif_index])
        stop = int(matches.indptr[motif_index + 1])
        foreground = matches.indices[start:stop]
        if foreground.size == 0:
            continue
        observed = np.asarray(
            matrix[:, foreground].sum(axis=1)
        ).ravel().astype(np.float64)
        expected_fg = float(expected[foreground].sum())
        denominator = expected_fg * cell_sums
        foreground_deviation = np.divide(
            observed - denominator,
            denominator,
            out=np.zeros_like(observed),
            where=denominator > 0,
        )

        background_deviations = np.zeros(
            (n_cells, n_iterations), dtype=np.float64
        )
        for iteration in range(n_iterations):
            selected = background[foreground, iteration]
            observed_bg = np.asarray(
                matrix[:, selected].sum(axis=1)
            ).ravel().astype(np.float64)
            expected_bg = float(expected[selected].sum())
            denominator_bg = expected_bg * cell_sums
            background_deviations[:, iteration] = np.divide(
                observed_bg - denominator_bg,
                denominator_bg,
                out=np.zeros_like(observed_bg),
                where=denominator_bg > 0,
            )

        background_mean = background_deviations.mean(axis=1)
        background_sd = background_deviations.std(axis=1, ddof=1)
        deviation = foreground_deviation - background_mean
        deviations[:, motif_index] = deviation
        zscores[:, motif_index] = np.divide(
            deviation,
            background_sd,
            out=np.zeros_like(deviation),
            where=background_sd > 0,
        )
    return deviations, zscores


__all__ = [
    "add_bgd_peaks",
    "add_deviations_matrix",
    "compute_motif_deviations",
    "get_motif_deviations",
    "get_var_deviations",
]
