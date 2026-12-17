"""AnnData-native motif accessibility summaries and compatibility helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ._core import (
    ValidationError,
    extract_peak_sequences,
    get_peak_matrix,
    require_anndata,
    resolve_genome_fasta,
)
from ._fragments import (
    fasta_chrom_lengths,
    genome_kmer_counts_cached,
    insertion_kmer_counts,
    iter_fragment_chunks,
    iter_fragment_regions,
    motif_position_kmer_table,
    open_fragment_index,
)
from .motifs import (
    PWMatrix,
    _get_motif_names,
    _observed_levels,
    get_matches,
    get_peak_annotation,
    get_positions,
    load_motif_database,
)
from .motifs import (
    add_motif_annotations as _add_motif_annotations,
)

PositionWeightMatrix = PWMatrix


def get_jaspar_motifs(subset: str = "core") -> dict[str, PositionWeightMatrix]:
    """Return bundled JASPAR motifs keyed by TF name."""
    del subset
    return {
        pwm.name: pwm
        for pwm in load_motif_database("JASPAR2020", width=1)
    }


def add_motif_annotations(
    adata: ad.AnnData,
    motifs: Mapping[str, PositionWeightMatrix] | Sequence[PositionWeightMatrix] | None = None,
    genome_fasta: str | None = None,
    *,
    name: str = "Motif",
    motif_set: str = "JASPAR2020",
    cut_off: float | None = 5e-5,
    force: bool = False,
    verbose: bool = True,
    **kwargs: Any,
) -> ad.AnnData:
    """Compatibility wrapper around :func:`pyguanaco.footprinting.add_motif_annotations`."""
    pwms = None
    if motifs is not None:
        pwms = list(motifs.values()) if isinstance(motifs, Mapping) else list(motifs)
    return _add_motif_annotations(
        adata,
        motif_set=motif_set,
        name=name,
        motif_pwms=pwms,
        cut_off=cut_off,
        genome_fasta=genome_fasta,
        force=force,
        verbose=verbose,
        **kwargs,
    )


def build_motif_match_matrix(
    matches: Mapping[str, Any] | sparse.spmatrix,
    n_peaks: int,
) -> sparse.csr_matrix:
    """Build or normalize a binary peaks × motifs match matrix."""
    if sparse.issparse(matches):
        matrix = sparse.csr_matrix(matches, dtype=float)
        if matrix.shape[0] != n_peaks:
            raise ValueError(
                f"Match matrix has {matrix.shape[0]} rows, expected {n_peaks}"
            )
        matrix.data[:] = 1.0
        return matrix

    motif_names = list(matches.keys())
    rows: list[int] = []
    cols: list[int] = []
    for motif_index, motif_name in enumerate(motif_names):
        values = matches[motif_name]
        if len(values) == n_peaks:
            indices = np.flatnonzero(np.asarray(values, dtype=bool))
        else:
            indices = np.asarray(
                [
                    item[0] if isinstance(item, (tuple, list)) else int(item)
                    for item in values
                ],
                dtype=int,
            )
            indices = indices[(indices >= 0) & (indices < n_peaks)]
        rows.extend(indices.tolist())
        cols.extend([motif_index] * len(indices))
    return sparse.csr_matrix(
        (
            np.ones(len(rows), dtype=float),
            (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)),
        ),
        shape=(n_peaks, len(motif_names)),
    )


def compute_group_motif_accessibility(
    adata: ad.AnnData,
    groupby: str,
    *,
    peak_annotation: str = "Motif",
    layer: str | None = None,
    min_matches: int = 1,
) -> pd.DataFrame:
    """Summarize mean accessibility of motif-containing peaks by cell group."""
    require_anndata(adata)
    if groupby not in adata.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")
    matrix = get_peak_matrix(adata, layer=layer)
    matches = get_matches(adata, peak_annotation).tocsr()
    motif_names = _get_motif_names(adata, peak_annotation)
    groups = _observed_levels(adata.obs[groupby])
    labels = adata.obs[groupby].to_numpy()

    results = np.full((matches.shape[1], len(groups)), np.nan, dtype=float)
    for motif_index in range(matches.shape[1]):
        peak_indices = np.flatnonzero(
            matches.getcol(motif_index).toarray().ravel() > 0
        )
        if peak_indices.size < min_matches:
            continue
        activity = np.asarray(
            matrix[:, peak_indices].mean(axis=1)
        ).ravel()
        for group_index, group in enumerate(groups):
            results[motif_index, group_index] = activity[labels == group].mean()

    frame = pd.DataFrame(
        results,
        index=motif_names,
        columns=[str(group) for group in groups],
    )
    adata.uns["motif_group_accessibility"] = frame.to_dict(orient="list")
    return frame


def add_footprints(
    adata: ad.AnnData,
    motifs: str | Sequence[str] | None = None,
    group_by: str = "Clusters",
    *,
    flank: int = 250,
    bin_size: int = 1,
    fragments_path: str | Path | None = None,
    genome_fasta: str | Path | None = None,
    peak_annotation: str = "Motif",
    kmer_length: int = 6,
    min_cells: int = 25,
    max_cells: int | None = 500,
    normalization: str = "Subtract",
    flank_norm: int = 50,
    smooth_window: int | None = None,
    name: str = "Footprints",
    seed: int = 1,
    force: bool = False,
    verbose: bool = True,
    use_index: bool = True,
    cache_dir: str | Path | None = None,
    threads: int | None = None,
) -> ad.AnnData:
    """Compute strand-aware motif footprint profiles with Tn5 bias correction.

    The raw profiles count Tn5 fragment ends around motif matches for each
    observation group. Group-specific sequence bias is modeled from oriented
    k-mers at insertion sites relative to the reference genome k-mer
    background, then evaluated around the same motif sites.
    """
    require_anndata(adata)
    if force is False and f"{name}_raw" in adata.uns:
        return adata
    if group_by not in adata.obs:
        raise ValidationError(f"groupby column {group_by!r} not found in obs")
    if flank < 1 or bin_size < 1:
        raise ValidationError("flank and bin_size must be positive integers")
    if not 1 <= kmer_length <= 8:
        raise ValidationError("kmer_length must be between 1 and 8")
    if min_cells < 1 or (max_cells is not None and max_cells < min_cells):
        raise ValidationError("max_cells must be >= min_cells and min_cells >= 1")
    if flank_norm < 1:
        raise ValidationError("flank_norm must be positive")
    if smooth_window is not None and smooth_window < 1:
        raise ValidationError("smooth_window must be positive when provided")

    resolved_fragments = _resolve_fragments_path(adata, fragments_path)
    fasta_path = resolve_genome_fasta(adata, genome_fasta)
    group_names, barcode_to_group = _select_footprint_groups(
        adata,
        group_by=group_by,
        min_cells=min_cells,
        max_cells=max_cells,
        seed=seed,
    )
    if not group_names:
        raise ValidationError(
            f"No groups have at least {min_cells} cells in obs[{group_by!r}]"
        )

    annotation = get_peak_annotation(adata, peak_annotation)
    selected_motifs, motif_sites = _resolve_motif_sites(
        adata,
        motifs=motifs,
        annotation=annotation,
        peak_annotation=peak_annotation,
        genome_fasta=fasta_path,
    )
    x_grid = np.arange(-int(flank), int(flank) + 1, int(bin_size), dtype=np.int32)
    n_positions = len(x_grid)
    raw = np.zeros(
        (len(selected_motifs), len(group_names), n_positions), dtype=np.float64
    )
    chrom_centers: dict[str, np.ndarray] = {}
    motif_chrom_sites: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    for motif_name in selected_motifs:
        by_chrom: dict[str, tuple[list[int], list[bool]]] = {}
        for chrom, center, strand in motif_sites.get(motif_name, []):
            bucket = by_chrom.setdefault(str(chrom), ([], []))
            bucket[0].append(int(center))
            bucket[1].append(strand == "-")
        converted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for chrom, (centers_value, minus_value) in by_chrom.items():
            centers_array = np.asarray(centers_value, dtype=np.int64)
            minus_array = np.asarray(minus_value, dtype=bool)
            order = np.argsort(centers_array, kind="mergesort")
            converted[chrom] = (centers_array[order], minus_array[order])
        motif_chrom_sites.append(converted)

    target_chroms = sorted(
        {chrom for sites in motif_chrom_sites for chrom in sites}
    )
    for chrom in target_chroms:
        all_centers = np.unique(
            np.concatenate(
                [sites[chrom][0] for sites in motif_chrom_sites if chrom in sites]
            )
        )
        chrom_centers[chrom] = all_centers

    bias_parts: dict[str, list[np.ndarray]] = {
        "chrom": [],
        "position": [],
        "orientation": [],
        "group": [],
    }
    bias_counts = np.zeros(len(group_names), dtype=np.int64)
    max_bias_sites = 100_000
    per_chunk_cap = 100
    fragment_rows = 0
    selected_barcodes = set(barcode_to_group)
    resolved_threads = (
        min(4, os.cpu_count() or 1)
        if threads is None
        else max(1, int(threads))
    )
    for chunk, collect_raw, collect_bias, chunk_bias_cap in (
        _iter_footprint_fragment_chunks(
            adata,
            resolved_fragments=resolved_fragments,
            fasta_path=fasta_path,
            barcodes=selected_barcodes,
            target_chroms=target_chroms,
            chrom_centers=chrom_centers,
            flank=int(flank),
            use_index=bool(use_index),
            max_bias_sites=max_bias_sites,
            seed=int(seed),
            threads=resolved_threads,
        )
    ):
        fragment_rows += len(chunk)
        group_values = np.fromiter(
            (barcode_to_group[str(barcode)] for barcode in chunk["barcode"]),
            dtype=np.int64,
            count=len(chunk),
        )
        for chrom, chrom_frame in chunk.groupby("chrom", sort=False):
            chrom_name = str(chrom)
            starts = chrom_frame["start"].to_numpy(dtype=np.int64)
            ends = chrom_frame["end"].to_numpy(dtype=np.int64)
            counts = chrom_frame["count"].to_numpy(dtype=np.int64)
            local_groups = group_values[chrom_frame.index.to_numpy()]

            if collect_bias:
                _sample_bias_events(
                    bias_parts,
                    bias_counts,
                    chrom=chrom_name,
                    starts=starts,
                    ends=ends,
                    groups=local_groups,
                    max_bias_sites=max_bias_sites,
                    per_chunk_cap=chunk_bias_cap or per_chunk_cap,
                )
            if not collect_raw:
                continue

            union_centers = chrom_centers.get(chrom_name)
            if union_centers is None:
                continue
            positions = np.concatenate([starts, ends])
            weights = np.concatenate([counts, counts])
            position_groups = np.concatenate([local_groups, local_groups])
            in_any_window = (
                np.searchsorted(union_centers, positions - flank, side="left")
                < np.searchsorted(union_centers, positions + flank, side="right")
            )
            if not in_any_window.any():
                continue
            positions = positions[in_any_window]
            weights = weights[in_any_window]
            position_groups = position_groups[in_any_window]

            for motif_index, sites_by_chrom in enumerate(motif_chrom_sites):
                site_data = sites_by_chrom.get(chrom_name)
                if site_data is None:
                    continue
                centers, minus_flags = site_data
                left = np.searchsorted(centers, positions - flank, side="left")
                right = np.searchsorted(centers, positions + flank, side="right")
                hits = right - left
                hit_mask = hits > 0
                if not hit_mask.any():
                    continue
                hit_positions = positions[hit_mask]
                hit_weights = weights[hit_mask]
                hit_groups = position_groups[hit_mask]
                hit_starts = left[hit_mask]
                hit_counts = hits[hit_mask]
                total_hits = int(hit_counts.sum())
                insertion_indices = np.repeat(
                    np.arange(len(hit_positions), dtype=np.int64), hit_counts
                )
                cumulative = np.cumsum(hit_counts) - hit_counts
                offsets = np.arange(total_hits, dtype=np.int64) - np.repeat(
                    cumulative, hit_counts
                )
                site_indices = np.repeat(hit_starts, hit_counts) + offsets
                relative = hit_positions[insertion_indices] - centers[site_indices]
                relative = np.where(minus_flags[site_indices], -relative, relative)
                bins = np.floor_divide(relative + flank, bin_size).astype(np.int64)
                valid = (bins >= 0) & (bins < n_positions)
                if valid.any():
                    valid_groups = hit_groups[insertion_indices][valid]
                    valid_bins = bins[valid]
                    valid_weights = hit_weights[insertion_indices][valid]
                    flat_indices = valid_groups * n_positions + valid_bins
                    raw[motif_index] += np.bincount(
                        flat_indices,
                        weights=valid_weights,
                        minlength=len(group_names) * n_positions,
                    ).reshape(len(group_names), n_positions)

    if fragment_rows == 0:
        raise ValidationError(
            "No fragments were found for the selected cells and motif chromosomes"
        )

    n_kmers = 4**int(kmer_length)
    if bias_parts["position"]:
        bias_chroms = np.concatenate(bias_parts["chrom"])
        bias_positions = np.concatenate(bias_parts["position"])
        bias_orientations = np.concatenate(bias_parts["orientation"])
        bias_groups = np.concatenate(bias_parts["group"])
        expected_counts = _expected_genome_kmer_counts(
            adata,
            name=name,
            fasta_path=fasta_path,
            chroms=sorted(set(bias_chroms.tolist())),
            k=int(kmer_length),
            cache_dir=cache_dir,
        )
        observed_counts = insertion_kmer_counts(
            fasta_path,
            bias_chroms.tolist(),
            bias_positions.tolist(),
            bias_orientations.tolist(),
            bias_groups.tolist(),
            n_groups=len(group_names),
            k=int(kmer_length),
        )
    else:
        expected_counts = np.ones(n_kmers, dtype=np.int64)
        observed_counts = np.zeros((len(group_names), n_kmers), dtype=np.float64)

    observed_total = observed_counts.sum(axis=1, keepdims=True)
    observed_frequency = np.divide(
        observed_counts,
        observed_total,
        out=np.full_like(observed_counts, 1.0 / n_kmers),
        where=observed_total > 0,
    )
    expected_total = float(expected_counts.sum())
    expected_frequency = (
        expected_counts.astype(np.float64) / expected_total
        if expected_total > 0
        else np.full(n_kmers, 1.0 / n_kmers, dtype=np.float64)
    )
    tn5_oe = (observed_frequency + 1e-6) / (
        expected_frequency[np.newaxis, :] + 1e-6
    )

    bias = np.zeros_like(raw)
    for motif_index, motif_name in enumerate(selected_motifs):
        sites = motif_sites.get(motif_name, [])
        position_table = motif_position_kmer_table(
            fasta_path,
            sites,
            x_grid,
            flank=int(flank),
            k=int(kmer_length),
        )
        if position_table.any():
            bias[motif_index] = (position_table @ tn5_oe.T).T

    method = _canonical_norm_method(normalization)
    normalized = normalize_footprints(
        raw,
        bias,
        method=method,
        flank_norm=int(flank_norm),
        smooth_window=smooth_window,
        x=x_grid,
    )
    adata.uns[f"{name}_params"] = {
        "group_by": str(group_by),
        "peak_annotation": str(peak_annotation),
        "flank": int(flank),
        "bin_size": int(bin_size),
        "kmer_length": int(kmer_length),
        "min_cells": int(min_cells),
        "max_cells": int(max_cells) if max_cells is not None else 0,
        "normalization": method,
        "flank_norm": int(flank_norm),
        "smooth_window": int(smooth_window) if smooth_window is not None else 0,
        "fragments_path": str(resolved_fragments),
        "genome_fasta": str(fasta_path),
    }
    adata.uns[f"{name}_motifs"] = np.asarray(selected_motifs, dtype=str)
    adata.uns[f"{name}_groups"] = np.asarray(
        [str(group) for group in group_names], dtype=str
    )
    adata.uns[f"{name}_x"] = x_grid.astype(np.int32)
    adata.uns[f"{name}_raw"] = raw.astype(np.float32)
    adata.uns[f"{name}_bias"] = bias.astype(np.float32)
    adata.uns[f"{name}_normalized"] = normalized.astype(np.float32)
    adata.uns[f"{name}_tn5_oe"] = tn5_oe.astype(np.float32)
    adata.uns[f"{name}_tn5_genome_kmer_counts"] = expected_counts.astype(np.int64)
    if verbose:
        print(
            f"Stored {len(selected_motifs)} motif footprints x "
            f"{len(group_names)} groups in adata.uns[{name!r}]"
        )
    return adata


def normalize_footprints(
    raw: np.ndarray,
    bias: np.ndarray,
    method: str | None = "Subtract",
    flank_norm: int = 50,
    smooth_window: int | None = None,
    *,
    x: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize footprint and expected-bias profiles along the last axis."""
    raw_array = np.asarray(raw, dtype=np.float64)
    bias_array = np.asarray(bias, dtype=np.float64)
    if raw_array.ndim == 0 or bias_array.ndim == 0:
        raise ValueError("raw and bias must have at least one dimension")
    if raw_array.shape != bias_array.shape:
        bias_array = np.broadcast_to(bias_array, raw_array.shape).copy()
    if raw_array.shape[-1] < 1:
        raise ValueError("Footprint profiles must contain at least one position")
    if flank_norm < 1:
        raise ValueError("flank_norm must be positive")
    if smooth_window is not None and smooth_window < 1:
        raise ValueError("smooth_window must be positive")
    canonical = _canonical_norm_method(method)

    if smooth_window and int(smooth_window) > 1:
        from scipy.ndimage import uniform_filter1d

        raw_array = uniform_filter1d(
            raw_array,
            size=int(smooth_window),
            axis=-1,
            mode="nearest",
        )
        bias_array = uniform_filter1d(
            bias_array,
            size=int(smooth_window),
            axis=-1,
            mode="nearest",
        )

    n_positions = raw_array.shape[-1]
    grid = (
        np.arange(n_positions, dtype=np.float64)
        if x is None
        else np.asarray(x, dtype=np.float64)
    )
    if grid.ndim != 1 or len(grid) != n_positions:
        raise ValueError("x must be one-dimensional and match the footprint axis")
    max_abs = float(np.max(np.abs(grid)))
    flank_mask = np.abs(grid) >= max_abs - float(flank_norm)
    if not flank_mask.any():
        flank_mask[:] = True

    flat_raw = raw_array.reshape(-1, n_positions)
    flat_bias = bias_array.reshape(-1, n_positions)
    raw_scale = np.maximum(flat_raw[:, flank_mask].mean(axis=1, keepdims=True), 1e-9)
    bias_scale = np.maximum(
        flat_bias[:, flank_mask].mean(axis=1, keepdims=True), 1e-9
    )
    raw_normalized = flat_raw / raw_scale
    bias_normalized = flat_bias / bias_scale

    if canonical == "None":
        result = raw_normalized
    elif canonical == "Subtract":
        result = raw_normalized - bias_normalized
    else:
        result = raw_normalized / np.maximum(bias_normalized, 1e-9)
    return result.reshape(raw_array.shape)


def get_footprints(
    adata: ad.AnnData,
    motifs: str | Sequence[str] | None = None,
    name: str = "Footprints",
) -> dict[str, Any]:
    """Return stored footprint assays and metadata from AnnData."""
    require_anndata(adata)
    required = (
        f"{name}_motifs",
        f"{name}_groups",
        f"{name}_x",
        f"{name}_raw",
        f"{name}_bias",
        f"{name}_normalized",
    )
    missing = [key for key in required if key not in adata.uns]
    if missing:
        raise ValidationError(
            f"Footprints {name!r} not found; run add_footprints() first. "
            f"Missing: {missing}"
        )
    available_motifs = [
        str(value) for value in np.asarray(adata.uns[f"{name}_motifs"]).tolist()
    ]
    if motifs is None:
        requested = available_motifs
    elif isinstance(motifs, str):
        requested = [motifs]
    else:
        requested = [str(value) for value in motifs]
    missing_motifs = [motif for motif in requested if motif not in available_motifs]
    if missing_motifs:
        raise ValidationError(
            f"Motifs not found in {name!r}: {missing_motifs}"
        )
    indices = [available_motifs.index(motif) for motif in requested]
    return {
        "motifs": requested,
        "groups": [
            str(value) for value in np.asarray(adata.uns[f"{name}_groups"]).tolist()
        ],
        "x": np.asarray(adata.uns[f"{name}_x"], dtype=np.int64).copy(),
        "raw": np.asarray(adata.uns[f"{name}_raw"])[indices].copy(),
        "bias": np.asarray(adata.uns[f"{name}_bias"])[indices].copy(),
        "normalized": np.asarray(adata.uns[f"{name}_normalized"])[indices].copy(),
        "params": dict(adata.uns.get(f"{name}_params", {})),
    }


def plot_footprints(
    adata_or_result: ad.AnnData | Mapping[str, Any],
    motifs: str | Sequence[str] | None = None,
    groups: Sequence[Any] | None = None,
    *,
    norm_method: str = "Subtract",
    flank_norm: int | None = None,
    smooth_window: int | None = None,
    name: str = "Footprints",
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot motif footprint profiles as a multi-panel Plotly figure."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from ..palettes import get_discrete_colors

    if isinstance(adata_or_result, ad.AnnData):
        result = get_footprints(adata_or_result, motifs=motifs, name=name)
    else:
        required = {"motifs", "groups", "x", "raw", "bias"}
        missing = required - set(adata_or_result)
        if missing:
            raise ValueError(f"Footprint result is missing keys: {sorted(missing)}")
        result = dict(adata_or_result)
        if motifs is not None:
            requested = [motifs] if isinstance(motifs, str) else list(motifs)
            available = [str(value) for value in result["motifs"]]
            indices = [available.index(str(value)) for value in requested]
            result["motifs"] = [available[index] for index in indices]
            result["raw"] = np.asarray(result["raw"])[indices]
            result["bias"] = np.asarray(result["bias"])[indices]

    motif_names = [str(value) for value in result["motifs"]]
    if not motif_names:
        raise ValueError("At least one motif is required for plotting")
    available_groups = [str(value) for value in result["groups"]]
    if groups is None:
        group_order = available_groups
    else:
        requested_groups = [str(value) for value in groups]
        missing_groups = [
            value for value in requested_groups if value not in available_groups
        ]
        if missing_groups:
            raise ValueError(f"Groups not found in footprint result: {missing_groups}")
        group_order = requested_groups
    group_indices = [available_groups.index(value) for value in group_order]

    raw = np.asarray(result["raw"], dtype=float)[:, group_indices, :]
    bias = np.asarray(result["bias"], dtype=float)[:, group_indices, :]
    x = np.asarray(result["x"], dtype=float)
    params = result.get("params", {})
    resolved_flank_norm = (
        int(flank_norm)
        if flank_norm is not None
        else int(params.get("flank_norm", 50))
    )
    resolved_smooth = (
        int(smooth_window)
        if smooth_window is not None
        else int(params.get("smooth_window", 0)) or None
    )
    values = normalize_footprints(
        raw,
        bias,
        method=norm_method,
        flank_norm=resolved_flank_norm,
        smooth_window=resolved_smooth,
        x=x,
    )

    n_motifs = len(motif_names)
    n_cols = 1 if n_motifs == 1 else 2
    n_rows = int(np.ceil(n_motifs / n_cols))
    figure = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=motif_names,
    )
    colors = get_discrete_colors(
        "pyguanaco_discrete_01", n=max(len(group_order), 1)
    )
    for motif_index, motif_name in enumerate(motif_names):
        row = motif_index // n_cols + 1
        col = motif_index % n_cols + 1
        for group_index, group_name in enumerate(group_order):
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=values[motif_index, group_index],
                    mode="lines",
                    name=group_name,
                    legendgroup=group_name,
                    showlegend=motif_index == 0,
                    line={"color": colors[group_index], "width": 1.8},
                    hovertemplate=(
                        f"{motif_name}<br>{group_name}<br>"
                        "Distance: %{x} bp<br>Value: %{y:.4g}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
        figure.add_vline(
            x=0,
            line_width=1,
            line_dash="dash",
            line_color="#6b7280",
            row=row,
            col=col,
        )
    figure.update_xaxes(title_text="Distance from motif (bp)")
    figure.update_yaxes(title_text="Normalized Tn5 insertions")
    figure.update_layout(
        template="plotly_white",
        height=max(360 * n_rows, 400),
        width=max(550 * n_cols, 600),
        title=title or f"{name}: {norm_method}",
        legend={"itemsizing": "constant"},
    )
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def _resolve_fragments_path(
    adata: ad.AnnData,
    fragments_path: str | Path | None,
) -> Path:
    if fragments_path is not None:
        path = Path(fragments_path)
    else:
        value = adata.uns.get("fragments_path")
        if value is None:
            genome = adata.uns.get("genome", {})
            if isinstance(genome, Mapping):
                value = genome.get("fragments", genome.get("fragments_path"))
        if value is None:
            raise ValidationError(
                "No fragments path found. Store it in adata.uns['fragments_path'] "
                "or pass fragments_path=..."
            )
        path = Path(str(value))
    if not path.exists():
        raise FileNotFoundError(f"Fragments file not found: {path}")
    return path


def _select_footprint_groups(
    adata: ad.AnnData,
    *,
    group_by: str,
    min_cells: int,
    max_cells: int | None,
    seed: int,
) -> tuple[list[Any], dict[str, int]]:
    series = adata.obs[group_by]
    rng = np.random.default_rng(int(seed))
    groups: list[Any] = []
    barcode_to_group: dict[str, int] = {}
    for group in _observed_levels(series):
        cell_names = adata.obs_names[series == group].astype(str).to_numpy()
        if len(cell_names) < min_cells:
            continue
        if max_cells is not None and len(cell_names) > max_cells:
            selected = np.sort(
                rng.choice(len(cell_names), size=max_cells, replace=False)
            )
            cell_names = cell_names[selected]
        group_index = len(groups)
        groups.append(group)
        for barcode in cell_names:
            barcode_to_group[str(barcode)] = group_index
    return groups, barcode_to_group


def _resolve_motif_sites(
    adata: ad.AnnData,
    *,
    motifs: str | Sequence[str] | None,
    annotation: Mapping[str, Any],
    peak_annotation: str,
    genome_fasta: Path,
) -> tuple[list[str], dict[str, list[tuple[str, int, str]]]]:
    available = [str(value) for value in annotation.get("motif_names", [])]
    if not available:
        raise ValidationError(
            f"No motif names are stored for annotation {peak_annotation!r}"
        )
    requested = (
        [motifs] if isinstance(motifs, str) else list(motifs or available)
    )
    pwms = list(annotation.get("pwms", []))
    aliases: dict[str, str] = {}
    for index, motif_name in enumerate(available):
        aliases[motif_name] = motif_name
        if index < len(pwms):
            pwm = pwms[index]
            aliases[str(pwm.name)] = motif_name
            aliases[str(pwm.id)] = motif_name
            aliases[str(pwm.tf_name)] = motif_name
    selected: list[str] = []
    for value in requested:
        canonical = aliases.get(str(value))
        if canonical is None:
            raise ValidationError(
                f"Motif {value!r} not found in annotation {peak_annotation!r}"
            )
        if canonical not in selected:
            selected.append(canonical)

    positions = get_positions(
        adata,
        name=peak_annotation,
        motifs=selected,
        genome_fasta=genome_fasta,
    )
    widths = {
        motif_name: (
            int(pwms[index].width) if index < len(pwms) else 1
        )
        for index, motif_name in enumerate(available)
    }
    sites: dict[str, list[tuple[str, int, str]]] = {}
    for motif_name in selected:
        converted: list[tuple[str, int, str]] = []
        for chrom, start, strand in positions.get(motif_name, []):
            center = int(start) + widths.get(motif_name, 1) // 2
            converted.append((str(chrom), center, str(strand)))
        sites[motif_name] = converted
    return selected, sites


def _iter_footprint_fragment_chunks(
    adata: ad.AnnData,
    *,
    resolved_fragments: Path,
    fasta_path: Path,
    barcodes: set[str],
    target_chroms: list[str],
    chrom_centers: Mapping[str, np.ndarray],
    flank: int,
    use_index: bool,
    max_bias_sites: int,
    seed: int,
    threads: int,
):
    """Yield fragment chunks for footprint counting and Tn5 bias sampling."""
    if use_index:
        index = open_fragment_index(resolved_fragments, build_if_missing=True)
        if index is not None:
            motif_regions = [
                (
                    chrom,
                    max(0, int(center) - int(flank)),
                    int(center) + int(flank) + 1,
                )
                for chrom, centers in chrom_centers.items()
                for center in centers.tolist()
            ]
            for chunk in iter_fragment_regions(
                resolved_fragments,
                motif_regions,
                barcodes=barcodes,
                chunk_size=250_000,
                index=index,
                threads=threads,
            ):
                yield chunk, True, False, 0
            if max_bias_sites > 0:
                bias_regions = _sample_indexed_bias_regions(
                    index,
                    fasta_path,
                    seed=int(seed),
                )
                for chunk in iter_fragment_regions(
                    resolved_fragments,
                    bias_regions,
                    barcodes=barcodes,
                    chunk_size=250_000,
                    index=index,
                ):
                    yield chunk, False, True, max_bias_sites
            return

    for chunk in iter_fragment_chunks(
        resolved_fragments,
        barcodes=barcodes,
        chroms=set(target_chroms),
    ):
        yield chunk, True, True, 100


def _sample_indexed_bias_regions(
    index: Any,
    fasta_path: Path,
    *,
    n_windows: int = 128,
    window_size: int = 200_000,
    seed: int = 1,
) -> list[tuple[str, int, int]]:
    """Choose deterministic non-overlapping genomic windows for Tn5 sampling."""
    lengths = fasta_chrom_lengths(fasta_path)
    blocks: list[tuple[str, int]] = []
    for chrom in index.contigs:
        length = lengths.get(str(chrom))
        if length is None or length <= 0:
            continue
        n_blocks = (int(length) + int(window_size) - 1) // int(window_size)
        blocks.extend((str(chrom), block) for block in range(n_blocks))
    if not blocks:
        return []
    if len(blocks) > int(n_windows):
        rng = np.random.default_rng(int(seed))
        selected_indices = np.sort(
            rng.choice(len(blocks), size=int(n_windows), replace=False)
        )
    else:
        selected_indices = np.arange(len(blocks), dtype=np.int64)
    regions: list[tuple[str, int, int]] = []
    for selected in selected_indices.tolist():
        chrom, block = blocks[selected]
        start = block * int(window_size)
        end = min(start + int(window_size), int(lengths[chrom]))
        if end > start:
            regions.append((chrom, start, end))
    return regions


def _expected_genome_kmer_counts(
    adata: ad.AnnData,
    *,
    name: str,
    fasta_path: Path,
    chroms: Sequence[str],
    k: int,
    cache_dir: str | Path | None,
) -> np.ndarray:
    """Reuse stored or persistently cached Tn5 reference k-mer counts."""
    n_kmers = 4**int(k)
    previous_params = adata.uns.get(f"{name}_params")
    stored = adata.uns.get(f"{name}_tn5_genome_kmer_counts")
    if (
        stored is not None
        and isinstance(previous_params, Mapping)
        and Path(str(previous_params.get("genome_fasta", ""))).expanduser().resolve()
        == Path(fasta_path).expanduser().resolve()
        and int(previous_params.get("kmer_length", -1)) == int(k)
    ):
        counts = np.asarray(stored, dtype=np.int64)
        if counts.shape == (n_kmers,):
            return counts.copy()
    return genome_kmer_counts_cached(
        fasta_path,
        chroms,
        int(k),
        cache_dir=cache_dir,
    )


def _sample_bias_events(
    parts: dict[str, list[np.ndarray]],
    counts: np.ndarray,
    *,
    chrom: str,
    starts: np.ndarray,
    ends: np.ndarray,
    groups: np.ndarray,
    max_bias_sites: int,
    per_chunk_cap: int,
) -> None:
    positions = np.concatenate([starts, ends])
    orientations = np.concatenate(
        [
            np.zeros(len(starts), dtype=np.int8),
            np.ones(len(ends), dtype=np.int8),
        ]
    )
    event_groups = np.concatenate([groups, groups])
    for group_index in np.unique(event_groups):
        remaining = int(max_bias_sites - counts[group_index])
        if remaining <= 0:
            continue
        mask = event_groups == group_index
        group_positions = positions[mask]
        if len(group_positions) == 0:
            continue
        take = min(len(group_positions), remaining, per_chunk_cap)
        if take < len(group_positions):
            selected = np.linspace(
                0, len(group_positions) - 1, take
            ).round().astype(int)
        else:
            selected = np.arange(len(group_positions), dtype=int)
        parts["chrom"].append(np.full(take, chrom, dtype=object))
        parts["position"].append(group_positions[selected].astype(np.int64))
        parts["orientation"].append(orientations[mask][selected].astype(np.int8))
        parts["group"].append(np.full(take, group_index, dtype=np.int64))
        counts[group_index] += take


def _canonical_norm_method(method: str | None) -> str:
    if method is None:
        return "None"
    lookup = {
        "none": "None",
        "subtract": "Subtract",
        "divide": "Divide",
    }
    canonical = lookup.get(str(method).lower())
    if canonical is None:
        raise ValueError(
            "Footprint normalization method must be 'None', 'Subtract', or 'Divide'"
        )
    return canonical


plotFootprints = plot_footprints
addFootprints = add_footprints
getFootprints = get_footprints


__all__ = [
    "PositionWeightMatrix",
    "addFootprints",
    "add_footprints",
    "add_motif_annotations",
    "build_motif_match_matrix",
    "compute_group_motif_accessibility",
    "extract_peak_sequences",
    "getFootprints",
    "get_footprints",
    "get_jaspar_motifs",
    "normalize_footprints",
    "plotFootprints",
    "plot_footprints",
]
