"""AnnData-native fixed-width tile matrices for scATAC fragments."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from ..footprinting._fragments import (
    fasta_chrom_lengths,
    iter_fragment_chunks,
)
from ..utils.genomic import GenomicRange, overlaps_any, tile_genome


def add_tile_matrix(
    adata: ad.AnnData,
    chrom_lengths: Mapping[str, int] | None = None,
    *,
    fragments_path: str | Path | None = None,
    tile_size: int = 500,
    exclude_chr: Sequence[str] | None = None,
    blacklist: Sequence[GenomicRange] | None = None,
    name: str = "TileMatrix",
    force: bool = False,
    threads: int = 1,
    verbose: bool = True,
) -> ad.AnnData:
    """Build a sparse cells-by-tiles matrix from 10x fragments.

    Both Tn5 cut sites of each fragment (``start`` and ``end - 1``) are
    counted, weighted by the fragment count column when present. The result is
    stored in ``adata.obsm[name]`` with aligned tile names in
    ``adata.uns[f"{name}_names"]``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if name in adata.obsm and not force:
        return adata
    del threads

    resolved_lengths = (
        _resolve_chrom_lengths(adata)
        if chrom_lengths is None
        else {
            str(chrom): int(length)
            for chrom, length in chrom_lengths.items()
            if int(length) > 0
        }
    )
    if not resolved_lengths:
        raise ValueError("chrom_lengths must contain at least one chromosome")
    excluded = (
        {"chrM", "chrY"}
        if exclude_chr is None
        else set(map(str, exclude_chr))
    )
    tiles = tile_genome(
        resolved_lengths,
        tile_size=int(tile_size),
        exclude_chr=sorted(excluded),
    )
    if blacklist:
        tiles = [
            tile
            for tile in tiles
            if not overlaps_any(tile, list(blacklist))
        ]
    if not tiles:
        raise ValueError("No genome tiles remain after filtering")
    resolved_fragments = _resolve_fragments_path(adata, fragments_path)

    tile_names = [
        f"{tile.seqname}:{tile.start}-{tile.end}"
        for tile in tiles
    ]
    n_cells = adata.n_obs
    n_tiles = len(tiles)
    barcode_lookup = _build_barcode_lookup(
        adata.obs_names.astype(str).tolist()
    )
    bin_lookup = _build_bin_tile_lookup(tiles, int(tile_size))

    cell_parts: list[np.ndarray] = []
    tile_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    for chunk in iter_fragment_chunks(
        resolved_fragments,
        barcodes=set(barcode_lookup),
        chroms=set(resolved_lengths),
    ):
        cell_indices = chunk["barcode"].map(barcode_lookup)
        finite_cell_values = cell_indices.to_numpy(dtype=float)
        positions = np.concatenate(
            [
                chunk["start"].to_numpy(dtype=np.int64),
                chunk["end"].to_numpy(dtype=np.int64) - 1,
            ]
        )
        cell_array = np.concatenate(
            [finite_cell_values, finite_cell_values]
        )
        counts = chunk["count"].to_numpy(dtype=np.float64)
        weights = np.concatenate([counts, counts])
        valid_positions = np.isfinite(cell_array)
        positions = positions[valid_positions]
        cell_array = cell_array[valid_positions]
        weights = weights[valid_positions]
        if positions.size == 0:
            continue

        chrom_positions = chunk["chrom"].astype(str).to_numpy()
        chrom_array = np.concatenate([chrom_positions, chrom_positions])
        chrom_array = chrom_array[valid_positions]
        for chrom, chrom_length in resolved_lengths.items():
            chrom_mask = chrom_array == chrom
            if not np.any(chrom_mask):
                continue
            local_positions = positions[chrom_mask]
            in_bounds = (
                (local_positions >= 0)
                & (local_positions < int(chrom_length))
            )
            if not np.any(in_bounds):
                continue
            local_positions = local_positions[in_bounds]
            local_cells = cell_array[chrom_mask][in_bounds]
            local_weights = weights[chrom_mask][in_bounds]
            bins = local_positions // int(tile_size)
            mapping = bin_lookup.get(chrom)
            if mapping is None:
                continue
            valid_bins = bins < mapping.size
            if not np.any(valid_bins):
                continue
            tile_indices = np.full(bins.size, -1, dtype=np.int64)
            tile_indices[valid_bins] = mapping[bins[valid_bins]]
            keep = tile_indices >= 0
            if not np.any(keep):
                continue
            cell_parts.append(local_cells[keep].astype(np.int64))
            tile_parts.append(tile_indices[keep])
            weight_parts.append(local_weights[keep])

    if cell_parts:
        rows = np.concatenate(cell_parts)
        cols = np.concatenate(tile_parts)
        data = np.concatenate(weight_parts)
        matrix = sparse.coo_matrix(
            (data, (rows, cols)),
            shape=(n_cells, n_tiles),
            dtype=np.float64,
        ).tocsr()
        matrix.sum_duplicates()
        matrix.sort_indices()
    else:
        matrix = sparse.csr_matrix((n_cells, n_tiles), dtype=np.float64)

    adata.obsm[name] = matrix
    adata.uns[f"{name}_names"] = np.asarray(tile_names, dtype=str)
    adata.uns[f"{name}_var"] = {
        "chrom": [tile.seqname for tile in tiles],
        "start": np.asarray([tile.start for tile in tiles], dtype=np.int64),
        "end": np.asarray([tile.end for tile in tiles], dtype=np.int64),
    }
    adata.uns[f"{name}_params"] = {
        "tile_size": int(tile_size),
        "n_cells": int(n_cells),
        "n_tiles": int(n_tiles),
        "insertions": "both_fragment_ends",
        "fragments_path": str(resolved_fragments),
        "exclude_chr": sorted(excluded),
        "n_blacklist": int(len(blacklist) if blacklist else 0),
    }
    if verbose:
        print(
            f"Built {name!r} with shape {matrix.shape} and "
            f"{matrix.nnz} non-zero entries"
        )
    return adata


def _resolve_chrom_lengths(adata: ad.AnnData) -> dict[str, int]:
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        for key in ("chrom_lengths", "chrom_sizes"):
            value = genome.get(key)
            if isinstance(value, Mapping):
                return {
                    str(chrom): int(length)
                    for chrom, length in value.items()
                    if int(length) > 0
                }
        fasta = genome.get("fasta")
        if fasta and Path(str(fasta)).expanduser().exists():
            return fasta_chrom_lengths(Path(str(fasta)).expanduser())
    for key in ("chrom_lengths", "chrom_sizes"):
        value = adata.uns.get(key)
        if isinstance(value, Mapping):
            return {
                str(chrom): int(length)
                for chrom, length in value.items()
                if int(length) > 0
            }
    raise ValueError(
        "chrom_lengths were not provided. Pass chrom_lengths=... or store "
        "them in uns['genome']['chrom_sizes'] / uns['chrom_sizes']."
    )


def _resolve_fragments_path(
    adata: ad.AnnData,
    fragments_path: str | Path | None,
) -> Path:
    candidates: list[str | Path] = []
    if fragments_path is not None:
        candidates.append(fragments_path)
    for key in ("fragments_path", "fragments"):
        value = adata.uns.get(key)
        if value:
            candidates.append(value)
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        for key in ("fragments_path", "fragments"):
            value = genome.get(key)
            if value:
                candidates.append(value)
    for candidate in candidates:
        path = Path(str(candidate)).expanduser()
        if path.exists():
            return path
    if candidates:
        raise FileNotFoundError(f"Fragments file not found: {candidates[0]}")
    raise FileNotFoundError(
        "No 10x fragments path found. Pass fragments_path=... or store it in "
        "adata.uns['fragments_path']."
    )


def _build_barcode_lookup(cell_names: list[str]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for index, name in enumerate(cell_names):
        exact = str(name)
        lookup.setdefault(exact, index)
        stripped = re.sub(r"-\d+$", "", exact)
        lookup.setdefault(stripped, index)
        if stripped == exact:
            lookup.setdefault(f"{exact}-1", index)
    return lookup


def _build_bin_tile_lookup(
    tiles: list[GenomicRange],
    tile_size: int,
) -> dict[str, np.ndarray]:
    tile_slots: dict[str, int] = {}
    for tile in tiles:
        max_bin = tile.start // tile_size
        tile_slots[tile.seqname] = max(
            tile_slots.get(tile.seqname, max_bin),
            max_bin,
        )
    lookups = {
        chrom: np.full(max_bin + 1, -1, dtype=np.int64)
        for chrom, max_bin in tile_slots.items()
    }
    for tile_index, tile in enumerate(tiles):
        lookups[tile.seqname][tile.start // tile_size] = tile_index
    return lookups


__all__ = ["add_tile_matrix"]
