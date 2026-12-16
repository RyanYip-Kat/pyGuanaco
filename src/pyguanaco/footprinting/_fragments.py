"""Chunked 10x fragments and sequence-bias helpers for footprinting."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ._core import (
    ValidationError,
    _read_fai,
    _read_indexed_intervals,
    _read_small_fasta,
    read_fasta_sequences,
)

_FRAGMENT_COLUMNS = ["chrom", "start", "end", "barcode", "count"]
_BASE_CODES = np.full(256, -1, dtype=np.int8)
for _byte, _code in (
    (ord("A"), 0),
    (ord("C"), 1),
    (ord("G"), 2),
    (ord("T"), 3),
    (ord("a"), 0),
    (ord("c"), 1),
    (ord("g"), 2),
    (ord("t"), 3),
):
    _BASE_CODES[_byte] = _code


def iter_fragment_chunks(
    path: str | Path,
    *,
    barcodes: set[str] | None = None,
    chroms: set[str] | None = None,
    chunk_size: int = 250_000,
) -> Iterator[pd.DataFrame]:
    """Yield filtered 10x fragments without loading the complete file."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    fragment_path = Path(path)
    if not fragment_path.exists():
        raise FileNotFoundError(f"Fragments file not found: {fragment_path}")
    try:
        reader = pd.read_csv(
            fragment_path,
            sep="\t",
            header=None,
            names=_FRAGMENT_COLUMNS,
            usecols=[0, 1, 2, 3, 4],
            dtype={
                "chrom": str,
                "barcode": str,
                "start": np.int64,
                "end": np.int64,
                "count": np.int64,
            },
            chunksize=int(chunk_size),
            compression="infer",
        )
        for chunk in reader:
            if chunk.isna().any().any():
                raise ValidationError(
                    f"Fragments file has malformed rows or fewer than five columns: {fragment_path}"
                )
            valid = (chunk["end"] > chunk["start"]) & (chunk["start"] >= 0) & (
                chunk["count"] > 0
            )
            if barcodes is not None:
                valid &= chunk["barcode"].isin(barcodes)
            if chroms is not None:
                valid &= chunk["chrom"].isin(chroms)
            if valid.any():
                yield chunk.loc[valid].reset_index(drop=True)
    except pd.errors.EmptyDataError:
        return


def encode_dna(sequence: str) -> np.ndarray:
    """Encode A/C/G/T as 0..3 and every other symbol as -1."""
    raw = np.frombuffer(sequence.encode("ascii", errors="ignore"), dtype=np.uint8)
    return _BASE_CODES[raw]


def encode_kmers(codes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return base-4 k-mer indices and validity mask for encoded DNA."""
    if k < 1:
        raise ValueError("k must be positive")
    codes = np.asarray(codes, dtype=np.int8)
    n_positions = len(codes) - k + 1
    if n_positions <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    indices = np.zeros(n_positions, dtype=np.int64)
    valid = np.ones(n_positions, dtype=bool)
    for offset in range(k):
        segment = codes[offset : offset + n_positions]
        valid &= segment >= 0
        indices = indices * 4 + np.where(segment >= 0, segment, 0)
    return indices, valid


def reverse_complement_codes(indices: np.ndarray, k: int) -> np.ndarray:
    """Reverse-complement base-4 k-mer indices."""
    values = np.asarray(indices, dtype=np.int64).copy()
    result = np.zeros_like(values)
    remaining = values.copy()
    for _ in range(k):
        result = result * 4 + (3 - (remaining % 4))
        remaining //= 4
    return result


def fasta_chrom_lengths(path: str | Path) -> dict[str, int]:
    """Read chromosome lengths from a FASTA index or a small unindexed FASTA."""
    fasta_path = Path(path)
    fai_path = Path(f"{fasta_path}.fai")
    if fai_path.exists():
        return {name: entry.length for name, entry in _read_fai(fai_path).items()}
    if fasta_path.stat().st_size > 50 * 1024 * 1024:
        raise FileNotFoundError(f"Large FASTA requires a .fai index: {fai_path}")
    small = _read_small_fasta(fasta_path)
    return {name: len(sequence) for name, sequence in small.items()}


def genome_kmer_counts(
    path: str | Path,
    chroms: Iterable[str],
    k: int,
    *,
    chunk_size: int = 1_000_000,
) -> np.ndarray:
    """Count reference k-mers in memory-bounded chromosome chunks."""
    fasta_path = Path(path)
    fai_path = Path(f"{fasta_path}.fai")
    use_index = fai_path.exists()
    fai_index = _read_fai(fai_path) if use_index else None
    lengths = fasta_chrom_lengths(fasta_path)
    small_sequences = None if use_index else _read_small_fasta(fasta_path)
    n_kmers = 4**k
    counts = np.zeros(n_kmers, dtype=np.int64)

    for chrom in chroms:
        if chrom not in lengths:
            continue
        chrom_length = lengths[chrom]
        for start in range(0, chrom_length, chunk_size):
            allowed = min(chunk_size, chrom_length - start)
            end = min(start + allowed + k - 1, chrom_length)
            if use_index:
                assert fai_index is not None
                sequence = _read_indexed_intervals(
                    fasta_path, fai_index, [chrom], [start], [end]
                )[0]
            else:
                assert small_sequences is not None
                sequence = small_sequences[chrom][start:end]
            indices, valid = encode_kmers(encode_dna(sequence), k)
            usable = min(allowed, len(indices))
            if usable <= 0:
                continue
            selected = indices[:usable][valid[:usable]]
            if selected.size:
                counts += np.bincount(selected, minlength=n_kmers)[:n_kmers]
    return counts


def insertion_kmer_counts(
    path: str | Path,
    chroms: Sequence[str],
    positions: Sequence[int],
    orientations: Sequence[int],
    group_indices: Sequence[int],
    *,
    n_groups: int,
    k: int,
) -> np.ndarray:
    """Count oriented k-mers at Tn5 insertion sites by cell group."""
    fasta_path = Path(path)
    counts = np.zeros((n_groups, 4**k), dtype=np.float64)
    if len(positions) == 0:
        return counts

    lengths = fasta_chrom_lengths(fasta_path)
    positions_array = np.asarray(positions, dtype=np.int64)
    starts = positions_array - k // 2
    ends = starts + k
    chrom_array = np.asarray(chroms, dtype=object)
    valid = np.ones(len(positions_array), dtype=bool)
    for index, chrom in enumerate(chrom_array):
        chrom_length = lengths.get(str(chrom))
        if chrom_length is None:
            valid[index] = False
        elif starts[index] < 0 or ends[index] > chrom_length:
            valid[index] = False
    if not valid.any():
        return counts

    selected_chroms = chrom_array[valid].tolist()
    selected_starts = starts[valid].tolist()
    selected_ends = ends[valid].tolist()
    sequences = read_fasta_sequences(
        fasta_path, selected_chroms, selected_starts, selected_ends
    )
    selected_orientations = np.asarray(orientations, dtype=np.int8)[valid]
    selected_groups = np.asarray(group_indices, dtype=np.int64)[valid]
    for sequence, orientation, group_index in zip(
        sequences, selected_orientations, selected_groups
    ):
        encoded = encode_dna(sequence)
        if len(encoded) != k or np.any(encoded < 0):
            continue
        code = 0
        for base in encoded:
            code = code * 4 + int(base)
        if orientation == 1:
            code = int(reverse_complement_codes(np.asarray([code]), k)[0])
        counts[int(group_index), code] += 1.0
    return counts


def motif_position_kmer_table(
    path: str | Path,
    sites: Sequence[tuple[str, int, str]],
    x_grid: np.ndarray,
    *,
    flank: int,
    k: int,
) -> np.ndarray:
    """Return k-mer frequencies around strand-oriented motif positions.

    Each valid genomic position contributes one forward and one reverse-
    complementary context with weight 0.5. This represents both orientations
    in which a Tn5 fragment end can appear at that genomic cut site.
    """
    n_positions = len(x_grid)
    table = np.zeros((n_positions, 4**k), dtype=np.float64)
    if not sites:
        return table
    fasta_path = Path(path)
    lengths = fasta_chrom_lengths(fasta_path)
    window_length = 2 * flank + k

    valid_chroms: list[str] = []
    valid_starts: list[int] = []
    valid_ends: list[int] = []
    valid_strands: list[str] = []
    for chrom, center, strand in sites:
        chrom_length = lengths.get(str(chrom))
        if chrom_length is None:
            continue
        window_start = int(center) - flank - k // 2
        window_end = window_start + window_length
        if window_start < 0 or window_end > chrom_length:
            continue
        valid_chroms.append(str(chrom))
        valid_starts.append(window_start)
        valid_ends.append(window_end)
        valid_strands.append(str(strand))
    if not valid_chroms:
        return table

    sequences = read_fasta_sequences(
        fasta_path, valid_chroms, valid_starts, valid_ends
    )
    x_array = np.asarray(x_grid, dtype=np.int64)
    rows = np.arange(n_positions, dtype=np.int64)
    for sequence, strand in zip(sequences, valid_strands):
        encoded = encode_dna(sequence)
        direction = -1 if strand == "-" else 1
        offsets = flank + direction * x_array
        kmer_codes = np.zeros(n_positions, dtype=np.int64)
        valid = np.ones(n_positions, dtype=bool)
        for offset in range(k):
            positions = offsets + offset
            in_bounds = (positions >= 0) & (positions < len(encoded))
            values = np.where(
                in_bounds,
                encoded[np.clip(positions, 0, len(encoded) - 1)],
                -1,
            )
            valid &= values >= 0
            kmer_codes = kmer_codes * 4 + np.where(values >= 0, values, 0)
        if not valid.any():
            continue
        valid_rows = rows[valid]
        forward = kmer_codes[valid]
        reverse = reverse_complement_codes(forward, k)
        np.add.at(table, (valid_rows, forward), 0.5)
        np.add.at(table, (valid_rows, reverse), 0.5)
    return table


__all__ = [
    "encode_dna",
    "encode_kmers",
    "fasta_chrom_lengths",
    "genome_kmer_counts",
    "insertion_kmer_counts",
    "iter_fragment_chunks",
    "motif_position_kmer_table",
    "reverse_complement_codes",
]
