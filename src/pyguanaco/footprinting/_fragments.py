"""Chunked 10x fragments and sequence-bias helpers for footprinting."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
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
from ._tabix import (
    FragmentIndex,
    _is_bgzf,
    _iter_bgzf_file_byte_chunks,
    ensure_fragment_index,
    merge_fragment_regions,
    open_fragment_index,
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
    if _is_bgzf(fragment_path):
        target_bytes = min(
            32_000_000,
            max(1_000_000, int(chunk_size) * 80),
        )
        for payload in _iter_bgzf_file_byte_chunks(
            fragment_path,
            target_bytes=target_bytes,
        ):
            try:
                chunk = pd.read_csv(
                    io.BytesIO(payload),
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
                    engine="c",
                )
            except (pd.errors.ParserError, ValueError) as error:
                raise ValidationError(
                    "Fragments file has malformed rows or fewer than five columns"
                ) from error
            if chunk.empty:
                continue
            if chunk.isna().any().any():
                raise ValidationError(
                    "Fragments file has malformed rows or fewer than five columns"
                )
            valid = (
                (chunk["end"] > chunk["start"])
                & (chunk["start"] >= 0)
                & (chunk["count"] > 0)
            )
            if barcodes is not None:
                valid &= chunk["barcode"].isin(barcodes)
            if chroms is not None:
                valid &= chunk["chrom"].isin(chroms)
            if valid.any():
                filtered = chunk.loc[valid].reset_index(drop=True)
                for start in range(0, len(filtered), int(chunk_size)):
                    yield filtered.iloc[
                        start : start + int(chunk_size)
                    ].reset_index(drop=True)
        return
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


def iter_fragment_regions(
    path: str | Path,
    regions: Sequence[tuple[str, int, int]],
    *,
    barcodes: set[str] | None = None,
    chunk_size: int = 250_000,
    build_if_missing: bool = False,
    index: FragmentIndex | None = None,
    threads: int = 1,
) -> Iterator[pd.DataFrame]:
    """Yield fragments overlapping regions, using Tabix when available."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    normalized = merge_fragment_regions(regions)
    if not normalized:
        return
    fragment_path = Path(path)
    if index is None:
        index = open_fragment_index(
            fragment_path,
            build_if_missing=build_if_missing,
        )
    if index is not None:
        yield from index.fetch(
            normalized,
            barcodes=barcodes,
            chunk_size=int(chunk_size),
            threads=max(1, int(threads)),
        )
        return

    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end in normalized:
        by_chrom.setdefault(chrom, []).append((start, end))
    for chunk in iter_fragment_chunks(
        fragment_path,
        barcodes=barcodes,
        chroms=set(by_chrom),
        chunk_size=int(chunk_size),
    ):
        keep = np.zeros(len(chunk), dtype=bool)
        chrom_values = chunk["chrom"].astype(str).to_numpy()
        starts = chunk["start"].to_numpy(dtype=np.int64)
        ends = chunk["end"].to_numpy(dtype=np.int64)
        for chrom, intervals in by_chrom.items():
            chrom_mask = chrom_values == chrom
            if not chrom_mask.any():
                continue
            for start, end in intervals:
                keep |= chrom_mask & (ends > int(start)) & (starts < int(end))
        if keep.any():
            yield chunk.loc[keep].reset_index(drop=True)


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
    chunk_size: int = 4_000_000,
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
    kernel = 4 ** np.arange(int(k), dtype=np.int64)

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
            codes = encode_dna(sequence)
            if len(codes) < int(k):
                continue
            filled = np.where(codes >= 0, codes, 0).astype(np.int16)
            encoded_kmers = np.convolve(filled, kernel, mode="valid")
            usable = min(allowed, len(encoded_kmers))
            if usable <= 0:
                continue
            selected_kmers = encoded_kmers[:usable]
            if np.any(codes < 0):
                invalid = (codes < 0).astype(np.int32)
                prefix = np.concatenate(
                    ([0], np.cumsum(invalid, dtype=np.int32))
                )
                window_valid = (
                    prefix[int(k) : int(k) + usable]
                    - prefix[:usable]
                ) == 0
                selected = selected_kmers[window_valid]
            else:
                selected = selected_kmers
            if selected.size:
                counts += np.bincount(selected, minlength=n_kmers)[:n_kmers]
    return counts


def genome_kmer_counts_cached(
    path: str | Path,
    chroms: Iterable[str],
    k: int,
    *,
    chunk_size: int = 1_000_000,
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    """Count genome k-mers with a per-chromosome persistent NPZ cache."""
    fasta_path = Path(path).expanduser().resolve()
    if not fasta_path.exists():
        raise FileNotFoundError(f"Fasta file not found: {fasta_path}")
    if k < 1:
        raise ValueError("k must be positive")
    chromosome_list = sorted({str(chrom) for chrom in chroms})
    stat = fasta_path.stat()
    cache_root = _resolve_cache_dir(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    n_kmers = 4 ** int(k)
    total = np.zeros(n_kmers, dtype=np.int64)
    for chrom in chromosome_list:
        key_payload = (
            f"{fasta_path}|{stat.st_size}|{stat.st_mtime_ns}|"
            f"{chrom}|{int(k)}"
        ).encode()
        digest = hashlib.sha256(key_payload).hexdigest()[:20]
        cache_path = cache_root / f"genome_kmers_k{k}_{digest}.npz"
        counts: np.ndarray | None = None
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    candidate = np.asarray(data["counts"], dtype=np.int64)
                if candidate.shape == (n_kmers,):
                    counts = candidate
            except (KeyError, OSError, ValueError):
                counts = None
        if counts is None:
            counts = genome_kmer_counts(
                fasta_path,
                [chrom],
                int(k),
                chunk_size=int(chunk_size),
            )
            temporary = cache_path.with_name(
                f".{cache_path.stem}.{os.getpid()}.tmp.npz"
            )
            np.savez_compressed(temporary, counts=counts)
            temporary.replace(cache_path)
        total += counts
    return total


def _resolve_cache_dir(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    configured = os.environ.get("PYGUANACO_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    preferred = Path.home() / ".cache" / "pyguanaco"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "pyguanaco-cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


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
        if (
            chrom_length is None
            or starts[index] < 0
            or ends[index] > chrom_length
        ):
            valid[index] = False
    if not valid.any():
        return counts

    selected_chroms = chrom_array[valid].tolist()
    selected_starts = starts[valid].tolist()
    selected_ends = ends[valid].tolist()
    sequences = _read_fasta_sequences_batched(
        fasta_path,
        selected_chroms,
        selected_starts,
        selected_ends,
    )
    selected_orientations = np.asarray(orientations, dtype=np.int8)[valid]
    selected_groups = np.asarray(group_indices, dtype=np.int64)[valid]
    if not sequences:
        return counts
    payload = b"".join(sequence.encode("ascii", errors="ignore") for sequence in sequences)
    encoded = _BASE_CODES[
        np.frombuffer(payload, dtype=np.uint8).reshape(-1, int(k))
    ]
    valid_codes = np.all(encoded >= 0, axis=1)
    kmer_codes = np.zeros(len(sequences), dtype=np.int64)
    for offset in range(int(k)):
        kmer_codes = kmer_codes * 4 + np.where(
            encoded[:, offset] >= 0,
            encoded[:, offset],
            0,
        )
    reverse_mask = (selected_orientations == 1) & valid_codes
    if reverse_mask.any():
        kmer_codes[reverse_mask] = reverse_complement_codes(
            kmer_codes[reverse_mask],
            int(k),
        )
    n_kmers = 4 ** int(k)
    for group_index in range(int(n_groups)):
        group_mask = valid_codes & (selected_groups == group_index)
        if group_mask.any():
            counts[group_index] = np.bincount(
                kmer_codes[group_mask],
                minlength=n_kmers,
            ).astype(np.float64)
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

    sequences = _read_fasta_sequences_batched(
        fasta_path, valid_chroms, valid_starts, valid_ends
    )
    if not sequences:
        return table

    window_length = 2 * int(flank) + int(k)
    encoded_sequences = _BASE_CODES[
        np.frombuffer(
            b"".join(
                sequence.encode("ascii", errors="ignore")
                for sequence in sequences
            ),
            dtype=np.uint8,
        ).reshape(-1, window_length)
    ]
    x_array = np.asarray(x_grid, dtype=np.int64)
    minus_flags = np.asarray(valid_strands, dtype=object) == "-"
    n_kmers = 4 ** int(k)
    batch_size = 2048
    for start in range(0, len(sequences), batch_size):
        stop = min(start + batch_size, len(sequences))
        codes = encoded_sequences[start:stop]
        batch_minus = minus_flags[start:stop]
        starts_matrix = np.where(
            batch_minus[:, np.newaxis],
            int(flank) - x_array[np.newaxis, :],
            int(flank) + x_array[np.newaxis, :],
        )
        kmer_codes = np.zeros(starts_matrix.shape, dtype=np.int64)
        valid = np.ones(starts_matrix.shape, dtype=bool)
        row_indices = np.arange(stop - start, dtype=np.int64)[:, np.newaxis]
        for offset in range(int(k)):
            positions = starts_matrix + offset
            in_bounds = (positions >= 0) & (positions < window_length)
            clipped = np.clip(positions, 0, window_length - 1)
            values = np.full(positions.shape, -1, dtype=np.int16)
            np.copyto(
                values,
                codes[row_indices, clipped],
                where=in_bounds,
            )
            valid &= values >= 0
            kmer_codes = kmer_codes * 4 + np.where(values >= 0, values, 0)
        if not valid.any():
            continue
        valid_forward = kmer_codes[valid]
        valid_reverse = reverse_complement_codes(valid_forward, int(k))
        valid_rows = np.broadcast_to(
            np.arange(n_positions, dtype=np.int64)[np.newaxis, :],
            kmer_codes.shape,
        )[valid]
        row_offsets = valid_rows * n_kmers
        forward_counts = np.bincount(
            row_offsets + valid_forward,
            minlength=n_positions * n_kmers,
        ).reshape(n_positions, n_kmers)
        reverse_counts = np.bincount(
            row_offsets + valid_reverse,
            minlength=n_positions * n_kmers,
        ).reshape(n_positions, n_kmers)
        table += 0.5 * (forward_counts + reverse_counts).astype(np.float64)
    return table


def _read_fasta_sequences_batched(
    fasta_path: str | Path,
    chroms: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
    *,
    max_gap: int = 16_384,
    max_cluster_span: int = 512_000,
) -> list[str]:
    """Read nearby FASTA intervals in clusters to avoid one seek per site."""
    path = Path(fasta_path)
    fai_path = Path(f"{path}.fai")
    if not fai_path.exists():
        return read_fasta_sequences(path, chroms, starts, ends)
    index = _read_fai(fai_path)
    grouped: dict[str, list[int]] = {}
    for position, chrom in enumerate(chroms):
        grouped.setdefault(str(chrom), []).append(position)

    results = [""] * len(chroms)
    cluster_chroms: list[str] = []
    cluster_starts: list[int] = []
    cluster_ends: list[int] = []
    assignments: list[list[tuple[int, int, int]]] = []
    for chrom, positions in grouped.items():
        entry = index.get(chrom)
        if entry is None:
            raise ValidationError(
                f"Chromosome {chrom!r} not found in FASTA index"
            )
        ordered = sorted(positions, key=lambda position: int(starts[position]))
        current_start: int | None = None
        current_end: int | None = None
        current_items: list[tuple[int, int, int]] = []
        for position in ordered:
            start = int(starts[position])
            end = int(ends[position])
            if start < 0 or end > entry.length or end <= start:
                raise ValidationError(
                    f"Interval {chrom}:{start}-{end} is outside FASTA bounds "
                    f"(length={entry.length})"
                )
            if (
                current_start is not None
                and current_end is not None
                and start - current_end <= int(max_gap)
                and max(current_end, end) - current_start
                <= int(max_cluster_span)
            ):
                current_end = max(current_end, end)
                current_items.append(
                    (position, start - current_start, end - current_start)
                )
                continue
            if current_start is not None and current_items:
                cluster_chroms.append(chrom)
                cluster_starts.append(current_start)
                cluster_ends.append(int(current_end))
                assignments.append(current_items)
            current_start = start
            current_end = end
            current_items = [(position, 0, end - start)]
        if current_start is not None and current_items:
            cluster_chroms.append(chrom)
            cluster_starts.append(current_start)
            cluster_ends.append(int(current_end))
            assignments.append(current_items)

    cluster_sequences = _read_indexed_intervals(
        path,
        index,
        cluster_chroms,
        cluster_starts,
        cluster_ends,
    )
    for sequence, items in zip(cluster_sequences, assignments):
        upper = sequence.upper()
        for position, relative_start, relative_end in items:
            results[position] = upper[relative_start:relative_end]
    return results


__all__ = [
    "encode_dna",
    "encode_kmers",
    "ensure_fragment_index",
    "fasta_chrom_lengths",
    "genome_kmer_counts",
    "genome_kmer_counts_cached",
    "insertion_kmer_counts",
    "iter_fragment_chunks",
    "iter_fragment_regions",
    "merge_fragment_regions",
    "motif_position_kmer_table",
    "open_fragment_index",
    "reverse_complement_codes",
]
