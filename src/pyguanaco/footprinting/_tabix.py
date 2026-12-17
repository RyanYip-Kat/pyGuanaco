"""Pure-Python BGZF/Tabix region reader for 10x fragments."""

from __future__ import annotations

import gzip
import io
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import zlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ._core import ValidationError

_FRAGMENT_COLUMNS = ["chrom", "start", "end", "barcode", "count"]


@dataclass(frozen=True)
class _TabixHeader:
    n_ref: int
    format: int
    col_seq: int
    col_beg: int
    col_end: int
    meta: int
    skip: int


@dataclass(frozen=True)
class _TabixReference:
    bins: dict[int, tuple[tuple[int, int], ...]]
    linear: tuple[int, ...]


@dataclass(frozen=True)
class _TabixIndexData:
    header: _TabixHeader
    names: tuple[str, ...]
    references: dict[str, _TabixReference]


@dataclass(frozen=True)
class FragmentIndex:
    """Read-only Tabix index paired with a BGZF fragments file."""

    fragments_path: Path
    index_path: Path
    data: _TabixIndexData

    @property
    def contigs(self) -> tuple[str, ...]:
        return self.data.names

    def fetch(
        self,
        regions: Sequence[tuple[str, int, int]],
        *,
        barcodes: set[str] | None = None,
        chunk_size: int = 250_000,
        threads: int = 1,
    ) -> Iterator[pd.DataFrame]:
        """Yield filtered fragment rows overlapping the requested regions."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        merged_regions = merge_fragment_regions(regions)
        if not merged_regions:
            return
        barcode_filter = (
            [str(value) for value in barcodes]
            if barcodes is not None
            else None
        )
        if (
            len(merged_regions) >= 64
            and _is_bgzf(self.index_path)
            and shutil.which("tabix") is not None
        ):
            if int(threads) > 1:
                yield from self._fetch_parallel_tabix_cli(
                    merged_regions,
                    barcode_filter=barcode_filter,
                    chunk_size=int(chunk_size),
                    threads=int(threads),
                )
                return
            yield from self._fetch_with_tabix_cli(
                merged_regions,
                barcode_filter=barcode_filter,
                chunk_size=int(chunk_size),
            )
            return

        by_chrom: dict[str, list[tuple[int, int]]] = {}
        for chrom, start, end in merged_regions:
            by_chrom.setdefault(chrom, []).append((start, end))

        header = self.data.header
        seq_index = header.col_seq - 1
        beg_index = header.col_beg - 1
        end_index = header.col_end - 1
        required_columns = max(seq_index, beg_index, end_index, 3, 4) + 1

        with self.fragments_path.open("rb") as handle:
            for chrom, intervals in by_chrom.items():
                reference = self.data.references.get(chrom)
                if reference is None:
                    continue
                chunks: set[tuple[int, int]] = set()
                for start, end in intervals:
                    for bin_id in _reg2bins(max(0, start - 1), end + 1):
                        for chunk_start, chunk_end in reference.bins.get(
                            bin_id, ()
                        ):
                            if chunk_end > chunk_start:
                                chunks.add((chunk_start, chunk_end))
                if not chunks:
                    continue
                merged_chunks = _merge_virtual_chunks(chunks)
                chrom_interval_starts = [start for start, _ in intervals]
                chrom_interval_ends = [end for _, end in intervals]

                interval_starts_array = np.asarray(
                    chrom_interval_starts,
                    dtype=np.int64,
                )
                interval_ends_array = np.asarray(
                    chrom_interval_ends,
                    dtype=np.int64,
                )
                target_bytes = min(
                    32_000_000,
                    max(1_000_000, int(chunk_size) * 80),
                )
                for chunk_start, chunk_end in merged_chunks:
                    for byte_chunk in _iter_bgzf_byte_chunks(
                        handle,
                        chunk_start,
                        chunk_end,
                        target_bytes=target_bytes,
                    ):
                        frame = _parse_fragment_bytes(
                            byte_chunk,
                            required_columns=required_columns,
                            seq_index=seq_index,
                            beg_index=beg_index,
                            end_index=end_index,
                            chrom=chrom,
                            interval_starts=interval_starts_array,
                            interval_ends=interval_ends_array,
                            barcode_filter=barcode_filter,
                        )
                        if frame is None or frame.empty:
                            continue
                        for start in range(0, len(frame), int(chunk_size)):
                            yield frame.iloc[
                                start : start + int(chunk_size)
                            ].reset_index(drop=True)

    def _fetch_with_tabix_cli(
        self,
        merged_regions: Sequence[tuple[str, int, int]],
        *,
        barcode_filter: list[str] | None,
        chunk_size: int,
    ) -> Iterator[pd.DataFrame]:
        tabix = shutil.which("tabix")
        if tabix is None:
            raise ValidationError("tabix executable is unavailable")
        temp_path: Path | None = None
        process: subprocess.Popen[bytes] | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                suffix=".bed",
                prefix="pyguanaco-regions-",
                delete=False,
                encoding="utf-8",
            ) as handle:
                temp_path = Path(handle.name)
                for chrom, start, end in merged_regions:
                    handle.write(
                        f"{chrom}\t{max(0, start - 1)}\t{end + 1}\n"
                    )
            process = subprocess.Popen(
                [
                    tabix,
                    "-R",
                    str(temp_path),
                    str(self.fragments_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            if process.stdout is None:
                raise ValidationError("tabix did not expose an output stream")
            interval_lists: dict[str, list[tuple[int, int]]] = {}
            for chrom, start, end in merged_regions:
                interval_lists.setdefault(chrom, []).append((start, end))
            intervals_by_chrom = {
                chrom: (
                    np.asarray([start for start, _ in intervals], dtype=np.int64),
                    np.asarray([end for _, end in intervals], dtype=np.int64),
                )
                for chrom, intervals in interval_lists.items()
            }

            reader = pd.read_csv(
                process.stdout,
                sep="\t",
                header=None,
                names=_FRAGMENT_COLUMNS,
                usecols=[0, 1, 2, 3, 4],
                dtype={
                    "chrom": str,
                    "start": np.int64,
                    "end": np.int64,
                    "barcode": str,
                    "count": np.int64,
                },
                chunksize=int(chunk_size),
                engine="c",
            )
            for table in reader:
                if table.empty:
                    continue
                if table.isna().any().any():
                    raise ValidationError(
                        "Fragments file has malformed rows or fewer than "
                        "five columns"
                    )
                chrom_values = table["chrom"].astype(str).to_numpy()
                starts = table["start"].to_numpy(dtype=np.int64)
                ends = table["end"].to_numpy(dtype=np.int64)
                counts = table["count"].to_numpy(dtype=np.int64)
                keep = (
                    (starts >= 0)
                    & (ends > starts)
                    & (counts > 0)
                )
                if barcode_filter is not None:
                    keep &= table["barcode"].astype(str).isin(
                        barcode_filter
                    ).to_numpy()
                for chrom, (interval_starts, interval_ends) in (
                    intervals_by_chrom.items()
                ):
                    chrom_mask = keep & (chrom_values == chrom)
                    if not chrom_mask.any():
                        continue
                    subset_indices = np.flatnonzero(chrom_mask)
                    positions = (
                        np.searchsorted(
                            interval_starts,
                            ends[subset_indices] - 1,
                            side="right",
                        )
                        - 1
                    )
                    valid = positions >= 0
                    overlaps = np.zeros(len(subset_indices), dtype=bool)
                    overlaps[valid] = (
                        interval_ends[positions[valid]]
                        > starts[subset_indices[valid]]
                    )
                    keep[subset_indices[~overlaps]] = False
                if keep.any():
                    yield table.loc[keep].reset_index(drop=True)
            return_code = process.wait()
            if return_code != 0:
                raise ValidationError(
                    f"tabix region query failed with exit code {return_code}"
                )
        finally:
            if process is not None and process.stdout is not None:
                process.stdout.close()
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _fetch_parallel_tabix_cli(
        self,
        merged_regions: Sequence[tuple[str, int, int]],
        *,
        barcode_filter: list[str] | None,
        chunk_size: int,
        threads: int,
    ) -> Iterator[pd.DataFrame]:
        worker_count = max(1, min(int(threads), len(merged_regions)))
        groups = [
            list(merged_regions[start:stop])
            for start, stop in zip(
                np.linspace(
                    0,
                    len(merged_regions),
                    num=worker_count + 1,
                    dtype=np.int64,
                )[:-1],
                np.linspace(
                    0,
                    len(merged_regions),
                    num=worker_count + 1,
                    dtype=np.int64,
                )[1:],
            )
            if stop > start
        ]
        output_queue: queue.Queue[tuple[str, object]] = queue.Queue(
            maxsize=max(4, worker_count * 2)
        )
        stop_event = threading.Event()

        def put_item(item: tuple[str, object]) -> bool:
            while not stop_event.is_set():
                try:
                    output_queue.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def worker(regions: list[tuple[str, int, int]]) -> None:
            stream = self._fetch_with_tabix_cli(
                regions,
                barcode_filter=barcode_filter,
                chunk_size=chunk_size,
            )
            try:
                for frame in stream:
                    if not put_item(("data", frame)):
                        break
            except (
                OSError,
                ValueError,
                ValidationError,
                subprocess.SubprocessError,
                pd.errors.ParserError,
            ) as error:
                put_item(("error", error))
            finally:
                try:
                    stream.close()
                finally:
                    put_item(("done", None))

        executor = ThreadPoolExecutor(max_workers=worker_count)
        futures = [executor.submit(worker, group) for group in groups]
        remaining = len(futures)
        errors: list[BaseException] = []
        try:
            while remaining > 0:
                kind, payload = output_queue.get()
                if kind == "data":
                    yield payload  # type: ignore[misc]
                elif kind == "error":
                    errors.append(payload)  # type: ignore[arg-type]
                else:
                    remaining -= 1
        finally:
            stop_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
        if errors:
            raise errors[0]


def merge_fragment_regions(
    regions: Sequence[tuple[str, int, int]],
) -> list[tuple[str, int, int]]:
    """Merge overlapping or adjacent intervals while preserving chrom order."""
    grouped: dict[str, list[tuple[int, int]]] = {}
    for region in regions:
        if len(region) != 3:
            raise ValueError("Each fragment region must be (chrom, start, end)")
        chrom, start, end = region
        chrom_text = str(chrom)
        start_int = max(0, int(start))
        end_int = int(end)
        if end_int <= start_int:
            raise ValueError(
                f"Fragment region must satisfy start < end, got "
                f"{chrom_text}:{start_int}-{end_int}"
            )
        grouped.setdefault(chrom_text, []).append((start_int, end_int))

    merged: list[tuple[str, int, int]] = []
    for chrom, intervals in grouped.items():
        ordered = sorted(intervals)
        current_start, current_end = ordered[0]
        for start, end in ordered[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                merged.append((chrom, current_start, current_end))
                current_start, current_end = start, end
        merged.append((chrom, current_start, current_end))
    return merged


def ensure_fragment_index(
    fragments_path: str | Path,
    *,
    rebuild: bool = False,
) -> Path | None:
    """Return a Tabix index, creating it once when a BGZF file is indexed-able."""
    path = Path(fragments_path)
    if not path.exists():
        raise FileNotFoundError(f"Fragments file not found: {path}")
    index_path = Path(f"{path}.tbi")
    if index_path.exists() and not rebuild:
        return index_path
    if not _is_bgzf(path):
        return None

    tabix = shutil.which("tabix")
    if tabix is not None:
        command = [tabix, "-p", "bed"]
        if rebuild:
            command.append("-f")
        command.append(str(path))
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0 and index_path.exists():
            return index_path

    try:
        import pysam
    except ImportError:
        return None
    try:
        pysam.tabix_index(
            str(path),
            preset="bed",
            force=True,
            keep_original=True,
        )
    except Exception:  # noqa: BLE001 - optional pysam backend
        return None
    return index_path if index_path.exists() else None


def _iter_bgzf_file_byte_chunks(
    path: str | Path,
    *,
    target_bytes: int = 16_000_000,
) -> Iterator[bytes]:
    """Yield complete-line byte blocks from a sequential BGZF file."""
    fragment_path = Path(path)
    file_size = fragment_path.stat().st_size
    with fragment_path.open("rb") as handle:
        offset = 0
        pending = b""
        buffer = bytearray()
        while offset < file_size:
            payload, block_size = _read_bgzf_block(handle, offset)
            offset += block_size
            if not payload:
                continue
            combined = pending + payload
            last_newline = combined.rfind(b"\n")
            if last_newline >= 0:
                buffer.extend(combined[: last_newline + 1])
                pending = combined[last_newline + 1 :]
                if len(buffer) >= int(target_bytes):
                    yield bytes(buffer)
                    buffer.clear()
            else:
                pending = combined
        if pending:
            buffer.extend(pending)
            buffer.extend(b"\n")
        if buffer:
            yield bytes(buffer)


def open_fragment_index(
    fragments_path: str | Path,
    *,
    build_if_missing: bool = False,
    rebuild: bool = False,
) -> FragmentIndex | None:
    """Open an existing Tabix index, optionally building it once first."""
    path = Path(fragments_path)
    index_path = Path(f"{path}.tbi")
    if not index_path.exists() and build_if_missing:
        index_path = ensure_fragment_index(path, rebuild=rebuild) or index_path
    if not index_path.exists():
        return None
    try:
        stat = index_path.stat()
        data = _load_tabix_index(
            str(index_path.resolve()),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        )
    except (OSError, ValueError, ValidationError):
        return None
    return FragmentIndex(
        fragments_path=path,
        index_path=index_path,
        data=data,
    )


@lru_cache(maxsize=16)
def _load_tabix_index(
    index_path: str,
    size_bytes: int,
    mtime_ns: int,
) -> _TabixIndexData:
    del size_bytes, mtime_ns
    with gzip.open(index_path, "rb") as handle:
        raw = handle.read()
    if raw[:4] != b"TBI\x01":
        raise ValidationError("Only TBI version 1 indexes are supported")
    if len(raw) < 36:
        raise ValidationError("Tabix index header is truncated")
    (
        n_ref,
        format_code,
        col_seq,
        col_beg,
        col_end,
        meta,
        skip,
        names_length,
    ) = struct.unpack_from("<8i", raw, 4)
    if n_ref < 0 or names_length < 0 or 36 + names_length > len(raw):
        raise ValidationError("Tabix index header is invalid")

    names_raw = raw[36 : 36 + names_length]
    names = tuple(
        value.decode("utf-8")
        for value in names_raw.rstrip(b"\x00").split(b"\x00")
        if value
    )
    if len(names) != n_ref:
        names = tuple(list(names)[:n_ref] + [f"ref_{index}" for index in range(len(names), n_ref)])
    position = 36 + names_length
    references: dict[str, _TabixReference] = {}
    for name in names:
        if position + 4 > len(raw):
            raise ValidationError("Tabix index reference table is truncated")
        n_bin = struct.unpack_from("<i", raw, position)[0]
        position += 4
        if n_bin < 0:
            raise ValidationError("Tabix index contains a negative bin count")
        bins: dict[int, tuple[tuple[int, int], ...]] = {}
        for _ in range(n_bin):
            if position + 8 > len(raw):
                raise ValidationError("Tabix index bin header is truncated")
            bin_id, n_chunk = struct.unpack_from("<Ii", raw, position)
            position += 8
            if n_chunk < 0 or position + 16 * n_chunk > len(raw):
                raise ValidationError("Tabix index chunk table is truncated")
            chunks = tuple(
                struct.unpack_from("<QQ", raw, position + 16 * index)
                for index in range(n_chunk)
            )
            position += 16 * n_chunk
            bins[int(bin_id)] = tuple(
                (int(start), int(end)) for start, end in chunks
            )
        if position + 4 > len(raw):
            raise ValidationError("Tabix index linear index is truncated")
        n_intv = struct.unpack_from("<i", raw, position)[0]
        position += 4
        if n_intv < 0 or position + 8 * n_intv > len(raw):
            raise ValidationError("Tabix index linear entries are truncated")
        linear = tuple(
            int(value)
            for value in struct.unpack_from(f"<{n_intv}Q", raw, position)
        )
        position += 8 * n_intv
        references[name] = _TabixReference(bins=bins, linear=linear)

    return _TabixIndexData(
        header=_TabixHeader(
            n_ref=n_ref,
            format=format_code,
            col_seq=col_seq,
            col_beg=col_beg,
            col_end=col_end,
            meta=meta,
            skip=skip,
        ),
        names=names,
        references=references,
    )


def _iter_bgzf_byte_chunks(
    handle: object,
    start_virtual: int,
    end_virtual: int,
    *,
    target_bytes: int = 16_000_000,
) -> Iterator[bytes]:
    if end_virtual <= start_virtual:
        return
    current_offset = start_virtual >> 16
    current_uoffset = start_virtual & 0xFFFF
    pending = b""
    buffer = bytearray()
    while True:
        current_virtual = (current_offset << 16) | current_uoffset
        if current_virtual >= end_virtual:
            break
        payload, block_size = _read_bgzf_block(handle, current_offset)
        end_offset = end_virtual >> 16
        end_uoffset = end_virtual & 0xFFFF
        final_block = end_offset == current_offset
        if final_block:
            segment = payload[current_uoffset:end_uoffset]
        else:
            segment = payload[current_uoffset:]
        combined = pending + segment
        last_newline = combined.rfind(b"\n")
        if last_newline >= 0:
            buffer.extend(combined[: last_newline + 1])
            pending = combined[last_newline + 1 :]
            if len(buffer) >= int(target_bytes):
                yield bytes(buffer)
                buffer.clear()
        else:
            pending = combined
        if final_block:
            if pending:
                buffer.extend(pending)
                buffer.extend(b"\n")
            break
        current_offset += block_size
        current_uoffset = 0
    if buffer:
        yield bytes(buffer)


def _read_bgzf_block(handle: object, compressed_offset: int) -> tuple[bytes, int]:
    handle.seek(compressed_offset)
    header = handle.read(12)
    if len(header) != 12:
        raise ValidationError("Truncated BGZF block header")
    if header[0] != 31 or header[1] != 139 or header[2] != 8:
        raise ValidationError("Fragments file is not BGZF-compressed")
    if not header[3] & 0x04:
        raise ValidationError("BGZF block is missing its extra field")
    xlen = struct.unpack_from("<H", header, 10)[0]
    extra = handle.read(xlen)
    if len(extra) != xlen:
        raise ValidationError("Truncated BGZF extra field")
    block_size: int | None = None
    position = 0
    while position + 4 <= len(extra):
        si1 = extra[position]
        si2 = extra[position + 1]
        subfield_length = struct.unpack_from("<H", extra, position + 2)[0]
        if si1 == 66 and si2 == 67 and subfield_length == 2:
            block_size = struct.unpack_from("<H", extra, position + 4)[0] + 1
            break
        position += 4 + subfield_length
    if block_size is None or block_size < 26:
        raise ValidationError("BGZF BSIZE field is missing")

    handle.seek(compressed_offset)
    block = handle.read(block_size)
    if len(block) != block_size:
        raise ValidationError("Truncated BGZF block")
    try:
        payload = zlib.decompress(block, wbits=31)
    except zlib.error as error:
        raise ValidationError("Invalid BGZF compressed block") from error
    return payload, block_size


def _is_bgzf(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            header = handle.read(18)
    except OSError:
        return False
    if len(header) < 18 or header[:3] != b"\x1f\x8b\x08":
        return False
    if not header[3] & 0x04:
        return False
    xlen = struct.unpack_from("<H", header, 10)[0]
    extra = header[12 : 12 + xlen]
    return b"BC" in extra


def _reg2bins(start: int, end: int) -> list[int]:
    if end <= start:
        return []
    end -= 1
    bins = [0]
    for offset, shift in (
        (1, 26),
        (9, 23),
        (73, 20),
        (585, 17),
        (4681, 14),
    ):
        first = offset + (start >> shift)
        last = offset + (end >> shift)
        if last >= first:
            bins.extend(range(first, last + 1))
    return bins


def _merge_virtual_chunks(
    chunks: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    ordered = sorted(chunks)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _parse_fragment_bytes(
    payload: bytes,
    *,
    required_columns: int,
    seq_index: int,
    beg_index: int,
    end_index: int,
    chrom: str,
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    barcode_filter: list[str] | None,
) -> pd.DataFrame | None:
    if required_columns > 5:
        raise ValidationError(
            "Tabix fragments columns must fall within the first five fields"
        )
    try:
        table = pd.read_csv(
            io.BytesIO(payload),
            sep="\t",
            header=None,
            names=_FRAGMENT_COLUMNS,
            usecols=[0, 1, 2, 3, 4],
            dtype={
                "chrom": str,
                "start": np.int64,
                "end": np.int64,
                "barcode": str,
                "count": np.int64,
            },
            engine="c",
        )
    except (pd.errors.ParserError, ValueError) as error:
        raise ValidationError(
            "Fragments file has malformed rows or fewer than five columns"
        ) from error
    if table.empty:
        return None
    if table.isna().any().any():
        raise ValidationError(
            "Fragments file has malformed rows or fewer than five columns"
        )

    chrom_values = table.iloc[:, seq_index].astype(str).to_numpy()
    starts = table.iloc[:, beg_index].to_numpy(dtype=np.int64)
    ends = table.iloc[:, end_index].to_numpy(dtype=np.int64)
    barcodes = table["barcode"].astype(str)
    counts = table["count"].to_numpy(dtype=np.int64)
    keep = (
        (chrom_values == chrom)
        & (starts >= 0)
        & (ends > starts)
        & (counts > 0)
    )
    if barcode_filter is not None:
        keep &= barcodes.isin(barcode_filter).to_numpy()
    if not keep.any():
        return None

    starts = starts[keep]
    ends = ends[keep]
    barcode_values = barcodes.to_numpy()[keep]
    counts = counts[keep]
    positions = (
        np.searchsorted(interval_starts, ends - 1, side="right") - 1
    )
    valid_interval = positions >= 0
    if not valid_interval.any():
        return None
    overlap = np.zeros(len(starts), dtype=bool)
    overlap[valid_interval] = (
        interval_ends[positions[valid_interval]] > starts[valid_interval]
    )
    if not overlap.any():
        return None

    return pd.DataFrame(
        {
            "chrom": np.full(int(overlap.sum()), chrom, dtype=object),
            "start": starts[overlap],
            "end": ends[overlap],
            "barcode": barcode_values[overlap],
            "count": counts[overlap],
        }
    )


__all__ = [
    "FragmentIndex",
    "ensure_fragment_index",
    "merge_fragment_regions",
    "open_fragment_index",
]
