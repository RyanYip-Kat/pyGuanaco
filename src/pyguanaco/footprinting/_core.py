"""Internal AnnData-native helpers for motif and regulatory analyses."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


class FootprintingError(Exception):
    """Base exception for motif and footprinting analyses."""


class ValidationError(FootprintingError):
    """Raised when AnnData fields or analysis parameters are invalid."""


class DimensionError(FootprintingError):
    """Raised when matrix and annotation dimensions do not match."""


_LOGGER = logging.getLogger("pyguanaco.footprinting")


def log_message(message: str, *, verbose: bool = True) -> None:
    if verbose:
        _LOGGER.info(message)


class Timer:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self._start


def log_elapsed(message: str, timer: Timer, *, verbose: bool = True) -> None:
    if verbose:
        log_message(f"{message} ({timer.elapsed():.2f}s)", verbose=True)


def require_anndata(adata: Any) -> ad.AnnData:
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    return adata


def coerce_peak_table(
    peaks: Any,
    *,
    index: pd.Index | None = None,
    allow_strings: bool = True,
) -> pd.DataFrame:
    """Normalize peak definitions to a ``chrom/start/end`` DataFrame."""
    if isinstance(peaks, pd.DataFrame):
        frame = peaks.copy()
    elif isinstance(peaks, Mapping):
        frame = pd.DataFrame(peaks)
    else:
        values = list(peaks)
        if allow_strings and values and all(isinstance(item, str) for item in values):
            parsed = [parse_peak_string(item) for item in values]
            frame = pd.DataFrame(parsed, columns=["chrom", "start", "end"])
        elif values and all(hasattr(item, "seqname") for item in values):
            frame = pd.DataFrame(
                {
                    "chrom": [str(item.seqname) for item in values],
                    "start": [int(item.start) for item in values],
                    "end": [int(item.end) for item in values],
                }
            )
        else:
            frame = pd.DataFrame(values)
            if frame.shape[1] < 3:
                raise ValueError(
                    "Peaks must provide three columns: chrom, start, and end"
                )
            frame = frame.iloc[:, :3]
            frame.columns = ["chrom", "start", "end"]

    rename_map = {
        candidate: "chrom"
        for candidate in ("seqnames", "chromosome", "chr")
        if candidate in frame.columns
    }
    if rename_map:
        frame = frame.rename(columns=rename_map)
    missing = [column for column in ("chrom", "start", "end") if column not in frame]
    if missing:
        raise ValueError(
            "Peak coordinates must include columns 'chrom', 'start', and 'end'; "
            f"missing {missing}"
        )

    frame = frame[["chrom", "start", "end"]].copy()
    frame["chrom"] = frame["chrom"].astype(str)
    frame["start"] = pd.to_numeric(frame["start"], errors="raise").astype(np.int64)
    frame["end"] = pd.to_numeric(frame["end"], errors="raise").astype(np.int64)
    invalid = (frame["start"] < 0) | (frame["end"] <= frame["start"])
    if invalid.any():
        first = frame.index[invalid][0]
        raise ValueError(
            f"Invalid peak interval at index {first!r}: "
            "start must be >= 0 and less than end"
        )
    if index is not None:
        if len(index) != len(frame):
            raise DimensionError(
                f"Peak coordinate table has {len(frame)} rows but index has {len(index)}"
            )
        frame.index = index.copy()
    return frame


def parse_peak_string(value: str) -> tuple[str, int, int]:
    match = re.match(r"^\s*(.+?):([\d,]+)-([\d,]+)\s*$", str(value))
    if match is None:
        raise ValueError(f"Invalid peak string: {value!r}")
    chrom = match.group(1)
    start = int(match.group(2).replace(",", ""))
    end = int(match.group(3).replace(",", ""))
    if start < 0 or end <= start:
        raise ValueError(f"Invalid peak interval: {value!r}")
    return chrom, start, end


def get_peak_coordinates(
    adata: ad.AnnData,
    coordinates: Any | None = None,
) -> pd.DataFrame:
    """Return peak coordinates aligned to ``adata.var_names``."""
    require_anndata(adata)
    if coordinates is not None:
        return coerce_peak_table(coordinates, index=adata.var_names)

    frame = adata.var
    chrom_column = next(
        (
            column
            for column in ("chrom", "chromosome", "seqnames", "chr")
            if column in frame.columns
        ),
        None,
    )
    if chrom_column is None or "start" not in frame or "end" not in frame:
        raise ValidationError(
            "AnnData.var must contain peak coordinates with columns "
            "'chrom' (or 'seqnames'), 'start', and 'end'."
        )
    table = pd.DataFrame(
        {
            "chrom": frame[chrom_column].to_numpy(),
            "start": frame["start"].to_numpy(),
            "end": frame["end"].to_numpy(),
        },
        index=adata.var_names,
    )
    return coerce_peak_table(table, index=adata.var_names)


def get_peak_labels(coordinates: pd.DataFrame) -> pd.Index:
    return pd.Index(
        [
            f"{row.chrom}:{int(row.start)}-{int(row.end)}"
            for row in coordinates.itertuples(index=False)
        ]
    )


def get_peak_matrix(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    binarize: bool = False,
) -> sparse.csr_matrix:
    """Return the cell × peak matrix from ``X`` or a layer as CSR."""
    require_anndata(adata)
    if layer is None:
        matrix = adata.X
    else:
        if layer not in adata.layers:
            raise KeyError(
                f"Layer {layer!r} not found; available: {list(adata.layers.keys())}"
            )
        matrix = adata.layers[layer]
    if sparse.issparse(matrix):
        result = sparse.csr_matrix(matrix, dtype=np.float64)
    else:
        result = sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    if result.shape != (adata.n_obs, adata.n_vars):
        raise DimensionError(
            f"Peak matrix must have shape ({adata.n_obs}, {adata.n_vars}), "
            f"got {result.shape}"
        )
    if binarize:
        result = result.copy()
        result.data = (result.data > 0).astype(np.float64)
        result.eliminate_zeros()
    return result


def resolve_genome_fasta(
    adata: ad.AnnData,
    genome_fasta: str | Path | None = None,
) -> Path:
    """Resolve a genome FASTA path from arguments or AnnData metadata."""
    if genome_fasta is not None:
        path = Path(genome_fasta)
        if not path.exists():
            raise FileNotFoundError(f"Genome FASTA not found: {path}")
        return path

    genome = adata.uns.get("genome")
    candidates: list[Path] = []
    if isinstance(genome, Mapping):
        for key in ("fasta", "genome_fasta", "fasta_path", "reference"):
            if genome.get(key):
                candidates.append(Path(str(genome[key])))
        gtf_value = genome.get("gtf", genome.get("gene_annotation"))
        if gtf_value:
            gtf_dir = Path(str(gtf_value)).expanduser().parent
            candidates.extend(
                gtf_dir / name
                for name in (
                    "GRCh38.p13.genome.fa",
                    "GRCh38.primary_assembly.genome.fa",
                    "GRCh38.fa",
                    "hg38.fa",
                    "hg19.fa",
                    "mm10.fa",
                    "mm9.fa",
                )
            )
    for key in ("genome_fasta", "fasta"):
        if adata.uns.get(key):
            candidates.append(Path(str(adata.uns[key])))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise ValidationError(
        "Genome FASTA not found. Pass genome_fasta=... or store it in "
        "adata.uns['genome']['fasta']."
    )


@dataclass(frozen=True)
class _FaiEntry:
    length: int
    offset: int
    line_bases: int
    line_width: int


def read_fasta_sequences(
    fasta_path: str | Path,
    chroms: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
) -> list[str]:
    """Read genomic intervals using an ``.fai`` index without loading the genome."""
    path = Path(fasta_path)
    if not path.exists():
        raise FileNotFoundError(f"Genome FASTA not found: {path}")
    if not (len(chroms) == len(starts) == len(ends)):
        raise DimensionError("chroms, starts, and ends must have the same length")

    fai_path = Path(f"{path}.fai")
    if fai_path.exists():
        index = _read_fai(fai_path)
        return _read_indexed_intervals(path, index, chroms, starts, ends)

    if path.stat().st_size > 50 * 1024 * 1024:
        raise FileNotFoundError(
            f"Large FASTA requires a .fai index: {fai_path}"
        )
    sequences = _read_small_fasta(path)
    result: list[str] = []
    for chrom, start, end in zip(chroms, starts, ends):
        chrom = str(chrom)
        start = int(start)
        end = int(end)
        if chrom not in sequences:
            raise ValidationError(f"Chromosome {chrom!r} not found in FASTA")
        if start < 0 or end > len(sequences[chrom]) or end <= start:
            raise ValidationError(
                f"Interval {chrom}:{start}-{end} is outside FASTA sequence bounds"
            )
        result.append(sequences[chrom][start:end].upper())
    return result


def extract_peak_sequences(
    peaks: Any,
    genome_fasta: str | Path,
) -> list[str]:
    """Extract uppercase peak sequences from a FASTA file."""
    coordinates = coerce_peak_table(peaks)
    return read_fasta_sequences(
        genome_fasta,
        coordinates["chrom"].tolist(),
        coordinates["start"].tolist(),
        coordinates["end"].tolist(),
    )


def _read_fai(path: Path) -> dict[str, _FaiEntry]:
    entries: dict[str, _FaiEntry] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            entries[fields[0]] = _FaiEntry(
                length=int(fields[1]),
                offset=int(fields[2]),
                line_bases=int(fields[3]),
                line_width=int(fields[4]),
            )
    if not entries:
        raise ValidationError(f"FASTA index is empty: {path}")
    return entries


def _read_indexed_intervals(
    fasta_path: Path,
    index: dict[str, _FaiEntry],
    chroms: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
) -> list[str]:
    sequences: list[str] = []
    with fasta_path.open("rb") as handle:
        for chrom, start, end in zip(chroms, starts, ends):
            chrom = str(chrom)
            entry = index.get(chrom)
            if entry is None:
                raise ValidationError(
                    f"Chromosome {chrom!r} not found in FASTA index"
                )
            start_i = int(start)
            end_i = int(end)
            if start_i < 0 or end_i > entry.length or end_i <= start_i:
                raise ValidationError(
                    f"Interval {chrom}:{start_i}-{end_i} is outside FASTA bounds "
                    f"(length={entry.length})"
                )
            start_line, start_col = divmod(start_i, entry.line_bases)
            last_pos = end_i - 1
            last_line, last_col = divmod(last_pos, entry.line_bases)
            byte_start = (
                entry.offset + start_line * entry.line_width + start_col
            )
            byte_end = entry.offset + last_line * entry.line_width + last_col + 1
            handle.seek(byte_start)
            raw = handle.read(byte_end - byte_start)
            sequence = raw.replace(b"\n", b"").replace(b"\r", b"")
            expected = end_i - start_i
            if len(sequence) > expected:
                sequence = sequence[:expected]
            if len(sequence) < expected:
                sequence = sequence + b"N" * (expected - len(sequence))
            sequences.append(sequence.decode("ascii", errors="replace").upper())
    return sequences


def _read_small_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, list[str]] = {}
    current: str | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current = line[1:].split()[0]
                sequences[current] = []
            elif current is not None:
                sequences[current].append(line.upper())
    return {name: "".join(parts) for name, parts in sequences.items()}


def get_reduced_dims(adata: ad.AnnData, name: str | None = None) -> np.ndarray:
    if name is not None:
        if name not in adata.obsm:
            raise ValidationError(
                f"Reduced dimensions {name!r} not found in obsm; "
                f"available: {list(adata.obsm.keys())}"
            )
        matrix = adata.obsm[name]
    else:
        preferred = ("X_pca", "X_umap", "Harmony", "IterativeLSI")
        key = next((item for item in preferred if item in adata.obsm), None)
        if key is None:
            if not adata.obsm:
                raise ValidationError("AnnData.obsm contains no reduced dimensions")
            key = next(iter(adata.obsm))
        matrix = adata.obsm[key]
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[0] != adata.n_obs:
        raise DimensionError(
            f"Reduced dimensions must have shape ({adata.n_obs}, d), got {array.shape}"
        )
    return array
