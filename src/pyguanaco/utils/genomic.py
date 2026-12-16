"""Genomic range utilities for pyArch.

Provides helper functions for working with genomic intervals (ranges),
mirroring ArchR's R/GRangesUtils.R.

Uses PyRanges (pyranges) as the primary data structure, with fallback
to a lightweight custom implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class GenomicRange:
    """A lightweight genomic range (mirrors R's GRanges).

    Used for simple operations where full pyranges import is unnecessary.

    Attributes
    ----------
    seqname : str
        Chromosome name (e.g., "chr1").
    start : int
        0-based start position (inclusive).
    end : int
        0-based end position (exclusive).
    strand : str
        Strand: "+", "-", or "*".
    """

    seqname: str
    start: int
    end: int
    strand: str = "*"

    @property
    def width(self) -> int:
        return self.end - self.start

    def __repr__(self) -> str:
        return f"GenomicRange({self.seqname}:{self.start}-{self.end}:{self.strand})"


def extend_gr(
    gr: list[GenomicRange],
    upstream: int,
    downstream: int,
) -> list[GenomicRange]:
    """Extend genomic ranges upstream and downstream.

    Mirrors ArchR's `extendGR()`.

    For strand "*" or "+": start moves up, end moves down.
    For strand "-":  start moves down, end moves up.

    Parameters
    ----------
    gr : list of GenomicRange
        Genomic ranges to extend.
    upstream : int
        Number of bp to extend upstream.
    downstream : int
        Number of bp to extend downstream.

    Returns
    -------
    list of GenomicRange
    """
    result = []
    for g in gr:
        if g.strand == "-":
            new_start = max(0, g.start - downstream)
            new_end = g.end + upstream
        else:
            new_start = max(0, g.start - upstream)
            new_end = g.end + downstream
        result.append(GenomicRange(
            seqname=g.seqname,
            start=new_start,
            end=new_end,
            strand=g.strand,
        ))
    return result


def resize_gr(
    gr: list[GenomicRange],
    width: int,
    fix: str = "start",
) -> list[GenomicRange]:
    """Resize genomic ranges to a fixed width.

    Mirrors GenomicRanges::resize().

    Parameters
    ----------
    gr : list of GenomicRange
        Genomic ranges to resize.
    width : int
        New width in bp.
    fix : str
        Anchor point: "start", "end", or "center".

    Returns
    -------
    list of GenomicRange
    """
    result = []
    for g in gr:
        if fix == "start":
            if g.strand == "-":
                new_start = max(0, g.end - width)
                new_end = g.end
            else:
                new_start = g.start
                new_end = g.start + width
        elif fix == "end":
            if g.strand == "-":
                new_start = g.start
                new_end = g.start + width
            else:
                new_start = max(0, g.end - width)
                new_end = g.end
        elif fix == "center":
            center = (g.start + g.end) // 2
            half = width // 2
            new_start = max(0, center - half)
            new_end = new_start + width
        else:
            raise ValueError(f"Unknown fix point: {fix}")

        result.append(GenomicRange(
            seqname=g.seqname,
            start=new_start,
            end=new_end,
            strand=g.strand,
        ))
    return result


def tile_genome(
    chrom_sizes: dict[str, int],
    tile_size: int = 500,
    exclude_chr: list[str] | None = None,
) -> list[GenomicRange]:
    """Create fixed-width tiles across the genome.

    Mirrors ArchR's tile-based matrix creation.

    Parameters
    ----------
    chrom_sizes : dict
        Chromosome name → length in bp.
    tile_size : int
        Width of each tile in bp.
    exclude_chr : list of str or None
        Chromosomes to exclude.

    Returns
    -------
    list of GenomicRange
    """
    if exclude_chr is None:
        exclude_chr = []

    tiles = []
    for chrom, length in sorted(chrom_sizes.items()):
        if chrom in exclude_chr:
            continue
        for start in range(0, length, tile_size):
            end = min(start + tile_size, length)
            if end - start >= tile_size // 2:  # Keep tiles at least half-size
                tiles.append(GenomicRange(
                    seqname=chrom,
                    start=start,
                    end=end,
                    strand="*",
                ))
    return tiles


def overlaps_any(
    query: GenomicRange,
    subject: list[GenomicRange],
) -> bool:
    """Check if a query range overlaps any of the subject ranges.

    Standard interval overlap: [start1, end1) ∩ [start2, end2) ≠ ∅
    """
    for s in subject:
        if s.seqname != query.seqname:
            continue
        if query.start < s.end and query.end > s.start:
            return True
    return False


def count_overlaps(
    query: GenomicRange,
    subject: list[GenomicRange],
) -> int:
    """Count how many subject ranges overlap the query range."""
    count = 0
    for s in subject:
        if s.seqname != query.seqname and query.seqname != "*" and s.seqname != "*":
            continue
        if query.start < s.end and query.end > s.start:
            count += 1
    return count


def distance_to_nearest_tss(
    position: int,
    tss_positions: dict[str, np.ndarray],
    chrom: str,
) -> float:
    """Compute the minimum distance from a position to any TSS.

    Parameters
    ----------
    position : int
        Genomic position.
    tss_positions : dict
        Chromosome → array of TSS positions (1-based, sorted).
    chrom : str
        Chromosome name.

    Returns
    -------
    float
        Minimum absolute distance to the nearest TSS, or inf if none.
    """
    if chrom not in tss_positions or len(tss_positions[chrom]) == 0:
        return float("inf")

    positions = tss_positions[chrom]
    idx = np.searchsorted(positions, position)

    distances = []
    if idx < len(positions):
        distances.append(abs(positions[idx] - position))
    if idx > 0:
        distances.append(abs(positions[idx - 1] - position))

    return min(distances) if distances else float("inf")
