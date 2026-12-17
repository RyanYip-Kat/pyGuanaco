import bisect
import gzip
import shutil
import struct
import zlib
from itertools import pairwise
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.footprinting import (
    PWMatrix,
    _fragments,
    add_footprints,
    add_motif_annotations,
)
from pyguanaco.footprinting._fragments import (
    genome_kmer_counts,
    genome_kmer_counts_cached,
    insertion_kmer_counts,
    iter_fragment_regions,
    motif_position_kmer_table,
)
from pyguanaco.plots.browser import _compute_tile_presence


def _regate_bin(start: int, end: int) -> int:
    end -= 1
    if start >> 14 == end >> 14:
        return 4681 + (start >> 14)
    if start >> 17 == end >> 17:
        return 585 + (start >> 17)
    if start >> 20 == end >> 20:
        return 73 + (start >> 20)
    if start >> 23 == end >> 23:
        return 9 + (start >> 23)
    if start >> 26 == end >> 26:
        return 1 + (start >> 26)
    return 0


def _bgzf_block(payload: bytes) -> bytes:
    compressor = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    compressed = compressor.compress(payload) + compressor.flush()
    block_size = 18 + len(compressed) + 8
    header = struct.pack("<BBBBIBBH", 31, 139, 8, 4, 0, 0, 255, 6)
    extra = b"BC" + struct.pack("<HH", 2, block_size - 1)
    trailer = struct.pack(
        "<II",
        zlib.crc32(payload) & 0xFFFFFFFF,
        len(payload) & 0xFFFFFFFF,
    )
    return header + extra + compressed + trailer


def _write_indexed_fragments(
    tmp_path: Path,
    rows: list[tuple[str, int, int, str, int]],
    *,
    split_offsets: list[int] | None = None,
    write_index: bool = True,
    corrupt_block_after_offset: int | None = None,
) -> tuple[Path, Path | None, list[int]]:
    sorted_rows = sorted(rows, key=lambda row: (row[0], row[1], row[2], row[3]))
    encoded_lines = [
        (
            "\t".join(map(str, row)) + "\n"
        ).encode("utf-8")
        for row in sorted_rows
    ]
    raw = b"".join(encoded_lines)
    if split_offsets is None:
        split_offsets = list(range(65536, len(raw), 65536))
    boundaries = [0] + sorted(
        offset for offset in split_offsets if 0 < offset < len(raw)
    ) + [len(raw)]
    payloads = [
        raw[start:end]
        for start, end in pairwise(boundaries)
        if end > start
    ]

    fragments_path = tmp_path / "fragments.tsv.gz"
    block_compressed_offsets: list[int] = []
    block_sizes: list[int] = []
    block_uncompressed_ends: list[int] = []
    uncompressed = 0
    with fragments_path.open("wb") as handle:
        for payload in payloads:
            block_compressed_offsets.append(handle.tell())
            block = _bgzf_block(payload)
            handle.write(block)
            block_sizes.append(len(block))
            uncompressed += len(payload)
            block_uncompressed_ends.append(uncompressed)
        eof_offset = handle.tell()
        handle.write(_bgzf_block(b""))

    if corrupt_block_after_offset is not None:
        block_index = next(
            index
            for index, offset in enumerate(block_compressed_offsets)
            if offset >= corrupt_block_after_offset
        )
        with fragments_path.open("r+b") as handle:
            handle.seek(block_compressed_offsets[block_index] + 30)
            original = handle.read(16)
            handle.seek(block_compressed_offsets[block_index] + 30)
            handle.write(bytes((byte ^ 0xFF) for byte in original))

    def to_virtual(offset: int) -> int:
        block_index = bisect.bisect_right(block_uncompressed_ends, offset)
        if block_index >= len(block_compressed_offsets):
            return eof_offset << 16
        block_start = 0 if block_index == 0 else block_uncompressed_ends[block_index - 1]
        return (block_compressed_offsets[block_index] << 16) | (
            offset - block_start
        )

    index_path: Path | None = None
    if write_index:
        names = list(dict.fromkeys(row[0] for row in sorted_rows))
        names_blob = b"".join(name.encode("utf-8") + b"\x00" for name in names)
        by_chrom: dict[str, dict[int, list[tuple[int, int]]]] = {
            name: {} for name in names
        }
        offset = 0
        for row, line in zip(sorted_rows, encoded_lines):
            record_start = offset
            record_end = offset + len(line)
            offset = record_end
            bin_id = _regate_bin(int(row[1]), int(row[2]))
            by_chrom[row[0]].setdefault(bin_id, []).append(
                (to_virtual(record_start), to_virtual(record_end))
            )

        index_bytes = bytearray(b"TBI\x01")
        index_bytes.extend(
            struct.pack(
                "<8i",
                len(names),
                0,
                1,
                2,
                3,
                ord("#"),
                0,
                len(names_blob),
            )
        )
        index_bytes.extend(names_blob)
        for name in names:
            bins = by_chrom[name]
            index_bytes.extend(struct.pack("<i", len(bins)))
            for bin_id, chunks in sorted(bins.items()):
                merged: list[tuple[int, int]] = []
                for start_vo, end_vo in chunks:
                    if merged and start_vo <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], end_vo))
                    else:
                        merged.append((start_vo, end_vo))
                index_bytes.extend(
                    struct.pack("<Ii", int(bin_id), len(merged))
                )
                for start_vo, end_vo in merged:
                    index_bytes.extend(struct.pack("<QQ", start_vo, end_vo))
            index_bytes.extend(struct.pack("<i", 0))
        index_path = Path(f"{fragments_path}.tbi")
        index_path.write_bytes(gzip.compress(bytes(index_bytes)))
    return fragments_path, index_path, block_compressed_offsets


def _fragment_rows():
    return [
        ("chr1", 90, 110, "cell_A", 1),
        ("chr1", 100, 120, "cell_B", 1),
        ("chr1", 140, 160, "cell_C", 1),
        ("chr1", 150, 170, "cell_A", 1),
        ("chr2", 10, 20, "cell_A", 1),
        ("chr2", 30, 40, "cell_B", 1),
    ]


def test_iter_fragment_regions_reads_indexed_subset_and_filters_barcodes(tmp_path):
    fragments, _, _ = _write_indexed_fragments(
        tmp_path,
        _fragment_rows(),
        split_offsets=[35, 115],
    )

    chunks = list(
        iter_fragment_regions(
            fragments,
            [("chr1", 95, 165)],
            barcodes={"cell_A", "cell_B"},
            chunk_size=2,
        )
    )
    table = pd.concat(chunks, ignore_index=True)

    assert table[["chrom", "start", "end", "barcode"]].values.tolist() == [
        ["chr1", 90, 110, "cell_A"],
        ["chr1", 100, 120, "cell_B"],
        ["chr1", 150, 170, "cell_A"],
    ]


def test_iter_fragment_regions_falls_back_to_full_scan_without_index(tmp_path):
    fragments, index_path, _ = _write_indexed_fragments(
        tmp_path,
        _fragment_rows(),
        write_index=False,
    )
    assert index_path is None

    table = pd.concat(
        list(
            iter_fragment_regions(
                fragments,
                [("chr2", 0, 50)],
                barcodes={"cell_A"},
                build_if_missing=False,
            )
        ),
        ignore_index=True,
    )

    assert table[["chrom", "start", "end", "barcode"]].values.tolist() == [
        ["chr2", 10, 20, "cell_A"]
    ]


def test_iter_fragment_regions_does_not_decompress_unqueried_chromosomes(tmp_path):
    fragments, _, block_offsets = _write_indexed_fragments(
        tmp_path,
        _fragment_rows(),
        split_offsets=[0, len(
            b"chr1\t90\t110\tcell_A\t1\n"
            b"chr1\t100\t120\tcell_B\t1\n"
            b"chr1\t140\t160\tcell_C\t1\n"
            b"chr1\t150\t170\tcell_A\t1\n"
        )],
        corrupt_block_after_offset=1,
    )
    assert len(block_offsets) >= 2

    chunks = list(
        iter_fragment_regions(
            fragments,
            [("chr1", 0, 200)],
            barcodes={"cell_A"},
        )
    )
    table = pd.concat(chunks, ignore_index=True)

    assert table[["chrom", "start", "barcode"]].values.tolist() == [
        ["chr1", 90, "cell_A"],
        ["chr1", 150, "cell_A"],
    ]


def test_browser_tile_reader_uses_index_without_full_scan(tmp_path, monkeypatch):
    fragments, _, _ = _write_indexed_fragments(tmp_path, _fragment_rows())
    obs = pd.DataFrame(
        index=["cell_A", "cell_B"],
        data={"group": ["A", "B"]},
    )

    def fail_full_scan(*args, **kwargs):
        raise AssertionError("full fragment scan should not be used")

    monkeypatch.setattr(_fragments, "iter_fragment_chunks", fail_full_scan)
    presence = _compute_tile_presence(
        obs,
        cell_indices=np.asarray([0, 1], dtype=np.int64),
        fragments_path=fragments,
        chrom="chr1",
        start=0,
        end=200,
        tile_size=100,
    )

    assert presence.matrix.shape == (2, 2)
    assert np.allclose(presence.matrix.toarray(), [[1, 1], [0, 1]])


def test_genome_kmer_counts_cache_reuses_disk_result(tmp_path, monkeypatch):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    expected = genome_kmer_counts(fasta, ["chr1"], 2)
    actual = genome_kmer_counts_cached(
        fasta,
        ["chr1"],
        2,
        cache_dir=cache_dir,
    )
    assert np.array_equal(actual, expected)

    def fail_recompute(*args, **kwargs):
        raise AssertionError("cached genome k-mer counts should be reused")

    monkeypatch.setattr(_fragments, "genome_kmer_counts", fail_recompute)
    cached = genome_kmer_counts_cached(
        fasta,
        ["chr1"],
        2,
        cache_dir=cache_dir,
    )
    assert np.array_equal(cached, expected)


def test_genome_kmer_counts_matches_hand_derived_sequence_counts(tmp_path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTACGT\n", encoding="utf-8")

    counts = genome_kmer_counts(
        fasta,
        ["chr1"],
        2,
        chunk_size=3,
    )

    expected = np.zeros(16, dtype=np.int64)
    expected[1] = 2
    expected[6] = 2
    expected[11] = 2
    expected[12] = 1
    assert np.array_equal(counts, expected)


def test_insertion_kmer_counts_matches_hand_derived_codes(tmp_path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTACGT\n", encoding="utf-8")

    counts = insertion_kmer_counts(
        fasta,
        chroms=["chr1", "chr1"],
        positions=[2, 3],
        orientations=[0, 1],
        group_indices=[0, 1],
        n_groups=2,
        k=2,
    )

    expected = np.zeros((2, 16), dtype=float)
    expected[0, 6] = 1.0  # CG forward
    expected[1, 1] = 1.0  # GT reverse-complemented to AC
    assert np.array_equal(counts, expected)


def test_motif_position_kmer_table_matches_hand_derived_profile(tmp_path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTACGT\n", encoding="utf-8")

    table = motif_position_kmer_table(
        fasta,
        [("chr1", 4, "+")],
        np.asarray([-1, 0, 1], dtype=np.int32),
        flank=1,
        k=2,
    )

    expected = np.zeros((3, 16), dtype=float)
    expected[0, 11] = 0.5
    expected[0, 1] = 0.5
    expected[1, 12] = 1.0
    expected[2, 1] = 0.5
    expected[2, 11] = 0.5
    assert np.allclose(table, expected)


def _pwm(name: str, consensus: str) -> PWMatrix:
    matrix = np.full((4, len(consensus)), 0.01, dtype=float)
    for position, base in enumerate(consensus):
        matrix[{"A": 0, "C": 1, "G": 2, "T": 3}[base], position] = 0.97
    matrix /= matrix.sum(axis=0, keepdims=True)
    return PWMatrix(name, name, matrix=matrix, bg=np.full(4, 0.25))


def _footprint_index_fixture(tmp_path):
    sequence = list("A" * 300)
    sequence[100:106] = list("ACGTTG")
    sequence[150:156] = list("GGCCAA")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{''.join(sequence)}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t300\t6\t300\t301\n", encoding="utf-8"
    )

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.eye(4, 2, dtype=np.int32)),
        obs=pd.DataFrame(
            {"group": pd.Categorical(["A", "A", "B", "B"])},
            index=["AA-1", "CC-1", "GG-1", "TT-1"],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "start": [0, 130],
                "end": [130, 300],
            },
            index=["p1", "p2"],
        ),
    )
    adata.uns["genome"] = {"fasta": str(fasta)}
    rows = [
        ("chr1", 93, 108, "AA-1", 1),
        ("chr1", 103, 113, "CC-1", 1),
        ("chr1", 130, 145, "TT-1", 1),
        ("chr1", 143, 153, "GG-1", 1),
        ("chr1", 250, 270, "not-a-cell", 1),
    ]
    fragments, _, _ = _write_indexed_fragments(tmp_path, rows)
    adata.uns["fragments_path"] = str(fragments)
    add_motif_annotations(
        adata,
        motif_pwms=[_pwm("TF_A", "ACGTTG"), _pwm("TF_B", "TTGGCC")],
        genome_fasta=str(fasta),
        cut_off=5e-5,
        force=True,
        verbose=False,
        backend="numpy",
    )
    return adata, fragments


def test_add_footprints_indexed_and_full_scan_produce_same_raw_profiles(
    tmp_path,
    monkeypatch,
):
    base, _ = _footprint_index_fixture(tmp_path)
    full = base.copy()
    add_footprints(
        full,
        motifs=["TF_A", "TF_B"],
        group_by="group",
        flank=20,
        bin_size=1,
        kmer_length=2,
        min_cells=1,
        max_cells=10,
        flank_norm=5,
        force=True,
        verbose=False,
        use_index=False,
        cache_dir=tmp_path / "cache_full",
    )

    def fail_full_scan(*args, **kwargs):
        raise AssertionError("indexed footprinting should not scan all fragments")

    monkeypatch.setattr(_fragments, "iter_fragment_chunks", fail_full_scan)
    indexed = base.copy()
    add_footprints(
        indexed,
        motifs=["TF_A", "TF_B"],
        group_by="group",
        flank=20,
        bin_size=1,
        kmer_length=2,
        min_cells=1,
        max_cells=10,
        flank_norm=5,
        force=True,
        verbose=False,
        use_index=True,
        cache_dir=tmp_path / "cache_indexed",
    )

    assert np.allclose(
        indexed.uns["Footprints_raw"],
        full.uns["Footprints_raw"],
    )
    assert np.isfinite(indexed.uns["Footprints_bias"]).all()


@pytest.mark.skipif(shutil.which("tabix") is None, reason="tabix CLI unavailable")
def test_ensure_fragment_index_builds_missing_tabix_index(tmp_path):
    fragments, _, _ = _write_indexed_fragments(
        tmp_path,
        _fragment_rows(),
        write_index=False,
    )

    index_path = _fragments.ensure_fragment_index(fragments)

    assert index_path == Path(f"{fragments}.tbi")
    assert index_path.exists()
    table = pd.concat(
        list(iter_fragment_regions(fragments, [("chr2", 0, 50)])),
        ignore_index=True,
    )
    assert table["chrom"].tolist() == ["chr2", "chr2"]
    import pyguanaco

    assert pyguanaco.ensure_fragment_index is _fragments.ensure_fragment_index


@pytest.mark.skipif(shutil.which("tabix") is None, reason="tabix CLI unavailable")
def test_large_region_batch_uses_c_tabix_backend_and_filters_exactly(tmp_path):
    rows = [
        ("chr1", index * 1000 + 100, index * 1000 + 180, "cell_A", 1)
        for index in range(70)
    ]
    fragments, _, _ = _write_indexed_fragments(
        tmp_path,
        rows,
        write_index=False,
    )
    assert _fragments.ensure_fragment_index(fragments) is not None
    regions = [
        ("chr1", index * 1000 + 90, index * 1000 + 210)
        for index in range(70)
    ]

    table = pd.concat(
        list(
            iter_fragment_regions(
                fragments,
                regions,
                barcodes={"cell_A"},
                chunk_size=10,
            )
        ),
        ignore_index=True,
    )
    parallel = pd.concat(
        list(
            iter_fragment_regions(
                fragments,
                regions,
                barcodes={"cell_A"},
                chunk_size=10,
                threads=4,
            )
        ),
        ignore_index=True,
    )

    assert len(table) == 70
    assert table["start"].tolist() == [index * 1000 + 100 for index in range(70)]
    assert np.array_equal(
        np.sort(table["start"].to_numpy()),
        np.sort(parallel["start"].to_numpy()),
    )
