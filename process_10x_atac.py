#!/usr/bin/env python3
"""Preprocess a 10x ATAC directory with the pyGuanaco public API."""

from __future__ import annotations

import argparse
from pathlib import Path

from pyguanaco import process_10x_atac

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = Path("/home/ye/Data/UVR-17-Q-ATAC/outs")
DEFAULT_OUTPUT = PROJECT_ROOT / "testdata" / "atac" / "UVR-17-Q-ATAC.h5ad"
DEFAULT_GTF = PROJECT_ROOT.parent / "ArchPy" / "genome" / "gencode.v38.annotation.gtf"
DEFAULT_FASTA = (
    PROJECT_ROOT.parent / "ArchPy" / "genome" / "GRCh38.p13.genome.fa"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"10x ATAC outs directory (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output H5AD path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--matrix",
        choices=("filtered", "raw"),
        default="filtered",
        help="Use filtered or raw peak-barcode matrix (default: filtered)",
    )
    parser.add_argument(
        "--sample",
        default=None,
        help="Sample label stored in obs['sample'] (default: derived from input path)",
    )
    parser.add_argument(
        "--gtf",
        type=Path,
        default=DEFAULT_GTF,
        help=f"Gene annotation GTF (default: {DEFAULT_GTF})",
    )
    parser.add_argument(
        "--genome-fasta",
        type=Path,
        default=DEFAULT_FASTA,
        help=f"Genome FASTA for motif scanning (default: {DEFAULT_FASTA})",
    )
    parser.add_argument(
        "--min-peaks",
        type=int,
        default=0,
        help="Optional minimum number of detected peaks per cell",
    )
    parser.add_argument(
        "--min-fragments",
        type=int,
        default=0,
        help="Optional minimum passed_filters fragments per cell",
    )
    parser.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="H5AD compression (default: gzip)",
    )
    parser.add_argument(
        "--skip-lsa-loadings",
        action="store_true",
        help="Do not import the wide LSA components table into varm",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    process_10x_atac(
        args.input,
        args.output,
        matrix_kind=args.matrix,
        sample=args.sample,
        gtf_path=args.gtf,
        genome_fasta=args.genome_fasta,
        min_peaks=args.min_peaks,
        min_fragments=args.min_fragments,
        compression=args.compression,
        skip_lsa_loadings=args.skip_lsa_loadings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "main",
    "process_10x_atac",
]
