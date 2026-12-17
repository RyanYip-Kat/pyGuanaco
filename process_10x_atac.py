#!/usr/bin/env python3
"""Preprocess a 10x ATAC directory with the pyGuanaco public API."""

from __future__ import annotations

import argparse
from pathlib import Path

from pyguanaco import (
    add_atac_qc_metrics,
    filter_atac_qc,
    flag_atac_qc,
    get_atac_qc_metrics,
    plot_atac_qc_distributions,
    plot_atac_qc_scatter,
    plot_atac_qc_summary,
    process_10x_atac,
    read_10x_atac,
    save,
    summarize_atac_qc,
)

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
    parser.add_argument(
        "--run-qc",
        action="store_true",
        help=(
            "Compute ArchR-aligned ATAC QC metrics, write QC tables/figures, "
            "and filter cells"
        ),
    )
    parser.add_argument(
        "--qc-dir",
        type=Path,
        default=None,
        help=(
            "Directory for QC tables and figures "
            "(default: <output stem>_qc beside the output H5AD)"
        ),
    )
    parser.add_argument(
        "--qc-figure-format",
        choices=("png", "svg", "pdf", "html"),
        default="png",
        help="Format for QC figures (default: png)",
    )
    parser.add_argument(
        "--qc-min-tss",
        type=float,
        default=4.0,
        help="Minimum TSS enrichment score (default: 4.0)",
    )
    parser.add_argument(
        "--qc-min-frags",
        type=int,
        default=1_000,
        help="Minimum fragments per cell for QC filtering (default: 1000)",
    )
    parser.add_argument(
        "--qc-max-frags",
        type=int,
        default=100_000,
        help="Maximum fragments per cell for QC filtering (default: 100000)",
    )
    parser.add_argument(
        "--qc-min-peaks",
        type=int,
        default=None,
        help="Optional minimum detected peaks per cell",
    )
    parser.add_argument(
        "--qc-max-nucleosome-ratio",
        type=float,
        default=None,
        help="Optional maximum nucleosome ratio",
    )
    parser.add_argument(
        "--qc-max-blacklist-ratio",
        type=float,
        default=None,
        help="Optional maximum blacklist ratio",
    )
    parser.add_argument(
        "--blacklist",
        type=Path,
        default=None,
        help="Optional blacklist BED used for ArchR-style BlacklistRatio",
    )
    parser.add_argument(
        "--qc-threads",
        type=int,
        default=4,
        help=(
            "Workers for indexed ATAC QC scanning "
            "(default: 4; use 1 for sequential)"
        ),
    )
    parser.add_argument(
        "--qc-no-filter",
        action="store_true",
        help=(
            "Keep all cells in the output H5AD while retaining PassQC flags"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.run_qc:
        _run_qc_pipeline(args)
        return 0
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


def _run_qc_pipeline(args: argparse.Namespace) -> None:
    adata = read_10x_atac(
        args.input,
        matrix_kind=args.matrix,
        sample=args.sample,
        gtf_path=args.gtf,
        genome_fasta=args.genome_fasta,
        min_peaks=args.min_peaks,
        min_fragments=args.min_fragments,
        skip_lsa_loadings=args.skip_lsa_loadings,
    )
    add_atac_qc_metrics(
        adata,
        blacklist=args.blacklist,
        threads=args.qc_threads,
    )
    flag_atac_qc(
        adata,
        min_tss=args.qc_min_tss,
        min_frags=args.qc_min_frags,
        max_frags=args.qc_max_frags,
        min_peaks=args.qc_min_peaks,
        max_nucleosome_ratio=args.qc_max_nucleosome_ratio,
        max_blacklist_ratio=args.qc_max_blacklist_ratio,
    )

    output = Path(args.output)
    qc_dir = (
        Path(args.qc_dir)
        if args.qc_dir is not None
        else output.with_name(f"{output.stem}_qc")
    )
    figure_dir = qc_dir / "figures"
    qc_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    get_atac_qc_metrics(adata).to_csv(
        qc_dir / "atac_qc_metrics.csv"
    )
    summary_group = "sample" if "sample" in adata.obs else None
    summarize_atac_qc(
        adata,
        group_by=summary_group,
    ).to_csv(qc_dir / "atac_qc_summary.csv", index=False)

    figures = {
        "atac_qc_scatter": plot_atac_qc_scatter(adata, log_x=True),
        "atac_qc_distributions": plot_atac_qc_distributions(adata),
        "atac_qc_pass_summary": plot_atac_qc_summary(
            adata,
            group_by=summary_group,
        ),
    }
    for file_stem, figure in figures.items():
        save(
            figure,
            figure_dir / f"{file_stem}.{args.qc_figure_format}",
            format=args.qc_figure_format,
        )

    if args.qc_no_filter:
        result = adata
    else:
        result = filter_atac_qc(
            adata,
            min_tss=args.qc_min_tss,
            min_frags=args.qc_min_frags,
            max_frags=args.qc_max_frags,
            min_peaks=args.qc_min_peaks,
            max_nucleosome_ratio=args.qc_max_nucleosome_ratio,
            max_blacklist_ratio=args.qc_max_blacklist_ratio,
        )
    _write_h5ad(result, output, compression=args.compression)
    retained_label = "cells" if args.qc_no_filter else "QC-passing cells"
    print(
        f"Wrote {output} ({result.n_obs} {retained_label}, "
        f"{result.n_vars} peaks)"
    )
    print(f"QC outputs: {qc_dir}")


def _write_h5ad(adata, output: Path, *, compression: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    adata.write_h5ad(
        temporary,
        compression=None if compression == "none" else compression,
    )
    temporary.replace(output)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "main",
    "process_10x_atac",
]
