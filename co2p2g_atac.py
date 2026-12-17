#!/usr/bin/env python3
"""Run ArchR-aligned co-accessibility and peak-to-gene linkage on ATAC data."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from pyguanaco import (
    add_co_accessibility,
    add_peak2gene_links,
    get_co_accessibility,
    get_peak2gene_links,
    plot_browser_track,
    plot_peak2gene_group_heatmap,
    plot_peak2gene_heatmap,
    save,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "output" / "atac" / "pipeline" / "pipeline_atac.h5ad"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "atac" / "co2p2g"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"ATAC H5AD with GeneIntegrationMatrix (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--reduced-dims",
        default="X_lsi",
        help="Reduced dimensions used for KNN metacells (default: X_lsi)",
    )
    parser.add_argument(
        "--gene-matrix",
        default="GeneIntegrationMatrix",
        help="Gene expression matrix in obsm (default: GeneIntegrationMatrix)",
    )
    parser.add_argument(
        "--gene",
        default=None,
        help="Gene symbol used to center browser tracks (default: auto)",
    )
    parser.add_argument(
        "--locus",
        default=None,
        help="Explicit browser locus, e.g. chr19:33250000-33350000",
    )
    parser.add_argument(
        "--groupby",
        default="Clusters",
        help="Observation grouping column for bulk tracks (default: Clusters)",
    )
    parser.add_argument("--max-dist-coaccess", type=int, default=100_000)
    parser.add_argument("--max-dist-p2g", type=int, default=250_000)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--knn-iterations", type=int, default=500)
    parser.add_argument("--overlap-cutoff", type=float, default=0.8)
    parser.add_argument("--lsi-cor-cutoff", type=float, default=0.75)
    parser.add_argument("--coaccess-cor-cutoff", type=float, default=0.5)
    parser.add_argument("--peak2gene-cor-cutoff", type=float, default=0.45)
    parser.add_argument("--peak2gene-fdr-cutoff", type=float, default=1e-4)
    parser.add_argument("--var-cutoff-atac", type=float, default=0.25)
    parser.add_argument("--var-cutoff-rna", type=float, default=0.25)
    parser.add_argument("--heatmap-k", type=int, default=25)
    parser.add_argument("--heatmap-n-plot", type=int, default=25_000)
    parser.add_argument(
        "--heatmap-genes-per-block",
        type=int,
        default=3,
        help="Gene names shown per KMeans block in the group heatmap",
    )
    parser.add_argument("--prediction-cutoff", type=float, default=0.4)
    parser.add_argument("--scale-to", type=float, default=10_000.0)
    parser.add_argument("--browser-min-cells", type=int, default=25)
    parser.add_argument("--browser-tile-size", type=int, default=250)
    parser.add_argument("--flank", type=int, default=100_000)
    parser.add_argument(
        "--include-bulk-track",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--figure-format",
        choices=("png", "svg", "pdf", "html"),
        default="png",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def run_co2p2g(
    input_path: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    reduced_dims: str = "X_lsi",
    gene_matrix: str = "GeneIntegrationMatrix",
    gene_symbol: str | None = None,
    locus: str | None = None,
    group_by: str | None = "Clusters",
    max_dist_coaccess: int = 100_000,
    max_dist_p2g: int = 250_000,
    k: int = 100,
    knn_iteration: int = 500,
    overlap_cutoff: float = 0.8,
    lsi_cor_cutoff: float = 0.75,
    coaccess_cor_cutoff: float = 0.5,
    peak2gene_cor_cutoff: float = 0.45,
    peak2gene_fdr_cutoff: float | None = 1e-4,
    var_cutoff_atac: float | None = 0.25,
    var_cutoff_rna: float | None = 0.25,
    heatmap_k: int = 25,
    heatmap_n_plot: int = 25_000,
    heatmap_genes_per_block: int = 3,
    prediction_cutoff: float = 0.4,
    scale_to: float = 10_000.0,
    browser_min_cells: int = 25,
    browser_tile_size: int = 250,
    flank: int = 100_000,
    include_bulk_track: bool = True,
    figure_format: str = "png",
    threads: int | None = None,
    seed: int = 1,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run co-accessibility and peak-to-gene linkage and write all outputs."""
    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")
    if figure_format not in {"png", "svg", "pdf", "html"}:
        raise ValueError("figure_format must be 'png', 'svg', 'pdf', or 'html'")
    if flank < 1:
        raise ValueError("flank must be positive")
    if heatmap_genes_per_block < 0:
        raise ValueError("heatmap_genes_per_block must be non-negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Reading {input_path}")
    adata = ad.read_h5ad(input_path)

    add_co_accessibility(
        adata,
        reduced_dims=reduced_dims,
        cor_cutoff=lsi_cor_cutoff,
        max_dist=max_dist_coaccess,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        scale_to=scale_to,
        log2_norm=True,
        seed=seed,
        threads=threads,
        force=force,
        verbose=verbose,
    )
    add_peak2gene_links(
        adata,
        use_matrix=gene_matrix,
        reduced_dims=reduced_dims,
        cor_cutoff=lsi_cor_cutoff,
        max_dist=max_dist_p2g,
        k=k,
        knn_iteration=knn_iteration,
        overlap_cutoff=overlap_cutoff,
        scale_to=scale_to,
        log2_norm=True,
        prediction_cutoff=prediction_cutoff,
        seed=seed,
        threads=threads,
        force=force,
        verbose=verbose,
    )

    co_total = len(pd.DataFrame(adata.uns["co_accessibility"]))
    p2g_total = len(pd.DataFrame(adata.uns["peak2gene_links"]))
    co_loops = get_co_accessibility(
        adata,
        cor_cutoff=coaccess_cor_cutoff,
        resolution=1,
        return_loops=True,
    )
    co_filtered = get_co_accessibility(
        adata,
        cor_cutoff=coaccess_cor_cutoff,
        return_loops=False,
    )
    p2g_loops = get_peak2gene_links(
        adata,
        cor_cutoff=peak2gene_cor_cutoff,
        fdr_cutoff=peak2gene_fdr_cutoff,
        var_cutoff_atac=var_cutoff_atac,
        var_cutoff_rna=var_cutoff_rna,
        resolution=1,
        return_loops=True,
    )
    p2g_filtered = get_peak2gene_links(
        adata,
        cor_cutoff=peak2gene_cor_cutoff,
        fdr_cutoff=peak2gene_fdr_cutoff,
        var_cutoff_atac=var_cutoff_atac,
        var_cutoff_rna=var_cutoff_rna,
        return_loops=False,
    )
    co_path = output_dir / "co_accessibility.csv"
    p2g_path = output_dir / "peak2gene_links.csv"
    co_loops.to_csv(co_path, index=False)
    p2g_loops.to_csv(p2g_path, index=False)
    warnings_list: list[str] = []
    group_heatmap_figure = None
    if not p2g_filtered.empty:
        try:
            group_heatmap_figure = plot_peak2gene_group_heatmap(
                adata,
                group_by=(
                    group_by
                    if group_by is not None and group_by in adata.obs
                    else None
                ),
                cor_cutoff=peak2gene_cor_cutoff,
                fdr_cutoff=peak2gene_fdr_cutoff,
                var_cutoff_atac=var_cutoff_atac,
                var_cutoff_rna=var_cutoff_rna,
                k=heatmap_k,
                n_plot=heatmap_n_plot,
                label_genes=heatmap_genes_per_block,
                seed=seed,
            )
        except ValueError as error:
            warnings_list.append(
                f"ArchR-style peak2gene heatmap skipped: {error}"
            )
    else:
        warnings_list.append(
            "ArchR-style peak2gene heatmap skipped because no links "
            "passed the cutoffs"
        )
    adata.uns["co_accessibility"] = co_filtered.to_dict(orient="list")
    adata.uns["peak2gene_links"] = p2g_filtered.to_dict(orient="list")

    region = _select_plot_region(
        adata,
        locus=locus,
        gene_symbol=gene_symbol,
        p2g_loops=p2g_loops,
        co_loops=co_loops,
        flank=flank,
    )
    plot_summary: list[str] = []
    if include_bulk_track:
        fragments = adata.uns.get("fragments_path")
        if fragments is not None and Path(str(fragments)).exists():
            plot_summary.append("bulkTrack")
        else:
            warnings_list.append(
                "bulkTrack omitted because uns['fragments_path'] is unavailable"
            )
    plot_summary.extend(["featureTrack", "loopTrack", "geneTrack"])
    resolved_groupby = (
        group_by
        if group_by is not None and group_by in adata.obs
        else None
    )
    if group_by is not None and resolved_groupby is None:
        warnings_list.append(
            f"group_by {group_by!r} not found in obs; bulk track uses all cells"
        )
    if any(
        column in adata.obs
        for column in ("ReadsInTSS", "TSS_fragments", "tss_fragments")
    ):
        norm_method = "ReadsInTSS"
    elif any(
        column in adata.obs
        for column in ("NFrags", "n_fragments", "nFragments")
    ):
        norm_method = "NFrags"
    else:
        norm_method = "none"

    figures: dict[str, str] = {}
    for file_stem, selector, title in (
        (
            "coaccessibility_browser_track",
            "co_accessibility",
            f"Co-accessibility: {region[0]}:{region[1]}-{region[2]}",
        ),
        (
            "peak2gene_browser_track",
            "peak2gene",
            f"Peak-to-gene links: {region[0]}:{region[1]}-{region[2]}",
        ),
        (
            "combined_browser_track",
            "both",
            (
                "Co-accessibility and peak-to-gene links: "
                f"{region[0]}:{region[1]}-{region[2]}"
            ),
        ),
    ):
        figure = plot_browser_track(
            adata,
            region=region,
            group_by=resolved_groupby,
            plot_summary=tuple(plot_summary),
            loops=selector,
            tile_size=browser_tile_size,
            min_cells=browser_min_cells,
            norm_method=norm_method,
            title=title,
        )
        relative = Path("figures") / f"{file_stem}.{figure_format}"
        save(
            figure,
            output_dir / relative,
            format=figure_format,
        )
        figures[file_stem] = relative.as_posix()

    if not p2g_loops.empty:
        heatmap = plot_peak2gene_heatmap(
            p2g_loops,
            n_links=min(30, len(p2g_loops)),
        )
        relative = Path("figures") / f"peak2gene_heatmap.{figure_format}"
        save(heatmap, output_dir / relative, format=figure_format)
        figures["peak2gene_heatmap"] = relative.as_posix()
    else:
        warnings_list.append(
            "peak2gene heatmap skipped because no links passed the cutoffs"
        )
    if group_heatmap_figure is not None:
        relative = Path("figures") / f"peak2gene_group_heatmap.{figure_format}"
        save(group_heatmap_figure, output_dir / relative, format=figure_format)
        figures["peak2gene_group_heatmap"] = relative.as_posix()
        group_bundle = adata.uns.get("peak2gene_group_heatmap")
        if isinstance(group_bundle, dict):
            tables = _save_group_heatmap_artifacts(
                output_dir,
                group_bundle,
            )
        else:
            tables = {}
    else:
        tables = {}
    tables = {
        "co_accessibility": co_path.name,
        "peak2gene_links": p2g_path.name,
        **tables,
    }

    final_h5ad = output_dir / "co2p2g_atac.h5ad"
    if verbose:
        print(f"Writing {final_h5ad}")
    adata.write_h5ad(final_h5ad, compression="gzip")

    manifest = {
        "status": "success",
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "input": str(input_path),
        "h5ad": final_h5ad.name,
        "selected_locus": {
            "chrom": str(region[0]),
            "start": int(region[1]),
            "end": int(region[2]),
        },
        "co_accessibility": {
            "n_total": int(co_total),
            "n_loops": len(co_loops),
            "cor_cutoff": float(coaccess_cor_cutoff),
            "params": _json_safe(adata.uns.get("co_accessibility_params", {})),
        },
        "peak2gene_links": {
            "n_total": int(p2g_total),
            "n_links": len(p2g_loops),
            "cor_cutoff": float(peak2gene_cor_cutoff),
            "fdr_cutoff": peak2gene_fdr_cutoff,
            "var_cutoff_atac": var_cutoff_atac,
            "var_cutoff_rna": var_cutoff_rna,
            "params": _json_safe(adata.uns.get("peak2gene_links_params", {})),
        },
        "tables": tables,
        "figures": figures,
        "warnings": warnings_list,
    }
    manifest_path = output_dir / "co2p2g_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if verbose:
        print(
            f"Co-accessibility loops: {len(co_loops)} / {co_total}; "
            f"peak2gene links: {len(p2g_loops)} / {p2g_total}"
        )
        print(f"Manifest: {manifest_path}")
        print(f"Runtime: {manifest['runtime_seconds']:.3f}s")
    return manifest


def _select_plot_region(
    adata: ad.AnnData,
    *,
    locus: str | None,
    gene_symbol: str | None,
    p2g_loops: pd.DataFrame,
    co_loops: pd.DataFrame,
    flank: int,
) -> tuple[str, int, int]:
    if locus is not None:
        return _parse_locus(locus)
    annotation = adata.uns.get("gene_annotation")
    if isinstance(annotation, dict):
        annotation = pd.DataFrame(annotation)
    if gene_symbol is not None and isinstance(annotation, pd.DataFrame):
        match = annotation.loc[
            annotation["gene_name"].astype(str).str.lower()
            == str(gene_symbol).lower()
        ]
        if match.empty:
            raise ValueError(f"Gene symbol {gene_symbol!r} not found in annotation")
        row = match.iloc[0]
        center = int(float(row["tss"]))
        return str(row["chrom"]), max(0, center - flank), center + flank

    if not p2g_loops.empty:
        ordered = p2g_loops.sort_values(
            ["correlation", "FDR"]
            if "FDR" in p2g_loops
            else ["correlation"],
            ascending=[False, True] if "FDR" in p2g_loops else [False],
            kind="stable",
        )
        row = ordered.iloc[0]
        chrom = row.get("chrom", row.get("seqnames"))
        anchors = [int(float(row["gene_tss"]))]
        if pd.notna(row.get("peak_start")):
            anchors.append(int(float(row["peak_start"])))
        if pd.notna(row.get("peak_end")):
            anchors.append(int(float(row["peak_end"])))
        padding = max(10_000, int(flank) // 4)
        return (
            str(chrom),
            max(0, min(anchors) - padding),
            max(anchors) + padding,
        )
    if not co_loops.empty:
        row = co_loops.sort_values(
            "correlation",
            ascending=False,
            kind="stable",
        ).iloc[0]
        chrom = row.get("chrom", row.get("seqnames"))
        anchors = [
            int(float(row["start"])),
            int(float(row["end"])),
        ]
        padding = max(10_000, int(flank) // 4)
        return (
            str(chrom),
            max(0, min(anchors) - padding),
            max(anchors) + padding,
        )
    if isinstance(annotation, pd.DataFrame) and not annotation.empty:
        preferred = annotation.loc[
            annotation["gene_name"].astype(str).str.upper() == "CEBPA"
        ]
        row = (preferred if not preferred.empty else annotation).iloc[0]
        center = int(float(row["tss"]))
        return str(row["chrom"]), max(0, center - flank), center + flank
    raise ValueError(
        "Unable to select a plot region; provide --locus or --gene"
    )


def _parse_locus(value: str) -> tuple[str, int, int]:
    match = re.fullmatch(
        r"\s*([^:]+):([0-9,]+)-([0-9,]+)\s*",
        str(value),
    )
    if match is None:
        raise ValueError(
            f"Invalid locus {value!r}; expected chrom:start-end"
        )
    chrom = match.group(1)
    start = int(match.group(2).replace(",", ""))
    end = int(match.group(3).replace(",", ""))
    if start < 0 or end <= start:
        raise ValueError("locus requires 0 <= start < end")
    return chrom, start, end


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _save_group_heatmap_artifacts(
    output_dir: Path,
    bundle: dict[str, Any],
) -> dict[str, str]:
    matrix_path = output_dir / "peak2gene_group_heatmap_matrices.npz"
    serializable: dict[str, np.ndarray] = {}
    for key, value in bundle.items():
        array = np.asarray(value)
        if array.dtype.kind == "O":
            array = array.astype(str)
        serializable[str(key)] = array
    np.savez_compressed(matrix_path, **serializable)

    labels_path = output_dir / "peak2gene_group_heatmap_gene_labels.csv"
    labels = pd.DataFrame(
        {
            "cluster": np.asarray(
                bundle.get("block_gene_cluster", []),
                dtype=np.int32,
            ),
            "gene": np.asarray(
                bundle.get("block_gene", []),
                dtype=str,
            ),
            "n_links": np.asarray(
                bundle.get("block_gene_n_links", []),
                dtype=np.int32,
            ),
            "max_correlation": np.asarray(
                bundle.get("block_gene_max_correlation", []),
                dtype=np.float64,
            ),
            "peakName": np.asarray(
                bundle.get("block_gene_peakName", []),
                dtype=str,
            ),
            "FDR": np.asarray(
                bundle.get("block_gene_FDR", []),
                dtype=np.float64,
            ),
        }
    )
    labels.to_csv(labels_path, index=False)
    return {
        "peak2gene_group_heatmap_matrices": matrix_path.name,
        "peak2gene_group_heatmap_gene_labels": labels_path.name,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_co2p2g(
        args.input,
        args.output_dir,
        reduced_dims=args.reduced_dims,
        gene_matrix=args.gene_matrix,
        gene_symbol=args.gene,
        locus=args.locus,
        group_by=args.groupby,
        max_dist_coaccess=args.max_dist_coaccess,
        max_dist_p2g=args.max_dist_p2g,
        k=args.k,
        knn_iteration=args.knn_iterations,
        overlap_cutoff=args.overlap_cutoff,
        lsi_cor_cutoff=args.lsi_cor_cutoff,
        coaccess_cor_cutoff=args.coaccess_cor_cutoff,
        peak2gene_cor_cutoff=args.peak2gene_cor_cutoff,
        peak2gene_fdr_cutoff=args.peak2gene_fdr_cutoff,
        var_cutoff_atac=args.var_cutoff_atac,
        var_cutoff_rna=args.var_cutoff_rna,
        heatmap_k=args.heatmap_k,
        heatmap_n_plot=args.heatmap_n_plot,
        heatmap_genes_per_block=args.heatmap_genes_per_block,
        prediction_cutoff=args.prediction_cutoff,
        scale_to=args.scale_to,
        browser_min_cells=args.browser_min_cells,
        browser_tile_size=args.browser_tile_size,
        flank=args.flank,
        include_bulk_track=args.include_bulk_track,
        figure_format=args.figure_format,
        threads=args.threads,
        seed=args.seed,
        force=args.force,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
