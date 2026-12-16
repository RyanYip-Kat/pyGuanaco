"""GTF parsing and peak-to-gene annotation for AnnData objects."""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from ._core import ValidationError, get_peak_coordinates, get_peak_labels

_GTF_ATTRIBUTE = re.compile(r'(\S+)\s+"([^"]*)"')
_GFF_ATTRIBUTE = re.compile(r"([^=;\s]+)=([^;]+)")


def load_gtf_genes(
    gtf_path: str | Path,
    *,
    features: Sequence[str] = ("gene",),
    genes: Iterable[str] | None = None,
    chromosomes: Iterable[str] | None = None,
    gene_types: Iterable[str] | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Parse gene (or other feature) records from a GTF/GFF file.

    Coordinates are converted from GTF/GFF 1-based inclusive intervals to
    0-based half-open intervals. ``tss`` is a 0-based coordinate.
    """
    path = Path(gtf_path)
    if not path.exists():
        raise FileNotFoundError(f"GTF file not found: {path}")
    feature_set = {str(feature).lower() for feature in features}
    if not feature_set:
        raise ValueError("features must contain at least one feature type")
    gene_filter = None if genes is None else {str(gene) for gene in genes}
    chrom_filter = None if chromosomes is None else {str(chrom) for chrom in chromosomes}
    type_filter = None if gene_types is None else {str(item) for item in gene_types}
    feature_tokens = tuple(
        token
        for feature in feature_set
        for token in (f"\t{feature}\t", f"\t{feature.upper()}\t")
    )

    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line or line.startswith("#"):
                continue
            if not any(token in line for token in feature_tokens):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 9:
                continue
            feature = fields[2].lower()
            if feature not in feature_set:
                continue
            chrom = fields[0]
            if chrom_filter is not None and chrom not in chrom_filter:
                continue
            try:
                start_1 = int(fields[3])
                end_1 = int(fields[4])
            except ValueError as error:
                raise ValueError(
                    f"Invalid GTF coordinates at line {line_number} of {path}"
                ) from error
            if start_1 < 1 or end_1 < start_1:
                raise ValueError(
                    f"Invalid GTF interval at line {line_number}: "
                    f"{chrom}:{start_1}-{end_1}"
                )
            attributes = _parse_attributes(fields[8])
            gene_id = (
                attributes.get("gene_id")
                or attributes.get("ID")
                or attributes.get("gene")
                or f"feature_{line_number}"
            )
            gene_name = (
                attributes.get("gene_name")
                or attributes.get("Name")
                or attributes.get("gene")
                or gene_id
            )
            gene_type = (
                attributes.get("gene_type")
                or attributes.get("gene_biotype")
                or attributes.get("biotype")
                or attributes.get("type")
                or ""
            )
            if gene_filter is not None and not (
                gene_id in gene_filter or gene_name in gene_filter
            ):
                continue
            if type_filter is not None and gene_type not in type_filter:
                continue
            start = start_1 - 1
            end = end_1
            strand = fields[6] if fields[6] in {"+", "-"} else "*"
            tss = start if strand != "-" else end - 1
            key = (gene_id, feature, chrom, start, end)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "gene_id": str(gene_id),
                    "gene_name": str(gene_name),
                    "gene_type": str(gene_type),
                    "chrom": str(chrom),
                    "start": int(start),
                    "end": int(end),
                    "strand": strand,
                    "tss": int(tss),
                    "width": int(end - start),
                    "feature": feature,
                }
            )
            if verbose and len(rows) % 10000 == 0:
                print(f"Parsed {len(rows)} GTF features from {path}")

    columns = [
        "gene_id",
        "gene_name",
        "gene_type",
        "chrom",
        "start",
        "end",
        "strand",
        "tss",
        "width",
        "feature",
    ]
    return pd.DataFrame(rows, columns=columns)


def attach_gene_annotation(
    adata: ad.AnnData,
    gtf_path: str | Path | None = None,
    *,
    genes: pd.DataFrame | None = None,
    genome_fasta: str | Path | None = None,
    force: bool = False,
) -> ad.AnnData:
    """Attach gene/TSS annotations and genome paths to ``adata.uns``."""
    if (
        not force
        and genes is None
        and gtf_path is None
        and isinstance(adata.uns.get("gene_annotation"), pd.DataFrame)
    ):
        return adata

    resolved_path = gtf_path
    if resolved_path is None:
        genome = adata.uns.get("genome", {})
        if isinstance(genome, dict):
            resolved_path = genome.get("gtf")
        if resolved_path is None:
            resolved_path = adata.uns.get("gtf")

    if genes is None:
        if resolved_path is None:
            raise ValidationError(
                "gtf_path is required when gene annotations are not already attached"
            )
        genes = load_gtf_genes(resolved_path)
    if not isinstance(genes, pd.DataFrame):
        raise TypeError("genes must be a pandas DataFrame")

    adata.uns["gene_annotation"] = genes.copy()
    genome = dict(adata.uns.get("genome", {}))
    if resolved_path is not None:
        genome["gtf"] = str(resolved_path)
    if genome_fasta is not None:
        genome["fasta"] = str(genome_fasta)
    if genome:
        adata.uns["genome"] = genome
    return adata


def get_gene_annotation(
    adata: ad.AnnData,
    gtf_path: str | Path | None = None,
    *,
    force_reload: bool = False,
) -> pd.DataFrame:
    """Return attached gene annotation, loading it from GTF if necessary."""
    if not force_reload:
        existing = adata.uns.get("gene_annotation")
        if isinstance(existing, pd.DataFrame):
            return existing
        if isinstance(existing, dict):
            return pd.DataFrame(existing)
    resolved = gtf_path
    if resolved is None:
        genome = adata.uns.get("genome", {})
        if isinstance(genome, dict):
            resolved = genome.get("gtf")
    genes = load_gtf_genes(resolved) if resolved is not None else None
    if genes is None:
        raise ValidationError(
            "No gene annotation is available. Call attach_gene_annotation() first."
        )
    adata.uns["gene_annotation"] = genes
    return genes


def annotate_peaks_with_genes(
    adata: ad.AnnData,
    gtf_path: str | Path | None = None,
    *,
    max_dist: int = 250_000,
    peak_coordinates: Any | None = None,
    genes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return all peak–gene pairs whose peak summit is within ``max_dist`` of a TSS."""
    if max_dist < 0:
        raise ValueError("max_dist must be non-negative")
    coordinates = get_peak_coordinates(adata, peak_coordinates)
    peak_labels = get_peak_labels(coordinates)
    gene_table = (
        genes.copy()
        if genes is not None
        else get_gene_annotation(adata, gtf_path)
    )
    required = {"chrom", "start", "end", "tss", "gene_id", "gene_name"}
    missing = required - set(gene_table.columns)
    if missing:
        raise ValidationError(
            f"Gene annotation is missing columns: {sorted(missing)}"
        )

    peaks = pd.DataFrame(
        {
            "peak_idx": np.arange(adata.n_vars, dtype=np.int64),
            "peak_name": peak_labels.to_numpy(),
            "chrom": coordinates["chrom"].to_numpy(),
            "peak_start": coordinates["start"].to_numpy(),
            "peak_end": coordinates["end"].to_numpy(),
            "summit": (
                coordinates["start"].to_numpy(dtype=np.int64)
                + coordinates["end"].to_numpy(dtype=np.int64)
            )
            // 2,
        }
    )
    rows: list[pd.DataFrame] = []
    for chrom, gene_group in gene_table.groupby("chrom", sort=False):
        peak_group = peaks.loc[peaks["chrom"] == chrom]
        if peak_group.empty:
            continue
        peak_summits = peak_group["summit"].to_numpy(dtype=np.int64)
        for gene_idx, gene in gene_group.iterrows():
            distances = np.abs(peak_summits - int(gene["tss"]))
            within = np.flatnonzero(distances <= max_dist)
            if within.size == 0:
                continue
            selected = peak_group.iloc[within]
            rows.append(
                pd.DataFrame(
                    {
                        "chrom": chrom,
                        "peak_idx": selected["peak_idx"].to_numpy(dtype=np.int64),
                        "gene_idx": int(gene_idx),
                        "peakName": selected["peak_name"].to_numpy(),
                        "geneName": str(gene["gene_name"]),
                        "gene_id": str(gene["gene_id"]),
                        "peak_start": selected["peak_start"].to_numpy(dtype=np.int64),
                        "peak_end": selected["peak_end"].to_numpy(dtype=np.int64),
                        "gene_tss": int(gene["tss"]),
                        "distance": distances[within].astype(np.int64),
                    }
                )
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "chrom",
                "peak_idx",
                "gene_idx",
                "peakName",
                "geneName",
                "gene_id",
                "peak_start",
                "peak_end",
                "gene_tss",
                "distance",
            ]
        )
    return pd.concat(rows, ignore_index=True).sort_values(
        ["chrom", "distance", "peak_idx", "gene_idx"]
    )


def annotate_peak_genes(
    adata: ad.AnnData,
    peaks: Sequence[str] | pd.Series | None = None,
    *,
    max_dist: int = 100_000,
    max_genes: int = 3,
    promoter_upstream: int = 2_000,
    promoter_downstream: int = 2_000,
    gene_types: Sequence[str] | None = None,
    gtf_path: str | Path | None = None,
    fallback_nearest: bool = True,
) -> pd.DataFrame:
    """Map peak intervals to overlapping or nearby gene symbols.

    Genes whose body or promoter overlaps the peak are preferred. If no gene
    overlaps, nearby genes within ``max_dist`` of the peak summit are returned,
    ordered by TSS distance. Multiple symbols are separated by ``;``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if max_dist < 0 or max_genes < 1:
        raise ValueError("max_dist must be >= 0 and max_genes must be positive")
    if promoter_upstream < 0 or promoter_downstream < 0:
        raise ValueError("promoter lengths must be non-negative")

    if peaks is None:
        peak_names = adata.var_names.astype(str).tolist()
    elif isinstance(peaks, pd.Series):
        peak_names = peaks.astype(str).tolist()
    else:
        peak_names = [str(value) for value in peaks]

    peak_coordinates = _resolve_peak_intervals(adata, peak_names)
    genes = (
        get_gene_annotation(adata, gtf_path).copy()
        if gtf_path is not None or "gene_annotation" in adata.uns
        else pd.DataFrame()
    )
    if genes.empty:
        if (
            fallback_nearest
            and "nearest_gene" in adata.var.columns
        ):
            var = adata.var.reindex(peak_names)
            fallback = _fallback_gene_names(var["nearest_gene"]).tolist()
            distance = (
                pd.to_numeric(var["gene_distance"], errors="coerce").to_numpy(
                    dtype=float
                )
                if "gene_distance" in var
                else np.full(len(peak_names), np.nan, dtype=float)
            )
            return pd.DataFrame(
                {
                    "peak": peak_names,
                    "gene": fallback,
                    "nearest_gene": fallback,
                    "gene_distance": distance,
                    "n_genes": np.zeros(len(peak_names), dtype=int),
                }
            )
        raise ValidationError(
            "No gene annotation is available. Call attach_gene_annotation() first."
        )

    required = {"chrom", "start", "end", "tss", "gene_name"}
    missing = required - set(genes.columns)
    if missing:
        raise ValidationError(
            f"Gene annotation is missing columns: {sorted(missing)}"
        )
    if gene_types is not None and "gene_type" in genes.columns:
        requested_types = {str(value) for value in gene_types}
        genes = genes.loc[genes["gene_type"].astype(str).isin(requested_types)]
    genes = genes.reset_index(drop=True)
    if genes.empty:
        raise ValidationError("No genes remain after gene_types filtering")

    gene_chroms = genes["chrom"].astype(str)
    gene_starts = pd.to_numeric(genes["start"], errors="coerce").fillna(0).to_numpy(
        dtype=np.int64
    )
    gene_ends = pd.to_numeric(genes["end"], errors="coerce").fillna(0).to_numpy(
        dtype=np.int64
    )
    gene_tss = pd.to_numeric(genes["tss"], errors="coerce").fillna(0).to_numpy(
        dtype=np.int64
    )
    gene_names = genes["gene_name"].astype(str).to_numpy()
    strands = (
        genes["strand"].astype(str).to_numpy()
        if "strand" in genes.columns
        else np.full(len(genes), "*", dtype=str)
    )
    promoter_start = np.where(
        strands == "-",
        gene_tss - int(promoter_downstream),
        gene_tss - int(promoter_upstream),
    )
    promoter_end = np.where(
        strands == "-",
        gene_tss + int(promoter_upstream),
        gene_tss + int(promoter_downstream),
    )
    expanded_start = np.minimum(gene_starts, promoter_start)
    expanded_end = np.maximum(gene_ends, promoter_end)

    by_chrom: dict[str, list[int]] = {}
    for index, chrom in enumerate(gene_chroms):
        by_chrom.setdefault(chrom, []).append(index)
    var = adata.var.reindex(peak_names)
    fallback_names = (
        _fallback_gene_names(var["nearest_gene"])
        if "nearest_gene" in var
        else np.full(len(peak_names), "", dtype=str)
    )
    fallback_distances = (
        pd.to_numeric(var["gene_distance"], errors="coerce").to_numpy(dtype=float)
        if "gene_distance" in var
        else np.full(len(peak_names), np.nan, dtype=float)
    )

    rows: list[dict[str, Any]] = []
    for peak_index, peak_name in enumerate(peak_names):
        chrom, peak_start, peak_end = peak_coordinates[peak_index]
        summit = (peak_start + peak_end) // 2
        gene_indices = by_chrom.get(chrom, [])
        selected: list[int] = []
        if gene_indices:
            local = np.asarray(gene_indices, dtype=np.int64)
            overlaps = (
                (expanded_start[local] < peak_end)
                & (expanded_end[local] > peak_start)
            )
            if np.any(overlaps):
                candidates = local[overlaps]
                distances = np.abs(gene_tss[candidates] - summit)
                order = np.lexsort((gene_names[candidates], distances))
                selected = candidates[order][: int(max_genes)].tolist()
            else:
                distances_all = np.abs(gene_tss[local] - summit)
                within = distances_all <= int(max_dist)
                if np.any(within):
                    candidates = local[within]
                    distances = distances_all[within]
                    order = np.lexsort((gene_names[candidates], distances))
                    selected = candidates[order][: int(max_genes)].tolist()

        if selected:
            selected_names = [str(gene_names[index]) for index in selected]
            nearest = selected_names[0]
            nearest_distance = float(abs(gene_tss[selected[0]] - summit))
            gene_text = ";".join(selected_names)
            n_genes = len(selected_names)
        else:
            fallback = str(fallback_names[peak_index]) if fallback_nearest else ""
            gene_text = fallback
            nearest = fallback
            nearest_distance = float(fallback_distances[peak_index])
            n_genes = 0
        rows.append(
            {
                "peak": peak_name,
                "gene": gene_text,
                "nearest_gene": nearest,
                "gene_distance": nearest_distance,
                "n_genes": n_genes,
            }
        )
    return pd.DataFrame(rows)


def _fallback_gene_names(series: pd.Series) -> np.ndarray:
    """Convert categorical/string gene annotations to plain fallback strings."""
    return (
        series.astype("string")
        .fillna("")
        .astype(str)
        .to_numpy(dtype=object)
    )


def annotate_peak_table(
    adata: ad.AnnData,
    table: pd.DataFrame,
    *,
    peak_column: str = "name",
    gene_column: str = "gene",
    max_dist: int = 100_000,
    max_genes: int = 3,
    promoter_upstream: int = 2_000,
    promoter_downstream: int = 2_000,
    gene_types: Sequence[str] | None = None,
    gtf_path: str | Path | None = None,
    fallback_nearest: bool = True,
) -> pd.DataFrame:
    """Return a copy of a peak table with a gene-symbol column added."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame")
    if peak_column not in table.columns:
        raise KeyError(f"Peak column {peak_column!r} not found in table")
    annotation = annotate_peak_genes(
        adata,
        table[peak_column].astype(str).tolist(),
        max_dist=max_dist,
        max_genes=max_genes,
        promoter_upstream=promoter_upstream,
        promoter_downstream=promoter_downstream,
        gene_types=gene_types,
        gtf_path=gtf_path,
        fallback_nearest=fallback_nearest,
    )
    output = table.copy()
    if gene_column in output.columns:
        output[gene_column] = annotation["gene"].to_numpy()
        return output
    position = output.columns.get_loc(peak_column) + 1
    output.insert(position, gene_column, annotation["gene"].to_numpy())
    return output


def _resolve_peak_intervals(
    adata: ad.AnnData,
    peak_names: Sequence[str],
) -> list[tuple[str, int, int]]:
    var_index = adata.var_names.astype(str)
    lookup = {name: index for index, name in enumerate(var_index)}
    coordinates: list[tuple[str, int, int]] = []
    for peak in peak_names:
        match = re.match(r"^\s*(.+?):([\d,]+)-([\d,]+)\s*$", str(peak))
        if match is not None:
            chrom = match.group(1)
            start = int(match.group(2).replace(",", ""))
            end = int(match.group(3).replace(",", ""))
            if start < 0 or end <= start:
                raise ValueError(f"Invalid peak interval: {peak!r}")
            coordinates.append((chrom, start, end))
            continue
        if peak in lookup:
            row = adata.var.iloc[lookup[peak]]
            chrom_column = next(
                (
                    column
                    for column in ("chrom", "chromosome", "seqnames")
                    if column in adata.var.columns
                ),
                None,
            )
            if chrom_column is None or "start" not in adata.var or "end" not in adata.var:
                raise ValueError("AnnData.var has no peak coordinate columns")
            coordinates.append(
                (
                    str(row[chrom_column]),
                    int(row["start"]),
                    int(row["end"]),
                )
            )
            continue
        raise KeyError(f"Peak {peak!r} is not a parseable coordinate or AnnData peak")
    return coordinates


def _parse_attributes(value: str) -> dict[str, str]:
    if '"' in value:
        return {
            key: raw_value
            for key, raw_value in _GTF_ATTRIBUTE.findall(value)
        }
    return {
        key: raw_value.strip().strip('"')
        for key, raw_value in _GFF_ATTRIBUTE.findall(value)
    }
