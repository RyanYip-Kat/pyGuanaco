"""ArchR-aligned scATAC quality-control metrics and filtering."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import current_process, get_context
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..footprinting._fragments import (
    iter_fragment_chunks,
    open_fragment_index,
)
from ..utils.genomic import GenomicRange

ATAC_QC_METRICS = (
    "nFrags",
    "nPeaks",
    "nCounts",
    "TSSEnrichment",
    "ReadsInTSS",
    "nMonoFrags",
    "nDiFrags",
    "nMultiFrags",
    "NucleosomeRatio",
    "ReadsInPromoter",
    "PromoterRatio",
    "ReadsInBlacklist",
    "BlacklistRatio",
)

_IntervalIndex = dict[str, tuple[np.ndarray, np.ndarray]]


@dataclass
class _FragmentQCResult:
    nFrags: np.ndarray
    nMonoFrags: np.ndarray
    nDiFrags: np.ndarray
    nMultiFrags: np.ndarray
    reads_in_tss: np.ndarray | None
    reads_in_flank: np.ndarray | None
    reads_in_promoter: np.ndarray | None
    reads_in_blacklist: np.ndarray | None
    matched_rows: int


def add_atac_qc_metrics(
    adata: ad.AnnData,
    *,
    fragments_path: str | Path | None = None,
    gene_annotation: pd.DataFrame | Mapping[str, Any] | None = None,
    blacklist: str
    | Path
    | pd.DataFrame
    | Mapping[str, Any]
    | Sequence[GenomicRange | tuple[str, int, int]]
    | None = None,
    nuc_length: int = 147,
    tss_window: int = 101,
    tss_flank: int = 2_000,
    tss_norm: int = 100,
    min_norm: float = 0.2,
    promoter_upstream: int = 2_000,
    promoter_downstream: int = 100,
    chunk_size: int = 1_000_000,
    threads: int | None = None,
    verbose: bool = True,
) -> ad.AnnData:
    """Compute ArchR-aligned per-cell ATAC QC metrics in ``adata.obs``.

    Fragment files are processed in a single streaming pass. TSS enrichment is
    computed from fragment endpoints in a centered TSS window versus both
    flanking normalization windows, matching ArchR's
    ``.fastTSSEnrichment()``. Fragment lengths are classified around
    ``nuc_length``, and promoter/blacklist ratios use fragment endpoints in the
    same way as ArchR ``ReadsInPromoter`` and ``ReadsInBlacklist``. When a
    Tabix index is present on POSIX systems, ``threads`` controls parallel
    worker processes; otherwise the file is scanned sequentially.
    """
    _require_mutable_anndata(adata)
    del verbose
    _validate_metric_parameters(
        nuc_length=nuc_length,
        tss_window=tss_window,
        tss_flank=tss_flank,
        tss_norm=tss_norm,
        min_norm=min_norm,
        promoter_upstream=promoter_upstream,
        promoter_downstream=promoter_downstream,
        chunk_size=chunk_size,
    )
    if threads is not None and int(threads) < 1:
        raise ValueError("threads must be positive or None")
    resolved_threads = (
        int(threads)
        if threads is not None
        else min(4, os.cpu_count() or 1)
    )

    metric_sources: dict[str, str] = {}
    missing_metrics: list[str] = []

    _add_matrix_counts(adata, metric_sources)

    resolved_fragments = _resolve_fragments_path(adata, fragments_path)
    annotation, annotation_source = _resolve_gene_annotation(
        adata,
        gene_annotation,
    )
    resolved_blacklist, blacklist_source = _resolve_blacklist(adata, blacklist)

    n_frags: np.ndarray | None = None

    if resolved_fragments is not None:
        window_index, flank_index = _build_tss_indices(
            annotation,
            tss_window=tss_window,
            tss_flank=tss_flank,
            tss_norm=tss_norm,
        )
        promoter_index = _build_promoter_index(
            annotation,
            upstream=promoter_upstream,
            downstream=promoter_downstream,
        )
        blacklist_index = (
            _build_blacklist_index(resolved_blacklist)
            if resolved_blacklist is not None
            else None
        )
        scan = _scan_fragments(
            adata,
            resolved_fragments,
            window_index=window_index,
            flank_index=flank_index,
            promoter_index=promoter_index,
            blacklist_index=blacklist_index,
            nuc_length=int(nuc_length),
            chunk_size=int(chunk_size),
            threads=resolved_threads,
        )
        if scan.matched_rows == 0:
            raise ValueError(
                "No fragments matched AnnData observation names in "
                f"{resolved_fragments}"
            )

        n_frags = scan.nFrags
        adata.obs["nFrags"] = n_frags.astype(np.int64)
        metric_sources["nFrags"] = "fragments"

        adata.obs["nMonoFrags"] = scan.nMonoFrags.astype(np.int64)
        adata.obs["nDiFrags"] = scan.nDiFrags.astype(np.int64)
        adata.obs["nMultiFrags"] = scan.nMultiFrags.astype(np.int64)
        mono = scan.nMonoFrags.astype(np.float64)
        multi_nucleosome = (scan.nDiFrags + scan.nMultiFrags).astype(
            np.float64
        )
        adata.obs["NucleosomeRatio"] = _safe_divide(
            multi_nucleosome,
            mono,
            denominator_nonzero=mono > 0,
        )
        for metric in (
            "nMonoFrags",
            "nDiFrags",
            "nMultiFrags",
            "NucleosomeRatio",
        ):
            metric_sources[metric] = "fragments"

        if scan.reads_in_tss is not None and scan.reads_in_flank is not None:
            adata.obs["ReadsInTSS"] = scan.reads_in_tss.astype(np.int64)
            center_per_bp = scan.reads_in_tss.astype(np.float64) / float(
                tss_window
            )
            flank_per_norm = scan.reads_in_flank.astype(np.float64) / float(
                tss_norm
            )
            enrichment = 2.0 * center_per_bp / np.maximum(
                flank_per_norm,
                float(min_norm),
            )
            adata.obs["TSSEnrichment"] = np.round(
                enrichment,
                3,
            ).astype(np.float64)
            metric_sources["ReadsInTSS"] = "fragments+gene_annotation"
            metric_sources["TSSEnrichment"] = (
                "fragments+gene_annotation"
            )
        else:
            missing_metrics.extend(["ReadsInTSS", "TSSEnrichment"])

        if scan.reads_in_promoter is not None:
            adata.obs["ReadsInPromoter"] = scan.reads_in_promoter.astype(
                np.int64
            )
            adata.obs["PromoterRatio"] = _safe_divide(
                scan.reads_in_promoter.astype(np.float64),
                2.0 * n_frags.astype(np.float64),
                denominator_nonzero=n_frags > 0,
            )
            metric_sources["ReadsInPromoter"] = (
                "fragments+gene_annotation"
            )
            metric_sources["PromoterRatio"] = (
                "fragments+gene_annotation"
            )
        else:
            missing_metrics.append("ReadsInPromoter")

        if scan.reads_in_blacklist is not None:
            adata.obs["ReadsInBlacklist"] = (
                scan.reads_in_blacklist.astype(np.int64)
            )
            adata.obs["BlacklistRatio"] = _safe_divide(
                scan.reads_in_blacklist.astype(np.float64),
                2.0 * n_frags.astype(np.float64),
                denominator_nonzero=n_frags > 0,
            )
            metric_sources["ReadsInBlacklist"] = "fragments+blacklist"
            metric_sources["BlacklistRatio"] = "fragments+blacklist"
        else:
            missing_metrics.append("ReadsInBlacklist")
    else:
        if "n_fragments" in adata.obs:
            n_frags = (
                pd.to_numeric(adata.obs["n_fragments"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=np.int64)
            )
            adata.obs["nFrags"] = n_frags
            metric_sources["nFrags"] = "obs:n_fragments"
        else:
            missing_metrics.append("nFrags")
        missing_metrics.extend(
            [
                "ReadsInTSS",
                "TSSEnrichment",
                "nMonoFrags",
                "nDiFrags",
                "nMultiFrags",
                "NucleosomeRatio",
            ]
        )

    if "PromoterRatio" not in adata.obs:
        if (
            "promoter_region_fragments" in adata.obs
            and n_frags is not None
        ):
            adata.obs["PromoterRatio"] = _fragment_fraction(
                adata.obs["promoter_region_fragments"],
                n_frags,
            )
            metric_sources["PromoterRatio"] = (
                "cellranger:promoter_region_fragments"
            )
        else:
            missing_metrics.append("PromoterRatio")

    if "BlacklistRatio" not in adata.obs:
        if (
            "blacklist_region_fragments" in adata.obs
            and n_frags is not None
        ):
            adata.obs["BlacklistRatio"] = _fragment_fraction(
                adata.obs["blacklist_region_fragments"],
                n_frags,
            )
            metric_sources["BlacklistRatio"] = (
                "cellranger:blacklist_region_fragments"
            )
        else:
            missing_metrics.append("BlacklistRatio")

    for metric in ATAC_QC_METRICS:
        if metric not in metric_sources and metric not in missing_metrics:
            missing_metrics.append(metric)

    adata.uns["ATAC_QC"] = {
        "params": {
            "nuc_length": int(nuc_length),
            "tss_window": int(tss_window),
            "tss_flank": int(tss_flank),
            "tss_norm": int(tss_norm),
            "min_norm": float(min_norm),
            "promoter_upstream": int(promoter_upstream),
            "promoter_downstream": int(promoter_downstream),
            "threads": int(resolved_threads),
        },
        "sources": {
            "fragments_path": (
                str(resolved_fragments)
                if resolved_fragments is not None
                else ""
            ),
            "gene_annotation": annotation_source,
            "blacklist": blacklist_source,
        },
        "metric_sources": metric_sources,
        "missing_metrics": np.asarray(
            sorted(set(missing_metrics)),
            dtype=str,
        ),
    }
    return adata


def get_atac_qc_metrics(
    adata: ad.AnnData,
    *,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return available ATAC QC metrics and optional PassQC annotations."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    available = [
        metric for metric in ATAC_QC_METRICS if metric in adata.obs
    ]
    available.extend(
        column
        for column in ("PassQC", "QCReason")
        if column in adata.obs
    )
    if columns is None:
        return adata.obs.loc[:, available].copy()
    requested = [str(column) for column in columns]
    missing = [column for column in requested if column not in adata.obs]
    if missing:
        raise KeyError(
            "Requested QC columns are not available: "
            f"{missing}; available: {available}"
        )
    return adata.obs.loc[:, requested].copy()


def flag_atac_qc(
    adata: ad.AnnData,
    *,
    min_tss: float | None = 4.0,
    min_frags: int | None = 1_000,
    max_frags: int | None = 100_000,
    min_peaks: int | None = None,
    max_nucleosome_ratio: float | None = None,
    max_blacklist_ratio: float | None = None,
    pass_col: str = "PassQC",
    reason_col: str = "QCReason",
) -> ad.AnnData:
    """Add ArchR-style QC pass/fail flags and deterministic failure reasons."""
    _require_mutable_anndata(adata)
    thresholds = _active_thresholds(
        min_tss=min_tss,
        min_frags=min_frags,
        max_frags=max_frags,
        min_peaks=min_peaks,
        max_nucleosome_ratio=max_nucleosome_ratio,
        max_blacklist_ratio=max_blacklist_ratio,
    )
    rules = _threshold_rules(thresholds)

    n_cells = adata.n_obs
    pass_mask = np.ones(n_cells, dtype=bool)
    failure_masks: list[tuple[str, np.ndarray]] = []
    missing_masks: dict[str, np.ndarray] = {}

    for metric, operation, threshold, reason_code in rules:
        if metric not in adata.obs:
            raise ValueError(
                f"{metric!r} is unavailable in adata.obs. "
                "Run add_atac_qc_metrics() first."
            )
        values = (
            pd.to_numeric(adata.obs[metric], errors="coerce")
            .to_numpy(dtype=np.float64)
        )
        finite = np.isfinite(values)
        if not np.all(finite):
            missing_masks[metric] = missing_masks.get(
                metric,
                np.zeros(n_cells, dtype=bool),
            ) | ~finite
        if operation == "min":
            satisfied = finite & (values >= float(threshold))
            failed = finite & (values < float(threshold))
        else:
            satisfied = finite & (values <= float(threshold))
            failed = finite & (values > float(threshold))
        pass_mask &= satisfied
        failure_masks.append((reason_code, failed))

    reasons: list[str] = []
    for index in range(n_cells):
        items = [
            f"missing_{metric}"
            for metric, missing_mask in missing_masks.items()
            if bool(missing_mask[index])
        ]
        items.extend(
            reason_code
            for reason_code, failure_mask in failure_masks
            if bool(failure_mask[index])
        )
        reasons.append("; ".join(items) if items else "Pass")

    adata.obs[pass_col] = pass_mask
    adata.obs[reason_col] = pd.Categorical(reasons)

    reason_counts: dict[str, int] = {}
    for reason in reasons:
        if reason == "Pass":
            continue
        for code in reason.split("; "):
            reason_counts[code] = reason_counts.get(code, 0) + 1

    n_pass = int(pass_mask.sum())
    meta = adata.uns.get("ATAC_QC")
    if not isinstance(meta, dict):
        meta = {}
    meta["thresholds"] = thresholds
    meta["flagging"] = {
        "n_cells": int(n_cells),
        "n_pass": n_pass,
        "n_fail": int(n_cells - n_pass),
        "pass_rate": float(n_pass / n_cells) if n_cells else 0.0,
        "reason_counts": reason_counts,
    }
    adata.uns["ATAC_QC"] = meta
    return adata


def filter_atac_qc(
    adata: ad.AnnData,
    *,
    min_tss: float | None = 4.0,
    min_frags: int | None = 1_000,
    max_frags: int | None = 100_000,
    min_peaks: int | None = None,
    max_nucleosome_ratio: float | None = None,
    max_blacklist_ratio: float | None = None,
    pass_col: str = "PassQC",
    reason_col: str = "QCReason",
    return_mask: bool = False,
) -> ad.AnnData | np.ndarray:
    """Filter cells using ATAC QC thresholds and return a passing AnnData copy."""
    flagged = flag_atac_qc(
        adata,
        min_tss=min_tss,
        min_frags=min_frags,
        max_frags=max_frags,
        min_peaks=min_peaks,
        max_nucleosome_ratio=max_nucleosome_ratio,
        max_blacklist_ratio=max_blacklist_ratio,
        pass_col=pass_col,
        reason_col=reason_col,
    )
    mask = flagged.obs[pass_col].to_numpy(dtype=bool)
    if return_mask:
        return mask
    n_before = int(adata.n_obs)
    n_after = int(mask.sum())
    if n_after == 0:
        raise ValueError(
            "No cells passed the requested ATAC QC thresholds"
        )

    filtered = flagged[mask].copy()
    meta = filtered.uns.get("ATAC_QC")
    if not isinstance(meta, dict):
        meta = {}
    reason_counts = dict(meta.get("flagging", {}).get("reason_counts", {}))
    meta["filter"] = {
        "n_before": n_before,
        "n_after": n_after,
        "n_removed": int(n_before - n_after),
        "reason_counts": reason_counts,
    }
    filtered.uns["ATAC_QC"] = meta
    return filtered


def summarize_atac_qc(
    adata: ad.AnnData,
    *,
    group_by: str | None = None,
    pass_col: str = "PassQC",
    reason_col: str = "QCReason",
) -> pd.DataFrame:
    """Summarize pass rate, median metrics, and failure reasons by group."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if group_by is not None and group_by not in adata.obs:
        raise KeyError(
            f"group_by column {group_by!r} not found in adata.obs"
        )

    metrics = [
        metric for metric in ATAC_QC_METRICS if metric in adata.obs
    ]
    if group_by is None:
        groups: list[Any] = ["All cells"]
        group_values = np.full(adata.n_obs, "All cells", dtype=object)
    else:
        observed = adata.obs[group_by].dropna()
        groups = sorted(
            pd.unique(observed).tolist(),
            key=_natural_sort_key,
        )
        group_values = adata.obs[group_by].astype(object).to_numpy()

    has_pass = pass_col in adata.obs
    pass_values = (
        adata.obs[pass_col].fillna(False).to_numpy(dtype=bool)
        if has_pass
        else None
    )
    reason_values = (
        adata.obs[reason_col].astype(str).to_numpy()
        if reason_col in adata.obs
        else np.full(adata.n_obs, "Pass", dtype=object)
    )
    all_reasons = sorted(
        {
            code
            for reason in reason_values
            if reason != "Pass"
            for code in str(reason).split("; ")
            if code
        }
    )

    rows: list[dict[str, Any]] = []
    for group in groups:
        mask = group_values == group
        row: dict[str, Any] = {
            "group": group,
            "n_cells": int(mask.sum()),
        }
        if pass_values is not None:
            n_pass = int(pass_values[mask].sum())
            row["n_pass"] = n_pass
            row["n_fail"] = int(mask.sum() - n_pass)
            row["pass_rate"] = (
                float(n_pass / int(mask.sum())) if int(mask.sum()) else 0.0
            )
        for metric in metrics:
            row[f"{metric}_median"] = float(
                pd.to_numeric(
                    adata.obs.loc[mask, metric],
                    errors="coerce",
                ).median()
            )
        group_reasons = reason_values[mask]
        for code in all_reasons:
            row[f"fail_{code}"] = int(
                sum(
                    code in str(reason).split("; ")
                    for reason in group_reasons
                    if reason != "Pass"
                )
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _validate_metric_parameters(
    *,
    nuc_length: int,
    tss_window: int,
    tss_flank: int,
    tss_norm: int,
    min_norm: float,
    promoter_upstream: int,
    promoter_downstream: int,
    chunk_size: int,
) -> None:
    if nuc_length < 1:
        raise ValueError("nuc_length must be positive")
    if tss_window < 1:
        raise ValueError("tss_window must be positive")
    if tss_flank < 1 or tss_norm < 1 or tss_norm > tss_flank:
        raise ValueError(
            "Require 1 <= tss_norm <= tss_flank and tss_flank > 0"
        )
    if not np.isfinite(min_norm) or min_norm <= 0:
        raise ValueError("min_norm must be a positive finite value")
    if promoter_upstream < 0 or promoter_downstream < 0:
        raise ValueError("promoter region lengths must be non-negative")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")


def _require_mutable_anndata(adata: ad.AnnData) -> None:
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if adata.isbacked:
        raise ValueError(
            "ATAC QC requires an in-memory AnnData object; "
            "materialize a backed object first"
        )


def _add_matrix_counts(
    adata: ad.AnnData,
    metric_sources: dict[str, str],
) -> None:
    if "n_peaks" in adata.obs:
        adata.obs["nPeaks"] = (
            pd.to_numeric(adata.obs["n_peaks"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int64)
        )
        metric_sources["nPeaks"] = "obs:n_peaks"
    if "n_counts" in adata.obs:
        adata.obs["nCounts"] = (
            pd.to_numeric(adata.obs["n_counts"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int64)
        )
        metric_sources["nCounts"] = "obs:n_counts"
    if "nPeaks" in adata.obs and "nCounts" in adata.obs:
        return

    if sparse.issparse(adata.X):
        counts = np.asarray(adata.X.sum(axis=1)).ravel()
        peaks = np.asarray(adata.X.getnnz(axis=1)).ravel()
    else:
        matrix = np.asarray(adata.X)
        counts = np.sum(matrix, axis=1)
        peaks = np.count_nonzero(matrix, axis=1)
    if "nCounts" not in adata.obs:
        adata.obs["nCounts"] = counts.astype(np.int64)
        metric_sources["nCounts"] = "X:sum"
    if "nPeaks" not in adata.obs:
        adata.obs["nPeaks"] = peaks.astype(np.int64)
        metric_sources["nPeaks"] = "X:nonzero"


def _resolve_fragments_path(
    adata: ad.AnnData,
    fragments_path: str | Path | None,
) -> Path | None:
    candidate: Any = fragments_path
    if candidate is None:
        candidate = adata.uns.get("fragments_path")
    if candidate is None:
        genome = adata.uns.get("genome")
        if isinstance(genome, Mapping):
            candidate = genome.get("fragments_path", genome.get("fragments"))
    if candidate is None:
        return None
    path = Path(str(candidate)).expanduser()
    if not path.exists():
        if fragments_path is not None:
            raise FileNotFoundError(f"Fragments file not found: {path}")
        return None
    return path


def _resolve_gene_annotation(
    adata: ad.AnnData,
    gene_annotation: pd.DataFrame | Mapping[str, Any] | None,
) -> tuple[pd.DataFrame | None, str]:
    source = "provided"
    table: Any = gene_annotation
    if table is None:
        table = adata.uns.get("gene_annotation")
        source = "uns:gene_annotation"
    if table is None:
        genome = adata.uns.get("genome")
        if isinstance(genome, Mapping):
            table = genome.get("genes", genome.get("gene_annotation"))
            source = "uns:genome:genes"
    if table is None:
        return None, "unavailable"
    frame = table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    if frame.empty:
        return None, "unavailable"

    chrom_column = next(
        (
            column
            for column in ("chrom", "seqnames", "chromosome")
            if column in frame.columns
        ),
        None,
    )
    if chrom_column is None:
        raise ValueError("Gene annotation has no chromosome column")
    if "tss" in frame:
        tss = pd.to_numeric(frame["tss"], errors="coerce")
    elif {"start", "end"} <= set(frame.columns):
        starts = pd.to_numeric(frame["start"], errors="coerce")
        ends = pd.to_numeric(frame["end"], errors="coerce")
        if "strand" in frame:
            is_minus = frame["strand"].astype(str) == "-"
            tss = pd.Series(
                np.where(is_minus, ends - 1, starts),
                index=frame.index,
            )
        else:
            tss = starts
    else:
        raise ValueError(
            "Gene annotation must contain tss or start/end columns"
        )

    result = pd.DataFrame(
        {
            "chrom": frame[chrom_column].astype(str).to_numpy(),
            "tss": tss.to_numpy(dtype=float),
        }
    )
    if "strand" in frame:
        result["strand"] = frame["strand"].astype(str).to_numpy()
    else:
        result["strand"] = "*"
    result = result.loc[
        result["chrom"].str.len().gt(0)
        & np.isfinite(result["tss"].to_numpy(dtype=float))
    ].copy()
    result["tss"] = result["tss"].astype(np.int64)
    return result, source


def _build_tss_indices(
    annotation: pd.DataFrame | None,
    *,
    tss_window: int,
    tss_flank: int,
    tss_norm: int,
) -> tuple[_IntervalIndex, _IntervalIndex]:
    if annotation is None:
        return {}, {}
    center_starts: dict[str, list[np.ndarray]] = {}
    center_ends: dict[str, list[np.ndarray]] = {}
    flank_starts: dict[str, list[np.ndarray]] = {}
    flank_ends: dict[str, list[np.ndarray]] = {}
    left = int(tss_window) // 2
    right = int(tss_window) - left
    for chrom, block in annotation.groupby("chrom", sort=False):
        tss = np.unique(block["tss"].to_numpy(dtype=np.int64))
        if tss.size == 0:
            continue
        center_start = tss - left
        center_end = tss + right
        negative_start = tss - int(tss_flank)
        negative_end = negative_start + int(tss_norm)
        positive_start = tss + int(tss_flank) - int(tss_norm) + 1
        positive_end = tss + int(tss_flank) + 1
        center_starts[str(chrom)] = [center_start]
        center_ends[str(chrom)] = [center_end]
        flank_starts[str(chrom)] = [
            np.concatenate([negative_start, positive_start])
        ]
        flank_ends[str(chrom)] = [
            np.concatenate([negative_end, positive_end])
        ]
    return (
        _freeze_interval_index(center_starts, center_ends),
        _freeze_interval_index(flank_starts, flank_ends),
    )


def _build_promoter_index(
    annotation: pd.DataFrame | None,
    *,
    upstream: int,
    downstream: int,
) -> _IntervalIndex:
    if annotation is None:
        return {}
    starts_by_chrom: dict[str, list[np.ndarray]] = {}
    ends_by_chrom: dict[str, list[np.ndarray]] = {}
    for chrom, block in annotation.groupby("chrom", sort=False):
        tss = block["tss"].to_numpy(dtype=np.int64)
        is_minus = (
            block["strand"].astype(str).to_numpy() == "-"
            if "strand" in block
            else np.zeros(len(block), dtype=bool)
        )
        start = np.where(
            is_minus,
            tss - int(downstream),
            tss - int(upstream),
        )
        end = np.where(
            is_minus,
            tss + int(upstream) + 1,
            tss + int(downstream) + 1,
        )
        starts_by_chrom[str(chrom)] = [start]
        ends_by_chrom[str(chrom)] = [end]
    return _freeze_interval_index(starts_by_chrom, ends_by_chrom)


def _resolve_blacklist(
    adata: ad.AnnData,
    blacklist: str
    | Path
    | pd.DataFrame
    | Mapping[str, Any]
    | Sequence[GenomicRange | tuple[str, int, int]]
    | None,
) -> tuple[pd.DataFrame | None, str]:
    value: Any = blacklist
    if value is None:
        value = adata.uns.get("blacklist_path")
        if value is None:
            value = adata.uns.get("blacklist")
    if value is None:
        return None, "unavailable"
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Blacklist file not found: {path}")
        frame = pd.read_csv(
            path,
            sep="\t",
            comment="#",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
            compression="infer",
        )
        return _normalize_blacklist_frame(frame), f"file:{path}"
    if isinstance(value, pd.DataFrame):
        return _normalize_blacklist_frame(value.copy()), "dataframe"
    if isinstance(value, Mapping):
        rows: list[tuple[str, int, int]] = []
        for chrom, intervals in value.items():
            for interval in intervals:
                if len(interval) != 2:
                    raise ValueError(
                        "Blacklist intervals must be (start, end) pairs"
                    )
                rows.append(
                    (str(chrom), int(interval[0]), int(interval[1]))
                )
        return (
            _normalize_blacklist_frame(
                pd.DataFrame(rows, columns=["chrom", "start", "end"])
            ),
            "mapping",
        )
    rows = []
    for interval in value:
        if isinstance(interval, GenomicRange):
            rows.append(
                (interval.seqname, int(interval.start), int(interval.end))
            )
        else:
            chrom, start, end = interval
            rows.append((str(chrom), int(start), int(end)))
    return (
        _normalize_blacklist_frame(
            pd.DataFrame(rows, columns=["chrom", "start", "end"])
        ),
        "sequence",
    )


def _normalize_blacklist_frame(frame: pd.DataFrame) -> pd.DataFrame:
    chrom_column = next(
        (
            column
            for column in ("chrom", "seqnames", "chromosome")
            if column in frame.columns
        ),
        None,
    )
    if chrom_column is None or not {"start", "end"} <= set(frame.columns):
        raise ValueError(
            "Blacklist table must contain chrom/seqnames, start and end"
        )
    result = pd.DataFrame(
        {
            "chrom": frame[chrom_column].astype(str).to_numpy(),
            "start": pd.to_numeric(
                frame["start"], errors="coerce"
            ).to_numpy(dtype=float),
            "end": pd.to_numeric(
                frame["end"], errors="coerce"
            ).to_numpy(dtype=float),
        }
    )
    result = result.loc[
        np.isfinite(result["start"])
        & np.isfinite(result["end"])
        & (result["end"] > result["start"])
        & (result["start"] >= 0)
    ].copy()
    if result.empty:
        return result
    result["start"] = result["start"].astype(np.int64)
    result["end"] = result["end"].astype(np.int64)
    return result


def _build_blacklist_index(
    blacklist: pd.DataFrame | None,
) -> _IntervalIndex:
    if blacklist is None or blacklist.empty:
        return {}
    starts_by_chrom: dict[str, list[np.ndarray]] = {}
    ends_by_chrom: dict[str, list[np.ndarray]] = {}
    for chrom, block in blacklist.groupby("chrom", sort=False):
        starts_by_chrom[str(chrom)] = [
            block["start"].to_numpy(dtype=np.int64)
        ]
        ends_by_chrom[str(chrom)] = [
            block["end"].to_numpy(dtype=np.int64)
        ]
    return _freeze_interval_index(starts_by_chrom, ends_by_chrom)


def _freeze_interval_index(
    starts_by_chrom: Mapping[str, Sequence[np.ndarray]],
    ends_by_chrom: Mapping[str, Sequence[np.ndarray]],
) -> _IntervalIndex:
    result: _IntervalIndex = {}
    for chrom, start_parts in starts_by_chrom.items():
        starts = np.concatenate(start_parts)
        ends = np.concatenate(ends_by_chrom[chrom])
        starts.sort()
        ends.sort()
        result[str(chrom)] = (starts, ends)
    return result


def _scan_fragments(
    adata: ad.AnnData,
    fragments_path: Path,
    *,
    window_index: _IntervalIndex,
    flank_index: _IntervalIndex,
    promoter_index: _IntervalIndex,
    blacklist_index: _IntervalIndex | None,
    nuc_length: int,
    chunk_size: int,
    threads: int = 1,
) -> _FragmentQCResult:
    n_cells = adata.n_obs
    obs_names = adata.obs_names.astype(str)
    selected_barcodes = set(obs_names)
    barcode_index = pd.Index(obs_names)
    use_tss = bool(window_index and flank_index)
    use_promoter = bool(promoter_index)
    use_blacklist = bool(blacklist_index)
    result = _empty_fragment_qc_result(
        n_cells,
        use_tss=use_tss,
        use_promoter=use_promoter,
        use_blacklist=use_blacklist,
    )
    scan_kwargs = {
        "barcode_index": barcode_index,
        "n_cells": n_cells,
        "nuc_length": int(nuc_length),
        "window_index": window_index,
        "flank_index": flank_index,
        "promoter_index": promoter_index,
        "blacklist_index": blacklist_index,
    }

    if int(threads) > 1:
        index = open_fragment_index(
            fragments_path,
            build_if_missing=False,
        )
        if (
            os.name == "posix"
            and not current_process().daemon
            and index is not None
            and len(index.contigs) > 1
        ):
            contig_groups = _partition_contigs(
                index,
                workers=min(int(threads), len(index.contigs)),
            )
            barcodes = obs_names.tolist()
            tasks = [
                (
                    str(fragments_path),
                    tuple(group),
                    barcodes,
                    n_cells,
                    int(nuc_length),
                    int(chunk_size),
                    {
                        chrom: window_index[chrom]
                        for chrom in group
                        if chrom in window_index
                    },
                    {
                        chrom: flank_index[chrom]
                        for chrom in group
                        if chrom in flank_index
                    },
                    {
                        chrom: promoter_index[chrom]
                        for chrom in group
                        if chrom in promoter_index
                    },
                    (
                        {
                            chrom: blacklist_index[chrom]
                            for chrom in group
                            if chrom in blacklist_index
                        }
                        if blacklist_index is not None
                        else None
                    ),
                )
                for group in contig_groups
            ]
            context = get_context("fork")
            with ProcessPoolExecutor(
                max_workers=len(tasks),
                mp_context=context,
            ) as executor:
                futures = [
                    executor.submit(_scan_contig_group_worker, *task)
                    for task in tasks
                ]
                for future in as_completed(futures):
                    _merge_fragment_qc_result(result, future.result())
            return result

    for chunk in iter_fragment_chunks(
        fragments_path,
        barcodes=selected_barcodes,
        chunk_size=int(chunk_size),
    ):
        _accumulate_fragment_chunk(
            result,
            chunk,
            **scan_kwargs,
        )
    return result


def _partition_contigs(
    index: Any,
    *,
    workers: int,
) -> list[list[str]]:
    contigs = sorted(
        index.contigs,
        key=lambda chrom: len(index.data.references[chrom].bins),
        reverse=True,
    )
    groups: list[list[str]] = [[] for _ in range(workers)]
    loads = [0] * workers
    for chrom in contigs:
        target = min(range(workers), key=loads.__getitem__)
        groups[target].append(str(chrom))
        loads[target] += len(index.data.references[chrom].bins)
    return [group for group in groups if group]


def _scan_contig_group_worker(
    fragments_path: str,
    contigs: tuple[str, ...],
    barcodes: list[str],
    n_cells: int,
    nuc_length: int,
    chunk_size: int,
    window_index: _IntervalIndex,
    flank_index: _IntervalIndex,
    promoter_index: _IntervalIndex,
    blacklist_index: _IntervalIndex | None,
) -> _FragmentQCResult:
    index = open_fragment_index(
        fragments_path,
        build_if_missing=False,
    )
    if index is None:
        raise FileNotFoundError(
            f"Tabix index disappeared while scanning {fragments_path}"
        )
    barcode_index = pd.Index(barcodes)
    barcode_set = set(barcodes)
    use_tss = bool(window_index and flank_index)
    use_promoter = bool(promoter_index)
    use_blacklist = bool(blacklist_index)
    result = _empty_fragment_qc_result(
        n_cells,
        use_tss=use_tss,
        use_promoter=use_promoter,
        use_blacklist=use_blacklist,
    )
    for chrom in contigs:
        for chunk in index.fetch(
            [(chrom, 0, 1 << 29)],
            barcodes=barcode_set,
            chunk_size=int(chunk_size),
        ):
            _accumulate_fragment_chunk(
                result,
                chunk,
                barcode_index=barcode_index,
                n_cells=n_cells,
                nuc_length=int(nuc_length),
                window_index=window_index,
                flank_index=flank_index,
                promoter_index=promoter_index,
                blacklist_index=blacklist_index,
            )
    return result


def _empty_fragment_qc_result(
    n_cells: int,
    *,
    use_tss: bool,
    use_promoter: bool,
    use_blacklist: bool,
) -> _FragmentQCResult:
    return _FragmentQCResult(
        nFrags=np.zeros(n_cells, dtype=np.int64),
        nMonoFrags=np.zeros(n_cells, dtype=np.int64),
        nDiFrags=np.zeros(n_cells, dtype=np.int64),
        nMultiFrags=np.zeros(n_cells, dtype=np.int64),
        reads_in_tss=(
            np.zeros(n_cells, dtype=np.int64) if use_tss else None
        ),
        reads_in_flank=(
            np.zeros(n_cells, dtype=np.int64) if use_tss else None
        ),
        reads_in_promoter=(
            np.zeros(n_cells, dtype=np.int64) if use_promoter else None
        ),
        reads_in_blacklist=(
            np.zeros(n_cells, dtype=np.int64) if use_blacklist else None
        ),
        matched_rows=0,
    )


def _merge_fragment_qc_result(
    target: _FragmentQCResult,
    source: _FragmentQCResult,
) -> None:
    target.nFrags += source.nFrags
    target.nMonoFrags += source.nMonoFrags
    target.nDiFrags += source.nDiFrags
    target.nMultiFrags += source.nMultiFrags
    for name in (
        "reads_in_tss",
        "reads_in_flank",
        "reads_in_promoter",
        "reads_in_blacklist",
    ):
        target_value = getattr(target, name)
        source_value = getattr(source, name)
        if target_value is not None and source_value is not None:
            target_value += source_value
    target.matched_rows += source.matched_rows


def _accumulate_fragment_chunk(
    target: _FragmentQCResult,
    chunk: pd.DataFrame,
    *,
    barcode_index: pd.Index,
    n_cells: int,
    nuc_length: int,
    window_index: _IntervalIndex,
    flank_index: _IntervalIndex,
    promoter_index: _IntervalIndex,
    blacklist_index: _IntervalIndex | None,
) -> None:
    if chunk.empty:
        return
    target.matched_rows += len(chunk)
    barcodes = chunk["barcode"].astype(str).to_numpy()
    cell_indices = barcode_index.get_indexer(barcodes)
    valid = cell_indices >= 0
    if not valid.any():
        return
    if not valid.all():
        cell_indices = cell_indices[valid]
        starts = chunk["start"].to_numpy(dtype=np.int64)[valid]
        ends = chunk["end"].to_numpy(dtype=np.int64)[valid]
        chroms = chunk["chrom"].astype(str).to_numpy()[valid]
    else:
        starts = chunk["start"].to_numpy(dtype=np.int64)
        ends = chunk["end"].to_numpy(dtype=np.int64)
        chroms = chunk["chrom"].astype(str).to_numpy()

    target.nFrags += _bin_sum(cell_indices, None, n_cells)
    categories = np.minimum((ends - starts) // int(nuc_length), 2)
    for category, values in (
        (0, target.nMonoFrags),
        (1, target.nDiFrags),
        (2, target.nMultiFrags),
    ):
        category_mask = categories == category
        if category_mask.any():
            values += _bin_sum(
                cell_indices[category_mask],
                None,
                n_cells,
            )

    use_tss = (
        target.reads_in_tss is not None
        and target.reads_in_flank is not None
        and bool(window_index and flank_index)
    )
    use_promoter = (
        target.reads_in_promoter is not None and bool(promoter_index)
    )
    use_blacklist = (
        target.reads_in_blacklist is not None
        and bool(blacklist_index)
    )
    if not (use_tss or use_promoter or use_blacklist):
        return

    chrom_codes, chrom_values = pd.factorize(chroms, sort=False)
    for chrom_code, chrom in enumerate(chrom_values):
        chrom_mask = chrom_codes == chrom_code
        local_cells = cell_indices[chrom_mask]
        endpoint_positions = np.concatenate(
            [starts[chrom_mask], ends[chrom_mask]]
        )
        endpoint_cells = np.concatenate([local_cells, local_cells])

        if use_tss:
            center_overlap = _interval_overlap_counts(
                window_index,
                str(chrom),
                endpoint_positions,
            )
            center_mask = center_overlap > 0
            if center_mask.any() and target.reads_in_tss is not None:
                target.reads_in_tss += _bin_sum(
                    endpoint_cells[center_mask],
                    center_overlap[center_mask],
                    n_cells,
                )
            flank_overlap = _interval_overlap_counts(
                flank_index,
                str(chrom),
                endpoint_positions,
            )
            flank_mask = flank_overlap > 0
            if flank_mask.any() and target.reads_in_flank is not None:
                target.reads_in_flank += _bin_sum(
                    endpoint_cells[flank_mask],
                    flank_overlap[flank_mask],
                    n_cells,
                )

        if use_promoter and target.reads_in_promoter is not None:
            promoter_overlap = _interval_overlap_counts(
                promoter_index,
                str(chrom),
                endpoint_positions,
            )
            promoter_mask = promoter_overlap > 0
            if promoter_mask.any():
                target.reads_in_promoter += _bin_sum(
                    endpoint_cells[promoter_mask],
                    promoter_overlap[promoter_mask],
                    n_cells,
                )

        if (
            use_blacklist
            and blacklist_index is not None
            and target.reads_in_blacklist is not None
        ):
            blacklist_overlap = _interval_overlap_counts(
                blacklist_index,
                str(chrom),
                endpoint_positions,
            )
            blacklist_mask = blacklist_overlap > 0
            if blacklist_mask.any():
                target.reads_in_blacklist += _bin_sum(
                    endpoint_cells[blacklist_mask],
                    blacklist_overlap[blacklist_mask],
                    n_cells,
                )


def _interval_overlap_counts(
    index: _IntervalIndex,
    chrom: str,
    positions: np.ndarray,
) -> np.ndarray:
    pair = index.get(chrom)
    if pair is None or positions.size == 0:
        return np.zeros(positions.size, dtype=np.int64)
    starts, ends = pair
    return (
        np.searchsorted(starts, positions, side="right")
        - np.searchsorted(ends, positions, side="right")
    ).astype(np.int64)


def _bin_sum(
    cells: np.ndarray,
    weights: np.ndarray | None,
    n_cells: int,
) -> np.ndarray:
    if cells.size == 0:
        return np.zeros(n_cells, dtype=np.int64)
    if weights is None:
        return np.bincount(cells, minlength=n_cells).astype(np.int64)
    return np.rint(
        np.bincount(
            cells,
            weights=np.asarray(weights, dtype=np.float64),
            minlength=n_cells,
        )
    ).astype(np.int64)


def _safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    denominator_nonzero: np.ndarray,
) -> np.ndarray:
    output = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(
        numerator,
        denominator,
        out=output,
        where=denominator_nonzero,
    )
    return output


def _fragment_fraction(
    fragments: pd.Series,
    n_frags: np.ndarray,
) -> np.ndarray:
    values = pd.to_numeric(fragments, errors="coerce").to_numpy(
        dtype=np.float64
    )
    denominator = n_frags.astype(np.float64)
    return _safe_divide(values, denominator, denominator_nonzero=denominator > 0)


def _active_thresholds(
    *,
    min_tss: float | None,
    min_frags: int | None,
    max_frags: int | None,
    min_peaks: int | None,
    max_nucleosome_ratio: float | None,
    max_blacklist_ratio: float | None,
) -> dict[str, float | int]:
    values: dict[str, float | int] = {}
    for name, value in (
        ("min_tss", min_tss),
        ("min_frags", min_frags),
        ("max_frags", max_frags),
        ("min_peaks", min_peaks),
        ("max_nucleosome_ratio", max_nucleosome_ratio),
        ("max_blacklist_ratio", max_blacklist_ratio),
    ):
        if value is not None:
            if not np.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be non-negative and finite")
            values[name] = value
    if (
        "min_frags" in values
        and "max_frags" in values
        and int(values["min_frags"]) > int(values["max_frags"])
    ):
        raise ValueError("min_frags cannot exceed max_frags")
    return values


def _threshold_rules(
    thresholds: Mapping[str, float | int],
) -> list[tuple[str, str, float | int, str]]:
    rules: list[tuple[str, str, float | int, str]] = []
    mapping = (
        ("TSSEnrichment", "min", "min_tss", "low_TSSEnrichment"),
        ("nFrags", "min", "min_frags", "low_nFrags"),
        ("nFrags", "max", "max_frags", "high_nFrags"),
        ("nPeaks", "min", "min_peaks", "low_nPeaks"),
        (
            "NucleosomeRatio",
            "max",
            "max_nucleosome_ratio",
            "high_NucleosomeRatio",
        ),
        (
            "BlacklistRatio",
            "max",
            "max_blacklist_ratio",
            "high_BlacklistRatio",
        ),
    )
    for metric, operation, key, reason_code in mapping:
        if key in thresholds:
            rules.append(
                (metric, operation, thresholds[key], reason_code)
            )
    return rules


def _natural_sort_key(value: Any) -> tuple[tuple[int, Any], ...]:
    parts = re.split(r"(\d+)", str(value))
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in parts
        if part
    )


__all__ = [
    "ATAC_QC_METRICS",
    "add_atac_qc_metrics",
    "filter_atac_qc",
    "flag_atac_qc",
    "get_atac_qc_metrics",
    "summarize_atac_qc",
]
