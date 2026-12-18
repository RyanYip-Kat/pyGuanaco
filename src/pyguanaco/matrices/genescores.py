"""AnnData-native gene activity scores from scATAC accessibility."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from ..footprinting._core import get_peak_coordinates
from ..footprinting._fragments import iter_fragment_chunks
from ..footprinting._tabix import open_fragment_index
from ..footprinting.genes import get_gene_annotation
from ._common import as_csr, require_shape, resolve_cell_feature_matrix

ARCHR_GENE_TYPES = ("protein_coding", "lncRNA")
ARCHR_EXCLUDED_CHROMOSOMES = ("chrY", "chrM")
ARCHR_TILE_SIZE = 500
ARCHR_TILE_CEILING = 4
ARCHR_GENE_UPSTREAM = 5_000
ARCHR_GENE_DOWNSTREAM = 0
ARCHR_GENE_SCALE_FACTOR = 5
ARCHR_SCALE_TO = 10_000.0
ARCHR_DISTANCE_DECAY = 5_000.0


def add_gene_score_matrix(
    adata: ad.AnnData,
    *,
    use_matrix: str = "PeakMatrix",
    gene_annotation: pd.DataFrame | None = None,
    gtf_path: str | Path | None = None,
    max_dist: int = 100_000,
    distance_decay: float = ARCHR_DISTANCE_DECAY,
    gene_types: Sequence[str] | None = ARCHR_GENE_TYPES,
    exclude_chr: Sequence[str] | None = ARCHR_EXCLUDED_CHROMOSOMES,
    fragments_path: str | Path | None = None,
    tile_size: int = ARCHR_TILE_SIZE,
    ceiling: int = ARCHR_TILE_CEILING,
    gene_upstream: int = ARCHR_GENE_UPSTREAM,
    gene_downstream: int = ARCHR_GENE_DOWNSTREAM,
    use_gene_boundaries: bool = True,
    use_tss: bool = False,
    gene_scale_factor: float = ARCHR_GENE_SCALE_FACTOR,
    scale_to: float = ARCHR_SCALE_TO,
    threads: int = 1,
    name: str = "GeneScoreMatrix",
    force: bool = False,
) -> ad.AnnData:
    """Compute ArchR-aligned gene activity scores.

    When fragments are available, Tn5 endpoints are aggregated into 500 bp
    tiles and scored against strand-aware gene bodies using ArchR's GeneScore
    model. AnnData objects without fragments use the legacy peak-matrix
    TSS-distance fallback.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    if name in adata.obsm and not force:
        return adata
    if max_dist < 0 or distance_decay <= 0:
        raise ValueError("max_dist must be >= 0 and distance_decay must be positive")
    if tile_size < 1 or ceiling < 1:
        raise ValueError("tile_size and ceiling must be positive")
    if gene_upstream < 0 or gene_downstream < 0:
        raise ValueError("gene_upstream and gene_downstream must be non-negative")
    if gene_scale_factor < 1 or scale_to <= 0:
        raise ValueError("gene_scale_factor must be >= 1 and scale_to must be positive")

    genes = (
        gene_annotation.copy()
        if gene_annotation is not None
        else get_gene_annotation(adata, gtf_path)
    )
    required = {"chrom", "tss", "gene_name"}
    missing = required - set(genes.columns)
    if missing:
        raise ValueError(f"Gene annotation is missing columns: {sorted(missing)}")
    genes, gene_filter = _prepare_gene_annotation(
        genes,
        gene_types=gene_types,
        exclude_chr=exclude_chr,
    )
    if genes.empty:
        raise ValueError("No genes remain for GeneScoreMatrix construction")

    resolved_fragments = _find_fragments_path(adata, fragments_path)
    if resolved_fragments is not None:
        scores, genes = _compute_archr_fragment_gene_scores(
            adata,
            genes,
            fragments_path=resolved_fragments,
            max_dist=int(max_dist),
            distance_decay=float(distance_decay),
            tile_size=int(tile_size),
            ceiling=int(ceiling),
            gene_upstream=int(gene_upstream),
            gene_downstream=int(gene_downstream),
            use_gene_boundaries=bool(use_gene_boundaries),
            use_tss=bool(use_tss),
            gene_scale_factor=float(gene_scale_factor),
            scale_to=float(scale_to),
            threads=max(1, int(threads)),
        )
        gene_names = genes["gene_name"].astype(str).tolist()
        gene_ids = _gene_ids(genes, gene_names)
        adata.obsm[name] = scores
        adata.uns[f"{name}_names"] = np.asarray(gene_names, dtype=str)
        adata.uns[f"{name}_gene_ids"] = np.asarray(gene_ids, dtype=str)
        adata.uns[f"{name}_params"] = {
            "method": "archr_fragments",
            "fragments_path": str(resolved_fragments),
            "max_dist": int(max_dist),
            "distance_decay": float(distance_decay),
            "tile_size": int(tile_size),
            "ceiling": int(ceiling),
            "gene_upstream": int(gene_upstream),
            "gene_downstream": int(gene_downstream),
            "use_gene_boundaries": bool(use_gene_boundaries),
            "use_tss": bool(use_tss),
            "gene_scale_factor": float(gene_scale_factor),
            "scale_to": float(scale_to),
            "archr_gene_model": (
                f"exp(-abs(x)/{float(distance_decay):g}) + exp(-1)"
            ),
            "n_genes": len(genes),
            **gene_filter,
        }
        if name == "GeneScoreMatrix":
            adata.uns["gene_score_varnames"] = np.asarray(gene_names, dtype=str)
        return adata

    # Backward-compatible fallback for AnnData objects without fragments.
    peak_matrix, peak_names, resolved_matrix = resolve_cell_feature_matrix(
        adata, use_matrix
    )
    peak_matrix = as_csr(peak_matrix)
    require_shape(
        peak_matrix,
        n_cells=adata.n_obs,
        n_features=len(peak_names),
        label="Peak matrix",
    )
    coordinates = get_peak_coordinates(adata).reindex(peak_names)
    if coordinates.isna().any().any():
        raise ValueError("Peak coordinates could not be aligned to the selected matrix")

    peak_centers = (
        coordinates["start"].to_numpy(dtype=np.float64)
        + coordinates["end"].to_numpy(dtype=np.float64)
    ) / 2.0
    peak_chroms = coordinates["chrom"].astype(str).to_numpy()
    gene_chroms = genes["chrom"].astype(str).to_numpy()
    gene_tss = np.asarray(genes["tss"], dtype=np.float64)

    row_indices: list[int] = []
    col_indices: list[int] = []
    weights: list[float] = []
    for chrom in sorted(set(gene_chroms)):
        gene_positions = np.flatnonzero(gene_chroms == chrom)
        peak_positions = np.flatnonzero(peak_chroms == chrom)
        if gene_positions.size == 0 or peak_positions.size == 0:
            continue
        centers = peak_centers[peak_positions]
        order = np.argsort(centers)
        sorted_centers = centers[order]
        sorted_peak_positions = peak_positions[order]
        for gene_position in gene_positions:
            tss = float(gene_tss[gene_position])
            left = np.searchsorted(sorted_centers, tss - max_dist, side="left")
            right = np.searchsorted(sorted_centers, tss + max_dist, side="right")
            if left >= right:
                continue
            nearby_peaks = sorted_peak_positions[left:right]
            nearby_distances = np.abs(peak_centers[nearby_peaks] - tss)
            nearby_weights = np.exp(-nearby_distances / float(distance_decay))
            row_indices.extend([int(gene_position)] * len(nearby_peaks))
            col_indices.extend(int(index) for index in nearby_peaks)
            weights.extend(float(value) for value in nearby_weights)

    if not weights:
        raise ValueError(
            f"No peaks were found within {max_dist} bp of any gene TSS"
        )
    gene_by_peak = sparse.csr_matrix(
        (weights, (row_indices, col_indices)),
        shape=(len(genes), len(peak_names)),
    )
    scores = (peak_matrix @ gene_by_peak.T).tocsr()
    gene_names = genes["gene_name"].astype(str).tolist()
    gene_ids = _gene_ids(genes, gene_names)
    adata.obsm[name] = scores
    adata.uns[f"{name}_names"] = np.asarray(gene_names, dtype=str)
    adata.uns[f"{name}_gene_ids"] = np.asarray(gene_ids, dtype=str)
    adata.uns[f"{name}_params"] = {
        "method": "peak_matrix_fallback",
        "use_matrix": str(resolved_matrix),
        "max_dist": int(max_dist),
        "distance_decay": float(distance_decay),
        "n_genes": len(genes),
        "n_peaks": len(peak_names),
        **gene_filter,
    }
    if name == "GeneScoreMatrix":
        adata.uns["gene_score_varnames"] = np.asarray(gene_names, dtype=str)
    return adata


def _prepare_gene_annotation(
    genes: pd.DataFrame,
    *,
    gene_types: Sequence[str] | None,
    exclude_chr: Sequence[str] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter a GTF annotation to a unique ArchR-like gene universe."""
    table = genes.copy()
    n_input = len(table)
    source_order_column = "_pyguanaco_source_order"
    table[source_order_column] = np.arange(len(table), dtype=np.int64)
    if gene_types is None:
        requested_types = None
        type_label = None
    elif isinstance(gene_types, str):
        requested_types = {gene_types}
        type_label = [gene_types]
    else:
        type_label = [str(value) for value in gene_types]
        requested_types = set(type_label)
    if requested_types is not None and "gene_type" in table.columns:
        table = table.loc[
            table["gene_type"].astype(str).isin(requested_types)
        ].copy()

    excluded = (
        []
        if exclude_chr is None
        else sorted({str(value) for value in exclude_chr})
    )
    if excluded and "chrom" in table.columns:
        table = table.loc[
            ~table["chrom"].astype(str).isin(set(excluded))
        ].copy()

    original_positions = table[source_order_column].to_numpy(dtype=np.int64)
    names = table["gene_name"].astype(str)
    valid = names.notna() & names.str.strip().ne("")
    table = table.loc[valid].copy()
    original_positions = original_positions[valid.to_numpy()]

    duplicate_rows = int(table["gene_name"].duplicated(keep=False).sum())
    duplicate_symbols = int(
        table.loc[
            table["gene_name"].duplicated(keep=False),
            "gene_name",
        ].nunique()
    )
    n_before_deduplication = len(table)
    if table["gene_name"].duplicated().any():
        if "gene_type" in table.columns:
            priority = table["gene_type"].map(
                {"protein_coding": 0, "lncRNA": 1}
            ).fillna(2)
        else:
            priority = pd.Series(0, index=table.index, dtype=np.int64)
        if {"start", "end"}.issubset(table.columns):
            width = (
                pd.to_numeric(table["end"], errors="coerce")
                - pd.to_numeric(table["start"], errors="coerce")
            ).fillna(0.0)
        else:
            width = pd.Series(0.0, index=table.index)
        ranking = pd.DataFrame(
            {
                "priority": priority.to_numpy(),
                "width": width.to_numpy(),
                "position": original_positions,
                "gene_name": table["gene_name"].to_numpy(),
            },
            index=table.index,
        ).sort_values(
            ["priority", "width", "position"],
            ascending=[True, False, True],
            kind="stable",
        )
        kept = (
            ranking.drop_duplicates("gene_name")
            .sort_values("position", kind="stable")
            .index
        )
        table = table.loc[kept].copy()

    table = table.drop(
        columns=[source_order_column],
        errors="ignore",
    ).reset_index(drop=True)
    metadata = {
        "gene_types": type_label,
        "excluded_chromosomes": excluded,
        "deduplicate_gene_symbols": True,
        "n_genes_input": int(n_input),
        "n_duplicate_symbol_rows": duplicate_rows,
        "n_duplicate_symbol_groups": duplicate_symbols,
        "n_duplicate_symbols_removed": int(
            n_before_deduplication - len(table)
        ),
    }
    return table, metadata


def _gene_ids(
    genes: pd.DataFrame,
    gene_names: Sequence[str],
) -> list[str]:
    if "gene_id" in genes.columns:
        return genes["gene_id"].astype(str).tolist()
    return [str(name) for name in gene_names]


def _find_fragments_path(
    adata: ad.AnnData,
    fragments_path: str | Path | None,
) -> Path | None:
    if fragments_path is not None:
        path = Path(str(fragments_path)).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Fragments file not found: {path}")
        return path
    candidates: list[str | Path] = []
    for key in ("fragments_path", "fragments"):
        value = adata.uns.get(key)
        if value:
            candidates.append(value)
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        for key in ("fragments_path", "fragments"):
            value = genome.get(key)
            if value:
                candidates.append(value)
    for candidate in candidates:
        path = Path(str(candidate)).expanduser()
        if path.exists():
            return path
    return None


def _compute_archr_fragment_gene_scores(
    adata: ad.AnnData,
    genes: pd.DataFrame,
    *,
    fragments_path: Path,
    max_dist: int,
    distance_decay: float,
    tile_size: int,
    ceiling: int,
    gene_upstream: int,
    gene_downstream: int,
    use_gene_boundaries: bool,
    use_tss: bool,
    gene_scale_factor: float,
    scale_to: float,
    threads: int,
) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    required = {"chrom", "start", "end", "strand"}
    missing = required - set(genes.columns)
    if missing:
        raise ValueError(
            "Fragment-based ArchR GeneScore requires gene annotation columns: "
            f"{sorted(missing)}"
        )
    genes = genes.copy()
    strand = genes["strand"].astype(str).to_numpy()
    is_minus = strand == "-"
    original_start = pd.to_numeric(
        genes["start"],
        errors="coerce",
    ).to_numpy(dtype=np.int64)
    original_end = pd.to_numeric(
        genes["end"],
        errors="coerce",
    ).to_numpy(dtype=np.int64)
    if use_tss:
        tss = pd.to_numeric(
            genes["tss"],
            errors="coerce",
        ).to_numpy(dtype=np.int64)
        seed_start = tss.copy()
        seed_end = tss.copy()
    else:
        seed_start = np.minimum(original_start, original_end)
        seed_end = np.maximum(original_start, original_end)
    ext_start = np.where(
        is_minus,
        seed_start - int(gene_downstream),
        seed_start - int(gene_upstream),
    ).astype(np.int64)
    ext_end = np.where(
        is_minus,
        seed_end + int(gene_upstream),
        seed_end + int(gene_downstream),
    ).astype(np.int64)
    if np.any(ext_end <= ext_start):
        raise ValueError("Gene annotation contains non-positive gene lengths")

    if use_tss:
        gene_weight = np.full(
            len(genes),
            float(gene_scale_factor),
            dtype=np.float64,
        )
    else:
        inverse_width = 1.0 / (ext_end - ext_start).astype(np.float64)
        spread = float(inverse_width.max() - inverse_width.min())
        if spread > 0:
            gene_weight = 1.0 + inverse_width * (
                float(gene_scale_factor) - 1.0
            ) / spread
        else:
            gene_weight = np.ones(len(genes), dtype=np.float64)

    chroms = genes["chrom"].astype(str).to_numpy()
    chrom_order = list(dict.fromkeys(chroms.tolist()))
    geometry: dict[str, dict[str, Any]] = {}
    for chrom in chrom_order:
        indices = np.flatnonzero(chroms == chrom)
        order = indices[
            np.lexsort(
                (
                    indices,
                    ext_end[indices],
                    ext_start[indices],
                )
            )
        ]
        n = len(order)
        sorted_start = ext_start[order]
        sorted_end = ext_end[order]
        if use_gene_boundaries:
            window_start = np.empty(n, dtype=np.int64)
            window_end = np.empty(n, dtype=np.int64)
            for position in range(n):
                gene_index = int(order[position])
                left_border = (
                    0
                    if position == 0
                    else int(sorted_end[position - 1]) + tile_size
                )
                left = max(
                    left_border,
                    int(sorted_start[position]) - max_dist,
                )
                left = min(
                    left,
                    int(sorted_start[position]) - 1_000,
                )
                window_start[position] = max(0, left)

                right_border = (
                    int(sorted_end[position]) + max_dist
                    if position == n - 1
                    else int(sorted_start[position + 1]) - tile_size
                )
                right = min(
                    int(sorted_end[position]) + max_dist,
                    right_border,
                )
                right = max(
                    right,
                    int(sorted_end[position]) + 1_000,
                )
                window_end[position] = max(
                    int(sorted_end[position]),
                    right,
                )
        else:
            window_start = np.maximum(
                0,
                sorted_start - max_dist,
            )
            window_end = sorted_end + max_dist

        query_intervals = _merge_intervals(
            [
                (
                    max(0, int(start) - tile_size + 1),
                    int(end) + tile_size,
                )
                for start, end in zip(
                    window_start,
                    window_end,
                    strict=False,
                )
            ]
        )
        query_regions = [
            (str(chrom), int(start), int(end))
            for start, end in query_intervals
        ]
        min_window = max(0, int(window_start.min()) - tile_size + 1)
        max_window = int(window_end.max())
        min_bin = min_window // tile_size
        max_bin = max(0, max_window // tile_size)
        geometry[chrom] = {
            "indices": order,
            "window_start": window_start,
            "window_end": window_end,
            "query_regions": query_regions,
            "min_bin": int(min_bin),
            "max_bin": int(max_bin),
            "n_bins": int(max_bin - min_bin + 1),
        }

    lookup = _build_barcode_lookup(adata.obs_names.astype(str).tolist())
    tile_matrix_iter = _iter_archr_tile_matrices(
        fragments_path,
        lookup=lookup,
        geometry=geometry,
        tile_size=tile_size,
        ceiling=ceiling,
        threads=threads,
    )

    n_cells = int(adata.n_obs)
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []
    for chrom, tile_matrix in tile_matrix_iter:
        if tile_matrix is None or tile_matrix.nnz == 0:
            continue
        spec = geometry[chrom]
        order = spec["indices"]
        min_bin = int(spec["min_bin"])
        observed_bins = np.flatnonzero(
            np.diff(tile_matrix.indptr) > 0
        ).astype(np.int64)
        if observed_bins.size == 0:
            continue
        observed_global = observed_bins + min_bin
        tile_starts = observed_global * int(tile_size)
        tile_ends = tile_starts + int(tile_size)
        observed_relative = observed_bins

        tile_rows: list[int] = []
        tile_cols: list[int] = []
        tile_weights: list[float] = []
        for position, gene_index in enumerate(order):
            start = int(spec["window_start"][position])
            end = int(spec["window_end"][position])
            first_bin = max(0, (start - tile_size + 1) // tile_size)
            last_bin = max(0, end // tile_size)
            left = int(np.searchsorted(observed_global, first_bin, "left"))
            right = int(np.searchsorted(observed_global, last_bin, "right"))
            if left >= right:
                continue
            selected = np.arange(left, right, dtype=np.int64)
            g_start = int(ext_start[gene_index])
            g_end = int(ext_end[gene_index])
            starts = tile_starts[selected]
            ends = tile_ends[selected]
            overlaps = (starts < g_end) & (ends > g_start)
            distances = np.where(
                overlaps,
                0.0,
                np.where(
                    ends <= g_start,
                    g_start - ends,
                    starts - g_end,
                ),
            ).astype(np.float64)
            weights = (
                np.exp(-distances / float(distance_decay))
                + np.exp(-1.0)
            ) * float(gene_weight[gene_index])
            tile_rows.extend([int(gene_index)] * len(selected))
            tile_cols.extend(
                observed_relative[selected].astype(int).tolist()
            )
            tile_weights.extend(weights.astype(float).tolist())
        if not tile_rows:
            continue
        gene_tile = sparse.csr_matrix(
            (
                np.asarray(tile_weights, dtype=np.float64),
                (
                    np.asarray(tile_rows, dtype=np.int32),
                    np.asarray(tile_cols, dtype=np.int32),
                ),
            ),
            shape=(len(genes), int(spec["n_bins"])),
        )
        chrom_scores = gene_tile @ tile_matrix
        coo = chrom_scores.tocoo()
        if coo.nnz:
            row_parts.append(coo.row.astype(np.int64))
            col_parts.append(coo.col.astype(np.int64))
            data_parts.append(coo.data.astype(np.float64))

    if data_parts:
        gene_by_cell = sparse.coo_matrix(
            (
                np.concatenate(data_parts),
                (
                    np.concatenate(row_parts),
                    np.concatenate(col_parts),
                ),
            ),
            shape=(len(genes), n_cells),
        ).tocsr()
    else:
        gene_by_cell = sparse.csr_matrix(
            (len(genes), n_cells),
            dtype=np.float64,
        )
    cell_totals = np.asarray(gene_by_cell.sum(axis=0)).ravel()
    factors = np.divide(
        float(scale_to),
        cell_totals,
        out=np.zeros_like(cell_totals, dtype=np.float64),
        where=cell_totals > 0,
    )
    normalized = (gene_by_cell @ sparse.diags(factors)).T.tocsr()
    normalized.data = np.round(normalized.data, 3)
    normalized.eliminate_zeros()
    return normalized.astype(np.float32), genes


def _iter_archr_tile_matrices(
    fragments_path: Path,
    *,
    lookup: Mapping[str, int],
    geometry: Mapping[str, Mapping[str, Any]],
    tile_size: int,
    ceiling: int,
    threads: int,
) -> Iterator[tuple[str, sparse.csr_matrix]]:
    n_cells = int(max(lookup.values()) + 1) if lookup else 0
    parts_by_chrom: dict[
        str,
        list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ] = {chrom: [] for chrom in geometry}
    index = open_fragment_index(fragments_path, build_if_missing=False)
    if index is not None:
        barcode_filter = set(lookup)
        for chrom, spec in geometry.items():
            regions = list(spec["query_regions"])
            if not regions:
                continue
            parts = parts_by_chrom[chrom]
            for chunk in index.fetch(
                regions,
                barcodes=barcode_filter,
                threads=threads,
            ):
                chunk_matrix = _fragment_chunk_tile_matrix(
                    chunk,
                    chrom=chrom,
                    lookup=lookup,
                    min_bin=int(spec["min_bin"]),
                    max_bin=int(spec["max_bin"]),
                    tile_size=tile_size,
                    n_cells=n_cells,
                )
                if chunk_matrix.nnz:
                    coo = chunk_matrix.tocoo()
                    parts.append((coo.row, coo.col, coo.data))
            yield chrom, _combine_tile_parts(
                parts_by_chrom[chrom],
                n_bins=int(spec["n_bins"]),
                n_cells=n_cells,
                ceiling=ceiling,
            )
        return

    all_regions = [
        region
        for spec in geometry.values()
        for region in spec["query_regions"]
    ]
    if not all_regions:
        for chrom, spec in geometry.items():
            yield chrom, sparse.csr_matrix(
                (int(spec["n_bins"]), n_cells),
                dtype=np.float64,
            )
        return
    for chunk in iter_fragment_chunks(
        fragments_path,
        barcodes=set(lookup),
        chroms=set(geometry),
    ):
        for chrom, group in chunk.groupby("chrom", sort=False):
            spec = geometry.get(str(chrom))
            if spec is None:
                continue
            chunk_matrix = _fragment_chunk_tile_matrix(
                group,
                chrom=str(chrom),
                lookup=lookup,
                min_bin=int(spec["min_bin"]),
                max_bin=int(spec["max_bin"]),
                tile_size=tile_size,
                n_cells=n_cells,
            )
            if chunk_matrix.nnz:
                coo = chunk_matrix.tocoo()
                parts_by_chrom[str(chrom)].append(
                    (coo.row, coo.col, coo.data)
                )
    for chrom, spec in geometry.items():
        yield chrom, _combine_tile_parts(
            parts_by_chrom[chrom],
            n_bins=int(spec["n_bins"]),
            n_cells=n_cells,
            ceiling=ceiling,
        )


def _combine_tile_parts(
    parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_bins: int,
    n_cells: int,
    ceiling: int,
) -> sparse.csr_matrix:
    if not parts:
        return sparse.csr_matrix(
            (n_bins, n_cells),
            dtype=np.float64,
        )
    matrix = sparse.coo_matrix(
        (
            np.concatenate([part[2] for part in parts]),
            (
                np.concatenate([part[0] for part in parts]),
                np.concatenate([part[1] for part in parts]),
            ),
        ),
        shape=(n_bins, n_cells),
        dtype=np.float64,
    ).tocsr()
    matrix.sum_duplicates()
    matrix.data = np.minimum(matrix.data, float(ceiling))
    return matrix


def _fragment_chunk_tile_matrix(
    chunk: pd.DataFrame,
    *,
    chrom: str,
    lookup: Mapping[str, int],
    min_bin: int,
    max_bin: int,
    tile_size: int,
    n_cells: int,
) -> sparse.csr_matrix:
    n_bins = int(max_bin - min_bin + 1)
    if n_bins < 1 or chunk.empty:
        return sparse.csr_matrix((n_bins, n_cells), dtype=np.float64)
    mapped = chunk["barcode"].astype(str).map(lookup)
    keep = mapped.notna().to_numpy()
    if not np.any(keep):
        return sparse.csr_matrix((n_bins, n_cells), dtype=np.float64)
    cells = mapped.loc[keep].to_numpy(dtype=np.int64)
    positions = np.concatenate(
        [
            chunk.loc[keep, "start"].to_numpy(dtype=np.int64),
            chunk.loc[keep, "end"].to_numpy(dtype=np.int64),
        ]
    )
    cell_array = np.concatenate([cells, cells])
    bins = positions // int(tile_size)
    in_range = (bins >= int(min_bin)) & (bins <= int(max_bin))
    if not np.any(in_range):
        return sparse.csr_matrix((n_bins, n_cells), dtype=np.float64)
    rows = bins[in_range] - int(min_bin)
    cols = cell_array[in_range]
    values = np.ones(rows.size, dtype=np.float64)
    matrix = sparse.coo_matrix(
        (values, (rows, cols)),
        shape=(n_bins, n_cells),
    ).tocsr()
    matrix.sum_duplicates()
    return matrix


def _merge_intervals(
    intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(
        (int(start), int(end))
        for start, end in intervals
        if int(end) >= int(start)
    )
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + 1:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_barcode_lookup(cell_names: Sequence[str]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for index, raw_name in enumerate(cell_names):
        name = str(raw_name)
        lookup.setdefault(name, index)
        stripped = re.sub(r"-\d+$", "", name)
        lookup.setdefault(stripped, index)
        if stripped == name:
            lookup.setdefault(f"{name}-1", index)
    return lookup


def get_gene_names(
    adata: ad.AnnData,
    matrix_name: str = "GeneScoreMatrix",
) -> list[str]:
    """Return gene names aligned to a gene-level matrix."""
    _, names, _ = resolve_cell_feature_matrix(adata, matrix_name)
    return [str(name) for name in names]


def get_gene_indices(
    adata: ad.AnnData,
    gene_names: Sequence[str] | str,
    matrix_name: str = "GeneScoreMatrix",
) -> dict[str, int]:
    """Map requested gene symbols to column indices."""
    requested = [gene_names] if isinstance(gene_names, str) else list(gene_names)
    names = get_gene_names(adata, matrix_name)
    lookup = {name: index for index, name in enumerate(names)}
    return {
        str(gene): lookup[str(gene)]
        for gene in requested
        if str(gene) in lookup
    }


def get_gene_scores(
    adata: ad.AnnData,
    gene_names: Sequence[str] | str,
    matrix_name: str = "GeneScoreMatrix",
    imputed: bool = False,
    log_norm: bool = True,
    scale_to: float = 10_000.0,
) -> pd.DataFrame:
    """Retrieve selected genes from a stored gene-score matrix."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    key = matrix_name
    if imputed and not key.endswith("_imputed"):
        key = f"{key}_imputed"
    matrix, available, _ = resolve_cell_feature_matrix(adata, key)
    matrix = as_csr(matrix) if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
    require_shape(
        matrix,
        n_cells=adata.n_obs,
        n_features=len(available),
        label=f"Gene matrix {key!r}",
    )
    requested = [gene_names] if isinstance(gene_names, str) else list(gene_names)
    lookup = {str(name): index for index, name in enumerate(available)}
    selected_names = [str(gene) for gene in requested if str(gene) in lookup]
    if not selected_names:
        raise KeyError(
            f"None of the requested genes were found in {key!r}: {requested[:5]}"
        )
    indices = [lookup[name] for name in selected_names]
    totals = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    subset = matrix[:, indices]
    if sparse.issparse(subset):
        dense = subset.toarray().astype(float)
    else:
        dense = np.asarray(subset, dtype=float)
    if log_norm:
        if not np.isfinite(dense).all():
            raise ValueError("Gene score matrix contains non-finite values")
        if dense.min() >= 0:
            denominators = np.maximum(totals, 1e-12)
            dense = np.log2(
                dense / denominators[:, np.newaxis] * float(scale_to) + 1.0
            )
    return pd.DataFrame(dense, index=adata.obs_names, columns=selected_names)


def get_marker_gene_scores(
    adata: ad.AnnData,
    markers: dict[str, Sequence[str]],
    matrix_name: str = "GeneScoreMatrix",
    imputed: bool = False,
    log_norm: bool = True,
) -> pd.DataFrame:
    """Retrieve a combined marker-gene score table."""
    all_genes = sorted(
        {
            str(gene)
            for values in markers.values()
            for gene in values
        }
    )
    return get_gene_scores(
        adata,
        all_genes,
        matrix_name=matrix_name,
        imputed=imputed,
        log_norm=log_norm,
    )


def color_by_gene_score(
    adata: ad.AnnData,
    gene_name: str,
    embedding: str = "UMAP",
    imputed: bool = False,
    log_norm: bool = True,
    scale_to: float = 10_000.0,
) -> np.ndarray:
    """Return one gene's activity vector for embedding coloring."""
    del embedding
    frame = get_gene_scores(
        adata,
        [gene_name],
        imputed=imputed,
        log_norm=log_norm,
        scale_to=scale_to,
    )
    if str(gene_name) not in frame.columns:
        raise KeyError(f"Gene {gene_name!r} not found")
    return frame[str(gene_name)].to_numpy(dtype=float)


__all__ = [
    "add_gene_score_matrix",
    "color_by_gene_score",
    "get_gene_indices",
    "get_gene_names",
    "get_gene_scores",
    "get_marker_gene_scores",
]
