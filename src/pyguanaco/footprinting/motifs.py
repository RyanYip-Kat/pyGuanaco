"""AnnData-native motif annotation, querying, and enrichment."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom, norm
from scipy.stats import t as student_t

from ._core import (
    DimensionError,
    Timer,
    ValidationError,
    coerce_peak_table,
    extract_peak_sequences,
    get_peak_coordinates,
    get_peak_labels,
    get_peak_matrix,
    log_elapsed,
    log_message,
    require_anndata,
    resolve_genome_fasta,
)

_DATA_DIR = Path(__file__).resolve().parent / "data"
_BASE_ORDER = {"A": 0, "C": 1, "G": 2, "T": 3}
_COMPLEMENT_CODE = np.array([3, 2, 1, 0], dtype=np.int8)
_SCAN_CHUNK_SIZE = 4096


class PWMatrix:
    """Position weight matrix with rows A/C/G/T and background frequencies."""

    __slots__ = ("bg", "id", "matrix", "name", "strand", "tf_name")

    def __init__(
        self,
        pwm_id: str = "",
        name: str = "",
        tf_name: str = "",
        strand: str = "+-",
        matrix: np.ndarray | None = None,
        bg: np.ndarray | None = None,
    ) -> None:
        self.id = str(pwm_id)
        self.name = str(name or pwm_id)
        self.tf_name = str(tf_name or name or pwm_id)
        self.strand = strand
        array = (
            np.zeros((4, 1), dtype=np.float64)
            if matrix is None
            else np.asarray(matrix, dtype=np.float64)
        )
        if array.ndim != 2 or array.shape[0] != 4 or array.shape[1] == 0:
            raise ValueError(
                f"PWM matrix must have shape (4, width), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("PWM matrix must contain only finite values")
        matrix_bg = (
            np.full(4, 0.25, dtype=np.float64)
            if bg is None
            else np.asarray(bg, dtype=np.float64).ravel()
        )
        if matrix_bg.shape != (4,) or not np.isfinite(matrix_bg).all():
            raise ValueError("PWM background must contain four finite values")
        if matrix_bg.sum() <= 0:
            raise ValueError("PWM background frequencies must sum to a positive value")
        self.matrix = array
        self.bg = matrix_bg / matrix_bg.sum()

    @classmethod
    def from_matrix(
        cls,
        name: str,
        matrix: np.ndarray,
        *,
        bg: np.ndarray | None = None,
    ) -> PWMatrix:
        return cls(pwm_id=name, name=name, tf_name=name, matrix=matrix, bg=bg)

    @property
    def width(self) -> int:
        return int(self.matrix.shape[1])

    def __repr__(self) -> str:
        return f"PWMatrix({self.name!r}, {self.width}bp)"


def load_motif_database(
    motif_set: str | Path = "JASPAR2020",
    *,
    species: str | None = None,
    collection: str = "CORE",
    width: int = 7,
    motif_names: Iterable[str] | None = None,
) -> list[PWMatrix]:
    """Load a bundled or local PWM database as ``PWMatrix`` objects."""
    if width < 1:
        raise ValueError("width must be positive")

    source = str(motif_set)
    candidate_path = Path(source).expanduser()
    if candidate_path.exists() and candidate_path.is_file():
        pwms = _load_pwm_file(candidate_path, min_width=width)
    else:
        key = _resolve_database_key(source, species=species)
        pwms = _load_npz_database(_DATA_DIR / f"{key}_pwms.npz", min_width=width)

    if motif_names is not None:
        requested = {str(name).lower() for name in motif_names}
        pwms = [
            pwm
            for pwm in pwms
            if pwm.id.lower() in requested
            or pwm.name.lower() in requested
            or pwm.tf_name.lower() in requested
        ]
    if not pwms:
        raise ValidationError(
            f"No motifs matched motif_set={source!r}, species={species!r}, "
            f"collection={collection!r}"
        )
    return pwms


def add_motif_annotations(
    adata: ad.AnnData,
    motif_set: str | Path = "JASPAR2020",
    name: str = "Motif",
    *,
    species: str | None = None,
    collection: str = "CORE",
    motif_pwms: Sequence[PWMatrix] | Mapping[str, PWMatrix] | None = None,
    motif_names: Iterable[str] | None = None,
    cut_off: float | None = 5e-5,
    width: int = 7,
    genome_fasta: str | Path | None = None,
    peak_coordinates: Any | None = None,
    peak_sequences: Sequence[str] | None = None,
    force: bool = False,
    verbose: bool = True,
    threads: int | None = None,
    backend: Literal["auto", "cython", "numpy"] = "auto",
) -> ad.AnnData:
    """Scan peaks for motif matches and store the result in AnnData.

    Results are stored as:

    - ``adata.varm[f"{name}_matches"]``: sparse binary peaks × motifs matrix;
    - ``adata.uns[f"{name}_motif_names"]`` and related metadata;
    - padded PWM matrices/backgrounds for reproducible downstream queries.
    """
    require_anndata(adata)
    if backend not in {"auto", "cython", "numpy"}:
        raise ValueError("backend must be 'auto', 'cython', or 'numpy'")
    key = f"{name}_matches"
    if key in adata.varm and not force:
        return adata

    coordinates = get_peak_coordinates(adata, peak_coordinates)
    if motif_pwms is not None:
        pwms = (
            list(motif_pwms.values())
            if isinstance(motif_pwms, Mapping)
            else list(motif_pwms)
        )
        motif_set_used = "Custom"
    else:
        pwms = load_motif_database(
            motif_set,
            species=species,
            collection=collection,
            width=width,
            motif_names=motif_names,
        )
        motif_set_used = str(motif_set)

    if motif_names is not None and motif_pwms is not None:
        requested = {str(item).lower() for item in motif_names}
        pwms = [
            pwm
            for pwm in pwms
            if pwm.id.lower() in requested
            or pwm.name.lower() in requested
            or pwm.tf_name.lower() in requested
        ]
    pwms = [pwm for pwm in pwms if _is_valid_pwm(pwm)]
    if not pwms:
        raise ValidationError("No valid PWMs remain for motif scanning")

    if peak_sequences is not None:
        sequences = [str(sequence).upper() for sequence in peak_sequences]
        if len(sequences) != adata.n_vars:
            raise DimensionError(
                f"peak_sequences has {len(sequences)} entries but AnnData has "
                f"{adata.n_vars} peaks"
            )
        fasta_used: str | None = None
    else:
        fasta_path = resolve_genome_fasta(adata, genome_fasta)
        sequences = extract_peak_sequences(coordinates, fasta_path)
        fasta_used = str(fasta_path)

    timer = Timer()
    if verbose:
        log_message(
            f"Scanning {len(pwms)} motifs across {adata.n_vars} peaks",
            verbose=True,
        )
    rows, cols, _, _ = _scan_sequences_chunked(
        pwms,
        sequences,
        cut_off=cut_off,
        threads=threads,
        backend=backend,
    )
    matrix = _matches_from_scan(rows, cols, len(sequences), len(pwms))

    adata.varm[key] = matrix.tocsr()
    motif_tf_values = [pwm.name for pwm in pwms]
    motif_name_values = np.asarray(
        _unique_motif_names(motif_tf_values),
        dtype=str,
    )
    motif_id_values = np.asarray([pwm.id for pwm in pwms], dtype=str)
    pwm_matrices, pwm_widths, pwm_bg = _pack_pwms(pwms)
    adata.uns[f"{name}_motif_names"] = motif_name_values
    adata.uns[f"{name}_motif_tf_names"] = np.asarray(motif_tf_values, dtype=str)
    adata.uns[f"{name}_motif_ids"] = motif_id_values
    adata.uns[f"{name}_pwm_matrices"] = pwm_matrices
    adata.uns[f"{name}_pwm_widths"] = pwm_widths
    adata.uns[f"{name}_pwm_bg"] = pwm_bg
    adata.uns[f"{name}_motif_params"] = {
        "motif_set": motif_set_used,
        "collection": collection,
        "cut_off": None if cut_off is None else float(cut_off),
        "width": int(width),
        "genome_fasta": fasta_used,
        "n_peaks": int(adata.n_vars),
        "n_motifs": len(pwms),
        "backend": backend,
    }
    if verbose:
        log_message(
            f"Stored {matrix.nnz} peak-motif matches in adata.varm[{key!r}]",
            verbose=True,
        )
        log_elapsed(f"Motif annotation {name!r} complete", timer, verbose=True)
    return adata


def get_matches(adata: ad.AnnData, name: str = "Motif") -> sparse.csr_matrix:
    """Return the sparse peaks × motifs match matrix."""
    require_anndata(adata)
    key = f"{name}_matches"
    if key in adata.varm:
        matrix = adata.varm[key]
        if not sparse.issparse(matrix):
            matrix = sparse.csr_matrix(np.asarray(matrix))
        result = matrix.tocsr()
        if result.shape[0] != adata.n_vars:
            raise DimensionError(
                f"Motif match matrix has {result.shape[0]} peak rows but "
                f"AnnData has {adata.n_vars} peaks"
            )
        return result.astype(np.float64)
    if key in adata.uns and sparse.issparse(adata.uns[key]):
        return adata.uns[key].tocsr().astype(np.float64)
    raise ValidationError(
        f"Motif annotation {name!r} not found. Run add_motif_annotations() first."
    )


def get_peak_annotation(adata: ad.AnnData, name: str | None = None) -> dict[str, Any]:
    """Return motif annotation metadata and matches stored in AnnData."""
    require_anndata(adata)
    resolved = _resolve_annotation_name(adata, name)
    matches = get_matches(adata, resolved)
    motif_names = np.asarray(
        adata.uns.get(f"{resolved}_motif_names", []), dtype=str
    ).tolist()
    motif_ids = np.asarray(
        adata.uns.get(f"{resolved}_motif_ids", motif_names), dtype=str
    ).tolist()
    motif_tf_names = np.asarray(
        adata.uns.get(f"{resolved}_motif_tf_names", motif_names),
        dtype=str,
    ).tolist()
    params = dict(adata.uns.get(f"{resolved}_motif_params", {}))
    pwms = _unpack_pwms(
        adata,
        resolved,
        motif_names,
        motif_ids,
        motif_tf_names,
    )
    return {
        "name": resolved,
        "motif_set": params.get("motif_set", "Custom"),
        "params": params,
        "motif_names": motif_names,
        "motif_tf_names": motif_tf_names,
        "motif_ids": motif_ids,
        "pwm_names": motif_names,
        "pwm_ids": motif_ids,
        "pwms": pwms,
        "matches": matches,
        "pwm_matrices": {
            pwm.id: np.asarray(pwm.matrix, dtype=float) for pwm in pwms
        },
    }


def get_motif_pwms(adata: ad.AnnData, name: str = "Motif") -> list[PWMatrix]:
    return list(get_peak_annotation(adata, name)["pwms"])


def get_motif_pwm_matrix(
    adata: ad.AnnData,
    motif_name: str,
    name: str = "Motif",
) -> np.ndarray:
    for pwm in get_motif_pwms(adata, name):
        if motif_name in {pwm.name, pwm.id, pwm.tf_name}:
            return np.asarray(pwm.matrix, dtype=float)
    raise ValidationError(
        f"Motif {motif_name!r} not found in annotation {name!r}"
    )


def query_motifs_in_peaks(
    adata: ad.AnnData,
    peaks: Any | None = None,
    name: str = "Motif",
) -> pd.DataFrame | dict[str, list[str]]:
    """Return motif content for all peaks or selected genomic intervals."""
    require_anndata(adata)
    matches = get_matches(adata, name)
    motif_names = _get_motif_names(adata, name)
    coordinates = get_peak_coordinates(adata)
    peak_labels = get_peak_labels(coordinates)

    if peaks is None:
        return pd.DataFrame(
            matches.toarray().astype(int),
            index=peak_labels,
            columns=motif_names,
        )

    if isinstance(peaks, str):
        peaks = [peaks]
    query = coerce_peak_table(peaks, allow_strings=True)
    query_labels = get_peak_labels(query).tolist()
    label_to_index = {label: i for i, label in enumerate(peak_labels)}
    output: dict[str, list[str]] = {}
    for label in query_labels:
        row_index = label_to_index.get(label)
        if row_index is None:
            output[label] = []
            continue
        row = matches.getrow(row_index).toarray().ravel()
        output[label] = [
            motif_names[index] for index in np.flatnonzero(row > 0)
        ]
    return output


def get_positions(
    adata: ad.AnnData,
    name: str = "Motif",
    motifs: str | Iterable[str] | None = None,
    genome_fasta: str | Path | None = None,
    peak_coordinates: Any | None = None,
    threads: int | None = None,
    backend: Literal["auto", "cython", "numpy"] = "auto",
) -> dict[str, list[tuple[str, int, str]]]:
    """Return matched genomic motif positions and strands for an annotation."""
    require_anndata(adata)
    annotation = get_peak_annotation(adata, name)
    pwms = list(annotation["pwms"])
    if motifs is not None:
        requested = [motifs] if isinstance(motifs, str) else list(motifs)
        requested_lower = {str(item).lower() for item in requested}
        pwms = [
            pwm
            for pwm in pwms
            if pwm.name.lower() in requested_lower
            or pwm.id.lower() in requested_lower
            or pwm.tf_name.lower() in requested_lower
        ]
        if not pwms:
            raise ValidationError(f"Requested motifs not found: {requested}")

    coordinates = get_peak_coordinates(adata, peak_coordinates)
    fasta_path = resolve_genome_fasta(adata, genome_fasta)
    sequences = extract_peak_sequences(coordinates, fasta_path)
    params = annotation["params"]
    cut_off = params.get("cut_off", 5e-5)
    rows, cols, offsets, strands = _scan_sequences_chunked(
        pwms,
        sequences,
        cut_off=cut_off,
        threads=threads,
        backend=backend,
    )

    chroms = coordinates["chrom"].to_numpy()
    peak_starts = coordinates["start"].to_numpy(dtype=np.int64)
    result: dict[str, list[tuple[str, int, str]]] = {}
    for row, col, offset, strand_code in zip(rows, cols, offsets, strands):
        pwm = pwms[int(col)]
        peak_index = int(row)
        position = int(peak_starts[peak_index] + int(offset))
        strand = "+" if int(strand_code) == 0 else "-"
        result.setdefault(pwm.name, []).append(
            (str(chroms[peak_index]), position, strand)
        )
    for values in result.values():
        values.sort(key=lambda item: (item[0], item[1], item[2]))
    return result


def attach_motif_positions(
    adata: ad.AnnData,
    name: str = "Motif",
    motifs: str | Iterable[str] | None = None,
    genome_fasta: str | Path | None = None,
    *,
    peak_coordinates: Any | None = None,
    threads: int | None = None,
    backend: Literal["auto", "cython", "numpy"] = "auto",
    force: bool = False,
) -> ad.AnnData:
    """Store motif site coordinates in ``adata.uns`` for genome-track plotting."""
    require_anndata(adata)
    genome = dict(adata.uns.get("genome", {}))
    if (
        not force
        and isinstance(genome.get("motifs"), pd.DataFrame)
        and f"{name}_positions" in adata.uns
    ):
        return adata

    positions = get_positions(
        adata,
        name=name,
        motifs=motifs,
        genome_fasta=genome_fasta,
        peak_coordinates=peak_coordinates,
        threads=threads,
        backend=backend,
    )
    widths = {pwm.name: pwm.width for pwm in get_motif_pwms(adata, name)}
    rows: list[dict[str, Any]] = []
    for motif_name, entries in positions.items():
        width = int(widths.get(motif_name, 1))
        for chrom, start, strand in entries:
            rows.append(
                {
                    "chrom": str(chrom),
                    "start": int(start),
                    "end": int(start) + width,
                    "name": str(motif_name),
                    "motif": str(motif_name),
                    "strand": str(strand),
                }
            )
    frame = pd.DataFrame(
        rows,
        columns=["chrom", "start", "end", "name", "motif", "strand"],
    )
    adata.uns[f"{name}_positions"] = frame
    genome["motifs"] = frame
    adata.uns["genome"] = genome
    return adata


def peak_anno_enrichment(
    adata: ad.AnnData,
    marker_features: Mapping[str, Any],
    peak_annotation: str = "Motif",
    matches: sparse.spmatrix | None = None,
    cut_off: str = "FDR <= 0.1 & Log2FC >= 0.5",
    background: str = "all",
    verbose: bool = True,
) -> dict[str, Any]:
    """Hypergeometric motif enrichment on peak-level marker assays."""
    require_anndata(adata)
    timer = Timer()
    match_matrix = (
        get_matches(adata, peak_annotation)
        if matches is None
        else sparse.csc_matrix(matches)
    )
    n_peaks, n_motifs = match_matrix.shape
    if n_peaks != adata.n_vars:
        raise DimensionError(
            f"Match matrix has {n_peaks} peak rows but AnnData has {adata.n_vars}"
        )

    groups = list(marker_features.get("groups", []))
    assays_input = marker_features.get("assays")
    if not groups or not isinstance(assays_input, Mapping):
        raise ValidationError(
            "marker_features must contain 'groups' and an 'assays' mapping"
        )

    features = marker_features.get("features")
    order = _feature_alignment_order(adata, features, n_peaks)
    assays: dict[str, np.ndarray] = {}
    for assay_name, values in assays_input.items():
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            if array.shape[0] != n_peaks:
                raise DimensionError(
                    f"Assay {assay_name!r} has length {array.shape[0]}, expected {n_peaks}"
                )
            array = np.repeat(array[:, None], len(groups), axis=1)
        elif array.ndim == 2:
            if array.shape != (n_peaks, len(groups)):
                raise DimensionError(
                    f"Assay {assay_name!r} has shape {array.shape}, expected "
                    f"({n_peaks}, {len(groups)})"
                )
        else:
            raise DimensionError(f"Assay {assay_name!r} must be one- or two-dimensional")
        assays[str(assay_name)] = array[order]

    pass_matrix = _eval_cutoff(assays, cut_off, n_peaks, len(groups))
    all_background = _enrichment_background(adata, background, n_peaks)
    match_csc = match_matrix.tocsc()
    motif_names = _get_motif_names(adata, peak_annotation)
    if len(motif_names) != n_motifs:
        motif_names = [f"motif_{index}" for index in range(n_motifs)]

    result_by_group: dict[str, pd.DataFrame] = {}
    for group_index, group in enumerate(groups):
        selected = np.flatnonzero(pass_matrix[:, group_index])
        if selected.size == 0:
            continue
        result_by_group[group] = _compute_enrichment(
            match_csc,
            selected,
            all_background,
        )
        if verbose:
            log_message(
                f"Enriched {len(selected)} marker peaks for group {group!r}",
                verbose=True,
            )

    assay_names = [
        "mlog10Padj",
        "mlog10P",
        "Enrichment",
        "CompareFrequency",
        "nCompare",
        "CompareProportion",
        "BackgroundFrequency",
        "nBackground",
        "BackgroundProportion",
    ]
    out_assays = {
        assay: np.full((n_motifs, len(groups)), np.nan, dtype=float)
        for assay in assay_names
    }
    for group_index, group in enumerate(groups):
        frame = result_by_group.get(group)
        if frame is None:
            continue
        for assay in assay_names:
            out_assays[assay][:, group_index] = frame[assay].to_numpy()

    if verbose:
        log_elapsed("peak_anno_enrichment complete", timer, verbose=True)
    return {
        "assays": out_assays,
        "groups": groups,
        "motif_names": motif_names,
    }


def enrich_motifs(
    adata: ad.AnnData,
    marker_features: Mapping[str, Any],
    peak_annotation: str = "Motif",
    cut_off: str = "FDR <= 0.1 & Log2FC >= 0.5",
    top_n: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """Return a tidy top-motif enrichment table from marker assays."""
    enrichment = peak_anno_enrichment(
        adata,
        marker_features,
        peak_annotation=peak_annotation,
        cut_off=cut_off,
        verbose=verbose,
    )
    assays = enrichment["assays"]
    groups = enrichment["groups"]
    motif_names = enrichment["motif_names"]
    scores = assays["mlog10Padj"]
    rows: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        order = np.argsort(-scores[:, group_index], kind="stable")
        for rank_index, motif_index in enumerate(order[:top_n], start=1):
            rows.append(
                {
                    "group": group,
                    "motif_id": motif_names[motif_index],
                    "motif_name": motif_names[motif_index],
                    "mlog10Padj": scores[motif_index, group_index],
                    "enrichment": assays["Enrichment"][motif_index, group_index],
                    "rank": rank_index,
                }
            )
    return pd.DataFrame(rows)


def motif_group_enrichment(
    adata: ad.AnnData,
    groupby: str,
    *,
    peak_annotation: str = "Motif",
    layer: str | None = None,
    fdr_cutoff: float = 0.1,
    mean_diff: float = 0.1,
    top_n: int | None = 10,
    background: str = "all",
) -> pd.DataFrame:
    """Find accessible marker peaks per group and rank motif enrichment."""
    require_anndata(adata)
    if groupby not in adata.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")
    group_series = adata.obs[groupby]
    if group_series.isna().any():
        raise ValidationError(f"obs[{groupby!r}] contains missing values")
    groups = _observed_levels(group_series)
    if len(groups) < 2:
        raise ValidationError("motif_group_enrichment requires at least two groups")

    matrix = get_peak_matrix(adata, layer=layer)
    matches = get_matches(adata, peak_annotation).tocsr()
    motif_names = _get_motif_names(adata, peak_annotation)
    if len(motif_names) != matches.shape[1]:
        motif_names = [f"motif_{index}" for index in range(matches.shape[1])]
    motif_ids = _get_motif_ids(adata, peak_annotation)
    if len(motif_ids) != matches.shape[1]:
        motif_ids = motif_names
    background_indices = _enrichment_background(adata, background, adata.n_vars)
    group_values = group_series.to_numpy()

    rows: list[dict[str, Any]] = []
    for group in groups:
        mask = group_values == group
        mean_group, var_group = _sparse_mean_var(matrix[mask])
        mean_rest, var_rest = _sparse_mean_var(matrix[~mask])
        diff = mean_group - mean_rest
        pvalues = _welch_t_pvalues(
            mean_group,
            var_group,
            int(mask.sum()),
            mean_rest,
            var_rest,
            int((~mask).sum()),
        )
        adjusted = _bh_fdr(pvalues)
        selected = np.flatnonzero(
            (adjusted <= fdr_cutoff)
            & (diff >= mean_diff)
            & np.isfinite(diff)
            & np.isfinite(adjusted)
        )

        match_counts = np.asarray(
            matches[background_indices, :].sum(axis=0)
        ).ravel()
        selected_counts = (
            np.asarray(matches[selected, :].sum(axis=0)).ravel()
            if selected.size
            else np.zeros(matches.shape[1], dtype=float)
        )
        n_selected = int(selected.size)
        n_background = int(background_indices.size)
        motif_rows: list[dict[str, Any]] = []
        for motif_index in range(matches.shape[1]):
            k = int(selected_counts[motif_index])
            total_matches = int(match_counts[motif_index])
            if k > 0 and total_matches > 0 and n_selected > 0 and n_background > total_matches:
                pvalue = float(
                    hypergeom.sf(k - 1, n_background, total_matches, n_selected)
                )
            else:
                pvalue = 1.0
            p_adjusted = min(pvalue * max(matches.shape[1], 1), 1.0)
            enrichment = (
                (k / n_selected) / (total_matches / n_background)
                if n_selected > 0 and total_matches > 0 and n_background > 0
                else 0.0
            )
            motif_rows.append(
                {
                    "group": group,
                    "motif_id": motif_ids[motif_index],
                    "motif_name": motif_names[motif_index],
                    "pvalue": pvalue,
                    "pvalue_adjusted": p_adjusted,
                    "mlog10_padj": -np.log10(max(p_adjusted, 1e-300)),
                    "enrichment": enrichment,
                    "compare_count": k,
                    "background_count": total_matches,
                    "n_compare": n_selected,
                    "n_background": n_background,
                }
            )
        motif_frame = pd.DataFrame(motif_rows)
        if motif_frame.empty:
            continue
        motif_frame = motif_frame.sort_values(
            ["mlog10_padj", "motif_name"],
            ascending=[False, True],
            kind="stable",
        ).reset_index(drop=True)
        motif_frame["rank"] = np.arange(1, len(motif_frame) + 1)
        if top_n is not None:
            motif_frame = motif_frame.head(top_n)
        rows.extend(motif_frame.to_dict(orient="records"))

    result = pd.DataFrame(rows)
    adata.uns["motif_group_enrichment"] = result.to_dict(orient="list")
    return result


def _resolve_database_key(motif_set: str, *, species: str | None) -> str:
    lowered = motif_set.lower()
    if lowered.startswith("jaspar"):
        return "jaspar_core"
    if lowered in {"cisbp", "cis-bp"}:
        species_lower = (species or "").lower()
        if any(token in species_lower for token in ("mouse", "mm10", "mm9", "mus")):
            return "cisbp_mouse_v1"
        return "cisbp_human_v1"
    supported = {
        "jaspar_core",
        "cisbp_human_v1",
        "cisbp_human_v2",
        "cisbp_mouse_v1",
        "cisbp_mouse_v2",
        "homer",
        "encode",
    }
    normalized = lowered.replace("-", "_")
    if normalized in supported:
        return normalized
    raise ValidationError(
        f"Unknown motif database {motif_set!r}. Supported: JASPAR2020, cisbp, "
        "homer, encode, or a local .npz/.pfm/.txt file"
    )


def _load_npz_database(path: Path, *, min_width: int) -> list[PWMatrix]:
    if not path.exists():
        raise FileNotFoundError(f"Bundled PWM database not found: {path}")
    with np.load(path) as data:
        names = [str(value) for value in data["names"]]
        short_names = [str(value) for value in data["short_names"]]
        matrices = np.asarray(data["matrices"], dtype=float)
        widths = np.asarray(data["widths"], dtype=int)
    pwms: list[PWMatrix] = []
    for index, (motif_id, name, width) in enumerate(
        zip(names, short_names, widths)
    ):
        if int(width) < min_width:
            continue
        matrix = matrices[index, :, : int(width)]
        column_sums = matrix.sum(axis=0, keepdims=True)
        if np.any(column_sums <= 0):
            continue
        matrix = matrix / column_sums
        pwms.append(
            PWMatrix(
                pwm_id=motif_id,
                name=name,
                tf_name=name,
                matrix=matrix,
                bg=np.full(4, 0.25),
            )
        )
    return pwms


def _load_pwm_file(path: Path, *, min_width: int) -> list[PWMatrix]:
    if path.suffix.lower() == ".npz":
        return _load_npz_database(path, min_width=min_width)
    return _parse_jaspar_pfm(path, min_width=min_width)


def _parse_jaspar_pfm(path: Path, *, min_width: int) -> list[PWMatrix]:
    pwms: list[PWMatrix] = []
    header: dict[str, str] | None = None
    matrix_lines: list[str] = []

    def flush() -> None:
        nonlocal header, matrix_lines
        if header is None or not matrix_lines:
            header = None
            matrix_lines = []
            return
        rows: list[list[float]] = []
        for line in matrix_lines:
            numbers = [
                float(value)
                for value in re.findall(r"[+-]?\d+(?:\.\d+)?", line)
            ]
            if numbers:
                rows.append(numbers)
        if len(rows) == 4 and len(rows[0]) >= min_width:
            matrix = np.asarray(rows, dtype=float)
            column_sums = matrix.sum(axis=0, keepdims=True)
            if np.all(column_sums > 0):
                matrix = matrix / column_sums
                pwms.append(
                    PWMatrix(
                        pwm_id=header.get("id", ""),
                        name=header.get("name") or header.get("id", ""),
                        tf_name=header.get("name") or header.get("id", ""),
                        matrix=matrix,
                    )
                )
        header = None
        matrix_lines = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                parts = line[1:].split("\t")
                header = {
                    "id": parts[0] if parts else "",
                    "name": parts[1] if len(parts) > 1 else (parts[0] if parts else ""),
                }
            elif header is not None:
                matrix_lines.append(line)
    flush()
    return pwms


def _is_valid_pwm(pwm: PWMatrix) -> bool:
    matrix = np.asarray(pwm.matrix, dtype=float)
    return (
        matrix.ndim == 2
        and matrix.shape[0] == 4
        and matrix.shape[1] > 0
        and np.isfinite(matrix).all()
        and bool((matrix.sum(axis=0) > 0.01).all())
    )


def _log_odds(pwm: PWMatrix) -> np.ndarray:
    background = pwm.bg.reshape(4, 1)
    return np.log2(
        np.maximum(np.asarray(pwm.matrix, dtype=float), 1e-8)
        / np.maximum(background, 1e-8)
    )


def _threshold_for_pwm(
    log_odds: np.ndarray,
    background: np.ndarray,
    cut_off: float | None,
) -> float:
    max_score = float(log_odds.max(axis=0).sum())
    if cut_off is None:
        return 0.7 * max_score
    if not 0.0 < float(cut_off) < 1.0:
        raise ValueError("cut_off must be between 0 and 1, or None")
    position_means = (background[:, None] * log_odds).sum(axis=0)
    position_vars = (
        background[:, None] * (log_odds - position_means[None, :]) ** 2
    ).sum(axis=0)
    mean = float(position_means.sum())
    variance = float(position_vars.sum())
    sd = float(np.sqrt(max(variance, 0.0)))
    if sd <= 1e-12:
        threshold = max_score
    else:
        threshold = mean + float(norm.isf(cut_off)) * sd
    return float(min(threshold, max_score))


def _prepare_scan_arrays(
    pwms: Sequence[PWMatrix],
    cut_off: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.empty(len(pwms), dtype=np.int32)
    widths = np.empty(len(pwms), dtype=np.int32)
    thresholds = np.empty(len(pwms), dtype=np.float64)
    parts: list[np.ndarray] = []
    offset = 0
    for index, pwm in enumerate(pwms):
        scores = _log_odds(pwm)
        offsets[index] = offset
        widths[index] = int(scores.shape[1])
        thresholds[index] = _threshold_for_pwm(scores, pwm.bg, cut_off)
        parts.append(scores.ravel(order="C"))
        offset += int(scores.size)
    return (
        np.ascontiguousarray(np.concatenate(parts), dtype=np.float64),
        offsets,
        widths,
        thresholds,
    )


def _encode_sequences(sequences: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    n_sequences = len(sequences)
    max_length = max((len(sequence) for sequence in sequences), default=0)
    codes = np.full((n_sequences, max_length), -1, dtype=np.int8)
    lengths = np.zeros(n_sequences, dtype=np.int32)
    lookup = np.full(256, -1, dtype=np.int8)
    for base, code in _BASE_ORDER.items():
        lookup[ord(base)] = code
        lookup[ord(base.lower())] = code
    for index, sequence in enumerate(sequences):
        encoded = np.frombuffer(
            sequence.encode("ascii", errors="ignore"),
            dtype=np.uint8,
        )
        length = len(encoded)
        lengths[index] = length
        codes[index, :length] = lookup[encoded]
    return codes, lengths


def _scan_sequences(
    pwms: Sequence[PWMatrix],
    sequences: Sequence[str],
    *,
    cut_off: float | None,
    threads: int | None,
    backend: Literal["auto", "cython", "numpy"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not pwms:
        raise ValidationError("At least one PWM is required")
    if not sequences:
        raise ValidationError("At least one peak sequence is required")
    pwm_data, offsets, widths, thresholds = _prepare_scan_arrays(pwms, cut_off)
    codes, lengths = _encode_sequences(sequences)
    n_threads = int(threads or max(1, (os.cpu_count() or 2) // 2))

    if backend in {"auto", "cython"}:
        try:
            from .pwmscan import _scan_cy

            rows, cols, local_offsets, strands = _scan_cy.scan_positions(
                np.ascontiguousarray(codes),
                np.ascontiguousarray(lengths),
                pwm_data,
                offsets,
                widths,
                thresholds,
                n_threads=n_threads,
            )
            return (
                np.asarray(rows, dtype=np.int32),
                np.asarray(cols, dtype=np.int32),
                np.asarray(local_offsets, dtype=np.int32),
                np.asarray(strands, dtype=np.int8),
            )
        except ImportError:
            if backend == "cython":
                raise
    return _scan_sequences_numpy(
        codes,
        lengths,
        pwm_data,
        offsets,
        widths,
        thresholds,
    )


def _scan_sequences_chunked(
    pwms: Sequence[PWMatrix],
    sequences: Sequence[str],
    *,
    cut_off: float | None,
    threads: int | None,
    backend: Literal["auto", "cython", "numpy"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    offset_parts: list[np.ndarray] = []
    strand_parts: list[np.ndarray] = []
    for start in range(0, len(sequences), _SCAN_CHUNK_SIZE):
        stop = min(start + _SCAN_CHUNK_SIZE, len(sequences))
        rows, cols, offsets, strands = _scan_sequences(
            pwms,
            sequences[start:stop],
            cut_off=cut_off,
            threads=threads,
            backend=backend,
        )
        rows_parts.append(rows + start)
        cols_parts.append(cols)
        offset_parts.append(offsets)
        strand_parts.append(strands)
    if not rows_parts:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i.copy(), empty_i.copy(), np.empty(0, dtype=np.int8)
    return (
        np.concatenate(rows_parts),
        np.concatenate(cols_parts),
        np.concatenate(offset_parts),
        np.concatenate(strand_parts),
    )


def _scan_sequences_numpy(
    codes: np.ndarray,
    lengths: np.ndarray,
    pwm_data: np.ndarray,
    pwm_offsets: np.ndarray,
    pwm_widths: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows: list[int] = []
    cols: list[int] = []
    local_offsets: list[int] = []
    strands: list[int] = []
    for peak_index in range(codes.shape[0]):
        length = int(lengths[peak_index])
        if length < 5:
            continue
        sequence = codes[peak_index, :length]
        reverse = np.where(sequence >= 0, _COMPLEMENT_CODE[np.maximum(sequence, 0)], -1)
        reverse = reverse[::-1]
        for motif_index in range(pwm_widths.shape[0]):
            width = int(pwm_widths[motif_index])
            if width > length:
                continue
            offset = int(pwm_offsets[motif_index])
            log_odds = pwm_data[offset : offset + width * 4].reshape(4, width)
            threshold = float(thresholds[motif_index])
            plus_score, plus_offset = _best_window(sequence, log_odds, width)
            if plus_offset >= 0 and plus_score >= threshold:
                rows.append(peak_index)
                cols.append(motif_index)
                local_offsets.append(plus_offset)
                strands.append(0)
            minus_score, minus_offset = _best_window(reverse, log_odds, width)
            if minus_offset >= 0 and minus_score >= threshold:
                rows.append(peak_index)
                cols.append(motif_index)
                local_offsets.append(length - minus_offset - width)
                strands.append(1)
    return (
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(local_offsets, dtype=np.int32),
        np.asarray(strands, dtype=np.int8),
    )


def _best_window(
    sequence: np.ndarray,
    log_odds: np.ndarray,
    width: int,
) -> tuple[float, int]:
    if len(sequence) < width:
        return -np.inf, -1
    windows = np.lib.stride_tricks.sliding_window_view(sequence, width)
    valid = np.all(windows >= 0, axis=1)
    if not np.any(valid):
        return -np.inf, -1
    valid_windows = windows[valid]
    scores = np.zeros(valid_windows.shape[0], dtype=float)
    for position in range(width):
        scores += log_odds[valid_windows[:, position], position]
    best_index = int(np.argmax(scores))
    positions = np.flatnonzero(valid)
    return float(scores[best_index]), int(positions[best_index])


def _matches_from_scan(
    rows: np.ndarray,
    cols: np.ndarray,
    n_peaks: int,
    n_motifs: int,
) -> sparse.csr_matrix:
    if rows.size == 0:
        return sparse.csr_matrix((n_peaks, n_motifs), dtype=np.float64)
    matrix = sparse.coo_matrix(
        (
            np.ones(rows.size, dtype=np.float64),
            (rows.astype(np.int64), cols.astype(np.int64)),
        ),
        shape=(n_peaks, n_motifs),
    ).tocsr()
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def _pack_pwms(
    pwms: Sequence[PWMatrix],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_width = max(pwm.width for pwm in pwms)
    matrices = np.zeros((len(pwms), 4, max_width), dtype=np.float32)
    widths = np.empty(len(pwms), dtype=np.int32)
    backgrounds = np.empty((len(pwms), 4), dtype=np.float32)
    for index, pwm in enumerate(pwms):
        widths[index] = pwm.width
        matrices[index, :, : pwm.width] = pwm.matrix.astype(np.float32)
        backgrounds[index] = pwm.bg.astype(np.float32)
    return matrices, widths, backgrounds


def _unique_motif_names(raw_names: Sequence[str]) -> list[str]:
    counts = Counter(raw_names)
    positions: Counter[str] = Counter()
    output: list[str] = []
    for raw_name in raw_names:
        if counts[raw_name] > 1:
            positions[raw_name] += 1
            output.append(f"{raw_name}_{positions[raw_name]}")
        else:
            output.append(str(raw_name))
    return output


def _unpack_pwms(
    adata: ad.AnnData,
    name: str,
    motif_names: Sequence[str],
    motif_ids: Sequence[str],
    motif_tf_names: Sequence[str] | None = None,
) -> list[PWMatrix]:
    matrices = adata.uns.get(f"{name}_pwm_matrices")
    widths = adata.uns.get(f"{name}_pwm_widths")
    backgrounds = adata.uns.get(f"{name}_pwm_bg")
    if matrices is None or widths is None:
        return []
    matrices_array = np.asarray(matrices, dtype=float)
    widths_array = np.asarray(widths, dtype=int)
    bg_array = (
        np.full((len(widths_array), 4), 0.25, dtype=float)
        if backgrounds is None
        else np.asarray(backgrounds, dtype=float)
    )
    pwms: list[PWMatrix] = []
    for index, width in enumerate(widths_array):
        pwm_name = motif_names[index] if index < len(motif_names) else f"motif_{index}"
        pwm_id = motif_ids[index] if index < len(motif_ids) else pwm_name
        tf_name = (
            motif_tf_names[index]
            if motif_tf_names is not None and index < len(motif_tf_names)
            else pwm_name
        )
        pwms.append(
            PWMatrix(
                pwm_id=pwm_id,
                name=pwm_name,
                tf_name=tf_name,
                matrix=matrices_array[index, :, : int(width)],
                bg=bg_array[index] if index < len(bg_array) else None,
            )
        )
    return pwms


def _resolve_annotation_name(adata: ad.AnnData, name: str | None) -> str:
    if name is not None:
        return name
    if "Motif_matches" in adata.varm:
        return "Motif"
    candidates = [
        key[: -len("_matches")]
        for key in adata.varm
        if str(key).endswith("_matches")
    ]
    if not candidates:
        raise ValidationError("No motif annotations are stored in AnnData")
    return candidates[0]


def _get_motif_names(adata: ad.AnnData, name: str) -> list[str]:
    names = adata.uns.get(f"{name}_motif_names")
    if names is None:
        return []
    return np.asarray(names, dtype=str).tolist()


def _get_motif_ids(adata: ad.AnnData, name: str) -> list[str]:
    ids = adata.uns.get(f"{name}_motif_ids")
    if ids is None:
        return _get_motif_names(adata, name)
    return np.asarray(ids, dtype=str).tolist()


def _feature_alignment_order(
    adata: ad.AnnData,
    features: Any | None,
    n_peaks: int,
) -> np.ndarray:
    if features is None:
        return np.arange(n_peaks, dtype=np.int64)
    values = np.asarray(features)
    if values.ndim != 1 or len(values) != n_peaks:
        raise DimensionError(
            f"marker_features['features'] must have length {n_peaks}"
        )
    var_names = [str(value) for value in adata.var_names]
    labels = get_peak_labels(get_peak_coordinates(adata)).tolist()
    for reference in (var_names, labels):
        lookup = {value: index for index, value in enumerate(reference)}
        if all(str(value) in lookup for value in values):
            order = np.empty(n_peaks, dtype=np.int64)
            for position, value in enumerate(values):
                order[lookup[str(value)]] = position
            return order
    return np.arange(n_peaks, dtype=np.int64)


def _eval_cutoff(
    assays: Mapping[str, np.ndarray],
    cut_off: str,
    n_features: int,
    n_groups: int,
) -> np.ndarray:
    namespace = {"__builtins__": {}}
    for name, matrix in assays.items():
        array = np.asarray(matrix, dtype=float)
        if array.shape != (n_features, n_groups):
            raise DimensionError(
                f"Assay {name!r} has shape {array.shape}, expected "
                f"({n_features}, {n_groups})"
            )
        namespace[str(name)] = array
    expression = re.sub(
        r"([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?)\s*"
        r"(<=|>=|==|!=|<|>)\s*"
        r"([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?)",
        r"(\1 \2 \3)",
        cut_off,
    )
    try:
        result = eval(expression, namespace, {})
    except Exception as error:
        raise ValidationError(f"Invalid cut_off expression: {cut_off!r}") from error
    return np.asarray(result, dtype=bool)


def _enrichment_background(
    adata: ad.AnnData,
    background: str,
    n_peaks: int,
) -> np.ndarray:
    if str(background).lower() in {"all", "peaks"}:
        return np.arange(n_peaks, dtype=np.int64)
    if str(background).lower() in {"bgd", "background", "background_peaks"}:
        bgd = adata.uns.get("background_peaks")
        if bgd is not None:
            indices = np.unique(np.asarray(bgd, dtype=np.int64).ravel())
            indices = indices[(indices >= 0) & (indices < n_peaks)]
            if indices.size:
                return indices
    return np.arange(n_peaks, dtype=np.int64)


def _compute_enrichment(
    matches: sparse.csc_matrix,
    compare_idx: np.ndarray,
    background_idx: np.ndarray,
) -> pd.DataFrame:
    compare_matrix = matches[compare_idx, :]
    background_matrix = matches[background_idx, :]
    k = np.asarray(compare_matrix.sum(axis=0)).ravel()
    population = np.asarray(background_matrix.sum(axis=0)).ravel()
    sample_size = len(compare_idx)
    population_size = len(background_idx)

    mlog10p = np.zeros(len(k), dtype=float)
    for index, observed in enumerate(k):
        observed_i = int(observed)
        total_i = int(population[index])
        if (
            observed_i > 0
            and total_i > 0
            and population_size > total_i
            and sample_size > 0
        ):
            pvalue = float(
                hypergeom.sf(
                    observed_i - 1,
                    population_size,
                    total_i,
                    sample_size,
                )
            )
            mlog10p[index] = -np.log10(max(pvalue, 1e-300))
    mlog10_padj = np.maximum(
        mlog10p - np.log10(max(len(k), 1)),
        0.0,
    )
    enrichment = np.divide(
        k / max(sample_size, 1),
        population / max(population_size, 1),
        out=np.zeros_like(k, dtype=float),
        where=(population > 0) & (population_size > 0),
    )
    return pd.DataFrame(
        {
            "mlog10Padj": np.round(mlog10_padj, 4),
            "mlog10P": np.round(mlog10p, 4),
            "Enrichment": np.round(enrichment, 4),
            "CompareFrequency": k.astype(float),
            "nCompare": np.full(len(k), float(sample_size)),
            "CompareProportion": np.round(k / max(sample_size, 1), 4),
            "BackgroundFrequency": population.astype(float),
            "nBackground": np.full(len(k), float(population_size)),
            "BackgroundProportion": np.round(
                population / max(population_size, 1), 4
            ),
        }
    )


def _sparse_mean_var(matrix: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    n_rows = matrix.shape[0]
    if n_rows == 0:
        return (
            np.full(matrix.shape[1], np.nan),
            np.full(matrix.shape[1], np.nan),
        )
    sums = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
    means = sums / n_rows
    if n_rows == 1:
        return means, np.zeros(matrix.shape[1], dtype=float)
    squared = matrix.multiply(matrix)
    sum_squares = np.asarray(squared.sum(axis=0)).ravel().astype(float)
    variances = (sum_squares - n_rows * means**2) / (n_rows - 1)
    return means, np.maximum(variances, 0.0)


def _welch_t_pvalues(
    mean1: np.ndarray,
    var1: np.ndarray,
    n1: int,
    mean2: np.ndarray,
    var2: np.ndarray,
    n2: int,
) -> np.ndarray:
    if n1 == 0 or n2 == 0:
        return np.ones_like(mean1, dtype=float)
    term1 = var1 / n1
    term2 = var2 / n2
    se2 = term1 + term2
    diff = mean1 - mean2
    pvalues = np.ones_like(diff, dtype=float)
    positive = se2 > 0
    if np.any(positive):
        t_stat = diff[positive] / np.sqrt(se2[positive])
        numerator = se2[positive] ** 2
        denominator = np.zeros_like(numerator)
        if n1 > 1:
            denominator += term1[positive] ** 2 / (n1 - 1)
        if n2 > 1:
            denominator += term2[positive] ** 2 / (n2 - 1)
        df = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, n1 + n2 - 2),
            where=denominator > 0,
        )
        pvalues[positive] = 2.0 * student_t.sf(np.abs(t_stat), df)
    zero_variance = ~positive
    if np.any(zero_variance):
        pvalues[zero_variance] = np.where(
            np.isclose(diff[zero_variance], 0.0),
            1.0,
            0.0,
        )
    return np.clip(pvalues, 0.0, 1.0)


def _bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    adjusted = np.ones_like(values)
    finite = np.isfinite(values)
    if not np.any(finite):
        return adjusted
    finite_values = values[finite]
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    n = len(ranked)
    raw = ranked * n / np.arange(1, n + 1)
    monotone = np.minimum.accumulate(raw[::-1])[::-1]
    result = np.empty(n, dtype=float)
    result[order] = np.minimum(monotone, 1.0)
    adjusted[finite] = result
    return adjusted


def _observed_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


__all__ = [
    "PWMatrix",
    "add_motif_annotations",
    "attach_motif_positions",
    "enrich_motifs",
    "get_matches",
    "get_motif_pwm_matrix",
    "get_motif_pwms",
    "get_peak_annotation",
    "get_positions",
    "load_motif_database",
    "motif_group_enrichment",
    "peak_anno_enrichment",
    "query_motifs_in_peaks",
]
