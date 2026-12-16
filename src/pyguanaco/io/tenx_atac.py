"""Read and convert 10x Genomics ATAC outputs into pyGuanaco AnnData."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


@dataclass
class TenXPeakMatrix:
    matrix: sparse.csr_matrix
    feature_ids: list[str]
    feature_names: list[str]
    feature_types: list[str]
    barcodes: list[str]


def read_10x_atac(
    input_dir: str | Path,
    *,
    matrix_kind: Literal["filtered", "raw"] = "filtered",
    sample: str | None = None,
    gtf_path: str | Path | None = None,
    genome_fasta: str | Path | None = None,
    min_peaks: int = 0,
    min_fragments: int = 0,
    skip_lsa_loadings: bool = False,
) -> ad.AnnData:
    """Read a 10x ATAC ``outs`` directory into a pyGuanaco-ready AnnData."""
    outs = _resolve_outs_directory(Path(input_dir))
    if matrix_kind not in {"filtered", "raw"}:
        raise ValueError("matrix_kind must be 'filtered' or 'raw'")
    if min_peaks < 0 or min_fragments < 0:
        raise ValueError("min_peaks and min_fragments must be non-negative")
    sample_name = sample or _derive_sample_name(outs)

    matrix_dir = outs / f"{matrix_kind}_peak_bc_matrix"
    h5_path = outs / f"{matrix_kind}_peak_bc_matrix.h5"
    if h5_path.exists():
        tenx = _read_10x_h5(h5_path)
    elif matrix_dir.is_dir():
        tenx = _read_10x_mtx_directory(matrix_dir)
    else:
        raise FileNotFoundError(f"No {matrix_kind} peak matrix found in {outs}")

    _validate_tenx_matrix(tenx)
    _validate_peak_feature_types(tenx.feature_types)
    peaks_path = outs / "peaks.bed"
    if not peaks_path.exists():
        peaks_path = matrix_dir / "peaks.bed"
    if not peaks_path.exists():
        raise FileNotFoundError(f"Peaks BED not found: {peaks_path}")
    coordinates = _align_peak_coordinates(
        _read_peak_bed(peaks_path), tenx.feature_ids
    )

    obs = _build_observation_table(
        outs, tenx.barcodes, tenx.matrix, sample=sample_name
    )
    var = pd.DataFrame(
        {
            "chrom": coordinates["chrom"].to_numpy(),
            "start": coordinates["start"].to_numpy(dtype=np.int64),
            "end": coordinates["end"].to_numpy(dtype=np.int64),
            "width": (
                coordinates["end"].to_numpy(dtype=np.int64)
                - coordinates["start"].to_numpy(dtype=np.int64)
            ).astype(np.int32),
        },
        index=pd.Index(tenx.feature_ids),
    )

    keep = np.ones(len(tenx.barcodes), dtype=bool)
    if min_peaks > 0:
        keep &= obs["n_peaks"].to_numpy() >= min_peaks
    if min_fragments > 0:
        if "n_fragments" not in obs:
            raise ValueError(
                "min_fragments requested but singlecell.csv has no fragment count"
            )
        keep &= (
            pd.to_numeric(obs["n_fragments"], errors="coerce")
            .fillna(-1)
            .to_numpy()
            >= min_fragments
        )
    if not np.any(keep):
        raise ValueError("No cells remain after applying QC filters")
    matrix = tenx.matrix
    if not np.all(keep):
        selected = np.flatnonzero(keep)
        matrix = matrix[selected]
        obs = obs.iloc[selected].copy()
        barcodes = [tenx.barcodes[index] for index in selected]
    else:
        barcodes = list(tenx.barcodes)

    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.obs_names = pd.Index(barcodes)
    adata.var_names = pd.Index(tenx.feature_ids)
    adata.uns["sample"] = sample_name
    adata.uns["matrix_kind"] = matrix_kind
    adata.uns["source"] = {
        "input_directory": str(outs),
        "matrix_kind": matrix_kind,
        "sample": sample_name,
        "converter": "pyguanaco.io.tenx_atac",
    }
    fragments_path = outs / "fragments.tsv.gz"
    if fragments_path.exists():
        adata.uns["fragments_path"] = str(fragments_path)

    warnings_list: list[str] = []
    _attach_cellranger_summary(adata, outs)
    _attach_peak_annotation(adata, outs, warnings_list)
    _attach_lsa(
        adata,
        outs,
        include_loadings=not skip_lsa_loadings,
        warnings_list=warnings_list,
    )
    _attach_projection(
        adata,
        outs,
        analysis_name="tsne",
        obsm_key="X_tsne",
        warnings_list=warnings_list,
    )
    _attach_projection(
        adata,
        outs,
        analysis_name="umap",
        obsm_key="X_umap",
        warnings_list=warnings_list,
    )
    _attach_clusters(adata, outs, warnings_list)
    _attach_cellranger_motifs(adata, outs, warnings_list)
    _attach_genome_metadata(
        adata,
        gtf_path=Path(gtf_path) if gtf_path is not None else None,
        genome_fasta=Path(genome_fasta) if genome_fasta is not None else None,
        warnings_list=warnings_list,
    )
    if warnings_list:
        adata.uns["conversion_warnings"] = np.asarray(warnings_list, dtype=str)
    validate_atac_adata(adata)
    return adata


def process_10x_atac(
    input_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    matrix_kind: Literal["filtered", "raw"] = "filtered",
    sample: str | None = None,
    gtf_path: str | Path | None = None,
    genome_fasta: str | Path | None = None,
    min_peaks: int = 0,
    min_fragments: int = 0,
    compression: Literal["gzip", "lzf", "none"] = "gzip",
    skip_lsa_loadings: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Convert 10x ATAC output and optionally write an H5AD file."""
    started = time.perf_counter()
    adata = read_10x_atac(
        input_dir,
        matrix_kind=matrix_kind,
        sample=sample,
        gtf_path=gtf_path,
        genome_fasta=genome_fasta,
        min_peaks=min_peaks,
        min_fragments=min_fragments,
        skip_lsa_loadings=skip_lsa_loadings,
    )
    if output_path is not None:
        output = Path(output_path)
        _write_h5ad(adata, output, compression=compression)
        if verbose:
            _print_summary(adata, output, time.perf_counter() - started)
    return adata


def validate_atac_adata(adata: ad.AnnData) -> None:
    """Validate the minimal scATAC AnnData contract."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")
    missing = {"chrom", "start", "end"} - set(adata.var.columns)
    if missing:
        raise ValueError(f"AnnData.var is missing peak coordinates: {sorted(missing)}")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("AnnData must contain at least one cell and one peak")
    if not adata.obs_names.is_unique:
        raise ValueError("AnnData has duplicate observation names")
    if not adata.var_names.is_unique:
        raise ValueError("AnnData has duplicate feature names")
    start = pd.to_numeric(adata.var["start"], errors="raise").to_numpy()
    end = pd.to_numeric(adata.var["end"], errors="raise").to_numpy()
    if np.any(start < 0) or np.any(end <= start):
        raise ValueError("Peak coordinates require 0 <= start < end")
    if sparse.issparse(adata.X):
        if adata.X.nnz and adata.X.data.min() < 0:
            raise ValueError("Peak matrix contains negative values")
    elif adata.X.size and np.asarray(adata.X).min() < 0:
        raise ValueError("Peak matrix contains negative values")


def _read_10x_h5(path: Path) -> TenXPeakMatrix:
    with h5py.File(path, "r") as handle:
        group = handle.get("matrix", handle)
        shape = tuple(int(value) for value in group["shape"][:])
        data = np.asarray(group["data"][:])
        indices = _compact_indices(group["indices"][:])
        indptr = _compact_indices(group["indptr"][:])
        barcodes = _decode_strings(group["barcodes"][:])
        features = group["features"] if "features" in group else group["genes"]
        feature_ids = _decode_strings(features["id"][:])
        feature_names = (
            _decode_strings(features["name"][:])
            if "name" in features
            else list(feature_ids)
        )
        feature_types = (
            _decode_strings(features["feature_type"][:])
            if "feature_type" in features
            else ["Unknown"] * len(feature_ids)
        )

    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.int32, copy=False)
    if len(indptr) == shape[1] + 1:
        feature_by_cell = sparse.csc_matrix((data, indices, indptr), shape=shape)
        matrix = feature_by_cell.T.tocsr()
    elif len(indptr) == shape[0] + 1:
        matrix = sparse.csr_matrix((data, indices, indptr), shape=shape)
    else:
        raise ValueError(
            f"10x HDF5 indptr length {len(indptr)} does not match shape {shape}"
        )
    return TenXPeakMatrix(
        matrix=matrix,
        feature_ids=feature_ids,
        feature_names=feature_names,
        feature_types=feature_types,
        barcodes=barcodes,
    )


def _read_10x_mtx_directory(directory: Path) -> TenXPeakMatrix:
    matrix_path = directory / "matrix.mtx"
    if not matrix_path.exists() and (directory / "matrix.mtx.gz").exists():
        matrix_path = directory / "matrix.mtx.gz"
    barcodes_path = directory / "barcodes.tsv"
    if not barcodes_path.exists() and (directory / "barcodes.tsv.gz").exists():
        barcodes_path = directory / "barcodes.tsv.gz"
    if not matrix_path.exists() or not barcodes_path.exists():
        raise FileNotFoundError(f"10x matrix directory is incomplete: {directory}")
    matrix = sparse.csr_matrix(mmread(matrix_path))
    barcodes = [
        line.strip()
        for line in pd.read_csv(
            barcodes_path, header=None, sep="\t", compression="infer"
        ).iloc[:, 0].astype(str)
    ]
    peaks_path = directory / "peaks.bed"
    if not peaks_path.exists():
        peaks_path = directory.parent / "peaks.bed"
    peak_count = len(_read_peak_bed(peaks_path)) if peaks_path.exists() else matrix.shape[0]
    if matrix.shape != (peak_count, len(barcodes)):
        raise ValueError(
            f"Cannot determine matrix orientation for {matrix_path}: "
            f"shape={matrix.shape}, peaks={peak_count}, barcodes={len(barcodes)}"
        )
    feature_ids = _peak_ids_for_directory(directory, peaks_path, peak_count)
    return TenXPeakMatrix(
        matrix=matrix.T.tocsr(),
        feature_ids=feature_ids,
        feature_names=list(feature_ids),
        feature_types=["Peaks"] * len(feature_ids),
        barcodes=barcodes,
    )


def _peak_ids_for_directory(
    directory: Path, peaks_path: Path, peak_count: int
) -> list[str]:
    for name in ("features.tsv.gz", "features.tsv", "genes.tsv"):
        path = directory / name
        if path.exists():
            frame = pd.read_csv(path, sep="\t", header=None, dtype=str)
            return frame.iloc[:, 0].tolist()
    peaks = _read_peak_bed(peaks_path)
    if len(peaks) != peak_count:
        raise ValueError("Peak count does not match peaks.bed")
    return [
        f"{row.chrom}:{int(row.start)}-{int(row.end)}"
        for row in peaks.itertuples(index=False)
    ]


def _read_peak_bed(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Peak BED not found: {path}")
    first_line = ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                first_line = stripped
                break
    if not first_line:
        raise ValueError(f"Peak BED is empty: {path}")
    tokens = re.split(r"\t+", first_line)
    has_header = tokens[0].lower() in {"chrom", "chromosome", "seqnames", "chr"}
    if has_header:
        frame = pd.read_csv(path, sep="\t", usecols=[0, 1, 2])
        frame.columns = ["chrom", "start", "end"]
    else:
        frame = pd.read_csv(
            path,
            sep="\t",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
        )
    frame["chrom"] = frame["chrom"].astype(str)
    frame["start"] = pd.to_numeric(frame["start"], errors="raise").astype(np.int64)
    frame["end"] = pd.to_numeric(frame["end"], errors="raise").astype(np.int64)
    if ((frame["start"] < 0) | (frame["end"] <= frame["start"])).any():
        raise ValueError(f"Invalid peak coordinates in {path}")
    return frame


def _align_peak_coordinates(
    peaks: pd.DataFrame, feature_ids: list[str]
) -> pd.DataFrame:
    if len(peaks) != len(feature_ids):
        raise ValueError(
            f"peaks.bed has {len(peaks)} rows but the matrix has "
            f"{len(feature_ids)} features"
        )
    labels = [
        f"{row.chrom}:{int(row.start)}-{int(row.end)}"
        for row in peaks.itertuples(index=False)
    ]
    if labels == feature_ids:
        return peaks.reset_index(drop=True)
    if len(set(labels)) == len(labels) and set(labels) == set(feature_ids):
        lookup = {label: index for index, label in enumerate(labels)}
        return peaks.iloc[[lookup[feature] for feature in feature_ids]].reset_index(
            drop=True
        )
    raise ValueError("peaks.bed order/coordinates do not match matrix feature IDs")


def _build_observation_table(
    outs: Path,
    barcodes: list[str],
    matrix: sparse.csr_matrix,
    *,
    sample: str,
) -> pd.DataFrame:
    metadata_path = outs / "singlecell.csv"
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path, low_memory=False)
        if "barcode" not in metadata:
            raise ValueError(f"singlecell.csv has no 'barcode' column: {metadata_path}")
        metadata = metadata.drop_duplicates("barcode").set_index("barcode")
        obs = metadata.reindex(barcodes).copy()
    else:
        obs = pd.DataFrame(index=pd.Index(barcodes))
    obs.index = pd.Index(barcodes)
    obs["sample"] = pd.Categorical([sample] * len(barcodes))
    obs["n_counts"] = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
    obs["n_peaks"] = np.asarray(matrix.getnnz(axis=1)).ravel().astype(np.int64)
    if "is__cell_barcode" in obs:
        obs["is__cell_barcode"] = (
            pd.to_numeric(obs["is__cell_barcode"], errors="coerce")
            .fillna(1)
            .astype(bool)
        )
    else:
        obs["is__cell_barcode"] = True
    for candidate in ("passed_filters", "total", "peak_region_fragments"):
        if candidate in obs:
            obs["n_fragments"] = (
                pd.to_numeric(obs[candidate], errors="coerce")
                .fillna(0)
                .astype(np.int64)
            )
            if "TSS_fragments" in obs:
                obs["tss_fraction"] = np.divide(
                    pd.to_numeric(obs["TSS_fragments"], errors="coerce")
                    .fillna(0)
                    .to_numpy(dtype=float),
                    np.maximum(obs["n_fragments"].to_numpy(dtype=float), 1.0),
                ).astype(np.float32)
            break
    return obs


def _attach_cellranger_summary(adata: ad.AnnData, outs: Path) -> None:
    path = outs / "summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    adata.uns["cellranger_summary"] = summary
    if "cellranger-atac_version" in summary:
        adata.uns["source"]["cellranger_atac_version"] = str(
            summary["cellranger-atac_version"]
        )


def _attach_peak_annotation(
    adata: ad.AnnData, outs: Path, warnings_list: list[str]
) -> None:
    path = outs / "peak_annotation.tsv"
    if not path.exists():
        return
    annotations = pd.read_csv(path, sep="\t")
    required = {"peak", "gene", "distance"}
    if not required.issubset(annotations.columns):
        warnings_list.append("Skipped peak_annotation.tsv: missing required columns")
        return
    annotations = annotations.drop_duplicates("peak").set_index("peak")
    keys = (
        adata.var["chrom"].astype(str)
        + "_"
        + adata.var["start"].astype(str)
        + "_"
        + adata.var["end"].astype(str)
    )
    aligned = annotations.reindex(keys.to_numpy())
    if "gene" in aligned:
        adata.var["nearest_gene"] = pd.Categorical(aligned["gene"].to_numpy())
    distance = pd.to_numeric(aligned["distance"], errors="coerce").to_numpy()
    adata.var["gene_distance"] = (
        distance.astype(np.float32)
        if np.isnan(distance).any()
        else distance.astype(np.int32)
    )
    if "peak_type" in aligned:
        adata.var["peak_type"] = pd.Categorical(aligned["peak_type"].to_numpy())
    adata.uns["peak_annotation_matched"] = int(aligned["gene"].notna().sum())


def _attach_lsa(
    adata: ad.AnnData,
    outs: Path,
    *,
    include_loadings: bool,
    warnings_list: list[str],
) -> None:
    candidates = sorted((outs / "analysis" / "lsa").glob("*/projection.csv"))
    if not candidates:
        return
    projection_path = _choose_projection_file(candidates, preferred="15_components")
    projection = _read_aligned_table(projection_path, adata.obs_names)
    if projection is None:
        warnings_list.append(f"LSA projection skipped: {projection_path}")
        return
    components = [
        column
        for column in projection.columns
        if str(column).lower() not in {"barcode", "cell_id"}
    ]
    adata.obsm["X_lsi"] = projection[components].to_numpy(dtype=np.float32)
    adata.uns["LSA_component_names"] = np.asarray(components, dtype=str)

    variance_path = projection_path.parent / "variance.csv"
    if variance_path.exists():
        variance = pd.read_csv(variance_path)
        adata.uns["LSA_variance"] = {
            str(column): variance[column].to_numpy().tolist()
            for column in variance.columns
        }
    for filename, var_column, candidates in (
        (
            "dispersion.csv",
            "lsi_normalized_dispersion",
            ("Normalized.Dispersion", "dispersion", "normalized_dispersion"),
        ),
    ):
        path = projection_path.parent / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        feature_column = _first_present_column(frame, ("Feature", "feature", "peak"))
        value_column = _first_present_column(frame, candidates)
        if feature_column and value_column:
            series = pd.Series(
                pd.to_numeric(frame[value_column], errors="coerce").to_numpy(),
                index=frame[feature_column].astype(str),
            )
            adata.var[var_column] = series.reindex(adata.var_names).to_numpy(
                dtype=np.float32
            )
    selected_path = projection_path.parent / "features_selected.csv"
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
        feature_column = _first_present_column(selected, ("Feature", "feature", "peak"))
        if feature_column:
            adata.var["lsi_selected"] = adata.var_names.isin(
                selected[feature_column].astype(str)
            )
    components_path = projection_path.parent / "components.csv"
    if include_loadings and components_path.exists():
        frame = pd.read_csv(components_path)
        if frame.shape[1] > 1:
            feature_columns = list(frame.columns[1:])
            common = [name for name in adata.var_names if name in set(feature_columns)]
            if common:
                matrix = np.full((adata.n_vars, len(frame)), np.nan, dtype=np.float32)
                row_lookup = {name: index for index, name in enumerate(adata.var_names)}
                matrix[[row_lookup[name] for name in common], :] = frame[common].to_numpy(
                    dtype=np.float32
                ).T
                adata.varm["LSA_components"] = matrix
                adata.uns["LSA_components_names"] = np.asarray(
                    [str(value) for value in frame.iloc[:, 0]], dtype=str
                )


def _attach_projection(
    adata: ad.AnnData,
    outs: Path,
    *,
    analysis_name: str,
    obsm_key: str,
    warnings_list: list[str],
) -> None:
    candidates = sorted(
        (outs / "analysis" / analysis_name).glob("*/projection.csv")
    )
    if not candidates:
        return
    projection_path = _choose_projection_file(candidates, preferred="2_components")
    projection = _read_aligned_table(projection_path, adata.obs_names)
    if projection is None:
        warnings_list.append(f"{analysis_name} projection skipped: {projection_path}")
        return
    components = [
        column
        for column in projection.columns
        if str(column).lower() not in {"barcode", "cell_id"}
    ]
    adata.obsm[obsm_key] = projection[components].to_numpy(dtype=np.float32)
    adata.uns[f"{analysis_name.upper()}_component_names"] = np.asarray(
        components, dtype=str
    )


def _attach_clusters(
    adata: ad.AnnData, outs: Path, warnings_list: list[str]
) -> None:
    attached: list[str] = []
    for path in sorted((outs / "analysis" / "clustering").glob("*/clusters.csv")):
        aligned = _read_aligned_table(path, adata.obs_names)
        if aligned is None or "Cluster" not in aligned:
            warnings_list.append(f"Cluster table skipped: {path}")
            continue
        folder = path.parent.name
        if folder == "graphclust":
            column = "Clusters"
        else:
            match = re.fullmatch(r"kmeans_(\d+)_clusters", folder)
            column = (
                f"kmeans_{match.group(1)}"
                if match
                else re.sub(r"[^A-Za-z0-9]+", "_", folder).strip("_")
            )
        adata.obs[column] = pd.Categorical(aligned["Cluster"].astype(str).to_numpy())
        attached.append(column)
    if attached:
        adata.uns["cluster_columns"] = np.asarray(attached, dtype=str)


def _attach_cellranger_motifs(
    adata: ad.AnnData, outs: Path, warnings_list: list[str]
) -> None:
    motif_h5 = outs / "filtered_tf_bc_matrix.h5"
    motif_dir = outs / "filtered_tf_bc_matrix"
    if motif_h5.exists():
        tenx = _read_10x_h5(motif_h5)
    elif motif_dir.is_dir():
        tenx = _read_10x_mtx_directory(motif_dir)
    else:
        return
    lookup = {barcode: index for index, barcode in enumerate(tenx.barcodes)}
    if not all(barcode in lookup for barcode in adata.obs_names):
        warnings_list.append("Cell Ranger motif matrix skipped: barcode mismatch")
        return
    order = np.asarray([lookup[barcode] for barcode in adata.obs_names], dtype=int)
    matrix = tenx.matrix[order, :].toarray().astype(np.float32)
    adata.obsm["X_cellranger_motifs"] = matrix
    adata.uns["CellRangerMotif_names"] = np.asarray(tenx.feature_names, dtype=str)
    adata.uns["CellRangerMotif_ids"] = np.asarray(tenx.feature_ids, dtype=str)
    adata.uns["CellRangerMotif_params"] = {
        "source": str(motif_h5 if motif_h5.exists() else motif_dir),
        "n_motifs": int(matrix.shape[1]),
    }


def _attach_genome_metadata(
    adata: ad.AnnData,
    *,
    gtf_path: Path | None,
    genome_fasta: Path | None,
    warnings_list: list[str],
) -> None:
    summary = adata.uns.get("cellranger_summary", {})
    genome_info: dict[str, Any] = {
        "genome": str(summary.get("reference_assembly", "unknown")),
        "reference_annotation": summary.get("reference_annotation"),
    }
    if genome_fasta is not None and genome_fasta.exists():
        genome_info["fasta"] = str(genome_fasta)
    elif genome_fasta is not None:
        warnings_list.append(f"Genome FASTA not found: {genome_fasta}")
    if gtf_path is not None and gtf_path.exists():
        genome_info["gtf"] = str(gtf_path)
    elif gtf_path is not None:
        warnings_list.append(f"GTF not found: {gtf_path}")
    adata.uns["genome"] = genome_info
    if gtf_path is not None and gtf_path.exists():
        from ..footprinting.genes import attach_gene_annotation

        attach_gene_annotation(
            adata,
            gtf_path,
            genome_fasta=genome_fasta if genome_fasta and genome_fasta.exists() else None,
        )


def _read_aligned_table(
    path: Path, barcodes: pd.Index
) -> pd.DataFrame | None:
    frame = pd.read_csv(path)
    barcode_column = _first_present_column(frame, ("Barcode", "barcode", "cell_id"))
    if barcode_column is None:
        barcode_column = str(frame.columns[0])
    frame = frame.drop_duplicates(barcode_column).set_index(barcode_column)
    frame.index = frame.index.astype(str)
    if not barcodes.isin(frame.index).all():
        return None
    return frame.reindex(barcodes)


def _choose_projection_file(candidates: list[Path], *, preferred: str) -> Path:
    return next(
        (path for path in candidates if path.parent.name == preferred),
        candidates[0],
    )


def _first_present_column(
    frame: pd.DataFrame, candidates: tuple[str, ...]
) -> str | None:
    return next((candidate for candidate in candidates if candidate in frame.columns), None)


def _validate_tenx_matrix(tenx: TenXPeakMatrix) -> None:
    if tenx.matrix.shape != (len(tenx.barcodes), len(tenx.feature_ids)):
        raise ValueError("10x matrix shape does not match barcodes/features")
    if not (
        len(tenx.feature_names)
        == len(tenx.feature_types)
        == len(tenx.feature_ids)
    ):
        raise ValueError("10x feature arrays have different lengths")
    if len(set(tenx.barcodes)) != len(tenx.barcodes):
        raise ValueError("Duplicate barcodes in 10x matrix")
    if len(set(tenx.feature_ids)) != len(tenx.feature_ids):
        raise ValueError("Duplicate feature IDs in 10x matrix")
    if tenx.matrix.nnz and tenx.matrix.data.min() < 0:
        raise ValueError("Peak matrix contains negative values")


def _validate_peak_feature_types(feature_types: list[str]) -> None:
    normalized = {str(value).strip().lower() for value in feature_types}
    if normalized and not normalized.intersection({"peaks", "peak"}):
        raise ValueError(
            "The selected 10x matrix does not contain peak features: "
            f"{sorted(normalized)}"
        )


def _write_h5ad(
    adata: ad.AnnData,
    output: Path,
    *,
    compression: Literal["gzip", "lzf", "none"],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    adata.write_h5ad(temporary, compression=None if compression == "none" else compression)
    temporary.replace(output)


def _decode_strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, (bytes, np.bytes_)) else str(value)
        for value in np.asarray(values).ravel()
    ]


def _compact_indices(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.size == 0:
        return array.astype(np.int32)
    if array.min() >= 0 and array.max() <= np.iinfo(np.int32).max:
        return array.astype(np.int32)
    return array.astype(np.int64)


def _resolve_outs_directory(path: Path) -> Path:
    if (path / "outs").is_dir():
        path = path / "outs"
    if not path.exists():
        raise FileNotFoundError(f"10x ATAC directory not found: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Expected a directory: {path}")
    return path


def _derive_sample_name(outs: Path) -> str:
    return outs.parent.name if outs.name == "outs" else outs.name


def _print_summary(adata: ad.AnnData, output: Path, elapsed: float) -> None:
    print(f"Wrote {output} ({output.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"AnnData: {adata.n_obs} cells x {adata.n_vars} peaks")
    print(f"obs: {', '.join(adata.obs.columns[:8])}")
    print(f"obsm: {', '.join(adata.obsm.keys())}")
    print(f"uns: {', '.join(adata.uns.keys())}")
    print(f"Elapsed: {elapsed:.2f}s")


__all__ = [
    "TenXPeakMatrix",
    "process_10x_atac",
    "read_10x_atac",
    "validate_atac_adata",
]
