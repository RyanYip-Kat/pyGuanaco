# scATAC footprinting and analysis modules

**Date:** 2026-12-16

## Goal

Complete the AnnData-native scATAC functionality in pyGuanaco without adding an
ArchPy, Arrow, or ArchRProject dependency. The implementation covers motif
footprinting with Tn5 bias normalization, 10x ATAC import, dimensionality
reduction, clustering/marker detection, and trajectory analysis.

## Non-goals

- Do not change the existing scRNA plotting, statistics, or `SingleCellView`
  contracts.
- Do not expose an ArchRProject compatibility object.
- Do not require pysam, scanpy, ArchPy, or PyRanges.
- Do not materialize the full peak matrix or full fragments file in memory.

## Shared AnnData contract

scATAC AnnData objects are cells x peaks:

- `X`: non-negative peak counts.
- `var`: `chrom`, `start`, and `end` for peak features.
- `obs`: cell metadata and categorical group labels.
- `obsm`: embeddings and/or per-cell motif matrices.
- `varm`: sparse peaks x motifs match matrices.
- `uns`: genome, fragments path, gene annotation, and analysis metadata.

A private helper module resolves matrices from `X`, named `layers`, or
modality-specific `obsm` entries. `"PeakMatrix"` and `"X"` resolve to `adata.X`.
Any matching named layer resolves to that layer. `"MotifMatrix"` and
`"DeviationsMatrix"` resolve to their stored `obsm` matrices and feature names.
Reduced-dimension selection uses zero-based Python indices.

## 10x ATAC import

Create `pyguanaco.io.tenx_atac` with:

- `read_10x_atac(input_dir, ...) -> AnnData`
- `process_10x_atac(input_dir, output_path=None, ...) -> AnnData`
- `validate_atac_adata(adata) -> None`

The implementation preserves the existing converted H5AD contract: sparse
cells x peaks `X`, coordinate columns in `var`, QC columns in `obs`, Cell Ranger
LSA/t-SNE/cluster/motif summaries, genome metadata, gene annotation, and
`uns["fragments_path"]` when fragments exist. `process_10x_atac.py` remains a
thin, backward-compatible CLI wrapper.

## Motif footprinting and Tn5 bias

Extend `pyguanaco.footprinting.footprints` with:

- `add_footprints(adata, motifs=None, group_by="Clusters", flank=250,
  bin_size=1, fragments_path=None, genome_fasta=None, kmer_length=6,
  min_cells=25, max_cells=500, normalization="Subtract",
  flank_norm=50, smooth_window=None, name="Footprints", force=False) -> AnnData`
- `normalize_footprints(raw, bias, method="Subtract", flank_norm=50,
  smooth_window=None) -> ndarray`
- `get_footprints(adata, motifs=None, name="Footprints") -> dict`
- `plot_footprints(adata_or_result, motifs=None, groups=None,
  norm_method="Subtract", ...) -> plotly.graph_objects.Figure`
- `plotFootprints` as a camelCase compatibility alias.

Fragments are streamed from 10x `fragments.tsv.gz` in chunks. Only selected
barcodes and chromosomes containing target motifs are retained. Each fragment
contributes two Tn5 insertion sites. Group-specific raw profiles count oriented
insertions relative to strand-aware motif centers.

Tn5 sequence bias is modeled from oriented 6-mers at insertion sites. Group
observed/expected k-mer ratios are computed against reference genome k-mer
frequencies. The expected positional bias around motif sites is combined with
the group k-mer ratios. Both observed and expected profiles are optionally
smoothed and normalized to their outer flank regions. Normalization methods are
`None`, `Subtract`, and `Divide`.

Results are stored in HDF5-compatible arrays:

- `uns[f"{name}_params"]`
- `uns[f"{name}_motifs"]`
- `uns[f"{name}_groups"]`
- `uns[f"{name}_x"]`
- `uns[f"{name}_raw"]` with shape `(n_motifs, n_groups, n_positions)`
- `uns[f"{name}_bias"]` with the same shape
- `uns[f"{name}_normalized"]` with the same shape

## Reduction, clustering, and trajectory

Replace ArchRProject and Arrow dependencies while preserving the principal
public function names:

- `add_iterative_lsi`, `add_harmony`, `add_opt_harmony`
- `add_umap`, `add_tsne`
- `add_clusters`, `get_marker_features`, `get_marker_genes`
- `add_trajectory`, `add_slingshot_trajectories`, `get_trajectory`,
  `correlate_trajectories`, `plot_trajectory`, `plot_trajectory_heatmap`

Reduction outputs are stored in `obsm`; clustering outputs in `obs`; trajectory
pseudotime in `obs`; analysis parameters and curves in HDF5-compatible `uns`
entries. Plotting functions return pyGuanaco-style Plotly figures. Optional
integration backends (`harmonypy`, `leidenalg`/`igraph`) are imported lazily
and fail with actionable messages when unavailable. Clustering has a
deterministic spectral fallback.

## Testing

Use synthetic mini scATAC AnnData objects, FASTA/GTF files, fragments files,
and temporary 10x `outs` directories. Tests cover exact footprint counts,
strand handling, all Tn5 normalization modes, H5AD round trips, Plotly figures,
10x conversion through both the package API and legacy CLI, every new module,
and regressions across the existing test suite. Real ATAC data is used for a
fast smoke test without running a full fragments scan in the unit suite.
