# scATAC Footprinting and Analysis Modules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement AnnData-native scATAC import, motif footprinting with Tn5 bias correction, reduction, clustering, marker detection, and trajectory analysis.

**Architecture:** Add one private scATAC matrix/embedding resolver, move the 10x converter into `pyguanaco.io.tenx_atac`, extend footprinting with chunked fragments and k-mer bias processing, and rewrite the three analysis subpackages around AnnData while preserving their existing function names.

**Tech Stack:** Python 3.10+, AnnData, NumPy, SciPy, pandas, scikit-learn, Plotly, optional umap-learn/harmonypy/igraph/leidenalg.

**Spec:** `docs/superpowers/specs/2026-12-16-scatac-footprinting-modules-design.md`

## Global Constraints

- Do not import or require ArchPy, ArchRProject, Arrow, or pysam.
- Do not change existing scRNA plotting/statistics/`SingleCellView` behavior.
- Keep large peak matrices sparse and never load a complete fragments file into memory.
- Store H5AD-compatible results only; do not persist arbitrary fitted Python objects.
- All new behavior starts with a failing test and ends with targeted tests plus the complete suite.

---

### Task 1: AnnData scATAC helpers and 10x import module

**Files:**
- Create: `src/pyguanaco/utils/atac.py`
- Create: `src/pyguanaco/io/tenx_atac.py`
- Modify: `src/pyguanaco/io/__init__.py`
- Modify: `process_10x_atac.py`
- Create: `tests/test_tenx_atac_module.py`

**Interfaces:**
- Produces: `resolve_atac_matrix(adata, use_matrix, *, cells_by_features=True)`
- Produces: `resolve_reduced_dims(adata, name, dims_to_use=None, scale_dims=None, cor_cutoff=None)`
- Produces: `read_10x_atac(input_dir, ...) -> AnnData`
- Produces: `process_10x_atac(input_dir, output_path=None, ...) -> AnnData`
- Produces: `validate_atac_adata(adata) -> None`

- [ ] Write tests importing `read_10x_atac`, `process_10x_atac`, and `validate_atac_adata`, creating a synthetic 10x `outs` directory, checking coordinates/QC/obsm/uns and H5AD output.
- [ ] Run `pytest tests/test_tenx_atac_module.py -q` and verify import failure.
- [ ] Move the converter implementation into `pyguanaco.io.tenx_atac`, keep the CLI parser in the root script, and add matrix/reduced-dimension resolution helpers.
- [ ] Run the targeted test and `tests/test_process_10x_atac.py`.

### Task 2: Footprinting and Tn5 bias

**Files:**
- Modify: `src/pyguanaco/footprinting/footprints.py`
- Modify: `src/pyguanaco/footprinting/__init__.py`
- Create: `src/pyguanaco/footprinting/_fragments.py`
- Create: `tests/test_motif_footprints.py`

**Interfaces:**
- Produces: `add_footprints(adata, motifs=None, group_by="Clusters", ...) -> AnnData`
- Produces: `normalize_footprints(raw, bias, method="Subtract", ...) -> ndarray`
- Produces: `get_footprints(adata, motifs=None, name="Footprints") -> dict`
- Produces: `plot_footprints(adata_or_result, ...) -> plotly.graph_objects.Figure`
- Produces: `plotFootprints` alias.

- [ ] Write a synthetic genome/fragments/AnnData fixture with a motif on both strands and known Tn5 ends.
- [ ] Assert exact raw profiles, group separation, Tn5 bias shapes, `None`/`Subtract`/`Divide` normalization, and H5AD persistence.
- [ ] Run the footprint test and verify failure because the APIs do not exist.
- [ ] Implement chunked fragments parsing, group coverage aggregation, k-mer O/E bias modeling, normalization, storage, and Plotly plotting.
- [ ] Run the footprint test and the existing motif tests.

### Task 3: AnnData reduction

**Files:**
- Modify: `src/pyguanaco/reduction/iterative_lsi.py`
- Modify: `src/pyguanaco/reduction/harmony.py`
- Modify: `src/pyguanaco/reduction/embedding.py`
- Modify: `src/pyguanaco/reduction/__init__.py`
- Create: `tests/test_reduction_anndata.py`

**Interfaces:**
- Consumes: `resolve_atac_matrix`, `resolve_reduced_dims`
- Produces: `add_iterative_lsi(adata, use_matrix="PeakMatrix", name="IterativeLSI", ...) -> AnnData`
- Produces: `add_harmony`, `add_opt_harmony`, `add_umap`, `add_tsne` accepting AnnData.

- [ ] Write tests for sparse LSI output, repeat `force` handling, embedding creation, and invalid matrix/dispersion checks.
- [ ] Run the reduction tests and verify failure.
- [ ] Replace Arrow/project access with AnnData access, remove missing `_config` imports, and retain iterative feature selection math.
- [ ] Run reduction tests and rerun targeted cross-module tests.

### Task 4: Clustering and marker features

**Files:**
- Modify: `src/pyguanaco/clustering/seurat_cluster.py`
- Modify: `src/pyguanaco/clustering/markers.py`
- Create: `tests/test_clustering_anndata.py`

**Interfaces:**
- Consumes: `resolve_atac_matrix`, `resolve_reduced_dims`
- Produces: `add_clusters(adata_or_array, reduced_dims="IterativeLSI", ...) -> AnnData | ndarray`
- Produces: `get_marker_features(adata, group_by="Clusters", use_matrix="PeakMatrix", ...) -> dict`
- Produces: `get_marker_genes(marker_features, ...) -> DataFrame`

- [ ] Write tests for categorical cluster output, spectral fallback, PeakMatrix markers, MotifMatrix markers, and marker extraction.
- [ ] Run the tests and verify failure.
- [ ] Rewrite clustering and marker testing against AnnData, retain sparse feature chunking, and remove Arrow/`_config`.
- [ ] Run clustering/marker tests.

### Task 5: Trajectory analysis

**Files:**
- Modify: `src/pyguanaco/trajectory/trajectory.py`
- Modify: `src/pyguanaco/trajectory/__init__.py`
- Create: `tests/test_trajectory_anndata.py`

**Interfaces:**
- Consumes: both shared helpers and `TrajectoryMatrix`
- Produces: AnnData-based `add_trajectory`, `add_slingshot_trajectories`, `get_trajectory`, `correlate_trajectories`, `plot_trajectory`, and `plot_trajectory_heatmap`.

- [ ] Write a two-cluster synthetic AnnData fixture and tests for supervised/slingshot pseudotime, trajectory extraction, correlation, Plotly output, and H5AD persistence.
- [ ] Run the tests and verify failure.
- [ ] Replace project/Arrow logic with AnnData access, fix missing imports, and return Plotly figures.
- [ ] Run trajectory tests.

### Task 6: Packaging, documentation, and full verification

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md`
- Modify: existing tests only where public exports are asserted.

**Interfaces:**
- Consumes: all previous tasks.

- [ ] Add `h5py` and scATAC optional dependency groups.
- [ ] Document package APIs and examples for footprints, 10x import, and ATAC analysis modules.
- [ ] Run `python -m compileall src`, Ruff if available, the complete pytest suite, and a wheel build.
- [ ] Load `testdata/atac/UVR-17-Q-ATAC.h5ad` and run a small non-destructive module smoke check.
