# pyGuanaco v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the complete v0.1 `pyguanaco` package described in `design.md`, including AnnData/MuData adaptation, perceptual plotting primitives, inline statistics, static/interactive genome tracks, palettes, composition, export, and test-data tooling.

**Architecture:** A pure-Python package under `src/pyguanaco` separates data access (`SingleCellView`, `CellSelection`), computation (`_common`, `_perceptual`, `stats.inline`), Plotly rendering (`plots.*`), and I/O (`compose.*`, `io.export`). Plot functions accept a `SingleCellView` (or compatible AnnData/MuData), return self-contained Plotly figures, and keep optional Dash/MuData/Kaleido dependencies out of the core import path.

**Tech Stack:** Python >=3.10, AnnData, NumPy, pandas, SciPy, Plotly, Matplotlib, statsmodels, optional MuData/DashBio/Kaleido, pytest.

**Spec:** `design.md`

## Global Constraints

- `requires-python = ">=3.10"`.
- Core dependencies: `anndata>=0.10`, `numpy>=1.26`, `pandas>=2.1`, `scipy>=1.11`, `plotly>=5.22`, `matplotlib>=3.8`, `statsmodels>=0.14`.
- Optional dependencies: `interactive = ["dash-bio>=1.0", "mudata>=0.3"]`, `export = ["kaleido>=0.2"]`.
- Core package must not import Dash or DashBio eagerly.
- Plotting functions are pure: no global mutable figure state; each call returns a new `go.Figure`.
- `SingleCellView.expression()` must select only requested genes and must not materialize the full expression matrix.
- Default dot-size scaling is `sqrt`; default per-gene clipping is `color_clip=2.5`.
- Genome track defaults to static mode.
- Statistics return auditable `StatResult` objects containing test identity and p-values; pseudo-bulk results are explicitly marked.
- Use `.venv/bin/python` for all verification.
- The provided H5AD is RNA-only; genome-track tests use deterministic synthetic fixtures.

---

### Task 1: Package metadata, environment dependencies, and test-data preparation

**Files:**
- Create: `pyproject.toml`
- Create: `src/pyguanaco/__init__.py`
- Create: `src/pyguanaco/data/__init__.py`
- Create: `src/pyguanaco/plots/__init__.py`
- Create: `src/pyguanaco/stats/__init__.py`
- Create: `src/pyguanaco/compose/__init__.py`
- Create: `src/pyguanaco/io/__init__.py`
- Create: `scripts/prepare_testdata.py`
- Test: `tests/test_packaging.py`

**Interfaces:**
- Produces: installable `pyguanaco` package.
- Produces: CLI `scripts/prepare_testdata.py --input PATH [--output PATH] [--n-cells N] [--n-genes N] [--validate-only]`.

- [ ] **Step 1: Write the failing packaging test**

```python
def test_public_version_is_exposed():
    import pyguanaco
    assert pyguanaco.__version__ == "0.1.0"
```

- [ ] **Step 2: Run the test and confirm import failure**

Run: `.venv/bin/python -m pytest tests/test_packaging.py -q`
Expected: FAIL because `pyguanaco` is not installed.

- [ ] **Step 3: Create package metadata and namespace packages**

`pyproject.toml` declares the dependencies and optional extras from `design.md`, uses `setuptools.build_meta`, discovers packages under `src`, and configures pytest.

- [ ] **Step 4: Implement `prepare_testdata.py`**

The script validates the source H5AD in backed mode, verifies UMAP and metadata, deterministically stratifies cells, retains marker genes plus highly variable genes, writes a compact H5AD without loading the full matrix, and reports the resulting shape and file size. `--validate-only` performs no write.

- [ ] **Step 5: Install dependencies and editable package in `.venv`**

Run: `uv pip install --python .venv/bin/python --offline plotly pytest && uv pip install --python .venv/bin/python --offline -e .`
Expected: editable install succeeds without touching system Python.

- [ ] **Step 6: Verify packaging and real data validation**

Run: `.venv/bin/python -m pytest tests/test_packaging.py -q`
Run: `.venv/bin/python scripts/prepare_testdata.py --input testdata/pbmc3k_refdata.h5ad --validate-only`
Expected: PASS; validator reports the real data shape `(16861, 20729)`, `X_umap`, normalized `X`, and `counts`.

---

### Task 2: CellSelection and SingleCellView data adapter

**Files:**
- Create: `src/pyguanaco/data/selection.py`
- Create: `src/pyguanaco/data/adapter.py`
- Test: `tests/test_data_adapter.py`

**Interfaces:**
- Produces: `CellSelection(cells, label=None)`, `CellSelection.from_mask(mask, obs_names=None, label=None)`, `.mask_for(target) -> np.ndarray[bool]`.
- Produces: `SingleCellView(data, modality=None, embedding_key="X_umap", peak_modality="atac")`.
- Produces: properties `.embedding`, `.obs`, `.var_names`, `.n_obs`; methods `.expression(genes)`, `.has_genome_track()`, `.peak_matrix()`, `.genome_info()`, `.peak_coordinates()`, `.clear_cache()`.

- [ ] **Step 1: Write failing adapter tests**

```python
def test_expression_preserves_requested_gene_order(adata):
    view = SingleCellView(adata)
    x = view.expression(["G2", "G1"])
    assert x.shape == (adata.n_obs, 2)
    assert np.allclose(np.asarray(x.toarray() if hasattr(x, "toarray") else x),
                       adata[:, ["G2", "G1"]].X.toarray())

def test_selection_resolves_names_across_views(adata):
    selection = CellSelection(["c2", "c4"])
    mask = selection.mask_for(adata)
    assert np.flatnonzero(mask).tolist() == [1, 3]
```

- [ ] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_data_adapter.py -q`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `CellSelection`**

Store cell names or positional indices immutably; accept a boolean mask through `from_mask`; reject mixed/ambiguous inputs; map names against an `AnnData`, `MuData`, `SingleCellView`, or `pd.Index`; raise on missing cell names.

- [ ] **Step 4: Implement `SingleCellView` for AnnData and duck-typed MuData**

Detect MuData through the `mod` mapping without importing MuData. Resolve root embeddings first, modality expression through the selected modality, root `obs`, and ATAC peaks. For backed AnnData, retain AnnData views/sparse slices and cache only the latest requested gene subset. Support plain AnnData genome configs only when supplied peak coordinates match variables.

- [ ] **Step 5: Add MuData-shaped fixture tests**

Use a small duck-typed fixture exposing `obs`, `obsm`, `uns`, and `mod["rna"]`/`mod["atac"]`; verify shared observation metadata, modality-specific expression, and transposed peak matrix `(n_peaks, n_cells)`.

- [ ] **Step 6: Run the focused and full tests**

Run: `.venv/bin/python -m pytest tests/test_data_adapter.py -q`
Run: `.venv/bin/python -m pytest -q`
Expected: PASS.

---

### Task 3: Perceptual transforms and color palette registry

**Files:**
- Create: `src/pyguanaco/plots/_perceptual.py`
- Create: `src/pyguanaco/palettes/__init__.py`
- Test: `tests/test_perceptual.py`
- Test: `tests/test_palettes.py`

**Interfaces:**
- Produces: `scale_dot_radius(fraction, r_min=2.0, r_max=14.0, method="sqrt")`.
- Produces: `standardize_by_gene(group_means, clip=2.5)` and `standardize_by_group(group_means, clip=2.5)`.
- Produces: registered Matplotlib colormaps `pyguanaco_zscore`, `pyguanaco_continuous`, `pyguanaco_diverging`, and `pyguanaco_discrete_01`...`pyguanaco_discrete_30`.
- Produces: `list_colormaps(kind="all", preview=False)`, `get_cmap(name)`, `to_plotly_colorscale(name)`, `get_discrete_colors(name, n=None)`.

- [ ] **Step 1: Write failing mathematical and registry tests**

```python
@pytest.mark.parametrize("method", ["linear", "sqrt", "log1p"])
def test_scale_dot_radius_hits_endpoints(method):
    out = scale_dot_radius(np.array([0.0, 1.0]), method=method)
    assert np.allclose(out, [2.0, 14.0])

def test_palette_registry_exposes_required_names():
    names = set(list_colormaps())
    assert {"pyguanaco_zscore", "pyguanaco_continuous", "pyguanaco_diverging"} <= names
    assert {f"pyguanaco_discrete_{i:02d}" for i in range(1, 31)} <= names
```

- [ ] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_perceptual.py tests/test_palettes.py -q`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement transforms with input validation**

Clip detection fractions into `[0, 1]` while preserving NaNs; support all three scale methods; standardize by column for genes and by row for groups; map zero standard deviation to NaN; clip finite z-scores when requested.

- [ ] **Step 4: Implement idempotent palette registration**

Register three perceptually uniform/diverging maps and 30 stable discrete maps in Matplotlib. Convert registered maps to Plotly colorscales and expose deterministic discrete colors that cycle only when the requested category count exceeds the palette size.

- [ ] **Step 5: Run tests and inspect a preview**

Run: `.venv/bin/python -m pytest tests/test_perceptual.py tests/test_palettes.py -q`
Run: `.venv/bin/python -c "from pyguanaco.palettes import list_colormaps; f=list_colormaps(preview=True); assert len(f.axes) > 0"`
Expected: PASS.

---

### Task 4: Shared aggregation plus dot and matrix plots

**Files:**
- Create: `src/pyguanaco/plots/_common.py`
- Create: `src/pyguanaco/plots/dot.py`
- Create: `src/pyguanaco/plots/matrix.py`
- Test: `tests/test_dot_matrix.py`

**Interfaces:**
- Consumes: `SingleCellView`, `CellSelection`, perceptual transforms, palettes.
- Produces: `aggregate_group_statistics(view, genes, groupby, group_order=None, selection=None) -> (means, fractions)`.
- Produces: `plot_dot(...)` with the exact design signature plus optional `selection`.
- Produces: `plot_matrix(...)` with the exact design signature plus optional `selection`.

- [ ] **Step 1: Write failing behavior tests**

```python
def test_plot_dot_uses_sqrt_sizes_and_preserves_orders(adata):
    view = SingleCellView(adata)
    fig = plot_dot(view, ["G1", "G2"], "group", dot_scale="sqrt",
                   group_order=["B", "A"], show_values=True)
    trace = fig.data[0]
    assert list(trace.x[:2]) == ["G1", "G2"]
    assert list(fig.layout.yaxis.categoryarray) == ["B", "A"]
    assert trace.customdata.shape[-1] >= 3
    assert len(fig.layout.annotations) == 4

def test_plot_matrix_uses_group_by_gene_means(adata):
    fig = plot_matrix(SingleCellView(adata), ["G1", "G2"], "group")
    assert np.asarray(fig.data[0].z).shape == (2, 3)
```

- [ ] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_dot_matrix.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement sparse-safe aggregation**

Validate genes and groups; apply optional selection; preserve categorical/declared order; compute group means and detection fractions without densifying unselected genes; reject missing groupby values and unknown genes with actionable errors.

- [ ] **Step 4: Implement `plot_dot`**

Use one Plotly scatter trace with customdata containing raw mean, fraction, and mapped color value. Apply `scale_by` (`gene`, `group`, `none`), `color_clip`, `dot_scale`, exact hovertemplate, optional vector text annotations, category ordering labels, and title/subtitle support.

- [ ] **Step 5: Implement `plot_matrix`**

Use `go.Heatmap` with genes as rows and groups as columns, sharing the same mean calculation and scale rules as `plot_dot`, while omitting fractions and size encoding.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_dot_matrix.py -q`
Expected: PASS.

---

### Task 5: Embedding plot with shared selection

**Files:**
- Create: `src/pyguanaco/plots/embedding.py`
- Test: `tests/test_embedding.py`

**Interfaces:**
- Consumes: `SingleCellView`, `CellSelection`, palettes.
- Produces: `plot_embedding(view, color, *, cmap="pyguanaco_continuous", point_size=3.0, selection=None, **kwargs)`.

- [ ] **Step 1: Write failing tests**

```python
def test_embedding_accepts_gene_and_metadata(adata):
    view = SingleCellView(adata)
    assert plot_embedding(view, "G1").data
    assert plot_embedding(view, "group").data
    assert plot_embedding(view, np.arange(adata.n_obs)).data

def test_selection_splits_background_and_highlight(adata):
    view = SingleCellView(adata)
    fig = plot_embedding(view, "G1", selection=CellSelection(["c2", "c3"]))
    assert len(fig.data) == 2
    assert sum(t.marker.opacity < 0.5 for t in fig.data) == 1
```

- [ ] **Step 2: Run and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_embedding.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement color resolution and rendering**

Resolve metadata before genes, support direct vectors, validate length and finiteness, map categorical data using the discrete palette, and map numeric data with a continuous colorscale and colorbar. Render unselected cells as a dim background trace and selected cells as a separate top trace.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_embedding.py -q`
Expected: PASS.

---

### Task 6: Auditable inline statistics

**Files:**
- Create: `src/pyguanaco/stats/inline.py`
- Test: `tests/test_stats_inline.py`

**Interfaces:**
- Produces: JSON-serializable `StatResult`.
- Produces: `run_test(values=None, groups=None, *, mode="mode1", facet=None, sample_id=None, pseudo_bulk=False, data=None, formula=None, covariates=None, group_col=None, facet_col=None, random_effect=None, correction="holm")`.
- Produces: `pairwise_tests(values, groups, *, group_order=None, sample_id=None, pseudo_bulk=False, correction="holm") -> list[StatResult]`.
- Produces: `format_p_value(value)`.

- [ ] **Step 1: Write failing statistical tests**

```python
def test_two_group_mode1_uses_mann_whitney():
    result = run_test([1, 2, 3, 7, 8, 9], ["A", "A", "A", "B", "B", "B"])
    assert result.test == "Mann-Whitney U"
    assert result.pvalue < 0.1
    assert result.pvalue_corrected == result.pvalue

def test_pseudo_bulk_marked_and_reduces_to_samples():
    result = run_test([1, 2, 3, 8, 9, 10], ["A", "A", "A", "B", "B", "B"],
                      sample_id=["s1", "s1", "s2", "s3", "s3", "s4"],
                      pseudo_bulk=True)
    assert result.pseudo_bulk is True
    assert result.metadata["n_samples"] == 4
```

- [ ] **Step 2: Run and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_stats_inline.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement mode1 and pseudo-bulk**

Two groups use `scipy.stats.mannwhitneyu` with rank-biserial effect size; more than two groups use `scipy.stats.kruskal` with epsilon-squared effect size. Validate sample nesting before pseudobulk aggregation and retain cell/sample counts in metadata.

- [ ] **Step 4: Implement faceted mode2 and pairwise correction**

Run independent mode1 analyses per facet and return them in `StatResult.facets`. Implement all-pairs tests with Holm correction for bracket rendering and attach comparison labels plus corrected p-values.

- [ ] **Step 5: Implement mode3 and mode4**

Build validated dataframe/formula inputs; use `statsmodels.formula.api.ols` for mode3 and `mixedlm` for mode4 after extracting `(1|random_effect)` from the formula. Return formula, coefficient parameters, coefficient p-values, model metadata, and JSON-safe dictionaries.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_stats_inline.py -q`
Expected: PASS.

---

### Task 7: Violin plot with inline annotations

**Files:**
- Create: `src/pyguanaco/plots/violin.py`
- Test: `tests/test_violin.py`

**Interfaces:**
- Consumes: `SingleCellView`, `CellSelection`, `stats.inline`.
- Produces: `plot_violin(view, gene, groupby, *, stats_mode="none", selection=None, group_order=None, facet_by=None, sample_key=None, pseudo_bulk=False, covariates=None, formula=None, random_effect=None, **kwargs)`.

- [ ] **Step 1: Write failing tests**

```python
def test_violin_filters_with_selection(adata):
    fig = plot_violin(SingleCellView(adata), "G1", "group",
                      selection=CellSelection(["c1", "c2"]))
    assert {tuple(np.asarray(t.y).shape) for t in fig.data}
    assert sum(len(t.y) for t in fig.data) == 2

def test_violin_mode1_adds_brackets(adata):
    fig = plot_violin(SingleCellView(adata), "G1", "group", stats_mode="mode1")
    assert len(fig.layout.shapes) >= 3
    assert any("p" in (a.text or "") for a in fig.layout.annotations)
```

- [ ] **Step 2: Run and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_violin.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement base violin rendering**

Extract one gene, apply selection, preserve group order, render group-colored `go.Violin` traces, and expose layout options through `**kwargs`.

- [ ] **Step 4: Implement inline stats mounting**

For mode1, draw pairwise brackets or one two-group bracket with corrected p-values. For mode2, create facet subplots and mount independent within-facet mode1 comparisons. For mode3/mode4, add a compact corner annotation containing formula and coefficient p-values.

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/test_violin.py -q`
Expected: PASS.

---

### Task 8: Genome track, static and optional interactive

**Files:**
- Create: `src/pyguanaco/plots/track.py`
- Test: `tests/test_track.py`

**Interfaces:**
- Consumes: `SingleCellView`, `CellSelection`, perceptual scaling and palettes.
- Produces: `parse_locus(locus)`, `IgvComponentWrapper`, `plot_track(view, locus, *, mode="static", groupby=None, group_order=None, selection=None, **kwargs)`.

- [ ] **Step 1: Write failing static and import-guard tests**

```python
def test_static_track_builds_overlapping_peak_heatmap(track_view):
    fig = plot_track(track_view, ("chr1", 100, 700), groupby="group")
    assert len(fig.data) >= 1
    assert list(fig.data[0].y) == ["A", "B"]
    assert np.asarray(fig.data[0].z).shape == (2, 2)

def test_interactive_track_requires_optional_dependency(track_view, monkeypatch):
    monkeypatch.setitem(sys.modules, "dash_bio", None)
    with pytest.raises(ImportError, match="pyguanaco\\[interactive\\]"):
        plot_track(track_view, "chr1:100-700", mode="interactive")
```

- [ ] **Step 2: Run and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_track.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement locus, peak, and annotation loading**

Parse tuple and string loci as zero-based half-open intervals; obtain peak coordinates from `view.peak_coordinates()`; load gene models from available GTF/BED dataframes or paths; support optional motif annotations; validate coordinate/matrix alignment.

- [ ] **Step 4: Implement static rendering**

Filter overlapping peaks, compute group means using sparse-safe operations, standardize by peak/group/none, render a genomic-coordinate heatmap, and add gene-structure and motif tracks only when annotations exist.

- [ ] **Step 5: Implement optional interactive wrapper**

Import `dash_bio` only inside `plot_track(mode="interactive")`; construct an `Igv` component and return `IgvComponentWrapper` without creating a Dash application; provide an actionable optional-dependency error.

- [ ] **Step 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_track.py -q`
Expected: PASS.

---

### Task 9: Figure composition, HTML reports, and export

**Files:**
- Create: `src/pyguanaco/compose/layout.py`
- Create: `src/pyguanaco/compose/report.py`
- Create: `src/pyguanaco/io/export.py`
- Test: `tests/test_compose_export.py`

**Interfaces:**
- Produces: `stack(figures, *, ncols=1, shared_legend=True, **kwargs)`.
- Produces: `build_report(figures, *, title="pyGuanaco Report", descriptions=None, stat_results=None) -> str` and `write_report(output, figures, **kwargs) -> Path`.
- Produces: `save(fig, path, *, format="svg", dpi=300, **kwargs)`.
- Produces: `export_stats(results, path) -> Path`.

- [ ] **Step 1: Write failing composition and export tests**

```python
def test_stack_preserves_traces_and_deduplicates_shared_legend(adata):
    view = SingleCellView(adata)
    a = plot_dot(view, ["G1"], "group")
    b = plot_dot(view, ["G2"], "group")
    stacked = stack([a, b], ncols=2)
    assert len(stacked.data) == len(a.data) + len(b.data)
    assert stacked.layout.annotations

def test_export_stats_roundtrips_json(tmp_path):
    result = run_test([1, 2, 3, 4], ["A", "A", "B", "B"])
    output = export_stats([result], tmp_path / "stats.json")
    assert json.loads(output.read_text())[0]["test"] == "Mann-Whitney U"
```

- [ ] **Step 2: Run and confirm failure**

Run: `.venv/bin/python -m pytest tests/test_compose_export.py -q`
Expected: FAIL.

- [ ] **Step 3: Implement `stack`**

Create a subplot grid, deep-copy source traces, remap axis names, preserve axis titles/types/category order, deduplicate shared legends, remap annotations/shapes for single-subplot inputs, preserve figure titles as subplot titles, and reject unsupported nested multi-subplot sources with an actionable error.

- [ ] **Step 4: Implement report generation**

Render one inline Plotly bundle for the first figure and reusable Plotly divs for remaining figures, HTML-escape titles/descriptions, and include optional serialized statistics in an audit section.

- [ ] **Step 5: Implement export**

Write HTML directly; for SVG/PNG/PDF require Kaleido and pass `scale=dpi/72`; write stat results as deterministic JSON with no NumPy scalar leakage.

- [ ] **Task 6: Run tests**

Run: `.venv/bin/python -m pytest tests/test_compose_export.py -q`
Expected: PASS.

---

### Task 10: Public API, real-data integration, and documentation

**Files:**
- Modify: `src/pyguanaco/__init__.py`
- Create: `README.md`
- Test: `tests/test_real_testdata.py`

- [ ] **Step 1: Write a real-data integration test**

```python
def test_real_pbmc_dataset_end_to_end():
    adata = ad.read_h5ad("testdata/pbmc3k_refdata.h5ad", backed="r")
    view = SingleCellView(adata)
    dot = plot_dot(view, ["CD3D", "MS4A1", "NKG7", "LYZ"], "agg")
    emb = plot_embedding(view, "CD3D", selection=CellSelection(["L1_AAACCCAGTGGAACAC"]))
    assert len(dot.data) == 1
    assert emb.data
    assert not view.has_genome_track()
```

- [ ] **Step 2: Run and confirm failure until public exports exist**

Run: `.venv/bin/python -m pytest tests/test_real_testdata.py -q`
Expected: FAIL before public API re-exports.

- [ ] **Step 3: Re-export the complete public API**

Export version, data classes, plot functions, stats functions/result, palette helpers, composition helpers, and export functions from `pyguanaco`.

- [ ] **Step 4: Document installation, quickstart, optional extras, test-data preparation, and RNA-only track limitation**

README examples use the provided PBMC dataset and `.venv/bin/python`.

- [ ] **Step 5: Run the full verification suite**

Run: `.venv/bin/python -m pytest -q`
Run: `.venv/bin/python scripts/prepare_testdata.py --input testdata/pbmc3k_refdata.h5ad --validate-only`
Run: `.venv/bin/python -m compileall -q src scripts`
Expected: all tests pass; validation succeeds; compilation exits 0.
