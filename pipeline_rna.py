#!/usr/bin/env python3
"""Run the complete pyGuanaco RNA analysis and reporting workflow."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

import pyguanaco
from pyguanaco import (
    CellSelection,
    SingleCellView,
    export_stats,
    pairwise_tests,
    plot_dot,
    plot_embedding,
    plot_matrix,
    plot_violin,
    run_test,
    save,
    stack,
    standardize_by_gene,
    write_report,
)
from pyguanaco.plots._common import aggregate_group_statistics

DEFAULT_INPUT = Path("testdata/pbmc3k_refdata.h5ad")
DEFAULT_OUTPUT = Path("output/rna")
DEFAULT_MARKERS = (
    "CD3D",
    "IL7R",
    "NKG7",
    "GNLY",
    "MS4A1",
    "CD14",
    "FCGR3A",
    "LYZ",
    "FCER1A",
    "PPBP",
)
PREFERRED_VIOLIN_GROUPS = ("B", "CD4_T", "CD14_Mono", "NK")
COLOR_CLIP = 2.5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input H5AD path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--groupby",
        default="agg",
        help="Observation metadata column used for grouping (default: agg)",
    )
    parser.add_argument(
        "--embedding-key",
        default="X_umap",
        help="Two-dimensional embedding in obsm (default: X_umap)",
    )
    parser.add_argument(
        "--top-n-selection",
        type=int,
        default=200,
        help="Number of top focus-gene cells to highlight (default: 200)",
    )
    parser.add_argument(
        "--markers",
        nargs="+",
        default=list(DEFAULT_MARKERS),
        help="Marker genes for dot plot and matrix view",
    )
    parser.add_argument(
        "--title",
        default="PBMC RNA Pipeline Report",
        help="Title used for the HTML report",
    )
    return parser


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    groupby: str = "agg",
    embedding_key: str = "X_umap",
    top_n_selection: int = 200,
    markers: Sequence[str] | None = None,
    title: str = "PBMC RNA Pipeline Report",
) -> dict[str, Any]:
    """Run validation, selection, statistics, plotting, reporting, and auditing."""
    started = time.perf_counter()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")
    if top_n_selection < 1:
        raise ValueError("top_n_selection must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(input_path, backed="r")
    try:
        return _run_pipeline_with_data(
            adata,
            input_path=input_path,
            output_dir=output_dir,
            figure_dir=figure_dir,
            groupby=groupby,
            embedding_key=embedding_key,
            top_n_selection=top_n_selection,
            markers=list(markers or DEFAULT_MARKERS),
            title=title,
            started=started,
        )
    finally:
        file_handle = getattr(adata, "file", None)
        if file_handle is not None:
            file_handle.close()


def _run_pipeline_with_data(
    adata: ad.AnnData,
    *,
    input_path: Path,
    output_dir: Path,
    figure_dir: Path,
    groupby: str,
    embedding_key: str,
    top_n_selection: int,
    markers: Sequence[str],
    title: str,
    started: float,
) -> dict[str, Any]:
    view = SingleCellView(adata, embedding_key=embedding_key)
    if not view.obs_names.is_unique:
        raise ValueError("Observation names must be unique")
    if groupby not in view.obs:
        raise KeyError(f"groupby column {groupby!r} not found in obs")
    group_series = view.obs[groupby]
    if group_series.isna().any():
        raise ValueError(f"obs[{groupby!r}] contains missing values")
    group_order = _observed_levels(group_series)
    if len(group_order) < 2:
        raise ValueError(
            f"obs[{groupby!r}] must contain at least two groups"
        )

    _ = view.embedding
    available_markers = _available_markers(view, markers)
    focus_gene = "CD3D" if "CD3D" in available_markers else available_markers[0]
    focus_slug = _slug(focus_gene)
    group_slug = _slug(groupby)

    focus_values = _expression_vector(view.expression([focus_gene]))
    valid_mask = (
        np.isfinite(focus_values)
        & group_series.notna().to_numpy()
    )
    if not np.any(valid_mask):
        raise ValueError(f"No finite {focus_gene} values remain for analysis")
    valid_positions = np.flatnonzero(valid_mask)
    valid_values = focus_values[valid_positions]
    valid_groups = group_series.to_numpy()[valid_positions]
    valid_obs = view.obs.iloc[valid_positions]

    selected_positions = _top_expression_positions(
        focus_values,
        view.obs_names.to_numpy(),
        top_n_selection,
    )
    selected_names = view.obs_names.to_numpy()[selected_positions].astype(str).tolist()
    selection = CellSelection(
        selected_names,
        label=f"Top {len(selected_names)} {focus_gene} cells",
    )
    selected_table = _selected_cells_table(
        selected_positions,
        focus_gene=focus_gene,
        focus_values=focus_values,
        obs=view.obs,
        groupby=groupby,
    )
    selected_cells_path = output_dir / "selected_cells.csv"
    selected_table.to_csv(selected_cells_path, index=False)

    group_summary = _group_summary(group_series, group_order)
    group_summary_path = output_dir / "group_summary.csv"
    group_summary.to_csv(group_summary_path, index=False)

    means, fractions = aggregate_group_statistics(
        view,
        available_markers,
        groupby,
        group_order=group_order,
    )
    zscores = standardize_by_gene(means, clip=COLOR_CLIP)
    marker_statistics = _marker_statistics(means, fractions, zscores)
    marker_statistics_path = output_dir / "marker_group_statistics.csv"
    marker_statistics.to_csv(marker_statistics_path, index=False)

    kruskal_result = run_test(
        valid_values,
        valid_groups,
        mode="mode1",
    )
    pairwise_results = pairwise_tests(
        valid_values,
        valid_groups,
        group_order=group_order,
        correction="holm",
    )
    pairwise_path = output_dir / f"{focus_slug}_pairwise_statistics.csv"
    _pairwise_table(pairwise_results).to_csv(pairwise_path, index=False)

    covariate_column = _choose_covariate(view.obs, groupby)
    ols_result = None
    if covariate_column is not None:
        covariate_values = valid_obs[covariate_column].reset_index(drop=True)
        if (
            isinstance(covariate_values.dtype, pd.CategoricalDtype)
            or not pd.api.types.is_numeric_dtype(covariate_values.dtype)
        ):
            covariate_values = covariate_values.astype(str)
        ols_result = run_test(
            valid_values,
            valid_groups,
            mode="mode3",
            covariates=pd.DataFrame({"batch": covariate_values}),
            group_col=groupby,
        )

    statistics_payload: dict[str, Any] = {"kruskal_wallis": kruskal_result}
    if ols_result is not None:
        statistics_payload["ols_model"] = ols_result
    statistics_path = output_dir / f"{focus_slug}_statistics.json"
    export_stats(statistics_payload, statistics_path)

    dot_figure = plot_dot(
        view,
        available_markers,
        groupby,
        scale_by="gene",
        dot_scale="sqrt",
        color_clip=COLOR_CLIP,
        show_values=True,
        group_order=group_order,
        title=f"{groupby}: marker expression and detection",
    )
    matrix_figure = plot_matrix(
        view,
        available_markers,
        groupby,
        scale_by="gene",
        color_clip=COLOR_CLIP,
        group_order=group_order,
        title=f"{groupby}: marker expression matrix",
    )
    focus_embedding_figure = plot_embedding(
        view,
        focus_gene,
        cmap="pyguanaco_continuous",
        selection=selection,
        title=f"{embedding_key}: {focus_gene} with selected cells",
    )
    group_embedding_figure = plot_embedding(
        view,
        groupby,
        cmap="pyguanaco_discrete_01",
        title=f"{embedding_key}: {groupby}",
    )
    violin_groups = _select_violin_groups(group_order)
    violin_figure = plot_violin(
        view,
        focus_gene,
        groupby,
        stats_mode="mode1",
        group_order=violin_groups,
        correction="holm",
        title=f"{focus_gene} by {groupby} with inline statistics",
    )
    overview_figure = stack(
        [
            dot_figure,
            matrix_figure,
            focus_embedding_figure,
            violin_figure,
        ],
        ncols=2,
        shared_legend=True,
        title="pyGuanaco RNA analysis overview",
    )

    figure_files = {
        "dotplot_markers.png": dot_figure,
        "matrix_markers.png": matrix_figure,
        f"embedding_{focus_slug}_selection.png": focus_embedding_figure,
        f"embedding_{group_slug}.png": group_embedding_figure,
        f"violin_{focus_slug}_by_{group_slug}.png": violin_figure,
        "overview_combined.png": overview_figure,
    }
    for filename, figure in figure_files.items():
        save(
            figure,
            figure_dir / filename,
            format="png",
            include_plotlyjs=True,
        )

    report_figures = {
        "Marker dot plot": dot_figure,
        "Marker expression matrix": matrix_figure,
        f"Embedding: {focus_gene}": focus_embedding_figure,
        f"Embedding: {groupby}": group_embedding_figure,
        f"Violin: {focus_gene}": violin_figure,
        "Combined overview": overview_figure,
    }
    report_descriptions = {
        "Marker dot plot": "Perceptual sqrt-sized dots show group mean expression and detection fraction.",
        "Marker expression matrix": "Gene-by-group mean expression matrix for the same marker panel.",
        f"Embedding: {focus_gene}": f"{focus_gene} expression with the top {len(selected_names)} cells highlighted.",
        f"Embedding: {groupby}": f"Categorical coloring of {groupby} across the two-dimensional embedding.",
        f"Violin: {focus_gene}": (
            f"{focus_gene} distributions for representative {groupby} groups "
            "with Holm-corrected pairwise annotations."
        ),
        "Combined overview": "A 2x2 composition of the dot, matrix, embedding, and violin panels.",
    }
    report_path = output_dir / "report.png"
    write_report(
        report_path,
        report_figures,
        title=title,
        descriptions=report_descriptions,
        stat_results=(
            [kruskal_result, ols_result]
            if ols_result is not None
            else [kruskal_result]
        ),
    )

    result_paths = [
        selected_cells_path,
        group_summary_path,
        marker_statistics_path,
        pairwise_path,
        statistics_path,
        report_path,
    ]
    output_figures = [
        _file_record(output_dir, figure_dir / filename)
        for filename in figure_files
    ]
    output_results = [
        _file_record(output_dir, path) for path in result_paths
    ]
    manifest_path = output_dir / "pipeline_manifest.json"
    manifest = {
        "status": "success",
        "pipeline": Path(__file__).name,
        "title": title,
        "input": {
            "path": str(input_path),
            "size_bytes": input_path.stat().st_size,
        },
        "dataset": {
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "obs_columns": adata.obs.columns.tolist(),
            "embedding_key": embedding_key,
            "groupby": groupby,
            "n_groups": len(group_order),
        },
        "parameters": {
            "markers_requested": list(markers),
            "markers_used": available_markers,
            "focus_gene": focus_gene,
            "top_n_selection": top_n_selection,
            "selected_cells": len(selected_names),
            "selection_cutoff": float(focus_values[selected_positions[-1]]),
            "violin_groups": violin_groups,
            "color_clip": COLOR_CLIP,
            "correction": "holm",
            "covariate": covariate_column,
        },
        "statistics": {
            "kruskal_wallis_test": kruskal_result.test,
            "kruskal_wallis_statistic": _json_float(kruskal_result.statistic),
            "kruskal_wallis_pvalue": _json_float(kruskal_result.pvalue),
            "ols_formula": ols_result.formula if ols_result is not None else None,
            "pairwise_comparisons": len(pairwise_results),
        },
        "genome_track": {
            "available": view.has_genome_track(),
            "note": (
                "Genome track plotting is not part of this RNA workflow"
                if view.has_genome_track()
                else "Input is RNA-only; ATAC/genome track skipped"
            ),
        },
        "outputs": {
            "figures": output_figures,
            "results": output_results,
            "manifest": manifest_path.name,
        },
        "versions": _environment_versions(),
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    _print_summary(manifest, report_path, manifest_path)
    return manifest


def _available_markers(view: SingleCellView, requested: Sequence[str]) -> list[str]:
    var_names = set(view.var_names.astype(str))
    available: list[str] = []
    for marker in requested:
        marker = str(marker)
        if marker in var_names and marker not in available:
            available.append(marker)
    if len(available) < 2:
        raise ValueError(
            "At least two requested marker genes must exist in the dataset"
        )
    return available


def _expression_vector(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        array = np.asarray(matrix.toarray(), dtype=float)
    else:
        array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or array.shape[1] != 1:
        raise ValueError(
            f"Expected one expression column, got shape {array.shape}"
        )
    return array[:, 0]


def _top_expression_positions(
    values: np.ndarray,
    obs_names: np.ndarray,
    top_n: int,
) -> np.ndarray:
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        raise ValueError("No finite values are available for cell selection")
    positive = finite[values[finite] > 0]
    pool = positive if positive.size else finite
    names = np.asarray(obs_names, dtype=str)[pool]
    order = np.lexsort((names, -values[pool]))
    take = min(top_n, pool.size)
    return pool[order[:take]]


def _selected_cells_table(
    positions: np.ndarray,
    *,
    focus_gene: str,
    focus_values: np.ndarray,
    obs: pd.DataFrame,
    groupby: str,
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "cell_id": obs.index.to_numpy()[positions].astype(str),
            "group": obs[groupby].to_numpy()[positions],
            "focus_gene": focus_gene,
            "expression": focus_values[positions],
        }
    )
    added = {"cell_id", "group", "focus_gene", "expression", groupby}
    for column in ("orig.ident", "celltype.l2", "nCount_RNA", "nFeature_RNA", "leiden"):
        if column in obs.columns and column not in added:
            table[column] = obs[column].to_numpy()[positions]
            added.add(column)
    return table


def _group_summary(group_series: pd.Series, group_order: list[Any]) -> pd.DataFrame:
    n_cells = len(group_series)
    counts = [int((group_series == level).sum()) for level in group_order]
    return pd.DataFrame(
        {
            "group": group_order,
            "n_cells": counts,
            "fraction": [count / n_cells for count in counts],
        }
    )


def _marker_statistics(
    means: pd.DataFrame,
    fractions: pd.DataFrame,
    zscores: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for group in means.index:
        for gene in means.columns:
            rows.append(
                {
                    "group": group,
                    "gene": gene,
                    "mean_expression": float(means.loc[group, gene]),
                    "detection_fraction": float(fractions.loc[group, gene]),
                    "zscore": float(zscores.loc[group, gene]),
                }
            )
    return pd.DataFrame(rows)


def _pairwise_table(results: Sequence[Any]) -> pd.DataFrame:
    rows = []
    for result in results:
        first, second = result.comparison
        rows.append(
            {
                "comparison": f"{first} vs {second}",
                "test": result.test,
                "statistic": result.statistic,
                "pvalue": result.pvalue,
                "pvalue_corrected": result.pvalue_corrected,
                "effect_size": result.effect_size,
            }
        )
    return pd.DataFrame(rows)


def _choose_covariate(obs: pd.DataFrame, groupby: str) -> str | None:
    for column in obs.columns:
        if column == groupby:
            continue
        series = obs[column]
        categorical = (
            isinstance(series.dtype, pd.CategoricalDtype)
            or not pd.api.types.is_numeric_dtype(series.dtype)
        )
        if categorical and 1 < series.nunique(dropna=True) <= 50:
            return str(column)
    return None


def _select_violin_groups(group_order: list[Any]) -> list[Any]:
    preferred = [
        group for group in PREFERRED_VIOLIN_GROUPS if group in set(group_order)
    ]
    if len(preferred) >= 2:
        return preferred
    return group_order[: min(4, len(group_order))]


def _observed_levels(series: pd.Series) -> list[Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [
            level
            for level in series.cat.categories
            if bool((series == level).any())
        ]
    return list(pd.unique(series.dropna()))


def _slug(value: str) -> str:
    characters = [
        character.lower() if character.isalnum() else "_"
        for character in str(value)
    ]
    slug = "".join(characters).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "value"


def _file_record(base: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(base).as_posix(),
        "bytes": path.stat().st_size,
    }


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _environment_versions() -> dict[str, str]:
    packages = ("anndata", "numpy", "pandas", "plotly", "statsmodels")
    versions = {
        "python": platform.python_version(),
        "pyguanaco": pyguanaco.__version__,
    }
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _print_summary(
    manifest: dict[str, Any],
    report_path: Path,
    manifest_path: Path,
) -> None:
    dataset = manifest["dataset"]
    outputs = manifest["outputs"]
    print(
        f"Loaded {dataset['n_obs']} cells x {dataset['n_vars']} genes; "
        f"{dataset['n_groups']} groups in {dataset['groupby']!r}"
    )
    print(f"Wrote {len(outputs['figures'])} figures to {report_path.parent / 'figures'}")
    print(f"Wrote {len(outputs['results'])} result files to {report_path.parent}")
    print(f"Report: {report_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Runtime: {manifest['runtime_seconds']:.3f}s")
    print("Pipeline completed successfully.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(
        args.input,
        args.output_dir,
        groupby=args.groupby,
        embedding_key=args.embedding_key,
        top_n_selection=args.top_n_selection,
        markers=args.markers,
        title=args.title,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
