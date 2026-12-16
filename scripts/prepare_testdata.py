#!/usr/bin/env python3
"""Validate the supplied H5AD and optionally create a compact deterministic subset."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

PREFERRED_MARKERS = (
    "CD3D",
    "CD3E",
    "MS4A1",
    "NKG7",
    "GNLY",
    "LYZ",
    "CD14",
    "FCGR3A",
    "LST1",
    "PPBP",
    "IL7R",
    "FCER1A",
)


def validate_dataset(path: Path) -> tuple[ad.AnnData, dict[str, object]]:
    """Open an H5AD in backed mode and validate the plotting requirements."""
    if not path.exists():
        raise FileNotFoundError(f"H5AD file not found: {path}")

    data = ad.read_h5ad(path, backed="r")
    if data.n_obs == 0 or data.n_vars == 0:
        raise ValueError("The dataset must contain at least one cell and one feature")
    if not data.obs_names.is_unique:
        raise ValueError("Cell names in obs index must be unique")
    if not data.var_names.is_unique:
        raise ValueError("Feature names in var index must be unique")
    if "X_umap" not in data.obsm:
        raise ValueError("Missing required embedding: obsm['X_umap']")

    embedding = np.asarray(data.obsm["X_umap"])
    if embedding.ndim != 2 or embedding.shape != (data.n_obs, 2):
        raise ValueError(
            f"obsm['X_umap'] must have shape ({data.n_obs}, 2), got {embedding.shape}"
        )
    if data.obs.shape[1] == 0:
        raise ValueError("The dataset must include at least one observation metadata column")

    info: dict[str, object] = {
        "shape": data.shape,
        "obs_columns": data.obs.columns.tolist(),
        "obsm_keys": list(data.obsm.keys()),
        "layers": [name for name in data.layers if name is not None],
        "has_counts": "counts" in data.layers,
        "has_raw": data.raw is not None,
    }
    return data, info


def _categorical_group_column(obs: pd.DataFrame) -> str | None:
    for column in obs.columns:
        if (
            isinstance(obs[column].dtype, pd.CategoricalDtype)
            and 1 < obs[column].nunique(dropna=True) <= 80
        ):
            return str(column)
    return None


def _allocate_quotas(sizes: list[int], total: int) -> list[int]:
    """Allocate a stratified sample while keeping every non-empty group represented."""
    if total >= sum(sizes):
        return list(sizes)
    if total < len(sizes):
        return [1 if index < total else 0 for index in range(len(sizes))]

    grand_total = sum(sizes)
    quotas = [max(1, int(np.floor(total * size / grand_total))) for size in sizes]
    while sum(quotas) > total:
        candidates = [i for i, q in enumerate(quotas) if q > 1]
        index = max(candidates, key=lambda i: (quotas[i] - total * sizes[i] / grand_total, quotas[i]))
        quotas[index] -= 1
    while sum(quotas) < total:
        candidates = [i for i, (q, size) in enumerate(zip(quotas, sizes)) if q < size]
        index = max(
            candidates,
            key=lambda i: (total * sizes[i] / grand_total - quotas[i], sizes[i] - quotas[i]),
        )
        quotas[index] += 1
    return quotas


def select_cells(
    data: ad.AnnData,
    n_cells: int,
    seed: int,
    groupby: str | None = None,
) -> np.ndarray:
    """Deterministically select cells, stratified by a metadata grouping when possible."""
    if n_cells <= 0:
        raise ValueError("n-cells must be positive")
    if n_cells >= data.n_obs:
        return np.arange(data.n_obs, dtype=np.int64)

    rng = np.random.default_rng(seed)
    group_column = groupby or _categorical_group_column(data.obs)
    if group_column is None:
        selected = rng.choice(data.n_obs, size=n_cells, replace=False)
        return np.sort(selected.astype(np.int64))
    if group_column not in data.obs:
        raise KeyError(f"Unknown groupby column: {group_column}")

    groups = data.obs[group_column]
    if isinstance(groups.dtype, pd.CategoricalDtype):
        levels = [level for level in groups.cat.categories if (groups == level).any()]
    else:
        levels = list(pd.unique(groups.dropna()))
    groups_by_level = [np.flatnonzero(groups.to_numpy() == level) for level in levels]
    if not groups_by_level:
        raise ValueError(f"No usable groups found in obs[{group_column!r}]")

    quotas = _allocate_quotas([len(indices) for indices in groups_by_level], n_cells)
    selected_parts = [
        rng.choice(indices, size=quota, replace=False)
        for indices, quota in zip(groups_by_level, quotas)
        if quota > 0
    ]
    return np.sort(np.concatenate(selected_parts).astype(np.int64))


def select_genes(data: ad.AnnData, n_genes: int, seed: int) -> np.ndarray:
    """Keep informative markers/HVGs first, then fill deterministically."""
    if n_genes <= 0:
        raise ValueError("n-genes must be positive")
    if n_genes >= data.n_vars:
        return np.arange(data.n_vars, dtype=np.int64)

    selected: list[int] = []
    seen: set[int] = set()
    name_to_pos = {name: i for i, name in enumerate(data.var_names)}
    for marker in PREFERRED_MARKERS:
        position = name_to_pos.get(marker)
        if position is not None and position not in seen and len(selected) < n_genes:
            selected.append(position)
            seen.add(position)

    if "highly_variable" in data.var:
        hvg_positions: Iterable[int] = np.flatnonzero(data.var["highly_variable"].to_numpy())
    else:
        hvg_positions = np.arange(data.n_vars)

    for position in hvg_positions:
        position = int(position)
        if position not in seen and len(selected) < n_genes:
            selected.append(position)
            seen.add(position)
        if len(selected) >= n_genes:
            break

    if len(selected) < n_genes:
        rng = np.random.default_rng(seed)
        remaining = np.array([i for i in range(data.n_vars) if i not in seen], dtype=np.int64)
        additions = rng.choice(remaining, size=n_genes - len(selected), replace=False)
        selected.extend(int(item) for item in additions)

    return np.sort(np.asarray(selected[:n_genes], dtype=np.int64))


def prepare_subset(
    input_path: Path,
    output_path: Path,
    *,
    n_cells: int,
    n_genes: int,
    seed: int,
    groupby: str | None = None,
) -> ad.AnnData:
    """Write a selected subset without materializing the full matrix."""
    data, _ = validate_dataset(input_path)
    cell_indices = select_cells(data, n_cells=n_cells, seed=seed, groupby=groupby)
    gene_indices = select_genes(data, n_genes=n_genes, seed=seed)

    subset = data[cell_indices, gene_indices].to_memory()
    subset.raw = None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset.write_h5ad(output_path, compression="gzip")
    return subset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source H5AD path")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination for a compact subset (default: <input-stem>_prepared.h5ad)",
    )
    parser.add_argument("--n-cells", type=int, default=600, help="Number of cells to retain")
    parser.add_argument("--n-genes", type=int, default=1500, help="Number of genes to retain")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for stratified sampling")
    parser.add_argument(
        "--groupby",
        default=None,
        help="Observation column used to stratify cells (default: first suitable categorical column)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the dataset without writing a subset",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _data, info = validate_dataset(args.input)
    n_obs, n_vars = info["shape"]
    print(f"validated: {n_obs} x {n_vars}")
    print(f"obs columns: {', '.join(info['obs_columns'])}")
    print(f"embeddings: {', '.join(info['obsm_keys'])}")
    layers = info["layers"]
    print(f"layers: {', '.join(layers) if layers else 'none'}")
    if args.validate_only:
        return 0

    output = args.output or args.input.with_name(f"{args.input.stem}_prepared.h5ad")
    subset = prepare_subset(
        args.input,
        output,
        n_cells=args.n_cells,
        n_genes=args.n_genes,
        seed=args.seed,
        groupby=args.groupby,
    )
    print(f"wrote: {output}")
    print(f"subset: {subset.n_obs} x {subset.n_vars}")
    print(f"size: {output.stat().st_size / (1024 * 1024):.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
