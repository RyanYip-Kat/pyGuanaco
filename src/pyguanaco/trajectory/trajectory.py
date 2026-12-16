"""AnnData-native trajectory analysis and visualization for scATAC data."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

from ..utils.atac import (
    AtacDataError,
    ordered_observed_levels,
    resolve_atac_matrix,
    resolve_embedding,
    resolve_reduced_dims,
    require_atac_anndata,
)


@dataclass
class TrajectoryMatrix:
    """Pseudo-time-ordered, smoothed feature matrix."""

    data: np.ndarray
    feature_names: list[str]
    cell_names: list[str]
    pseudotime: np.ndarray
    label: np.ndarray | None = None
    name: str | None = None
    use_matrix: str = "PeakMatrix"
    log2_norm: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return self.data.shape[0]

    @property
    def n_features(self) -> int:
        return self.data.shape[0]

    @property
    def n_cells(self) -> int:
        return self.data.shape[1]

    def subset(self, feature_names: list[str]) -> "TrajectoryMatrix":
        positions = {name: index for index, name in enumerate(self.feature_names)}
        selected = [positions[name] for name in feature_names if name in positions]
        if not selected:
            raise AtacDataError("None of the requested features are present")
        return TrajectoryMatrix(
            data=self.data[selected, :].copy(),
            feature_names=[self.feature_names[index] for index in selected],
            cell_names=list(self.cell_names),
            pseudotime=self.pseudotime.copy(),
            label=None if self.label is None else self.label.copy(),
            name=self.name,
            use_matrix=self.use_matrix,
            log2_norm=self.log2_norm,
            metadata=dict(self.metadata),
        )

    def __getitem__(self, key: Any) -> "TrajectoryMatrix":
        if isinstance(key, tuple):
            key = key[0]
        if isinstance(key, str):
            key = [key]
        if not isinstance(key, (list, tuple, np.ndarray)):
            raise AtacDataError("Subset with a feature name or list of names")
        return self.subset([str(value) for value in key])


def add_trajectory(
    adata: ad.AnnData,
    name: str = "Trajectory",
    trajectory: list[str] | None = None,
    group_by: str = "Clusters",
    reduced_dims: str = "IterativeLSI",
    embedding: str | None = None,
    pre_filter_quantile: float = 0.9,
    post_filter_quantile: float = 0.9,
    use_all: bool = False,
    dof: int = 250,
    spar: float = 1.0,
    seed: int = 1,
    force: bool = False,
    verbose: bool = True,
) -> ad.AnnData:
    """Fit a supervised trajectory through an ordered sequence of groups."""
    require_atac_anndata(adata)
    del dof, spar, seed
    if force is False and name in adata.obs:
        return adata
    if trajectory is None or len(trajectory) < 2:
        raise AtacDataError("trajectory must contain at least two groups")
    if group_by not in adata.obs:
        raise AtacDataError(f"group_by column {group_by!r} not found in obs")
    if not 0 < pre_filter_quantile <= 1 or not 0 < post_filter_quantile <= 1:
        raise AtacDataError("filter quantiles must be in (0, 1]")

    ordered_groups = [str(value) for value in trajectory]
    group_series = adata.obs[group_by]
    valid_groups = group_series.notna().to_numpy()
    group_values = np.asarray(
        [str(value) for value in group_series.to_numpy()], dtype=object
    )
    missing = [
        group
        for group in ordered_groups
        if not np.any(valid_groups & (group_values == group))
    ]
    if missing:
        raise AtacDataError(f"No cells found for trajectory groups: {missing}")

    if embedding is not None:
        coordinates, space_name = resolve_embedding(adata, embedding)
    else:
        coordinates = resolve_reduced_dims(adata, reduced_dims)
        space_name = str(reduced_dims)
    if coordinates.shape[1] < 1:
        raise AtacDataError("Trajectory coordinates must have at least one dimension")

    filtered_centroids: list[np.ndarray] = []
    for group in ordered_groups:
        indices = np.flatnonzero(valid_groups & (group_values == group))
        group_coordinates = coordinates[indices]
        if len(indices) > 5:
            centroid = group_coordinates.mean(axis=0)
            distances = np.linalg.norm(group_coordinates - centroid, axis=1)
            cutoff = float(np.quantile(distances, pre_filter_quantile))
            keep = distances <= cutoff
            if keep.any():
                group_coordinates = group_coordinates[keep]
        filtered_centroids.append(group_coordinates.mean(axis=0))
    centroids = np.asarray(filtered_centroids, dtype=float)
    if len(centroids) < 2 or np.allclose(centroids[0], centroids[-1]):
        raise AtacDataError("Trajectory group centroids do not define a path")

    curve, curve_time = _fit_centroid_curve(
        centroids,
        n_points=max(200, 50 * len(centroids)),
    )
    eligible_mask = (
        valid_groups
        if use_all
        else valid_groups & np.isin(group_values, ordered_groups)
    )
    eligible_indices = np.flatnonzero(eligible_mask)
    if eligible_indices.size == 0:
        raise AtacDataError("No cells are eligible for trajectory assignment")

    model = NearestNeighbors(n_neighbors=1)
    model.fit(curve)
    distances, neighbors = model.kneighbors(coordinates[eligible_indices])
    nearest = neighbors[:, 0]
    distances = distances[:, 0]
    keep = np.ones(len(eligible_indices), dtype=bool)
    if eligible_indices.size > 50 and post_filter_quantile < 1:
        cutoff = float(np.quantile(distances, post_filter_quantile))
        keep = distances <= cutoff
    assigned_indices = eligible_indices[keep]
    assigned_time = 100.0 * curve_time[nearest[keep]]

    pseudotime = np.full(adata.n_obs, np.nan, dtype=np.float64)
    pseudotime[assigned_indices] = assigned_time
    adata.obs[name] = pseudotime
    adata.uns[f"{name}_trajectory_curve"] = curve.astype(np.float32)
    adata.uns[f"{name}_trajectory_curve_pseudotime"] = (
        100.0 * curve_time
    ).astype(np.float32)
    adata.uns[f"{name}_trajectory_clusters"] = np.asarray(
        ordered_groups, dtype=str
    )
    adata.uns[f"{name}_trajectory_params"] = {
        "type": "supervised",
        "groupBy": str(group_by),
        "space": space_name,
        "useAll": bool(use_all),
    }
    if verbose:
        print(f"Assigned pseudotime to {len(assigned_indices)} cells in adata.obs[{name!r}]")
    return adata


def add_slingshot_trajectories(
    adata: ad.AnnData,
    name: str = "SlingShot",
    use_groups: list[str] | None = None,
    principal_group: str | None = None,
    group_by: str = "Clusters",
    embedding: str | None = None,
    reduced_dims: str | None = "IterativeLSI",
    force: bool = False,
    seed: int = 1,
    verbose: bool = True,
) -> ad.AnnData:
    """Infer minimum-spanning-tree principal-curve lineages."""
    require_atac_anndata(adata)
    del seed
    if force is False and f"{name}_trajectory_params" in adata.uns:
        return adata
    if group_by not in adata.obs:
        raise AtacDataError(f"group_by column {group_by!r} not found in obs")

    if embedding is not None:
        coordinates, space_name = resolve_embedding(adata, embedding)
    elif reduced_dims is not None:
        coordinates = resolve_reduced_dims(adata, reduced_dims)
        space_name = str(reduced_dims)
    else:
        try:
            coordinates, space_name = resolve_embedding(adata, None)
        except AtacDataError:
            coordinates = resolve_reduced_dims(adata, "IterativeLSI")
            space_name = "IterativeLSI"

    group_series = adata.obs[group_by]
    valid_mask = group_series.notna().to_numpy()
    group_values = np.asarray(
        [str(value) for value in group_series.to_numpy()], dtype=object
    )
    observed_groups = [
        str(value) for value in ordered_observed_levels(group_series)
    ]
    selected_groups = (
        observed_groups
        if use_groups is None
        else [str(value) for value in use_groups if str(value) in observed_groups]
    )
    if len(selected_groups) < 2:
        raise AtacDataError("Need at least two groups for trajectory inference")

    subset_mask = valid_mask & np.isin(group_values, selected_groups)
    subset_indices = np.flatnonzero(subset_mask)
    subset_coords = coordinates[subset_indices]
    subset_groups = group_values[subset_indices]
    centroids = {
        group: subset_coords[subset_groups == group].mean(axis=0)
        for group in selected_groups
        if np.any(subset_groups == group)
    }
    active_groups = [group for group in selected_groups if group in centroids]
    if len(active_groups) < 2:
        raise AtacDataError("Need at least two groups with cells")

    centroid_matrix = np.asarray([centroids[group] for group in active_groups])
    tree = minimum_spanning_tree(squareform(pdist(centroid_matrix))).toarray()
    tree = tree + tree.T
    if principal_group is None:
        start = 0
    else:
        start = (
            active_groups.index(str(principal_group))
            if str(principal_group) in active_groups
            else 0
        )
    degrees = (tree > 0).sum(axis=1)
    leaves = [
        index
        for index in range(len(active_groups))
        if degrees[index] == 1 and index != start
    ]
    if not leaves:
        leaves = [
            index for index in range(len(active_groups)) if index != start
        ]
    lineages = [
        [active_groups[index] for index in _find_path_mst(tree, start, leaf)]
        for leaf in leaves
    ]
    lineages = [lineage for lineage in lineages if len(lineage) >= 2]
    if not lineages:
        raise AtacDataError("No lineages were found in the group centroid tree")

    for lineage_index, lineage in enumerate(lineages):
        column = f"{name}.Curve{lineage_index + 1}"
        values = np.full(adata.n_obs, np.nan, dtype=np.float64)
        lineage_mask = subset_mask & np.isin(group_values, lineage)
        lineage_indices = np.flatnonzero(lineage_mask)
        lineage_centroids = np.asarray([centroids[group] for group in lineage])
        projected = _project_to_curve(
            coordinates[lineage_indices], lineage_centroids
        )
        values[lineage_indices] = 100.0 * _get_quantiles(projected)
        adata.obs[column] = values

    adata.uns[f"{name}_lineages"] = np.asarray(
        [",".join(lineage) for lineage in lineages], dtype=str
    )
    adata.uns[f"{name}_trajectory_params"] = {
        "type": "slingshot",
        "groupBy": str(group_by),
        "principalGroup": str(principal_group) if principal_group is not None else "",
        "space": space_name,
        "nLineages": int(len(lineages)),
    }
    if verbose:
        print(f"Stored {len(lineages)} lineage curves using prefix {name!r}")
    return adata


def get_trajectory(
    adata: ad.AnnData,
    name: str = "Trajectory",
    use_matrix: str = "PeakMatrix",
    log2_norm: bool | None = None,
    smooth_window: int = 11,
    trajectory_label: str | None = None,
    sample_cells: int = 50_000,
    features: list[str] | None = None,
    verbose: bool = True,
    **kwargs: Any,
) -> TrajectoryMatrix:
    """Extract a pseudo-time-sorted and smoothed feature matrix."""
    del kwargs
    require_atac_anndata(adata)
    if name not in adata.obs:
        raise AtacDataError(f"Trajectory column {name!r} not found in obs")
    if smooth_window < 1:
        raise AtacDataError("smooth_window must be positive")
    pseudotime_series = pd.to_numeric(adata.obs[name], errors="coerce")
    pseudotime_series = pseudotime_series.dropna().sort_values(kind="mergesort")
    if pseudotime_series.empty:
        raise AtacDataError(f"No finite pseudotime values found in obs[{name!r}]")
    if len(pseudotime_series) > int(sample_cells):
        positions = np.unique(
            np.linspace(
                0,
                len(pseudotime_series) - 1,
                int(sample_cells),
            ).round().astype(int)
        )
        pseudotime_series = pseudotime_series.iloc[positions]
    cells = [str(cell) for cell in pseudotime_series.index]
    times = pseudotime_series.to_numpy(dtype=float)

    matrix, feature_names = _get_trajectory_matrix(
        adata,
        use_matrix=use_matrix,
        cells=cells,
        features=features,
    )
    is_motif = str(use_matrix).lower() in {
        "motifmatrix",
        "deviationsmatrix",
    }
    if log2_norm is None:
        log2_norm = not is_motif
    if log2_norm:
        if np.any(matrix < -1e-9):
            raise AtacDataError(
                "Cannot apply log2 normalization to a matrix containing negative values"
            )
        matrix = np.log2(np.maximum(matrix, 0.0) + 1.0)
    matrix = _smooth_matrix(matrix, smooth_window=int(smooth_window))

    label = None
    if trajectory_label is not None:
        if trajectory_label not in adata.obs:
            raise AtacDataError(
                f"trajectory_label column {trajectory_label!r} not found in obs"
            )
        label = adata.obs.loc[cells, trajectory_label].astype(object).to_numpy()
    if verbose:
        print(
            f"Extracted trajectory matrix {matrix.shape[0]} features x "
            f"{matrix.shape[1]} cells"
        )
    return TrajectoryMatrix(
        data=np.asarray(matrix, dtype=np.float64),
        feature_names=feature_names,
        cell_names=cells,
        pseudotime=times,
        label=label,
        name=str(name),
        use_matrix=str(use_matrix),
        log2_norm=bool(log2_norm),
        metadata={"smoothWindow": int(smooth_window)},
    )


def correlate_trajectories(
    traj_a: TrajectoryMatrix,
    traj_b: TrajectoryMatrix,
    cor_cut_off: float = 0.6,
    fdr_cut_off: float = 0.05,
    max_cells_cor: int = 2000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Correlate feature rows from two pseudo-time-ordered matrices."""
    a = np.asarray(traj_a.data, dtype=float)
    b = np.asarray(traj_b.data, dtype=float)
    cells_a = list(traj_a.cell_names)
    cells_b = list(traj_b.cell_names)
    cells_b_set = set(cells_b)
    common = [cell for cell in cells_a if cell in cells_b_set]
    if len(common) < 3:
        raise AtacDataError(
            "Trajectory matrices share too few cells for correlation"
        )
    index_a = {cell: index for index, cell in enumerate(cells_a)}
    index_b = {cell: index for index, cell in enumerate(cells_b)}
    a = a[:, [index_a[cell] for cell in common]]
    b = b[:, [index_b[cell] for cell in common]]
    if a.shape[1] > int(max_cells_cor):
        keep = np.unique(
            np.linspace(
                0,
                a.shape[1] - 1,
                int(max_cells_cor),
            ).round().astype(int)
        )
        a = a[:, keep]
        b = b[:, keep]

    correlation = _row_corr_matrix(a, b)
    n_a = correlation.shape[0]
    degrees_freedom = max(a.shape[1] - 2, 1)
    denominator = np.maximum(1.0 - correlation * correlation, 1e-12)
    t_stat = correlation * np.sqrt(degrees_freedom / denominator)
    pvalues = 2.0 * _t_sf(np.abs(t_stat), degrees_freedom)
    fdr = _bh_correction_flat(pvalues)

    best = np.argmax(np.abs(correlation), axis=1)
    mappings = pd.DataFrame(
        {
            "name1": [traj_a.feature_names[index] for index in range(n_a)],
            "name2": [traj_b.feature_names[int(index)] for index in best],
            "cor": correlation[np.arange(n_a), best],
            "corFDR": fdr[np.arange(n_a), best],
        }
    )
    mappings = mappings[
        (np.abs(mappings["cor"]) >= cor_cut_off)
        & (mappings["corFDR"] <= fdr_cut_off)
    ].sort_values("cor", ascending=False)
    mappings = mappings.reset_index(drop=True)
    if verbose:
        print(f"Found {len(mappings)} correlated trajectory feature mappings")
    return {
        "correlatedMappings": mappings,
        "corMat": correlation,
        "pvals": pvalues,
        "FDR": fdr,
    }


def plot_trajectory(
    adata: ad.AnnData,
    trajectory: str = "Trajectory",
    color_by: str = "cellColData",
    name: str | None = None,
    embedding: str = "UMAP",
    continuous_set: str = "solarExtra",
    log2_norm: bool = True,
    size: float = 0.5,
    smooth_window: int = 5,
    **kwargs: Any,
) -> Any:
    """Plot pseudotime on an embedding with a profile panel."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from ..palettes import to_plotly_colorscale

    require_atac_anndata(adata)
    if trajectory not in adata.obs:
        raise AtacDataError(f"Trajectory column {trajectory!r} not found in obs")
    coordinates, embedding_key = resolve_embedding(adata, embedding)
    times = pd.to_numeric(adata.obs[trajectory], errors="coerce").to_numpy(
        dtype=float
    )
    valid = np.isfinite(times)
    if color_by in {"cellColData", "colData", ""}:
        values = times.copy()
        value_label = trajectory
    else:
        if name is None:
            raise AtacDataError(
                "name must specify a feature when color_by is a matrix"
            )
        values = _feature_values(
            adata,
            use_matrix=color_by,
            feature=name,
            log2_norm=log2_norm,
        )
        value_label = f"{color_by}: {name}"
    try:
        colorscale = to_plotly_colorscale(continuous_set)
    except (KeyError, ValueError):
        colorscale = to_plotly_colorscale("pyguanaco_continuous")

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"{trajectory} embedding", f"{value_label} profile"),
        horizontal_spacing=0.12,
    )
    if np.any(~valid):
        figure.add_trace(
            go.Scatter(
                x=coordinates[~valid, 0],
                y=coordinates[~valid, 1],
                mode="markers",
                name="unassigned",
                marker={"size": max(3.0, size * 8), "color": "#c8c8c8"},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    figure.add_trace(
        go.Scatter(
            x=coordinates[valid, 0],
            y=coordinates[valid, 1],
            mode="markers",
            name=value_label,
            marker={
                "size": max(3.0, size * 8),
                "color": values[valid],
                "colorscale": colorscale,
                "showscale": True,
                "colorbar": {"title": value_label},
            },
            customdata=np.column_stack([times[valid], values[valid]]),
            hovertemplate=(
                "Pseudo-time: %{customdata[0]:.2f}<br>"
                "%{customdata[1]:.4g}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    if valid.sum() >= 5:
        path = _cell_trajectory_path(
            coordinates[valid],
            times[valid],
        )
        figure.add_trace(
            go.Scatter(
                x=path[:, 0],
                y=path[:, 1],
                mode="lines",
                name="trajectory",
                line={"color": "#111827", "width": 2},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        if len(path) > 2:
            figure.add_annotation(
                x=path[-1, 0],
                y=path[-1, 1],
                ax=path[-3, 0],
                ay=path[-3, 1],
                xref="x",
                yref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.5,
                arrowcolor="#111827",
            )

    figure.add_trace(
        go.Scatter(
            x=times[valid],
            y=values[valid],
            mode="markers",
            name=value_label,
            showlegend=False,
            marker={"size": max(2.0, size * 5), "color": "#4b5563", "opacity": 0.35},
        ),
        row=1,
        col=2,
    )
    trend_x, trend_y = _binned_trend(
        times[valid], values[valid], max_bins=max(int(smooth_window) * 4, 10)
    )
    if len(trend_x):
        figure.add_trace(
            go.Scatter(
                x=trend_x,
                y=trend_y,
                mode="lines",
                name="trend",
                showlegend=False,
                line={"color": "#b2182b", "width": 2},
            ),
            row=1,
            col=2,
        )
    figure.update_xaxes(title_text=f"{embedding_key} 1", row=1, col=1)
    figure.update_yaxes(title_text=f"{embedding_key} 2", row=1, col=1)
    figure.update_xaxes(title_text="Pseudo-time", row=1, col=2)
    figure.update_yaxes(title_text=value_label, row=1, col=2)
    layout_kwargs = dict(kwargs)
    title_text = layout_kwargs.pop("title", f"{trajectory}: {value_label}")
    figure.update_layout(
        template="plotly_white",
        title=title_text,
        width=1_050,
        height=430,
        legend={"itemsizing": "constant"},
        **layout_kwargs,
    )
    return figure


def plot_trajectory_heatmap(
    traj: TrajectoryMatrix,
    pal: str = "solarExtra",
    color_columns: bool = False,
    column_pal: dict[str, str] | None = None,
    return_mat: bool = False,
    var_cut_off: float = 0.9,
    row_order: list[int] | None = None,
    force: bool = False,
    max_bins: int = 100,
    figsize: tuple[float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Plot or return a feature-by-pseudotime binned heatmap matrix."""
    del force
    import plotly.graph_objects as go

    from ..palettes import get_discrete_colors, to_plotly_colorscale

    matrix = np.asarray(traj.data, dtype=float)
    feature_names = list(traj.feature_names)
    if matrix.shape[1] < 2:
        raise AtacDataError("Trajectory heatmap requires at least two cells")
    if var_cut_off and 0 < var_cut_off < 1:
        variances = np.nanvar(matrix, axis=1)
        cutoff = float(np.nanquantile(variances, var_cut_off))
        keep = variances >= cutoff
        if keep.any():
            matrix = matrix[keep]
            feature_names = [
                feature_names[index] for index in np.flatnonzero(keep)
            ]
    binned = _bin_matrix(matrix, max_bins=int(max_bins))
    if row_order is not None:
        order = [
            int(index)
            for index in row_order
            if 0 <= int(index) < binned.shape[0]
        ]
    else:
        order = _cluster_rows(binned)
    binned = binned[order]
    ordered_names = [feature_names[index] for index in order]
    bin_labels = np.linspace(0.0, 100.0, binned.shape[1])

    if return_mat:
        return pd.DataFrame(binned, index=ordered_names)

    try:
        colorscale = to_plotly_colorscale(pal)
    except (KeyError, ValueError):
        colorscale = to_plotly_colorscale("pyguanaco_continuous")
    figure = go.Figure(
        go.Heatmap(
            z=binned,
            x=bin_labels,
            y=ordered_names,
            colorscale=colorscale,
            colorbar={"title": "value"},
            hovertemplate=(
                "%{y}<br>Pseudo-time: %{x:.1f}<br>Value: %{z:.4g}<extra></extra>"
            ),
        )
    )
    if color_columns and traj.label is not None:
        labels = np.asarray(traj.label, dtype=object)
        dominant = []
        for start, stop in _bin_edges(len(labels), binned.shape[1]):
            values = [
                str(value)
                for value in labels[start:stop]
                if value is not None and str(value) != "nan"
            ]
            dominant.append(
                max(set(values), key=values.count) if values else "NA"
            )
        categories = list(dict.fromkeys(dominant))
        lookup = {label: index for index, label in enumerate(categories)}
        codes = np.asarray([[lookup[value] for value in dominant]], dtype=float)
        if column_pal:
            colors = [column_pal.get(label, "#9ca3af") for label in categories]
        else:
            colors = get_discrete_colors(
                "pyguanaco_discrete_01", n=max(len(categories), 1)
            )
        strip_scale = (
            [[0.0, colors[0]], [1.0, colors[0]]]
            if len(colors) == 1
            else [
                [index / (len(colors) - 1), color]
                for index, color in enumerate(colors)
            ]
        )
        figure.add_trace(
            go.Heatmap(
                z=codes,
                x=bin_labels,
                y=["trajectory"],
                colorscale=strip_scale,
                showscale=False,
                yaxis="y2",
                hoverinfo="skip",
            )
        )
        figure.update_layout(
            yaxis={"domain": [0.0, 0.84]},
            yaxis2={"domain": [0.88, 1.0], "anchor": "x"},
        )
    figure.update_layout(
        template="plotly_white",
        xaxis_title="Pseudo-time",
        yaxis_title="Features",
        title=f"{traj.name or 'Trajectory'}: {traj.use_matrix}",
        height=(figsize[1] * 95 if figsize else max(450, 20 * len(ordered_names))),
        width=(figsize[0] * 95 if figsize else 800),
    )
    if kwargs:
        figure.update_layout(**kwargs)
    return figure


def scale_rows(matrix: np.ndarray) -> np.ndarray:
    """Row-wise z-score."""
    array = np.asarray(matrix, dtype=float)
    centered = array - array.mean(axis=1, keepdims=True)
    sd = array.std(axis=1, keepdims=True)
    return centered / np.maximum(sd, 1e-12)


def _fit_centroid_curve(
    centroids: np.ndarray,
    *,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    segment_lengths = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        curve = np.repeat(centroids[:1], n_points, axis=0)
        return curve, np.linspace(0.0, 1.0, n_points)
    target = np.linspace(0.0, total, n_points)
    if len(centroids) == 2:
        fraction = (target / total)[:, None]
        curve = centroids[0] + fraction * (centroids[1] - centroids[0])
    else:
        try:
            spline = CubicSpline(cumulative, centroids, axis=0, bc_type="natural")
            curve = np.asarray(spline(target), dtype=float)
        except ValueError:
            curve = np.column_stack(
                [
                    np.interp(target, cumulative, centroids[:, dimension])
                    for dimension in range(centroids.shape[1])
                ]
            )
    return curve, target / total


def _get_trajectory_matrix(
    adata: ad.AnnData,
    *,
    use_matrix: str,
    cells: list[str],
    features: list[str] | None,
) -> tuple[np.ndarray, list[str]]:
    obs_lookup = {str(name): index for index, name in enumerate(adata.obs_names)}
    cell_indices = np.asarray([obs_lookup[cell] for cell in cells], dtype=int)
    requested = str(use_matrix).lower()
    if requested in {"motifmatrix", "deviationsmatrix"}:
        base_names = (
            ["MotifMatrix", "DeviationsMatrix"]
            if requested == "deviationsmatrix"
            else ["MotifMatrix"]
        )
        rows: list[np.ndarray] = []
        names: list[str] = []
        seen_keys: set[str] = set()
        for base in base_names:
            for assay in ("deviations", "z"):
                key = f"{base}_{assay}"
                if key not in adata.obsm or key in seen_keys:
                    continue
                seen_keys.add(key)
                values = np.asarray(adata.obsm[key], dtype=float).T
                motif_names = [
                    str(value)
                    for value in np.asarray(
                        adata.uns.get(f"{base}_names", []), dtype=str
                    )
                ]
                if len(motif_names) != values.shape[0]:
                    motif_names = [
                        f"motif_{index}" for index in range(values.shape[0])
                    ]
                indices = np.arange(values.shape[0], dtype=int)
                if features is not None:
                    requested_features = {str(value) for value in features}
                    indices = np.asarray(
                        [
                            index
                            for index, motif in enumerate(motif_names)
                            if f"{assay}:{motif}" in requested_features
                            or motif in requested_features
                        ],
                        dtype=int,
                    )
                    if indices.size == 0:
                        continue
                rows.append(values[indices][:, cell_indices])
                names.extend(
                    f"{assay}:{motif_names[index]}" for index in indices
                )
        if rows:
            return np.vstack(rows).astype(float), names

    matrix, feature_names = resolve_atac_matrix(adata, use_matrix)
    feature_lookup = {
        str(name): index for index, name in enumerate(feature_names)
    }
    if features is None:
        feature_indices = np.arange(len(feature_names), dtype=int)
    else:
        feature_indices = np.asarray(
            [
                feature_lookup[str(name)]
                for name in features
                if str(name) in feature_lookup
            ],
            dtype=int,
        )
        if feature_indices.size == 0:
            raise AtacDataError(
                f"None of the requested features exist in {use_matrix!r}"
            )
    n_selected = feature_indices.size
    n_cells = len(cell_indices)
    if n_selected * n_cells > 150_000_000:
        raise AtacDataError(
            "The requested trajectory matrix is too large to materialize; "
            "pass a focused features list"
        )
    selected = matrix[cell_indices][:, feature_indices]
    if sparse.issparse(selected):
        selected = selected.toarray()
    else:
        selected = np.asarray(selected)
    names = [str(feature_names[index]) for index in feature_indices]
    return selected.T.astype(float), names


def _smooth_matrix(matrix: np.ndarray, smooth_window: int) -> np.ndarray:
    if smooth_window <= 1 or matrix.shape[1] <= 2:
        return np.asarray(matrix, dtype=float)
    window = min(int(smooth_window), matrix.shape[1])
    if window > 2 and window % 2 == 0:
        window -= 1
    return uniform_filter1d(
        np.asarray(matrix, dtype=float),
        size=window,
        axis=1,
        mode="nearest",
    )


def _row_corr_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    def standardize(values: np.ndarray) -> np.ndarray:
        centered = values - values.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        return centered / np.maximum(norm, 1e-12)

    return standardize(a) @ standardize(b).T


def _t_sf(t_values: np.ndarray, degrees_freedom: int) -> np.ndarray:
    from scipy import special

    return special.stdtr(degrees_freedom, -np.abs(np.asarray(t_values, dtype=float)))


def _bh_correction_flat(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    flat = values.ravel()
    finite = np.isfinite(flat)
    adjusted = np.ones_like(flat)
    if finite.any():
        selected = flat[finite]
        order = np.argsort(selected)
        ranked = selected[order]
        raw = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
        monotone = np.minimum.accumulate(raw[::-1])[::-1]
        result = np.empty_like(ranked)
        result[order] = np.minimum(monotone, 1.0)
        adjusted[finite] = result
    return adjusted.reshape(values.shape)


def _bin_edges(n_cols: int, n_bins: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n_cols, min(int(n_bins), n_cols) + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]


def _bin_matrix(matrix: np.ndarray, max_bins: int) -> np.ndarray:
    n_bins = min(int(max_bins), matrix.shape[1])
    if n_bins <= 1:
        return matrix.mean(axis=1, keepdims=True)
    output = np.empty((matrix.shape[0], n_bins), dtype=float)
    for index, (start, stop) in enumerate(_bin_edges(matrix.shape[1], n_bins)):
        output[:, index] = matrix[:, start:stop].mean(axis=1)
    return output


def _cluster_rows(matrix: np.ndarray) -> list[int]:
    from scipy.cluster.hierarchy import leaves_list, linkage

    if matrix.shape[0] < 2:
        return list(range(matrix.shape[0]))
    distances = pdist(np.nan_to_num(matrix, nan=0.0), metric="euclidean")
    if not np.any(distances > 0):
        return list(range(matrix.shape[0]))
    return list(leaves_list(linkage(distances, method="ward")))


def _get_quantiles(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if len(array) <= 1:
        return np.full(len(array), 0.5)
    ranks = rankdata(array, method="average")
    return (ranks - 1.0) / max(len(array) - 1.0, 1.0)


def _find_path_mst(tree: np.ndarray, start: int, end: int) -> list[int]:
    adjacency = {index: [] for index in range(tree.shape[0])}
    n_nodes = tree.shape[0]
    for left in range(n_nodes):
        for right in range(left + 1, n_nodes):
            if tree[left, right] > 0:
                adjacency[left].append(right)
                adjacency[right].append(left)
    queue: deque[tuple[int, list[int]]] = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        for neighbor in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return [start, end]


def _project_to_curve(
    coordinates: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    n_cells = coordinates.shape[0]
    segment_vectors = centroids[1:] - centroids[:-1]
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])
    if total_length <= 1e-12:
        return np.zeros(n_cells, dtype=float)
    projected_time = np.zeros(n_cells, dtype=float)
    for cell_index, cell in enumerate(coordinates):
        best_distance = np.inf
        best_position = 0.0
        for segment_index, segment in enumerate(segment_vectors):
            length_squared = float(np.dot(segment, segment))
            if length_squared <= 1e-12:
                fraction = 0.0
            else:
                fraction = float(
                    np.clip(
                        np.dot(cell - centroids[segment_index], segment)
                        / length_squared,
                        0.0,
                        1.0,
                    )
                )
            projection = centroids[segment_index] + fraction * segment
            distance = float(np.linalg.norm(cell - projection))
            if distance < best_distance:
                best_distance = distance
                best_position = (
                    cumulative[segment_index]
                    + fraction * segment_lengths[segment_index]
                ) / total_length
        projected_time[cell_index] = best_position
    return projected_time


def _cell_trajectory_path(
    coordinates: np.ndarray,
    pseudotime: np.ndarray,
    *,
    n_points: int = 300,
    smooth_frac: float = 0.02,
) -> np.ndarray:
    order = np.argsort(pseudotime, kind="mergesort")
    ordered = np.asarray(coordinates[order], dtype=float)
    times = np.asarray(pseudotime[order], dtype=float)
    n_cells = len(times)
    if n_cells < 3:
        return ordered
    window = max(5, int(n_cells * smooth_frac))
    if window % 2 == 0:
        window += 1
    window = min(window, n_cells)
    smoothed = uniform_filter1d(ordered, size=window, axis=0, mode="nearest")
    output_points = min(int(n_points), n_cells)
    target = np.linspace(times[0], times[-1], output_points)
    path = np.empty((output_points, ordered.shape[1]), dtype=float)
    for dimension in range(ordered.shape[1]):
        path[:, dimension] = np.interp(
            target, times, smoothed[:, dimension]
        )
    return path


def _binned_trend(
    times: np.ndarray,
    values: np.ndarray,
    *,
    max_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(times) & np.isfinite(values)
    times = times[finite]
    values = values[finite]
    if len(times) < 3:
        return np.empty(0), np.empty(0)
    n_bins = min(int(max_bins), len(times))
    edges = np.linspace(float(times.min()), float(times.max()), n_bins + 1)
    centers: list[float] = []
    means: list[float] = []
    for index in range(n_bins):
        if index == n_bins - 1:
            mask = (times >= edges[index]) & (times <= edges[index + 1])
        else:
            mask = (times >= edges[index]) & (times < edges[index + 1])
        if mask.any():
            centers.append(0.5 * (edges[index] + edges[index + 1]))
            means.append(float(values[mask].mean()))
    return np.asarray(centers), np.asarray(means)


def _feature_values(
    adata: ad.AnnData,
    *,
    use_matrix: str,
    feature: str,
    log2_norm: bool,
) -> np.ndarray:
    matrix, names = resolve_atac_matrix(adata, use_matrix)
    lookup = {str(name): index for index, name in enumerate(names)}
    if str(feature) not in lookup:
        raise AtacDataError(
            f"Feature {feature!r} not found in matrix {use_matrix!r}"
        )
    values = matrix[:, lookup[str(feature)]]
    values = values.toarray().ravel() if sparse.issparse(values) else np.asarray(values).ravel()
    values = np.asarray(values, dtype=float)
    if log2_norm:
        if np.any(values < -1e-9):
            raise AtacDataError("Cannot log2-normalize negative feature values")
        values = np.log2(np.maximum(values, 0.0) + 1.0)
    return values


__all__ = [
    "TrajectoryMatrix",
    "add_slingshot_trajectories",
    "add_trajectory",
    "correlate_trajectories",
    "get_trajectory",
    "plot_trajectory",
    "plot_trajectory_heatmap",
    "scale_rows",
]
