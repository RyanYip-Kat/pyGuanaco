import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse

from pyguanaco.trajectory import (
    add_slingshot_trajectories,
    add_trajectory,
    correlate_trajectories,
    get_trajectory,
    plot_trajectory,
    plot_trajectory_heatmap,
)


@pytest.fixture
def trajectory_adata():
    n_cells = 12
    t = np.linspace(0.0, 1.0, n_cells)
    counts = np.column_stack(
        [
            1 + 10 * t,
            11 - 10 * t,
            2 + 4 * np.sin(np.pi * t),
            3 + 2 * t,
            1 + np.zeros_like(t),
            2 + np.zeros_like(t),
        ]
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(
                ["C1"] * 6 + ["C2"] * 6, categories=["C1", "C2"]
            )
        },
        index=[f"c{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 6,
            "start": [0, 100, 200, 300, 400, 500],
            "end": [80, 180, 280, 380, 480, 580],
        },
        index=[f"p{i}" for i in range(6)],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(counts.astype(np.float32)),
        obs=obs,
        var=var,
    )
    adata.obsm["X_umap"] = np.column_stack([t * 10.0, np.zeros_like(t)]).astype(
        np.float32
    )
    return adata


def test_add_trajectory_writes_pseudotime_and_curve(trajectory_adata):
    result = add_trajectory(
        trajectory_adata,
        name="Trajectory",
        trajectory=["C1", "C2"],
        group_by="group",
        embedding="X_umap",
        force=True,
        verbose=False,
    )

    assert result is trajectory_adata
    pseudotime = trajectory_adata.obs["Trajectory"]
    assert pseudotime.notna().sum() == 12
    assert pseudotime.loc["c0"] < pseudotime.loc["c11"]
    assert trajectory_adata.uns["Trajectory_trajectory_curve"].shape[0] >= 100
    assert (
        trajectory_adata.uns["Trajectory_trajectory_params"]["type"]
        == "supervised"
    )


def test_slingshot_builds_lineage_pseudotime(trajectory_adata):
    add_slingshot_trajectories(
        trajectory_adata,
        name="Slingshot",
        group_by="group",
        embedding="X_umap",
        principal_group="C1",
        force=True,
        verbose=False,
    )

    curve = trajectory_adata.obs["Slingshot.Curve1"]
    assert curve.notna().sum() == 12
    assert curve.loc["c0"] < curve.loc["c11"]
    assert trajectory_adata.uns["Slingshot_trajectory_params"]["type"] == "slingshot"


def test_get_and_correlate_trajectory_matrices(trajectory_adata):
    add_trajectory(
        trajectory_adata,
        name="Trajectory",
        trajectory=["C1", "C2"],
        group_by="group",
        embedding="X_umap",
        force=True,
        verbose=False,
    )
    trajectory = get_trajectory(
        trajectory_adata,
        name="Trajectory",
        use_matrix="PeakMatrix",
        features=["p0", "p1"],
        log2_norm=False,
        smooth_window=1,
        verbose=False,
    )

    assert trajectory.data.shape == (2, 12)
    assert trajectory.feature_names == ["p0", "p1"]
    assert np.all(np.diff(trajectory.pseudotime) >= 0)
    assert trajectory.cell_names[0] == "c0"

    correlated = correlate_trajectories(
        trajectory,
        trajectory,
        cor_cut_off=0.5,
        fdr_cut_off=1.0,
        verbose=False,
    )
    mappings = correlated["correlatedMappings"]
    assert {"name1", "name2", "cor", "corFDR"} <= set(mappings.columns)
    assert correlated["corMat"].shape == (2, 2)
    assert correlated["FDR"].shape == (2, 2)


def test_trajectory_plots_return_plotly_figures(trajectory_adata):
    add_trajectory(
        trajectory_adata,
        name="Trajectory",
        trajectory=["C1", "C2"],
        group_by="group",
        embedding="X_umap",
        force=True,
        verbose=False,
    )
    trajectory = get_trajectory(
        trajectory_adata,
        name="Trajectory",
        use_matrix="PeakMatrix",
        features=["p0", "p1"],
        log2_norm=False,
        smooth_window=1,
        verbose=False,
    )

    profile = plot_trajectory(
        trajectory_adata,
        trajectory="Trajectory",
        embedding="X_umap",
        color_by="PeakMatrix",
        name="p0",
        log2_norm=False,
    )
    heatmap = plot_trajectory_heatmap(
        trajectory,
        max_bins=6,
        var_cut_off=0,
    )
    matrix = plot_trajectory_heatmap(
        trajectory,
        max_bins=6,
        var_cut_off=0,
        return_mat=True,
    )
    assert isinstance(profile, go.Figure)
    assert isinstance(heatmap, go.Figure)
    assert isinstance(matrix, pd.DataFrame)
    assert matrix.shape[0] == 2


def test_trajectory_anndata_roundtrip(trajectory_adata, tmp_path):
    add_trajectory(
        trajectory_adata,
        trajectory=["C1", "C2"],
        group_by="group",
        embedding="X_umap",
        force=True,
        verbose=False,
    )
    output = tmp_path / "trajectory.h5ad"
    trajectory_adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)

    assert "Trajectory" in reloaded.obs
    assert "Trajectory_trajectory_curve" in reloaded.uns
    reloaded_trajectory = get_trajectory(
        reloaded,
        use_matrix="PeakMatrix",
        features=["p0"],
        log2_norm=False,
        smooth_window=1,
        verbose=False,
    )
    assert reloaded_trajectory.data.shape == (1, 12)
