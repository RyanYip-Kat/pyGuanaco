import numpy as np
import pandas as pd
import pytest

from pyguanaco.data import CellSelection, SingleCellView
from pyguanaco.plots.violin import plot_violin


def _values_for_trace(trace) -> np.ndarray:
    values = np.asarray(trace.y, dtype=float)
    if values.ndim > 1:
        values = np.ravel(values)
    return values


def test_violin_filters_with_selection(adata):
    selection = CellSelection(["c0", "c2"])
    fig = plot_violin(SingleCellView(adata), "G1", "group", selection=selection)

    assert [trace.name for trace in fig.data] == ["A", "B"]
    assert sum(_values_for_trace(trace).size for trace in fig.data) == 2


def test_violin_respects_group_order(adata):
    fig = plot_violin(
        SingleCellView(adata),
        "G2",
        "group",
        group_order=["C", "A", "B"],
    )
    assert [trace.name for trace in fig.data] == ["C", "A", "B"]
    assert list(fig.layout.xaxis.categoryarray) == ["C", "A", "B"]
    assert len({trace.line.color for trace in fig.data}) == 3


def test_violin_mode1_adds_two_group_bracket(adata):
    fig = plot_violin(
        SingleCellView(adata),
        "G1",
        "group",
        group_order=["A", "B"],
        stats_mode="mode1",
    )

    assert len(fig.layout.shapes) == 3
    assert any("p" in (annotation.text or "") for annotation in fig.layout.annotations)


def test_violin_mode1_multi_group_draws_all_pairwise_brackets(adata):
    fig = plot_violin(
        SingleCellView(adata),
        "G1",
        "group",
        stats_mode="mode1",
    )

    assert len(fig.layout.shapes) == 9
    p_annotations = [
        annotation.text
        for annotation in fig.layout.annotations
        if annotation.text and annotation.text.startswith("p")
    ]
    assert len(p_annotations) == 3


def test_violin_mode2_creates_facet_subplots_with_stats(adata):
    adata.obs["facet"] = pd.Categorical(["F1", "F2", "F1", "F2", "F1", "F2"])
    fig = plot_violin(
        SingleCellView(adata),
        "G1",
        "group",
        facet_by="facet",
        group_order=["A", "B"],
        stats_mode="mode2",
    )

    assert fig.layout.xaxis2 is not None
    assert len(fig.layout.shapes) >= 6
    assert any("p" in (annotation.text or "") for annotation in fig.layout.annotations)


def test_violin_mode3_annotates_formula_and_coefficients(adata):
    fig = plot_violin(
        SingleCellView(adata),
        "G1",
        "group",
        stats_mode="mode3",
    )

    assert not fig.layout.shapes
    formula_annotations = [
        annotation.text
        for annotation in fig.layout.annotations
        if annotation.text and "expression ~" in annotation.text
    ]
    assert len(formula_annotations) == 1
    assert "p" in formula_annotations[0]


def test_violin_mode4_uses_random_effect_only_once():
    import anndata as ad
    from scipy import sparse

    rng = np.random.default_rng(10)
    group = np.repeat(["A", "B"], 9)
    batch = np.tile(np.repeat(["b1", "b2", "b3"], 3), 2)
    values = (
        pd.Series(group).map({"A": 0.0, "B": 2.5}).to_numpy()
        + pd.Series(batch).map({"b1": -0.5, "b2": 0.0, "b3": 0.5}).to_numpy()
        + rng.normal(scale=0.2, size=18)
    )
    obs = pd.DataFrame(
        {"group": pd.Categorical(group), "batch": pd.Categorical(batch)},
        index=[f"cell_{i}" for i in range(18)],
    )
    data = ad.AnnData(
        X=sparse.csr_matrix(values.reshape(-1, 1)),
        obs=obs,
        var=pd.DataFrame(index=["G1"]),
    )
    data.obsm["X_umap"] = rng.normal(size=(18, 2))

    fig = plot_violin(
        SingleCellView(data),
        "G1",
        "group",
        stats_mode="mode4",
        random_effect="batch",
    )
    annotation = next(
        item.text
        for item in fig.layout.annotations
        if item.text and "expression ~" in item.text
    )
    assert annotation.count("batch") == 1
    assert "(1|batch)" in annotation


def test_violin_validates_stats_modes_and_facet_requirement(adata):
    view = SingleCellView(adata)
    with pytest.raises(ValueError, match="stats_mode"):
        plot_violin(view, "G1", "group", stats_mode="mode9")
    with pytest.raises(ValueError, match="facet_by"):
        plot_violin(view, "G1", "group", stats_mode="mode2")


def test_violin_rejects_missing_group_column_and_empty_selection(adata):
    view = SingleCellView(adata)
    with pytest.raises(KeyError, match="missing"):
        plot_violin(view, "G1", "missing")
    with pytest.raises(ValueError, match="No cells"):
        plot_violin(
            view,
            "G1",
            "group",
            selection=CellSelection([]),
        )
