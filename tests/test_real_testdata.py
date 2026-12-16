from pathlib import Path

import anndata as ad
import numpy as np

import pyguanaco
from pyguanaco import (
    CellSelection,
    SingleCellView,
    plot_dot,
    plot_embedding,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / "testdata" / "pbmc3k_refdata.h5ad"


def test_public_api_exports_core_primitives():
    expected = {
        "CellSelection",
        "SingleCellView",
        "StatResult",
        "build_report",
        "export_stats",
        "format_p_value",
        "get_cmap",
        "list_colormaps",
        "pairwise_tests",
        "plot_dot",
        "plot_embedding",
        "plot_matrix",
        "plot_track",
        "plot_violin",
        "run_test",
        "save",
        "stack",
        "to_plotly_colorscale",
        "write_report",
    }
    assert expected.issubset(set(pyguanaco.__all__))


def test_real_pbmc_dataset_end_to_end():
    adata = ad.read_h5ad(REAL_DATA, backed="r")
    view = SingleCellView(adata)

    dot = plot_dot(view, ["CD3D", "MS4A1", "NKG7", "LYZ"], "agg")
    assert len(dot.data) == 1
    assert np.asarray(dot.data[0].customdata).shape == (9 * 4, 3)
    assert np.isfinite(dot.data[0].marker.size).all()

    selection = CellSelection(["L1_AAACCCAGTGGAACAC"])
    embedding = plot_embedding(view, "CD3D", selection=selection)
    assert len(embedding.data) == 2
    assert list(embedding.data[1].customdata[:, 0]) == ["L1_AAACCCAGTGGAACAC"]
    assert view.has_genome_track() is False
