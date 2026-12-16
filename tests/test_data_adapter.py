import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.data import CellSelection, SingleCellView


class FakeMuData:
    """Minimal MuData-like object to test duck-typed adaptation."""

    def __init__(self, rna, atac):
        self.mod = {"rna": rna, "atac": atac}
        self.obs = rna.obs.copy()
        self.obsm = {"X_umap": rna.obsm["X_umap"].copy()}
        self.uns = {"genome": {"genome": "test", "chrom_sizes": {"chr1": 1000}}}
        self.n_obs = rna.n_obs


@pytest.fixture
def mudata_fake(adata):
    atac_x = sparse.csr_matrix(
        np.array(
            [
                [1, 0, 2, 0],
                [0, 1, 0, 2],
                [2, 0, 1, 0],
                [0, 2, 0, 1],
                [1, 1, 0, 0],
                [0, 0, 2, 2],
            ],
            dtype=float,
        )
    )
    atac_var = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "start": [100, 350, 600, 50],
            "end": [250, 500, 750, 200],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    atac = ad.AnnData(X=atac_x, obs=adata.obs.copy(), var=atac_var)
    return FakeMuData(adata, atac)


def test_expression_preserves_requested_gene_order(adata):
    view = SingleCellView(adata)
    result = view.expression(["G2", "G1"])

    assert result.shape == (adata.n_obs, 2)
    assert sparse.issparse(result)
    expected = adata[:, ["G2", "G1"]].X.toarray()
    assert np.allclose(result.toarray(), expected)


def test_expression_allows_repeated_gene_requests(adata):
    view = SingleCellView(adata)
    result = view.expression(["G2", "G2"])
    assert result.shape == (adata.n_obs, 2)
    assert np.allclose(result.toarray()[:, 0], result.toarray()[:, 1])


def test_expression_raises_actionable_error_for_missing_gene(adata):
    view = SingleCellView(adata)
    with pytest.raises(KeyError, match="NOT_A_GENE"):
        view.expression(["G1", "NOT_A_GENE"])


def test_embedding_and_metadata_are_exposed(adata):
    view = SingleCellView(adata)
    assert view.obs.index.tolist() == adata.obs.index.tolist()
    assert view.obs_names.tolist() == adata.obs_names.tolist()
    assert np.array_equal(view.embedding, adata.obsm["X_umap"])
    assert view.var_names.tolist() == ["G1", "G2", "G3"]


def test_invalid_embedding_key_is_rejected(adata):
    view = SingleCellView(adata, embedding_key="X_missing")
    with pytest.raises(KeyError, match="X_missing"):
        _ = view.embedding


def test_backed_expression_returns_only_selected_block(adata, tmp_path):
    path = tmp_path / "backed.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    view = SingleCellView(backed)

    result = view.expression(["G3", "G1"])
    assert result.shape == (adata.n_obs, 2)
    array = result.toarray() if sparse.issparse(result) else np.asarray(result)
    assert np.allclose(array, adata[:, ["G3", "G1"]].X.toarray())


def test_selection_resolves_names_across_reordered_views(adata):
    selection = CellSelection(["c4", "c2"], label="selected")
    reversed_index = adata.obs_names[::-1]
    mask = selection.mask_for(reversed_index)

    assert mask.tolist() == [False, True, False, True, False, False]
    assert selection.label == "selected"


def test_selection_from_mask_tracks_names(adata):
    source_mask = np.array([False, True, False, True, False, False])
    selection = CellSelection.from_mask(source_mask, obs_names=adata.obs_names)

    reordered = adata.obs_names[::-1]
    assert selection.mask_for(reordered).tolist() == [False, False, True, False, True, False]


def test_positional_selection_and_missing_names(adata):
    assert CellSelection([1, 3]).mask_for(adata).tolist() == [
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    with pytest.raises(KeyError, match="missing-cell"):
        CellSelection(["missing-cell"]).mask_for(adata)


def test_selection_rejects_mixed_identifier_types():
    with pytest.raises(TypeError, match="either all strings or all integers"):
        CellSelection(["c1", 2])


def test_mudata_uses_root_obs_and_embedding_and_modality_expression(mudata_fake):
    view = SingleCellView(mudata_fake, modality="rna")

    assert view.obs.index.tolist() == mudata_fake.obs.index.tolist()
    assert np.array_equal(view.embedding, mudata_fake.obsm["X_umap"])
    assert view.var_names.tolist() == ["G1", "G2", "G3"]
    assert view.expression(["G2"]).shape == (6, 1)
    assert view.has_genome_track() is True
    assert view.genome_info()["genome"] == "test"


def test_mudata_peak_matrix_is_peak_by_cell_and_coordinates_align(mudata_fake):
    view = SingleCellView(mudata_fake, modality="rna")
    peaks = view.peak_matrix()

    assert peaks.shape == (4, 6)
    assert np.allclose(peaks.toarray(), mudata_fake.mod["atac"].X.toarray().T)
    coordinates = view.peak_coordinates()
    assert coordinates.index.tolist() == ["p1", "p2", "p3", "p4"]
    assert coordinates.loc["p2"].tolist() == ["chr1", 350, 500]


def test_plain_peak_anndata_is_supported_when_var_has_coordinates():
    x = np.arange(12, dtype=float).reshape(3, 4)
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [0, 100, 200, 300],
            "end": [50, 150, 250, 350],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    data = ad.AnnData(X=x, obs=pd.DataFrame(index=["c1", "c2", "c3"]), var=var)
    data.uns["genome"] = {"genome": "test"}
    view = SingleCellView(data)

    assert view.has_genome_track() is True
    assert view.peak_matrix().shape == (4, 3)
    assert view.peak_coordinates().index.tolist() == ["p1", "p2", "p3", "p4"]


def test_whitespace_delimited_peak_bed_is_supported(tmp_path):
    bed = tmp_path / "peaks.bed"
    bed.write_text("chr1 0 100 p1\nchr1 100 200 p2\n", encoding="utf-8")
    data = ad.AnnData(
        X=np.ones((2, 2)),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(index=["p1", "p2"]),
    )
    data.uns["genome"] = {"genome": "test", "matrix_in_X": True, "peaks_bed": str(bed)}
    view = SingleCellView(data)

    coordinates = view.peak_coordinates()
    assert coordinates.index.tolist() == ["p1", "p2"]
    assert coordinates.loc["p2"].tolist() == ["chr1", 100, 200]
