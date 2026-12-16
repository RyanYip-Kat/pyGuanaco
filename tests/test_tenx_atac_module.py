import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.io.tenx_atac import (
    process_10x_atac,
    read_10x_atac,
    validate_atac_adata,
)


def _write_h5(
    path: Path,
    counts: np.ndarray,
    barcodes: list[str],
    peak_ids: list[str],
) -> None:
    feature_by_cell = sparse.csc_matrix(counts.T)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("matrix")
        group.create_dataset("barcodes", data=np.asarray(barcodes, dtype="S"))
        group.create_dataset("data", data=feature_by_cell.data.astype(np.int32))
        group.create_dataset(
            "indices", data=feature_by_cell.indices.astype(np.int64)
        )
        group.create_dataset(
            "indptr", data=feature_by_cell.indptr.astype(np.int64)
        )
        group.create_dataset("shape", data=np.asarray(feature_by_cell.shape))
        features = group.create_group("features")
        features.create_dataset("id", data=np.asarray(peak_ids, dtype="S"))
        features.create_dataset("name", data=np.asarray(peak_ids, dtype="S"))
        features.create_dataset(
            "feature_type", data=np.asarray(["Peaks"] * len(peak_ids), dtype="S")
        )
        features.create_dataset(
            "genome", data=np.asarray(["GRCh38"] * len(peak_ids), dtype="S")
        )


@pytest.fixture
def outs_fixture(tmp_path):
    outs = tmp_path / "sample" / "outs"
    outs.mkdir(parents=True)
    barcodes = ["AA-1", "CC-1", "GG-1"]
    peaks = ["chr1:10-30", "chr1:50-70"]
    counts = np.array([[1, 0], [0, 2], [3, 1]], dtype=np.int32)
    _write_h5(outs / "filtered_peak_bc_matrix.h5", counts, barcodes, peaks)
    (outs / "peaks.bed").write_text(
        "chr1\t10\t30\nchr1\t50\t70\n", encoding="utf-8"
    )
    pd.DataFrame(
        {
            "barcode": barcodes,
            "passed_filters": [10, 20, 30],
            "TSS_fragments": [2, 4, 6],
        }
    ).to_csv(outs / "singlecell.csv", index=False)
    (outs / "summary.json").write_text(
        json.dumps({"reference_assembly": "GRCh38"}), encoding="utf-8"
    )
    (outs / "fragments.tsv.gz").write_bytes(b"")
    return outs


def test_read_10x_atac_returns_anndata(outs_fixture):
    adata = read_10x_atac(outs_fixture)

    assert isinstance(adata, ad.AnnData)
    assert adata.shape == (3, 2)
    assert sparse.issparse(adata.X)
    assert np.array_equal(adata.X.toarray(), [[1, 0], [0, 2], [3, 1]])
    assert adata.var[["chrom", "start", "end"]].to_dict("list") == {
        "chrom": ["chr1", "chr1"],
        "start": [10, 50],
        "end": [30, 70],
    }
    assert adata.obs["n_counts"].tolist() == [1, 2, 4]
    assert adata.obs["n_fragments"].tolist() == [10, 20, 30]
    assert adata.uns["fragments_path"] == str(outs_fixture / "fragments.tsv.gz")
    assert adata.uns["source"]["converter"].endswith("tenx_atac")


def test_process_10x_atac_writes_h5ad_and_validates(outs_fixture, tmp_path):
    output = tmp_path / "processed" / "atac.h5ad"

    returned = process_10x_atac(outs_fixture, output, verbose=False)

    assert output.exists()
    validate_atac_adata(returned)
    reloaded = ad.read_h5ad(output)
    assert reloaded.shape == returned.shape
    assert reloaded.uns["sample"] == "sample"


def test_validate_atac_adata_rejects_missing_peak_coordinates():
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 2), dtype=np.int32)),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(index=["p1", "p2"]),
    )

    with pytest.raises(ValueError, match="chrom"):
        validate_atac_adata(adata)
