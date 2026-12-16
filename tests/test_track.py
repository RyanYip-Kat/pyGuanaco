import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.data import CellSelection, SingleCellView
from pyguanaco.plots.track import (
    IgvComponentWrapper,
    parse_locus,
    plot_track,
)


class FakeMuData:
    def __init__(self, rna, atac):
        self.mod = {"rna": rna, "atac": atac}
        self.obs = rna.obs.copy()
        self.obsm = {"X_umap": rna.obsm["X_umap"].copy()}
        self.uns = {
            "genome": {
                "genome": "toy",
                "chrom_sizes": {"chr1": 1500, "chr2": 500},
                "genes": pd.DataFrame(
                    [
                        {
                            "chrom": "chr1",
                            "start": 150,
                            "end": 700,
                            "name": "GENE1",
                            "strand": "+",
                            "feature": "gene",
                        },
                        {
                            "chrom": "chr1",
                            "start": 180,
                            "end": 260,
                            "name": "GENE1",
                            "strand": "+",
                            "feature": "exon",
                        },
                        {
                            "chrom": "chr1",
                            "start": 430,
                            "end": 540,
                            "name": "GENE1",
                            "strand": "+",
                            "feature": "exon",
                        },
                        {
                            "chrom": "chr1",
                            "start": 900,
                            "end": 1100,
                            "name": "GENE2",
                            "strand": "-",
                            "feature": "gene",
                        },
                    ]
                ),
                "motifs": pd.DataFrame(
                    [{"chrom": "chr1", "start": 180, "end": 190, "name": "MOTIF1"}]
                ),
            }
        }
        self.n_obs = rna.n_obs


@pytest.fixture
def track_view():
    obs = pd.DataFrame(
        {"group": pd.Categorical(["A", "A", "B", "B", "C", "C"])},
        index=[f"c{i}" for i in range(6)],
    )
    rna = ad.AnnData(
        X=sparse.csr_matrix(np.arange(18, dtype=float).reshape(6, 3)),
        obs=obs,
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
    )
    rna.obsm["X_umap"] = np.arange(12, dtype=np.float32).reshape(6, 2)

    peak_x = sparse.csr_matrix(
        np.array(
            [
                [1, 2, 5, 0],
                [2, 4, 6, 0],
                [10, 8, 1, 3],
                [11, 10, 2, 3],
                [5, 6, 5, 5],
                [6, 8, 6, 5],
            ],
            dtype=float,
        )
    )
    peak_var = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "start": [100, 400, 800, 50],
            "end": [250, 550, 900, 200],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    atac = ad.AnnData(X=peak_x, obs=obs.copy(), var=peak_var)
    return SingleCellView(FakeMuData(rna, atac), modality="rna")


def test_parse_locus_accepts_strings_commas_and_tuples():
    assert parse_locus("chr1:100-700") == ("chr1", 100, 700)
    assert parse_locus("chr1:1,000-2,000") == ("chr1", 1000, 2000)
    assert parse_locus(("chr2", 10, 50)) == ("chr2", 10, 50)


@pytest.mark.parametrize("locus", ["chr1", "chr1:700-100", ("chr1", -1, 10)])
def test_parse_locus_rejects_invalid_values(locus):
    with pytest.raises(ValueError, match="locus"):
        parse_locus(locus)


def test_static_track_builds_overlapping_peak_heatmap(track_view):
    fig = plot_track(track_view, ("chr1", 100, 700), groupby="group")
    heatmap = fig.data[0]

    assert heatmap.type == "heatmap"
    assert list(heatmap.y) == ["A", "B", "C"]
    assert np.asarray(heatmap.z).shape == (3, 2)
    assert list(heatmap.x) == [175.0, 475.0]
    assert "chr1" in heatmap.hovertemplate


def test_static_track_adds_gene_and_motif_context(track_view):
    fig = plot_track(track_view, "chr1:100-1000", groupby="group")

    assert any(trace.type == "scatter" for trace in fig.data)
    assert fig.layout.shapes
    assert list(fig.layout.yaxis3.ticktext) == ["GENE1", "GENE2"]


def test_static_track_parses_gtf_gene_annotation(tmp_path, track_view):
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\ttest\tgene\t201\t700\t.\t+\t.\tgene_id "g1"; gene_name "GENE1";\n'
        'chr1\ttest\texon\t201\t260\t.\t+\t.\tgene_id "g1"; gene_name "GENE1";\n',
        encoding="utf-8",
    )
    genome = track_view.data.uns["genome"]
    genome.pop("genes", None)
    genome.pop("motifs", None)
    genome["gtf"] = str(gtf)

    fig = plot_track(track_view, "chr1:100-1000", groupby="group")
    assert list(fig.layout.yaxis2.ticktext) == ["GENE1"]
    assert fig.layout.shapes


def test_static_track_without_groupby_uses_all_cells(track_view):
    fig = plot_track(track_view, "chr1:100-700")
    assert list(fig.data[0].y) == ["All cells"]
    assert np.asarray(fig.data[0].z).shape == (1, 2)


def test_static_track_single_heatmap_without_annotations(track_view):
    track_view.data.uns["genome"].pop("genes", None)
    track_view.data.uns["genome"].pop("motifs", None)

    fig = plot_track(track_view, "chr1:100-700", groupby="group")

    assert len(fig.data) == 1
    assert fig.data[0].type == "heatmap"


def test_static_track_supports_selection_and_group_subset(track_view):
    fig = plot_track(
        track_view,
        "chr1:100-700",
        groupby="group",
        group_order=["C", "A"],
        selection=CellSelection(["c0", "c2", "c4"]),
    )
    assert list(fig.data[0].y) == ["C", "A"]
    assert np.asarray(fig.data[0].z).shape == (2, 2)


def test_static_track_rejects_empty_overlap_and_invalid_mode(track_view):
    with pytest.raises(ValueError, match="overlap"):
        plot_track(track_view, "chr1:1200-1400", groupby="group")
    with pytest.raises(ValueError, match="mode"):
        plot_track(track_view, "chr1:100-700", mode="video")


def test_interactive_track_requires_optional_dependency(track_view, monkeypatch):
    monkeypatch.setitem(sys.modules, "dash_bio", None)
    with pytest.raises(ImportError, match=r"pyguanaco\[interactive\]"):
        plot_track(track_view, "chr1:100-700", mode="interactive")


def test_interactive_track_wraps_igv_without_creating_app(track_view, monkeypatch):
    class FakeIgv:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("dash_bio")
    module.Igv = FakeIgv
    monkeypatch.setitem(sys.modules, "dash_bio", module)
    tracks = [{"name": "custom", "type": "bigwig"}]

    wrapper = plot_track(
        track_view,
        "chr1:100-700",
        mode="interactive",
        tracks=tracks,
    )

    assert isinstance(wrapper, IgvComponentWrapper)
    assert isinstance(wrapper.component, FakeIgv)
    assert wrapper.component.kwargs["genome"] == "toy"
    assert wrapper.component.kwargs["locus"] == "chr1:100-700"
    assert wrapper.component.kwargs["tracks"] == tracks
