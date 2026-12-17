import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from pyguanaco.plots.track import plot_browser_track


@pytest.fixture
def browser_adata(tmp_path):
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(["A", "A", "A", "B", "B", "B"]),
            "sample": ["s1"] * 6,
            "TSS_fragments": [50, 50, 50, 100, 100, 100],
        },
        index=[f"c{index}" for index in range(6)],
    )
    peaks = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "start": [400, 850, 900, 10],
            "end": [480, 930, 1000, 90],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.arange(24, dtype=float).reshape(6, 4)),
        obs=obs,
        var=peaks,
    )
    gene_scores = np.array(
        [
            [1, 10],
            [3, 20],
            [2, 30],
            [10, 2],
            [20, 1],
            [30, 3],
        ],
        dtype=float,
    )
    adata.obsm["GeneScoreMatrix"] = sparse.csr_matrix(gene_scores)
    adata.uns["GeneScoreMatrix_names"] = np.asarray(["GENE1", "GENE2"])
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "g1",
                "gene_name": "GENE1",
                "chrom": "chr1",
                "start": 500,
                "end": 800,
                "tss": 500,
                "strand": "+",
                "feature": "gene",
            },
            {
                "gene_id": "g1",
                "gene_name": "GENE1",
                "chrom": "chr1",
                "start": 520,
                "end": 600,
                "tss": 500,
                "strand": "+",
                "feature": "exon",
            },
            {
                "gene_id": "g1",
                "gene_name": "GENE1",
                "chrom": "chr1",
                "start": 700,
                "end": 780,
                "tss": 500,
                "strand": "+",
                "feature": "exon",
            },
            {
                "gene_id": "g2",
                "gene_name": "GENE2",
                "chrom": "chr1",
                "start": 1200,
                "end": 1500,
                "tss": 1499,
                "strand": "-",
                "feature": "gene",
            },
            {
                "gene_id": "g2",
                "gene_name": "GENE2",
                "chrom": "chr1",
                "start": 1210,
                "end": 1300,
                "tss": 1499,
                "strand": "-",
                "feature": "exon",
            },
        ]
    )
    adata.uns["genome"] = {"genome": "toy", "chrom_sizes": {"chr1": 2000, "chr2": 500}}
    adata.uns["co_accessibility"] = pd.DataFrame(
        [
            {
                "seqnames": "chr1",
                "start1": 420,
                "end1": 440,
                "start2": 720,
                "end2": 740,
                "correlation": 0.8,
            },
            {
                "seqnames": "chr1",
                "start1": 420,
                "end1": 440,
                "start2": 1100,
                "end2": 1120,
                "correlation": 0.7,
            },
        ]
    ).to_dict(orient="list")

    fragments = tmp_path / "fragments.tsv.gz"
    fragment_rows = [
        ("chr1", 420, 460, "c0"),
        ("chr1", 620, 650, "c0"),
        ("chr1", 430, 470, "c1"),
        ("chr1", 630, 660, "c1"),
        ("chr1", 520, 550, "c2"),
        ("chr1", 430, 470, "c3"),
        ("chr1", 730, 760, "c3"),
        ("chr1", 540, 570, "c4"),
        ("chr1", 620, 650, "c4"),
        ("chr1", 740, 770, "c5"),
        ("chr1", 950, 980, "c0"),
    ]
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for chrom, start, end, barcode in fragment_rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{barcode}\t1\n")
    adata.uns["fragments_path"] = str(fragments)
    return adata


def test_browser_bulk_track_bins_fragments_by_group_and_normalizes(browser_adata):
    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("bulkTrack",),
        sizes=(1,),
        tile_size=100,
        min_cells=1,
        max_cells=10,
        norm_method="ReadsInTSS",
        ylim=(0.0, 1.0),
        pal=["#AA0000", "#0000AA"],
    )

    assert [trace.name for trace in figure.data] == ["A", "B"]
    for trace in figure.data:
        assert trace.type == "scatter"
        assert trace.fill == "tozeroy"
        assert list(trace.x) == [450.0, 550.0, 650.0, 750.0]
    assert np.allclose(
        figure.data[0].y,
        10000.0 * np.array([2, 1, 2, 0]) / 150.0,
    )
    assert np.allclose(
        figure.data[1].y,
        10000.0 * np.array([1, 1, 1, 2]) / 300.0,
    )


def test_browser_bulk_track_respects_use_groups_and_max_cells(browser_adata):
    ordered = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        use_groups=["B", "A"],
        plot_summary=("bulkTrack",),
        sizes=(1,),
        tile_size=100,
        min_cells=1,
        max_cells=1,
        norm_method="none",
        ylim=(0.0, 1.0),
    )

    assert [trace.name for trace in ordered.data] == ["B", "A"]
    assert all(float(np.max(trace.y)) <= 1.0 for trace in ordered.data)

    with pytest.raises(ValueError, match="min_cells"):
        plot_browser_track(
            browser_adata,
            region=("chr1", 400, 800),
            group_by="group",
            plot_summary=("bulkTrack",),
            sizes=(1,),
            min_cells=4,
        )


def test_browser_sc_track_returns_grouped_binary_tile_heatmaps(browser_adata):
    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("scTrack",),
        sizes=(4,),
        tile_size=100,
        min_cells=1,
        sc_cells_max=2,
        sc_tile_size=0.25,
    )

    assert len(figure.data) == 2
    assert all(trace.type == "heatmap" for trace in figure.data)
    for trace in figure.data:
        assert list(trace.x) == [450.0, 550.0, 650.0, 750.0]
        assert np.asarray(trace.z).shape == (2, 4)
        assert set(np.unique(np.asarray(trace.z))).issubset({0.0, 1.0})


def test_browser_feature_track_draws_multiple_groups_and_highlights(browser_adata):
    features = {
        "Peaks": pd.DataFrame(
            [
                {"chrom": "chr1", "start": 400, "end": 480},
                {"chrom": "chr1", "start": 850, "end": 930},
            ]
        ),
        "Enhancers": pd.DataFrame(
            [
                {"chrom": "chr1", "start": 550, "end": 620},
                {"chrom": "chr1", "start": 650, "end": 700},
            ]
        ),
    }
    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("featureTrack",),
        sizes=(2,),
        min_cells=1,
        features=features,
        highlight=[("chr1", 510, 530)],
        highlight_fill="#123456",
    )

    assert [trace.name for trace in figure.data] == ["Peaks", "Enhancers"]
    assert all(trace.type == "scatter" for trace in figure.data)
    assert 850.0 not in [float(value) for value in figure.data[0].x if value is not None]
    highlight_shapes = [
        shape
        for shape in figure.layout.shapes
        if shape.type == "rect" and shape.x0 == 510 and shape.x1 == 530
    ]
    assert len(highlight_shapes) == 1
    assert str(highlight_shapes[0].fillcolor).lower() == "#123456"
    assert highlight_shapes[0].opacity == pytest.approx(0.2)


def test_browser_loop_track_draws_arcs_from_co_accessibility(browser_adata):
    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("loopTrack",),
        sizes=(2,),
        min_cells=1,
    )

    loops = [
        trace
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "lines"
    ]
    assert len(loops) == 1
    assert min(loops[0].x) == pytest.approx(430.0)
    assert max(loops[0].x) == pytest.approx(730.0)
    assert max(loops[0].y) <= 0.0
    assert "0.8" in loops[0].hovertemplate or "0.8" in loops[0].hovertext


def test_browser_default_loop_track_uses_filtered_co_accessibility(browser_adata):
    browser_adata.uns["co_accessibility"] = pd.DataFrame(
        [
            {
                "seqnames": "chr1",
                "start1": 420,
                "end1": 440,
                "start2": 720,
                "end2": 740,
                "correlation": 0.8,
            },
            {
                "seqnames": "chr1",
                "start1": 430,
                "end1": 450,
                "start2": 620,
                "end2": 640,
                "correlation": 0.4,
            },
        ]
    ).to_dict(orient="list")

    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("loopTrack",),
        sizes=(2,),
        min_cells=1,
    )

    loops = [
        trace
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "lines"
    ]
    assert len(loops) == 1
    assert min(loops[0].x) == pytest.approx(430.0)
    assert max(loops[0].x) == pytest.approx(730.0)


def test_browser_loop_track_can_draw_peak2gene_links(browser_adata):
    browser_adata.uns["peak2gene_links"] = pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "peakName": "chr1:420-440",
                "geneName": "GENE1",
                "peak_start": 420,
                "peak_end": 440,
                "gene_tss": 720,
                "distance": 290,
                "correlation": 0.8,
                "FDR": 1e-5,
                "VarQATAC": 0.9,
                "VarQRNA": 0.8,
            }
        ]
    ).to_dict(orient="list")

    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("loopTrack",),
        loops="peak2gene",
        sizes=(2,),
        min_cells=1,
    )

    loops = [
        trace
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "lines"
    ]
    assert len(loops) == 1
    assert loops[0].name == "Peak2GeneLinks"
    assert min(loops[0].x) == pytest.approx(430.0)
    assert max(loops[0].x) == pytest.approx(720.0)
    assert "GENE1" in loops[0].hovertemplate


def test_browser_loop_track_can_draw_both_link_types(browser_adata):
    browser_adata.uns["peak2gene_links"] = pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "peakName": "chr1:420-440",
                "geneName": "GENE1",
                "peak_start": 420,
                "peak_end": 440,
                "gene_tss": 720,
                "distance": 290,
                "correlation": 0.8,
                "FDR": 1e-5,
                "VarQATAC": 0.9,
                "VarQRNA": 0.8,
            }
        ]
    ).to_dict(orient="list")

    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 800),
        group_by="group",
        plot_summary=("loopTrack",),
        loops="both",
        sizes=(2,),
        min_cells=1,
    )

    loop_names = {
        trace.name
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "lines"
    }
    assert loop_names == {"CoAccessibility", "Peak2GeneLinks"}


def test_browser_gene_track_draws_bodies_exons_and_strand_arrows(browser_adata):
    figure = plot_browser_track(
        browser_adata,
        region=("chr1", 400, 1550),
        group_by="group",
        plot_summary=("geneTrack",),
        sizes=(3,),
        min_cells=1,
    )

    assert figure.layout.yaxis.showticklabels is False
    labels = {annotation.text for annotation in figure.layout.annotations}
    assert {"GENE1", "GENE2"} <= labels
    arrows = [
        trace
        for trace in figure.data
        if trace.type == "scatter" and trace.mode == "markers"
    ]
    assert {trace.marker.symbol for trace in arrows} == {
        "triangle-right",
        "triangle-left",
    }
    assert any(shape.type == "rect" for shape in figure.layout.shapes)


def test_browser_gene_symbol_attaches_feature_matrix_distribution(browser_adata):
    figure = plot_browser_track(
        browser_adata,
        gene_symbol="GENE1",
        use_matrix="GeneScoreMatrix",
        group_by="group",
        plot_summary=("bulkTrack",),
        sizes=(1,),
        upstream=100,
        downstream=200,
        tile_size=100,
        min_cells=1,
        max_cells=10,
        norm_method="nCells",
        ylim=(0.0, 1.0),
        log2_norm=True,
    )

    bulk = [trace for trace in figure.data if trace.type == "scatter"]
    assert list(bulk[0].x) == [450.0, 550.0, 650.0]
    violins = [trace for trace in figure.data if trace.type == "violin"]
    assert [trace.name for trace in violins] == ["A", "B"]
    assert np.allclose(
        violins[0].y,
        np.log2(np.array([1, 3, 2], dtype=float) + 1.0),
    )
    assert np.allclose(
        violins[1].y,
        np.log2(np.array([10, 20, 30], dtype=float) + 1.0),
    )


def test_browser_multiple_gene_symbols_return_figure_dictionary(browser_adata):
    figures = plot_browser_track(
        browser_adata,
        gene_symbol=["GENE1", "GENE2"],
        use_matrix="GeneScoreMatrix",
        group_by="group",
        plot_summary=("geneTrack",),
        sizes=(2,),
        upstream=50,
        downstream=50,
        min_cells=1,
    )

    assert list(figures) == ["GENE1", "GENE2"]
    assert all(hasattr(figure, "data") for figure in figures.values())
    assert "GENE1" in {
        annotation.text for annotation in figures["GENE1"].layout.annotations
    }
    assert "GENE2" in {
        annotation.text for annotation in figures["GENE2"].layout.annotations
    }


def test_browser_track_validates_core_inputs(browser_adata):
    with pytest.raises(ValueError, match="plot_summary"):
        plot_browser_track(
            browser_adata,
            region=("chr1", 400, 800),
            plot_summary=("notATrack",),
        )
    with pytest.raises(ValueError, match="tile_size"):
        plot_browser_track(
            browser_adata,
            region=("chr1", 400, 800),
            plot_summary=("bulkTrack",),
            sizes=(1,),
            tile_size=0,
        )
    with pytest.raises(ValueError, match="use_matrix"):
        plot_browser_track(
            browser_adata,
            region=("chr1", 400, 800),
            use_matrix="GeneScoreMatrix",
        )
