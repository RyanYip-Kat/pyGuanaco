import gzip
import shutil
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse

PLANTED_GENE_SETS = {
    "PATH_A": ["G1", "G2", "G3"],
    "PATH_B": ["G4", "G5", "G6"],
    "PATH_C": ["G7", "G8"],
}


def _write_fragments(path: Path, rows) -> None:
    rows = sorted(rows, key=lambda row: (row[0], row[1], row[2], row[3]))
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for chrom, start, end, barcode, count in rows:
            handle.write(
                f"{chrom}\t{start}\t{end}\t{barcode}\t{count}\n"
            )


@pytest.fixture
def peak2go_adata(tmp_path: Path):
    genes = pd.DataFrame(
        [
            {
                "gene_id": f"ENSG{index + 1}",
                "gene_name": f"G{index + 1}",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 1000 + index * 2000,
                "end": 1800 + index * 2000,
                "strand": "-" if index == 2 else "+",
                "tss": 1000 + index * 2000,
            }
            for index in range(8)
        ]
    )
    peak_starts = [950, 2950, 4950, 7950, 9950, 11950, 13950, 15950, 19000, 21000]
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * len(peak_starts),
            "start": peak_starts,
            "end": [start + 100 for start in peak_starts],
        },
        index=[f"p{index + 1}" for index in range(len(peak_starts))],
    )
    matrix = np.zeros((12, len(peak_starts)), dtype=np.float32)
    matrix[:6, 0:3] = [8.0, 6.0, 4.0]
    matrix[6:, 0:3] = [1.0, 1.0, 0.0]
    matrix[:6, 3:8] = 1.0
    matrix[6:, 3:8] = 1.0
    matrix[:, 8:10] = 1.0
    adata = ad.AnnData(
        X=sparse.csr_matrix(matrix),
        obs=pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["High"] * 6 + ["Low"] * 6,
                    categories=["High", "Low"],
                ),
                "sample": ["S1"] * 12,
            },
            index=[f"cell_{index}" for index in range(12)],
        ),
        var=var,
    )
    adata.uns["gene_annotation"] = genes

    fragment_rows = []
    for cell_index in range(12):
        barcode = f"cell_{cell_index}"
        for peak_start in peak_starts[:3]:
            for offset in (15, 35, 65, 85):
                fragment_rows.append(
                    (
                        "chr1",
                        peak_start + offset,
                        peak_start + offset + 40,
                        barcode,
                        1,
                    )
                )
        fragment_rows.append(
            ("chr1", peak_starts[0] - 140, peak_starts[0] - 100, barcode, 1)
        )
        fragment_rows.append(
            ("chr1", peak_starts[0] + 160, peak_starts[0] + 190, barcode, 1)
        )
    fragments = tmp_path / "fragments.tsv.gz"
    _write_fragments(fragments, fragment_rows)
    adata.uns["fragments_path"] = str(fragments)

    from pyguanaco.footprinting import PWMatrix, add_motif_annotations

    motif_matrix = np.full((4, 6), 0.01, dtype=float)
    motif = [0, 1, 2, 3, 0, 1]
    for position, base in enumerate(motif):
        motif_matrix[base, position] = 0.94
    motif_matrix /= motif_matrix.sum(axis=0, keepdims=True)
    pwm = PWMatrix(
        pwm_id="FOO_M1",
        name="FOO",
        tf_name="FOO",
        matrix=motif_matrix,
    )
    sequences = []
    for index in range(len(peak_starts)):
        if index < 3:
            sequences.append("TTTTTACGTACTTTTTTTTTT")
        else:
            sequences.append("TTTTTTTTTTTTTTTTTTTT")
    add_motif_annotations(
        adata,
        motif_pwms=[pwm],
        peak_sequences=sequences,
        cut_off=0.01,
        force=True,
        verbose=False,
    )
    return adata


def _run_kwargs():
    return {
        "gene_sets": PLANTED_GENE_SETS,
        "min_set_size": 2,
        "max_set_size": 20,
        "max_dist": 1_500,
        "distance_decay": 1_000.0,
        "metabolic_distance_decay": 1_000.0,
        "promoter_upstream": 150,
        "promoter_downstream": 150,
        "fragment_background_gap": 50,
        "n_permutations": 32,
        "seed": 7,
    }


def test_builtin_msigmetabolismdb_loads_without_external_source():
    from pyguanaco.enrich import load_msigmetabolismdb

    collection = load_msigmetabolismdb(
        species="human",
        categories=("KEGG",),
        min_size=1,
        max_size=100_000,
    )

    assert len(collection) == 844
    assert collection.species == "human"
    assert collection.categories == ("KEGG",)
    assert collection.terms["term_id"].is_unique
    assert set(collection.terms["collection"]) == {"KEGG"}
    assert int(collection.terms["term_id"].duplicated().sum()) == 0
    assert len(collection.genes) == 6_031
    assert "ABC transporters" in set(collection.terms["term_name"])


def test_weighted_ks_es_matches_sparse_hand_calculation():
    from pyguanaco.enrich.stats import weighted_ks_es

    scores = np.asarray([4.0, 3.0, 2.0, 1.0, 0.0])

    es, leading = weighted_ks_es(scores, np.asarray([0, 1]))
    assert es == pytest.approx(1.0)
    assert leading.tolist() == [0, 1]

    es, leading = weighted_ks_es(scores, np.asarray([2, 3]))
    assert es == pytest.approx(1.0 / 3.0)
    assert leading.tolist() == [2, 3]


def test_builtin_msigmetabolismdb_detects_species_and_missing_category():
    from pyguanaco.enrich import load_msigmetabolismdb

    mouse_adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 2))),
        uns={"genome": {"genome": "mm10"}},
    )
    collection = load_msigmetabolismdb(
        adata=mouse_adata,
        categories=("BP",),
        min_size=1,
        max_size=100_000,
    )

    assert collection.species == "mouse"
    assert len(collection) == 2_087
    with pytest.raises(ValueError, match="KEGG"):
        load_msigmetabolismdb(
            species="mouse",
            categories=("KEGG",),
        )


def test_builtin_database_keeps_cross_category_duplicate_names_distinct():
    from pyguanaco.enrich import load_msigmetabolismdb

    database = load_msigmetabolismdb(
        species="human",
        categories=("BP", "CC", "MF", "KEGG", "REACTOME"),
        min_size=1,
        max_size=100_000,
    )

    assert len(database) == 5_402
    assert database.terms["term_id"].is_unique
    assert int(database.terms["term_name"].duplicated().sum()) > 0
    assert all(
        term_id.startswith(f"{category}:")
        for term_id, category in zip(
            database.terms["term_id"],
            database.terms["collection"],
            strict=False,
        )
    )


def test_run_peak2go_bag_default_returns_enrichment_and_stores_results(
    peak2go_adata,
):
    from pyguanaco.enrich import (
        get_peak2go_results,
        run_peak2go_enrichment,
    )

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        return_network=True,
        compute_cell_activity=True,
        **_run_kwargs(),
    )

    assert result["method"] == "BAG-Peak2GO"
    enrichment = result["enrichment"]
    assert {
        "group",
        "module",
        "term_id",
        "term_name",
        "overlap",
        "ES",
        "NES",
        "pvalue",
        "padj",
        "leading_edge_genes",
    } <= set(enrichment.columns)
    top = enrichment.sort_values("padj").iloc[0]
    assert top["term_name"] == "PATH_A"
    assert top["NES"] > 0
    assert top["ES"] > 0
    assert {"G1", "G2", "G3"} & set(
        str(top["leading_edge_genes"]).split(";")
    )

    gene_scores = result["gene_scores"]
    assert set(gene_scores.index) >= {"G1", "G2", "G3", "G4"}
    assert set(gene_scores["PeakSet"].nlargest(3).index) == {
        "G1",
        "G2",
        "G3",
    }
    network = result["network"]
    assert {"peak", "gene", "weight", "fragment_weight"} <= set(
        network.columns
    )
    assert (~network["fragment_weight"].between(0.25, 1.75)).sum() == 0

    assert "Peak2GO" in peak2go_adata.uns
    assert "Peak2GOPathwayActivity" in peak2go_adata.obsm
    assert peak2go_adata.obsm["Peak2GOPathwayActivity"].shape[0] == 12
    restored = get_peak2go_results(peak2go_adata)
    assert restored["method"] == "BAG-Peak2GO"
    assert isinstance(restored["enrichment"], pd.DataFrame)
    assert restored["enrichment"].shape == enrichment.shape


def test_run_peak2go_accepts_plain_peak_list(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2"],
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert result["method"] == "BAG-Peak2GO"
    assert result["params"]["peak_groups"] == {
        "PeakSet": ["p1", "p2"]
    }
    assert not result["enrichment"].empty


def test_run_peak2go_group_by_selects_top_peaks(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        group_by="group",
        groups=["High"],
        n_top_peaks=3,
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert set(result["params"]["peak_groups"]["High"]) == {
        "p1",
        "p2",
        "p3",
    }
    assert result["enrichment"].iloc[0]["term_name"] == "PATH_A"


def test_run_peak2go_accepts_weighted_peak_sets_per_group(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks={
            "High": {"p1": 3.0, "p2": 2.0},
            "Low": {"p4": 2.0, "p5": 1.0},
        },
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert set(result["enrichment"]["group"]) == {"High", "Low"}
    assert result["params"]["peak_groups"] == {
        "High": ["p1", "p2"],
        "Low": ["p4", "p5"],
    }
    assert set(result["gene_scores"].columns) == {"High", "Low"}


def test_method_module_adds_module_membership_and_enrichment(
    peak2go_adata,
):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        method="module",
        n_modules=2,
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    membership = result["module_membership"]
    assert result["method"] == "Module-Peak2GO"
    assert {"peak", "module"} <= set(membership.columns)
    assert membership["module"].nunique() >= 1
    assert result["enrichment"]["module"].astype(str).str.len().gt(0).all()
    assert "PATH_A" in set(result["enrichment"]["term_name"])


def test_module_method_uses_requested_group_column(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    peak2go_adata.obs["cell_state"] = peak2go_adata.obs["group"].astype(str)
    result = run_peak2go_enrichment(
        peak2go_adata,
        group_by="cell_state",
        groups=["High", "Low"],
        method="module",
        n_top_peaks=3,
        n_modules=2,
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert set(result["enrichment"]["group"]) == {"High", "Low"}
    assert result["module_membership"]["module"].nunique() >= 1


def test_method_tf_uses_existing_motif_annotations(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        method="tf",
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert result["method"] == "TF-mediated"
    assert "Motif_matches" in peak2go_adata.varm
    enrichment = result["enrichment"]
    assert "tf_names" in enrichment.columns
    assert any("FOO" in str(value) for value in enrichment["tf_names"])
    assert "PATH_A" in set(enrichment["term_name"])


def test_method_tf_falls_back_without_motif_hits(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p7", "p8"],
        method="tf",
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert result["method"] == "TF-mediated"
    assert not result["enrichment"].empty
    assert set(result["enrichment"]["tf_names"].fillna("")) == {""}


def test_invalid_peak2go_method_raises(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    with pytest.raises(ValueError, match="method"):
        run_peak2go_enrichment(
            peak2go_adata,
            peaks=["p1"],
            method="unknown",
            **_run_kwargs(),
        )


def test_peak2go_tail_pvalue_resolves_large_term_libraries(peak2go_adata):
    from pyguanaco.enrich import run_peak2go_enrichment

    gene_sets = {"PATH_A": ["G1", "G2", "G3"]}
    gene_sets.update(
        {
            f"NULL_{index}": ["G7", "G8"]
            for index in range(20)
        }
    )
    kwargs = _run_kwargs()
    kwargs.update({"gene_sets": gene_sets, "n_permutations": 4})
    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        compute_cell_activity=False,
        **kwargs,
    )

    top = result["enrichment"].sort_values("padj").iloc[0]
    assert top["term_name"] == "PATH_A"
    assert top["pvalue"] < top["pvalue_empirical"]
    assert top["padj"] < 1.0


def test_peak2go_reuses_indexed_fragment_regions(
    peak2go_adata,
    tmp_path,
    monkeypatch,
):
    if shutil.which("bgzip") is None or shutil.which("tabix") is None:
        pytest.skip("bgzip and tabix are required")

    plain = tmp_path / "indexed.tsv"
    with gzip.open(
        peak2go_adata.uns["fragments_path"],
        "rt",
        encoding="utf-8",
    ) as source, plain.open("w", encoding="utf-8") as destination:
        destination.write(source.read())
    subprocess.run(["bgzip", "-f", str(plain)], check=True)
    fragments = Path(f"{plain}.gz")
    subprocess.run(["tabix", "-p", "bed", str(fragments)], check=True)
    peak2go_adata.uns["fragments_path"] = str(fragments)

    import pyguanaco.footprinting._fragments as fragment_io

    def fail_full_scan(*args, **kwargs):
        raise AssertionError("full fragment scan should not be used")

    monkeypatch.setattr(
        fragment_io,
        "iter_fragment_chunks",
        fail_full_scan,
    )
    from pyguanaco.enrich import run_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        compute_cell_activity=False,
        **_run_kwargs(),
    )

    assert result["params"]["fragment_background"]["indexed"] is True
    assert result["enrichment"].shape[0] >= 1


def test_peak2go_plot_and_public_exports(peak2go_adata):
    import pyguanaco
    import pyguanaco.enrich
    import pyguanaco.plots
    import pyguanaco.plotting
    from pyguanaco.enrich import run_peak2go_enrichment
    from pyguanaco.plots.enrich import plot_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        compute_cell_activity=False,
        **_run_kwargs(),
    )
    figure = plot_peak2go_enrichment(result)

    assert isinstance(figure, go.Figure)
    assert figure.data
    for name in (
        "load_msigmetabolismdb",
        "run_peak2go_enrichment",
        "get_peak2go_results",
    ):
        assert hasattr(pyguanaco.enrich, name)
        assert hasattr(pyguanaco, name)
    for name in (
        "plot_peak2go_enrichment",
        "plot_peak2go_pathway_activity",
    ):
        assert hasattr(pyguanaco.plots, name)
        assert hasattr(pyguanaco.plotting, name)
        assert hasattr(pyguanaco, name)


def test_peak2go_dotplot_uses_bounded_markers_and_no_inline_overlap(
    peak2go_adata,
):
    from pyguanaco.enrich import run_peak2go_enrichment
    from pyguanaco.plots.enrich import plot_peak2go_enrichment

    result = run_peak2go_enrichment(
        peak2go_adata,
        peaks={
            "High": {"p1": 3.0, "p2": 2.0},
            "Low": {"p4": 2.0, "p5": 1.0},
        },
        compute_cell_activity=False,
        **_run_kwargs(),
    )
    enrichment = result["enrichment"].copy()
    enrichment.loc[enrichment.index[0], "overlap"] = 1_000
    enrichment.loc[enrichment.index[1], "overlap"] = 4

    multi = plot_peak2go_enrichment(enrichment)
    multi_trace = multi.data[0]
    sizes = np.asarray(multi_trace.marker.size, dtype=float)
    assert sizes.max() <= 18.0
    assert sizes.min() >= 6.0
    assert multi_trace.mode == "markers"
    assert multi.layout.xaxis.categoryorder == "array"

    single = plot_peak2go_enrichment(
        enrichment.loc[
            enrichment["group"].astype(str) == "High"
        ]
    )
    assert single.data[0].mode == "markers"


def test_peak2go_results_and_activity_roundtrip_h5ad(
    peak2go_adata,
    tmp_path,
):
    from pyguanaco.enrich import (
        get_peak2go_results,
        run_peak2go_enrichment,
    )
    from pyguanaco.plots.enrich import plot_peak2go_pathway_activity

    run_peak2go_enrichment(
        peak2go_adata,
        peaks=["p1", "p2", "p3"],
        compute_cell_activity=True,
        **_run_kwargs(),
    )
    path = tmp_path / "peak2go.h5ad"
    peak2go_adata.write_h5ad(path)
    reloaded = ad.read_h5ad(path)
    restored = get_peak2go_results(reloaded)

    assert restored["method"] == "BAG-Peak2GO"
    assert restored["enrichment"].shape[0] == 3
    assert restored["pathway_activity"].shape[0] == 12
    figure = plot_peak2go_pathway_activity(reloaded, top_n=3)
    assert isinstance(figure, go.Figure)
    assert figure.data
