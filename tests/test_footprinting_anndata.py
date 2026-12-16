
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import pyguanaco
from pyguanaco.footprinting import (
    PWMatrix,
    add_bgd_peaks,
    add_co_accessibility,
    add_deviations_matrix,
    add_motif_annotations,
    add_peak2gene_links,
    attach_gene_annotation,
    attach_motif_positions,
    compute_motif_deviations,
    get_co_accessibility,
    get_matches,
    get_motif_deviations,
    get_peak2gene_links,
    get_peak_annotation,
    get_positions,
    get_var_deviations,
    load_gtf_genes,
    load_motif_database,
    motif_group_enrichment,
    peak_anno_enrichment,
    query_motifs_in_peaks,
)


def _consensus_pwm(pwm_id: str, consensus: str) -> PWMatrix:
    matrix = np.full((4, len(consensus)), 0.01, dtype=float)
    base_index = {"A": 0, "C": 1, "G": 2, "T": 3}
    for position, base in enumerate(consensus):
        matrix[base_index[base], position] = 0.97
    matrix = matrix / matrix.sum(axis=0, keepdims=True)
    return PWMatrix(
        pwm_id=pwm_id,
        name=pwm_id,
        tf_name=pwm_id,
        matrix=matrix,
        bg=np.full(4, 0.25),
    )


@pytest.fixture
def motif_dataset(tmp_path):
    sequence = list("A" * 200)
    sequence[12:18] = list("ACGTTG")   # motif M1 on + strand in peak p1
    sequence[55:61] = list("TTGGCC")   # motif M2 on + strand in peak p2
    sequence[135:141] = list("CAACGT")  # reverse-complement of M1 in peak p4
    sequence_text = "".join(sequence)

    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{sequence_text}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t200\t6\t200\t201\n",
        encoding="utf-8",
    )

    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\ttest\tgene\t11\t40\t.\t+\t.\tgene_id "ENSG0001.1"; gene_name "G1"; gene_type "protein_coding";\n'
        'chr1\ttest\texon\t11\t20\t.\t+\t.\tgene_id "ENSG0001.1"; gene_name "G1"; gene_type "protein_coding";\n'
        'chr1\ttest\tgene\t51\t80\t.\t+\t.\tgene_id "ENSG0002.1"; gene_name "G2"; gene_type "protein_coding";\n'
        'chr1\ttest\tgene\t91\t120\t.\t-\t.\tgene_id "ENSG0003.1"; gene_name "G3"; gene_type "protein_coding";\n'
        'chr1\ttest\tgene\t131\t160\t.\t+\t.\tgene_id "ENSG0004.1"; gene_name "G4"; gene_type "protein_coding";\n',
        encoding="utf-8",
    )

    peak_values = np.array(
        [
            [4, 0, 0.2, 4],
            [4, 0, 0.2, 4],
            [3, 1, 0.2, 3],
            [3, 1, 0.2, 3],
            [1, 3, 0.2, 1],
            [1, 3, 0.2, 1],
            [0, 4, 0.2, 0],
            [0, 4, 0.2, 0],
        ],
        dtype=float,
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(["A"] * 4 + ["B"] * 4, categories=["A", "B"]),
            "micro_group": pd.Categorical(
                ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"],
                categories=["g0", "g1", "g2", "g3"],
            ),
        },
        index=[f"cell_{index}" for index in range(8)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [10, 50, 90, 130],
            "end": [30, 70, 110, 150],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(peak_values),
        obs=obs,
        var=var,
    )
    adata.obsm["X_pca"] = np.array(
        [[0, 0], [0, 0], [1, 0], [1, 0], [2, 0], [2, 0], [3, 0], [3, 0]],
        dtype=np.float32,
    )
    adata.uns["genome"] = {
        "genome": "toy",
        "fasta": str(fasta),
        "gtf": str(gtf),
    }

    gene_values = np.column_stack(
        [
            [4, 4, 3, 3, 1, 1, 0, 0],
            [0, 0, 1, 1, 3, 3, 4, 4],
        ]
    ).astype(float)
    gene_adata = ad.AnnData(
        X=sparse.csr_matrix(gene_values),
        obs=obs.copy(),
        var=pd.DataFrame(index=["G1", "G2"]),
    )
    return adata, gene_adata, fasta, gtf


def _annotate(adata, fasta, backend="auto"):
    pwms = [
        _consensus_pwm("TF_A", "ACGTTG"),
        _consensus_pwm("TF_B", "TTGGCC"),
    ]
    return add_motif_annotations(
        adata,
        motif_pwms=pwms,
        genome_fasta=str(fasta),
        name="Motif",
        cut_off=5e-5,
        force=True,
        verbose=False,
        backend=backend,
    )


def test_footprinting_api_is_exported_from_package():
    expected = {
        "PWMatrix",
        "add_bgd_peaks",
    "add_co_accessibility",
        "add_deviations_matrix",
        "add_motif_annotations",
        "add_peak2gene_links",
    "attach_motif_positions",
    "compute_motif_deviations",
        "attach_gene_annotation",
        "get_motif_deviations",
        "get_peak_annotation",
        "load_gtf_genes",
        "load_motif_database",
        "motif_group_enrichment",
    }
    assert expected.issubset(set(pyguanaco.footprinting.__all__))
    assert hasattr(pyguanaco, "add_motif_annotations")


def test_builtin_motif_databases_load_from_package():
    jaspar = load_motif_database("jaspar", width=7)
    cisbp = load_motif_database("cisbp", species="human", width=7)

    assert len(jaspar) > 100
    assert len(cisbp) > 100
    assert jaspar[0].matrix.shape[0] == 4
    assert jaspar[0].matrix.shape[1] >= 7
    assert np.allclose(jaspar[0].matrix.sum(axis=0), 1.0)


def test_gtf_loader_builds_zero_based_gene_and_tss_table(motif_dataset):
    adata, _, _, gtf = motif_dataset
    genes = load_gtf_genes(gtf)

    assert genes["gene_name"].tolist() == ["G1", "G2", "G3", "G4"]
    first = genes.iloc[0]
    assert first["gene_id"] == "ENSG0001.1"
    assert (first["chrom"], first["start"], first["end"], first["tss"]) == (
        "chr1",
        10,
        40,
        10,
    )
    third = genes.iloc[2]
    assert third["strand"] == "-"
    assert third["tss"] == 119

    attach_gene_annotation(adata, gtf)
    assert adata.uns["genome"]["gtf"] == str(gtf)
    assert len(adata.uns["gene_annotation"]) == 4


def test_motif_annotation_writes_varm_and_roundtrips_h5ad(motif_dataset, tmp_path):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    matches = get_matches(adata, "Motif")
    expected = np.array(
        [
            [1, 0],
            [0, 1],
            [0, 0],
            [1, 0],
        ],
        dtype=int,
    )
    assert sparse.issparse(matches)
    assert matches.shape == (4, 2)
    assert np.array_equal(matches.toarray(), expected)
    assert adata.uns["Motif_motif_names"].tolist() == ["TF_A", "TF_B"]

    annotation = get_peak_annotation(adata, "Motif")
    assert annotation["motif_set"] == "Custom"
    assert annotation["params"]["cut_off"] == 5e-5

    output = tmp_path / "motif.h5ad"
    adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert np.array_equal(get_matches(reloaded, "Motif").toarray(), expected)


def test_duplicate_tf_variants_are_stored_with_unique_names():
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((2, 2))),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(
            {"chrom": ["chr1", "chr1"], "start": [0, 20], "end": [10, 30]},
            index=["p1", "p2"],
        ),
    )
    first = _consensus_pwm("TF_A", "ACGTTG")
    first.id = "variant_1"
    second = _consensus_pwm("TF_A", "TTGGCC")
    second.id = "variant_2"
    add_motif_annotations(
        adata,
        motif_pwms=[first, second],
        peak_sequences=["ACGTTG", "TTGGCC"],
        force=True,
        verbose=False,
    )

    assert adata.uns["Motif_motif_names"].tolist() == ["TF_A_1", "TF_A_2"]
    assert adata.uns["Motif_motif_tf_names"].tolist() == ["TF_A", "TF_A"]
    annotation = get_peak_annotation(adata, "Motif")
    assert annotation["motif_names"] == ["TF_A_1", "TF_A_2"]
    assert annotation["motif_tf_names"] == ["TF_A", "TF_A"]


def test_get_positions_reports_forward_and_reverse_matches(motif_dataset):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    positions = get_positions(
        adata,
        name="Motif",
        motifs=["TF_A"],
        genome_fasta=str(fasta),
    )

    assert positions["TF_A"] == [
        ("chr1", 12, "+"),
        ("chr1", 135, "-"),
    ]


def test_motif_positions_integrate_with_plot_track(motif_dataset):
    adata, _, fasta, gtf = motif_dataset
    _annotate(adata, fasta)
    attach_gene_annotation(adata, gtf)
    attach_motif_positions(
        adata,
        name="Motif",
        motifs=["TF_A"],
        genome_fasta=str(fasta),
    )

    motif_sites = adata.uns["genome"]["motifs"]
    assert motif_sites["start"].tolist() == [12, 135]
    assert motif_sites["strand"].tolist() == ["+", "-"]

    view = pyguanaco.SingleCellView(adata)
    assert isinstance(view.genome_info()["genes"], pd.DataFrame)
    figure = pyguanaco.plot_track(view, "chr1:10-150", groupby="group")
    assert figure.data[0].type == "heatmap"
    assert any(trace.type == "scatter" for trace in figure.data)
    assert figure.layout.shapes
    assert "G1" in list(figure.layout.yaxis3.ticktext)


def test_query_motifs_in_peaks_uses_var_coordinates(motif_dataset):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    result = query_motifs_in_peaks(
        adata,
        peaks=["chr1:10-30", "chr1:50-70"],
        name="Motif",
    )
    assert result == {
        "chr1:10-30": ["TF_A"],
        "chr1:50-70": ["TF_B"],
    }


def test_motif_scan_chunking_preserves_global_peak_indices():
    n_peaks = 4097
    adata = ad.AnnData(
        X=sparse.csr_matrix((1, n_peaks), dtype=np.int32),
        obs=pd.DataFrame(index=["cell"]),
        var=pd.DataFrame(
            {
                "chrom": ["chr1"] * n_peaks,
                "start": np.arange(n_peaks) * 10,
                "end": np.arange(n_peaks) * 10 + 6,
            },
            index=[f"p{i}" for i in range(n_peaks)],
        ),
    )
    sequences = ["AAAAAA"] * (n_peaks - 1) + ["ACGTTG"]
    add_motif_annotations(
        adata,
        motif_pwms=[_consensus_pwm("TF_A", "ACGTTG")],
        peak_sequences=sequences,
        force=True,
        verbose=False,
    )
    matches = get_matches(adata).toarray().ravel()
    assert matches[-1] == 1
    assert matches[:-1].sum() == 0


def test_motif_group_enrichment_ranks_group_specific_motifs(motif_dataset):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    result = motif_group_enrichment(
        adata,
        groupby="group",
        peak_annotation="Motif",
        fdr_cutoff=0.05,
        mean_diff=1.0,
        top_n=2,
    )

    group_a_top = result.loc[result["group"] == "A"].sort_values("rank").iloc[0]
    group_b_top = result.loc[result["group"] == "B"].sort_values("rank").iloc[0]
    assert group_a_top["motif_name"] == "TF_A"
    assert group_b_top["motif_name"] == "TF_B"


def test_peak_annotation_enrichment_accepts_anndata_and_marker_assays(motif_dataset):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)
    marker_features = {
        "features": adata.var_names.to_numpy(),
        "groups": ["A", "B"],
        "assays": {
            "FDR": np.array(
                [
                    [1e-4, 0.5],
                    [0.5, 1e-4],
                    [0.5, 0.5],
                    [1e-4, 0.5],
                ]
            ),
            "MeanDiff": np.array(
                [
                    [3.0, -3.0],
                    [-3.0, 3.0],
                    [0.0, 0.0],
                    [3.0, -3.0],
                ]
            ),
        },
    }

    enrichment = peak_anno_enrichment(
        adata,
        marker_features,
        peak_annotation="Motif",
        cut_off="FDR <= 0.1 & MeanDiff >= 1",
    )

    assert enrichment["motif_names"] == ["TF_A", "TF_B"]
    scores = enrichment["assays"]["mlog10Padj"]
    assert scores[0, 0] > scores[1, 0]
    assert scores[1, 1] > scores[0, 1]


def test_background_and_motif_deviations_persist_in_anndata(motif_dataset, tmp_path):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    add_bgd_peaks(
        adata,
        genome_fasta=str(fasta),
        n_iterations=3,
        seed=1,
        force=True,
        verbose=False,
    )
    assert adata.uns["background_peaks"].shape == (4, 3)

    add_deviations_matrix(
        adata,
        peak_annotation="Motif",
        matrix_name="MotifMatrix",
        force=True,
        verbose=False,
    )
    assert adata.obsm["MotifMatrix_z"].shape == (8, 2)
    assert adata.obsm["MotifMatrix_deviations"].shape == (8, 2)
    assert adata.uns["MotifMatrix_names"].tolist() == ["TF_A", "TF_B"]

    deviations = get_motif_deviations(adata, assay="z")
    assert deviations.shape == (8, 2)
    assert deviations.columns.tolist() == ["TF_A", "TF_B"]
    assert np.isfinite(deviations.to_numpy()).all()
    variable = get_var_deviations(adata, plot=False)
    assert variable["rank"].tolist() == [1, 2]
    assert variable["combinedVars"].is_monotonic_decreasing

    output = tmp_path / "deviations.h5ad"
    adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)
    assert np.allclose(
        get_motif_deviations(reloaded, assay="z").to_numpy(),
        deviations.to_numpy(),
    )


def test_numpy_fallback_matches_cython_backend(motif_dataset):
    adata_auto, _, fasta, _ = motif_dataset
    adata_numpy = adata_auto.copy()
    _annotate(adata_auto, fasta, backend="auto")
    _annotate(adata_numpy, fasta, backend="numpy")

    assert np.array_equal(
        get_matches(adata_auto, "Motif").toarray(),
        get_matches(adata_numpy, "Motif").toarray(),
    )

    add_bgd_peaks(
        adata_auto,
        genome_fasta=str(fasta),
        n_iterations=3,
        force=True,
        verbose=False,
    )
    add_bgd_peaks(
        adata_numpy,
        genome_fasta=str(fasta),
        n_iterations=3,
        force=True,
        verbose=False,
    )
    add_deviations_matrix(
        adata_auto,
        peak_annotation="Motif",
        force=True,
        verbose=False,
        backend="auto",
    )
    add_deviations_matrix(
        adata_numpy,
        peak_annotation="Motif",
        force=True,
        verbose=False,
        backend="numpy",
    )
    assert np.allclose(
        adata_auto.obsm["MotifMatrix_z"],
        adata_numpy.obsm["MotifMatrix_z"],
        atol=1e-6,
    )


def test_compute_motif_deviations_is_an_anndata_convenience(motif_dataset):
    adata, _, fasta, _ = motif_dataset
    _annotate(adata, fasta)

    result = compute_motif_deviations(
        adata,
        n_background=3,
        seed=1,
        force=True,
        verbose=False,
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (8, 2)
    assert result.columns.tolist() == ["TF_A", "TF_B"]
    assert "MotifMatrix_z" in adata.obsm


def test_peak2gene_links_use_gtf_and_gene_anndata(motif_dataset):
    adata, gene_adata, _, gtf = motif_dataset
    attach_gene_annotation(adata, gtf)

    add_peak2gene_links(
        adata,
        gene_adata=gene_adata,
        gtf_path=str(gtf),
        groupby="micro_group",
        max_dist=30,
        force=True,
        verbose=False,
    )
    links = get_peak2gene_links(adata, cor_cutoff=0.95)
    pairs = set(zip(links["peakName"], links["geneName"]))

    assert ("chr1:10-30", "G1") in pairs
    assert ("chr1:50-70", "G2") in pairs
    assert links.loc[
        (links["peakName"] == "chr1:10-30") & (links["geneName"] == "G1"),
        "correlation",
    ].iloc[0] == pytest.approx(1.0)

    reloaded_links = get_peak2gene_links(
        adata,
        cor_cutoff=0.95,
    )
    assert isinstance(reloaded_links, pd.DataFrame)


def test_co_accessibility_uses_reduced_dims_and_peak_coordinates(motif_dataset):
    adata, _, _, _ = motif_dataset

    add_co_accessibility(
        adata,
        reduced_dims="X_pca",
        max_dist=130,
        k=2,
        knn_iteration=4,
        overlap_cutoff=0.8,
        force=True,
        verbose=False,
    )
    links = get_co_accessibility(adata, cor_cutoff=0.9)

    assert {"start1", "end1", "start2", "end2", "correlation"} <= set(links)
    assert not links.empty
    assert links["correlation"].max() == pytest.approx(1.0)
