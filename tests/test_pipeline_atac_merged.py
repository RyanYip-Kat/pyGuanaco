import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import pipeline_atac


@pytest.fixture
def merged_pipeline_inputs(tmp_path):
    groups = ["C1"] * 4 + ["C2"] * 4 + ["C3"] * 4 + ["C4"] * 4
    n_cells = len(groups)
    p1 = [8, 9, 8, 9, 5, 6, 5, 6, 2, 3, 2, 3, 0.2, 1, 0.2, 1]
    p2 = [1, 0, 1, 0, 3, 2, 3, 2, 6, 7, 6, 7, 9, 8, 9, 8]
    p3 = [0.2, 1, 0.2, 1, 0.2, 1, 0.2, 1, 0.2, 1, 0.2, 1, 0.2, 1, 0.2, 1]
    p4 = [7, 8, 7, 8, 4, 5, 4, 5, 2, 3, 2, 3, 0, 1, 0, 1]
    counts = np.column_stack([p1, p2, p3, p4]).astype(float)
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(groups, categories=["C1", "C2", "C3", "C4"]),
            "n_fragments": np.linspace(100, 475, n_cells, dtype=np.int32),
            "tss_fraction": np.full(n_cells, 0.1, dtype=np.float32),
            "ReadsInTSS": np.linspace(50, 350, n_cells, dtype=float),
        },
        index=[f"cell_{index}" for index in range(n_cells)],
    )
    obs["n_counts"] = counts.sum(axis=1)
    obs["n_peaks"] = np.count_nonzero(counts, axis=1)
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [10, 50, 90, 130],
            "end": [30, 70, 110, 150],
            "width": [20, 20, 20, 20],
            "peak_type": pd.Categorical(
                ["promoter", "promoter", "distal", "distal"]
            ),
        },
        index=["p1", "p2", "p3", "p4"],
    )
    atac = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=obs,
        var=var,
    )
    emb = np.column_stack(
        [
            np.repeat(np.arange(4, dtype=np.float32), 4),
            np.tile(np.linspace(0, 1.5, 4, dtype=np.float32), 4),
        ]
    )
    atac.obsm["X_tsne"] = emb
    atac.obsm["X_umap"] = emb.copy()
    atac.obsm["X_lsi"] = np.column_stack([emb, emb[:, 0] * 2.0])
    atac.obsm["PipelineLSI"] = np.column_stack([emb, emb[:, 0] * 3.0])
    atac.obsm["X_pipeline_umap"] = emb[:, ::-1].copy()
    atac.uns["PipelineLSI_params"] = {"reducedDims": "legacy"}
    atac.uns["X_pipeline_umap_params"] = {"reducedDims": "legacy"}

    sequence = list("A" * 100_000)
    sequence[12:18] = list("ACGTTG")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{''.join(sequence)}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t100000\t6\t100000\t100001\n",
        encoding="utf-8",
    )
    atac.uns["genome"] = {
        "genome": "GRCh38",
        "fasta": str(fasta),
    }
    atac.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": f"G{index}",
                "gene_name": f"G{index}",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 10 + (index - 1) * 20_000,
                "end": 30 + (index - 1) * 20_000,
                "strand": "+",
                "tss": 10 + (index - 1) * 20_000,
                "width": 20,
                "feature": "gene",
            }
            for index in range(1, 5)
        ]
    )
    atac.uns["LSA_variance"] = {
        "PC": [1, 2],
        "Proportion.Variance.Explained": [0.7, 0.2],
    }
    fragments = tmp_path / "fragments.tsv.gz"
    fragment_rows: list[tuple[str, int, int, str, int]] = []
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for index in range(n_cells):
            offset = index % 3
            fragment_rows.append(
                (
                    "chr1",
                    6 + offset,
                    24 + offset,
                    f"cell_{index}",
                    1,
                )
            )
            group_index = index // 4
            group_gene_start = 10 + group_index * 20_000
            for _ in range(3):
                fragment_rows.append(
                    (
                        "chr1",
                        group_gene_start + 5,
                        group_gene_start + 25,
                        f"cell_{index}",
                        1,
                    )
                )
        fragment_rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
        for chrom, start, end, barcode, count in fragment_rows:
            handle.write(
                f"{chrom}\t{start}\t{end}\t{barcode}\t{count}\n"
            )
    atac.uns["fragments_path"] = str(fragments)

    motif = tmp_path / "motif.pfm"
    motif.write_text(
        ">G1\tG1\n"
        "A [ 97 1 1 1 1 1 ]\n"
        "C [ 1 97 1 1 1 1 ]\n"
        "G [ 1 1 97 1 1 97 ]\n"
        "T [ 1 1 1 97 97 1 ]\n",
        encoding="utf-8",
    )
    atac_path = tmp_path / "atac.h5ad"
    atac.write_h5ad(atac_path)

    rna_counts = np.ones((n_cells, 4), dtype=float)
    for group_index in range(4):
        rna_counts[group_index * 4 : (group_index + 1) * 4, group_index] = [
            20,
            18,
            22,
            19,
        ]
    rna = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(rna_counts)),
        layers={"counts": sparse.csr_matrix(rna_counts)},
        obs=pd.DataFrame(
            {"agg": pd.Categorical(groups, categories=["C1", "C2", "C3", "C4"])},
            index=[f"rna_{index}" for index in range(n_cells)],
        ),
        var=pd.DataFrame(index=["G1", "G2", "G3", "G4"]),
    )
    rna_path = tmp_path / "rna.h5ad"
    rna.write_h5ad(rna_path)
    return atac_path, rna_path, motif


def _fake_save(figure, path, *, format="png", **kwargs):
    del figure, format, kwargs
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(f"{destination.name}\n", encoding="utf-8")


def _harmony_reduction_adata(*, batches=("S1", "S2")):
    n_per_batch = 30
    n_cells = n_per_batch * len(batches)
    rng = np.random.default_rng(1)
    coordinates = rng.normal(size=(n_cells, 6)).astype(np.float32)
    for batch_index in range(len(batches)):
        start = batch_index * n_per_batch
        stop = start + n_per_batch
        coordinates[start:stop, batch_index % 2] += 4.0 * (batch_index + 1)
    sample = np.repeat(list(batches), n_per_batch)
    adata = ad.AnnData(
        X=np.zeros((n_cells, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "sample": pd.Categorical(sample),
                "Clusters": pd.Categorical(
                    np.tile(["C1", "C2"], n_cells // 2)
                ),
            },
            index=[f"cell_{index}" for index in range(n_cells)],
        ),
        var=pd.DataFrame(index=["p1", "p2"]),
    )
    adata.obsm["X_lsi"] = coordinates
    adata.uns["X_lsi_params"] = {
        "scaleDims": True,
        "corCutOff": 0.75,
    }
    return adata


def test_pipeline_atac_merged_flow_writes_integrated_imputation_and_de_outputs(
    merged_pipeline_inputs,
    tmp_path,
    monkeypatch,
):
    atac_path, rna_path, motif = merged_pipeline_inputs
    output_dir = tmp_path / "output" / "atac" / "pipeline"
    original = ad.read_h5ad(atac_path)
    monkeypatch.setattr(pipeline_atac, "save", _fake_save)

    manifest = pipeline_atac.run_pipeline(
        atac_path,
        output_dir,
        rna_input=rna_path,
        rna_groupby="agg",
        groupby="Clusters",
        embedding_key="X_umap",
        motif_set=motif,
        width=6,
        n_background=3,
        top_n_motifs=1,
        enrichment_top_n=2,
        top_n_markers=2,
        max_cells=4,
        locus="chr1:10-150",
        footprint_flank=20,
        footprint_bin_size=1,
        footprint_kmer_length=4,
        footprint_min_cells=1,
        footprint_max_cells=4,
        browser_min_cells=1,
        integration_n_genes=4,
        integration_markers=["G1", "G2"],
        seed=1,
        verbose=False,
    )

    assert manifest["status"] == "success"
    assert manifest["parameters"]["motif_panel"] == "all"
    assert manifest["motif_analysis"]["motif_panel"] == "all"
    assert manifest["motif_analysis"]["annotation_refreshed"] is True
    assert manifest["integration"]["status"] == "success"
    assert manifest["integration"]["matrix_name"] == "GeneIntegrationMatrix"
    assert manifest["integration"]["n_output_genes"] == 4
    assert manifest["imputation"]["status"] == "success"
    assert manifest["imputation"]["weights_key"] == "MAGIC_weights"
    assert manifest["imputation"]["embedding_markers"] == ["G1", "G2"]
    assert manifest["browser_track"]["status"] == "success"
    assert manifest["browser_track"]["figure"] == "figures/browser_track.png"
    assert manifest["differential_analysis"]["peaks"]["marker_rows"] >= 1
    assert manifest["differential_analysis"]["motifs"]["marker_rows"] >= 1
    assert "genescore" in manifest["differential_analysis"]
    assert manifest["reduction_clustering"]["status"] == "success"
    assert manifest["reduction_clustering"]["lsi_name"] == "X_lsi"
    assert manifest["reduction_clustering"]["embedding_key"] == "X_umap"
    assert manifest["trajectory"]["status"] == "success"
    assert manifest["trajectory"]["embedding_key"] == "X_umap"
    assert manifest["footprints"]["status"] == "success"

    expected_figures = {
        "embedding_clusters.png",
        "embedding_qc.png",
        "embedding_motif.png",
        "embedding_imputation_G1.png",
        "embedding_imputation_G2.png",
        "motif_dotplot.png",
        "motif_matrix.png",
        "motif_violin.png",
        "motif_groups.png",
        "peak_groups.png",
        "peak_marker_heatmap.png",
        "motif_marker_heatmap.png",
        "browser_track.png",
        "pipeline_reduction_clusters.png",
        "trajectory_embedding.png",
        "trajectory_heatmap.png",
    }
    for filename in expected_figures:
        path = output_dir / "figures" / filename
        assert path.exists() and path.stat().st_size > 0, filename

    assert (output_dir / "report.html").exists()
    manifest_path = output_dir / "pipeline_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["status"] == "success"
    expected_tables = {
        "peak_de_markers.csv",
        "motif_de_markers.csv",
        "genescore_de_markers.csv",
        "motif_enrichment.csv",
        "pipeline_cluster_summary.csv",
        "pipeline_lsi_variance.csv",
        "peak_markers.csv",
        "trajectory_pseudotime.csv",
        "trajectory_heatmap.csv",
        "motif_footprints.csv",
    }
    for filename in expected_tables:
        path = output_dir / filename
        assert path.exists() and path.stat().st_size > 0, filename

    h5ad_path = output_dir / "pipeline_atac.h5ad"
    assert h5ad_path.exists()
    saved = ad.read_h5ad(h5ad_path)
    assert np.array_equal(saved.obsm["X_lsi"], original.obsm["X_lsi"])
    assert np.array_equal(saved.obsm["X_umap"], original.obsm["X_umap"])
    assert "PipelineLSI" not in saved.obsm
    assert "X_pipeline_umap" not in saved.obsm
    assert not any(key.startswith("PipelineLSI") for key in saved.uns)
    assert not any(key.startswith("X_pipeline_umap") for key in saved.uns)
    assert "MAGIC_weights" in saved.obsp
    assert "GeneIntegrationMatrix" in saved.obsm
    assert saved.obsm["GeneIntegrationMatrix"].shape == (16, 4)
    assert {"predictedCell", "predictedGroup", "predictedScore"} <= set(
        saved.obs.columns
    )
    assert set(saved.obs["predictedGroup"].astype(str)) <= {
        "C1",
        "C2",
        "C3",
        "C4",
    }
    assert {"PeakDE_params", "MotifDE_params"} <= set(saved.uns)
    assert saved.uns["GeneIntegrationMatrix_names"].tolist() == [
        "G1",
        "G2",
        "G3",
        "G4",
    ]


def test_pipeline_atac_harmony_is_used_by_downstream_reductions(
    merged_pipeline_inputs,
    tmp_path,
    monkeypatch,
):
    atac_path, rna_path, motif = merged_pipeline_inputs
    atac = ad.read_h5ad(atac_path)
    atac.obs["sample"] = pd.Categorical(
        ["S1"] * 8 + ["S2"] * 8,
        categories=["S1", "S2"],
    )
    harmony_input = tmp_path / "atac_harmony.h5ad"
    atac.write_h5ad(harmony_input)
    output_dir = tmp_path / "output" / "atac_harmony"
    monkeypatch.setattr(pipeline_atac, "save", _fake_save)

    manifest = pipeline_atac.run_pipeline(
        harmony_input,
        output_dir,
        rna_input=rna_path,
        rna_groupby="agg",
        run_harmony=True,
        batch_column="sample",
        groupby="Clusters",
        embedding_key="X_umap",
        motif_set=motif,
        width=6,
        n_background=3,
        top_n_motifs=1,
        enrichment_top_n=2,
        top_n_markers=2,
        max_cells=4,
        locus="chr1:10-150",
        footprint_flank=20,
        footprint_bin_size=1,
        footprint_kmer_length=4,
        footprint_min_cells=1,
        footprint_max_cells=4,
        browser_min_cells=1,
        integration_n_genes=4,
        integration_markers=["G1", "G2"],
        seed=1,
        verbose=False,
    )

    assert manifest["parameters"]["run_harmony"] is True
    assert manifest["parameters"]["batch_column"] == "sample"
    assert manifest["harmony"]["applied"] is True
    assert manifest["harmony"]["effective_reduced_dims"] == "Harmony"
    assert manifest["reduction_clustering"]["reduced_dims"] == "Harmony"

    saved = ad.read_h5ad(output_dir / "pipeline_atac.h5ad")
    assert saved.obsm["Harmony"].shape == saved.obsm["X_lsi"].shape
    assert saved.uns["UMAP_params"]["reducedDims"] == "Harmony"
    assert saved.uns["PipelineClusters_params"]["reducedDims"] == "Harmony"
    assert saved.uns["MAGIC_params"]["reduced_dims"] == "Harmony"
    assert saved.uns["GeneIntegrationMatrix_params"]["reduced_dims"] == "Harmony"
    assert saved.uns["PositiveTFRegulators_params"]["reduced_dims"] == "Harmony"


def test_pipeline_atac_cli_defaults_target_merged_pipeline_output():
    args = pipeline_atac.build_parser().parse_args([])

    assert args.output_dir == Path("output/atac/pipeline")
    assert args.rna_input == Path("testdata/pbmc3k_refdata.h5ad")
    assert args.rna_groupby == "agg"
    assert args.top_n_markers == 10
    assert args.max_cells == 200
    assert args.integration_n_genes == 2000
    assert args.skip_integration is False
    assert args.include_fragment_plots is False
    assert args.force is False
    assert args.run_harmony is False
    assert args.batch_column == "sample"


def test_pipeline_atac_cli_accepts_force_flag():
    args = pipeline_atac.build_parser().parse_args(["--force"])

    assert args.force is True


def test_pipeline_atac_cli_accepts_harmony_options():
    args = pipeline_atac.build_parser().parse_args(
        ["--run-harmony", "--batch-column", "donor"]
    )

    assert args.run_harmony is True
    assert args.batch_column == "donor"

    underscored = pipeline_atac.build_parser().parse_args(
        ["--run-harmony", "--batch_column", "donor"]
    )
    assert underscored.run_harmony is True
    assert underscored.batch_column == "donor"


def test_pipeline_atac_ensure_lsi_umap_recomputes_only_when_forced(
    merged_pipeline_inputs,
):
    atac_path, _, _ = merged_pipeline_inputs
    adata = ad.read_h5ad(atac_path)
    original_lsi = adata.obsm["X_lsi"].copy()
    original_umap = adata.obsm["X_umap"].copy()

    pipeline_atac._ensure_lsi_umap(adata, force=False, verbose=False)

    assert np.array_equal(adata.obsm["X_lsi"], original_lsi)
    assert np.array_equal(adata.obsm["X_umap"], original_umap)

    pipeline_atac._ensure_lsi_umap(adata, force=True, verbose=False)

    assert not np.array_equal(adata.obsm["X_lsi"], original_lsi)
    assert not np.array_equal(adata.obsm["X_umap"], original_umap)
    assert "X_lsi_params" in adata.uns
    assert "UMAP_params" in adata.uns
    assert adata.uns["UMAP_params"]["reducedDims"] == "X_lsi"


def test_pipeline_harmony_falls_back_for_single_batch():
    adata = _harmony_reduction_adata(batches=("S1",))

    result = pipeline_atac._ensure_lsi_umap(
        adata,
        run_harmony=True,
        batch_column="sample",
        force=False,
        seed=1,
        verbose=False,
    )

    assert result["applied"] is False
    assert result["status"] == "skipped"
    assert result["reason"] == "single_batch"
    assert result["batch_column"] == "sample"
    assert result["n_batches"] == 1
    assert result["effective_reduced_dims"] == "X_lsi"
    assert "Harmony" not in adata.obsm
    assert adata.uns["UMAP_params"]["reducedDims"] == "X_lsi"


def test_pipeline_harmony_runs_for_multiple_batches_and_feeds_umap():
    adata = _harmony_reduction_adata(batches=("S1", "S2"))

    result = pipeline_atac._ensure_lsi_umap(
        adata,
        run_harmony=True,
        batch_column="sample",
        force=False,
        seed=1,
        verbose=False,
    )

    assert result["applied"] is True
    assert result["status"] == "applied"
    assert result["reason"] is None
    assert result["n_batches"] == 2
    assert result["effective_reduced_dims"] == "Harmony"
    assert adata.obsm["Harmony"].shape == adata.obsm["X_lsi"].shape
    harmony_params = adata.uns["Harmony_params"]
    assert harmony_params["groupBy"] == "sample"
    assert harmony_params["reducedDims"] == "X_lsi"
    assert harmony_params["theta"] == pytest.approx(2.0)
    assert harmony_params["lamb"] == pytest.approx(1.0)
    assert harmony_params["max_iter_harmony"] == 10
    assert harmony_params["max_iter_kmeans"] == 20
    assert harmony_params["archr_aligned"] is True
    assert adata.uns["UMAP_params"]["reducedDims"] == "Harmony"


def test_pipeline_harmony_requires_batch_column():
    adata = _harmony_reduction_adata(batches=("S1", "S2"))

    with pytest.raises(KeyError, match="batch_column"):
        pipeline_atac._ensure_lsi_umap(
            adata,
            run_harmony=True,
            batch_column="missing_batch",
            force=False,
            verbose=False,
        )


def test_plots_de_scatac_delegates_to_unified_pipeline(monkeypatch):
    import plots_de_scatac

    captured = {}

    def fake_run(input_path, output_dir, **kwargs):
        captured["input_path"] = input_path
        captured["output_dir"] = output_dir
        captured["kwargs"] = kwargs
        return {"status": "success"}

    monkeypatch.setattr(pipeline_atac, "run_pipeline", fake_run)
    result = plots_de_scatac.run_analysis(
        "input.h5ad",
        "output-dir",
        h5ad_output="final.h5ad",
        groupby="Clusters",
        top_n_markers=3,
        max_cells=7,
        include_fragment_plots=True,
        verbose=False,
    )

    assert result == {"status": "success"}
    assert str(captured["input_path"]) == "input.h5ad"
    assert str(captured["output_dir"]) == "output-dir"
    assert str(captured["kwargs"]["h5ad_output"]) == "final.h5ad"
    assert captured["kwargs"]["top_n_markers"] == 3
    assert captured["kwargs"]["max_cells"] == 7
    assert captured["kwargs"]["include_fragment_plots"] is True
    assert captured["kwargs"]["motif_panel"] == "all"
    assert captured["kwargs"]["verbose"] is False


def test_plots_de_scatac_reexports_canonical_pipeline_helpers():
    import plots_de_scatac

    assert (
        plots_de_scatac._peak_heatmap_labels
        is pipeline_atac._peak_heatmap_labels
    )
    assert (
        plots_de_scatac._run_regulatory_analysis
        is pipeline_atac._run_regulatory_analysis
    )
    assert (
        plots_de_scatac._run_gene_score_de_analysis
        is pipeline_atac._run_gene_score_de_analysis
    )
    assert (
        plots_de_scatac._matrix_heatmap_adata
        is pipeline_atac._matrix_heatmap_adata
    )
