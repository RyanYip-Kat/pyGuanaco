import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _co2p2g_input(tmp_path: Path) -> Path:
    n_cells = 8
    peak_values = np.array(
        [
            [4, 0, 1, 4],
            [4, 0, 1, 4],
            [3, 1, 1, 3],
            [3, 1, 1, 3],
            [1, 3, 1, 1],
            [1, 3, 1, 1],
            [0, 4, 1, 0],
            [0, 4, 1, 0],
        ],
        dtype=float,
    )
    obs = pd.DataFrame(
        {
            "Clusters": pd.Categorical(
                ["C1"] * 4 + ["C2"] * 4,
                categories=["C1", "C2"],
            ),
            "sample": pd.Categorical(["s1"] * n_cells),
            "n_fragments": np.linspace(100, 800, n_cells, dtype=float),
            "predictedScore": np.full(n_cells, 0.9, dtype=float),
        },
        index=[f"cell_{index}" for index in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [10, 50, 90, 130],
            "end": [30, 70, 110, 150],
        },
        index=["p1", "p2", "p3", "p4"],
    )
    gene_values = np.array(
        [
            [4, 0, 1, 4],
            [4, 0, 1, 4],
            [3, 1, 1, 3],
            [3, 1, 1, 3],
            [1, 3, 1, 1],
            [1, 3, 1, 1],
            [0, 4, 1, 0],
            [0, 4, 1, 0],
        ],
        dtype=float,
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(peak_values),
        obs=obs,
        var=var,
    )
    adata.obsm["X_lsi"] = np.column_stack(
        [
            np.arange(n_cells, dtype=float),
            np.arange(n_cells, dtype=float) ** 2,
        ]
    )
    adata.uns["X_lsi_params"] = {"scaleDims": True}
    adata.uns["X_lsi_depth_correlations"] = np.zeros((2, 2), dtype=float)
    adata.obsm["GeneIntegrationMatrix"] = sparse.csr_matrix(gene_values)
    adata.uns["GeneIntegrationMatrix_names"] = np.asarray(
        ["G1", "G2", "G3", "G4"]
    )
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": f"ENSG{index + 1}",
                "gene_name": f"G{index + 1}",
                "gene_type": "protein_coding",
                "chrom": "chr1",
                "start": 10 + index * 40,
                "end": 30 + index * 40,
                "strand": "+",
                "tss": 10 + index * 40,
                "width": 20,
                "feature": "gene",
            }
            for index in range(4)
        ]
    )
    fragments = tmp_path / "fragments.tsv.gz"
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for index in range(n_cells):
            handle.write(
                f"chr1\t{10 + (index % 4) * 40}\t"
                f"{30 + (index % 4) * 40}\tcell_{index}\t1\n"
            )
    adata.uns["fragments_path"] = str(fragments)
    input_path = tmp_path / "input.h5ad"
    adata.write_h5ad(input_path)
    return input_path


def test_co2p2g_script_runs_end_to_end(tmp_path):
    import co2p2g_atac

    input_path = _co2p2g_input(tmp_path)
    output_dir = tmp_path / "output"

    manifest = co2p2g_atac.run_co2p2g(
        input_path,
        output_dir,
        k=2,
        knn_iteration=4,
        overlap_cutoff=0.8,
        coaccess_cor_cutoff=0.5,
        peak2gene_cor_cutoff=0.45,
        peak2gene_fdr_cutoff=1.0,
        var_cutoff_atac=None,
        var_cutoff_rna=None,
        max_dist_coaccess=130,
        max_dist_p2g=50,
        browser_min_cells=1,
        include_bulk_track=True,
        figure_format="html",
        force=True,
        verbose=False,
    )

    assert manifest["status"] == "success"
    assert manifest["co_accessibility"]["n_loops"] >= 1
    assert manifest["peak2gene_links"]["n_links"] >= 1

    manifest_path = output_dir / "co2p2g_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["status"] == "success"
    assert (output_dir / "co_accessibility.csv").exists()
    assert (output_dir / "peak2gene_links.csv").exists()
    assert (output_dir / "peak2gene_group_heatmap_matrices.npz").exists()
    assert (output_dir / "peak2gene_group_heatmap_gene_labels.csv").exists()
    assert (output_dir / "co2p2g_atac.h5ad").exists()
    for figure_name in (
        "coaccessibility_browser_track.html",
        "peak2gene_browser_track.html",
        "combined_browser_track.html",
        "peak2gene_heatmap.html",
        "peak2gene_group_heatmap.html",
    ):
        path = output_dir / "figures" / figure_name
        assert path.exists() and path.stat().st_size > 0

    saved = ad.read_h5ad(output_dir / "co2p2g_atac.h5ad")
    assert "co_accessibility" in saved.uns
    assert "peak2gene_links" in saved.uns
    assert "peak2gene_group_heatmap" in saved.uns
    matrix_bundle = np.load(
        output_dir / "peak2gene_group_heatmap_matrices.npz"
    )
    assert {"ATAC", "RNA", "kmeans_id", "column_groups"} <= set(
        matrix_bundle.files
    )
    assert matrix_bundle["ATAC"].shape == matrix_bundle["RNA"].shape
    assert manifest["figures"]["peak2gene_group_heatmap"] == (
        "figures/peak2gene_group_heatmap.html"
    )
    assert manifest["tables"]["peak2gene_group_heatmap_matrices"] == (
        "peak2gene_group_heatmap_matrices.npz"
    )
    assert manifest["tables"]["peak2gene_group_heatmap_gene_labels"] == (
        "peak2gene_group_heatmap_gene_labels.csv"
    )


def test_co2p2g_locus_selection_includes_peak_and_gene_anchors(tmp_path):
    import co2p2g_atac

    adata = ad.read_h5ad(_co2p2g_input(tmp_path))
    p2g_loops = pd.DataFrame(
        [
            {
                "chrom": "chr12",
                "peak_start": 110_913_370,
                "peak_end": 110_913_880,
                "gene_tss": 110_704_949,
                "correlation": 0.96,
                "FDR": 1e-10,
            }
        ]
    )

    region = co2p2g_atac._select_plot_region(
        adata,
        locus=None,
        gene_symbol=None,
        p2g_loops=p2g_loops,
        co_loops=pd.DataFrame(),
        flank=100_000,
    )

    assert region[0] == "chr12"
    assert region[1] <= 110_704_949
    assert region[2] >= 110_913_880
