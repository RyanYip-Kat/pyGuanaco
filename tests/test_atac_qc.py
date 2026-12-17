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


@pytest.fixture
def atac_qc_adata(tmp_path: Path):
    fragments = tmp_path / "fragments.tsv.gz"
    rows = [
        ("chr1", 98, 99, "cell_A", 1),
        ("chr1", 90, 237, "cell_A", 1),
        ("chr1", 100, 394, "cell_A", 2),
        ("chr1", 190, 192, "cell_B", 1),
        ("chr1", 198, 202, "cell_B", 1),
        ("chr1", 209, 300, "cell_B", 1),
        ("chr1", 500, 520, "cell_C", 1),
        ("chr1", 98, 99, "other_cell", 1),
    ]
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for chrom, start, end, barcode, count in rows:
            handle.write(f"{chrom}\t{start}\t{end}\t{barcode}\t{count}\n")

    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [5, 5, 0],
                [5, 0, 0],
                [1, 0, 0],
            ],
            dtype=np.int32,
        )
    )
    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(
            {"sample": ["A", "A", "B"]},
            index=["cell_A", "cell_B", "cell_C"],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1"],
                "start": [90, 190, 500],
                "end": [100, 200, 520],
            },
            index=["p1", "p2", "p3"],
        ),
    )
    adata.uns["fragments_path"] = str(fragments)
    adata.uns["gene_annotation"] = pd.DataFrame(
        [
            {
                "gene_id": "G1",
                "gene_name": "G1",
                "chrom": "chr1",
                "start": 90,
                "end": 120,
                "strand": "+",
                "tss": 100,
            },
            {
                "gene_id": "G2",
                "gene_name": "G2",
                "chrom": "chr1",
                "start": 195,
                "end": 220,
                "strand": "-",
                "tss": 200,
            },
        ]
    )
    return adata


def _qc_parameters():
    return {
        "nuc_length": 147,
        "tss_window": 5,
        "tss_flank": 10,
        "tss_norm": 2,
        "min_norm": 0.2,
        "promoter_upstream": 4,
        "promoter_downstream": 1,
    }


def _thresholds():
    return {
        "min_tss": 1.0,
        "min_frags": 2,
        "max_frags": 4,
        "min_peaks": 2,
        "max_nucleosome_ratio": 3.0,
        "max_blacklist_ratio": 0.34,
    }


def test_add_atac_qc_metrics_matches_archr_formulas(atac_qc_adata):
    from pyguanaco.qc import add_atac_qc_metrics, get_atac_qc_metrics

    blacklist = pd.DataFrame(
        {"chrom": ["chr1"], "start": [98], "end": [100]}
    )
    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=blacklist,
        **_qc_parameters(),
    )
    metrics = get_atac_qc_metrics(atac_qc_adata)

    assert metrics.index.tolist() == ["cell_A", "cell_B", "cell_C"]
    assert metrics["nFrags"].tolist() == [3, 3, 1]
    assert metrics["nPeaks"].tolist() == [2, 1, 1]
    assert metrics["nCounts"].tolist() == [10, 5, 1]
    assert metrics["ReadsInTSS"].tolist() == [3, 2, 0]
    assert metrics["TSSEnrichment"].tolist() == pytest.approx(
        [2.4, 0.8, 0.0]
    )
    assert metrics["nMonoFrags"].tolist() == [1, 3, 1]
    assert metrics["nDiFrags"].tolist() == [1, 0, 0]
    assert metrics["nMultiFrags"].tolist() == [1, 0, 0]
    assert metrics["NucleosomeRatio"].tolist() == pytest.approx(
        [2.0, 0.0, 0.0]
    )
    assert metrics["ReadsInPromoter"].tolist() == [3, 1, 0]
    assert metrics["PromoterRatio"].tolist() == pytest.approx(
        [0.5, 1.0 / 6.0, 0.0]
    )
    assert metrics["ReadsInBlacklist"].tolist() == [2, 0, 0]
    assert metrics["BlacklistRatio"].tolist() == pytest.approx(
        [1.0 / 3.0, 0.0, 0.0]
    )
    assert atac_qc_adata.uns["ATAC_QC"]["metric_sources"]["nFrags"] == (
        "fragments"
    )
    assert atac_qc_adata.uns["ATAC_QC"]["params"]["tss_window"] == 5


def test_add_atac_qc_metrics_uses_cellranger_metadata_fallbacks():
    from pyguanaco.qc import add_atac_qc_metrics, get_atac_qc_metrics

    adata = ad.AnnData(
        X=sparse.csr_matrix([[2, 0], [1, 1]]),
        obs=pd.DataFrame(
            {
                "n_fragments": [100, 200],
                "promoter_region_fragments": [20, 10],
                "blacklist_region_fragments": [10, 4],
            },
            index=["cell_A", "cell_B"],
        ),
        var=pd.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "start": [10, 20],
                "end": [30, 40],
            },
            index=["p1", "p2"],
        ),
    )

    add_atac_qc_metrics(adata)
    metrics = get_atac_qc_metrics(adata)

    assert metrics["nFrags"].tolist() == [100, 200]
    assert metrics["nPeaks"].tolist() == [1, 2]
    assert metrics["nCounts"].tolist() == [2, 2]
    assert metrics["PromoterRatio"].tolist() == pytest.approx([0.2, 0.05])
    assert metrics["BlacklistRatio"].tolist() == pytest.approx([0.1, 0.02])
    assert atac_qc_adata_metric_source(adata, "PromoterRatio") == (
        "cellranger:promoter_region_fragments"
    )
    assert atac_qc_adata_metric_source(adata, "BlacklistRatio") == (
        "cellranger:blacklist_region_fragments"
    )
    assert "TSSEnrichment" in adata.uns["ATAC_QC"]["missing_metrics"]


def atac_qc_adata_metric_source(adata, metric):
    return adata.uns["ATAC_QC"]["metric_sources"][metric]


def test_add_atac_qc_metrics_roundtrips_anndata(atac_qc_adata, tmp_path):
    from pyguanaco.qc import add_atac_qc_metrics

    blacklist = pd.DataFrame(
        {"chrom": ["chr1"], "start": [98], "end": [100]}
    )
    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=blacklist,
        **_qc_parameters(),
    )

    path = tmp_path / "qc.h5ad"
    atac_qc_adata.write_h5ad(path)
    reloaded = ad.read_h5ad(path)

    assert reloaded.obs["TSSEnrichment"].tolist() == pytest.approx(
        [2.4, 0.8, 0.0]
    )
    assert reloaded.uns["ATAC_QC"]["params"]["tss_window"] == 5


def test_flag_atac_qc_records_pass_and_failure_reasons(atac_qc_adata):
    from pyguanaco.qc import add_atac_qc_metrics, flag_atac_qc

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    result = flag_atac_qc(atac_qc_adata, **_thresholds())

    assert result is atac_qc_adata
    assert atac_qc_adata.obs["PassQC"].tolist() == [True, False, False]
    reasons = atac_qc_adata.obs["QCReason"].astype(str)
    assert reasons.iloc[0] == "Pass"
    assert {"low_TSSEnrichment", "low_nPeaks"} <= set(
        reasons.iloc[1].split("; ")
    )
    assert {
        "low_nFrags",
        "low_TSSEnrichment",
        "low_nPeaks",
    } <= set(reasons.iloc[2].split("; "))
    assert atac_qc_adata.uns["ATAC_QC"]["thresholds"] == _thresholds()


def test_filter_atac_qc_returns_passing_copy(atac_qc_adata):
    from pyguanaco.qc import add_atac_qc_metrics, filter_atac_qc

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    filtered = filter_atac_qc(atac_qc_adata, **_thresholds())

    assert atac_qc_adata.n_obs == 3
    assert filtered.n_obs == 1
    assert filtered.obs_names.tolist() == ["cell_A"]
    assert filtered.obs["PassQC"].tolist() == [True]
    summary = filtered.uns["ATAC_QC"]["filter"]
    assert summary["n_before"] == 3
    assert summary["n_after"] == 1
    assert summary["n_removed"] == 2
    assert summary["reason_counts"]["low_TSSEnrichment"] == 2
    assert summary["reason_counts"]["low_nPeaks"] == 2


def test_summarize_atac_qc_reports_group_pass_rates(atac_qc_adata):
    from pyguanaco.qc import (
        add_atac_qc_metrics,
        flag_atac_qc,
        summarize_atac_qc,
    )

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    flag_atac_qc(atac_qc_adata, **_thresholds())
    summary = summarize_atac_qc(atac_qc_adata, group_by="sample")

    assert summary["group"].tolist() == ["A", "B"]
    assert summary["n_cells"].tolist() == [2, 1]
    assert summary["n_pass"].tolist() == [1, 0]
    assert summary["n_fail"].tolist() == [1, 1]
    assert summary["pass_rate"].tolist() == pytest.approx([0.5, 0.0])
    assert summary["nFrags_median"].tolist() == pytest.approx([3.0, 1.0])
    assert summary["fail_low_TSSEnrichment"].tolist() == [1, 1]


def test_plot_atac_qc_scatter_uses_thresholds(atac_qc_adata):
    from pyguanaco.plots.qc import plot_atac_qc_scatter
    from pyguanaco.qc import add_atac_qc_metrics, flag_atac_qc

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    flag_atac_qc(atac_qc_adata, **_thresholds())
    figure = plot_atac_qc_scatter(atac_qc_adata, log_x=True)

    assert isinstance(figure, go.Figure)
    assert any(
        trace.type in {"scatter", "scattergl"} for trace in figure.data
    )
    assert "log10" in figure.layout.xaxis.title.text.lower()
    assert "tss" in figure.layout.yaxis.title.text.lower()
    assert len(figure.layout.shapes) >= 3


def test_plot_atac_qc_distributions_has_pass_fail_histograms(
    atac_qc_adata,
):
    from pyguanaco.plots.qc import plot_atac_qc_distributions
    from pyguanaco.qc import add_atac_qc_metrics, flag_atac_qc

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    flag_atac_qc(atac_qc_adata, **_thresholds())
    figure = plot_atac_qc_distributions(atac_qc_adata)

    histograms = [
        trace for trace in figure.data if trace.type == "histogram"
    ]
    assert isinstance(figure, go.Figure)
    assert len(histograms) >= 10
    assert {trace.name for trace in histograms} == {"Pass", "Fail"}
    assert figure.layout.shapes
    y_domains = sorted(
        {
            tuple(figure.layout[key].domain)
            for key in figure.layout.to_plotly_json()
            if key.startswith("yaxis")
        }
    )
    gaps = [
        y_domains[index + 1][0] - y_domains[index][1]
        for index in range(len(y_domains) - 1)
    ]
    assert min(gaps) >= 0.12


def test_plot_atac_qc_summary_stacks_pass_and_fail(atac_qc_adata):
    from pyguanaco.plots.qc import plot_atac_qc_summary
    from pyguanaco.qc import add_atac_qc_metrics, flag_atac_qc

    add_atac_qc_metrics(
        atac_qc_adata,
        blacklist=pd.DataFrame(
            {"chrom": ["chr1"], "start": [98], "end": [100]}
        ),
        **_qc_parameters(),
    )
    flag_atac_qc(atac_qc_adata, **_thresholds())
    figure = plot_atac_qc_summary(atac_qc_adata, group_by="sample")

    bars = [trace for trace in figure.data if trace.type == "bar"]
    assert isinstance(figure, go.Figure)
    assert len(bars) == 2
    pass_trace = next(trace for trace in bars if trace.name == "Pass")
    fail_trace = next(trace for trace in bars if trace.name == "Fail")
    assert list(pass_trace.x) == ["A", "B"]
    assert list(pass_trace.y) == [1, 0]
    assert list(fail_trace.y) == [1, 1]


def test_atac_qc_functions_are_public():
    import pyguanaco
    import pyguanaco.plots
    import pyguanaco.plotting
    import pyguanaco.qc

    for name in (
        "add_atac_qc_metrics",
        "flag_atac_qc",
        "filter_atac_qc",
        "get_atac_qc_metrics",
        "summarize_atac_qc",
    ):
        assert hasattr(pyguanaco.qc, name)
        assert hasattr(pyguanaco, name)
    for name in (
        "plot_atac_qc_scatter",
        "plot_atac_qc_distributions",
        "plot_atac_qc_summary",
    ):
        assert hasattr(pyguanaco.plots, name)
        assert hasattr(pyguanaco.plotting, name)
        assert hasattr(pyguanaco, name)


def test_add_atac_qc_metrics_parallel_matches_sequential(
    atac_qc_adata,
    tmp_path,
):
    if shutil.which("bgzip") is None or shutil.which("tabix") is None:
        pytest.skip("bgzip and tabix executables are required")

    plain = tmp_path / "parallel_fragments.tsv"
    with gzip.open(
        atac_qc_adata.uns["fragments_path"],
        "rt",
        encoding="utf-8",
    ) as source, plain.open("w", encoding="utf-8") as destination:
        lines = source.readlines()
        lines.sort(
            key=lambda line: (
                line.split("\t")[0],
                int(line.split("\t")[1]),
                int(line.split("\t")[2]),
                line.split("\t")[3],
            )
        )
        destination.writelines(lines)
        destination.write("chr2\t100\t200\tcell_A\t1\n")
    subprocess.run(["bgzip", "-f", str(plain)], check=True)
    fragments = Path(f"{plain}.gz")
    subprocess.run(["tabix", "-p", "bed", str(fragments)], check=True)

    atac_qc_adata.uns["fragments_path"] = str(fragments)
    sequential = atac_qc_adata.copy()
    parallel = atac_qc_adata.copy()
    blacklist = pd.DataFrame(
        {"chrom": ["chr1"], "start": [98], "end": [100]}
    )
    from pyguanaco.qc import add_atac_qc_metrics

    add_atac_qc_metrics(
        sequential,
        blacklist=blacklist,
        threads=1,
        **_qc_parameters(),
    )
    add_atac_qc_metrics(
        parallel,
        blacklist=blacklist,
        threads=2,
        **_qc_parameters(),
    )

    for metric in (
        "nFrags",
        "TSSEnrichment",
        "NucleosomeRatio",
        "PromoterRatio",
        "BlacklistRatio",
    ):
        np.testing.assert_allclose(
            sequential.obs[metric].to_numpy(dtype=float),
            parallel.obs[metric].to_numpy(dtype=float),
        )
