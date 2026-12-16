import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import sparse

from pyguanaco.footprinting import (
    PWMatrix,
    ValidationError,
    add_footprints,
    add_motif_annotations,
    get_footprints,
    normalize_footprints,
    plotFootprints,
    plot_footprints,
)


def _pwm(name: str, consensus: str) -> PWMatrix:
    matrix = np.full((4, len(consensus)), 0.01, dtype=float)
    for position, base in enumerate(consensus):
        matrix[{"A": 0, "C": 1, "G": 2, "T": 3}[base], position] = 0.97
    matrix /= matrix.sum(axis=0, keepdims=True)
    return PWMatrix(name, name, matrix=matrix, bg=np.full(4, 0.25))


@pytest.fixture
def footprint_dataset(tmp_path):
    sequence = list("A" * 300)
    sequence[100:106] = list("ACGTTG")
    sequence[150:156] = list("GGCCAA")  # reverse complement of TTGGCC
    fasta = tmp_path / "genome.fa"
    fasta.write_text(f">chr1\n{''.join(sequence)}\n", encoding="utf-8")
    (tmp_path / "genome.fa.fai").write_text(
        "chr1\t300\t6\t300\t301\n", encoding="utf-8"
    )

    obs = pd.DataFrame(
        {"group": pd.Categorical(["A", "A", "B", "B"], categories=["A", "B"])},
        index=["AA-1", "CC-1", "GG-1", "TT-1"],
    )
    var = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [0, 130], "end": [130, 300]},
        index=["p1", "p2"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.eye(4, 2, dtype=np.int32)),
        obs=obs,
        var=var,
    )
    adata.uns["genome"] = {"fasta": str(fasta)}

    fragments = tmp_path / "fragments.tsv.gz"
    rows = [
        ("chr1", 93, 108, "AA-1", 1),
        ("chr1", 103, 113, "CC-1", 1),
        ("chr1", 143, 153, "GG-1", 1),
        ("chr1", 130, 145, "TT-1", 1),
        ("chr1", 250, 270, "not-a-cell", 1),
    ]
    with gzip.open(fragments, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write("\t".join(map(str, row)) + "\n")
    adata.uns["fragments_path"] = str(fragments)

    add_motif_annotations(
        adata,
        motif_pwms=[_pwm("TF_A", "ACGTTG"), _pwm("TF_B", "TTGGCC")],
        genome_fasta=str(fasta),
        cut_off=5e-5,
        force=True,
        verbose=False,
        backend="numpy",
    )
    return adata, fasta, fragments


def test_add_footprints_counts_strand_aware_group_insertions(footprint_dataset):
    adata, _, _ = footprint_dataset

    result = add_footprints(
        adata,
        motifs=["TF_A", "TF_B"],
        group_by="group",
        flank=20,
        bin_size=1,
        kmer_length=2,
        min_cells=1,
        max_cells=10,
        normalization="Subtract",
        flank_norm=5,
        force=True,
        verbose=False,
    )

    assert result is adata
    assert adata.uns["Footprints_motifs"].tolist() == ["TF_A", "TF_B"]
    assert adata.uns["Footprints_groups"].tolist() == ["A", "B"]
    assert adata.uns["Footprints_x"].tolist() == list(range(-20, 21))
    raw = adata.uns["Footprints_raw"]
    bias = adata.uns["Footprints_bias"]
    normalized = adata.uns["Footprints_normalized"]
    assert raw.shape == bias.shape == normalized.shape == (2, 2, 41)
    assert np.isfinite(bias).all()
    assert np.isfinite(normalized).all()

    x_index = {value: index for index, value in enumerate(range(-20, 21))}
    assert raw[0, 0, x_index[-10]] == 1
    assert raw[0, 0, x_index[0]] == 1
    assert raw[0, 0, x_index[5]] == 1
    assert raw[0, 0, x_index[10]] == 1
    assert raw[0, 1].sum() == 0
    assert raw[1, 1, x_index[0]] == 1
    assert raw[1, 1, x_index[8]] == 1
    assert raw[1, 1, x_index[10]] == 1
    assert raw[1, 0].sum() == 0


def test_footprints_roundtrip_and_plotly_output(footprint_dataset, tmp_path):
    adata, _, _ = footprint_dataset
    add_footprints(
        adata,
        motifs=["TF_A", "TF_B"],
        group_by="group",
        flank=20,
        bin_size=1,
        kmer_length=2,
        min_cells=1,
        max_cells=10,
        flank_norm=5,
        force=True,
        verbose=False,
    )
    output = tmp_path / "footprints.h5ad"
    adata.write_h5ad(output)
    reloaded = ad.read_h5ad(output)

    result = get_footprints(reloaded, motifs=["TF_A"])
    assert result["motifs"] == ["TF_A"]
    assert result["raw"].shape == (1, 2, 41)
    assert result["bias"].shape == result["raw"].shape

    figure = plot_footprints(
        reloaded,
        motifs=["TF_A", "TF_B"],
        norm_method="Divide",
        title="Tn5 corrected footprints",
    )
    alias_figure = plotFootprints(reloaded, motifs="TF_B", norm_method="None")
    assert isinstance(figure, go.Figure)
    assert isinstance(alias_figure, go.Figure)
    assert len(figure.data) == 4
    assert figure.layout.title.text == "Tn5 corrected footprints"
    assert all(trace.type == "scatter" for trace in figure.data)


def test_normalize_footprints_supports_all_bias_methods():
    raw = np.array([2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2], dtype=float)
    bias = np.ones_like(raw)
    raw3 = raw.reshape(1, 1, -1)
    bias3 = bias.reshape(1, 1, -1)

    none = normalize_footprints(raw3, bias3, method="None", flank_norm=2)
    subtract = normalize_footprints(
        raw3, bias3, method="Subtract", flank_norm=2
    )
    divide = normalize_footprints(raw3, bias3, method="Divide", flank_norm=2)

    expected = np.array([1, 1, 1, 1, 0.5, 0.5, 0.5, 1, 1, 1, 1], dtype=float)
    assert np.allclose(none.ravel(), expected)
    assert np.allclose(subtract.ravel(), expected - 1)
    assert np.allclose(divide.ravel(), expected)

    smoothed = normalize_footprints(
        raw3,
        bias3,
        method="None",
        flank_norm=2,
        smooth_window=3,
    )
    assert np.isfinite(smoothed).all()
    assert not np.allclose(smoothed, none)

    with pytest.raises(ValueError, match="method"):
        normalize_footprints(raw3, bias3, method="invalid")


def test_add_footprints_requires_fragments_path(footprint_dataset):
    adata, _, _ = footprint_dataset
    adata.uns.pop("fragments_path")

    with pytest.raises(ValidationError, match="fragments"):
        add_footprints(
            adata,
            motifs=["TF_A"],
            group_by="group",
            min_cells=1,
            verbose=False,
        )
