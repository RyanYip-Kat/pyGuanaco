import numpy as np
import pandas as pd
import pytest

from pyguanaco.plots._perceptual import (
    scale_dot_radius,
    standardize_by_gene,
    standardize_by_group,
)


def test_scale_dot_radius_sqrt_formula():
    fractions = np.array([0.0, 0.25, 1.0])
    radii = scale_dot_radius(fractions, r_min=2.0, r_max=14.0, method="sqrt")
    assert np.allclose(radii, [2.0, 8.0, 14.0])


def test_scale_dot_radius_linear_and_log1p():
    fractions = np.array([0.0, 0.25, 1.0])
    linear = scale_dot_radius(fractions, method="linear")
    log_radii = scale_dot_radius(fractions, method="log1p")

    assert np.allclose(linear, [2.0, 5.0, 14.0])
    expected_log = 2.0 + 12.0 * np.log1p(fractions) / np.log(2.0)
    assert np.allclose(log_radii, expected_log)


def test_scale_dot_radius_clips_fraction_and_preserves_nan():
    radii = scale_dot_radius(
        np.array([-0.5, 0.5, 2.0, np.nan]),
        r_min=0.0,
        r_max=10.0,
        method="linear",
    )
    assert radii[0] == 0.0
    assert radii[1] == 5.0
    assert radii[2] == 10.0
    assert np.isnan(radii[3])


def test_scale_dot_radius_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="method"):
        scale_dot_radius([0.5], method="cubic")
    with pytest.raises(ValueError, match="r_max"):
        scale_dot_radius([0.5], r_min=3.0, r_max=2.0)


def test_standardize_by_gene_produces_zero_mean_unit_std():
    means = pd.DataFrame(
        {"G1": [1.0, 2.0, 3.0], "constant": [5.0, 5.0, 5.0]},
        index=["A", "B", "C"],
    )
    z = standardize_by_gene(means, clip=None)

    assert z["G1"].mean() == pytest.approx(0.0, abs=1e-12)
    assert z["G1"].std() == pytest.approx(1.0)
    assert z["constant"].isna().all()
    assert z.index.tolist() == ["A", "B", "C"]


def test_standardize_by_gene_clips_extreme_values():
    means = pd.DataFrame({"G1": [0.0, 1.0, 2.0, 100.0]})
    z = standardize_by_gene(means, clip=1.2)
    assert z["G1"].max() <= 1.2
    assert z["G1"].min() >= -1.2


def test_standardize_by_group_standardizes_each_row():
    means = pd.DataFrame(
        {"G1": [0.0, 1.0], "G2": [10.0, 11.0], "G3": [20.0, 21.0]},
        index=["A", "B"],
    )
    z = standardize_by_group(means, clip=None)

    assert np.allclose(z.mean(axis=1), 0.0, atol=1e-12)
    assert np.allclose(z.std(axis=1, ddof=1), 1.0)
    assert z.columns.tolist() == ["G1", "G2", "G3"]


def test_standardization_rejects_non_numeric_frames():
    frame = pd.DataFrame([["a", 1.0]], columns=["G1", "G2"])
    with pytest.raises(TypeError, match="numeric"):
        standardize_by_gene(frame)
