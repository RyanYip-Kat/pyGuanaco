import json

import numpy as np
import pandas as pd
import pytest

from pyguanaco.stats.inline import (
    StatResult,
    format_p_value,
    pairwise_tests,
    run_test,
)


def test_two_group_mode1_uses_mann_whitney():
    result = run_test(
        [1, 2, 3, 4, 10, 11, 12, 13],
        ["A", "A", "A", "A", "B", "B", "B", "B"],
    )

    assert result.mode == "mode1"
    assert result.test == "Mann-Whitney U"
    assert result.comparison == ("A", "B")
    assert result.pvalue < 0.1
    assert result.pvalue_corrected == result.pvalue
    assert result.effect_size == pytest.approx(-1.0)
    assert result.n_obs == 8
    assert result.pseudo_bulk is False


def test_multi_group_mode1_uses_kruskal_wallis():
    result = run_test(
        [1, 2, 3, 10, 11, 12, 20, 21, 22],
        ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
    )

    assert result.test == "Kruskal-Wallis"
    assert result.pvalue < 0.05
    assert result.effect_size is not None and 0.0 <= result.effect_size <= 1.0
    assert result.comparison is None


def test_mode1_requires_at_least_two_groups():
    with pytest.raises(ValueError, match="at least two groups"):
        run_test([1, 2, 3], ["A", "A", "A"])


def test_pseudo_bulk_marked_and_reduces_to_samples():
    result = run_test(
        [1, 2, 3, 8, 9, 10],
        ["A", "A", "A", "B", "B", "B"],
        sample_id=["s1", "s1", "s2", "s3", "s3", "s4"],
        pseudo_bulk=True,
    )

    assert result.pseudo_bulk is True
    assert result.metadata["n_samples"] == 4
    assert result.metadata["n_cells"] == 6
    assert result.n_obs == 4


def test_pseudo_bulk_validates_sample_id_and_nesting():
    with pytest.raises(ValueError, match="sample_id"):
        run_test([1, 2, 3, 4], ["A", "A", "B", "B"], pseudo_bulk=True)
    with pytest.raises(ValueError, match="multiple groups"):
        run_test(
            [1, 2, 3, 4],
            ["A", "B", "A", "B"],
            sample_id=["s1", "s1", "s2", "s3"],
            pseudo_bulk=True,
        )


def test_pseudo_bulk_filters_missing_values_in_lockstep():
    result = run_test(
        [1, np.nan, 2, 8, 9, np.nan],
        ["A", "A", "A", "B", "B", "B"],
        sample_id=["s1", "s1", "s2", "s3", "s3", "s4"],
        pseudo_bulk=True,
    )
    assert result.pseudo_bulk is True
    assert result.metadata["n_samples"] == 3
    assert result.metadata["n_cells"] == 4


def test_mode2_returns_independent_facet_results_with_correction():
    result = run_test(
        [1, 2, 3, 7, 8, 9, 2, 3, 4, 10, 11, 12],
        ["A", "A", "A", "B", "B", "B"] * 2,
        facet=["F1"] * 6 + ["F2"] * 6,
        mode="mode2",
        correction="holm",
    )

    assert result.mode == "mode2"
    assert [facet.metadata["facet"] for facet in result.facets] == ["F1", "F2"]
    assert all(facet.test == "Mann-Whitney U" for facet in result.facets)
    assert all(
        facet.pvalue_corrected is not None and facet.pvalue_corrected >= facet.pvalue
        for facet in result.facets
    )


def test_pairwise_tests_returns_all_pairs_with_adjusted_pvalues():
    values = [1, 2, 3, 4, 8, 9, 15, 16, 17]
    groups = ["A"] * 3 + ["B"] * 3 + ["C"] * 3

    results = pairwise_tests(values, groups, group_order=["C", "B", "A"], correction="holm")

    assert [result.comparison for result in results] == [
        ("C", "B"),
        ("C", "A"),
        ("B", "A"),
    ]
    assert all(result.test == "Mann-Whitney U" for result in results)
    assert all(result.pvalue_corrected >= result.pvalue - 1e-12 for result in results)


def test_mode3_fits_linear_model_from_formula():
    data = pd.DataFrame(
        {
            "expression": [1.0, 2.1, 3.2, 7.0, 8.2, 9.1, 2.0, 3.1, 4.0],
            "group": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
            "batch": [0, 1, 0, 1, 0, 1, 0, 1, 1],
        }
    )
    result = run_test(
        data=data,
        formula="expression ~ C(group) + batch",
        mode="mode3",
    )

    assert result.test == "OLS"
    assert result.formula == "expression ~ C(group) + batch"
    assert result.params
    assert result.pvalues
    assert result.effect_size is not None and 0.9 < result.effect_size <= 1.0
    assert "r_squared" in result.metadata


def test_mode3_can_build_formula_from_arrays_and_covariates():
    values = [1.0, 2.1, 3.2, 7.0, 8.2, 9.1]
    groups = ["A", "A", "A", "B", "B", "B"]
    covariates = pd.DataFrame({"batch": [0, 1, 0, 1, 0, 1]})

    result = run_test(
        values,
        groups,
        covariates=covariates,
        mode="mode3",
    )

    assert result.formula is not None
    assert "expression ~ C(group)" in result.formula
    assert "batch" in result.formula


def test_mode3_can_add_covariates_to_supplied_dataframe():
    data = pd.DataFrame(
        {
            "expr": [1.0, 2.1, 3.2, 7.0, 8.2, 9.1],
            "group": ["A", "A", "A", "B", "B", "B"],
        }
    )
    covariates = pd.DataFrame({"batch": [0, 1, 0, 1, 0, 1]})

    result = run_test(
        values="expr",
        groups="group",
        data=data,
        covariates=covariates,
        mode="mode3",
    )
    assert result.formula == "expr ~ C(group) + batch"


def test_mode4_fits_mixed_effect_model_and_requires_random_effect():
    rng = np.random.default_rng(4)
    n = 18
    group = np.repeat(["A", "B", "C"], 6)
    batch = np.tile(np.repeat(["b1", "b2"], 3), 3)
    group_effect = pd.Series(group).map({"A": 0.0, "B": 3.0, "C": 6.0}).to_numpy()
    batch_effect = pd.Series(batch).map({"b1": -1.0, "b2": 1.0}).to_numpy()
    data = pd.DataFrame(
        {
            "expression": group_effect + batch_effect + rng.normal(scale=0.5, size=n),
            "group": group,
            "batch": batch,
        }
    )
    result = run_test(
        data=data,
        formula="expression ~ C(group) + (1|batch)",
        mode="mode4",
    )

    assert result.test == "MixedLM"
    assert result.metadata["random_effect"] == "batch"
    assert result.params
    with pytest.raises(ValueError, match="random effect"):
        run_test(
            data=data,
            formula="expression ~ C(group)",
            mode="mode4",
        )


def test_mode4_generated_formula_keeps_random_effect_out_of_fixed_terms():
    rng = np.random.default_rng(9)
    group = np.repeat(["A", "B"], 9)
    batch = np.tile(np.repeat(["b1", "b2", "b3"], 3), 2)
    values = (
        pd.Series(group).map({"A": 0.0, "B": 3.0}).to_numpy()
        + pd.Series(batch).map({"b1": -0.5, "b2": 0.0, "b3": 0.5}).to_numpy()
        + rng.normal(scale=0.2, size=18)
    )

    result = run_test(
        values,
        group,
        covariates=pd.DataFrame({"batch": batch}),
        mode="mode4",
        random_effect="batch",
    )

    assert result.formula == "expression ~ C(group) + (1|batch)"


def test_stat_result_serializes_to_json_without_numpy_leaks():
    result = run_test([1, 2, 3, 7, 8, 9], ["A", "A", "A", "B", "B", "B"])
    payload = json.dumps(result.to_dict(), allow_nan=False)
    decoded = json.loads(payload)

    assert decoded["mode"] == "mode1"
    assert decoded["comparison"] == ["A", "B"]
    assert isinstance(result, StatResult)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.23e-6, "p = 1.23e-06"),
        (0.01234, "p = 0.012"),
        (0.25, "p = 0.250"),
        (None, "p = NA"),
    ],
)
def test_format_p_value(value, expected):
    assert format_p_value(value) == expected


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        run_test([1, 2], ["A", "B"], mode="mode9")
