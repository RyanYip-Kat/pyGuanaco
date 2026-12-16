"""Auditable inline statistical analyses for pyGuanaco plots."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


@dataclass
class StatResult:
    """Machine-readable statistical result attached to plots and reports."""

    mode: str
    test: str
    statistic: float | None = None
    pvalue: float | None = None
    pvalue_corrected: float | None = None
    effect_size: float | None = None
    formula: str | None = None
    params: dict[str, float | None] = field(default_factory=dict)
    pvalues: dict[str, float | None] = field(default_factory=dict)
    comparison: tuple[Any, Any] | None = None
    n_obs: int | None = None
    pseudo_bulk: bool = False
    facets: list[StatResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "mode": self.mode,
                "test": self.test,
                "statistic": self.statistic,
                "pvalue": self.pvalue,
                "pvalue_corrected": self.pvalue_corrected,
                "effect_size": self.effect_size,
                "formula": self.formula,
                "params": self.params,
                "pvalues": self.pvalues,
                "comparison": self.comparison,
                "n_obs": self.n_obs,
                "pseudo_bulk": self.pseudo_bulk,
                "facets": [facet.to_dict() for facet in self.facets],
                "metadata": self.metadata,
            }
        )


def run_test(
    values: Any = None,
    groups: Any = None,
    *,
    mode: str = "mode1",
    facet: Any = None,
    sample_id: Any = None,
    pseudo_bulk: bool = False,
    data: pd.DataFrame | None = None,
    formula: str | None = None,
    covariates: pd.DataFrame | dict[str, Any] | None = None,
    group_col: str | None = None,
    facet_col: str | None = None,
    random_effect: str | None = None,
    correction: str = "holm",
) -> StatResult:
    """Run one of the four GUANACO-compatible inline statistical modes."""
    if mode not in {"mode1", "mode2", "mode3", "mode4"}:
        raise ValueError(f"Unknown statistics mode: {mode!r}")

    if mode == "mode1":
        value_values, group_values, sample_values = _resolve_vectors(
            values,
            groups,
            sample_id=sample_id,
            data=data,
            group_col=group_col,
        )
        return _run_mode1(
            value_values,
            group_values,
            sample_id=sample_values,
            pseudo_bulk=pseudo_bulk,
        )

    if mode == "mode2":
        value_values, group_values, sample_values = _resolve_vectors(
            values,
            groups,
            sample_id=sample_id,
            data=data,
            group_col=group_col,
        )
        facet_values = _resolve_optional_vector(facet, data=data, column=facet_col)
        if facet_values is None:
            raise ValueError("mode2 requires facet values or facet_col")
        return _run_mode2(
            value_values,
            group_values,
            facet_values,
            sample_id=sample_values,
            pseudo_bulk=pseudo_bulk,
            correction=correction,
        )

    return _run_model(
        values,
        groups,
        mode=mode,
        data=data,
        formula=formula,
        covariates=covariates,
        group_col=group_col,
        random_effect=random_effect,
    )


def pairwise_tests(
    values: Any,
    groups: Any,
    *,
    group_order: list[Any] | None = None,
    sample_id: Any = None,
    pseudo_bulk: bool = False,
    correction: str = "holm",
) -> list[StatResult]:
    """Perform all-pairs Mann-Whitney tests with multiple-testing correction."""
    values_array, groups_array, samples = _clean_analysis_vectors(
        values, groups, sample_id=sample_id
    )

    original_levels = _ordered_levels(groups, groups_array)
    if pseudo_bulk:
        if samples is None:
            raise ValueError("pseudo_bulk=True requires sample_id")
        values_array, groups_array, _ = _apply_pseudobulk(
            values_array, groups_array, samples
        )
    else:
        samples = None

    levels = [level for level in original_levels if level in set(groups_array.tolist())]
    if group_order is not None:
        levels = list(group_order)
        if len(set(levels)) != len(levels):
            raise ValueError("group_order contains duplicate labels")
        unknown = [level for level in levels if level not in set(groups_array.tolist())]
        if unknown:
            raise ValueError(f"Unknown group labels in group_order: {unknown}")
    if len(levels) < 2:
        raise ValueError("pairwise_tests requires at least two groups")

    results: list[StatResult] = []
    for first, second in itertools.combinations(levels, 2):
        first_values = values_array[groups_array == first]
        second_values = values_array[groups_array == second]
        result = _mann_whitney_result(first_values, second_values, first, second)
        results.append(result)

    adjusted = _adjust_pvalues([result.pvalue for result in results], correction)
    for result, corrected in zip(results, adjusted):
        result.pvalue_corrected = corrected
        result.metadata["correction"] = correction
    return results


def format_p_value(value: float | None) -> str:
    """Format a p-value for compact inline figure annotations."""
    if value is None or not math.isfinite(float(value)):
        return "p = NA"
    numeric = float(value)
    if numeric < 1e-4:
        return f"p = {numeric:.2e}"
    return f"p = {numeric:.3f}"


def _run_mode1(
    values: Any,
    groups: Any,
    *,
    sample_id: Any = None,
    pseudo_bulk: bool = False,
) -> StatResult:
    values_array, groups_array, sample_array = _clean_analysis_vectors(
        values, groups, sample_id=sample_id
    )
    original_levels = _ordered_levels(groups, groups_array)
    metadata: dict[str, Any] = {"n_cells": int(values_array.size)}

    if pseudo_bulk:
        if sample_array is None:
            raise ValueError("pseudo_bulk=True requires sample_id")
        values_array, groups_array, bulk_meta = _apply_pseudobulk(
            values_array, groups_array, sample_array
        )
        metadata.update(bulk_meta)

    levels = [level for level in original_levels if level in set(groups_array.tolist())]
    if len(levels) < 2:
        raise ValueError("mode1 requires at least two groups")

    group_sizes = {
        str(level): int(np.sum(groups_array == level)) for level in levels
    }
    metadata["group_sizes"] = group_sizes
    if len(levels) == 2:
        result = _mann_whitney_result(
            values_array[groups_array == levels[0]],
            values_array[groups_array == levels[1]],
            levels[0],
            levels[1],
        )
        result.n_obs = int(values_array.size)
        result.pseudo_bulk = pseudo_bulk
        result.metadata.update(metadata)
        return result

    samples = [values_array[groups_array == level] for level in levels]
    statistic, pvalue = stats.kruskal(*samples)
    n_total = int(values_array.size)
    n_groups = len(levels)
    epsilon_squared = (
        (float(statistic) - n_groups + 1.0) / (n_total - n_groups)
        if n_total > n_groups
        else np.nan
    )
    pvalue_float = _optional_float(pvalue)
    return StatResult(
        mode="mode1",
        test="Kruskal-Wallis",
        statistic=_optional_float(statistic),
        pvalue=pvalue_float,
        pvalue_corrected=pvalue_float,
        effect_size=(
            float(np.clip(epsilon_squared, 0.0, 1.0))
            if math.isfinite(epsilon_squared)
            else None
        ),
        n_obs=n_total,
        pseudo_bulk=pseudo_bulk,
        metadata=metadata,
    )


def _run_mode2(
    values: Any,
    groups: Any,
    facet: Any,
    *,
    sample_id: Any = None,
    pseudo_bulk: bool = False,
    correction: str = "holm",
) -> StatResult:
    value_array = np.asarray(values, dtype=float).ravel()
    group_array = np.asarray(groups, dtype=object).ravel()
    facet_array = np.asarray(facet, dtype=object).ravel()
    if not (value_array.size == group_array.size == facet_array.size):
        raise ValueError("values, groups, and facet must have the same length")

    sample_array = None if sample_id is None else np.asarray(sample_id, dtype=object).ravel()
    if sample_array is not None and sample_array.size != value_array.size:
        raise ValueError("sample_id and values must have the same length")

    valid = np.isfinite(value_array) & ~pd.isna(group_array) & ~pd.isna(facet_array)
    if sample_array is not None:
        valid &= ~pd.isna(sample_array)
    value_array = value_array[valid]
    group_array = group_array[valid]
    facet_array = facet_array[valid]
    if sample_array is not None:
        sample_array = sample_array[valid]

    facets = _ordered_levels(facet, facet_array)
    results: list[StatResult] = []
    for facet_value in facets:
        mask = facet_array == facet_value
        result = _run_mode1(
            value_array[mask],
            group_array[mask],
            sample_id=None if sample_array is None else sample_array[mask],
            pseudo_bulk=pseudo_bulk,
        )
        result.metadata["facet"] = facet_value
        results.append(result)

    adjusted = _adjust_pvalues([result.pvalue for result in results], correction)
    for result, corrected in zip(results, adjusted):
        result.pvalue_corrected = corrected
        result.metadata["correction"] = correction
    return StatResult(
        mode="mode2",
        test="Faceted mode1",
        n_obs=int(value_array.size),
        pseudo_bulk=pseudo_bulk,
        facets=results,
        metadata={"correction": correction},
    )


def _run_model(
    values: Any,
    groups: Any,
    *,
    mode: str,
    data: pd.DataFrame | None,
    formula: str | None,
    covariates: pd.DataFrame | dict[str, Any] | None,
    group_col: str | None,
    random_effect: str | None,
) -> StatResult:
    frame, model_formula = _prepare_model_frame(
        values,
        groups,
        data=data,
        formula=formula,
        covariates=covariates,
        group_col=group_col,
        random_effect=random_effect,
    )
    if model_formula is None:
        raise ValueError(f"{mode} requires formula or values/groups inputs")

    clean = frame.dropna().copy()
    if clean.empty:
        raise ValueError("No complete observations remain for model fitting")

    if mode == "mode3":
        fit = smf.ols(model_formula, data=clean).fit()
        overall_p = _optional_float(fit.f_pvalue)
        return StatResult(
            mode="mode3",
            test="OLS",
            statistic=_optional_float(fit.fvalue),
            pvalue=overall_p,
            pvalue_corrected=overall_p,
            effect_size=_optional_float(fit.rsquared),
            formula=model_formula,
            params=_series_to_float_dict(fit.params),
            pvalues=_series_to_float_dict(fit.pvalues),
            n_obs=int(fit.nobs),
            metadata={
                "r_squared": _optional_float(fit.rsquared),
                "adj_r_squared": _optional_float(fit.rsquared_adj),
                "df_resid": _optional_float(fit.df_resid),
            },
        )

    random_match = re.search(r"\(\s*1\s*\|\s*([^()]+?)\s*\)", model_formula)
    formula_random = random_match.group(1).strip() if random_match else None
    if formula_random and random_effect and formula_random != random_effect:
        raise ValueError(
            f"Conflicting random effects: formula has {formula_random!r}, "
            f"argument has {random_effect!r}"
        )
    random_name = formula_random or random_effect
    if random_name is None:
        raise ValueError("mode4 requires a random effect such as (1|sample)")
    if random_name not in clean.columns:
        raise KeyError(f"Random-effect column {random_name!r} not found in model data")

    fixed_formula = (
        model_formula[: random_match.start()] + model_formula[random_match.end() :]
        if random_match
        else model_formula
    )
    fixed_formula = re.sub(r"\+\s*$", "", fixed_formula.strip())
    fixed_formula = re.sub(r"\+\s*\+", "+", fixed_formula)
    display_formula = model_formula
    if formula_random is None:
        display_formula = f"{fixed_formula} + (1|{random_name})"

    model = smf.mixedlm(fixed_formula, clean, groups=clean[random_name])
    fit = model.fit()
    return StatResult(
        mode="mode4",
        test="MixedLM",
        statistic=_optional_float(getattr(fit, "llf", None)),
        formula=display_formula,
        params=_series_to_float_dict(fit.params),
        pvalues=_series_to_float_dict(fit.pvalues),
        n_obs=int(fit.nobs),
        metadata={
            "random_effect": random_name,
            "converged": bool(getattr(fit, "converged", True)),
            "log_likelihood": _optional_float(getattr(fit, "llf", None)),
        },
    )


def _prepare_model_frame(
    values: Any,
    groups: Any,
    *,
    data: pd.DataFrame | None,
    formula: str | None,
    covariates: pd.DataFrame | dict[str, Any] | None,
    group_col: str | None,
    random_effect: str | None,
) -> tuple[pd.DataFrame, str | None]:
    if data is not None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        frame = data.copy()
        if formula is not None:
            return frame, formula
        if groups is None:
            raise ValueError("formula or groups is required when data is supplied")
        if isinstance(groups, str):
            group_name = groups
            if group_name not in frame:
                raise KeyError(f"Group column {group_name!r} not found in data")
        else:
            group_name = group_col or "group"
            array = np.asarray(groups)
            if array.shape[0] != len(frame):
                raise ValueError("groups length must match data")
            frame[group_name] = array
        value_name = "expression"
        if isinstance(values, str) and values in frame:
            value_name = values
        elif values is not None:
            value_array = np.asarray(values, dtype=float)
            if value_array.shape[0] != len(frame):
                raise ValueError("values length must match data")
            frame[value_name] = value_array
        cov_frame = _coerce_covariates(
            covariates,
            len(frame),
            reserved={value_name, group_name},
        )
        for column in cov_frame.columns:
            frame[column] = cov_frame[column].to_numpy()
        terms = [_categorical_formula_term(group_name)]
        terms.extend(
            _covariate_formula_terms(
                frame,
                cov_frame,
                exclude={random_effect} if random_effect else None,
            )
        )
        if random_effect is not None:
            terms.append(f"(1|{random_effect})")
        return frame, f"{value_name} ~ {' + '.join(terms)}"

    if values is None or groups is None:
        raise ValueError("mode3/mode4 requires data with formula, or values and groups")
    value_array = np.asarray(values, dtype=float).ravel()
    group_array = np.asarray(groups, dtype=object).ravel()
    if value_array.size != group_array.size:
        raise ValueError("values and groups must have the same length")
    group_name = group_col or "group"
    frame = pd.DataFrame({"expression": value_array, group_name: group_array})

    cov_frame = _coerce_covariates(covariates, len(frame), reserved={"expression", group_name})
    for column in cov_frame.columns:
        frame[column] = cov_frame[column].to_numpy()

    if formula is None:
        terms = [_categorical_formula_term(group_name)]
        for column in cov_frame.columns:
            if random_effect is not None and column == random_effect:
                continue
            if pd.api.types.is_numeric_dtype(cov_frame[column].dtype) and not pd.api.types.is_bool_dtype(
                cov_frame[column].dtype
            ):
                terms.append(_quote_formula_column(column))
            else:
                terms.append(_categorical_formula_term(column))
        if random_effect is not None:
            terms.append(f"(1|{random_effect})")
        formula = f"expression ~ {' + '.join(terms)}"
    return frame, formula


def _coerce_covariates(
    covariates: pd.DataFrame | dict[str, Any] | None,
    n_rows: int,
    *,
    reserved: set[str],
) -> pd.DataFrame:
    if covariates is None:
        return pd.DataFrame(index=range(n_rows))
    if isinstance(covariates, dict):
        frame = pd.DataFrame(covariates)
    elif isinstance(covariates, pd.DataFrame):
        frame = covariates.copy()
    else:
        array = np.asarray(covariates)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        frame = pd.DataFrame(array, columns=[f"cov_{i}" for i in range(array.shape[1])])
    if len(frame) != n_rows:
        raise ValueError("covariates length must match values")

    renames: dict[str, str] = {}
    for index, column in enumerate(frame.columns):
        name = str(column)
        if name in reserved or not name.isidentifier():
            renames[column] = f"cov_{index}"
    if renames:
        frame = frame.rename(columns=renames)
    return frame.reset_index(drop=True)


def _covariate_formula_terms(
    frame: pd.DataFrame,
    covariates: pd.DataFrame | dict[str, Any] | None,
    *,
    exclude: set[str] | None = None,
) -> list[str]:
    if covariates is None:
        return []
    if isinstance(covariates, dict):
        columns = list(covariates)
    elif isinstance(covariates, pd.DataFrame):
        columns = list(covariates.columns)
    else:
        return []
    terms: list[str] = []
    for column in columns:
        if exclude is not None and str(column) in exclude:
            continue
        if column not in frame:
            raise KeyError(f"Covariate {column!r} was not added to data")
        if pd.api.types.is_numeric_dtype(frame[column].dtype) and not pd.api.types.is_bool_dtype(
            frame[column].dtype
        ):
            terms.append(_quote_formula_column(str(column)))
        else:
            terms.append(_categorical_formula_term(str(column)))
    return terms


def _categorical_formula_term(column: str) -> str:
    return f"C({_quote_formula_column(column)})"


def _quote_formula_column(column: str) -> str:
    if column.isidentifier():
        return column
    return f"Q({column!r})"


def _clean_analysis_vectors(
    values: Any,
    groups: Any,
    *,
    sample_id: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if values is None or groups is None:
        raise ValueError("values and groups are required")
    value_array = np.asarray(values, dtype=float).ravel()
    group_array = np.asarray(groups, dtype=object).ravel()
    if value_array.size != group_array.size:
        raise ValueError("values and groups must have the same length")
    valid = np.isfinite(value_array) & ~pd.isna(group_array)
    sample_array: np.ndarray | None = None
    if sample_id is not None:
        sample_array = np.asarray(sample_id, dtype=object).ravel()
        if sample_array.size != value_array.size:
            raise ValueError("sample_id and values must have the same length")
        valid &= ~pd.isna(sample_array)
    return (
        value_array[valid],
        group_array[valid],
        None if sample_array is None else sample_array[valid],
    )


def _ordered_levels(original: Any, observed: np.ndarray) -> list[Any]:
    series = original if isinstance(original, pd.Series) else pd.Series(original)
    observed_set = set(observed.tolist())
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [level for level in series.cat.categories if level in observed_set]
    return list(pd.unique(pd.Series(observed).dropna()))


def _apply_pseudobulk(
    values: np.ndarray,
    groups: np.ndarray,
    sample_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    frame = pd.DataFrame(
        {"value": values, "group": groups, "sample_id": sample_id}
    )
    if frame["sample_id"].isna().any():
        raise ValueError("sample_id contains missing values")
    group_counts = frame.groupby("sample_id", sort=False)["group"].nunique(dropna=False)
    if (group_counts > 1).any():
        bad = group_counts[group_counts > 1].index.tolist()
        raise ValueError(
            f"Samples belong to multiple groups: {', '.join(map(str, bad[:5]))}"
        )
    aggregated = (
        frame.groupby("sample_id", sort=False)
        .agg(value=("value", "mean"), group=("group", "first"))
        .reset_index()
    )
    return (
        aggregated["value"].to_numpy(dtype=float),
        aggregated["group"].to_numpy(dtype=object),
        {
            "n_samples": len(aggregated),
            "n_cells": len(frame),
        },
    )


def _mann_whitney_result(
    first_values: np.ndarray,
    second_values: np.ndarray,
    first_label: Any,
    second_label: Any,
) -> StatResult:
    statistic, pvalue = stats.mannwhitneyu(
        first_values, second_values, alternative="two-sided"
    )
    product = len(first_values) * len(second_values)
    rank_biserial = (
        2.0 * float(statistic) / product - 1.0 if product else np.nan
    )
    pvalue_float = _optional_float(pvalue)
    return StatResult(
        mode="mode1",
        test="Mann-Whitney U",
        statistic=_optional_float(statistic),
        pvalue=pvalue_float,
        pvalue_corrected=pvalue_float,
        effect_size=(
            float(np.clip(rank_biserial, -1.0, 1.0))
            if math.isfinite(rank_biserial)
            else None
        ),
        comparison=(first_label, second_label),
        n_obs=int(first_values.size + second_values.size),
        metadata={
            "group_sizes": {
                str(first_label): int(first_values.size),
                str(second_label): int(second_values.size),
            }
        },
    )


def _adjust_pvalues(
    pvalues: list[float | None],
    correction: str,
) -> list[float | None]:
    normalized = (correction or "none").lower()
    if normalized in {"none", "raw", "uncorrected"}:
        return list(pvalues)
    valid_indices = [
        index
        for index, value in enumerate(pvalues)
        if value is not None and math.isfinite(float(value))
    ]
    if not valid_indices:
        return list(pvalues)
    try:
        adjusted = multipletests(
            [float(pvalues[index]) for index in valid_indices],
            method=normalized,
        )[1]
    except ValueError as error:
        raise ValueError(f"Unknown multiple-testing correction: {correction!r}") from error
    output = list(pvalues)
    for index, value in zip(valid_indices, adjusted):
        output[index] = float(value)
    return output


def _resolve_vectors(
    values: Any,
    groups: Any,
    *,
    sample_id: Any,
    data: pd.DataFrame | None,
    group_col: str | None,
) -> tuple[Any, Any, Any]:
    if data is not None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if isinstance(values, str):
            if values not in data:
                raise KeyError(f"Value column {values!r} not found in data")
            values = data[values]
        if groups is None and group_col is not None:
            groups = data[group_col]
        elif isinstance(groups, str):
            if groups not in data:
                raise KeyError(f"Group column {groups!r} not found in data")
            groups = data[groups]
        if isinstance(sample_id, str):
            if sample_id not in data:
                raise KeyError(f"Sample column {sample_id!r} not found in data")
            sample_id = data[sample_id]
    return values, groups, sample_id


def _resolve_optional_vector(
    value: Any,
    *,
    data: pd.DataFrame | None,
    column: str | None,
) -> Any:
    if value is None and data is not None and column is not None:
        if column not in data:
            raise KeyError(f"Column {column!r} not found in data")
        return data[column]
    if isinstance(value, str) and data is not None and value in data:
        return data[value]
    return value


def _series_to_float_dict(series: pd.Series) -> dict[str, float | None]:
    return {str(name): _optional_float(value) for name, value in series.items()}


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, StatResult):
        return value.to_dict()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (pd.Series, pd.Index)):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value):
        return None
    return str(value)
