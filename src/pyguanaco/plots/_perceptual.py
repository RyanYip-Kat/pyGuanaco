"""Perception-aware transforms shared by plotting primitives."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def scale_dot_radius(
    fraction: np.ndarray | list[float],
    r_min: float = 2.0,
    r_max: float = 14.0,
    method: Literal["linear", "sqrt", "log1p"] = "sqrt",
) -> np.ndarray:
    """Map detection fractions in ``[0, 1]`` to point radii in pixels."""
    if method not in {"linear", "sqrt", "log1p"}:
        raise ValueError(f"Unknown dot scaling method: {method!r}")
    if r_min < 0 or r_max < 0:
        raise ValueError("r_min and r_max must be non-negative")
    if r_max < r_min:
        raise ValueError("r_max must be greater than or equal to r_min")

    values = np.asarray(fraction, dtype=float)
    clipped = np.clip(values, 0.0, 1.0)
    if method == "linear":
        scaled = clipped
    elif method == "sqrt":
        scaled = np.sqrt(clipped)
    else:
        scaled = np.log1p(clipped) / np.log(2.0)
    return r_min + (r_max - r_min) * scaled


def standardize_by_gene(
    group_means: pd.DataFrame,
    clip: float | None = 2.5,
) -> pd.DataFrame:
    """Z-score each gene across groups and optionally clip extreme values."""
    _validate_numeric_frame(group_means)
    mean = group_means.mean(axis=0)
    std = group_means.std(axis=0, ddof=1).replace(0.0, np.nan)
    zscores = (group_means - mean) / std
    return _clip_frame(zscores, clip)


def standardize_by_group(
    group_means: pd.DataFrame,
    clip: float | None = 2.5,
) -> pd.DataFrame:
    """Z-score each group across genes and optionally clip extreme values."""
    _validate_numeric_frame(group_means)
    mean = group_means.mean(axis=1)
    std = group_means.std(axis=1, ddof=1).replace(0.0, np.nan)
    zscores = group_means.sub(mean, axis=0).div(std, axis=0)
    return _clip_frame(zscores, clip)


def _validate_numeric_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Standardization requires a pandas DataFrame")
    if frame.shape[1] and not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise TypeError("Standardization requires numeric DataFrame columns")


def _clip_frame(frame: pd.DataFrame, clip: float | None) -> pd.DataFrame:
    if clip is None:
        return frame
    if clip < 0:
        raise ValueError("clip must be non-negative or None")
    return frame.clip(lower=-clip, upper=clip)
