"""Shared cell selections for coordinated pyGuanaco views."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


class CellSelection:
    """Immutable selection of cells shared across plotting functions.

    Cells may be identified by observation names or by integer positions in the
    target object's cell order. Name-based selections remain stable when the same
    cells are exposed in a different order.
    """

    __slots__ = ("_cells", "_kind", "_label", "_mask")

    def __init__(
        self,
        cells: Sequence[str | int],
        *,
        label: str | None = None,
    ) -> None:
        values = list(cells)
        if not values:
            self._kind = "positions"
            self._cells = ()
            self._mask = None
        elif all(isinstance(value, (bool, np.bool_)) for value in values):
            mask = np.asarray(values, dtype=bool)
            self._kind = "mask"
            self._cells = None
            self._mask = tuple(bool(item) for item in mask)
        elif all(isinstance(value, (str, np.str_)) for value in values):
            self._kind = "names"
            self._cells = tuple(str(value) for value in values)
            self._mask = None
        elif all(
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            for value in values
        ):
            positions = tuple(int(value) for value in values)
            if any(position < 0 for position in positions):
                raise ValueError("Cell positions must be non-negative")
            self._kind = "positions"
            self._cells = positions
            self._mask = None
        else:
            raise TypeError("cells must be either all strings or all integers")

        self._label = label

    @classmethod
    def from_mask(
        cls,
        mask: Sequence[bool] | np.ndarray,
        *,
        obs_names: Sequence[Any] | pd.Index | None = None,
        label: str | None = None,
    ) -> CellSelection:
        """Create a selection from a boolean mask.

        When ``obs_names`` is supplied, names are stored so the selection can be
        reused against reordered views of the same cells.
        """
        array = np.asarray(mask)
        if array.ndim != 1 or array.dtype != np.bool_:
            raise TypeError("mask must be a one-dimensional boolean array")
        if obs_names is None:
            return cls(array.tolist(), label=label)

        names = pd.Index(obs_names)
        if len(names) != len(array):
            raise ValueError(
                f"mask length ({len(array)}) must match obs_names length ({len(names)})"
            )
        if not names.is_unique:
            raise ValueError("obs_names must be unique when creating a named selection")
        return cls(names[array].tolist(), label=label)

    @property
    def label(self) -> str | None:
        return self._label

    @property
    def kind(self) -> str:
        return self._kind

    def __len__(self) -> int:
        if self._kind == "mask":
            return sum(self._mask or ())
        return len(self._cells or ())

    def __repr__(self) -> str:
        return (
            f"CellSelection(kind={self._kind!r}, n_selected={len(self)}, "
            f"label={self._label!r})"
        )

    def mask_for(self, target: Any) -> np.ndarray:
        """Return a boolean mask aligned to ``target``."""
        obs_names = _coerce_obs_names(target)
        n_obs = len(obs_names)

        if self._kind == "mask":
            mask_values = np.asarray(self._mask, dtype=bool)
            if len(mask_values) != n_obs:
                raise ValueError(
                    f"Selection contains {len(mask_values)} cells but target has {n_obs}"
                )
            return mask_values.copy()

        mask = np.zeros(n_obs, dtype=bool)
        if self._kind == "positions":
            positions = np.asarray(self._cells, dtype=np.int64)
            if positions.size == 0:
                return mask
            if positions.max(initial=-1) >= n_obs:
                raise IndexError(
                    f"Selection position {int(positions.max())} is outside target with {n_obs} cells"
                )
            mask[positions] = True
            return mask

        if not obs_names.is_unique:
            raise ValueError("Target observation names must be unique for name-based selection")
        requested = list(self._cells or ())
        lookup = {name: position for position, name in enumerate(obs_names)}
        missing = [name for name in requested if name not in lookup]
        if missing:
            preview = ", ".join(repr(name) for name in missing[:5])
            suffix = "..." if len(missing) > 5 else ""
            raise KeyError(f"Selected cells not found in target: {preview}{suffix}")
        mask[[lookup[name] for name in requested]] = True
        return mask


def _coerce_obs_names(target: Any) -> pd.Index:
    if hasattr(target, "obs_names"):
        names = target.obs_names
        return names if isinstance(names, pd.Index) else pd.Index(names)
    if hasattr(target, "obs") and hasattr(target.obs, "index"):
        return target.obs.index
    if isinstance(target, pd.DataFrame):
        return target.index
    if isinstance(target, pd.Index):
        return target
    return pd.Index(target)
