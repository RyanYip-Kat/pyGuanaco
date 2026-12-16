"""Input validation utilities for pyArch.

Provides type-checking and validation decorators/functions that mirror
ArchR's .validInput() pattern in R/ValidationUtils.R, plus Python-style
exception types.
"""

from __future__ import annotations

from typing import Any, Sequence, get_args, get_origin


# ---- Custom Exceptions ----

class PyArchError(Exception):
    """Base exception for all pyArch errors."""
    pass


class ValidationError(PyArchError):
    """Raised when input validation fails."""
    pass


class ArrowFileError(PyArchError):
    """Raised when Arrow file operations fail."""
    pass


class DimensionError(PyArchError):
    """Raised when matrix/array dimensions do not match expectations."""
    pass


class GenomeAnnotationError(PyArchError):
    """Raised when genome annotation is missing or invalid."""
    pass


class NotFittedError(PyArchError):
    """Raised when a method requires pre-computed results that don't exist."""
    pass


# ---- Type validation helpers ----

def _type_name(tp: type | object) -> str:
    """Return a human-readable type name."""
    if hasattr(tp, "__name__"):
        return tp.__name__
    if hasattr(tp, "__class__"):
        return tp.__class__.__name__
    return str(tp)


def _is_valid_type(value: Any, valid: str) -> bool:
    """Check if a value matches a named type category.

    Mirrors ArchR's .validInput type dispatch.
    """
    valid_lower = valid.lower()

    if valid_lower == "character":
        return isinstance(value, str)
    if valid_lower == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if valid_lower == "numeric":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if valid_lower == "boolean":
        return isinstance(value, bool)
    if valid_lower == "list":
        return isinstance(value, (list, dict))
    if valid_lower in ("dataframe", "data.frame"):
        # We treat pandas DataFrame
        try:
            import pandas as pd
            return isinstance(value, pd.DataFrame)
        except ImportError:
            return False
    if valid_lower == "matrix":
        try:
            import scipy.sparse as sp
            import numpy as np
            return isinstance(value, (np.ndarray, sp.spmatrix))
        except ImportError:
            return hasattr(value, "shape") and hasattr(value, "ndim")
    if valid_lower in ("granges", "genomicranges"):
        try:
            import pyranges as pr
            return isinstance(value, pr.PyRanges)
        except ImportError:
            return False
    if valid_lower == "null":
        return value is None
    if valid_lower in ("annadata", "anndata"):
        try:
            import anndata
            return isinstance(value, anndata.AnnData)
        except ImportError:
            return False
    if valid_lower == "archrproj":
        # Detect ArchRProject — avoid circular import
        return hasattr(value, "arrow_files") and hasattr(value, "cell_col_data")
    if valid_lower == "parallelparam":
        return True  # Simplified — accept any parallel params

    return False


def valid_input(
    value: Any,
    name: str,
    valid: str | Sequence[str],
) -> None:
    """Validate an input parameter's type.

    This mirrors ArchR's `.validInput()` function. Raises `ValidationError`
    if the value does not match any of the valid types.

    Parameters
    ----------
    value : Any
        The value to validate.
    name : str
        Name of the parameter (for error messages).
    valid : str or sequence of str
        Acceptable type name(s). E.g. "character", "integer", "boolean",
        "null", "granges", "dataframe", or a list of these.

    Raises
    ------
    ValidationError
        If the value does not match any valid type.

    Examples
    --------
    >>> valid_input("hello", "my_param", "character")
    >>> valid_input(42, "n_iter", ["integer", "null"])
    >>> valid_input(None, "optional", ["character", "null"])
    """
    if isinstance(valid, str):
        valid_types = [valid]
    else:
        valid_types = list(valid)

    for vt in valid_types:
        if _is_valid_type(value, vt):
            return

    type_str = ", ".join(valid_types)
    actual_str = type(value).__name__
    raise ValidationError(
        f"Input '{name}' must be one of [{type_str}], "
        f"but got {actual_str} (value: {value!r})."
    )


def valid_not_none(value: Any, name: str) -> None:
    """Raise ValidationError if value is None."""
    if value is None:
        raise ValidationError(f"Input '{name}' must not be None.")


def valid_file_exists(path: str, name: str = "path") -> None:
    """Raise ValidationError if file does not exist."""
    import os
    if not os.path.exists(path):
        raise ValidationError(f"File for '{name}' does not exist: {path}")


# ---- Utility type check functions ----

def is_archr_project(obj: Any) -> bool:
    """Check if an object is an ArchRProject (duck-typing)."""
    return (
        hasattr(obj, "arrow_files")
        and hasattr(obj, "cell_col_data")
        and hasattr(obj, "sample_col_data")
    )


def is_sparse_matrix(obj: Any) -> bool:
    """Check if an object is a scipy sparse matrix."""
    try:
        from scipy import sparse
        return sparse.issparse(obj)
    except ImportError:
        return False
