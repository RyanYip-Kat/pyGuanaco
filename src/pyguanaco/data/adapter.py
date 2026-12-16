"""Unified AnnData and MuData adapter for pyGuanaco plotting primitives."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class SingleCellView:
    """The modality-agnostic data source consumed by every plotting function."""

    def __init__(
        self,
        data: Any,
        modality: str | None = None,
        embedding_key: str = "X_umap",
        *,
        peak_modality: str = "atac",
    ) -> None:
        self._data = data
        self._embedding_key = embedding_key
        self._peak_modality = peak_modality
        self._is_mudata = _looks_like_mudata(data)

        if self._is_mudata:
            mod_map = data.mod
            if modality is None:
                if "rna" in mod_map:
                    modality = "rna"
                elif len(mod_map) == 1:
                    modality = next(iter(mod_map))
                else:
                    raise ValueError(
                        "MuData contains multiple modalities; specify modality=..."
                    )
            if modality not in mod_map:
                available = ", ".join(sorted(str(key) for key in mod_map))
                raise KeyError(
                    f"Modality {modality!r} not found in MuData; available: {available}"
                )
            modality_data = mod_map[modality]
            root_obs = data.obs
            if getattr(modality_data, "n_obs", len(root_obs)) != len(root_obs):
                raise ValueError(
                    f"Modality {modality!r} has a different number of cells from root obs"
                )
            self._mod = modality_data
            self._obs = root_obs
            self._modality = modality
        else:
            if modality is not None:
                raise ValueError("modality is only applicable to MuData inputs")
            if not all(hasattr(data, attribute) for attribute in ("X", "obs", "var", "obsm")):
                raise TypeError("data must be an AnnData or MuData-compatible object")
            self._mod = data
            self._obs = data.obs
            self._modality = None

        self._expr_cache_key: tuple[str | None, tuple[str, ...]] | None = None
        self._expr_cache: Any = None
        self._var_lookup: dict[str, int] | None = None

    @property
    def data(self) -> Any:
        return self._data

    @property
    def modality(self) -> str | None:
        return self._modality

    @property
    def embedding_key(self) -> str:
        return self._embedding_key

    @property
    def n_obs(self) -> int:
        return len(self._obs)

    @property
    def obs(self) -> pd.DataFrame:
        return self._obs

    @property
    def obs_names(self) -> pd.Index:
        return self._obs.index

    @property
    def var_names(self) -> pd.Index:
        return self._mod.var_names

    @property
    def embedding(self) -> np.ndarray:
        root_obsm = getattr(self._data, "obsm", None)
        embedding: Any = None
        if root_obsm is not None and self._embedding_key in root_obsm:
            embedding = root_obsm[self._embedding_key]
        elif self._is_mudata and self._embedding_key in self._mod.obsm:
            embedding = self._mod.obsm[self._embedding_key]
        else:
            available = sorted(set(getattr(root_obsm, "keys", list)()))
            raise KeyError(
                f"Embedding {self._embedding_key!r} not found; available: {available}"
            )

        array = np.asarray(embedding)
        if array.ndim != 2 or array.shape != (self.n_obs, 2):
            raise ValueError(
                f"Embedding {self._embedding_key!r} must have shape ({self.n_obs}, 2), "
                f"got {array.shape}"
            )
        return array

    def expression(self, genes: str | Iterable[str]) -> Any:
        """Select only requested genes and return an AnnData view-backed matrix.

        The returned object has shape ``(n_cells, len(genes))``. Only the most
        recent gene subset is cached.
        """
        requested = [genes] if isinstance(genes, str) else list(genes)
        requested = [str(gene) for gene in requested]
        key = (self._modality, tuple(requested))
        if key == self._expr_cache_key and self._expr_cache is not None:
            return self._expr_cache

        positions = [self._resolve_var_position(gene) for gene in requested]
        result = self._mod[:, positions].X
        self._expr_cache_key = key
        self._expr_cache = result
        return result

    def clear_cache(self) -> None:
        """Drop the single cached gene-subset view."""
        self._expr_cache_key = None
        self._expr_cache = None

    def has_genome_track(self) -> bool:
        if self.genome_info() is not None:
            return True
        return self._is_mudata and self._peak_modality in self._data.mod

    def genome_info(self) -> dict[str, Any] | None:
        sources: list[Any] = []
        if self._is_mudata:
            sources.append(getattr(self._data, "uns", None))
            peak_mod = self._data.mod.get(self._peak_modality)
            if peak_mod is not None:
                sources.append(getattr(peak_mod, "uns", None))
        else:
            sources.append(getattr(self._mod, "uns", None))

        for uns in sources:
            if uns is None:
                continue
            try:
                has_genome = "genome" in uns
            except TypeError:
                has_genome = False
            info: dict[str, Any] | None = None
            if has_genome:
                info = uns["genome"]
                if not isinstance(info, Mapping):
                    raise TypeError("uns['genome'] must be a mapping")
                info = dict(info)
            elif "gene_annotation" in uns:
                info = {}
            if info is not None:
                if "genes" not in info and "gene_annotation" in uns:
                    gene_annotation = uns["gene_annotation"]
                    if isinstance(gene_annotation, (Mapping, pd.DataFrame)):
                        info["genes"] = gene_annotation
                return info
        return None

    def peak_matrix(self) -> Any | None:
        """Return an ATAC/peak matrix with shape ``(n_peaks, n_cells)``.

        Sparse inputs remain sparse; transposition does not materialize the
        complete matrix.
        """
        if self._is_mudata:
            peak_mod = self._data.mod.get(self._peak_modality)
            if peak_mod is None:
                return None
            if peak_mod.n_obs != self.n_obs:
                raise ValueError("Peak modality and root observations are not aligned")
            return peak_mod.X.T

        info = self.genome_info()
        if info is None:
            return None
        has_coordinate_columns = {"chrom", "start", "end"}.issubset(self._mod.var.columns)
        if info.get("matrix_in_X") or has_coordinate_columns:
            return self._mod.X.T
        return None

    def peak_coordinates(self) -> pd.DataFrame | None:
        """Return peak coordinates aligned row-for-row with ``peak_matrix``."""
        coordinate_frame: pd.DataFrame | None = None
        feature_names = self._peak_feature_names()

        if self._is_mudata:
            peak_mod = self._data.mod.get(self._peak_modality)
            if peak_mod is not None and {"chrom", "start", "end"}.issubset(
                peak_mod.var.columns
            ):
                coordinate_frame = peak_mod.var[["chrom", "start", "end"]].copy()
        elif {"chrom", "start", "end"}.issubset(self._mod.var.columns):
            coordinate_frame = self._mod.var[["chrom", "start", "end"]].copy()

        if coordinate_frame is None:
            info = self.genome_info() or {}
            source = info.get("peaks", info.get("peak_coordinates"))
            if source is None:
                source = info.get("peaks_bed")
            if source is not None:
                coordinate_frame = _read_coordinate_table(source)

        if coordinate_frame is None:
            return None

        coordinates = normalize_peak_coordinates(coordinate_frame)
        if feature_names is None:
            return coordinates
        name_column = next(
            (
                column
                for column in ("name", "peak_id", "feature")
                if column in coordinate_frame.columns
            ),
            None,
        )
        if name_column is not None:
            names = coordinate_frame[name_column].astype(str)
            if all(name in set(names) for name in feature_names):
                coordinates = coordinates.set_index(names)
                coordinates = coordinates.loc[list(feature_names)].copy()
                return coordinates
        if len(coordinates) != len(feature_names):
            raise ValueError(
                f"Peak coordinate table has {len(coordinates)} rows but matrix has "
                f"{len(feature_names)} peaks"
            )
        coordinates.index = pd.Index(feature_names, name="peak")
        return coordinates

    def _peak_feature_names(self) -> pd.Index | None:
        if self._is_mudata:
            peak_mod = self._data.mod.get(self._peak_modality)
            return None if peak_mod is None else peak_mod.var_names
        info = self.genome_info()
        if info is None:
            return None
        if info.get("matrix_in_X") or {"chrom", "start", "end"}.issubset(
            self._mod.var.columns
        ):
            return self._mod.var_names
        return None

    def _resolve_var_position(self, gene: str) -> int:
        if self._var_lookup is None:
            var_names = self.var_names
            if var_names.is_unique:
                self._var_lookup = {str(name): i for i, name in enumerate(var_names)}
            else:
                lookup: dict[str, int] = {}
                for position, name in enumerate(var_names):
                    lookup.setdefault(str(name), position)
                self._var_lookup = lookup
        try:
            return self._var_lookup[gene]
        except KeyError as error:
            preview = ", ".join(list(self._var_lookup)[:5])
            raise KeyError(
                f"Feature {gene!r} not found in modality {self._modality or 'data'!r}; "
                f"first available features: {preview}"
            ) from error


def normalize_peak_coordinates(table: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a peak coordinate table."""
    missing = [column for column in ("chrom", "start", "end") if column not in table.columns]
    if missing:
        raise ValueError(f"Peak coordinate table is missing columns: {', '.join(missing)}")
    result = table[["chrom", "start", "end"]].copy()
    result["chrom"] = result["chrom"].astype(str)
    result["start"] = pd.to_numeric(result["start"], errors="raise").astype(np.int64)
    result["end"] = pd.to_numeric(result["end"], errors="raise").astype(np.int64)
    invalid = (result["start"] < 0) | (result["end"] <= result["start"])
    if invalid.any():
        first = result.index[invalid][0]
        raise ValueError(f"Invalid peak interval at row {first!r}: start must be >= 0 and < end")
    return result


def _read_coordinate_table(source: Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Peak coordinate file not found: {path}")
    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        raise ValueError(f"Peak coordinate file is empty: {path}")
    separator = "," if "," in lines[0] else r"\s+"
    first_tokens = (
        lines[0].split(",")
        if separator == ","
        else re.split(r"\s+", lines[0].strip())
    )
    header_keys = {"chrom", "chr", "seqnames", "chromosome"}
    second_is_number = (
        len(first_tokens) > 1 and first_tokens[1].strip().replace(",", "").isdigit()
    )
    has_header = first_tokens[0].strip().lower() in header_keys and not second_is_number
    standard_names = [
        "chrom",
        "start",
        "end",
        "name",
        "score",
        "strand",
        "thickStart",
        "thickEnd",
        "itemRgb",
        "blockCount",
        "blockSizes",
        "blockStarts",
    ]
    if has_header:
        frame = pd.read_csv(io.StringIO("\n".join(lines)), sep=separator, engine="python")
    else:
        width = len(first_tokens)
        names = standard_names[:width]
        if width > len(names):
            names.extend(f"column_{i}" for i in range(len(names), width))
        frame = pd.read_csv(
            io.StringIO("\n".join(lines)),
            sep=separator,
            engine="python",
            header=None,
            names=names,
        )
    if "chrom" not in frame.columns and "chr" in frame.columns:
        frame = frame.rename(columns={"chr": "chrom"})
    return frame


def _looks_like_mudata(data: Any) -> bool:
    return hasattr(data, "mod") and hasattr(data, "obs") and hasattr(data, "n_obs")
