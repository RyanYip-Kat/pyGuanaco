"""Built-in metabolic gene-set database loading and auditing."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

_BUNDLED_DATABASE = (
    Path(__file__).resolve().parent
    / "data"
    / "msigmetabolismdb.json.gz"
)
_CATEGORY_ORDER = ("BP", "CC", "MF", "KEGG", "REACTOME")
_CATEGORY_ALIASES = {
    "GO_BP": "BP",
    "GOBP": "BP",
    "BIOLOGICAL_PROCESS": "BP",
    "GO_CC": "CC",
    "GOCC": "CC",
    "CELLULAR_COMPONENT": "CC",
    "GO_MF": "MF",
    "GOMF": "MF",
    "MOLECULAR_FUNCTION": "MF",
}


@dataclass(frozen=True)
class GeneSetCollection:
    """Species-aware collection of GO/pathway gene sets."""

    species: str
    categories: tuple[str, ...]
    terms: pd.DataFrame
    members: dict[str, frozenset[str]]
    genes: frozenset[str]
    manifest: dict[str, Any]

    def __len__(self) -> int:
        return len(self.terms)

    def __iter__(self) -> Iterator[str]:
        return iter(self.terms["term_id"].astype(str))

    def get(self, term_id: str) -> frozenset[str]:
        return self.members[str(term_id)]

    def summary(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "categories": list(self.categories),
            "n_terms": len(self),
            "n_genes": len(self.genes),
            "source": str(self.manifest.get("source", "msigmetabolismdb")),
        }


def load_msigmetabolismdb(
    database_dir: str | Path | None = None,
    *,
    species: str = "auto",
    categories: str | Sequence[str] | None = None,
    adata: ad.AnnData | None = None,
    min_size: int = 5,
    max_size: int = 500,
) -> GeneSetCollection:
    """Load the bundled Metabolic MSigDB database or a compatible source.

    Parameters
    ----------
    database_dir
        Built-in compressed database (default), a source directory containing
        ``db_manifest.json`` and GMT files, or a local ``.gmt`` file.
    species
        ``"auto"``, ``"human"``, or ``"mouse"`` (common genome aliases are
        accepted).
    categories
        One or more of ``BP``, ``CC``, ``MF``, ``KEGG``, and ``REACTOME``.
        By default all categories available for the species are loaded.
    adata
        Optional AnnData used to infer species from ``uns["genome"]``.
    min_size, max_size
        Raw gene-set size bounds applied during loading.
    """
    if min_size < 1 or max_size < min_size:
        raise ValueError("Require 1 <= min_size <= max_size")

    raw_payload, source_kind = _read_database_source(database_dir)
    resolved_species = _resolve_species(species, adata=adata, payload=raw_payload)
    available_species = raw_payload["species"]
    if resolved_species not in available_species:
        raise ValueError(
            f"Species {resolved_species!r} is unavailable in the database; "
            f"available: {sorted(available_species)}"
        )
    available_collections = available_species[resolved_species]["collections"]
    resolved_categories = _resolve_categories(
        categories,
        available=tuple(available_collections),
        explicit=categories is not None,
    )

    term_rows: list[dict[str, Any]] = []
    members: dict[str, frozenset[str]] = {}
    all_genes: set[str] = set()
    for category in resolved_categories:
        for raw_id, name, _identifier, raw_genes in available_collections[
            category
        ]:
            term_id = f"{category}:{raw_id}"
            genes = frozenset(str(gene) for gene in raw_genes if str(gene))
            if not min_size <= len(genes) <= max_size:
                continue
            if term_id in members:
                raise ValueError(
                    f"Duplicate gene-set key {term_id!r} in {source_kind}"
                )
            members[term_id] = genes
            all_genes.update(genes)
            term_rows.append(
                {
                    "term_id": term_id,
                    "term_name": str(name),
                    "collection": category,
                    "n_genes": len(genes),
                }
            )

    terms = pd.DataFrame(
        term_rows,
        columns=["term_id", "term_name", "collection", "n_genes"],
    )
    if not terms.empty:
        order = {
            category: index
            for index, category in enumerate(_CATEGORY_ORDER)
        }
        terms["_order"] = terms["collection"].map(order)
        terms = (
            terms.sort_values(
                ["_order", "term_name", "term_id"],
                kind="stable",
            )
            .drop(columns="_order")
            .reset_index(drop=True)
        )
    manifest = dict(raw_payload.get("manifest", {}))
    manifest["source_kind"] = source_kind
    manifest["source_path"] = (
        str(Path(database_dir).expanduser())
        if database_dir is not None
        else "bundled"
    )
    return GeneSetCollection(
        species=resolved_species,
        categories=resolved_categories,
        terms=terms,
        members=members,
        genes=frozenset(all_genes),
        manifest=manifest,
    )


def gene_sets_from_mapping(
    gene_sets: Mapping[str, Sequence[str]],
    *,
    species: str = "custom",
    collection: str = "CUSTOM",
    min_size: int = 1,
    max_size: int | None = None,
) -> GeneSetCollection:
    """Create a collection from an in-memory ``term -> genes`` mapping."""
    rows: list[dict[str, Any]] = []
    members: dict[str, frozenset[str]] = {}
    all_genes: set[str] = set()
    for raw_name, raw_genes in gene_sets.items():
        name = str(raw_name).strip()
        if not name:
            continue
        genes = frozenset(
            str(gene).strip() for gene in raw_genes if str(gene).strip()
        )
        if len(genes) < min_size:
            continue
        if max_size is not None and len(genes) > max_size:
            continue
        term_id = f"{collection}:{name}"
        rows.append(
            {
                "term_id": term_id,
                "term_name": name,
                "collection": collection,
                "n_genes": len(genes),
            }
        )
        members[term_id] = genes
        all_genes.update(genes)
    return GeneSetCollection(
        species=str(species),
        categories=(collection,),
        terms=pd.DataFrame(
            rows,
            columns=["term_id", "term_name", "collection", "n_genes"],
        ),
        members=members,
        genes=frozenset(all_genes),
        manifest={"source": "custom_mapping", "source_kind": "mapping"},
    )


def _read_database_source(
    database_dir: str | Path | None,
) -> tuple[dict[str, Any], str]:
    path = (
        _BUNDLED_DATABASE
        if database_dir is None
        else Path(database_dir).expanduser()
    )
    if path.is_dir():
        return _read_raw_database_dir(path), "directory"
    if path.is_file() and path.name.endswith((".json", ".json.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        _validate_payload(payload, path)
        return payload, "preprocessed"
    if path.is_file() and path.name.endswith((".gmt", ".gmt.gz")):
        records = _read_gmt_records(path)
        payload = {
            "schema_version": 1,
            "source": "gmt",
            "manifest": {"source": "gmt", "files": {}},
            "species": {
                "human": {"collections": {"CUSTOM": records}},
                "mouse": {"collections": {"CUSTOM": records}},
            },
        }
        return payload, "gmt"
    if database_dir is None:
        raise FileNotFoundError(
            "Bundled msigmetabolismdb asset is missing: "
            f"{_BUNDLED_DATABASE}. Run scripts/preprocess_msigmetabolismdb.py."
        )
    raise FileNotFoundError(f"Database source not found: {path}")


def _read_raw_database_dir(source: Path) -> dict[str, Any]:
    manifest_path = source / "db_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    species_payload: dict[str, Any] = {}
    for species_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        collections: dict[str, Any] = {}
        for gmt_path in sorted(species_dir.glob("*.gmt")):
            category = gmt_path.stem.split("_", 1)[0].upper()
            collections[category] = _read_gmt_records(gmt_path)
        species_payload[species_dir.name] = {"collections": collections}
    return {
        "schema_version": 1,
        "source": "msigmetabolismdb",
        "manifest": manifest,
        "species": species_payload,
    }


def _read_gmt_records(path: Path) -> list[list[Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[list[Any]] = []
    used_ids: set[str] = set()
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(
                    f"Malformed GMT row {line_number} in {path}"
                )
            name = fields[0].strip()
            identifier = fields[1].strip()
            term_id = _canonical_term_id(identifier, name)
            base_id = term_id
            suffix = 2
            while term_id in used_ids:
                term_id = f"{base_id}__{suffix}"
                suffix += 1
            used_ids.add(term_id)
            genes = sorted(
                {gene.strip() for gene in fields[2:] if gene.strip()}
            )
            records.append([term_id, name, identifier, genes])
    return records


def _validate_payload(payload: Mapping[str, Any], path: Path) -> None:
    if "species" not in payload or not isinstance(payload["species"], Mapping):
        raise ValueError(f"Invalid preprocessed database: {path}")


def _resolve_species(
    species: str,
    *,
    adata: ad.AnnData | None,
    payload: Mapping[str, Any],
) -> str:
    requested = str(species).strip().lower()
    if requested != "auto":
        normalized = _normalize_species(requested)
        if normalized is not None:
            return normalized
        raise ValueError(f"Unknown species {species!r}")
    inferred = _infer_species_from_adata(adata)
    if inferred is not None:
        return inferred
    available = payload.get("species", {})
    if "human" in available:
        return "human"
    if len(available) == 1:
        return str(next(iter(available)))
    raise ValueError(
        "Unable to infer species; pass species='human' or species='mouse'"
    )


def _normalize_species(value: str) -> str | None:
    if any(token in value for token in ("human", "homo", "hg19", "hg38", "grch37", "grch38")):
        return "human"
    if any(token in value for token in ("mouse", "mus", "mm9", "mm10", "mm39", "grcm38", "grcm39")):
        return "mouse"
    return None


def _infer_species_from_adata(adata: ad.AnnData | None) -> str | None:
    if adata is None:
        return None
    strings: list[str] = []
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        strings.extend(
            str(value)
            for value in genome.values()
            if isinstance(value, (str, Path))
        )
    for key in ("species", "sample"):
        value = adata.uns.get(key)
        if isinstance(value, (str, Path)):
            strings.append(str(value))
    for value in strings:
        normalized = _normalize_species(value.lower())
        if normalized is not None:
            return normalized
    return None


def _resolve_categories(
    categories: str | Sequence[str] | None,
    *,
    available: tuple[str, ...],
    explicit: bool,
) -> tuple[str, ...]:
    available_set = {str(value).upper() for value in available}
    if categories is None:
        return tuple(
            category
            for category in _CATEGORY_ORDER
            if category in available_set
        )
    requested = (
        [categories]
        if isinstance(categories, str)
        else [str(value) for value in categories]
    )
    normalized: list[str] = []
    for value in requested:
        upper = str(value).strip().upper().replace("-", "_")
        category = _CATEGORY_ALIASES.get(upper, upper)
        if category not in available_set:
            if explicit:
                raise ValueError(
                    f"Category {value!r} is unavailable; "
                    f"available: {sorted(available_set)}"
                )
            continue
        if category not in normalized:
            normalized.append(category)
    if not normalized:
        raise ValueError("No requested categories are available")
    return tuple(normalized)


def _canonical_term_id(identifier: str, name: str) -> str:
    import re

    match = re.search(
        r"/(?:geneset|cards)/([^/?#]+)",
        identifier,
        flags=re.IGNORECASE,
    )
    if match is not None:
        return match.group(1)
    if identifier:
        return identifier
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


__all__ = [
    "GeneSetCollection",
    "gene_sets_from_mapping",
    "load_msigmetabolismdb",
]
