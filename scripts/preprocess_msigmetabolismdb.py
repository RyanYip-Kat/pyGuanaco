#!/usr/bin/env python3
"""Preprocess Metabolic MSigDB GMT files into the bundled enrich database."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "msigmetabolismdb"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "src"
    / "pyguanaco"
    / "enrich"
    / "data"
    / "msigmetabolismdb.json.gz"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Source msigmetabolismdb directory (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output package asset (default: {DEFAULT_OUTPUT})",
    )
    return parser


def preprocess_database(source: Path, output: Path) -> dict[str, Any]:
    source = Path(source)
    output = Path(output)
    manifest_path = source / "db_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Database manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    payload_species: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    for species_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        species = species_dir.name
        collections: dict[str, list[list[Any]]] = {}
        for path in sorted(species_dir.glob("*.gmt")):
            category = path.stem.split("_", 1)[0].upper()
            records: list[list[Any]] = []
            used_ids: set[str] = set()
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 3:
                        raise ValueError(
                            f"Malformed GMT row {line_number} in {path}"
                        )
                    name = fields[0].strip()
                    identifier = fields[1].strip()
                    genes = sorted(
                        {
                            gene.strip()
                            for gene in fields[2:]
                            if gene.strip()
                        }
                    )
                    term_id = _canonical_term_id(
                        identifier=identifier,
                        name=name,
                    )
                    if term_id in used_ids:
                        suffix = 2
                        while f"{term_id}__{suffix}" in used_ids:
                            suffix += 1
                        term_id = f"{term_id}__{suffix}"
                    used_ids.add(term_id)
                    records.append(
                        [term_id, name, identifier, genes]
                    )
            collections[category] = records
            summary.setdefault(species, {})[category] = {
                "n_sets": len(records),
                "n_genes": len(
                    {
                        gene
                        for record in records
                        for gene in record[3]
                    }
                ),
                "file": path.name,
            }
        payload_species[species] = {"collections": collections}

    payload = {
        "schema_version": 1,
        "source": "msigmetabolismdb",
        "manifest": manifest,
        "summary": summary,
        "species": payload_species,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    with output.open("wb") as raw_handle, gzip.GzipFile(
        filename="",
        mode="wb",
        fileobj=raw_handle,
        mtime=0,
    ) as compressed:
        compressed.write(serialized)
    return {
        "output": str(output),
        "bytes": output.stat().st_size,
        "summary": summary,
    }


def _canonical_term_id(*, identifier: str, name: str) -> str:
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = preprocess_database(args.source, args.output)
    print(
        f"Wrote {result['output']} ({result['bytes'] / 1024:.1f} KiB)"
    )
    for species, collections in result["summary"].items():
        for category, stats in collections.items():
            print(
                f"  {species}/{category}: {stats['n_sets']} sets, "
                f"{stats['n_genes']} genes"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
