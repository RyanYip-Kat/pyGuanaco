"""Background-aware peak-to-GO enrichment for scATAC-seq AnnData."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as student_t
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from ..footprinting._core import DimensionError, get_peak_coordinates
from ..footprinting._fragments import iter_fragment_regions
from ..footprinting.genes import get_gene_annotation
from ..footprinting.integrative import (
    get_co_accessibility,
    get_peak2gene_links,
    get_positive_tf_regulators,
)
from ..footprinting.motifs import (
    add_motif_annotations,
    get_matches,
    get_peak_annotation,
)
from ..matrices._common import resolve_cell_feature_matrix
from .database import (
    GeneSetCollection,
    gene_sets_from_mapping,
    load_msigmetabolismdb,
)
from .stats import bh_fdr, rank_normalize, weighted_ks_es

_METHOD_ALIASES = {
    "bag": "bag",
    "bag-peak2go": "bag",
    "bag_peak2go": "bag",
    "bagpeak2go": "bag",
    "module": "module",
    "module-peak2go": "module",
    "module_peak2go": "module",
    "peak-module": "module",
    "tf": "tf",
    "tf-mediated": "tf",
    "tf_mediated": "tf",
    "tf-peak2go": "tf",
    "tf_peak2go": "tf",
}
_METHOD_LABELS = {
    "bag": "BAG-Peak2GO",
    "module": "Module-Peak2GO",
    "tf": "TF-mediated",
}


@dataclass(frozen=True)
class _PeakSet:
    group: str
    indices: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class _Program:
    group: str
    module: str
    peak_indices: np.ndarray
    peak_weights: np.ndarray
    null_mode: str = "peak"
    sampled_peak_multiplier: np.ndarray | None = None
    motif_supported: bool = True

    @property
    def label(self) -> str:
        return f"{self.group}|{self.module}" if self.module else self.group


@dataclass(frozen=True)
class _Network:
    matrix: sparse.csr_matrix
    matrix_transpose: sparse.csr_matrix
    genes: np.ndarray
    nearest_tss_distance: np.ndarray
    edges: pd.DataFrame | None

    @property
    def wsum(self) -> np.ndarray:
        return np.asarray(self.matrix.sum(axis=0)).ravel()

    @property
    def w2sum(self) -> np.ndarray:
        return np.asarray(self.matrix.power(2).sum(axis=0)).ravel()


@dataclass(frozen=True)
class _PreparedTerms:
    frame: pd.DataFrame
    members: list[np.ndarray]
    incidence: sparse.csr_matrix
    normalized_incidence: sparse.csr_matrix


def run_peak2go_enrichment(
    adata: ad.AnnData,
    *,
    peaks: Any | None = None,
    peak_scores: Any | None = None,
    group_by: str | None = None,
    groups: str | Sequence[str] | None = None,
    group_label: str = "PeakSet",
    method: str = "BAG-Peak2GO",
    gene_sets: GeneSetCollection | Mapping[str, Sequence[str]] | None = None,
    database_dir: str | Path | None = None,
    species: str = "auto",
    categories: str | Sequence[str] | None = None,
    min_set_size: int = 5,
    max_set_size: int = 500,
    peak_matrix: str = "PeakMatrix",
    fragments_path: str | Path | None = None,
    use_fragment_background: bool = True,
    fragment_background_gap: int = 1_000,
    nfr_length: int = 147,
    fragment_threads: int = 1,
    gene_annotation: pd.DataFrame | None = None,
    gtf_path: str | Path | None = None,
    gene_types: Sequence[str] | None = None,
    max_dist: int = 100_000,
    distance_decay: float = 10_000.0,
    metabolic_distance_decay: float = 20_000.0,
    promoter_upstream: int = 2_000,
    promoter_downstream: int = 2_000,
    promoter_weight: float = 2.0,
    gene_body_weight: float = 1.2,
    distal_weight: float = 1.0,
    n_top_peaks: int = 2_000,
    n_modules: int = 10,
    module_peaks: int = 2_000,
    use_peak2gene_links: bool = False,
    coaccessibility_diffusion: float = 0.0,
    motif_annotation: str = "Motif",
    motif_set: str = "cisbp",
    genome_fasta: str | Path | None = None,
    use_positive_tfs: bool = True,
    n_permutations: int = 100,
    redundancy_threshold: float = 0.7,
    redundancy_top_n: int = 500,
    compute_cell_activity: bool = True,
    max_pathway_terms: int = 50,
    return_network: bool = False,
    name: str = "Peak2GO",
    seed: int = 1,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run peak-to-GO enrichment through one unified method switch.

    ``method`` selects one of three routes:

    - ``"BAG-Peak2GO"`` (default): fragment-background-aware peak-gene graph
      with degree-normalized gene regulatory activity and RA-GSEA;
    - ``"Module-Peak2GO"``: co-regulatory peak modules followed by module-level
      gene/GO enrichment;
    - ``"TF-mediated"``: TF/motif-supported peak→gene enrichment that reuses
      the existing motif annotation API.
    """
    _require_adata(adata)
    resolved_method = _normalize_method(method)
    _validate_parameters(
        min_set_size=min_set_size,
        max_set_size=max_set_size,
        fragment_background_gap=fragment_background_gap,
        nfr_length=nfr_length,
        fragment_threads=fragment_threads,
        max_dist=max_dist,
        distance_decay=distance_decay,
        metabolic_distance_decay=metabolic_distance_decay,
        promoter_upstream=promoter_upstream,
        promoter_downstream=promoter_downstream,
        promoter_weight=promoter_weight,
        gene_body_weight=gene_body_weight,
        distal_weight=distal_weight,
        n_top_peaks=n_top_peaks,
        n_modules=n_modules,
        module_peaks=module_peaks,
        coaccessibility_diffusion=coaccessibility_diffusion,
        n_permutations=n_permutations,
        redundancy_threshold=redundancy_threshold,
        max_pathway_terms=max_pathway_terms,
    )

    collection = _resolve_gene_set_collection(
        adata,
        gene_sets=gene_sets,
        database_dir=database_dir,
        species=species,
        categories=categories,
    )
    normalized_peaks, peak_names, peak_matrix_name = _normalized_peak_matrix(
        adata,
        peak_matrix,
    )
    mean_accessibility = np.asarray(
        normalized_peaks.mean(axis=0)
    ).ravel()
    peak_sets = _resolve_peak_sets(
        adata,
        normalized_peaks,
        peaks=peaks,
        peak_scores=peak_scores,
        group_by=group_by,
        groups=groups,
        group_label=group_label,
        n_top_peaks=n_top_peaks,
    )
    selected_union = np.unique(
        np.concatenate([peak_set.indices for peak_set in peak_sets])
    )
    fragment_info = _fragment_peak_reliability(
        adata,
        selected_union,
        fragments_path=fragments_path,
        use_fragment_background=use_fragment_background,
        gap=fragment_background_gap,
        nfr_length=nfr_length,
        threads=fragment_threads,
    )
    fragment_weights = fragment_info["weights"]

    annotation = _gene_annotation_frame(
        adata,
        annotation=gene_annotation,
        gtf_path=gtf_path,
        gene_types=gene_types,
    )
    network = _build_peak_gene_network(
        adata,
        peak_names,
        annotation,
        collection,
        max_dist=max_dist,
        distance_decay=distance_decay,
        metabolic_distance_decay=metabolic_distance_decay,
        promoter_upstream=promoter_upstream,
        promoter_downstream=promoter_downstream,
        promoter_weight=promoter_weight,
        gene_body_weight=gene_body_weight,
        distal_weight=distal_weight,
        fragment_weights=fragment_weights,
        use_peak2gene_links=use_peak2gene_links,
        return_network=return_network,
    )
    background_mask = (
        (network.wsum > 0)
        & np.isfinite(network.wsum)
        & np.isin(network.genes, list(collection.genes))
    )
    if not background_mask.any():
        raise ValueError(
            "No database genes are connected to peaks within max_dist"
        )
    filtered_matrix = network.matrix[:, background_mask].tocsr()
    network = _Network(
        matrix=filtered_matrix,
        matrix_transpose=filtered_matrix.T.tocsr(),
        genes=network.genes[background_mask],
        nearest_tss_distance=network.nearest_tss_distance,
        edges=network.edges,
    )
    terms = _prepare_terms(
        collection,
        network.genes,
        min_size=min_set_size,
        max_size=max_set_size,
    )

    tf_context: dict[str, Any] | None = None
    if resolved_method == "tf":
        tf_context = _resolve_tf_context(
            adata,
            motif_annotation=motif_annotation,
            motif_set=motif_set,
            genome_fasta=genome_fasta,
            use_positive_tfs=use_positive_tfs,
            verbose=verbose,
        )

    programs = _build_programs(
        adata,
        peak_sets,
        normalized_peaks,
        fragment_weights=fragment_weights,
        mean_accessibility=mean_accessibility,
        method=resolved_method,
        n_modules=n_modules,
        module_peaks=module_peaks,
        coaccessibility_diffusion=coaccessibility_diffusion,
        tf_context=tf_context,
        seed=seed,
    )
    if not programs:
        raise ValueError(
            f"No peak programs were generated for method {_METHOD_LABELS[resolved_method]!r}"
        )

    strata = _build_peak_strata(
        widths=(
            get_peak_coordinates(adata)["end"].to_numpy(dtype=np.float64)
            - get_peak_coordinates(adata)["start"].to_numpy(dtype=np.float64)
        ),
        accessibility=mean_accessibility,
        nearest_tss_distance=network.nearest_tss_distance,
    )
    rng = np.random.default_rng(int(seed))
    wsum = network.wsum
    w2sum = network.w2sum
    enrichment_parts: list[pd.DataFrame] = []
    gene_score_columns: dict[str, np.ndarray] = {}
    program_stats: dict[tuple[str, str], dict[str, Any]] = {}
    module_membership = pd.DataFrame(columns=["peak", "peak_index", "module"])

    for program in programs:
        peak_weights = np.zeros(adata.n_vars, dtype=np.float64)
        np.add.at(peak_weights, program.peak_indices, program.peak_weights)
        if coaccessibility_diffusion > 0:
            peak_weights = _apply_coaccessibility_diffusion(
                adata,
                peak_matrix=peak_matrix_name,
                peak_weights=peak_weights,
                alpha=coaccessibility_diffusion,
                cor_cutoff=0.5,
            )
        grs = _grs_from_peak_weights(
            peak_weights,
            network.matrix_transpose,
            wsum,
            w2sum,
        )
        if program.null_mode == "peak":
            null_grs = _matched_peak_null_grs(
                peak_weights=peak_weights,
                network=network,
                strata=strata,
                n_permutations=n_permutations,
                rng=rng,
                peak_multiplier=program.sampled_peak_multiplier,
            )
        else:
            null_grs = None
        frame, member_columns, leading_edge_indices = _enrich_gene_regulation(
            grs,
            terms,
            network,
            peak_weights=peak_weights,
            null_grs=null_grs,
            n_permutations=n_permutations,
            rng=rng,
        )
        frame["group"] = program.group
        frame["module"] = program.module
        frame["method"] = _METHOD_LABELS[resolved_method]
        frame["representative"] = True
        frame["redundancy_cluster"] = np.arange(len(frame), dtype=np.int32)
        frame = _annotate_redundancy(
            frame,
            member_columns=member_columns,
            threshold=redundancy_threshold,
            top_n=redundancy_top_n,
        )
        if resolved_method == "tf" and tf_context is not None:
            frame["tf_names"] = _annotate_tf_names(
                frame,
                peak_weights=peak_weights,
                network=network,
                member_columns=member_columns,
                leading_edge_indices=leading_edge_indices,
                tf_context=tf_context,
            )
        enrichment_parts.append(frame)
        gene_score_columns[program.label] = grs
        program_stats[(program.group, program.module)] = {
            "program": program,
            "peak_weights": peak_weights,
            "member_columns": member_columns,
            "leading_edge_indices": leading_edge_indices,
            "term_members_by_id": {
                str(terms.frame.iloc[row_index]["term_id"]): members
                for row_index, members in enumerate(member_columns)
            },
        }

    enrichment = pd.concat(enrichment_parts, ignore_index=True)
    enrichment = (
        enrichment.sort_values(
            ["group", "module", "padj", "NES"],
            ascending=[True, True, True, False],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    enrichment["tf_names"] = enrichment.get(
        "tf_names",
        pd.Series("", index=enrichment.index),
    ).fillna("")
    gene_scores = pd.DataFrame(
        gene_score_columns,
        index=pd.Index(network.genes, name="gene"),
    )
    if resolved_method == "module":
        module_membership = _module_membership_frame(
            programs,
            peak_names,
        )

    pathway_activity = pd.DataFrame(index=adata.obs_names)
    if compute_cell_activity and not enrichment.empty:
        pathway_activity = _compute_pathway_activity(
            adata,
            normalized_peaks,
            enrichment,
            program_stats,
            network,
            max_terms=max_pathway_terms,
        )
        if not pathway_activity.empty:
            adata.obsm[f"{name}PathwayActivity"] = (
                pathway_activity.to_numpy(dtype=np.float32)
            )
            adata.uns[f"{name}Pathway_names"] = np.asarray(
                pathway_activity.columns.astype(str),
                dtype=str,
            )

    peak_groups = {
        peak_set.group: [
            str(peak_names[index]) for index in peak_set.indices
        ]
        for peak_set in peak_sets
    }
    params: dict[str, Any] = {
        "method": _METHOD_LABELS[resolved_method],
        "peak_matrix": peak_matrix_name,
        "peak_groups": peak_groups,
        "fragment_background": fragment_info["metadata"],
        "max_dist": int(max_dist),
        "distance_decay": float(distance_decay),
        "metabolic_distance_decay": float(metabolic_distance_decay),
        "promoter_upstream": int(promoter_upstream),
        "promoter_downstream": int(promoter_downstream),
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "n_terms_tested": len(terms.frame),
        "n_background_genes": len(network.genes),
        "n_network_edges": int(network.matrix.nnz),
        "return_network": bool(return_network),
        "coaccessibility_diffusion": float(coaccessibility_diffusion),
        "module": {
            "n_modules": int(
                module_membership["module"].nunique()
                if not module_membership.empty
                else 0
            ),
        },
    }
    if resolved_method == "tf" and tf_context is not None:
        params["motif"] = {
            "annotation": str(tf_context["annotation"]),
            "n_active_motifs": len(tf_context["active_tf_names"]),
            "tf_filter": str(tf_context["filter_mode"]),
            "groups_without_motif_support": sorted(
                {
                    program.group
                    for program in programs
                    if not program.motif_supported
                }
            ),
        }

    database_info = collection.summary()
    database_info["n_genes_mapped_to_network"] = len(network.genes)
    database_info["n_terms_tested"] = len(terms.frame)
    adata.uns[name] = {
        "method": _METHOD_LABELS[resolved_method],
        "enrichment": enrichment.copy(),
        "gene_scores": gene_scores.copy(),
        "module_membership": module_membership.copy(),
        "params": params,
        "database": database_info,
    }
    if verbose:
        print(
            f"{_METHOD_LABELS[resolved_method]} tested "
            f"{len(terms.frame)} terms across {len(programs)} program(s); "
            f"{len(enrichment)} enrichment rows"
        )
    return {
        "method": _METHOD_LABELS[resolved_method],
        "enrichment": enrichment,
        "gene_scores": gene_scores,
        "module_membership": module_membership,
        "pathway_activity": pathway_activity,
        "network": network.edges if return_network else pd.DataFrame(),
        "params": params,
        "database": database_info,
    }


def get_peak2go_results(
    adata: ad.AnnData,
    *,
    name: str = "Peak2GO",
) -> dict[str, Any]:
    """Retrieve cached Peak2GO enrichment results from an AnnData object."""
    _require_adata(adata)
    stored = adata.uns.get(name)
    if not isinstance(stored, Mapping):
        raise KeyError(
            f"No Peak2GO result {name!r} found. "
            "Run run_peak2go_enrichment() first."
        )
    enrichment = stored.get("enrichment", pd.DataFrame())
    gene_scores = stored.get("gene_scores", pd.DataFrame())
    modules = stored.get("module_membership", pd.DataFrame())
    activity = pd.DataFrame(index=adata.obs_names)
    activity_key = f"{name}PathwayActivity"
    if activity_key in adata.obsm:
        matrix = adata.obsm[activity_key]
        if sparse.issparse(matrix):
            matrix = matrix.toarray()
        names = np.asarray(
            adata.uns.get(f"{name}Pathway_names", []),
            dtype=str,
        )
        if len(names) == np.asarray(matrix).shape[1]:
            activity = pd.DataFrame(
                np.asarray(matrix, dtype=np.float32),
                index=adata.obs_names,
                columns=names,
            )
    return {
        "method": str(stored.get("method", "")),
        "enrichment": enrichment.copy(),
        "gene_scores": gene_scores.copy(),
        "module_membership": modules.copy(),
        "pathway_activity": activity,
        "network": pd.DataFrame(),
        "params": dict(stored.get("params", {})),
        "database": dict(stored.get("database", {})),
    }


def _resolve_gene_set_collection(
    adata: ad.AnnData,
    *,
    gene_sets: GeneSetCollection | Mapping[str, Sequence[str]] | None,
    database_dir: str | Path | None,
    species: str,
    categories: str | Sequence[str] | None,
) -> GeneSetCollection:
    if isinstance(gene_sets, GeneSetCollection):
        return gene_sets
    if isinstance(gene_sets, Mapping):
        return gene_sets_from_mapping(
            gene_sets,
            min_size=1,
            max_size=None,
        )
    return load_msigmetabolismdb(
        database_dir,
        species=species,
        categories=categories,
        adata=adata,
        min_size=1,
        max_size=100_000,
    )


def _normalized_peak_matrix(
    adata: ad.AnnData,
    peak_matrix: str,
) -> tuple[sparse.csr_matrix, np.ndarray, str]:
    matrix, names, resolved_name = resolve_cell_feature_matrix(
        adata,
        peak_matrix,
    )
    csr = (
        matrix.tocsr().astype(np.float64, copy=False)
        if sparse.issparse(matrix)
        else sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    )
    if csr.shape != (adata.n_obs, adata.n_vars):
        raise DimensionError(
            f"Peak matrix must have shape {(adata.n_obs, adata.n_vars)}, "
            f"got {csr.shape}"
        )
    if list(map(str, names)) != list(map(str, adata.var_names)):
        if set(map(str, names)) != set(map(str, adata.var_names)):
            raise ValueError(
                "Peak matrix feature names do not match adata.var_names"
            )
        lookup = {str(name): index for index, name in enumerate(names)}
        csr = csr[:, [lookup[str(name)] for name in adata.var_names]]
    if csr.nnz and csr.data.min() < 0:
        raise ValueError("Peak matrix contains negative values")
    totals = np.asarray(csr.sum(axis=1)).ravel()
    scale = np.divide(
        10_000.0,
        totals,
        out=np.zeros_like(totals),
        where=totals > 0,
    )
    normalized = csr.multiply(scale[:, np.newaxis]).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized, adata.var_names.astype(str).to_numpy(), resolved_name


def _resolve_peak_sets(
    adata: ad.AnnData,
    normalized_matrix: sparse.csr_matrix,
    *,
    peaks: Any | None,
    peak_scores: Any | None,
    group_by: str | None,
    groups: str | Sequence[str] | None,
    group_label: str,
    n_top_peaks: int,
) -> list[_PeakSet]:
    peak_names = adata.var_names.astype(str).to_numpy()
    lookup = {name: index for index, name in enumerate(peak_names)}
    mean_accessibility = np.asarray(
        normalized_matrix.mean(axis=0)
    ).ravel()

    if peaks is None and group_by is not None:
        if group_by not in adata.obs:
            raise KeyError(
                f"group_by column {group_by!r} not found in adata.obs"
            )
        series = adata.obs[group_by]
        observed = [value for value in pd.unique(series.dropna())]
        if groups is not None:
            requested = (
                [groups] if isinstance(groups, str) else list(groups)
            )
            missing = [
                group for group in requested if group not in observed
            ]
            if missing:
                raise KeyError(
                    f"Requested groups are unavailable: {missing}; "
                    f"available: {observed}"
                )
            selected_groups = requested
        else:
            selected_groups = observed
        values = series.to_numpy()
        peak_sets: list[_PeakSet] = []
        for group in selected_groups:
            mask = values == group
            if not mask.any():
                continue
            group_mean = np.asarray(
                normalized_matrix[mask].mean(axis=0)
            ).ravel()
            rest_mask = ~mask
            rest_mean = (
                np.asarray(
                    normalized_matrix[rest_mask].mean(axis=0)
                ).ravel()
                if rest_mask.any()
                else np.zeros_like(group_mean)
            )
            score = group_mean - rest_mean
            order = np.argsort(-score, kind="stable")
            positive = order[score[order] > 0][:n_top_peaks]
            if positive.size == 0:
                fallback = np.argsort(
                    -group_mean,
                    kind="stable",
                )
                positive = fallback[group_mean[fallback] > 0][
                    :n_top_peaks
                ]
            if positive.size == 0:
                positive = order[:1]
            weights = score[positive]
            if np.all(weights <= 0):
                weights = group_mean[positive]
            if np.all(weights <= 0):
                weights = np.ones(positive.size, dtype=float)
            peak_sets.append(
                _PeakSet(
                    group=str(group),
                    indices=positive.astype(np.int64),
                    scores=weights.astype(np.float64),
                )
            )
        if not peak_sets:
            raise ValueError("No positive peak sets were derived from group_by")
        return peak_sets

    if peaks is None:
        order = np.argsort(-mean_accessibility, kind="stable")
        positive = order[mean_accessibility[order] > 0][:n_top_peaks]
        if positive.size == 0:
            positive = order[: min(n_top_peaks, len(order))]
        weights = mean_accessibility[positive]
        if np.all(weights <= 0):
            weights = np.ones(positive.size, dtype=float)
        return [
            _PeakSet(
                group=str(group_label),
                indices=positive.astype(np.int64),
                scores=weights.astype(np.float64),
            )
        ]

    if _is_grouped_peak_mapping(peaks):
        if peak_scores is not None:
            raise ValueError(
                "peak_scores cannot be combined with a grouped peak mapping"
            )
        grouped_sets: list[_PeakSet] = []
        for group_name, selection in peaks.items():
            indices, explicit_scores = _coerce_peak_selection(
                selection,
                peak_names=peak_names,
                lookup=lookup,
            )
            weights = _resolve_selected_scores(
                None,
                explicit_scores=explicit_scores,
                indices=indices,
                peak_names=peak_names,
                n_peaks=len(peak_names),
                fallback=mean_accessibility,
            )
            valid = np.isfinite(weights) & (weights >= 0)
            if not valid.all():
                raise ValueError(
                    "Peak scores must be finite and non-negative"
                )
            positive = weights > 0
            indices = indices[positive]
            weights = weights[positive]
            if indices.size == 0:
                continue
            grouped_sets.append(
                _PeakSet(
                    group=str(group_name),
                    indices=indices.astype(np.int64),
                    scores=weights.astype(np.float64),
                )
            )
        if not grouped_sets:
            raise ValueError(
                "The grouped peak mapping contains no positive peak sets"
            )
        return grouped_sets

    indices, explicit_scores = _coerce_peak_selection(
        peaks,
        peak_names=peak_names,
        lookup=lookup,
    )
    weights = _resolve_selected_scores(
        peak_scores,
        explicit_scores=explicit_scores,
        indices=indices,
        peak_names=peak_names,
        n_peaks=len(peak_names),
        fallback=mean_accessibility,
    )
    valid = np.isfinite(weights) & (weights >= 0)
    if not valid.all():
        raise ValueError(
            "Peak scores must be finite and non-negative"
        )
    positive = weights > 0
    indices = indices[positive]
    weights = weights[positive]
    if indices.size == 0:
        raise ValueError("The selected peak set has no positive peak scores")
    return [
        _PeakSet(
            group=str(group_label),
            indices=indices.astype(np.int64),
            scores=weights.astype(np.float64),
        )
    ]


def _is_grouped_peak_mapping(peaks: Any) -> bool:
    if not isinstance(peaks, Mapping) or not peaks:
        return False
    return all(
        isinstance(
            value,
            (Mapping, pd.Series, list, tuple, np.ndarray),
        )
        and not isinstance(value, (str, bytes))
        for value in peaks.values()
    )


def _coerce_peak_selection(
    peaks: Any,
    *,
    peak_names: np.ndarray,
    lookup: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(peaks, (Mapping, pd.Series)):
        names = [str(name) for name in peaks]
        missing = [name for name in names if name not in lookup]
        if missing:
            raise KeyError(f"Unknown peak names: {missing[:10]}")
        indices = np.asarray([lookup[name] for name in names], dtype=np.int64)
        scores = np.asarray(list(peaks.values()), dtype=np.float64)
        return indices, scores
    if isinstance(peaks, (str, np.str_)):
        name = str(peaks)
        if name not in lookup:
            raise KeyError(f"Unknown peak name: {name!r}")
        return np.asarray([lookup[name]], dtype=np.int64), None
    values = np.asarray(peaks)
    if values.ndim != 1:
        raise TypeError("peaks must be a one-dimensional selection")
    if values.dtype == bool:
        if values.size != peak_names.size:
            raise ValueError(
                f"Boolean peak mask has length {values.size}, "
                f"expected {peak_names.size}"
            )
        return np.flatnonzero(values).astype(np.int64), None
    if np.issubdtype(values.dtype, np.integer):
        indices = values.astype(np.int64)
        if np.any(indices < 0) or np.any(indices >= peak_names.size):
            raise IndexError("Peak indices are outside the AnnData feature axis")
        return indices, None
    names = [str(value) for value in values.tolist()]
    missing = [name for name in names if name not in lookup]
    if missing:
        raise KeyError(f"Unknown peak names: {missing[:10]}")
    return (
        np.asarray([lookup[name] for name in names], dtype=np.int64),
        None,
    )


def _resolve_selected_scores(
    peak_scores: Any | None,
    *,
    explicit_scores: np.ndarray | None,
    indices: np.ndarray,
    peak_names: np.ndarray,
    n_peaks: int,
    fallback: np.ndarray,
) -> np.ndarray:
    if peak_scores is None:
        if explicit_scores is not None:
            if explicit_scores.size != indices.size:
                raise ValueError(
                    "Peak mapping scores do not match the selected peaks"
                )
            return explicit_scores.astype(np.float64)
        return np.asarray(fallback[indices], dtype=np.float64)
    if isinstance(peak_scores, (Mapping, pd.Series)):
        lookup = {str(name): value for name, value in peak_scores.items()}
        return np.asarray(
            [float(lookup[str(peak_names[index])]) for index in indices],
            dtype=np.float64,
        )
    values = np.asarray(peak_scores, dtype=np.float64)
    if values.ndim != 1:
        raise TypeError("peak_scores must be one-dimensional")
    if values.size == n_peaks:
        return values[indices].astype(np.float64)
    if values.size == indices.size:
        return values.astype(np.float64)
    raise ValueError(
        f"peak_scores has length {values.size}; expected {n_peaks} "
        f"or {indices.size}"
    )


def _fragment_peak_reliability(
    adata: ad.AnnData,
    peak_indices: np.ndarray,
    *,
    fragments_path: str | Path | None,
    use_fragment_background: bool,
    gap: int,
    nfr_length: int,
    threads: int,
) -> dict[str, Any]:
    weights = np.ones(adata.n_vars, dtype=np.float64)
    metadata = {
        "used": False,
        "indexed": False,
        "n_peaks": int(peak_indices.size),
        "n_query_regions": 0,
        "matched_fragments": 0,
        "gap": int(gap),
        "nfr_length": int(nfr_length),
        "reason": "",
    }
    if not use_fragment_background or peak_indices.size == 0:
        metadata["reason"] = "disabled"
        return {"weights": weights, "metadata": metadata}
    path = _resolve_fragments_path(adata, fragments_path)
    if path is None:
        metadata["reason"] = "fragments_unavailable"
        return {"weights": weights, "metadata": metadata}

    coordinates = get_peak_coordinates(adata)
    chroms = coordinates["chrom"].astype(str).to_numpy()
    starts = coordinates["start"].to_numpy(dtype=np.int64)
    ends = coordinates["end"].to_numpy(dtype=np.int64)
    widths = ends - starts
    selected = np.unique(np.asarray(peak_indices, dtype=np.int64))
    left_start = starts - gap - widths
    left_end = starts - gap
    right_start = ends + gap
    right_end = ends + gap + widths
    valid_left = left_start >= 0

    regions: list[tuple[str, int, int]] = []
    for index in selected:
        chrom = str(chroms[index])
        regions.append((chrom, int(starts[index]), int(ends[index])))
        if valid_left[index]:
            regions.append(
                (
                    chrom,
                    int(left_start[index]),
                    int(left_end[index]),
                )
            )
        regions.append(
            (chrom, int(right_start[index]), int(right_end[index]))
        )
    metadata["n_query_regions"] = len(regions)

    local_positions: dict[str, list[np.ndarray]] = {}
    local_weights: dict[str, list[np.ndarray]] = {}
    nfr_positions: dict[str, list[np.ndarray]] = {}
    nfr_weights: dict[str, list[np.ndarray]] = {}
    matched_fragments = 0
    for chunk in iter_fragment_regions(
        path,
        regions,
        barcodes=set(adata.obs_names.astype(str)),
        chunk_size=250_000,
        build_if_missing=True,
        threads=max(1, int(threads)),
    ):
        if chunk.empty:
            continue
        matched_fragments += len(chunk)
        for chrom, frame in chunk.groupby("chrom", sort=False):
            chrom = str(chrom)
            frag_starts = frame["start"].to_numpy(dtype=np.int64)
            frag_ends = frame["end"].to_numpy(dtype=np.int64)
            fragment_counts = pd.to_numeric(
                frame["count"],
                errors="coerce",
            ).fillna(1).to_numpy(dtype=np.float64)
            positions = np.concatenate([frag_starts, frag_ends])
            weights_repeated = np.concatenate(
                [fragment_counts, fragment_counts]
            )
            local_positions.setdefault(chrom, []).append(positions)
            local_weights.setdefault(chrom, []).append(weights_repeated)
            short = (frag_ends - frag_starts) <= int(nfr_length)
            if short.any():
                short_positions = np.concatenate(
                    [frag_starts[short], frag_ends[short]]
                )
                short_weights = np.concatenate(
                    [fragment_counts[short], fragment_counts[short]]
                )
                nfr_positions.setdefault(chrom, []).append(short_positions)
                nfr_weights.setdefault(chrom, []).append(short_weights)

    metadata["matched_fragments"] = int(matched_fragments)
    metadata["indexed"] = Path(f"{path}.tbi").exists()
    if matched_fragments == 0:
        metadata["reason"] = "no_matching_fragments"
        return {"weights": weights, "metadata": metadata}

    peak_count = np.zeros(selected.size, dtype=np.float64)
    flank_count = np.zeros(selected.size, dtype=np.float64)
    nfr_peak_count = np.zeros(selected.size, dtype=np.float64)
    nfr_flank_count = np.zeros(selected.size, dtype=np.float64)
    flank_width = np.zeros(selected.size, dtype=np.float64)
    for chrom in pd.unique(chroms[selected]):
        chrom = str(chrom)
        local_indices = np.asarray(
            [
                local
                for local, index in enumerate(selected)
                if str(chroms[index]) == chrom
            ],
            dtype=np.int64,
        )
        global_indices = selected[local_indices]
        peak_starts = starts[global_indices]
        peak_ends = ends[global_indices]
        if chrom in local_positions:
            positions = np.concatenate(local_positions[chrom])
            position_weights = np.concatenate(local_weights[chrom])
            order = np.argsort(positions, kind="stable")
            positions = positions[order]
            position_weights = position_weights[order]
            prefix = np.concatenate(
                [[0.0], np.cumsum(position_weights)]
            )
            peak_count[local_indices] = _interval_weight_sums(
                positions,
                prefix,
                peak_starts,
                peak_ends,
            )
            left_valid = valid_left[global_indices]
            left_counts = np.zeros(local_indices.size, dtype=np.float64)
            if left_valid.any():
                left_counts[left_valid] = _interval_weight_sums(
                    positions,
                    prefix,
                    left_start[global_indices][left_valid],
                    left_end[global_indices][left_valid],
                )
            right_counts = _interval_weight_sums(
                positions,
                prefix,
                right_start[global_indices],
                right_end[global_indices],
            )
            flank_count[local_indices] = left_counts + right_counts
        if chrom in nfr_positions:
            short_positions = np.concatenate(nfr_positions[chrom])
            short_weights = np.concatenate(nfr_weights[chrom])
            order = np.argsort(short_positions, kind="stable")
            short_positions = short_positions[order]
            short_weights = short_weights[order]
            short_prefix = np.concatenate(
                [[0.0], np.cumsum(short_weights)]
            )
            nfr_peak_count[local_indices] = _interval_weight_sums(
                short_positions,
                short_prefix,
                peak_starts,
                peak_ends,
            )
            left_valid = valid_left[global_indices]
            left_counts = np.zeros(local_indices.size, dtype=np.float64)
            if left_valid.any():
                left_counts[left_valid] = _interval_weight_sums(
                    short_positions,
                    short_prefix,
                    left_start[global_indices][left_valid],
                    left_end[global_indices][left_valid],
                )
            right_counts = _interval_weight_sums(
                short_positions,
                short_prefix,
                right_start[global_indices],
                right_end[global_indices],
            )
            nfr_flank_count[local_indices] = left_counts + right_counts
        flank_width[local_indices] = (
            widths[global_indices]
            * (valid_left[global_indices].astype(np.float64) + 1.0)
        )

    peak_width = np.maximum(widths[selected].astype(np.float64), 1.0)
    valid_background = flank_width > 0
    peak_density = (peak_count + 1.0) / peak_width
    flank_density = np.divide(
        flank_count + 1.0,
        flank_width,
        out=np.ones_like(flank_width),
        where=valid_background,
    )
    nfr_peak_density = (nfr_peak_count + 1.0) / peak_width
    nfr_flank_density = np.divide(
        nfr_flank_count + 1.0,
        flank_width,
        out=np.ones_like(flank_width),
        where=valid_background,
    )
    enrichment = np.log2(
        np.divide(
            peak_density,
            flank_density,
            out=np.ones_like(peak_density),
            where=valid_background,
        )
    )
    nfr_enrichment = np.log2(
        np.divide(
            nfr_peak_density,
            nfr_flank_density,
            out=np.ones_like(nfr_peak_density),
            where=valid_background,
        )
    )
    evidence = (
        0.65 * np.tanh(enrichment)
        + 0.35 * np.tanh(nfr_enrichment)
    )
    reliability = np.where(
        valid_background,
        np.clip(1.0 + 0.75 * evidence, 0.25, 1.75),
        1.0,
    )
    weights[selected] = reliability
    metadata["used"] = True
    metadata["reason"] = "ok"
    return {"weights": weights, "metadata": metadata}


def _interval_weight_sums(
    sorted_positions: np.ndarray,
    prefix_weights: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    left = np.searchsorted(sorted_positions, starts, side="left")
    right = np.searchsorted(sorted_positions, ends, side="left")
    return prefix_weights[right] - prefix_weights[left]


def _resolve_fragments_path(
    adata: ad.AnnData,
    fragments_path: str | Path | None,
) -> Path | None:
    if fragments_path is not None:
        explicit = Path(str(fragments_path)).expanduser()
        if not explicit.exists():
            raise FileNotFoundError(
                f"Fragments file not found: {explicit}"
            )
        return explicit
    candidates: list[str | Path] = []
    for key in ("fragments_path", "fragments"):
        value = adata.uns.get(key)
        if isinstance(value, (str, Path)):
            candidates.append(value)
    genome = adata.uns.get("genome")
    if isinstance(genome, Mapping):
        for key in ("fragments_path", "fragments"):
            value = genome.get(key)
            if isinstance(value, (str, Path)):
                candidates.append(value)
    for candidate in candidates:
        path = Path(str(candidate)).expanduser()
        if path.exists():
            return path
    return None


def _gene_annotation_frame(
    adata: ad.AnnData,
    *,
    annotation: pd.DataFrame | None,
    gtf_path: str | Path | None,
    gene_types: Sequence[str] | None,
) -> pd.DataFrame:
    frame = (
        annotation.copy()
        if annotation is not None
        else get_gene_annotation(adata, gtf_path)
    )
    required = {
        "chrom",
        "start",
        "end",
        "tss",
        "gene_name",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Gene annotation is missing required columns: {sorted(missing)}"
        )
    if gene_types is not None and "gene_type" in frame.columns:
        requested = {str(value) for value in gene_types}
        frame = frame.loc[
            frame["gene_type"].astype(str).isin(requested)
        ].copy()
    for column in ("start", "end", "tss"):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )
    frame = frame.loc[
        frame["gene_name"].notna()
        & frame["chrom"].notna()
        & frame[["start", "end", "tss"]].notna().all(axis=1)
    ].copy()
    frame["chrom"] = frame["chrom"].astype(str)
    frame["gene_name"] = frame["gene_name"].astype(str)
    frame["strand"] = (
        frame["strand"].astype(str)
        if "strand" in frame.columns
        else "+"
    )
    if frame.empty:
        raise ValueError("No valid gene annotations remain")
    return frame.reset_index(drop=True)


def _build_peak_gene_network(
    adata: ad.AnnData,
    peak_names: np.ndarray,
    annotation: pd.DataFrame,
    collection: GeneSetCollection,
    *,
    max_dist: int,
    distance_decay: float,
    metabolic_distance_decay: float,
    promoter_upstream: int,
    promoter_downstream: int,
    promoter_weight: float,
    gene_body_weight: float,
    distal_weight: float,
    fragment_weights: np.ndarray,
    use_peak2gene_links: bool,
    return_network: bool,
) -> _Network:
    genes = annotation.loc[
        annotation["gene_name"].isin(collection.genes)
    ].copy()
    if genes.empty:
        raise ValueError(
            "No gene annotations match the selected gene-set database"
        )
    coordinates = get_peak_coordinates(adata)
    peak_starts = coordinates["start"].to_numpy(dtype=np.int64)
    peak_ends = coordinates["end"].to_numpy(dtype=np.int64)
    peak_summits = (peak_starts + peak_ends) // 2
    peak_chroms = coordinates["chrom"].astype(str).to_numpy()
    gene_starts = genes["start"].to_numpy(dtype=np.int64)
    gene_ends = genes["end"].to_numpy(dtype=np.int64)
    gene_tss = genes["tss"].to_numpy(dtype=np.int64)
    gene_chroms = genes["chrom"].astype(str).to_numpy()
    gene_names = genes["gene_name"].astype(str).to_numpy()
    gene_strands = genes["strand"].astype(str).to_numpy()

    prior_lookup: dict[tuple[int, str], float] = {}
    if use_peak2gene_links:
        links = get_peak2gene_links(
            adata,
            cor_cutoff=-1.0,
            fdr_cutoff=None,
            var_cutoff_atac=None,
            var_cutoff_rna=None,
            return_loops=False,
        )
        peak_lookup = {
            str(name): index
            for index, name in enumerate(peak_names)
        }
        for row in links.itertuples(index=False):
            peak_name = str(row.peakName)
            if peak_name in peak_lookup:
                prior_lookup[
                    (peak_lookup[peak_name], str(row.geneName))
                ] = float(row.correlation)

    edge_peak_parts: list[np.ndarray] = []
    edge_gene_parts: list[np.ndarray] = []
    edge_weight_parts: list[np.ndarray] = []
    edge_distance_parts: list[np.ndarray] = []
    edge_region_parts: list[np.ndarray] = []
    nearest_tss = np.full(
        adata.n_vars,
        float(max_dist) + 1.0,
        dtype=np.float64,
    )
    for chrom in pd.unique(gene_chroms):
        chrom = str(chrom)
        peak_locs = np.flatnonzero(peak_chroms == chrom)
        gene_locs = np.flatnonzero(gene_chroms == chrom)
        if peak_locs.size == 0 or gene_locs.size == 0:
            continue
        order = peak_locs[
            np.argsort(peak_summits[peak_locs], kind="stable")
        ]
        sorted_summits = peak_summits[order]
        for gene_index in gene_locs:
            tss = int(gene_tss[gene_index])
            left = np.searchsorted(
                sorted_summits,
                tss - int(max_dist),
                side="left",
            )
            right = np.searchsorted(
                sorted_summits,
                tss + int(max_dist),
                side="right",
            )
            if left >= right:
                continue
            local_peaks = order[left:right]
            distances = np.abs(
                peak_summits[local_peaks].astype(np.float64)
                - float(tss)
            )
            np.minimum.at(nearest_tss, local_peaks, distances)
            is_minus = str(gene_strands[gene_index]) == "-"
            promoter_start = (
                tss - int(promoter_downstream)
                if is_minus
                else tss - int(promoter_upstream)
            )
            promoter_end = (
                tss + int(promoter_upstream)
                if is_minus
                else tss + int(promoter_downstream)
            )
            p_starts = peak_starts[local_peaks]
            p_ends = peak_ends[local_peaks]
            promoter_mask = (
                (p_starts < promoter_end)
                & (p_ends > promoter_start)
            )
            body_mask = (
                (p_starts < gene_ends[gene_index])
                & (p_ends > gene_starts[gene_index])
            )
            region_weights = np.full(
                local_peaks.size,
                float(distal_weight),
                dtype=np.float64,
            )
            region_weights[body_mask] = float(gene_body_weight)
            region_weights[promoter_mask] = float(promoter_weight)
            region_codes = np.full(
                local_peaks.size,
                2,
                dtype=np.int8,
            )
            region_codes[body_mask] = 1
            region_codes[promoter_mask] = 0
            decay = (
                float(metabolic_distance_decay)
                if gene_names[gene_index] in collection.genes
                else float(distance_decay)
            )
            edge_weights = (
                np.exp(-distances / max(decay, 1e-9))
                * region_weights
            )
            if prior_lookup:
                for position, peak_index in enumerate(local_peaks):
                    correlation = prior_lookup.get(
                        (int(peak_index), str(gene_names[gene_index]))
                    )
                    if correlation is not None:
                        edge_weights[position] *= (
                            1.0 + 0.5 * max(float(correlation), 0.0)
                        )
            edge_peak_parts.append(local_peaks.astype(np.int64))
            edge_gene_parts.append(
                np.full(
                    local_peaks.size,
                    int(gene_index),
                    dtype=np.int64,
                )
            )
            edge_weight_parts.append(edge_weights)
            edge_distance_parts.append(distances)
            edge_region_parts.append(region_codes)

    if not edge_peak_parts:
        raise ValueError(
            f"No peak-gene links were found within {max_dist} bp"
        )
    edge_peak = np.concatenate(edge_peak_parts)
    edge_gene_row = np.concatenate(edge_gene_parts)
    edge_weight = np.concatenate(edge_weight_parts)
    edge_distance = np.concatenate(edge_distance_parts)
    edge_region = np.concatenate(edge_region_parts)

    matrix_rows = sparse.csr_matrix(
        (
            edge_weight,
            (edge_peak, edge_gene_row),
        ),
        shape=(adata.n_vars, len(genes)),
    )
    matrix_rows.sum_duplicates()
    gene_codes, unique_genes = pd.factorize(gene_names, sort=True)
    aggregator = sparse.csr_matrix(
        (
            np.ones(len(genes), dtype=np.float64),
            (
                np.arange(len(genes), dtype=np.int64),
                gene_codes.astype(np.int64),
            ),
        ),
        shape=(len(genes), len(unique_genes)),
    )
    matrix = (matrix_rows @ aggregator).tocsr()
    matrix.sort_indices()

    edges: pd.DataFrame | None = None
    if return_network:
        edges = pd.DataFrame(
            {
                "peak_idx": edge_peak,
                "peak": peak_names[edge_peak],
                "gene": gene_names[edge_gene_row],
                "weight": edge_weight,
                "distance": edge_distance,
                "region": np.asarray(
                    ["promoter", "gene_body", "distal"],
                    dtype=object,
                )[edge_region],
                "fragment_weight": fragment_weights[edge_peak],
            }
        )
    return _Network(
        matrix=matrix,
        matrix_transpose=matrix.T.tocsr(),
        genes=np.asarray(unique_genes, dtype=str),
        nearest_tss_distance=nearest_tss,
        edges=edges,
    )


def _prepare_terms(
    collection: GeneSetCollection,
    background_genes: np.ndarray,
    *,
    min_size: int,
    max_size: int,
) -> _PreparedTerms:
    gene_lookup = {
        str(gene): index
        for index, gene in enumerate(background_genes)
    }
    rows: list[dict[str, Any]] = []
    members: list[np.ndarray] = []
    row_indices: list[int] = []
    col_indices: list[int] = []
    for term in collection.terms.itertuples(index=False):
        term_id = str(term.term_id)
        raw_members = collection.members.get(term_id)
        if raw_members is None:
            continue
        present = sorted(
            {
                gene_lookup[gene]
                for gene in raw_members
                if gene in gene_lookup
            }
        )
        if not min_size <= len(present) <= max_size:
            continue
        row = len(rows)
        rows.append(
            {
                "term_id": term_id,
                "term_name": str(term.term_name),
                "collection": str(term.collection),
                "term_size": len(raw_members),
                "overlap": len(present),
            }
        )
        members.append(np.asarray(present, dtype=np.int64))
        row_indices.extend([row] * len(present))
        col_indices.extend(present)
    if not rows:
        raise ValueError(
            "No database gene sets overlap the regulatory background "
            "within min_set_size/max_set_size"
        )
    incidence = sparse.csr_matrix(
        (
            np.ones(len(row_indices), dtype=np.float64),
            (row_indices, col_indices),
        ),
        shape=(len(rows), len(background_genes)),
    )
    row_sums = np.asarray(incidence.sum(axis=1)).ravel()
    normalized = sparse.diags(1.0 / np.maximum(row_sums, 1.0)) @ incidence
    return _PreparedTerms(
        frame=pd.DataFrame(rows),
        members=members,
        incidence=incidence.tocsr(),
        normalized_incidence=normalized.tocsr(),
    )


def _resolve_tf_context(
    adata: ad.AnnData,
    *,
    motif_annotation: str,
    motif_set: str,
    genome_fasta: str | Path | None,
    use_positive_tfs: bool,
    verbose: bool,
) -> dict[str, Any]:
    if f"{motif_annotation}_matches" not in adata.varm:
        add_motif_annotations(
            adata,
            motif_set=motif_set,
            name=motif_annotation,
            genome_fasta=genome_fasta,
            force=False,
            verbose=verbose,
        )
    matches = get_matches(adata, motif_annotation)
    annotation = get_peak_annotation(adata, motif_annotation)
    tf_names = np.asarray(
        annotation.get("motif_tf_names", annotation["motif_names"]),
        dtype=str,
    )
    motif_names = np.asarray(
        annotation["motif_names"],
        dtype=str,
    )
    if tf_names.size != matches.shape[1]:
        tf_names = np.full(matches.shape[1], "", dtype=str)
    active_mask = np.ones(matches.shape[1], dtype=bool)
    filter_mode = "all"
    if use_positive_tfs and "PositiveTFRegulators" in adata.uns:
        positive = get_positive_tf_regulators(
            adata,
            only_positive=True,
        )
        if not positive.empty:
            positive_tfs = {
                str(value).lower()
                for value in positive.get("tf", [])
            }
            positive_motifs = {
                str(value).lower()
                for value in positive.get("motif", [])
            }
            selected_mask = np.asarray(
                [
                    tf.lower() in positive_tfs
                    or motif.lower() in positive_motifs
                    for tf, motif in zip(
                        tf_names,
                        motif_names,
                        strict=False,
                    )
                ],
                dtype=bool,
            )
            if selected_mask.any():
                active_mask = selected_mask
                filter_mode = "positive_tf_regulators"
            else:
                filter_mode = "all_fallback"
    active_matches = matches[:, active_mask].tocsr()
    active_tf_names = tf_names[active_mask]
    active_motif_names = motif_names[active_mask]
    support = np.asarray(active_matches.sum(axis=1)).ravel().astype(
        np.float64
    )
    return {
        "annotation": motif_annotation,
        "matches": active_matches,
        "tf_names": active_tf_names,
        "motif_names": active_motif_names,
        "active_tf_names": active_tf_names,
        "support": support,
        "filter_mode": filter_mode,
    }


def _build_programs(
    adata: ad.AnnData,
    peak_sets: Sequence[_PeakSet],
    normalized_peaks: sparse.csr_matrix,
    *,
    fragment_weights: np.ndarray,
    mean_accessibility: np.ndarray,
    method: str,
    n_modules: int,
    module_peaks: int,
    coaccessibility_diffusion: float,
    tf_context: dict[str, Any] | None,
    seed: int,
) -> list[_Program]:
    del coaccessibility_diffusion
    if method in {"bag", "module"}:
        base_programs: list[_Program] = []
        for peak_set in peak_sets:
            weights = (
                peak_set.scores
                * fragment_weights[peak_set.indices]
            )
            if np.all(weights <= 0):
                weights = np.ones(peak_set.indices.size, dtype=float)
            base_programs.append(
                _Program(
                    group=peak_set.group,
                    module="",
                    peak_indices=peak_set.indices,
                    peak_weights=weights,
                    null_mode="peak",
                )
            )
        if method == "bag":
            return base_programs
        return _module_programs(
            adata,
            peak_sets,
            normalized_peaks,
            fragment_weights=fragment_weights,
            mean_accessibility=mean_accessibility,
            n_modules=n_modules,
            module_peaks=module_peaks,
            seed=seed,
        )

    if tf_context is None:
        raise ValueError("TF-mediated enrichment requires motif context")
    support = np.asarray(tf_context["support"], dtype=np.float64)
    support_multiplier = 1.0 + np.log1p(support)
    programs: list[_Program] = []
    for peak_set in peak_sets:
        local_support = support[peak_set.indices]
        keep = local_support > 0
        if keep.any():
            indices = peak_set.indices[keep]
            weights = (
                peak_set.scores[keep]
                * fragment_weights[indices]
                * support_multiplier[indices]
            )
            programs.append(
                _Program(
                    group=peak_set.group,
                    module="",
                    peak_indices=indices,
                    peak_weights=weights,
                    null_mode="peak",
                    sampled_peak_multiplier=support_multiplier,
                    motif_supported=True,
                )
            )
        else:
            indices = peak_set.indices
            weights = peak_set.scores * fragment_weights[indices]
            programs.append(
                _Program(
                    group=peak_set.group,
                    module="",
                    peak_indices=indices,
                    peak_weights=weights,
                    null_mode="peak",
                    sampled_peak_multiplier=None,
                    motif_supported=False,
                )
            )
    return programs


def _module_programs(
    adata: ad.AnnData,
    peak_sets: Sequence[_PeakSet],
    normalized_peaks: sparse.csr_matrix,
    *,
    fragment_weights: np.ndarray,
    mean_accessibility: np.ndarray,
    n_modules: int,
    module_peaks: int,
    seed: int,
) -> list[_Program]:
    union_indices = np.unique(
        np.concatenate([peak_set.indices for peak_set in peak_sets])
    )
    if union_indices.size > module_peaks:
        priority = mean_accessibility[union_indices].copy()
        for peak_set in peak_sets:
            priority[np.searchsorted(union_indices, peak_set.indices)] += (
                np.maximum(peak_set.scores, 0.0)
            )
        order = np.argsort(-priority, kind="stable")[:module_peaks]
        union_indices = union_indices[order]
        priority = priority[order]
        del priority
    if union_indices.size <= 1:
        assignments = np.zeros(union_indices.size, dtype=np.int32)
    else:
        rng = np.random.default_rng(int(seed))
        sample_size = min(adata.n_obs, 200)
        cells = np.sort(
            rng.choice(adata.n_obs, size=sample_size, replace=False)
        )
        features = (
            normalized_peaks[cells][:, union_indices]
            .toarray()
            .T.astype(np.float32)
        )
        cluster_count = min(
            int(n_modules),
            int(union_indices.size),
            max(1, np.unique(features, axis=0).shape[0]),
        )
        if cluster_count <= 1:
            assignments = np.zeros(union_indices.size, dtype=np.int32)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                assignments = KMeans(
                    n_clusters=cluster_count,
                    random_state=int(seed),
                    n_init=10,
                ).fit_predict(features).astype(np.int32)
    module_lookup = {
        int(index): int(module)
        for index, module in zip(
            union_indices,
            assignments,
            strict=False,
        )
    }
    programs: list[_Program] = []
    for peak_set in peak_sets:
        for module in sorted(set(assignments.tolist())):
            keep = np.asarray(
                [
                    module_lookup.get(int(index), -1) == module
                    for index in peak_set.indices
                ],
                dtype=bool,
            )
            if not keep.any():
                continue
            indices = peak_set.indices[keep]
            weights = (
                peak_set.scores[keep]
                * fragment_weights[indices]
            )
            programs.append(
                _Program(
                    group=peak_set.group,
                    module=f"M{module + 1}",
                    peak_indices=indices,
                    peak_weights=weights,
                    null_mode="peak",
                )
            )
    return programs


def _build_peak_strata(
    *,
    widths: np.ndarray,
    accessibility: np.ndarray,
    nearest_tss_distance: np.ndarray,
) -> np.ndarray:
    width_bins = _tertile_bins(widths)
    access_bins = _tertile_bins(accessibility)
    distance_bins = _tertile_bins(nearest_tss_distance)
    return (
        width_bins.astype(np.int32) * 9
        + access_bins.astype(np.int32) * 3
        + distance_bins.astype(np.int32)
    )


def _tertile_bins(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0 or np.unique(finite).size < 2:
        return np.zeros(array.size, dtype=np.int8)
    quantiles = np.quantile(finite, [1.0 / 3.0, 2.0 / 3.0])
    return np.digitize(array, quantiles, right=False).astype(np.int8)


def _grs_from_peak_weights(
    peak_weights: np.ndarray,
    matrix_transpose: sparse.csr_matrix,
    wsum: np.ndarray,
    w2sum: np.ndarray,
) -> np.ndarray:
    weights = np.asarray(peak_weights, dtype=np.float64)
    signal = np.asarray(matrix_transpose.dot(weights)).ravel()
    mean_weight = float(weights.mean())
    variance_weight = float(weights.var())
    if variance_weight <= 1e-12:
        grs = signal / np.sqrt(w2sum + 1e-9)
    else:
        grs = (
            signal - wsum * mean_weight
        ) / np.sqrt(w2sum * variance_weight + 1e-9)
    grs[wsum <= 0] = 0.0
    return grs.astype(np.float64)


def _matched_peak_null_grs(
    *,
    peak_weights: np.ndarray,
    network: _Network,
    strata: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
    peak_multiplier: np.ndarray | None,
) -> np.ndarray | None:
    selected = np.flatnonzero(peak_weights > 0)
    if selected.size == 0:
        return None
    selected_mask = np.zeros(peak_weights.size, dtype=bool)
    selected_mask[selected] = True
    background = np.flatnonzero(~selected_mask)
    if background.size == 0:
        return None
    selected_strata = strata[selected]
    background_strata = strata[background]
    positions_by_stratum: dict[int, np.ndarray] = {}
    pools_by_stratum: dict[int, np.ndarray] = {}
    for code in np.unique(selected_strata):
        positions_by_stratum[int(code)] = np.flatnonzero(
            selected_strata == code
        )
        pools_by_stratum[int(code)] = background[
            background_strata == code
        ]
    observed_weights = peak_weights[selected]
    wsum = network.wsum
    w2sum = network.w2sum
    null = np.empty(
        (int(n_permutations), network.matrix.shape[1]),
        dtype=np.float64,
    )
    for permutation in range(int(n_permutations)):
        sampled = np.empty(selected.size, dtype=np.int64)
        for code, positions in positions_by_stratum.items():
            pool = pools_by_stratum.get(code, np.asarray([], dtype=np.int64))
            if pool.size >= positions.size:
                sampled[positions] = rng.choice(
                    pool,
                    size=positions.size,
                    replace=False,
                )
            elif pool.size > 0:
                sampled[positions] = rng.choice(
                    pool,
                    size=positions.size,
                    replace=True,
                )
            else:
                sampled[positions] = rng.choice(
                    background,
                    size=positions.size,
                    replace=True,
                )
        permuted_weights = observed_weights.copy()
        if peak_multiplier is not None:
            permuted_weights *= peak_multiplier[sampled]
        permuted = np.zeros(peak_weights.size, dtype=np.float64)
        np.add.at(permuted, sampled, permuted_weights)
        null[permutation] = _grs_from_peak_weights(
            permuted,
            network.matrix_transpose,
            wsum,
            w2sum,
        )
    return null


def _enrich_gene_regulation(
    grs: np.ndarray,
    terms: _PreparedTerms,
    network: _Network,
    *,
    peak_weights: np.ndarray,
    null_grs: np.ndarray | None,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    gene_stat = rank_normalize(grs)
    observed_term_scores = np.asarray(
        terms.normalized_incidence.dot(gene_stat)
    ).ravel()
    if null_grs is not None:
        null_stats = np.vstack(
            [rank_normalize(row) for row in np.asarray(null_grs)]
        )
    else:
        null_stats = np.vstack(
            [
                rng.permutation(gene_stat)
                for _ in range(int(n_permutations))
            ]
        )
    null_term_scores = np.asarray(
        terms.normalized_incidence.dot(null_stats.T)
    )
    null_mean = null_term_scores.mean(axis=1)
    null_std = null_term_scores.std(axis=1, ddof=1)
    theoretical_variance = np.asarray(
        terms.normalized_incidence.power(2).sum(axis=1)
    ).ravel()
    effective_std = np.sqrt(
        np.maximum(null_std * null_std, theoretical_variance)
    )
    nes = np.divide(
        observed_term_scores - null_mean,
        effective_std,
        out=np.zeros_like(observed_term_scores),
        where=effective_std > 1e-12,
    )
    empirical_pvalues = (
        1.0
        + np.sum(
            null_term_scores >= observed_term_scores[:, None],
            axis=1,
        )
    ) / (float(n_permutations) + 1.0)
    pvalues = student_t.sf(
        nes,
        df=max(int(n_permutations) - 1, 1),
    )
    padj = bh_fdr(pvalues)

    es_values = np.zeros(len(terms.members), dtype=np.float64)
    leading_edge_text: list[str] = []
    leading_edge_indices: list[np.ndarray] = []
    for term_index, members in enumerate(terms.members):
        es, leading = weighted_ks_es(grs, members)
        es_values[term_index] = es
        leading_edge_indices.append(leading)
        leading_edge_text.append(
            ";".join(network.genes[leading].astype(str))
        )

    active_peaks = np.flatnonzero(peak_weights > 0)
    if active_peaks.size:
        active_matrix = network.matrix[active_peaks]
        edge_counts = np.diff(active_matrix.tocsc().indptr)
        n_peak_links = np.asarray(
            terms.incidence.dot(edge_counts)
        ).ravel()
    else:
        n_peak_links = np.zeros(len(terms.members), dtype=np.int64)
    mean_grs = np.asarray(
        terms.normalized_incidence.dot(grs)
    ).ravel()

    frame = terms.frame.copy()
    frame["ES"] = es_values
    frame["NES"] = nes
    frame["pvalue"] = pvalues
    frame["pvalue_empirical"] = empirical_pvalues
    frame["padj"] = padj
    frame["leading_edge_genes"] = leading_edge_text
    frame["n_peak_links"] = n_peak_links.astype(np.int64)
    frame["mean_grs"] = mean_grs
    return frame, terms.members, leading_edge_indices


def _annotate_redundancy(
    frame: pd.DataFrame,
    *,
    member_columns: list[np.ndarray],
    threshold: float,
    top_n: int,
) -> pd.DataFrame:
    result = frame.copy()
    result["representative"] = True
    result["redundancy_cluster"] = np.arange(len(result), dtype=np.int32)
    if threshold <= 0 or len(result) <= 1:
        return result
    order = np.lexsort(
        (
            -result["NES"].to_numpy(dtype=float),
            result["padj"].to_numpy(dtype=float),
        )
    )
    representatives: list[tuple[int, set[int]]] = []
    next_cluster = 0
    for row_index in order[: min(int(top_n), len(order))]:
        members = set(np.asarray(member_columns[int(row_index)]).tolist())
        matched_cluster: int | None = None
        for cluster, representative_members in representatives:
            union = members | representative_members
            similarity = (
                len(members & representative_members) / len(union)
                if union
                else 1.0
            )
            if similarity >= float(threshold):
                matched_cluster = cluster
                break
        if matched_cluster is None:
            matched_cluster = next_cluster
            next_cluster += 1
            representatives.append((matched_cluster, members))
            result.iat[int(row_index), result.columns.get_loc("representative")] = True
        else:
            result.iat[int(row_index), result.columns.get_loc("representative")] = False
        result.iat[
            int(row_index),
            result.columns.get_loc("redundancy_cluster"),
        ] = matched_cluster
    return result


def _annotate_tf_names(
    frame: pd.DataFrame,
    *,
    peak_weights: np.ndarray,
    network: _Network,
    member_columns: list[np.ndarray],
    leading_edge_indices: list[np.ndarray],
    tf_context: dict[str, Any],
    max_terms: int = 200,
    top_tfs: int = 5,
) -> list[str]:
    output = [""] * len(frame)
    active_peaks = np.flatnonzero(peak_weights > 0)
    if active_peaks.size == 0:
        return output
    active_support = tf_context["matches"][active_peaks]
    tf_names = np.asarray(tf_context["tf_names"], dtype=str)
    ranked_rows = np.argsort(
        frame["padj"].to_numpy(dtype=np.float64),
        kind="stable",
    )[: min(int(max_terms), len(frame))]
    peak_importance = (
        peak_weights[active_peaks].astype(np.float64)
    )
    for row_index in ranked_rows:
        gene_indices = np.asarray(
            leading_edge_indices[int(row_index)]
            if int(row_index) < len(leading_edge_indices)
            else member_columns[int(row_index)],
            dtype=np.int64,
        )
        if gene_indices.size == 0:
            continue
        link_strength = np.asarray(
            network.matrix[active_peaks][:, gene_indices].sum(axis=1)
        ).ravel()
        peak_score = peak_importance * link_strength
        if peak_score.sum() <= 0:
            continue
        tf_scores = np.asarray(active_support.T.dot(peak_score)).ravel()
        top_indices = np.argsort(-tf_scores, kind="stable")
        selected: list[str] = []
        for index in top_indices:
            if tf_scores[index] <= 0:
                break
            name = str(tf_names[index])
            if name and name not in selected:
                selected.append(name)
            if len(selected) >= int(top_tfs):
                break
        output[int(row_index)] = ";".join(selected)
    return output


def _module_membership_frame(
    programs: Sequence[_Program],
    peak_names: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for program in programs:
        for index in program.peak_indices:
            key = (int(index), program.module)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "peak": str(peak_names[int(index)]),
                    "peak_index": int(index),
                    "module": program.module,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["peak", "peak_index", "module"],
    )


def _compute_pathway_activity(
    adata: ad.AnnData,
    normalized_peaks: sparse.csr_matrix,
    enrichment: pd.DataFrame,
    program_stats: Mapping[tuple[str, str], Mapping[str, Any]],
    network: _Network,
    *,
    max_terms: int,
) -> pd.DataFrame:
    ordered = enrichment.sort_values(
        ["padj", "NES"],
        ascending=[True, False],
        kind="stable",
    ).head(int(max_terms))
    columns: dict[str, np.ndarray] = {}
    for _, row in ordered.iterrows():
        group = str(row["group"])
        module = str(row["module"]) if pd.notna(row["module"]) else ""
        stats = program_stats.get((group, module))
        if stats is None:
            continue
        peak_weights: np.ndarray = stats["peak_weights"]
        term_members = stats.get("term_members_by_id", {})
        term_gene_indices = np.asarray(
            term_members.get(str(row["term_id"]), []),
            dtype=np.int64,
        )
        if term_gene_indices.size == 0:
            continue
        active_peaks = np.flatnonzero(peak_weights > 0)
        if active_peaks.size == 0:
            continue
        peak_static = np.maximum(peak_weights[active_peaks], 1e-12)
        peak_cells = normalized_peaks[:, active_peaks].multiply(
            peak_static[np.newaxis, :]
        )
        link_matrix = network.matrix[active_peaks][:, term_gene_indices]
        gene_cells = (peak_cells @ link_matrix).toarray()
        if gene_cells.shape[1] == 0:
            continue
        means = gene_cells.mean(axis=0, keepdims=True)
        stds = gene_cells.std(axis=0, keepdims=True)
        zscores = np.divide(
            gene_cells - means,
            stds,
            out=np.zeros_like(gene_cells),
            where=stds > 1e-9,
        )
        term_score = zscores.sum(axis=1) / np.sqrt(
            float(zscores.shape[1])
        )
        label_parts = [group]
        if module:
            label_parts.append(module)
        label_parts.append(str(row["term_name"]))
        columns["|".join(label_parts)] = term_score.astype(np.float32)
    if not columns:
        return pd.DataFrame(index=adata.obs_names)
    return pd.DataFrame(columns, index=adata.obs_names)


def _apply_coaccessibility_diffusion(
    adata: ad.AnnData,
    *,
    peak_matrix: str,
    peak_weights: np.ndarray,
    alpha: float,
    cor_cutoff: float,
) -> np.ndarray:
    del peak_matrix
    stored = adata.uns.get("co_accessibility")
    if stored is None:
        raise ValueError(
            "coaccessibility_diffusion requires adata.uns['co_accessibility']; "
            "run add_co_accessibility() first"
        )
    links = get_co_accessibility(
        adata,
        cor_cutoff=float(cor_cutoff),
        resolution=1,
        return_loops=False,
    )
    if links.empty:
        return peak_weights
    coordinates = get_peak_coordinates(adata)
    coordinate_lookup = {
        (
            str(row.chrom),
            int(row.start),
            int(row.end),
        ): index
        for index, row in enumerate(
            coordinates.itertuples(index=False)
        )
    }
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for link in links.itertuples(index=False):
        chrom = str(
            getattr(link, "seqnames", getattr(link, "chrom", ""))
        )
        key1 = (
            chrom,
            int(link.start1),
            int(link.end1),
        )
        key2 = (
            chrom,
            int(link.start2),
            int(link.end2),
        )
        index1 = coordinate_lookup.get(key1)
        index2 = coordinate_lookup.get(key2)
        if index1 is None or index2 is None:
            continue
        value = max(float(link.correlation), 0.0)
        rows.extend([index1, index2])
        cols.extend([index2, index1])
        data.extend([value, value])
    if not data:
        return peak_weights
    n_peaks = peak_weights.size
    adjacency = sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(n_peaks, n_peaks),
    )
    adjacency = adjacency + sparse.eye(n_peaks, format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    normalized = sparse.diags(
        np.divide(
            1.0,
            degree,
            out=np.zeros_like(degree),
            where=degree > 0,
        )
    ) @ adjacency
    diffused = (
        (1.0 - float(alpha)) * peak_weights
        + float(alpha) * np.asarray(normalized.dot(peak_weights)).ravel()
    )
    return np.maximum(diffused, 0.0)


def _normalize_method(method: str) -> str:
    key = str(method).strip().lower().replace(" ", "-")
    resolved = _METHOD_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"Unknown peak2go method {method!r}; use 'BAG-Peak2GO', "
            "'module', or 'tf'"
        )
    return resolved


def _validate_parameters(
    *,
    min_set_size: int,
    max_set_size: int,
    fragment_background_gap: int,
    nfr_length: int,
    fragment_threads: int,
    max_dist: int,
    distance_decay: float,
    metabolic_distance_decay: float,
    promoter_upstream: int,
    promoter_downstream: int,
    promoter_weight: float,
    gene_body_weight: float,
    distal_weight: float,
    n_top_peaks: int,
    n_modules: int,
    module_peaks: int,
    coaccessibility_diffusion: float,
    n_permutations: int,
    redundancy_threshold: float,
    max_pathway_terms: int,
) -> None:
    if min_set_size < 1 or max_set_size < min_set_size:
        raise ValueError("Require 1 <= min_set_size <= max_set_size")
    if fragment_background_gap < 0 or nfr_length < 1:
        raise ValueError(
            "fragment_background_gap must be non-negative and nfr_length positive"
        )
    if fragment_threads < 1:
        raise ValueError("fragment_threads must be positive")
    if max_dist < 0:
        raise ValueError("max_dist must be non-negative")
    if (
        distance_decay <= 0
        or metabolic_distance_decay <= 0
        or promoter_upstream < 0
        or promoter_downstream < 0
        or promoter_weight <= 0
        or gene_body_weight <= 0
        or distal_weight <= 0
    ):
        raise ValueError("Distance/region weights and decays must be positive")
    if n_top_peaks < 1 or n_modules < 1 or module_peaks < 1:
        raise ValueError(
            "n_top_peaks, n_modules, and module_peaks must be positive"
        )
    if not 0 <= coaccessibility_diffusion < 1:
        raise ValueError(
            "coaccessibility_diffusion must be in [0, 1)"
        )
    if n_permutations < 2:
        raise ValueError("n_permutations must be at least 2")
    if not 0 <= redundancy_threshold <= 1:
        raise ValueError("redundancy_threshold must be in [0, 1]")
    if max_pathway_terms < 1:
        raise ValueError("max_pathway_terms must be positive")


def _require_adata(adata: ad.AnnData) -> None:
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object")


__all__ = [
    "get_peak2go_results",
    "run_peak2go_enrichment",
]
