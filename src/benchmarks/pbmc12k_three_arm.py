"""Controlled baseline/direct-RAG/verified-RAG PBMC-12k clustering benchmark.

Only Leiden resolution may differ between arms. Repeated seeds measure
algorithmic stability on a fixed, label-isolated PCA representation; they are
not independent biological replicates.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from src.agents.parameter_agent import ParameterAgent
from src.agents.verifier_agent import VerifierAgent
from src.benchmarks.pbmc12k_preparation import (
    DEFAULT_MANIFEST,
    PBMC12KPreprocessingConfig,
    PreparedPBMC12K,
    load_and_prepare_pbmc12k,
)
from src.benchmarks.verified_rag_resolution_ablation import (
    _effective_neighbor_backend,
    _matrix_checksum,
)
from src.pipeline.cluster import run_leiden
from src.schemas.config import PipelineConfig
from src.schemas.state import Claim, PipelineState


EXPERIMENT_NAME = "PBMC-12k controlled three-arm Leiden-resolution benchmark v2"
EXPERIMENT_PROTOCOL_VERSION = "2.0"
REPLICATE_TYPE = "algorithmic_seed_stability"
STABILITY_SCOPE = "Leiden algorithmic seed stability on a fixed PCA representation and fixed neighbor graph."
FIXED_PREPROCESSING_SEED = 0
FIXED_NEIGHBOR_SEED = 0
SILHOUETTE_SAMPLE_SEED = 0
SILHOUETTE_SAMPLE_SIZE = 2000
SILHOUETTE_SAMPLING_METHOD = "numpy_generator_choice_without_replacement_preserve_draw_order"
DIRECT_FALLBACK_POLICY = "If no valid cited resolution claim is proposed, use the trusted baseline resolution and record the failure."
DIRECT_RESOLUTION_RANGE = (0.0, 3.0)
STANDARD_DEVIATION_DDOF = 0
ARMS = ("baseline", "direct_rag", "verified_rag")
METRICS = ("ari", "nmi", "n_clusters", "sampled_silhouette_leiden_pca")


@dataclass(frozen=True)
class ThreeArmSetup:
    baseline_config: PipelineConfig
    direct_rag_config: PipelineConfig
    verified_rag_config: PipelineConfig
    provenance: dict[str, Any]
    verifier_audit: list[dict[str, Any]]


def _claim_dict(claim: Claim) -> dict[str, Any]:
    return {
        "parameter": claim.parameter,
        "value": copy.deepcopy(claim.value),
        "pmid": claim.pmid,
        "tissue": claim.tissue,
        "verified": bool(claim.verified),
        "confidence": claim.confidence,
        "pmcid": getattr(claim, "pmcid", None),
        "doi": getattr(claim, "doi", None),
        "title": getattr(claim, "title", None),
        "year": getattr(claim, "year", None),
        "snippet": getattr(claim, "snippet", None),
        "retrieval_score": getattr(claim, "retrieval_score", None),
        "evidence_id": getattr(claim, "evidence_id", None),
        "document_id": getattr(claim, "document_id", None),
        "source_passage_sha256": getattr(claim, "source_passage_sha256", None),
        "evidence_outcome": getattr(claim, "evidence_outcome", None),
        "evidence_detail": copy.deepcopy(getattr(claim, "evidence_detail", {})),
    }


def _resolution_only_config(trusted: PipelineConfig, value: Any) -> PipelineConfig:
    values = trusted.model_dump()
    values["resolution"] = value
    return PipelineConfig.model_validate(values)


def _assert_arm_parity(setup: ThreeArmSetup) -> None:
    baseline = setup.baseline_config.model_dump()
    for name, config in (
        ("direct_rag", setup.direct_rag_config),
        ("verified_rag", setup.verified_rag_config),
    ):
        candidate = config.model_dump()
        for field, value in baseline.items():
            if field != "resolution" and candidate[field] != value:
                raise AssertionError(f"{name} non-resolution field differs: {field}")


def _direct_resolution(claim: Claim | None, trusted: PipelineConfig) -> tuple[float, str, list[str]]:
    if claim is None:
        return trusted.resolution, "fallback_missing_resolution_claim", ["missing_resolution_claim"]
    reasons = []
    try:
        value = float(claim.value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
        reasons.append("not_numeric")
    if not math.isfinite(value):
        reasons.append("not_finite")
    lo, hi = DIRECT_RESOLUTION_RANGE
    if math.isfinite(value) and not lo <= value <= hi:
        reasons.append("outside_predeclared_range_0_to_3")
    if not claim.pmid:
        reasons.append("missing_citation")
    if reasons:
        return trusted.resolution, "fallback_invalid_resolution_claim", reasons
    try:
        validated = _resolution_only_config(trusted, value)
    except (TypeError, ValueError) as exc:
        return trusted.resolution, "fallback_schema_invalid_resolution", [type(exc).__name__]
    return validated.resolution, "accepted_direct_proposal", []


def build_three_arm_configs(
    trusted_config: PipelineConfig, tissue: str = "PBMC", disease: str = ""
) -> ThreeArmSetup:
    """Invoke real agents while permitting resolution as the sole arm difference."""
    trusted = trusted_config.model_copy(deep=True)
    state = PipelineState(
        input_path="<pbmc12k-benchmark-config-only>",
        tissue=tissue,
        disease=disease,
        config=trusted.model_copy(deep=True),
    )
    ParameterAgent().run(state)
    original_claims = copy.deepcopy(state.claims)
    proposed_config = copy.deepcopy(state.proposed_config)
    resolution_claims = [c for c in original_claims if c.parameter == "resolution"]
    # A1 (direct RAG) = first resolution claim retrieved from KB-1. Reviewed manifest
    # records are A2's input and must not leak into A1.
    kb1_claims = [c for c in resolution_claims if c.retrieval_source != "reviewed_evidence_manifest"]
    proposed_resolution_claim = kb1_claims[0] if kb1_claims else None
    direct_resolution, direct_status, direct_reasons = _direct_resolution(
        proposed_resolution_claim, trusted
    )
    direct = _resolution_only_config(trusted, direct_resolution)

    state.claims = copy.deepcopy(resolution_claims)
    VerifierAgent().run(state)
    verified = state.config.model_copy(deep=True)
    setup = ThreeArmSetup(
        baseline_config=trusted.model_copy(deep=True),
        direct_rag_config=direct,
        verified_rag_config=verified,
        provenance={},
        verifier_audit=copy.deepcopy(state.log),
    )
    _assert_arm_parity(setup)
    if trusted_config.model_dump() != trusted.model_dump():
        raise AssertionError("Trusted configuration was mutated")

    finalization = next(
        (
            event["detail"]
            for event in reversed(state.log)
            if event["action"] == "parameter_finalized"
            and event["detail"].get("parameter") == "resolution"
        ),
        None,
    )
    provenance = {
        "permitted_difference": ["resolution"],
        "direct_fallback_policy": DIRECT_FALLBACK_POLICY,
        "direct_valid_range": list(DIRECT_RESOLUTION_RANGE),
        "baseline_resolution": trusted.resolution,
        "direct_proposed_resolution": (
            copy.deepcopy(proposed_resolution_claim.value)
            if proposed_resolution_claim is not None
            else None
        ),
        "direct_effective_resolution": direct.resolution,
        "direct_resolution_status": direct_status,
        "direct_failure_reasons": direct_reasons,
        "verified_effective_resolution": verified.resolution,
        "verification_outcome": (
            finalization.get("source") if finalization else "no_resolution_claim_baseline_retained"
        ),
        "full_original_rag_claims": [_claim_dict(c) for c in original_claims],
        "resolution_claims_sent_to_verifier": [_claim_dict(c) for c in resolution_claims],
        "post_verification_resolution_claims": [_claim_dict(c) for c in state.claims],
        "excluded_non_resolution_claims": [
            _claim_dict(c) for c in original_claims if c.parameter != "resolution"
        ],
        "proposed_config": proposed_config.model_dump() if proposed_config else None,
        "baseline_config": trusted.model_dump(),
        "direct_rag_config": direct.model_dump(),
        "verified_rag_config": verified.model_dump(),
        "verifier_decisions": [
            copy.deepcopy(event)
            for event in state.log
            if event["agent"] == "verifier"
        ],
    }
    return ThreeArmSetup(trusted, direct, verified, provenance, copy.deepcopy(state.log))


def build_shared_neighbor_graph(adata: ad.AnnData, config: PipelineConfig, seed: int) -> ad.AnnData:
    if "X_pca" not in adata.obsm:
        raise ValueError("Prepared PBMC-12k data must contain X_pca")
    shared = adata.copy()
    sc.pp.neighbors(
        shared,
        n_pcs=min(config.n_pcs, shared.obsm["X_pca"].shape[1]),
        use_rep="X_pca",
        random_state=seed,
    )
    return shared


def cluster_three_arms(
    shared: ad.AnnData,
    setup: ThreeArmSetup,
    seed: int,
    *,
    runtime_sink: dict[str, float] | None = None,
) -> dict[str, ad.AnnData]:
    """Run production Leiden independently on three copies of one graph."""
    configs = {
        "baseline": setup.baseline_config,
        "direct_rag": setup.direct_rag_config,
        "verified_rag": setup.verified_rag_config,
    }
    clustered: dict[str, ad.AnnData] = {}
    for arm, config in configs.items():
        started = time.perf_counter()
        clustered[arm] = run_leiden(
            shared.copy(), resolution=config.resolution, random_state=int(seed)
        )
        if runtime_sink is not None:
            runtime_sink[arm] = float(time.perf_counter() - started)
    return clustered


def select_silhouette_cell_ids(
    obs_names: Iterable[Any],
    *,
    sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    seed: int = SILHOUETTE_SAMPLE_SEED,
) -> tuple[list[str], str]:
    """Select one ordered, deterministic sample without using labels."""
    cell_ids = list(map(str, obs_names))
    if sample_size <= 0 or sample_size > len(cell_ids):
        raise ValueError("silhouette sample_size must be between 1 and the retained cell count")
    positions = np.random.default_rng(seed).choice(
        len(cell_ids), size=sample_size, replace=False
    )
    sampled = [cell_ids[int(position)] for position in positions]
    checksum = _json_sha256(sampled)
    return sampled, checksum


def calculate_metrics(
    clustered: ad.AnnData,
    ground_truth: pd.Series,
    *,
    silhouette_cell_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    if "leiden" not in clustered.obs:
        raise ValueError("Clustered data is missing leiden labels")
    if list(map(str, clustered.obs_names)) != list(map(str, ground_truth.index)):
        raise ValueError("Ground-truth cell order does not match clustered cells")
    predicted = clustered.obs["leiden"].astype(str)
    truth = ground_truth.astype(str)
    n_clusters = int(predicted.nunique())
    sampled_ids = (
        list(map(str, silhouette_cell_ids))
        if silhouette_cell_ids is not None
        else list(map(str, clustered.obs_names))
    )
    if len(sampled_ids) != len(set(sampled_ids)):
        raise ValueError("Silhouette sample contains duplicate cell IDs")
    index = pd.Index(map(str, clustered.obs_names))
    positions = index.get_indexer(sampled_ids)
    if np.any(positions < 0):
        raise ValueError("Silhouette sample contains unknown cell IDs")
    sampled_predicted = predicted.iloc[positions]
    sampled_n_clusters = int(sampled_predicted.nunique())
    silhouette, reason = None, None
    silhouette_started = time.perf_counter()
    if sampled_n_clusters < 2:
        reason = "fewer_than_two_clusters"
    elif sampled_n_clusters >= len(sampled_ids):
        reason = "clusters_not_fewer_than_cells"
    else:
        silhouette = float(
            silhouette_score(clustered.obsm["X_pca"][positions], sampled_predicted)
        )
    silhouette_runtime = float(time.perf_counter() - silhouette_started)
    return {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
        "n_clusters": n_clusters,
        "sampled_silhouette_leiden_pca": silhouette,
        "silhouette_undefined_reason": reason,
        "silhouette_runtime_seconds": silhouette_runtime,
        "silhouette_sample_size": len(sampled_ids),
    }


def _paired_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "range": float(np.max(values) - np.min(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "replicate_type": REPLICATE_TYPE,
        "stability_scope": STABILITY_SCOPE,
        "independent_biological_replicates": False,
        "standard_deviation_ddof": STANDARD_DEVIATION_DDOF,
        "n_seeds": len(rows),
    }
    for metric in METRICS:
        for arm in ARMS:
            values = [row[arm][metric] for row in rows if row[arm][metric] is not None]
            summary[f"{arm}_{metric}"] = (
                {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=STANDARD_DEVIATION_DDOF)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
                if values
                else None
            )
        for comparison, left, right in (
            ("direct_rag_minus_baseline", "direct_rag", "baseline"),
            ("verified_rag_minus_baseline", "verified_rag", "baseline"),
            ("verified_rag_minus_direct_rag", "verified_rag", "direct_rag"),
        ):
            paired = [
                row[left][metric] - row[right][metric]
                for row in rows
                if row[left][metric] is not None and row[right][metric] is not None
            ]
            summary[f"paired_{comparison}_{metric}"] = paired
            summary[f"paired_{comparison}_{metric}_summary"] = _paired_summary(paired)
    return summary


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def execute_prepared_benchmark(
    prepared: PreparedPBMC12K,
    setup: ThreeArmSetup,
    seeds: Iterable[int],
    *,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
) -> list[dict[str, Any]]:
    """Cluster an already prepared dataset; ground truth remains external."""
    if any(column in prepared.adata.obs for column in ("labels", "str_labels")):
        raise AssertionError("Ground-truth labels leaked into clustering AnnData")
    _assert_arm_parity(setup)
    seed_list = list(map(int, seeds))
    if not seed_list:
        raise ValueError("At least one Leiden seed is required")
    pca_checksum = _matrix_checksum(prepared.adata.obsm["X_pca"])
    cell_order = list(map(str, prepared.adata.obs_names))
    cell_order_checksum = _json_sha256(cell_order)
    sampled_cell_ids, sample_checksum = select_silhouette_cell_ids(
        cell_order, sample_size=silhouette_sample_size, seed=SILHOUETTE_SAMPLE_SEED
    )
    graph_started = time.perf_counter()
    shared = build_shared_neighbor_graph(
        prepared.adata, setup.baseline_config, FIXED_NEIGHBOR_SEED
    )
    graph_runtime = float(time.perf_counter() - graph_started)
    connectivities_checksum = _matrix_checksum(shared.obsp["connectivities"])
    distances_checksum = _matrix_checksum(shared.obsp["distances"])
    backend = _effective_neighbor_backend(shared)
    if list(map(str, shared.obs_names)) != cell_order:
        raise AssertionError("Neighbor construction changed retained cell ordering")
    rows = []
    resolutions = {
        "baseline": setup.baseline_config.resolution,
        "direct_rag": setup.direct_rag_config.resolution,
        "verified_rag": setup.verified_rag_config.resolution,
    }
    for seed in seed_list:
        leiden_runtimes: dict[str, float] = {}
        clustered = cluster_three_arms(
            shared, setup, seed, runtime_sink=leiden_runtimes
        )
        result: dict[str, Any] = {
            "seed": seed,
            "effective_neighbor_seed": FIXED_NEIGHBOR_SEED,
            "pca_sha256": pca_checksum,
            "connectivities_sha256": connectivities_checksum,
            "distances_sha256": distances_checksum,
            "cell_order_sha256": cell_order_checksum,
            "nearest_neighbor_backend": backend,
            "neighbor_graph_runtime_seconds": graph_runtime,
            "silhouette_sampling_method": SILHOUETTE_SAMPLING_METHOD,
            "silhouette_sampling_seed": SILHOUETTE_SAMPLE_SEED,
            "silhouette_sample_size": len(sampled_cell_ids),
            "silhouette_sampled_cell_ids_sha256": sample_checksum,
        }
        for arm in ARMS:
            arm_data = clustered[arm]
            if arm_data is shared:
                raise AssertionError(f"{arm} reused the mutable shared AnnData")
            if _matrix_checksum(arm_data.obsm["X_pca"]) != pca_checksum:
                raise AssertionError(f"{arm} changed the shared PCA")
            if list(map(str, arm_data.obs_names)) != cell_order:
                raise AssertionError(f"{arm} changed retained cell ordering")
            if (
                _matrix_checksum(arm_data.obsp["connectivities"])
                != connectivities_checksum
                or _matrix_checksum(arm_data.obsp["distances"]) != distances_checksum
            ):
                raise AssertionError(f"{arm} changed the shared neighbor graph")
            metrics = calculate_metrics(
                arm_data,
                prepared.ground_truth,
                silhouette_cell_ids=sampled_cell_ids,
            )
            metrics.update(
                {
                    "resolution": resolutions[arm],
                    "effective_leiden_seed": seed,
                    "leiden_runtime_seconds": leiden_runtimes[arm],
                }
            )
            result[arm] = metrics
        if (
            _matrix_checksum(shared.obsm["X_pca"]) != pca_checksum
            or _matrix_checksum(shared.obsp["connectivities"]) != connectivities_checksum
            or _matrix_checksum(shared.obsp["distances"]) != distances_checksum
            or _json_sha256(list(map(str, shared.obs_names))) != cell_order_checksum
        ):
            raise AssertionError("Shared fixed representation was mutated")
        rows.append(result)
    return rows


def _new_run_dir(output_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_root / f"pbmc12k_three_arm_v2_{stamp}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_outputs(
    output_root: str | Path,
    manifest: dict[str, Any],
    setup: ThreeArmSetup,
    rows: list[dict[str, Any]],
    ground_truth: pd.Series | None = None,
) -> Path:
    run_dir = _new_run_dir(Path(output_root))
    payloads = {
        "experiment_manifest.json": manifest,
        "rag_and_verifier_provenance.json": setup.provenance,
        "verifier_audit.json": setup.verifier_audit,
        "results.json": {"per_seed": rows, "summary": summarize(rows)},
    }
    for name, payload in payloads.items():
        (run_dir / name).write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
    if ground_truth is not None:
        pd.DataFrame(
            {
                "cell_id": list(map(str, ground_truth.index)),
                "ground_truth_label": ground_truth.astype(str).tolist(),
            }
        ).to_csv(run_dir / "ground_truth_labels.csv", index=False)
    with (run_dir / "per_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "seed", "arm", "effective_neighbor_seed", "effective_leiden_seed",
            "nearest_neighbor_backend", "pca_sha256", "connectivities_sha256",
            "distances_sha256", "cell_order_sha256", "resolution", "ari", "nmi",
            "n_clusters", "sampled_silhouette_leiden_pca",
            "silhouette_undefined_reason", "silhouette_sampling_method",
            "silhouette_sampling_seed", "silhouette_sample_size",
            "silhouette_sampled_cell_ids_sha256", "neighbor_graph_runtime_seconds",
            "leiden_runtime_seconds", "silhouette_runtime_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for arm in ARMS:
                metrics = row[arm]
                writer.writerow(
                    {
                        "seed": row["seed"],
                        "arm": arm,
                        "effective_neighbor_seed": row["effective_neighbor_seed"],
                        "effective_leiden_seed": metrics["effective_leiden_seed"],
                        "nearest_neighbor_backend": row["nearest_neighbor_backend"],
                        "pca_sha256": row["pca_sha256"],
                        "connectivities_sha256": row["connectivities_sha256"],
                        "distances_sha256": row["distances_sha256"],
                        "cell_order_sha256": row["cell_order_sha256"],
                        "resolution": metrics["resolution"],
                        "ari": metrics["ari"],
                        "nmi": metrics["nmi"],
                        "n_clusters": metrics["n_clusters"],
                        "sampled_silhouette_leiden_pca": metrics["sampled_silhouette_leiden_pca"],
                        "silhouette_undefined_reason": metrics["silhouette_undefined_reason"],
                        "silhouette_sampling_method": row["silhouette_sampling_method"],
                        "silhouette_sampling_seed": row["silhouette_sampling_seed"],
                        "silhouette_sample_size": row["silhouette_sample_size"],
                        "silhouette_sampled_cell_ids_sha256": row["silhouette_sampled_cell_ids_sha256"],
                        "neighbor_graph_runtime_seconds": row["neighbor_graph_runtime_seconds"],
                        "leiden_runtime_seconds": metrics["leiden_runtime_seconds"],
                        "silhouette_runtime_seconds": metrics["silhouette_runtime_seconds"],
                    }
                )
    return run_dir


def run_pbmc12k_three_arm_benchmark(
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    seeds: Iterable[int] = (0,),
    output_root: str | Path = "benchmarks/controlled_runs",
    tissue: str = "PBMC",
    disease: str = "",
    trusted_config: PipelineConfig | None = None,
) -> Path:
    """Run the real benchmark. Ground truth is used only after clustering."""
    total_started = time.perf_counter()
    trusted = (trusted_config or PipelineConfig()).model_copy(deep=True)
    if trusted.use_harmony:
        raise ValueError(
            "This fixed-PCA benchmark does not apply Harmony; use_harmony must be False"
        )
    preparation_config = PBMC12KPreprocessingConfig(
        target_sum=trusted.target_sum,
        n_hvg=trusted.n_hvg,
        n_pcs=trusted.n_pcs,
        random_state=FIXED_PREPROCESSING_SEED,
    )
    preparation_started = time.perf_counter()
    prepared = load_and_prepare_pbmc12k(
        manifest_path, config=preparation_config
    )
    preparation_runtime = float(time.perf_counter() - preparation_started)
    setup = build_three_arm_configs(trusted, tissue=tissue, disease=disease)
    seed_list = list(map(int, seeds))
    rows = execute_prepared_benchmark(prepared, setup, seed_list)
    total_compute_runtime = float(time.perf_counter() - total_started)
    preparation_hash = _json_sha256(prepared.provenance)
    manifest = {
        "experiment": EXPERIMENT_NAME,
        "experiment_protocol_version": EXPERIMENT_PROTOCOL_VERSION,
        "replicate_type": REPLICATE_TYPE,
        "stability_scope": STABILITY_SCOPE,
        "independent_biological_replicates": False,
        "significance_tests": None,
        "standard_deviation_ddof": STANDARD_DEVIATION_DDOF,
        "permitted_arm_difference": ["resolution"],
        "direct_fallback_policy": DIRECT_FALLBACK_POLICY,
        "canonical_dataset_manifest": str(manifest_path),
        "input_sha256": prepared.provenance["input_sha256"],
        "preparation_provenance_sha256": preparation_hash,
        "preparation": prepared.provenance,
        "ground_truth_sha256": _json_sha256(
            list(zip(map(str, prepared.ground_truth.index), prepared.ground_truth.astype(str)))
        ),
        "ground_truth_storage": "ground_truth_labels.csv; never inserted into clustering AnnData",
        "rag_and_verifier": setup.provenance,
        "verifier_audit_sha256": _json_sha256(setup.verifier_audit),
        "effective_resolutions": {
            "baseline": setup.baseline_config.resolution,
            "direct_rag": setup.direct_rag_config.resolution,
            "verified_rag": setup.verified_rag_config.resolution,
        },
        "fixed_preprocessing_pca_seed": FIXED_PREPROCESSING_SEED,
        "fixed_neighbor_seed": FIXED_NEIGHBOR_SEED,
        "variable_leiden_seeds": seed_list,
        "seeds": seed_list,
        "fixed_representation": {
            "pca_sha256": rows[0]["pca_sha256"],
            "connectivities_sha256": rows[0]["connectivities_sha256"],
            "distances_sha256": rows[0]["distances_sha256"],
            "cell_order_sha256": rows[0]["cell_order_sha256"],
            "nearest_neighbor_backend": rows[0]["nearest_neighbor_backend"],
        },
        "silhouette_protocol": {
            "metric": "sampled_silhouette_leiden_pca",
            "historical_metric_comparability": "not_comparable_to_full_data_exact_silhouette",
            "sampling_method": SILHOUETTE_SAMPLING_METHOD,
            "sampling_seed": SILHOUETTE_SAMPLE_SEED,
            "requested_sample_size": SILHOUETTE_SAMPLE_SIZE,
            "effective_sample_size": rows[0]["silhouette_sample_size"],
            "ordered_sampled_cell_ids_sha256": rows[0]["silhouette_sampled_cell_ids_sha256"],
        },
        "runtime_provenance": {
            "dataset_load_validation_preprocessing_pca_runtime_seconds": preparation_runtime,
            "neighbor_graph_construction_runtime_seconds": rows[0]["neighbor_graph_runtime_seconds"],
            "total_benchmark_runtime_seconds": total_compute_runtime,
            "total_compute_runtime_seconds": total_compute_runtime,
            "total_runtime_definition": "start through completed metrics; excludes output serialization",
            "per_arm_trial_runtimes_location": "results.json and per_seed_metrics.csv",
        },
        "software_versions": prepared.provenance.get("software_versions", {}),
        "leiden_implementation": (
            "production src.pipeline.cluster.run_leiden: igraph, "
            "n_iterations=2, directed=False"
        ),
        "excluded_steps": ["UMAP", "SingleR", "marker ranking", "annotation"],
        "harmony_applied": False,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    return write_outputs(output_root, manifest, setup, rows, prepared.ground_truth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output-root", default="benchmarks/controlled_runs")
    args = parser.parse_args()
    print(
        run_pbmc12k_three_arm_benchmark(
            manifest_path=args.manifest,
            seeds=args.seeds,
            output_root=args.output_root,
        )
    )


if __name__ == "__main__":
    main()
