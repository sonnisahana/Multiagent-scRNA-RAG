"""Controlled baseline-vs-verified-RAG Leiden-resolution ablation.

Only resolution may differ. One neighbor graph is shared per seed. Repeated
seeds measure Leiden seed stability on a fixed PCA representation and neighbor
graph, not independent biological replication.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import numpy as np

from src.agents.parameter_agent import ParameterAgent
from src.agents.verifier_agent import VerifierAgent
from src.pipeline.cluster import run_leiden
from src.schemas.config import PipelineConfig
from src.schemas.state import Claim, PipelineState

EXPERIMENT_NAME = "verified-RAG resolution ablation"
REPLICATE_TYPE = "algorithmic_seed_stability"
STABILITY_SCOPE = "Leiden seed stability on a fixed PCA representation and neighbor graph"
STANDARD_DEVIATION_DDOF = 0


@dataclass(frozen=True)
class VerifiedResolutionSetup:
    baseline_config: PipelineConfig
    rag_config: PipelineConfig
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


def _assert_resolution_only_parity(
    baseline: PipelineConfig, rag: PipelineConfig
) -> None:
    baseline_values, rag_values = baseline.model_dump(), rag.model_dump()
    for field, value in baseline_values.items():
        if field != "resolution" and rag_values[field] != value:
            raise AssertionError(f"Non-resolution field differs: {field}")


def build_verified_resolution_configs(
    trusted_config: PipelineConfig, tissue: str, disease: str = ""
) -> VerifiedResolutionSetup:
    """Invoke real agents, permitting only resolution claims into verification."""
    trusted_snapshot = trusted_config.model_copy(deep=True)
    baseline = trusted_snapshot.model_copy(deep=True)
    state = PipelineState(
        input_path="<benchmark-config-only>",
        tissue=tissue,
        disease=disease,
        config=trusted_snapshot.model_copy(deep=True),
    )
    ParameterAgent().run(state)

    # VerifierAgent may replace values in Claim objects, so preserve proposals.
    original_claims = copy.deepcopy(state.claims)
    proposed_config = (
        state.proposed_config.model_copy(deep=True)
        if state.proposed_config is not None
        else None
    )
    state.claims = copy.deepcopy(
        [c for c in original_claims if c.parameter == "resolution"]
    )
    excluded = copy.deepcopy(
        [c for c in original_claims if c.parameter != "resolution"]
    )
    VerifierAgent().run(state)
    rag = state.config.model_copy(deep=True)

    _assert_resolution_only_parity(baseline, rag)
    if trusted_config.model_dump() != trusted_snapshot.model_dump():
        raise AssertionError("Trusted configuration was mutated")

    proposed_claim = next(
        (c for c in original_claims if c.parameter == "resolution"), None
    )
    final_claim = next(
        (c for c in state.claims if c.parameter == "resolution"), None
    )
    finalization = next(
        (
            e["detail"]
            for e in reversed(state.log)
            if e["action"] == "parameter_finalized"
            and e["detail"].get("parameter") == "resolution"
        ),
        None,
    )
    outcome = (
        finalization["source"]
        if finalization is not None
        else "no_resolution_claim_baseline_retained"
    )
    provenance = {
        "experiment": EXPERIMENT_NAME,
        "permitted_difference": ["resolution"],
        "baseline_resolution": baseline.resolution,
        "proposed_resolution": (
            copy.deepcopy(proposed_claim.value)
            if proposed_claim is not None
            else (proposed_config.resolution if proposed_config else None)
        ),
        "approved_resolution": rag.resolution,
        "verification_outcome": outcome,
        "verified": bool(final_claim is not None and final_claim.verified),
        "citation": (
            {
                "pmid": final_claim.pmid,
                "tissue": final_claim.tissue,
                "confidence": final_claim.confidence,
            }
            if final_claim is not None
            else None
        ),
        "original_proposed_claims": [_claim_dict(c) for c in original_claims],
        "excluded_non_resolution_claims": [_claim_dict(c) for c in excluded],
        "verified_resolution_claims": [_claim_dict(c) for c in state.claims],
        "proposed_config": proposed_config.model_dump() if proposed_config else None,
        "baseline_config": baseline.model_dump(),
        "verified_rag_config": rag.model_dump(),
    }
    return VerifiedResolutionSetup(
        baseline, rag, provenance, copy.deepcopy(state.log)
    )


def build_shared_neighbor_graph(adata, config: PipelineConfig, seed: int):
    import scanpy as sc

    if "X_pca" not in adata.obsm:
        raise ValueError("Controlled benchmark requires X_pca")
    shared = adata.copy()
    sc.pp.neighbors(
        shared,
        n_pcs=min(config.n_pcs, shared.obsm["X_pca"].shape[1]),
        use_rep="X_pca",
        random_state=seed,
    )
    return shared


def _matrix_checksum(matrix) -> str:
    """Hash array metadata and storage so shape/dtype changes are detectable."""
    digest = hashlib.sha256()
    metadata = {
        "shape": list(map(int, matrix.shape)),
        "dtype": str(matrix.dtype),
        "format": getattr(matrix, "format", "dense"),
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    if hasattr(matrix, "indices"):
        for values in (matrix.data, matrix.indices, matrix.indptr):
            digest.update(np.ascontiguousarray(values).tobytes())
    else:
        digest.update(np.ascontiguousarray(matrix).tobytes())
    return digest.hexdigest()


def _effective_neighbor_backend(adata) -> str:
    """Return only backend metadata persisted by Scanpy; otherwise be explicit."""
    params = adata.uns.get("neighbors", {}).get("params", {})
    backend = params.get("transformer")
    return backend if isinstance(backend, str) and backend else "unknown"


def cluster_from_shared_graph(shared, resolution: float, seed: int):
    """Use production run_leiden settings for each copy of the shared graph."""
    return run_leiden(shared.copy(), resolution=resolution, random_state=seed)


def calculate_metrics(adata, label_key: str) -> dict[str, Any]:
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        silhouette_score,
    )

    if label_key not in adata.obs:
        raise ValueError(f"Missing ground-truth label column: {label_key}")
    predicted = adata.obs["leiden"].astype(str)
    truth = adata.obs[label_key].astype(str)
    n_clusters = int(predicted.nunique())
    silhouette, reason = None, None
    if n_clusters < 2:
        reason = "fewer_than_two_clusters"
    elif n_clusters >= adata.n_obs:
        reason = "clusters_not_fewer_than_cells"
    else:
        silhouette = float(silhouette_score(adata.obsm["X_pca"], predicted))
    return {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
        "n_clusters": n_clusters,
        "silhouette_leiden_pca": silhouette,
        "silhouette_undefined_reason": reason,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        "replicate_type": REPLICATE_TYPE,
        "stability_scope": STABILITY_SCOPE,
        "note": "Seeds assess algorithmic stability, not independent replication.",
        "standard_deviation_ddof": STANDARD_DEVIATION_DDOF,
        "n_seeds": len(rows),
    }
    for metric in ("ari", "nmi", "n_clusters", "silhouette_leiden_pca"):
        for arm in ("baseline", "verified_rag"):
            values = [
                r[arm][metric] for r in rows if r[arm][metric] is not None
            ]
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
        paired = [
            r["verified_rag"][metric] - r["baseline"][metric]
            for r in rows
            if r["verified_rag"][metric] is not None
            and r["baseline"][metric] is not None
        ]
        summary[f"paired_delta_{metric}"] = paired
        summary[f"paired_delta_{metric}_summary"] = (
            {
                "median": float(np.median(paired)),
                "range": float(np.max(paired) - np.min(paired)),
                "min": float(np.min(paired)),
                "max": float(np.max(paired)),
            }
            if paired
            else None
        )
    return summary


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _new_run_dir(output_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_root / f"verified_rag_resolution_{stamp}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_outputs(
    output_root: str | Path,
    manifest: dict[str, Any],
    setup: VerifiedResolutionSetup,
    rows: list[dict[str, Any]],
) -> Path:
    """Write a new bundle without reusing or overwriting an existing run."""
    run_dir = _new_run_dir(Path(output_root))
    payloads = {
        "manifest.json": manifest,
        "configuration.json": setup.provenance,
        "verifier_audit.json": setup.verifier_audit,
        "results.json": {"per_seed": rows, "summary": _summarize(rows)},
    }
    for name, payload in payloads.items():
        (run_dir / name).write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
    with (run_dir / "per_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "arm",
                "effective_neighbor_seed",
                "effective_leiden_seed",
                "nearest_neighbor_backend",
                "x_pca_sha256",
                "connectivities_sha256",
                "distances_sha256",
                "resolution",
                "ari",
                "nmi",
                "n_clusters",
                "silhouette_leiden_pca",
            ]
        )
        for row in rows:
            for arm in ("baseline", "verified_rag"):
                m = row[arm]
                writer.writerow(
                    [
                        row["seed"],
                        arm,
                        row.get("effective_neighbor_seed", row["seed"]),
                        row.get(f"effective_{arm}_leiden_seed", row["seed"]),
                        row.get("nearest_neighbor_backend", "unknown"),
                        row.get("x_pca_sha256", ""),
                        row.get(
                            "connectivities_sha256",
                            row.get("shared_graph_checksum", ""),
                        ),
                        row.get("distances_sha256", ""),
                        m["resolution"],
                        m["ari"],
                        m["nmi"],
                        m["n_clusters"],
                        m["silhouette_leiden_pca"],
                    ]
                )
    return run_dir


def run_verified_rag_resolution_ablation(
    dataset: str | Path,
    label_key: str = "bulk_labels",
    tissue: str = "PBMC",
    disease: str = "",
    seeds: Iterable[int] = (0,),
    output_root: str | Path = "benchmarks/controlled_runs",
) -> Path:
    """Execute the real experiment; ground truth is used only for metrics."""
    import anndata as ad

    dataset_path, seed_list = Path(dataset).resolve(), list(seeds)
    source = ad.read_h5ad(dataset_path)
    if label_key not in source.obs or "X_pca" not in source.obsm:
        raise ValueError("Dataset must contain the label column and X_pca")
    trusted = PipelineConfig()
    setup = build_verified_resolution_configs(trusted, tissue, disease)
    rows = []
    for seed in seed_list:
        effective_seed = int(seed)
        shared = build_shared_neighbor_graph(source, trusted, effective_seed)
        x_pca_checksum = _matrix_checksum(shared.obsm["X_pca"])
        connectivities_checksum = _matrix_checksum(shared.obsp["connectivities"])
        distances_checksum = _matrix_checksum(shared.obsp["distances"])
        neighbor_backend = _effective_neighbor_backend(shared)
        baseline = cluster_from_shared_graph(
            shared, setup.baseline_config.resolution, effective_seed
        )
        rag = cluster_from_shared_graph(
            shared, setup.rag_config.resolution, effective_seed
        )
        if not baseline.obs_names.equals(rag.obs_names):
            raise AssertionError("Cell order differs between arms")
        if not np.array_equal(baseline.obsm["X_pca"], rag.obsm["X_pca"]):
            raise AssertionError("PCA differs between arms")
        for arm in (baseline, rag):
            if _matrix_checksum(arm.obsm["X_pca"]) != x_pca_checksum:
                raise AssertionError("Shared PCA representation changed")
            if (
                _matrix_checksum(arm.obsp["connectivities"])
                != connectivities_checksum
                or _matrix_checksum(arm.obsp["distances"]) != distances_checksum
            ):
                raise AssertionError("Shared neighbor graph changed")
        base_metrics = calculate_metrics(baseline, label_key)
        rag_metrics = calculate_metrics(rag, label_key)
        base_metrics["resolution"] = setup.baseline_config.resolution
        rag_metrics["resolution"] = setup.rag_config.resolution
        rows.append(
            {
                "seed": effective_seed,
                "effective_neighbor_seed": effective_seed,
                "effective_baseline_leiden_seed": effective_seed,
                "effective_verified_rag_leiden_seed": effective_seed,
                "nearest_neighbor_backend": neighbor_backend,
                "x_pca_sha256": x_pca_checksum,
                "connectivities_sha256": connectivities_checksum,
                "distances_sha256": distances_checksum,
                # Backward-compatible alias for existing result consumers.
                "shared_graph_checksum": connectivities_checksum,
                "baseline": base_metrics,
                "verified_rag": rag_metrics,
            }
        )
    manifest = {
        "experiment": EXPERIMENT_NAME,
        "stability_scope": STABILITY_SCOPE,
        "replicate_type": REPLICATE_TYPE,
        "dataset": str(dataset_path),
        "dataset_sha256": _file_sha256(dataset_path),
        "shape": [int(source.n_obs), int(source.n_vars)],
        "label_key": label_key,
        "n_ground_truth_labels": int(source.obs[label_key].nunique()),
        "cell_order_sha256": hashlib.sha256(
            "\n".join(map(str, source.obs_names)).encode()
        ).hexdigest(),
        "pca_shape": list(map(int, source.obsm["X_pca"].shape)),
        "preprocessing": "dataset-supplied preprocessed matrix and X_pca",
        "seeds": list(map(int, seed_list)),
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "leiden_implementation": (
            "production src.pipeline.cluster.run_leiden: igraph, "
            "n_iterations=2, directed=False"
        ),
        "significance_tests": None,
        "standard_deviation_ddof": STANDARD_DEVIATION_DDOF,
    }
    return write_outputs(output_root, manifest, setup, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="data/raw/zheng68k/pbmc68k_reduced.h5ad"
    )
    parser.add_argument("--label-key", default="bulk_labels")
    parser.add_argument("--tissue", default="PBMC")
    parser.add_argument("--disease", default="")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output-root", default="benchmarks/controlled_runs")
    args = parser.parse_args()
    print(
        run_verified_rag_resolution_ablation(
            args.dataset,
            args.label_key,
            args.tissue,
            args.disease,
            args.seeds,
            args.output_root,
        )
    )


if __name__ == "__main__":
    main()
