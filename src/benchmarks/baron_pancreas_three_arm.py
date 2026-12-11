"""Controlled three-arm clustering benchmark for the Baron human pancreas data.

This is an independent-dataset protocol.  Preprocessing and the neighbor graph
are fixed once; only the production Leiden random seed varies across paired
trials.  Reference annotations stay outside the AnnData until scoring.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse

from src.benchmarks.pbmc12k_three_arm import (
    ARMS,
    FIXED_NEIGHBOR_SEED,
    FIXED_PREPROCESSING_SEED,
    SILHOUETTE_SAMPLE_SEED,
    SILHOUETTE_SAMPLE_SIZE,
    SILHOUETTE_SAMPLING_METHOD,
    STANDARD_DEVIATION_DDOF,
    ThreeArmSetup,
    _effective_neighbor_backend,
    _json_sha256,
    _matrix_checksum,
    build_shared_neighbor_graph,
    build_three_arm_configs,
    calculate_metrics,
    cluster_three_arms,
    select_silhouette_cell_ids,
)
from src.schemas.config import PipelineConfig


EXPERIMENT_NAME = "Baron pancreas independent controlled three-arm Leiden benchmark"
EXPERIMENT_PROTOCOL_VERSION = "1.0"
STABILITY_SCOPE = "Leiden algorithmic seed stability on a fixed PCA representation and fixed neighbor graph."
REPLICATE_TYPE = "paired_algorithmic_leiden_seed_trials"
EXPECTED_SHAPE = (10_895, 16_817)
EXPECTED_INPUT_SHA256 = "bffd0536c2ca0180f355666554baf83fb110874c5e1a94f01e219157ab6f0a69"
EXPECTED_LABEL_SHA256 = "cd56db52c12b9049cdfe2de066e8f2ca3a3e1add933ee568abb72a3a109c7973"
FORBIDDEN_LABEL_COLUMNS = {"Assigned_cluster", "Assigned_subcluster"}
PRIMARY_TAXONOMY = "Assigned_cluster"
SECONDARY_TAXONOMY = "Assigned_subcluster"


@dataclass(frozen=True)
class PancreasPreprocessingConfig:
    target_sum: float = 10_000.0
    n_hvg: int = 2_000
    hvg_flavor: str = "seurat"
    scale_max_value: float = 10.0
    n_pcs: int = 50
    random_state: int = 0


@dataclass(frozen=True)
class PreparedPancreas:
    adata: ad.AnnData
    main_truth: pd.Series
    fine_truth: pd.Series
    provenance: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for package in ("anndata", "scanpy", "numpy", "pandas", "scipy", "scikit-learn", "igraph", "leidenalg"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unknown"
    return result


def _validate_raw_input(adata: ad.AnnData) -> None:
    if adata.shape != EXPECTED_SHAPE:
        raise ValueError(f"Baron input shape mismatch: {adata.shape} != {EXPECTED_SHAPE}")
    leaked = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(adata.obs.columns))
    if leaked:
        raise ValueError(f"Reference labels leaked into clustering input: {leaked}")
    if list(adata.obs.columns) != ["donor_id", "library_batch"]:
        raise ValueError(f"Unexpected clustering metadata columns: {list(adata.obs.columns)}")
    if not issparse(adata.X):
        raise ValueError("Baron raw-count input must remain sparse")
    values = adata.X.data
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Baron counts contain nonfinite or negative values")
    if not np.allclose(values, np.rint(values)):
        raise ValueError("Baron input is not integer-valued raw counts")
    if adata.obs_names.has_duplicates or adata.var_names.has_duplicates:
        raise ValueError("Baron input has duplicate cell or gene identifiers")


def _load_labels(path: Path, cell_ids: list[str]) -> tuple[pd.Series, pd.Series, str]:
    labels = pd.read_csv(path, dtype=str)
    required = ["cell_id", PRIMARY_TAXONOMY, SECONDARY_TAXONOMY]
    if labels.columns.tolist() != required:
        raise ValueError(f"Unexpected evaluation-label schema: {labels.columns.tolist()}")
    if labels["cell_id"].duplicated().any() or labels[required].isna().any().any():
        raise ValueError("Evaluation labels contain duplicates or missing values")
    if labels["cell_id"].tolist() != cell_ids:
        raise ValueError("Evaluation-label cell IDs/order do not match clustering input")
    index = pd.Index(cell_ids, name="cell_id")
    main = pd.Series(labels[PRIMARY_TAXONOMY].to_numpy(), index=index, name=PRIMARY_TAXONOMY)
    fine = pd.Series(labels[SECONDARY_TAXONOMY].to_numpy(), index=index, name=SECONDARY_TAXONOMY)
    return main, fine, _json_sha256(labels.to_dict(orient="records"))


def load_and_prepare_pancreas(
    stage12d1_dir: str | Path,
    *,
    config: PancreasPreprocessingConfig = PancreasPreprocessingConfig(),
) -> PreparedPancreas:
    root = Path(stage12d1_dir).resolve()
    input_path = root / "prepared" / "clustering_input_counts.h5ad"
    labels_path = root / "prepared" / "evaluation_labels.csv"
    barcode_report = json.loads((root / "prepared" / "barcode_matching_report.json").read_text(encoding="utf-8"))
    if not barcode_report.get("exact_set_equality") or any(
        barcode_report.get(key) for key in ("duplicate_count_ids", "duplicate_metadata_ids", "missing_from_metadata", "missing_from_counts", "ambiguous_ids")
    ):
        raise ValueError("Stage 12D-1 barcode gate is not clean")
    input_sha = sha256_file(input_path)
    label_sha = sha256_file(labels_path)
    if input_sha != EXPECTED_INPUT_SHA256:
        raise ValueError(f"Prepared input checksum mismatch: {input_sha}")
    if label_sha != EXPECTED_LABEL_SHA256:
        raise ValueError(f"Evaluation-label checksum mismatch: {label_sha}")

    source = ad.read_h5ad(input_path)
    _validate_raw_input(source)
    cell_ids = list(map(str, source.obs_names))

    # Freeze and perform all unsupervised preparation before labels are loaded.
    work = source.copy()
    sc.pp.normalize_total(work, target_sum=config.target_sum)
    sc.pp.log1p(work)
    work.raw = work
    sc.pp.highly_variable_genes(work, n_top_genes=min(config.n_hvg, work.n_vars), flavor=config.hvg_flavor)
    work = work[:, work.var["highly_variable"]].copy()
    sc.pp.scale(work, max_value=config.scale_max_value)
    effective_pcs = min(config.n_pcs, work.n_obs - 1, work.n_vars - 1)
    sc.tl.pca(work, n_comps=effective_pcs, random_state=config.random_state)
    if list(map(str, work.obs_names)) != cell_ids:
        raise AssertionError("Preprocessing changed cell identity or ordering")

    # Labels enter only after the fixed representation has been constructed.
    main_truth, fine_truth, labels_content_sha = _load_labels(labels_path, cell_ids)
    provenance = {
        "dataset": "Baron human pancreas author-lab reprocessing GSE114412/GSM3142001 of GSE84133",
        "stage12d1_directory": str(root),
        "input_path": str(input_path),
        "input_sha256": input_sha,
        "evaluation_labels_path": str(labels_path),
        "evaluation_labels_sha256": label_sha,
        "evaluation_labels_content_sha256": labels_content_sha,
        "input_shape": list(source.shape),
        "retained_cell_count": work.n_obs,
        "retained_gene_count_after_hvg": work.n_vars,
        "retained_cell_ids_sha256": _json_sha256(cell_ids),
        "ground_truth_in_clustering_adata": False,
        "ground_truth_loaded_after_preprocessing_pca": True,
        "preserved_obs_columns": list(work.obs.columns),
        "preprocessing": {**asdict(config), "effective_n_pcs": effective_pcs, "effective_n_hvg": work.n_vars, "order": ["normalize_total", "log1p", "HVG", "scale", "PCA"]},
        "barcode_gate": barcode_report,
        "software_versions": _versions(),
    }
    return PreparedPancreas(work, main_truth, fine_truth, provenance)


def _metric_for_taxonomy(clustered: ad.AnnData, truth: pd.Series) -> dict[str, Any]:
    predicted = clustered.obs["leiden"].astype(str)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return {
        "ari": float(adjusted_rand_score(truth.astype(str), predicted)),
        "nmi": float(normalized_mutual_info_score(truth.astype(str), predicted)),
    }


def execute_benchmark(
    prepared: PreparedPancreas,
    setup: ThreeArmSetup,
    seeds: Iterable[int],
    *,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[str]]], list[dict[str, Any]]]:
    if FORBIDDEN_LABEL_COLUMNS.intersection(prepared.adata.obs.columns):
        raise AssertionError("Reference labels leaked into clustering AnnData")
    seed_list = list(map(int, seeds))
    if not seed_list or len(seed_list) != len(set(seed_list)):
        raise ValueError("Leiden seeds must be a nonempty unique sequence")
    cell_ids = list(map(str, prepared.adata.obs_names))
    pca_sha = _matrix_checksum(prepared.adata.obsm["X_pca"])
    cell_sha = _json_sha256(cell_ids)
    sampled_ids, sampled_sha = select_silhouette_cell_ids(cell_ids, sample_size=silhouette_sample_size, seed=SILHOUETTE_SAMPLE_SEED)
    graph_started = time.perf_counter()
    shared = build_shared_neighbor_graph(prepared.adata, setup.baseline_config, FIXED_NEIGHBOR_SEED)
    graph_runtime = time.perf_counter() - graph_started
    conn_sha = _matrix_checksum(shared.obsp["connectivities"])
    dist_sha = _matrix_checksum(shared.obsp["distances"])
    backend = _effective_neighbor_backend(shared)
    rows: list[dict[str, Any]] = []
    seed0_assignments: dict[str, dict[str, list[str]]] = {}
    diagnostics: list[dict[str, Any]] = []
    configs = {"baseline": setup.baseline_config, "direct_rag": setup.direct_rag_config, "verified_rag": setup.verified_rag_config}
    for seed in seed_list:
        runtimes: dict[str, float] = {}
        clustered = cluster_three_arms(shared, setup, seed, runtime_sink=runtimes)
        row: dict[str, Any] = {
            "seed": seed, "effective_neighbor_seed": FIXED_NEIGHBOR_SEED,
            "pca_sha256": pca_sha, "connectivities_sha256": conn_sha,
            "distances_sha256": dist_sha, "cell_order_sha256": cell_sha,
            "nearest_neighbor_backend": backend, "neighbor_graph_runtime_seconds": graph_runtime,
            "silhouette_sampling_method": SILHOUETTE_SAMPLING_METHOD,
            "silhouette_sampling_seed": SILHOUETTE_SAMPLE_SEED,
            "silhouette_sample_size": len(sampled_ids),
            "silhouette_sampled_cell_ids_sha256": sampled_sha,
        }
        for arm in ARMS:
            result = clustered[arm]
            if list(map(str, result.obs_names)) != cell_ids or _matrix_checksum(result.obsm["X_pca"]) != pca_sha:
                raise AssertionError(f"{arm} changed cells or PCA")
            if _matrix_checksum(result.obsp["connectivities"]) != conn_sha or _matrix_checksum(result.obsp["distances"]) != dist_sha:
                raise AssertionError(f"{arm} changed fixed graph")
            primary = calculate_metrics(result, prepared.main_truth, silhouette_cell_ids=sampled_ids)
            fine = _metric_for_taxonomy(result, prepared.fine_truth)
            main_ari = primary.pop("ari")
            main_nmi = primary.pop("nmi")
            row[arm] = {
                **primary,
                "main_ari": main_ari, "main_nmi": main_nmi,
                "fine_ari": fine["ari"], "fine_nmi": fine["nmi"],
                "resolution": configs[arm].resolution,
                "effective_leiden_seed": seed,
                "leiden_runtime_seconds": runtimes[arm],
            }
            if seed == 0:
                seed0_assignments[arm] = {"cell_id": cell_ids, "leiden": result.obs["leiden"].astype(str).tolist()}
            composition = pd.DataFrame({"cluster": result.obs["leiden"].astype(str), "donor_id": result.obs["donor_id"].astype(str), "library_batch": result.obs["library_batch"].astype(str)})
            for dimension in ("donor_id", "library_batch"):
                counts = composition.groupby(["cluster", dimension], observed=True).size()
                totals = composition.groupby("cluster", observed=True).size()
                for (cluster, category), count in counts.items():
                    diagnostics.append({"seed": seed, "arm": arm, "cluster": cluster, "dimension": dimension, "category": category, "count": int(count), "cluster_fraction": float(count / totals.loc[cluster])})
        rows.append(row)
    return rows, seed0_assignments, diagnostics


def _stats(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std_population_ddof0": float(np.std(values, ddof=0)), "median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ("main_ari", "main_nmi", "fine_ari", "fine_nmi", "sampled_silhouette_leiden_pca", "n_clusters")
    result: dict[str, Any] = {"n_paired_leiden_seeds": len(rows), "standard_deviation_ddof": STANDARD_DEVIATION_DDOF, "replicate_type": REPLICATE_TYPE, "independent_biological_replicates": False, "arms": {}, "paired_differences": {}}
    for arm in ARMS:
        result["arms"][arm] = {metric: _stats([float(row[arm][metric]) for row in rows if row[arm][metric] is not None]) for metric in metrics}
    for name, left, right in (("direct_rag_minus_baseline", "direct_rag", "baseline"), ("verified_rag_minus_baseline", "verified_rag", "baseline"), ("verified_rag_minus_direct_rag", "verified_rag", "direct_rag")):
        result["paired_differences"][name] = {}
        for metric in metrics:
            diffs = [float(row[left][metric] - row[right][metric]) for row in rows if row[left][metric] is not None and row[right][metric] is not None]
            result["paired_differences"][name][metric] = {**_stats(diffs), "values": diffs, "wins": sum(x > 0 for x in diffs), "losses": sum(x < 0 for x in diffs), "ties": sum(x == 0 for x in diffs)}
    return result


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _new_run_dir(root: Path) -> Path:
    path = root / f"baron_pancreas_three_arm_v1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_ledger(run_dir: Path) -> None:
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "artifact_checksums.sha256")
    (run_dir / "artifact_checksums.sha256").write_text("".join(f"{sha256_file(p)}  {p.relative_to(run_dir).as_posix()}\n" for p in files), encoding="utf-8")


def write_outputs(
    output_root: str | Path,
    manifest: dict[str, Any],
    setup: ThreeArmSetup,
    rows: list[dict[str, Any]],
    assignments: dict[str, dict[str, list[str]]],
    diagnostics: list[dict[str, Any]],
    prepared: PreparedPancreas,
) -> Path:
    run_dir = _new_run_dir(Path(output_root))
    (run_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    (run_dir / "frozen_protocol.json").write_text(json.dumps(manifest["protocol"], indent=2), encoding="utf-8")
    (run_dir / "rag_and_verifier_provenance.json").write_text(json.dumps(setup.provenance, indent=2, default=str), encoding="utf-8")
    (run_dir / "verifier_audit.json").write_text(json.dumps(setup.verifier_audit, indent=2, default=str), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps({"summary": summarize(rows), "per_seed": rows}, indent=2, default=str), encoding="utf-8")
    flat_rows = []
    for row in rows:
        for arm in ARMS:
            flat_rows.append({"seed": row["seed"], "arm": arm, **{k: v for k, v in row.items() if k not in ARMS and k != "seed"}, **row[arm]})
    pd.DataFrame(flat_rows).to_csv(run_dir / "per_seed_metrics.csv", index=False)
    for arm, values in assignments.items():
        pd.DataFrame(values).to_csv(run_dir / f"seed0_assignments_{arm}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(run_dir / "donor_library_cluster_diagnostics.csv", index=False)
    pd.DataFrame({"cell_id": prepared.main_truth.index, PRIMARY_TAXONOMY: prepared.main_truth.values, SECONDARY_TAXONOMY: prepared.fine_truth.values}).to_csv(run_dir / "evaluation_labels_reference.csv", index=False)
    (run_dir / "environment_provenance.json").write_text(json.dumps({"software_versions": _versions(), "git_commit": _git_commit()}, indent=2), encoding="utf-8")
    _write_ledger(run_dir)
    return run_dir


def run_baron_benchmark(
    *,
    stage12d1_dir: str | Path,
    seeds: Iterable[int] = range(30),
    output_root: str | Path = "benchmarks/independent_runs/baron_pancreas",
) -> Path:
    total_started = time.perf_counter()
    trusted = PipelineConfig(resolution=0.7, target_sum=10_000, n_hvg=2_000, n_pcs=50, random_state=0, use_harmony=False, batch_key=None)
    protocol = {
        "protocol_version": EXPERIMENT_PROTOCOL_VERSION,
        "stability_scope": STABILITY_SCOPE,
        "preprocessing": asdict(PancreasPreprocessingConfig()),
        "fixed_preprocessing_pca_seed": FIXED_PREPROCESSING_SEED,
        "fixed_neighbor_seed": FIXED_NEIGHBOR_SEED,
        "variable_leiden_seeds": list(map(int, seeds)),
        "baseline_resolution": 0.7,
        "harmony": False,
        "primary_taxonomy": PRIMARY_TAXONOMY,
        "secondary_taxonomy": SECONDARY_TAXONOMY,
        "labels_used_for_parameter_selection_or_preprocessing": False,
        "silhouette": {"metric": "sampled_silhouette_leiden_pca", "sample_size": SILHOUETTE_SAMPLE_SIZE, "sample_seed": SILHOUETTE_SAMPLE_SEED, "sampling_method": SILHOUETTE_SAMPLING_METHOD},
    }
    # Freeze real agent outputs before the evaluation-label file is loaded.
    setup = build_three_arm_configs(trusted, tissue="pancreas", disease="")
    prep_started = time.perf_counter()
    prepared = load_and_prepare_pancreas(stage12d1_dir)
    prep_runtime = time.perf_counter() - prep_started
    rows, assignments, diagnostics = execute_benchmark(prepared, setup, protocol["variable_leiden_seeds"])
    manifest = {
        "experiment": EXPERIMENT_NAME,
        "experiment_protocol_version": EXPERIMENT_PROTOCOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "preparation_provenance": prepared.provenance,
        "effective_resolutions": {"baseline": setup.baseline_config.resolution, "direct_rag": setup.direct_rag_config.resolution, "verified_rag": setup.verified_rag_config.resolution},
        "fixed_representation": {key: rows[0][key] for key in ("pca_sha256", "connectivities_sha256", "distances_sha256", "cell_order_sha256", "silhouette_sampled_cell_ids_sha256", "nearest_neighbor_backend")},
        "runtime_provenance": {"preprocessing_pca_seconds": prep_runtime, "neighbor_graph_seconds": rows[0]["neighbor_graph_runtime_seconds"], "total_compute_seconds": time.perf_counter() - total_started},
        "rag_and_verifier": setup.provenance,
        "production_leiden": "src.pipeline.cluster.run_leiden; igraph; n_iterations=2; directed=False",
        "excluded": ["UMAP", "annotation", "marker ranking", "Harmony"],
        "scientific_scope": "Paired algorithmic Leiden seed trials on one independent dataset and one fixed graph; not biological replicates.",
        "git_commit": _git_commit(),
    }
    return write_outputs(output_root, manifest, setup, rows, assignments, diagnostics, prepared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage12d1-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
    parser.add_argument("--output-root", default="benchmarks/independent_runs/baron_pancreas")
    args = parser.parse_args()
    print(run_baron_benchmark(stage12d1_dir=args.stage12d1_dir, seeds=args.seeds, output_root=args.output_root))


if __name__ == "__main__":
    main()
