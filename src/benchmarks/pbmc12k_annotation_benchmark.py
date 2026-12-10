"""Controlled PBMC-12k annotation benchmark on frozen seed-0 clusters.

Prediction generation never reads evaluation labels. Scoring is a separate
phase that begins only after prediction files have been written and hashed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


PREPARATION = Path(
    "benchmarks/annotation_preparation/"
    "pbmc12k_stage11b1_v1_20261028T140825Z"
)
OUTPUT_ROOT = Path("benchmarks/annotation_runs")
MIN_MARKER_HITS = 2
TOP_MARKERS = 15
UNASSIGNED = "Unassigned"
HPCA_CACHE = Path(
    r"C:\Users\admin\AppData\Local\ArtifactDB\gypsum\Cache"
)


@dataclass(frozen=True)
class MarkerDecision:
    label: str
    scores: dict[str, int]
    missing_markers: dict[str, list[str]]
    margin: int
    reason: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256_ledger(directory: Path, ledger_name: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (directory / ledger_name).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        actual = sha256_file(directory / relative)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {relative}: {actual} != {expected}")
        entries[relative] = actual
    return entries


def load_marker_panels(path: Path = Path("data/kb/markers_seed.jsonl")) -> dict[str, list[str]]:
    panels: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            panels[record["cell_type"]] = list(record["markers"])
    if not panels:
        raise ValueError("Marker panel is empty")
    return panels


def marker_family_decision(
    top_genes: list[str],
    panels: dict[str, list[str]],
    available_genes: set[str],
    *,
    minimum_hits: int = MIN_MARKER_HITS,
) -> MarkerDecision:
    observed = set(top_genes)
    scores = {
        cell_type: len(observed & set(markers))
        for cell_type, markers in panels.items()
    }
    missing = {
        cell_type: sorted(set(markers) - available_genes)
        for cell_type, markers in panels.items()
    }
    best = max(scores.values(), default=0)
    second = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0
    margin = int(best - second)
    winners = sorted(label for label, score in scores.items() if score == best)
    if best < minimum_hits:
        return MarkerDecision(UNASSIGNED, scores, missing, margin, "insufficient_marker_evidence")
    if len(winners) != 1:
        return MarkerDecision(UNASSIGNED, scores, missing, margin, "equal_qualifying_scores")
    return MarkerDecision(winners[0], scores, missing, margin, "unique_qualifying_winner")


def consensus_decision(marker_label: str, singler_label: str) -> tuple[str, str]:
    if marker_label == UNASSIGNED or singler_label == UNASSIGNED:
        return UNASSIGNED, "method_unavailable_or_unassigned"
    if marker_label != singler_label:
        return UNASSIGNED, "method_disagreement"
    return marker_label, "two_distinct_method_agreement"


def validate_hpca_cache(preparation: Path = PREPARATION) -> dict[str, Any]:
    ledger = pd.read_csv(preparation / "hpca_cache_checksums.tsv", sep="\t")
    for row in ledger.itertuples(index=False):
        path = HPCA_CACHE / str(row.relative_cache_path).replace("/", os.sep)
        if not path.is_file():
            raise FileNotFoundError(f"HPCA cache file missing: {path}")
        if sha256_file(path) != row.sha256:
            raise ValueError(f"HPCA cache checksum mismatch: {row.relative_cache_path}")
    details = json.loads(
        (preparation / "singler_reference_preflight.json").read_text(encoding="utf-8")
    )
    if details["payload"]["species"] != "Homo sapiens":
        raise ValueError("SingleR reference species is not human")
    if details["pbmc12k_gene_overlap"]["percent_of_pbmc12k"] < 90:
        raise ValueError("SingleR reference gene overlap is below the predeclared safety floor")
    return details


def cluster_mean_expression(adata: ad.AnnData) -> tuple[np.ndarray, list[str], list[str]]:
    raw = adata.raw
    if raw is None:
        raise ValueError("Annotation input is missing full log-normalized .raw expression")
    cluster_values = adata.obs["leiden"].astype(str)
    cluster_ids = sorted(cluster_values.unique(), key=int)
    means = []
    for cluster_id in cluster_ids:
        matrix = raw.X[cluster_values.to_numpy() == cluster_id]
        mean = np.asarray(matrix.mean(axis=0)).ravel() if issparse(matrix) else np.asarray(matrix).mean(axis=0)
        means.append(np.asarray(mean, dtype="float64"))
    # genes x clusters, matching SingleR's expected orientation.
    return np.column_stack(means), list(map(str, raw.var_names)), cluster_ids


def run_singler_cluster_profiles(
    expression: np.ndarray,
    genes: list[str],
    cluster_ids: list[str],
    *,
    smoke_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run cached HPCA SingleR with pruned labels; never substitutes a method."""
    os.environ.setdefault("BIOCONDUCTOR_ONLINE_VERSION_DIAGNOSIS", "FALSE")
    r_bin = r"C:\Program Files\R\R-4.6.1\bin\x64"
    r_home = r"C:\Program Files\R\R-4.6.1"
    if os.path.isdir(r_bin) and r_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = r_bin + os.pathsep + os.environ.get("PATH", "")
    os.environ["R_HOME"] = r_home
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.conversion import localconverter
        from rpy2.robjects.packages import importr

        importr("SingleR")
        importr("celldex")
        use_n = min(2, len(cluster_ids)) if smoke_only else len(cluster_ids)
        test_expression = expression[:, :use_n]
        test_clusters = cluster_ids[:use_n]
        with localconverter(ro.default_converter + numpy2ri.converter):
            ro.globalenv["stage11_expr"] = test_expression
        ro.globalenv["stage11_genes"] = ro.StrVector(genes)
        ro.globalenv["stage11_clusters"] = ro.StrVector(test_clusters)
        ro.r("rownames(stage11_expr) <- stage11_genes")
        ro.r("colnames(stage11_expr) <- stage11_clusters")
        ro.r("stage11_ref <- celldex::HumanPrimaryCellAtlasData()")
        ro.r(
            "stage11_pred <- SingleR::SingleR(test=stage11_expr, ref=stage11_ref, "
            "labels=stage11_ref$label.main)"
        )
        labels = list(ro.r("as.character(stage11_pred$labels)"))
        pruned = list(ro.r(
            'ifelse(is.na(stage11_pred$pruned.labels), "Unassigned", '
            "as.character(stage11_pred$pruned.labels))"
        ))
        delta = list(map(float, ro.r("as.numeric(stage11_pred$delta.next)")))
        ids = list(ro.r("rownames(stage11_pred)"))
        score_names = list(ro.r("colnames(stage11_pred$scores)"))
        with localconverter(ro.default_converter + numpy2ri.converter):
            scores = np.asarray(ro.r("stage11_pred$scores"), dtype=float)
        rows = []
        for index, cluster_id in enumerate(ids):
            score_map = {
                str(name): float(scores[index, column])
                for column, name in enumerate(score_names)
            }
            pruned_label = str(pruned[index]) if str(pruned[index]) else UNASSIGNED
            rows.append({
                "cluster_id": str(cluster_id),
                "label": str(labels[index]),
                "pruned_label": pruned_label,
                "delta_next": delta[index],
                "max_score": max(score_map.values()),
                "scores": score_map,
                "status": "assigned" if pruned_label != UNASSIGNED else "pruned_unassigned",
            })
        return rows, {
            "available": True,
            "smoke_only": smoke_only,
            "profiles_requested": use_n,
            "profiles_returned": len(rows),
            "failure": None,
        }
    except Exception as exc:  # explicit failure record, no fallback
        return [], {
            "available": False,
            "smoke_only": smoke_only,
            "profiles_requested": min(2, len(cluster_ids)) if smoke_only else len(cluster_ids),
            "profiles_returned": 0,
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        }


def _map_marker(label: str, protocol: dict[str, Any], taxonomy: str) -> str:
    if label == UNASSIGNED:
        return UNASSIGNED
    fine = protocol["fine_taxonomy"]["prediction_mapping"].get(label, UNASSIGNED)
    if taxonomy == "fine":
        return fine
    return protocol["coarse_taxonomy"]["truth_mapping"].get(fine, UNASSIGNED)


def _map_singler(label: str, protocol: dict[str, Any], taxonomy: str) -> str:
    if label == UNASSIGNED:
        return UNASSIGNED
    if taxonomy == "coarse":
        return protocol["coarse_taxonomy"]["singler_label_main_mapping"].get(label, UNASSIGNED)
    fine_map = {
        "B_cell": "B cells",
        "DC": "Dendritic Cells",
        "NK_cell": "NK cells",
        "Platelets": "Megakaryocytes",
    }
    return fine_map.get(label, UNASSIGNED)


def _new_output_dir(root: Path = OUTPUT_ROOT) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / f"pbmc12k_annotation_v1_{stamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def generate_predictions(output: Path, preparation: Path = PREPARATION) -> dict[str, Any]:
    """Generate and freeze predictions without opening evaluation_labels.csv."""
    started = time.perf_counter()
    preparation_hashes = verify_sha256_ledger(preparation, "artifact_checksums.sha256")
    reference = validate_hpca_cache(preparation)
    protocol = json.loads((preparation / "protocol.json").read_text(encoding="utf-8"))
    adata = ad.read_h5ad(preparation / "annotation_input.h5ad")
    if adata.n_obs != 11_990 or adata.obs["leiden"].astype(str).nunique() != 12:
        raise ValueError("Prepared annotation input does not contain 11,990 cells and 12 clusters")
    forbidden = {"labels", "str_labels"} & set(adata.obs.columns)
    if forbidden or "cell_types" in adata.uns:
        raise ValueError(f"Ground truth leaked into prediction input: {sorted(forbidden)}")
    assignments = pd.read_csv(preparation / "leiden_assignments.csv", dtype=str)
    if assignments["cell_id"].tolist() != list(map(str, adata.obs_names)):
        raise ValueError("Prepared Leiden assignment cell order differs from AnnData")
    if assignments["leiden"].tolist() != adata.obs["leiden"].astype(str).tolist():
        raise ValueError("Prepared Leiden assignments differ from AnnData")

    panels = load_marker_panels()
    sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True)
    names = adata.uns["rank_genes_groups"]["names"]
    available_genes = set(map(str, adata.raw.var_names))
    marker_rows: dict[str, dict[str, Any]] = {}
    for cluster_id in sorted(adata.obs["leiden"].astype(str).unique(), key=int):
        top_genes = [str(gene) for gene in names[cluster_id][:TOP_MARKERS]]
        decision = marker_family_decision(top_genes, panels, available_genes)
        marker_rows[cluster_id] = {
            "cluster_id": cluster_id,
            "top_markers": top_genes,
            "label": decision.label,
            "scores": decision.scores,
            "missing_markers": decision.missing_markers,
            "margin": decision.margin,
            "reason": decision.reason,
        }

    expression, genes, cluster_ids = cluster_mean_expression(adata)
    smoke_rows, smoke_status = run_singler_cluster_profiles(
        expression, genes, cluster_ids, smoke_only=True
    )
    if not smoke_status["available"] or len(smoke_rows) != min(2, len(cluster_ids)):
        singler_rows, singler_status = [], {
            "available": False,
            "failure": {"type": "SmokeTestFailed", "message": json.dumps(smoke_status)},
            "profiles_requested": len(cluster_ids), "profiles_returned": 0,
        }
    else:
        singler_rows, singler_status = run_singler_cluster_profiles(
            expression, genes, cluster_ids, smoke_only=False
        )
    singler_by_cluster = {row["cluster_id"]: row for row in singler_rows}

    cluster_output = []
    for cluster_id in cluster_ids:
        marker = marker_rows[cluster_id]
        singler = singler_by_cluster.get(cluster_id)
        singler_raw = singler["pruned_label"] if singler else UNASSIGNED
        marker_fine = _map_marker(marker["label"], protocol, "fine")
        marker_coarse = _map_marker(marker["label"], protocol, "coarse")
        singler_fine = _map_singler(singler_raw, protocol, "fine")
        singler_coarse = _map_singler(singler_raw, protocol, "coarse")
        consensus_fine, consensus_fine_reason = consensus_decision(marker_fine, singler_fine)
        consensus_coarse, consensus_coarse_reason = consensus_decision(marker_coarse, singler_coarse)
        cluster_output.append({
            "cluster_id": cluster_id,
            "n_cells": int((adata.obs["leiden"].astype(str) == cluster_id).sum()),
            "marker_raw": marker["label"],
            "marker_fine": marker_fine,
            "marker_coarse": marker_coarse,
            "marker_reason": marker["reason"],
            "marker_margin": marker["margin"],
            "singler_label": singler["label"] if singler else UNASSIGNED,
            "singler_pruned_label": singler_raw,
            "singler_fine": singler_fine,
            "singler_coarse": singler_coarse,
            "singler_delta_next": singler["delta_next"] if singler else None,
            "singler_max_score": singler["max_score"] if singler else None,
            "consensus_fine": consensus_fine,
            "consensus_fine_reason": consensus_fine_reason,
            "consensus_coarse": consensus_coarse,
            "consensus_coarse_reason": consensus_coarse_reason,
        })
    cluster_frame = pd.DataFrame(cluster_output)
    cluster_frame.to_csv(output / "cluster_predictions.csv", index=False)
    mapping = cluster_frame.set_index("cluster_id").to_dict(orient="index")
    cell_frame = pd.DataFrame({
        "cell_id": list(map(str, adata.obs_names)),
        "cluster_id": adata.obs["leiden"].astype(str).tolist(),
    })
    for column in (
        "marker_fine", "marker_coarse", "singler_fine", "singler_coarse",
        "consensus_fine", "consensus_coarse",
    ):
        cell_frame[column] = cell_frame["cluster_id"].map(lambda cid: mapping[cid][column])
    cell_frame.to_csv(output / "cell_predictions.csv", index=False)
    (output / "marker_details.json").write_text(
        json.dumps(marker_rows, indent=2), encoding="utf-8"
    )
    (output / "singler_details.json").write_text(
        json.dumps({
            "reference": reference,
            "smoke_test": smoke_status,
            "full_run": singler_status,
            "clusters": singler_rows,
        }, indent=2), encoding="utf-8"
    )
    (output / "execution_log.json").write_text(
        json.dumps({
            "prediction_errors": [],
            "singler_smoke_failure": smoke_status.get("failure"),
            "singler_full_failure": singler_status.get("failure"),
            "fallback_method_used": False,
        }, indent=2),
        encoding="utf-8",
    )
    provenance = {
        "experiment": "PBMC-12k controlled annotation benchmark",
        "protocol_version": "11B-2.0",
        "preparation": str(preparation),
        "preparation_artifact_hashes_verified": preparation_hashes,
        "resolution": 0.7,
        "preprocessing_seed": 0,
        "neighbor_seed": 0,
        "leiden_seed": 0,
        "cells": int(adata.n_obs),
        "clusters": int(adata.obs["leiden"].astype(str).nunique()),
        "ground_truth_available_to_prediction": False,
        "marker_panel_sha256": sha256_file(Path("data/kb/markers_seed.jsonl")),
        "marker_top_n": TOP_MARKERS,
        "minimum_marker_hits": MIN_MARKER_HITS,
        "singler_available": bool(singler_status.get("available")),
        "prediction_runtime_seconds": float(time.perf_counter() - started),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    prediction_files = [
        "cluster_predictions.csv", "cell_predictions.csv", "marker_details.json",
        "singler_details.json", "execution_log.json", "provenance.json",
    ]
    hashes = {name: sha256_file(output / name) for name in prediction_files}
    (output / "prediction_checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
        encoding="utf-8",
    )
    return provenance


def _score_taxonomy(
    merged: pd.DataFrame,
    prediction_column: str,
    truth: pd.Series,
    labels: list[str],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    predicted = merged[prediction_column].fillna(UNASSIGNED).astype(str)
    assigned = predicted != UNASSIGNED
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    per_class = pd.DataFrame({
        "class": labels, "precision": precision, "recall": recall,
        "f1": f1, "support": support,
    })
    matrix_columns = labels + [UNASSIGNED]
    matrix = pd.DataFrame(
        confusion_matrix(truth, predicted, labels=matrix_columns),
        index=matrix_columns, columns=matrix_columns,
    )
    metrics = {
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(truth, predicted)),
        # O1b (PROTOCOL.md 6.2): agreement of predicted and true labels; Unassigned is its own group
        "annotation_ari": float(adjusted_rand_score(truth, predicted)),
        "weighted_f1": float(f1_score(truth, predicted, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "unknown_unassigned_rate": float((~assigned).mean()),
        "coverage": float(assigned.mean()),
        "accuracy_among_assigned": (
            float(accuracy_score(truth[assigned], predicted[assigned])) if assigned.any() else None
        ),
    }
    return metrics, per_class, matrix


def score_frozen_predictions(output: Path, preparation: Path = PREPARATION) -> dict[str, Any]:
    """Load truth only after verifying prediction hashes, then score."""
    verify_sha256_ledger(output, "prediction_checksums.sha256")
    protocol = json.loads((preparation / "protocol.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(output / "cell_predictions.csv", dtype=str)
    labels = pd.read_csv(preparation / "evaluation_labels.csv", dtype=str)
    if predictions["cell_id"].tolist() != labels["cell_id"].tolist():
        raise ValueError("Prediction and evaluation-label cell orders differ")
    merged = predictions.merge(labels, on="cell_id", validate="one_to_one")
    truth_fine = merged["ground_truth_label"].astype(str)
    truth_coarse = truth_fine.map(protocol["coarse_taxonomy"]["truth_mapping"])
    if truth_coarse.isna().any():
        raise ValueError("Ground-truth coarse mapping is incomplete")

    summary: dict[str, Any] = {"arms": {}, "prediction_hashes_verified_before_truth_load": True}
    cluster_truth = merged.groupby("cluster_id", sort=False)["ground_truth_label"]
    for arm in ("marker", "singler", "consensus"):
        summary["arms"][arm] = {}
        for taxonomy, truth, taxonomy_labels in (
            ("fine", truth_fine, protocol["fine_taxonomy"]["labels"]),
            ("coarse", truth_coarse, protocol["coarse_taxonomy"]["labels"]),
        ):
            column = f"{arm}_{taxonomy}"
            metrics, per_class, matrix = _score_taxonomy(
                merged, column, truth, taxonomy_labels
            )
            per_class.to_csv(output / f"per_class_{arm}_{taxonomy}.csv", index=False)
            matrix.to_csv(output / f"confusion_{arm}_{taxonomy}.csv", index=True)
            truth_for_clusters = (
                merged.assign(_truth=truth).groupby("cluster_id", sort=False)["_truth"]
            )
            majority = truth_for_clusters.agg(lambda values: values.value_counts().idxmax())
            purity = truth_for_clusters.agg(lambda values: values.value_counts().max() / len(values))
            cluster_pred = merged.groupby("cluster_id", sort=False)[column].first()
            cluster_assigned = cluster_pred != UNASSIGNED
            metrics["cluster_level_accuracy"] = float((cluster_pred == majority).mean())
            metrics["cluster_level_accuracy_among_assigned"] = (
                float((cluster_pred[cluster_assigned] == majority[cluster_assigned]).mean())
                if cluster_assigned.any() else None
            )
            metrics["mean_cluster_purity"] = float(purity.mean())
            metrics["cell_weighted_cluster_purity"] = float(
                sum(purity[cid] * len(truth_for_clusters.get_group(cid)) for cid in purity.index)
                / len(merged)
            )
            cluster_table = pd.DataFrame({
                "cluster_id": majority.index,
                "majority_truth": majority.values,
                "purity": purity.values,
                "prediction": cluster_pred.reindex(majority.index).values,
            })
            cluster_table.to_csv(output / f"cluster_metrics_{arm}_{taxonomy}.csv", index=False)
            summary["arms"][arm][taxonomy] = metrics
    (output / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def finalize(output: Path, summary: dict[str, Any]) -> None:
    limitations = {
        "biological_replicates": False,
        "fixed_dataset_and_clustering": True,
        "cluster_assigned_predictions_create_cell_pseudoreplication": True,
        "marker_panel_is_pbmc_domain_specific": True,
        "marker_and_kb2_are_not_independent": True,
        "singler_reference": "HPCA 2024-02-26; main labels are coarse for T cells and monocytes",
        "no_statistical_significance_claim": True,
        "no_biological_generalization_claim": True,
    }
    (output / "scientific_limitations.json").write_text(
        json.dumps(limitations, indent=2), encoding="utf-8"
    )
    final = {
        "status": "complete",
        "metrics": summary,
        "limitations": limitations,
    }
    (output / "experiment_summary.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "artifact_checksums.sha256")
    (output / "artifact_checksums.sha256").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in files),
        encoding="utf-8",
    )


def run(preparation: Path = PREPARATION, output_root: Path = OUTPUT_ROOT) -> Path:
    output = _new_output_dir(output_root)
    protocol = (preparation / "protocol.json").read_bytes()
    (output / "protocol.json").write_bytes(protocol)
    try:
        generate_predictions(output, preparation)
        summary = score_frozen_predictions(output, preparation)
        finalize(output, summary)
    except Exception as exc:
        (output / "failure.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}, indent=2),
            encoding="utf-8",
        )
        raise
    return output


if __name__ == "__main__":
    print(run())
