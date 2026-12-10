"""Coverage-aware SingleR benchmark for frozen Baron pancreas clusters.

Prediction generation receives no Baron evaluation labels. Predictions and a
checksum manifest are frozen before the separate scoring phase reads labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from sklearn.metrics import accuracy_score, adjusted_rand_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.benchmarks.pancreas_reference_preparation import (
    BARON_FINE_CLASSES, BARON_MAIN_CLASSES, FINE_MAPPING, MAIN_MAPPING, sha256_file,
)


UNASSIGNED = "Unassigned"
REFERENCE_SHA256 = "62c4f33ab41d246e5560ad3645794a7e48fdabdd93ef2444f3df4f4cb549ddcf"
QUERY_SHA256 = "bffd0536c2ca0180f355666554baf83fb110874c5e1a94f01e219157ab6f0a69"
LABEL_SHA256 = "cd56db52c12b9049cdfe2de066e8f2ca3a3e1add933ee568abb72a3a109c7973"
BASELINE_ASSIGNMENT_SHA256 = "b282a46d3e3845e304fa4973da751cf4fd543ea6a0fc21a72fafb1cf4c50beaa"
DIRECT_ASSIGNMENT_SHA256 = "5dbf2bd7a2f6410d6532df6d8836b2f6701502f89f6bc7587c3ce9ef7c92e45a"


def verify_ledger(directory: Path) -> dict[str, str]:
    entries = {}
    for line in (directory / "artifact_checksums.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = directory / relative
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
        entries[relative] = actual
    return entries


def load_fixed_assignments(path: Path, cell_ids: list[str], *, expected_sha256: str, expected_clusters: int) -> pd.Series:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"Frozen assignment checksum mismatch: {path.name}")
    frame = pd.read_csv(path, dtype=str)
    if frame.columns.tolist() != ["cell_id", "leiden"]:
        raise ValueError("Unexpected assignment schema")
    if frame["cell_id"].duplicated().any() or frame["cell_id"].tolist() != cell_ids:
        raise ValueError("Frozen assignments do not match query cell order")
    if frame["leiden"].nunique() != expected_clusters:
        raise ValueError(f"Unexpected cluster count: {frame['leiden'].nunique()}")
    return pd.Series(frame["leiden"].to_numpy(), index=pd.Index(cell_ids), name="leiden")


def map_prediction(pruned_label: str | None, taxonomy: str) -> tuple[str, str]:
    if pruned_label is None or pd.isna(pruned_label) or str(pruned_label) in ("", UNASSIGNED, "NA", "nan"):
        return UNASSIGNED, "singler_pruned_or_missing"
    mapping = MAIN_MAPPING if taxonomy == "main" else FINE_MAPPING
    value = mapping.get(str(pruned_label))
    if value is None:
        return UNASSIGNED, "unsupported_or_ambiguous_reference_label"
    return value, "mapped_supported_reference_label"


def prepare_query_profiles(query_path: Path, partitions: dict[str, pd.Series], overlap_genes: list[str]) -> tuple[np.ndarray, list[str], list[dict[str, str]]]:
    query = ad.read_h5ad(query_path)
    forbidden = {"Assigned_cluster", "Assigned_subcluster"}.intersection(query.obs.columns)
    if forbidden:
        raise ValueError(f"Evaluation labels leaked into query: {sorted(forbidden)}")
    if not issparse(query.X):
        raise ValueError("Query raw counts must remain sparse")
    work = query[:, overlap_genes].copy()
    sc.pp.normalize_total(work, target_sum=10_000)
    sc.pp.log1p(work)
    profiles, ids = [], []
    for partition, assignments in partitions.items():
        if list(map(str, assignments.index)) != list(map(str, work.obs_names)):
            raise ValueError(f"{partition} assignment order mismatch")
        for cluster in sorted(assignments.unique(), key=int):
            mask = assignments.to_numpy() == cluster
            matrix = work.X[mask]
            mean = np.asarray(matrix.mean(axis=0)).ravel()
            profiles.append(mean.astype(np.float64))
            ids.append({"profile_id": f"{partition}::{cluster}", "partition": partition, "cluster_id": str(cluster), "n_cells": int(mask.sum())})
    return np.column_stack(profiles), overlap_genes, ids


def run_singler(reference: ad.AnnData, query_expression: np.ndarray, genes: list[str], profile_ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    os.environ.setdefault("BIOCONDUCTOR_ONLINE_VERSION_DIAGNOSIS", "FALSE")
    r_bin = r"C:\Program Files\R\R-4.6.1\bin\x64"
    os.environ["R_HOME"] = r"C:\Program Files\R\R-4.6.1"
    if r_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = r_bin + os.pathsep + os.environ.get("PATH", "")
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr

    importr("SingleR")
    reference_matrix = reference.layers["logcounts"]
    gene_positions = pd.Index(reference.var_names).get_indexer(genes)
    if np.any(gene_positions < 0):
        raise ValueError("Reference is missing overlap genes")
    reference_dense = reference_matrix[:, gene_positions].T.toarray() if issparse(reference_matrix) else np.asarray(reference_matrix[:, gene_positions]).T
    started = time.perf_counter()
    with localconverter(ro.default_converter + numpy2ri.converter):
        ro.globalenv["stage12_ref"] = np.asarray(reference_dense, dtype=np.float64)
        ro.globalenv["stage12_test"] = np.asarray(query_expression, dtype=np.float64)
    ro.globalenv["stage12_genes"] = ro.StrVector(genes)
    ro.globalenv["stage12_ref_ids"] = ro.StrVector(list(map(str, reference.obs_names)))
    ro.globalenv["stage12_test_ids"] = ro.StrVector(profile_ids)
    ro.globalenv["stage12_labels"] = ro.StrVector(reference.obs["author_label"].astype(str).tolist())
    ro.r("rownames(stage12_ref) <- stage12_genes; colnames(stage12_ref) <- stage12_ref_ids")
    ro.r("rownames(stage12_test) <- stage12_genes; colnames(stage12_test) <- stage12_test_ids")
    ro.r("stage12_pred <- SingleR::SingleR(test=stage12_test, ref=stage12_ref, labels=stage12_labels, fine.tune=TRUE, prune=TRUE)")
    labels = list(map(str, ro.r("as.character(stage12_pred$labels)")))
    pruned = list(map(str, ro.r('ifelse(is.na(stage12_pred$pruned.labels), "Unassigned", as.character(stage12_pred$pruned.labels))')))
    delta = list(map(float, ro.r("as.numeric(stage12_pred$delta.next)")))
    score_names = list(map(str, ro.r("colnames(stage12_pred$scores)")))
    with localconverter(ro.default_converter + numpy2ri.converter):
        scores = np.asarray(ro.r("stage12_pred$scores"), dtype=float)
    rows = []
    for i, profile_id in enumerate(profile_ids):
        score_map = {name: float(scores[i, j]) for j, name in enumerate(score_names)}
        main, main_reason = map_prediction(pruned[i], "main")
        fine, fine_reason = map_prediction(pruned[i], "fine")
        rows.append({"profile_id": profile_id, "raw_label": labels[i], "pruned_label": pruned[i], "delta_next": delta[i], "max_score": max(score_map.values()), "scores": score_map, "main_prediction": main, "main_abstention_reason": main_reason, "fine_prediction": fine, "fine_abstention_reason": fine_reason})
    return rows, {"runtime_seconds": time.perf_counter()-started, "fine_tune": True, "prune": True, "reference_cells": reference.n_obs, "genes": len(genes), "profiles": len(profile_ids)}


def expand_predictions(predictions: pd.DataFrame, partitions: dict[str, pd.Series]) -> pd.DataFrame:
    records = []
    lookup = predictions.set_index(["partition", "cluster_id"])
    for partition, assignments in partitions.items():
        for cell_id, cluster in assignments.items():
            row = lookup.loc[(partition, str(cluster))]
            records.append({"cell_id": str(cell_id), "partition": partition, "cluster_id": str(cluster), "raw_label": row.raw_label, "pruned_label": row.pruned_label, "main_prediction": row.main_prediction, "main_abstention_reason": row.main_abstention_reason, "fine_prediction": row.fine_prediction, "fine_abstention_reason": row.fine_abstention_reason})
    return pd.DataFrame(records)


def score_predictions(frame: pd.DataFrame, truth_column: str, prediction_column: str, classes: list[str], supported: set[str]) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    truth = frame[truth_column].astype(str)
    pred = frame[prediction_column].astype(str)
    assigned = pred != UNASSIGNED
    precision, recall, f1, support = precision_recall_fscore_support(truth, pred, labels=classes, zero_division=0)
    metrics = {
        "n_cells": len(frame), "all_cell_accuracy": float(accuracy_score(truth, pred)),
        "annotation_ari": float(adjusted_rand_score(truth, pred)),  # O1b metric (PROTOCOL.md 6.2)
        "macro_f1": float(f1_score(truth, pred, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, pred, labels=classes, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "prediction_coverage": float(assigned.mean()), "unassigned_rate": float((~assigned).mean()),
        "accuracy_among_assigned": float((truth[assigned] == pred[assigned]).mean()) if assigned.any() else None,
        "taxonomy_eligibility": float(truth.isin(supported).mean()),
    }
    supported_mask = truth.isin(supported)
    unsupported_mask = ~supported_mask
    metrics["supported_true_classes"] = {
        "n_cells": int(supported_mask.sum()), "fraction": float(supported_mask.mean()),
        "accuracy": float((truth[supported_mask] == pred[supported_mask]).mean()) if supported_mask.any() else None,
        "coverage": float(assigned[supported_mask].mean()) if supported_mask.any() else None,
        "accuracy_among_assigned": float((truth[supported_mask & assigned] == pred[supported_mask & assigned]).mean()) if (supported_mask & assigned).any() else None,
    }
    metrics["unsupported_true_classes"] = {
        "n_cells": int(unsupported_mask.sum()), "fraction": float(unsupported_mask.mean()),
        "false_assignment_rate": float(assigned[unsupported_mask].mean()) if unsupported_mask.any() else None,
        "unassigned_rate": float((~assigned[unsupported_mask]).mean()) if unsupported_mask.any() else None,
        "predicted_label_distribution": pred[unsupported_mask].value_counts().to_dict(),
    }
    per_class = pd.DataFrame({"class": classes, "precision": precision, "recall": recall, "f1": f1, "support": support})
    columns = classes + [UNASSIGNED]
    cm = pd.DataFrame(confusion_matrix(truth, pred, labels=columns), index=columns, columns=columns)
    return metrics, per_class, cm


def _versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for package in ("anndata", "numpy", "pandas", "scanpy", "scipy", "scikit-learn", "rpy2"):
        try: result[package] = version(package)
        except PackageNotFoundError: result[package] = "unknown"
    return result


def execute(query_root: Path, cluster_root: Path, reference_root: Path, output_root: Path, *, include_sensitivity: bool = True) -> Path:
    query_path = query_root/"prepared"/"clustering_input_counts.h5ad"
    label_path = query_root/"prepared"/"evaluation_labels.csv"
    reference_path = reference_root/"prepared"/"reference_v1"/"segerstolpe_pancreas_reference.h5ad"
    mapping_path = reference_root/"prepared"/"reference_v1"/"taxonomy_mapping_protocol.json"
    if sha256_file(query_path)!=QUERY_SHA256 or sha256_file(reference_path)!=REFERENCE_SHA256 or sha256_file(label_path)!=LABEL_SHA256:
        raise ValueError("Frozen input/reference checksum gate failed")
    verify_ledger(query_root); verify_ledger(cluster_root); verify_ledger(reference_root)
    query = ad.read_h5ad(query_path, backed="r")
    cell_ids = list(map(str, query.obs_names)); query_genes = list(map(str, query.var_names)); query.file.close()
    baseline = load_fixed_assignments(cluster_root/"seed0_assignments_baseline.csv", cell_ids, expected_sha256=BASELINE_ASSIGNMENT_SHA256, expected_clusters=19)
    partitions = {"baseline_resolution_0.7": baseline}
    if include_sensitivity:
        partitions["exploratory_direct_rag_resolution_0.25"] = load_fixed_assignments(cluster_root/"seed0_assignments_direct_rag.csv", cell_ids, expected_sha256=DIRECT_ASSIGNMENT_SHA256, expected_clusters=14)
    reference = ad.read_h5ad(reference_path)
    overlap = [gene for gene in query_genes if gene in set(map(str, reference.var_names))]
    if len(overlap)!=15703:
        raise ValueError(f"Gene overlap changed: {len(overlap)}")
    protocol = {"prediction_unit":"fixed Leiden cluster", "primary_partition":"baseline_resolution_0.7", "sensitivity_partition":"exploratory_direct_rag_resolution_0.25" if include_sensitivity else None, "reference_sha256":REFERENCE_SHA256, "mapping_sha256":sha256_file(mapping_path), "query_normalization":"normalize_total(10000), log1p, then cluster mean", "reference_expression":"frozen logcounts layer", "gene_intersection_count":len(overlap), "singler":{"fine_tune":True,"prune":True,"pruned_policy":"Unassigned"}, "unsupported_mapping_policy":"Unassigned", "labels_available_to_prediction":False, "platforms":{"reference":"Smart-seq2","query":"inDrop"}, "reference_donors":"six healthy plus four T2D", "mapping":json.loads(mapping_path.read_text())}
    started=time.perf_counter()
    query_expr, genes, profile_meta = prepare_query_profiles(query_path, partitions, overlap)
    singler_rows, singler_status = run_singler(reference, query_expr, genes, [x["profile_id"] for x in profile_meta])
    pred = pd.DataFrame(singler_rows).merge(pd.DataFrame(profile_meta), on="profile_id", validate="one_to_one")
    cells = expand_predictions(pred, partitions)
    run_dir=output_root/f"baron_pancreas_singler_v1_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True,exist_ok=False)
    pred.assign(scores=pred.scores.map(json.dumps)).to_csv(run_dir/"cluster_predictions_frozen.csv",index=False)
    cells.to_csv(run_dir/"cell_predictions_frozen.csv",index=False)
    (run_dir/"frozen_annotation_protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    prediction_files=["cluster_predictions_frozen.csv","cell_predictions_frozen.csv","frozen_annotation_protocol.json"]
    prediction_manifest={name:sha256_file(run_dir/name) for name in prediction_files}
    prediction_manifest["frozen_before_evaluation_labels_loaded"]=True
    (run_dir/"prediction_freeze_manifest.json").write_text(json.dumps(prediction_manifest,indent=2),encoding="utf-8")

    # Scoring boundary: evaluation labels are opened only after frozen predictions exist.
    labels=pd.read_csv(label_path,dtype=str)
    if labels.cell_id.tolist()!=cell_ids: raise ValueError("Evaluation-label order mismatch")
    all_metrics={}
    for partition in partitions:
        scored=cells[cells.partition==partition].merge(labels,on="cell_id",validate="one_to_one")
        all_metrics[partition]={}
        for taxonomy, truth_col, pred_col, classes, supported in (("main","Assigned_cluster","main_prediction",BARON_MAIN_CLASSES,{x for x in MAIN_MAPPING.values() if x}), ("fine","Assigned_subcluster","fine_prediction",BARON_FINE_CLASSES,{x for x in FINE_MAPPING.values() if x})):
            metrics,per_class,cm=score_predictions(scored,truth_col,pred_col,classes,supported)
            all_metrics[partition][taxonomy]=metrics
            slug=partition.replace(".","p")
            per_class.to_csv(run_dir/f"per_class_{slug}_{taxonomy}.csv",index=False)
            cm.to_csv(run_dir/f"confusion_matrix_{slug}_{taxonomy}.csv")
            cluster_truth=scored.groupby("cluster_id",sort=False)[truth_col]
            majority=cluster_truth.agg(lambda x:x.value_counts().idxmax())
            purity=cluster_truth.agg(lambda x:x.value_counts().max()/len(x))
            cluster_pred=scored.groupby("cluster_id",sort=False)[pred_col].first()
            pd.DataFrame({"cluster_id":majority.index,"majority_truth":majority.values,"purity":purity.values,"prediction":cluster_pred.reindex(majority.index).values,"n_cells":cluster_truth.size().values}).to_csv(run_dir/f"cluster_purity_{slug}_{taxonomy}.csv",index=False)
    (run_dir/"metrics.json").write_text(json.dumps(all_metrics,indent=2,default=str),encoding="utf-8")
    abstention={partition:{taxonomy:cells[cells.partition==partition][f"{taxonomy}_abstention_reason"].value_counts().to_dict() for taxonomy in ("main","fine")} for partition in partitions}
    (run_dir/"coverage_and_abstention.json").write_text(json.dumps(abstention,indent=2),encoding="utf-8")
    manifest={"experiment":"Stage 12E-2 controlled coverage-aware Baron pancreas SingleR benchmark","created_utc":datetime.now(timezone.utc).isoformat(),"prediction_manifest_sha256":sha256_file(run_dir/"prediction_freeze_manifest.json"),"input_checksums":{"query":QUERY_SHA256,"labels":LABEL_SHA256,"reference":REFERENCE_SHA256,"baseline_assignments":BASELINE_ASSIGNMENT_SHA256,"direct_assignments":DIRECT_ASSIGNMENT_SHA256 if include_sensitivity else None},"clusters":{k:int(v.nunique()) for k,v in partitions.items()},"singler":singler_status,"runtime_seconds":time.perf_counter()-started,"scientific_scope":"cluster-level decisions expanded to correlated cells; cells are not independent annotation decisions","no_marker_or_hpca_fallback":True,"production_agents_modified":False,"software_versions":_versions()}
    (run_dir/"experiment_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    files=sorted(p for p in run_dir.iterdir() if p.is_file() and p.name!="artifact_checksums.sha256")
    (run_dir/"artifact_checksums.sha256").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files),encoding="utf-8")
    return run_dir


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-root",required=True); parser.add_argument("--cluster-root",required=True); parser.add_argument("--reference-root",required=True); parser.add_argument("--output-root",default="benchmarks/annotation_runs/baron_pancreas"); parser.add_argument("--no-sensitivity",action="store_true")
    args=parser.parse_args(); print(execute(Path(args.query_root),Path(args.cluster_root),Path(args.reference_root),Path(args.output_root),include_sensitivity=not args.no_sensitivity))


if __name__=="__main__": main()
