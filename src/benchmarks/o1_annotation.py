# src/benchmarks/o1_annotation.py — O1 annotation run (PROTOCOL.md section 6.2)
"""Annotation on the A0 baseline clustering (Leiden 0.7, seed 0) of the Gate 3 graph.

Datasets: zheng68k, pbmc12k (blood) and baron (pancreas).
Methods (cluster level, pruned: uncertain calls are Unassigned):
  singler   blood: celldex HPCA label.main -> lineage (O1b method, named in advance)
                   celldex Monaco label.fine -> Zheng68k fine classes
            pancreas: frozen Segerstolpe reference via the Baron harness (unchanged)
  marker    canonical PBMC marker overlap (blood only; KB has no pancreas panel)
  kb2       KB-2 marker retrieval (blood only)
  consensus lineage label agreed by >= 2 of the 3 blood methods (HIGH 3/3, MED 2/3), else Unassigned
Label maps: benchmarks/manifests/label_maps/*.json (frozen at Gate 2). Labels are only
read after all predictions are made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from sklearn.metrics import adjusted_rand_score

from src.benchmarks import journal_run as jr
from src.benchmarks.baron_pancreas_annotation_benchmark import score_predictions
from src.benchmarks.gate2 import LOCK, verify_lock
from src.pipeline.cluster import run_leiden
from src.schemas.config import PipelineConfig

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "benchmarks/o1_runs"
MAPS = ROOT / "benchmarks/manifests/label_maps"
U = "Unassigned"
BOOTSTRAP, BOOT_SEED = 1000, 0
SEGERSTOLPE = ROOT / "data/annotation_references/pancreas/segerstolpe_stage12e1_v1_20261028T160000Z/prepared/reference_v1/segerstolpe_pancreas_reference.h5ad"
MARKER_TO_LINEAGE = {"CD4 T cell": "T cell", "CD8 T cell": "T cell", "T cell": "T cell", "B cell": "B cell",
                     "NK cell": "NK cell", "CD14 Monocyte": "Monocyte", "FCGR3A Monocyte": "Monocyte",
                     "Monocyte": "Monocyte", "Dendritic cell": "Dendritic cell", "Platelet": "Megakaryocyte/Platelet"}


# ------------------------------------------------------------------ clustering + expression
def a0_partition(dataset_id: str):
    adata, labels, info = jr.load_dataset(dataset_id)
    graph, prep = jr.preprocess(adata, info["qc"], PipelineConfig())
    leiden = run_leiden(graph.copy(), resolution=jr.BASELINE, random_state=0).obs["leiden"].astype(str)
    counts = adata[graph.obs_names].copy()
    return counts, leiden, labels.loc[graph.obs_names].astype(str), {**info, "preprocessing": prep}


def lognorm(counts: ad.AnnData, dataset_id: str) -> ad.AnnData:
    work = counts.copy()
    if dataset_id == "pbmc12k":                       # Ensembl -> symbols for references and markers
        table = pd.read_csv(ROOT / "data/kb/ensembl_to_symbol_grch38.tsv", sep="\t", header=None, names=["id", "sym"])
        sym = pd.Series(table.sym.values, index=table.id).to_dict()
        names = pd.Series([sym.get(g, "") for g in work.var_names])
        keep = (names != "").to_numpy() & ~names.duplicated().to_numpy()
        work = work[:, keep].copy()
        work.var_names = names[keep].to_numpy()
    work.var_names_make_unique()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    return work


def cluster_means(expr: ad.AnnData, leiden: pd.Series) -> tuple[np.ndarray, list[str]]:
    ids = sorted(leiden.unique(), key=int)
    cols = []
    for cid in ids:
        m = expr.X[(leiden == cid).to_numpy()]
        cols.append(np.asarray(m.mean(axis=0)).ravel() if issparse(m) else np.asarray(m).mean(axis=0))
    return np.column_stack(cols).astype(np.float64), ids


# ------------------------------------------------------------------ methods
RSCRIPT = str(Path("C:/Program Files/R/R-4.6.1/bin/x64/Rscript.exe"))
R_SCRIPT = ROOT / "scripts/singler_run.R"


def _singler_rscript(profiles: np.ndarray, genes: list[str], ids: list[str], ref_args: list[str]) -> dict[str, dict]:
    """SingleR (fine.tune=TRUE, prune=TRUE) via Rscript; rpy2 cannot start R here without Rtools."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        test = Path(tmp) / "test.csv"
        out = Path(tmp) / "out.csv"
        pd.DataFrame(profiles, index=genes, columns=ids).to_csv(test)
        args = [RSCRIPT, str(R_SCRIPT), str(test), str(out)] + [a(tmp) if callable(a) else a for a in ref_args]
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"SingleR failed: {proc.stderr[-800:]}")
        res = pd.read_csv(out, dtype={"cluster_id": str})
    return {r.cluster_id: {"raw": r.label, "pruned": r.pruned, "delta_next": float(r.delta_next)} for r in res.itertuples()}


def singler_celldex(profiles: np.ndarray, genes: list[str], ids: list[str], reference: str, level: str) -> dict[str, dict]:
    return _singler_rscript(profiles, genes, ids, ["celldex", reference, level])


def singler_baron(expr: ad.AnnData, leiden: pd.Series) -> dict[str, dict]:
    """Frozen Segerstolpe reference (logcounts layer, author labels) and Baron main mapping, as in the Baron harness."""
    from scipy.io import mmwrite
    from scipy.sparse import csr_matrix
    from src.benchmarks.baron_pancreas_annotation_benchmark import map_prediction
    reference = ad.read_h5ad(SEGERSTOLPE)
    ref_genes = set(map(str, reference.var_names))
    genes = [g for g in map(str, expr.var_names) if g in ref_genes]
    profiles, ids = cluster_means(expr[:, genes], leiden)
    ref = reference[:, genes]
    mat = ref.layers["logcounts"]

    def write_ref(tmp):
        mmwrite(str(Path(tmp) / "ref.mtx"), csr_matrix(mat).T.tocoo())
        (Path(tmp) / "genes.txt").write_text("\n".join(genes) + "\n", encoding="utf-8")
        (Path(tmp) / "labels.txt").write_text(
            "\n".join(reference.obs["author_label"].astype(str)) + "\n", encoding="utf-8")
        return str(Path(tmp) / "ref.mtx")
    calls = _singler_rscript(profiles, genes, ids, ["matrix", write_ref,
                                                    lambda tmp: str(Path(tmp) / "genes.txt"),
                                                    lambda tmp: str(Path(tmp) / "labels.txt")])
    for cid, c in calls.items():
        c["main"] = map_prediction(c["pruned"], "main")[0]
    return calls


def marker_methods(expr: ad.AnnData, leiden: pd.Series) -> tuple[dict[str, str], dict[str, str]]:
    from src.agents.annotation.method_kb2 import annotate_kb2
    from src.agents.annotation.method_overlap import annotate_overlap
    work = expr.copy()
    work.obs["leiden"] = pd.Categorical(leiden.to_numpy())
    sc.tl.rank_genes_groups(work, "leiden", method="wilcoxon")
    return annotate_overlap(work), annotate_kb2(work)


# ------------------------------------------------------------------ scoring
def _cluster_accuracy(frame: pd.DataFrame, col: str) -> dict[str, Any]:
    g = frame.groupby("cluster_id")
    majority = g["truth"].agg(lambda v: v.value_counts().idxmax())
    pred = g[col].first()
    ok = pred == majority
    n, k = len(ok), int(ok.sum())
    z = 1.96
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"cluster_level_accuracy": k / n, "clusters": n, "clusters_correct": k, "wilson95": [round(c - h, 3), round(c + h, 3)]}


def _bootstrap(frame: pd.DataFrame, col: str) -> dict[str, list[float]]:
    """Cluster bootstrap (resample clusters with replacement) for cell accuracy and ARI."""
    rng = np.random.default_rng(BOOT_SEED)
    groups = {cid: idx for cid, idx in frame.groupby("cluster_id").indices.items()}
    keys = list(groups)
    acc, ari = [], []
    for _ in range(BOOTSTRAP):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        t, p = frame["truth"].to_numpy()[idx], frame[col].to_numpy()[idx]
        acc.append(float((t == p).mean())); ari.append(float(adjusted_rand_score(t, p)))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return {"accuracy_ci95": q(acc), "ari_ci95": q(ari)}


def score(frame: pd.DataFrame, col: str, classes: list[str]) -> dict[str, Any]:
    metrics, per_class, _ = score_predictions(frame, "truth", col, classes, set(classes))
    out = dict(metrics)
    out.update(_cluster_accuracy(frame, col))
    out.update(_bootstrap(frame, col))
    out["per_class_f1"] = {r["class"]: round(float(r["f1"]), 3) for _, r in per_class.iterrows()} if "class" in per_class else {}
    return out


def consensus(votes: list[str]) -> tuple[str, str]:
    valid = [v for v in votes if v != U]
    if not valid:
        return U, "LOW"
    label, n = Counter(valid).most_common(1)[0]
    if n == 3:
        return label, "HIGH"
    if n == 2:
        return label, "MED"
    return U, "LOW"


# ------------------------------------------------------------------ run
def run(dataset_id: str, out_root: Path = OUT_ROOT) -> Path:
    verify_lock(include_datasets=False)
    counts, leiden, labels, info = a0_partition(dataset_id)
    expr = lognorm(counts, dataset_id)
    lm = json.loads((MAPS / f"{dataset_id}.json").read_text(encoding="utf-8"))
    clusters = sorted(leiden.unique(), key=int)
    pred: dict[str, dict[str, str]] = {cid: {} for cid in clusters}
    raw_calls: dict[str, Any] = {}

    if dataset_id == "baron":
        s = singler_baron(expr, leiden)
        raw_calls["singler_segerstolpe"] = s
        for cid in clusters:
            pred[cid]["singler_lineage"] = s[cid]["main"]
        from src.benchmarks.pancreas_reference_preparation import BARON_MAIN_CLASSES
        taxonomies = {"lineage": (lambda t: t, BARON_MAIN_CLASSES)}
        methods = ["singler_lineage"]
    else:
        profiles, ids = cluster_means(expr, leiden)
        genes = list(map(str, expr.var_names))
        hpca = singler_celldex(profiles, genes, ids, "HumanPrimaryCellAtlasData", "label.main")
        raw_calls["singler_hpca_main"] = hpca
        marker, kb2 = marker_methods(expr, leiden)
        raw_calls["marker"], raw_calls["kb2"] = marker, kb2
        if dataset_id == "zheng68k":
            lin = lm["lineage"]
            hmap = lin["singler_hpca_main_mapping"]
            classes = lin["classes"]
            to_lin = lambda x: MARKER_TO_LINEAGE.get(x, U) if MARKER_TO_LINEAGE.get(x, U) in classes else U
            for cid in clusters:
                pred[cid]["singler_lineage"] = hmap.get(hpca[cid]["pruned"], U)
                pred[cid]["marker_lineage"] = to_lin(marker.get(cid, U))
                pred[cid]["kb2_lineage"] = to_lin(kb2.get(cid, U))
            try:
                monaco = singler_celldex(profiles, genes, ids, "MonacoImmuneData", "label.fine")
                raw_calls["singler_monaco_fine"] = monaco
                fmap = lm["fine"]["singler_monaco_fine_mapping"]
                unknown = sorted({m["pruned"] for m in monaco.values()} - set(fmap) - {U})
                if unknown:
                    raise ValueError(f"Monaco labels missing from the frozen fine map: {unknown}")
                for cid in clusters:
                    pred[cid]["singler_fine"] = fmap.get(monaco[cid]["pruned"], U)
            except Exception as exc:  # fine level is secondary; record why it is missing
                raw_calls["singler_monaco_fine_error"] = f"{type(exc).__name__}: {exc}"
            taxonomies = {"lineage": (lambda t: lin["truth_mapping"].get(t, U), classes),
                          "fine": (lambda t: lm["fine"]["truth_mapping"].get(t, U), lm["fine"]["classes"])}
        else:                                                         # pbmc12k
            from src.benchmarks.pbmc12k_annotation_benchmark import _map_marker, _map_singler
            proto = {"coarse_taxonomy": lm["lineage"], "fine_taxonomy": lm["fine"]}
            coarse_labels = lm["lineage"]["labels"]
            kb_lin = lambda x: MARKER_TO_LINEAGE.get(x, U) if MARKER_TO_LINEAGE.get(x, U) in coarse_labels else U
            for cid in clusters:
                h = hpca[cid]["pruned"]
                pred[cid]["singler_lineage"] = _map_singler(h, proto, "coarse")
                pred[cid]["singler_fine"] = _map_singler(h, proto, "fine")
                pred[cid]["marker_lineage"] = _map_marker(marker.get(cid, U) if marker.get(cid) != "Unknown" else U, proto, "coarse")
                pred[cid]["marker_fine"] = _map_marker(marker.get(cid, U) if marker.get(cid) != "Unknown" else U, proto, "fine")
                pred[cid]["kb2_lineage"] = kb_lin(kb2.get(cid, U))
            taxonomies = {"lineage": (lambda t: lm["lineage"]["truth_mapping"].get(t, U), coarse_labels),
                          "fine": (lambda t: t if t in lm["fine"]["labels"] else U, lm["fine"]["labels"])}
        for cid in clusters:
            lab, conf = consensus([pred[cid]["singler_lineage"], pred[cid]["marker_lineage"], pred[cid]["kb2_lineage"]])
            pred[cid]["consensus_lineage"], pred[cid]["consensus_confidence"] = lab, conf
        methods = ["singler_lineage", "marker_lineage", "kb2_lineage", "consensus_lineage", "singler_fine", "marker_fine"]

    # ---- labels are read only from here on
    frame = pd.DataFrame({"cluster_id": leiden.to_numpy(), "truth_raw": labels.to_numpy()}, index=leiden.index)
    results: dict[str, Any] = {}
    for tax, (map_truth, classes) in taxonomies.items():
        f = frame.assign(truth=frame.truth_raw.map(map_truth))
        for m in methods:
            if not m.endswith(tax) or m not in pred[clusters[0]]:
                continue
            f[m] = f.cluster_id.map({cid: pred[cid][m] for cid in clusters})
            results[f"{m}"] = score(f, m, classes)
        if tax == "lineage" and "consensus_confidence" in pred[clusters[0]]:
            f["conf"] = f.cluster_id.map({cid: pred[cid]["consensus_confidence"] for cid in clusters})
            results["consensus_by_confidence"] = {
                c: {"cells": int((f.conf == c).sum()),
                    "accuracy": float((f[f.conf == c].truth == f[f.conf == c]["consensus_lineage"]).mean()) if (f.conf == c).any() else None}
                for c in ("HIGH", "MED", "LOW")}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / dataset_id / f"{dataset_id}_o1_{stamp}_{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame([{"cluster_id": cid, "n_cells": int((leiden == cid).sum()), **pred[cid]} for cid in clusters])
    table.to_csv(out / "cluster_predictions.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    payload = {"dataset_id": dataset_id, "partition": "A0 baseline: Leiden 0.7, seed 0, Gate 3 graph",
               "n_clusters": len(clusters), "load": {k: v for k, v in info.items() if k != "preprocessing"},
               "preprocessing": info["preprocessing"], "metrics": results, "raw_calls": raw_calls,
               "label_map_sha256": hashlib.sha256((MAPS / f"{dataset_id}.json").read_bytes()).hexdigest(),
               "provenance": {"git_commit": commit, "gate2_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                              "run_utc": stamp, "bootstrap": {"resamples": BOOTSTRAP, "seed": BOOT_SEED, "unit": "cluster"}}}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=["zheng68k", "pbmc12k", "baron"])
    for ds in ap.parse_args().datasets:
        out = run(ds)
        res = json.loads((out / "results.json").read_text(encoding="utf-8"))["metrics"]
        print(f"\n== {ds} -> {out}")
        for m, v in res.items():
            if isinstance(v, dict) and "annotation_ari" in v:
                print(f"  {m:20} clusterAcc {v['cluster_level_accuracy']:.3f}  ARI {v['annotation_ari']:.3f} {v['ari_ci95']}  "
                      f"cellAcc {v['all_cell_accuracy']:.3f} {v['accuracy_ci95']}  macroF1 {v['macro_f1']:.3f}  "
                      f"coverage {v.get('prediction_coverage', float('nan')):.3f}")


if __name__ == "__main__":
    main()
