# src/benchmarks/journal_run.py — Gate 3 clustering run: all arms on all datasets
"""One runner for the frozen journal benchmark (PROTOCOL.md sections 3, 4, 6.1, 9).

Per dataset:
  1. verify the Gate 2 lock (refuses to run if any frozen input changed)
  2. load counts and set labels aside (labels never enter preprocessing or any arm)
  3. section 3 preprocessing; one neighbour graph (seed 0) shared by every arm
  4. resolve each arm's resolution without labels:
       A0 0.7 | A1 direct RAG | A2 verified RAG | A3 router (decisions v2)
       C2 stability selector | C3 random off-tissue paper | C4 wrong-tissue query
     and C1 (oracle, uses labels) = grid value with the best mean ARI
  5. Leiden for every (resolution, seed 0-29) needed, each computed once and
     shared by all arms that use that resolution (identical by determinism)
  6. write results.json, per_seed.csv, grid.csv with provenance and hashes
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.benchmarks.gate2 import LOCK, verify_lock
from src.pipeline.cluster import run_leiden
from src.schemas.config import PipelineConfig

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "benchmarks/journal_runs"
SEEDS = tuple(range(30))
GRID = tuple(round(0.1 * i, 1) for i in range(1, 21))          # 0.1 ... 2.0
BASELINE = 0.7
C2_SUBSAMPLES, C2_FRACTION, C2_SEED = 20, 0.8, 0
C3_SEED = 0
RESOLUTION_RANGE = (0.0, 3.0)
ARMS = ("A0", "A1", "A2", "A3", "C1", "C2", "C3", "C4")

DATASETS: dict[str, dict[str, Any]] = {
    "zheng68k": {"manifest": "benchmarks/manifests/zheng68k_real.json", "tissue": "PBMC"},
    "pbmc12k": {"manifest": "benchmarks/manifests/pbmc12k.json", "tissue": "PBMC"},
    "baron": {"manifest": None, "tissue": "pancreas"},
    "muraro": {"manifest": "benchmarks/manifests/muraro.json", "tissue": "pancreas"},
    "paul15": {"manifest": "benchmarks/manifests/paul15.json", "tissue": "bone_marrow"},
    "ts_lung": {"manifest": "benchmarks/manifests/ts_lung.json", "tissue": "lung"},
    "ts_bone_marrow": {"manifest": "benchmarks/manifests/ts_bone_marrow.json", "tissue": "bone_marrow"},
}
# Held-out datasets for the exploratory arms (PROTOCOL.md section 10); not part of the frozen run.
HELDOUT: dict[str, dict[str, Any]] = {
    "he_blood": {"manifest": "benchmarks/manifests/heldout/he_blood.json", "tissue": "PBMC"},
    "lawlor": {"manifest": "benchmarks/manifests/heldout/lawlor.json", "tissue": "pancreas"},
    "segerstolpe": {"manifest": "benchmarks/manifests/heldout/segerstolpe.json", "tissue": "pancreas"},
}
HELDOUT_OUT_ROOT = ROOT / "benchmarks/heldout_runs"


def _spec(dataset_id: str) -> dict[str, Any]:
    return DATASETS[dataset_id] if dataset_id in DATASETS else HELDOUT[dataset_id]


def _sha_text(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- loading + preprocessing
def load_dataset(dataset_id: str) -> tuple[ad.AnnData, pd.Series, dict[str, Any]]:
    """Counts without labels, labels (same cell order), and the QC rule to apply."""
    spec = _spec(dataset_id)
    if dataset_id == "baron":
        from src.benchmarks.gate2 import BARON_EXPERIMENT_GLOB
        import glob
        exp = json.loads(Path(sorted(glob.glob(str(ROOT / BARON_EXPERIMENT_GLOB)))[-1]).read_text(encoding="utf-8"))
        prov = exp["preparation_provenance"]
        adata = ad.read_h5ad(prov["input_path"])
        labels = pd.read_csv(prov["evaluation_labels_path"]).set_index("cell_id")["Assigned_cluster"]
        labels = labels.loc[adata.obs_names.astype(str)]
        qc = {"apply": False, "mt": False, "reason": "prepared input; cells already retained by the frozen Baron harness"}
        return adata, labels.astype(str), {"source": prov["input_path"], "label_key": "Assigned_cluster", "qc": qc}
    manifest = json.loads((ROOT / spec["manifest"]).read_text(encoding="utf-8"))
    adata = ad.read_h5ad(ROOT / manifest["canonical_source_path"])
    key = manifest["label_column"]
    labels = adata.obs[key].astype(str).copy()
    adata.obs = adata.obs.drop(columns=[c for c in adata.obs.columns])      # labels and metadata out
    raw = manifest.get("raw_counts") is True
    mt = bool((manifest.get("mitochondrial_qc") or {}).get("available"))
    qc = {"apply": raw, "mt": raw and mt,
          "reason": "raw counts: section 3 QC" if raw else "not raw counts (or prepared): QC skipped as in the frozen harness"}
    return adata, labels, {"source": manifest["canonical_source_path"], "label_key": key, "qc": qc}


def preprocess(adata: ad.AnnData, qc: dict[str, Any], cfg: PipelineConfig) -> tuple[ad.AnnData, dict[str, Any]]:
    work = adata.copy()
    n0 = work.n_obs
    if qc["apply"]:
        sc.pp.filter_cells(work, min_genes=cfg.min_genes)
        sc.pp.filter_genes(work, min_cells=cfg.min_cells)
        if qc["mt"]:
            work.var["mt"] = work.var_names.str.upper().str.startswith("MT-")
            sc.pp.calculate_qc_metrics(work, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
            work = work[work.obs["pct_counts_mt"] < 20].copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(work, n_top_genes=2000, flavor="seurat")
    work = work[:, work.var["highly_variable"]].copy()
    sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=50, random_state=0)
    sc.pp.neighbors(work, use_rep="X_pca", random_state=0)        # k = 15 (Scanpy default), shared by all arms
    return work, {"cells_in": n0, "cells_after_qc": int(work.n_obs), "genes_used": int(work.n_vars)}


# ---------------------------------------------------------------- arm resolutions (no labels)
def _valid(value: Any) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return RESOLUTION_RANGE[0] < v <= RESOLUTION_RANGE[1]


def rag_arms(tissue: str, dataset_id: str) -> dict[str, dict[str, Any]]:
    from src.benchmarks.pbmc12k_three_arm import build_three_arm_configs
    setup = build_three_arm_configs(PipelineConfig(), tissue=tissue)
    name = "decisions.v2.json" if dataset_id in DATASETS else "decisions_heldout.v1.json"
    decisions = json.loads((ROOT / "benchmarks/router" / name).read_text(encoding="utf-8"))
    decision = decisions["decisions"][dataset_id]
    a2 = float(setup.verified_rag_config.resolution)
    return {
        "A0": {"resolution": BASELINE, "source": "trusted default"},
        "A1": {"resolution": float(setup.direct_rag_config.resolution),
               "source": setup.provenance.get("direct_resolution_status"),
               "claim": next((c for c in setup.provenance.get("full_original_rag_claims", [])
                              if c.get("parameter") == "resolution"
                              and c.get("retrieval_source") != "reviewed_evidence_manifest"), None)},
        "A2": {"resolution": a2, "source": setup.provenance.get("verification_outcome"),
               "verifier_log": [e for e in setup.verifier_audit if e["action"] in ("parameter_finalized", "consensus_not_reached")]},
        "A3": {"resolution": a2 if decision["use_rag"] else BASELINE,
               "source": f"router use_rag={decision['use_rag']} ({decision['decided_by']})", "reason": decision["reason"]},
    }


def c3_random_paper(tissue: str) -> dict[str, Any]:
    """Resolution from a KB-1 chunk drawn at random (seed 0) among chunks NOT tagged with this tissue."""
    from src.knowledge_base.vector_store import VectorStore
    from src.config.settings import settings
    from src.rag.evidence import normalize_tissue
    from src.rag.resolution_extractor import ResolutionExtractor
    meta = json.loads((ROOT / settings.kb1_index / "kb1_meta.json").read_text(encoding="utf-8"))
    t = normalize_tissue(tissue)
    pool = [i for i, m in enumerate(meta)
            if normalize_tissue(m.get("tissue")) not in {t, "general"} and str(m.get("states_resolution")) == "True"]
    order = np.random.default_rng(C3_SEED).permutation(pool)
    ex = ResolutionExtractor()
    for tried, i in enumerate(order, 1):
        m = meta[int(i)]
        r = ex.from_text(m["text"])
        if r.value is not None and _valid(r.value):
            return {"resolution": float(r.value), "source": f"random off-tissue chunk (seed {C3_SEED}, draw {tried})",
                    "claim": {"pmcid": m.get("pmcid"), "pmid": m.get("pmid"), "tissue": m.get("tissue"),
                              "sentence": r.sentence, "extractor": r.extractor}}
    return {"resolution": BASELINE, "source": "fallback: no off-tissue claim found"}


def c4_wrong_tissue() -> dict[str, Any]:
    """Top KB-1 resolution claim for the deliberately mismatched tissue query 'tumor'."""
    from src.rag.parameter_recommender import recommend_parameters
    _, claims = recommend_parameters("tumor")
    kb1 = [c for c in claims if c["parameter"] == "resolution" and c.get("retrieval_source") == "untrusted_faiss"]
    if kb1 and _valid(kb1[0]["value"]):
        c = kb1[0]
        return {"resolution": float(c["value"]), "source": "top claim for tissue query 'tumor'",
                "claim": {k: c.get(k) for k in ("pmid", "pmcid", "title", "extracted_sentence", "extractor")}}
    return {"resolution": BASELINE, "source": "fallback: no claim for 'tumor'"}


def c2_stability(graph: ad.AnnData) -> dict[str, Any]:
    """Grid value maximising mean pairwise ARI of Leiden on 20 random 80% subsamples (seed 0).
    Subsamples use the induced sub-graph of the shared neighbour graph. Ties -> smaller resolution."""
    rng = np.random.default_rng(C2_SEED)
    n = graph.n_obs
    size = int(round(C2_FRACTION * n))
    subsets = [np.sort(rng.choice(n, size=size, replace=False)) for _ in range(C2_SUBSAMPLES)]
    scores = {}
    for r in GRID:
        runs = []
        for idx in subsets:
            sub = run_leiden(graph[idx].copy(), resolution=r, random_state=0)
            runs.append(pd.Series(sub.obs["leiden"].astype(str).to_numpy(), index=idx))
        pair = []
        for a, b in combinations(runs, 2):
            common = a.index.intersection(b.index)
            pair.append(adjusted_rand_score(a.loc[common], b.loc[common]))
        scores[r] = float(np.mean(pair))
    best = max(GRID, key=lambda r: (round(scores[r], 12), -r))
    return {"resolution": best, "source": "stability selector (chooseR-style)", "grid_scores": scores}


# ---------------------------------------------------------------- clustering + scoring
def cluster_all(graph: ad.AnnData, labels: pd.Series, resolutions: set[float],
                seeds=SEEDS) -> pd.DataFrame:
    rows = []
    truth = labels.loc[graph.obs_names].astype(str).to_numpy()
    for r in sorted(resolutions):
        for s in seeds:
            t = time.perf_counter()
            out = run_leiden(graph.copy(), resolution=r, random_state=int(s))
            pred = out.obs["leiden"].astype(str).to_numpy()
            rows.append({"resolution": r, "seed": s, "ari": float(adjusted_rand_score(truth, pred)),
                         "nmi": float(normalized_mutual_info_score(truth, pred)),
                         "n_clusters": int(len(set(pred))), "leiden_seconds": round(time.perf_counter() - t, 3)})
    return pd.DataFrame(rows)


@dataclass
class RunResult:
    dataset_id: str
    out_dir: Path
    summary: dict[str, Any] = field(default_factory=dict)


def run_dataset(dataset_id: str, seeds=SEEDS, out_root: Path = OUT_ROOT, check_lock: bool = True) -> RunResult:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    if check_lock:
        verify_lock()
    spec = _spec(dataset_id)
    adata, labels, load_info = load_dataset(dataset_id)
    graph, prep = preprocess(adata, load_info["qc"], PipelineConfig())
    labels = labels.loc[graph.obs_names]
    timings["load_preprocess"] = time.perf_counter() - t0

    t = time.perf_counter()
    arms = rag_arms(spec["tissue"], dataset_id)
    arms["C3"] = c3_random_paper(spec["tissue"])
    arms["C4"] = c4_wrong_tissue()
    timings["rag_arms"] = time.perf_counter() - t
    t = time.perf_counter()
    arms["C2"] = c2_stability(graph)
    timings["c2"] = time.perf_counter() - t

    t = time.perf_counter()
    needed = set(GRID) | {round(a["resolution"], 6) for a in arms.values()}
    table = cluster_all(graph, labels, needed, seeds)
    timings["leiden_all"] = time.perf_counter() - t
    grid_means = table[table.resolution.isin(GRID)].groupby("resolution")["ari"].mean()
    c1 = float(max(GRID, key=lambda r: (round(grid_means[r], 12), -r)))
    arms["C1"] = {"resolution": c1, "source": "oracle: best mean ARI on the grid (uses labels; upper bound only)"}

    per_seed = []
    for arm in ARMS:
        r = round(arms[arm]["resolution"], 6)
        sub = table[np.isclose(table.resolution, r)].sort_values("seed")
        for _, row in sub.iterrows():
            per_seed.append({"dataset": dataset_id, "arm": arm, **row.to_dict()})
    per_seed = pd.DataFrame(per_seed)
    summary = {arm: {"resolution": arms[arm]["resolution"],
                     "mean_ari": float(per_seed[per_seed.arm == arm].ari.mean()),
                     "sd_ari": float(per_seed[per_seed.arm == arm].ari.std(ddof=0)),
                     "mean_nmi": float(per_seed[per_seed.arm == arm].nmi.mean()),
                     "mean_n_clusters": float(per_seed[per_seed.arm == arm].n_clusters.mean())} for arm in ARMS}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / dataset_id / f"{dataset_id}_{stamp}_{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    table.to_csv(out / "grid.csv", index=False)
    timings["total"] = time.perf_counter() - t0
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {
        "dataset_id": dataset_id, "tissue_query": spec["tissue"], "n_seeds": len(seeds),
        "load": load_info, "preprocessing": prep, "arms": arms, "summary": summary,
        "timings_seconds": {k: round(v, 1) for k, v in timings.items()},
        "provenance": {"git_commit": commit, "gate2_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                       "lock_verified": check_lock, "labels_sha256": _sha_text(labels.tolist()),
                       "cell_ids_sha256": _sha_text(list(map(str, graph.obs_names))),
                       "run_utc": stamp},
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    (out / "SHA256SUMS.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    return RunResult(dataset_id, out, summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=list(DATASETS) + list(HELDOUT) + ["all"])
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    args = ap.parse_args()
    ids = list(DATASETS) if "all" in args.datasets else args.datasets
    for ds in ids:
        held = ds in HELDOUT
        res = run_dataset(ds, seeds=tuple(range(args.seeds)), out_root=HELDOUT_OUT_ROOT if held else OUT_ROOT,
                          check_lock=not held)
        print(f"\n== {ds} -> {res.out_dir}")
        for arm, s in res.summary.items():
            print(f"  {arm}: res {s['resolution']:<5} ARI {s['mean_ari']:.3f} ± {s['sd_ari']:.3f}  "
                  f"NMI {s['mean_nmi']:.3f}  clusters {s['mean_n_clusters']:.1f}")


if __name__ == "__main__":
    main()
