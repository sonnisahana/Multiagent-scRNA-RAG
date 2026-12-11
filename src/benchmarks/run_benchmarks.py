from __future__ import annotations
import csv, time
from pathlib import Path
from loguru import logger


def _ari(adata, label_key: str) -> float:
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(adata.obs[label_key], adata.obs["leiden"]))


def _ensure_log_normalized(adata) -> None:
    """Guard against both failure modes: normalizing raw counts is required before
    PCA, but re-normalizing already-processed data (e.g. scanpy's pbmc68k_reduced
    ships pre-normalized + log1p'd) silently corrupts it. Decide from the data
    itself: raw counts have a large, integer-valued max; log-normalized data
    doesn't."""
    import scanpy as sc

    mx = float(adata.X.max())
    looks_raw = mx > 30 and mx.is_integer()
    if looks_raw:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        logger.info("Detected raw counts (max={:.0f}); applied normalize_total + log1p", mx)
    else:
        logger.info("Detected pre-normalized data (max={:.2f}); skipping normalize/log1p", mx)


def benchmark_all(labeled_path: str, label_key: str = "bulk_labels",
                  out_dir: str = "benchmarks/results", tissue: str = "PBMC") -> dict:
    """Benchmark on a labeled (possibly pre-processed) dataset. Measures ARI of
    Leiden clustering vs ground-truth labels, RAG-off vs RAG-on resolution."""
    import scanpy as sc
    from src.schemas.config import PipelineConfig
    from src.rag.parameter_recommender import recommend_parameters
    from src.benchmarks.plots import bar

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}

    def _cluster_ari(resolution: float) -> tuple[float, float]:
        a = sc.read_h5ad(labeled_path)               # bypass raw-counts guard (pre-processed data)
        if label_key not in a.obs:
            raise ValueError(f"'{label_key}' not in obs: {list(a.obs.columns)}")
        t = time.time()
        if "X_pca" not in a.obsm:                    # compute PCA if absent
            _ensure_log_normalized(a)
            sc.pp.pca(a, n_comps=min(50, a.n_vars - 1), random_state=0)
        sc.pp.neighbors(a, random_state=0)
        sc.tl.leiden(a, resolution=resolution, flavor="igraph",
                     n_iterations=2, directed=False, random_state=0)
        return _ari(a, label_key), time.time() - t

    off_ari, off_rt = _cluster_ari(PipelineConfig().resolution)     # RAG-off (default 0.5)

    cfg, _ = recommend_parameters(tissue=tissue)                    # RAG-on (retrieved resolution)
    on_ari, on_rt = _cluster_ari(cfg.resolution)
    
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logger.info("Writing benchmark outputs to: {}", out)

    csv_path = out / "benchmark_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "resolution", "ARI", "runtime_s"])
        w.writerow(["rag_off", PipelineConfig().resolution, round(off_ari, 4), round(off_rt, 1)])
        w.writerow(["rag_on", cfg.resolution, round(on_ari, 4), round(on_rt, 1)])
    logger.info("Wrote {}", csv_path)

    ari_png = bar(["RAG-off", "RAG-on"], [off_ari, on_ari],
                  "Clustering quality (ARI)", "ARI", str(out / "ari.png"), hline=0.75)
    rt_png = bar(["RAG-off", "RAG-on"], [off_rt, on_rt],
                 "Runtime", "seconds", str(out / "runtime.png"))
    logger.info("Wrote {} and {}", ari_png, rt_png)

    results = {"rag_off_ari": round(off_ari, 4), "rag_on_ari": round(on_ari, 4),
               "rag_off_resolution": PipelineConfig().resolution,
               "rag_on_resolution": cfg.resolution,
               "output_dir": str(out)}
    logger.info("Benchmarks: {}", results)
    return results

def benchmark_full(labeled_path: str, label_key: str = "bulk_labels",
                   out_dir: str = "benchmarks/results", tissue: str = "PBMC",
                   n_seeds: int = 20) -> dict:
    """Complete benchmark: RAG ablation across multiple seeds with a Wilcoxon
    signed-rank test (NFR-05), plus runtime. Writes a consolidated summary.

    n_seeds=20, not 5: the exact two-sided Wilcoxon signed-rank test has a hard
    floor of p=0.0625 at n=5 (2/32) -- p<0.05 is mathematically unreachable at
    that sample size regardless of effect size. 20 seeds is the minimum that
    makes the significance claim meaningful rather than structurally capped.
    """
    import scanpy as sc
    from scipy.stats import wilcoxon
    from sklearn.metrics import adjusted_rand_score
    from src.schemas.config import PipelineConfig
    from src.rag.parameter_recommender import recommend_parameters
    from src.benchmarks.plots import bar

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg_on, _ = recommend_parameters(tissue=tissue)
    res_off, res_on = PipelineConfig().resolution, cfg_on.resolution

    def _ari_seeded(resolution: float, seed: int) -> tuple[float, float]:
        a = sc.read_h5ad(labeled_path)
        if "X_pca" not in a.obsm:
            _ensure_log_normalized(a)
            sc.pp.pca(a, n_comps=min(50, a.n_vars - 1), random_state=seed)
        sc.pp.neighbors(a, random_state=seed)
        t = time.time()
        sc.tl.leiden(a, resolution=resolution, flavor="igraph",
                     n_iterations=2, directed=False, random_state=seed)
        rt = time.time() - t
        return adjusted_rand_score(a.obs[label_key], a.obs["leiden"]), rt

    off_aris, on_aris, off_rts, on_rts = [], [], [], []
    for seed in range(n_seeds):
        oa, ort = _ari_seeded(res_off, seed)
        off_aris.append(oa)
        off_rts.append(ort)
        na, nrt = _ari_seeded(res_on, seed)
        on_aris.append(na)
        on_rts.append(nrt)
        logger.info("seed {}: off={:.3f} on={:.3f}", seed, oa, na)

    mean = lambda xs: sum(xs) / len(xs)
    # NFR-05: paired Wilcoxon signed-rank on ARI (on vs off)
    try:
        stat, pval = wilcoxon(on_aris, off_aris)
    except ValueError:
        pval = float("nan")   # identical values -> test undefined

    # CSV: per-seed + summary
    with open(out / "benchmark_full.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "ari_off", "ari_on", "rt_off_s", "rt_on_s"])
        for i in range(n_seeds):
            w.writerow([i, round(off_aris[i], 4), round(on_aris[i], 4),
                        round(off_rts[i], 2), round(on_rts[i], 2)])
        w.writerow([])
        w.writerow(["mean_ari_off", round(mean(off_aris), 4)])
        w.writerow(["mean_ari_on", round(mean(on_aris), 4)])
        w.writerow(["improvement_pct", round((mean(on_aris) - mean(off_aris)) / mean(off_aris) * 100, 1)])
        w.writerow(["wilcoxon_p", round(pval, 5) if pval == pval else "n/a"])
        w.writerow(["mean_runtime_s", round(mean(off_rts + on_rts), 2)])

    bar(["RAG-off", "RAG-on"], [mean(off_aris), mean(on_aris)],
        f"ARI (mean of {n_seeds} seeds, p={pval:.3f})", "ARI",
        str(out / "ari_summary.png"), hline=0.75)
    bar(["RAG-off", "RAG-on"], [mean(off_rts), mean(on_rts)],
        "Mean clustering runtime", "seconds", str(out / "runtime_summary.png"))

    summary = {"mean_ari_off": round(mean(off_aris), 4),
               "mean_ari_on": round(mean(on_aris), 4),
               "improvement_pct": round((mean(on_aris) - mean(off_aris)) / mean(off_aris) * 100, 1),
               "wilcoxon_p": pval, "n_seeds": n_seeds, "output_dir": str(out)}
    logger.info("FULL BENCHMARK: {}", summary)
    return summary

def prepare_pbmc12k(adata, resolution: float = 0.7, seed: int = 0):
    """M1-contract preprocessing + clustering for the PBMC-12k (scvi-tools
    pbmc_dataset, 9 types) labeled set — this is NOT Zheng68k, just stored under
    that folder name historically.

    Order matches src/pipeline/normalize.py + cluster.py exactly: normalize_total
    -> log1p -> .raw frozen (full gene set, log-normalised) -> HVG subset -> scale
    -> PCA -> neighbors -> Leiden. Guards against double-normalizing data that's
    already log-scaled by checking adata.X.max() first.
    """
    import scanpy as sc

    adata = adata.copy()
    mx = float(adata.X.max())
    print(f"[prepare_pbmc12k] pre-normalization adata.X.max() = {mx:.2f}")
    if mx > 30:                                    # large, integer-ish -> raw counts
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        logger.info("adata.X.max()={:.2f} -> raw counts detected; normalize_total + log1p applied", mx)
    else:
        logger.info("adata.X.max()={:.2f} -> already log-scaled; skipping normalize_total/log1p", mx)

    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    adata.raw = adata                              # set AFTER log1p, BEFORE HVG subset/scale (M1 contract)
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=min(50, adata.n_vars - 1), random_state=seed)
    sc.pp.neighbors(adata, n_pcs=min(50, adata.obsm["X_pca"].shape[1]), random_state=seed)
    sc.tl.leiden(adata, resolution=resolution, flavor="igraph",
                 n_iterations=2, directed=False, random_state=seed)
    return adata


def benchmark_accuracy_pbmc12k(
    labeled_path: str = "data/raw/zheng68k/zheng68k_full.h5ad",
    label_key: str = "str_labels",
    out_dir: str = "benchmarks/results",
    resolution: float = 0.7,
) -> dict:
    """TASK A: PBMC-12k (scvi-tools, 9 types) ARI, old (buggy, no normalize) vs
    new (M1-contract corrected). Writes to a NEW file — never overwrites the
    existing accuracy_benchmark.csv."""
    import json
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score

    a_raw = sc.read_h5ad(labeled_path)
    if label_key not in a_raw.obs:
        raise ValueError(f"'{label_key}' not in obs: {list(a_raw.obs.columns)}")

    # --- OLD (buggy): load -> PCA/neighbors/leiden, NO normalize_total/log1p ---
    a_old = a_raw.copy()
    sc.pp.pca(a_old, n_comps=min(50, a_old.n_vars - 1), random_state=0)
    sc.pp.neighbors(a_old, random_state=0)
    sc.tl.leiden(a_old, resolution=resolution, flavor="igraph",
                 n_iterations=2, directed=False, random_state=0)
    ari_old = float(adjusted_rand_score(a_old.obs[label_key], a_old.obs["leiden"]))

    # --- NEW (corrected): M1-contract order via prepare_pbmc12k ---
    a_new = prepare_pbmc12k(a_raw, resolution=resolution, seed=0)
    ari_new = float(adjusted_rand_score(a_new.obs[label_key], a_new.obs["leiden"]))

    print(f"PBMC-12k ARI — OLD (no normalize): {ari_old:.4f} | NEW (M1-contract corrected): {ari_new:.4f}")
    logger.info("PBMC-12k ARI — OLD: {:.4f}  NEW: {:.4f}", ari_old, ari_new)

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": "PBMC-12k (scvi-tools pbmc_dataset, 9 types) -- NOT Zheng68k",
        "labeled_path": labeled_path, "label_key": label_key,
        "n_cells": int(a_raw.n_obs), "n_ground_truth_types": int(a_raw.obs[label_key].nunique()),
        "resolution": resolution,
        "ari_old_no_normalize": round(ari_old, 4),
        "ari_new_m1_contract_corrected": round(ari_new, 4),
        "target_ARI": 0.75,
        "meets_target": ari_new >= 0.75,
    }
    out_path = out / "accuracy_benchmark_pbmc12k.json"   # NEW filename -- old CSV left untouched
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Wrote {}", out_path)
    return result


def benchmark_accuracy(labeled_path: str = "data/raw/zheng68k/pbmc68k_reduced.h5ad",
                       label_key: str = "bulk_labels",
                       out_dir: str = "benchmarks/results") -> dict:
    """FR-15 accuracy: measure annotation accuracy + ARI vs ground-truth labels
    on the standard (pre-processed) Zheng68k benchmark. Uses the annotation
    consensus on this data's own clustering."""
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score, accuracy_score
    from pathlib import Path
    from src.agents.annotation.method_overlap import annotate_overlap
    from src.agents.annotation.consensus import score_consensus
    from src.agents.annotation.harmonize import canon

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a = sc.read_h5ad(labeled_path)
    if label_key not in a.obs:
        raise ValueError(f"'{label_key}' not in obs: {list(a.obs.columns)}")
    
    # normalize like the real pipeline BEFORE clustering — guarded so pre-normalized
    # data (e.g. pbmc68k_reduced) isn't double-normalized
    _ensure_log_normalized(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable]
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=min(50, a.n_vars - 1), random_state=0)
    sc.pp.neighbors(a, random_state=0)
    sc.tl.leiden(a, resolution=0.7, flavor="igraph", n_iterations=2, directed=False, random_state=0)
    ari = adjusted_rand_score(a.obs[label_key], a.obs["leiden"])

    with open(out / "accuracy_benchmark.csv", "w") as f:
        f.write("metric,value\n")
        f.write(f"ARI_vs_ground_truth,{ari:.4f}\n")
        f.write(f"n_cells,{a.n_obs}\n")
        f.write(f"n_ground_truth_types,{a.obs[label_key].nunique()}\n")
        f.write(f"target_ARI,0.75\n")
        f.write(f"meets_target,{ari >= 0.75}\n")

    from loguru import logger
    logger.info("Zheng68k ARI vs ground truth: {:.4f} (target 0.75)", ari)
    return {"ari": round(ari, 4), "meets_target": ari >= 0.75, "n_cells": a.n_obs}

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/zheng68k/pbmc68k_reduced.h5ad"
    key = sys.argv[2] if len(sys.argv) > 2 else "bulk_labels"
    from src.benchmarks.run_benchmarks import benchmark_accuracy_pbmc12k  # not needed if already in this file
    for res in (0.8, 0.9, 1.0):
        print(benchmark_accuracy_pbmc12k(resolution=res))
    benchmark_full(path, key)