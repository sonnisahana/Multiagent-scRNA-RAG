# scripts/eval_closed_loop.py — evaluate the closed-loop agent (exploratory, PROTOCOL.md section 10)
"""python -m scripts.eval_closed_loop dev [dataset ...]      development datasets (existing runs)
   python -m scripts.eval_closed_loop heldout                 fresh held-out TS datasets (full grid computed)

For each dataset: CL-LLM and CL-rule start at C2's resolution; the chosen resolution is scored with
the mean ARI over the 30 Leiden seeds of the frozen grid (development: the run's grid.csv;
held-out: computed here with the same runner code). Labels are used only for scoring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks import journal_run as jr
from src.benchmarks.closed_loop_agent import run_agent
from src.benchmarks.o1_annotation import lognorm
from src.schemas.config import PipelineConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks/closed_loop"
DEV = ["zheng68k", "pbmc12k", "baron", "muraro", "paul15", "ts_lung", "ts_bone_marrow", "he_blood", "lawlor", "segerstolpe"]
HELDOUT = {
    "ts_kidney": {"manifest_path": "data/raw/tabula_sapiens/ts_kidney_10x.h5ad", "tissue": "kidney"},
    "ts_pancreas": {"manifest_path": "data/raw/tabula_sapiens/ts_pancreas_10x.h5ad", "tissue": "pancreas"},
    "ts_skin": {"manifest_path": "data/raw/tabula_sapiens/ts_skin_10x.h5ad", "tissue": "skin"},
    "ts_prostate": {"manifest_path": "data/raw/tabula_sapiens/ts_prostate_10x.h5ad", "tissue": "prostate"},
}


def facts_for(ds: str) -> dict:
    if ds in HELDOUT:
        return json.loads((ROOT / "benchmarks/closed_loop/dataset_facts_heldout2.v1.json").read_text(encoding="utf-8"))[ds]
    name = "dataset_facts_heldout.v1.json" if ds in jr.HELDOUT else "dataset_facts.v1.json"
    return json.loads((ROOT / "benchmarks/router" / name).read_text(encoding="utf-8"))[ds]


def load_heldout(ds: str):
    import anndata as ad
    a = ad.read_h5ad(ROOT / HELDOUT[ds]["manifest_path"])
    labels = a.obs["cell_type"].astype(str).copy()
    a.obs = a.obs.iloc[:, :0]
    return a, labels, {"apply": True, "mt": True}


def evaluate(ds: str) -> dict:
    if ds in HELDOUT:
        adata, labels, qc = load_heldout(ds)
    else:
        adata, labels, info = jr.load_dataset(ds)
        qc = info["qc"]
    graph, prep = jr.preprocess(adata, qc, PipelineConfig())
    labels = labels.loc[graph.obs_names]
    expr = lognorm(adata[graph.obs_names].copy(), ds)
    if ds in HELDOUT:
        c2 = jr.c2_stability(graph)
        grid = jr.cluster_all(graph, labels, set(jr.GRID))
        run_dir = None
    else:
        root = "heldout_runs" if ds in jr.HELDOUT else "journal_runs"
        run_dir = Path(sorted((ROOT / "benchmarks" / root / ds).glob("*/results.json"))[-1]).parent
        res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        c2 = res["arms"]["C2"]
        grid = pd.read_csv(run_dir / "grid.csv")
    grid["resolution"] = grid["resolution"].round(6)
    stab = {round(float(k), 6): v for k, v in c2["grid_scores"].items()}
    mean = grid.groupby("resolution")["ari"].mean()
    facts = facts_for(ds)
    out = {"dataset": ds, "role": "held-out (fresh)" if ds in HELDOUT else "development", "preprocessing": prep,
           "run": None if run_dir is None else run_dir.relative_to(ROOT).as_posix()}
    arms = {"A0": jr.BASELINE, "C2": float(c2["resolution"]),
            "C1": float(max(jr.GRID, key=lambda r: (round(mean[r], 12), -r)))}
    for mode in ("llm", "rule"):
        r = run_agent(graph, expr, facts, start=float(c2["resolution"]), stability=stab, mode=mode)
        out[f"CL_{mode}"] = r
        arms[f"CL_{mode}"] = r["resolution"]
    out["arms"] = {a: {"resolution": r, "mean_ari": float(mean[round(r, 6)]),
                       "per_seed_ari": grid[np.isclose(grid.resolution, round(r, 6))].sort_values("seed").ari.round(6).tolist()}
                   for a, r in arms.items()}
    if ds in HELDOUT:
        OUT.mkdir(parents=True, exist_ok=True)
        grid.to_csv(OUT / f"{ds}_grid.csv", index=False)
    return out


def main() -> None:
    which, names = sys.argv[1], sys.argv[2:]
    datasets = names or (DEV if which == "dev" else list(HELDOUT))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{which}_results.v1.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for ds in datasets:
        r = evaluate(ds)
        results[ds] = r
        path.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        a = r["arms"]
        print(f"{ds:15} " + "  ".join(f"{k} {v['mean_ari']:.3f}({v['resolution']:g})" for k, v in a.items())
              + f" | llm: {r['CL_llm']['stop']} in {len(r['CL_llm']['steps'])} | rule: {r['CL_rule']['stop']} in {len(r['CL_rule']['steps'])}",
              flush=True)


if __name__ == "__main__":
    main()
