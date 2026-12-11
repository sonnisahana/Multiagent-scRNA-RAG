# src/benchmarks/exploratory_arms.py — post-hoc exploratory arms (PROTOCOL.md section 10)
"""Three arms designed AFTER the frozen run's first results; reported separately as exploratory
and tested on held-out datasets that played no part in their design.

  L1  LLM only   gemma3:27b, dataset facts only (no retrieval), picks a resolution from the grid
  H0  lit-K      RAG (KB-1 atlas passages) + gemma3:27b list the major cell types expected in the
                 sample; K = their number; choose the grid resolution whose median cluster count
                 (over the 30 Leiden seeds, label-free) is closest to K
  H1  hybrid     as H0, but only among resolutions whose C2 stability is within DELTA of the best
Ties: smaller |N-K|, then higher stability, then smaller resolution. DELTA = 0.05 (fixed);
0.02 and 0.10 reported as sensitivity. All choices are on the frozen grid 0.1-2.0, so every
arm is scored on the same Leiden runs (grid.csv of the dataset's run).
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI

from src.benchmarks.journal_run import GRID, HELDOUT
from src.config.settings import settings

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/kb/exploratory_llm_cache.jsonl"
DELTA, DELTA_SENS = 0.05, (0.02, 0.10)
MODEL = "gemma3:27b"

L1_PROMPT = """You are configuring a single-cell RNA-seq analysis (Scanpy: 2,000 HVGs, 50 PCs, k=15 neighbours, Leiden).
Choose the Leiden resolution for this dataset from this list only:
{grid}

DATASET
{facts}

Return ONLY a JSON object: {{"resolution": <one value from the list>, "reason": "<one sentence>"}}
"""

K_PROMPT = """You help configure a single-cell RNA-seq clustering.
List the major cell types you expect to find as separate populations in this sample, at the
level of broad cell types (not activation states or subtypes). Use the passages from published
single-cell studies of this tissue as evidence, together with the sample description.

DATASET
{facts}

PASSAGES
{passages}

Return ONLY a JSON object: {{"cell_types": ["...", "..."], "reason": "<one sentence>"}}
"""


def _facts_text(facts: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in facts.items() if k in ("tissue", "species", "sample", "platform", "n_cells"))


def _ask(prompt: str) -> dict:
    key = hashlib.sha256(f"{MODEL}|{prompt}".encode("utf-8")).hexdigest()
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["key"] == key:
                return rec["raw"]
    client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    resp = client.chat.completions.create(model=MODEL, temperature=0, messages=[{"role": "user", "content": prompt}])
    text = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
    raw = json.loads(text)
    with CACHE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "model": MODEL, "prompt": prompt, "raw": raw}, ensure_ascii=False) + "\n")
    return raw


def facts_for(dataset_id: str) -> dict:
    name = "dataset_facts_heldout.v1.json" if dataset_id in HELDOUT else "dataset_facts.v1.json"
    return json.loads((ROOT / "benchmarks/router" / name).read_text(encoding="utf-8"))[dataset_id]


def llm_only(facts: dict) -> dict:
    raw = _ask(L1_PROMPT.format(grid=", ".join(f"{g:g}" for g in GRID), facts=_facts_text(facts)))
    r = float(raw["resolution"])
    on_grid = min(GRID, key=lambda g: abs(g - r))
    return {"resolution": on_grid, "llm_answer": r, "reason": raw.get("reason")}


def expected_types(facts: dict) -> dict:
    from src.rag.retriever import Retriever
    tissue = facts["tissue"]
    query = f"cell types identified in healthy {tissue.replace('_', ' ')} single-cell RNA-seq atlas"
    hits = Retriever(settings.kb1_index).retrieve(query, tissue=tissue, k=5)
    passages = "\n\n".join(f"[{i + 1}] ({h.get('pmcid')}) {h['text'][:1200]}" for i, h in enumerate(hits))
    raw = _ask(K_PROMPT.format(facts=_facts_text(facts), passages=passages))
    types = [str(t) for t in raw.get("cell_types", [])]
    return {"K": len(types), "cell_types": types, "reason": raw.get("reason"),
            "passages": [h.get("pmcid") for h in hits]}


def choose(K: int, ncl: dict[float, float], stab: dict[float, float] | None, delta: float | None) -> float:
    cands = list(GRID)
    if stab is not None and delta is not None:
        best = max(stab.values())
        cands = [r for r in GRID if stab[r] >= best - delta]
    return min(cands, key=lambda r: (abs(ncl[r] - K), -(stab[r] if stab else 0), r))


def latest_run(dataset_id: str) -> Path:
    root = ROOT / ("benchmarks/heldout_runs" if dataset_id in HELDOUT else "benchmarks/journal_runs")
    return Path(sorted(glob.glob(str(root / dataset_id / "*" / "results.json")))[-1]).parent


def evaluate(dataset_id: str) -> dict[str, Any]:
    run = latest_run(dataset_id)
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(run / "grid.csv")
    grid["resolution"] = grid["resolution"].round(6)
    ncl = grid.groupby("resolution")["n_clusters"].median().to_dict()
    stab = {round(float(k), 6): v for k, v in res["arms"]["C2"]["grid_scores"].items()}
    facts = facts_for(dataset_id)
    l1 = llm_only(facts)
    k = expected_types(facts)
    arms = {"L1": l1["resolution"], "H0": choose(k["K"], ncl, None, None), "H1": choose(k["K"], ncl, stab, DELTA)}
    for d in DELTA_SENS:
        arms[f"H1_delta{d:g}"] = choose(k["K"], ncl, stab, d)
    for name in ("A0", "A1", "A2", "A3", "C1", "C2", "C3", "C4"):
        arms[name] = float(res["arms"][name]["resolution"])
    scores = {}
    for name, r in arms.items():
        sub = grid[np.isclose(grid.resolution, round(r, 6))].sort_values("seed")
        scores[name] = {"resolution": r, "mean_ari": float(sub.ari.mean()), "per_seed_ari": sub.ari.round(6).tolist(),
                        "mean_n_clusters": float(sub.n_clusters.mean())}
    return {"dataset_id": dataset_id, "role": "held-out" if dataset_id in HELDOUT else "development",
            "run": run.relative_to(ROOT).as_posix(), "K": k, "L1": l1, "arms": scores}
