# src/benchmarks/closed_loop_agent.py — closed-loop clustering agent (exploratory, PROTOCOL.md section 10)
"""An agent that clusters, inspects the result against expected biology, and revises.

  1. expect    gemma3:27b lists the cell types expected in the sample (from dataset facts only)
               with canonical marker genes; markers absent from the data are dropped
  2. start     at the stability selector's resolution (C2)
  3. diagnose  label-free: score every cluster for every expected type (mean z-score of its
               markers in the cluster vs all cells), then report
                 - mixed clusters   two types score high with a small gap
                 - hidden types     a type never wins a cluster but scores high as runner-up
                 - split types      a type wins several clusters
  4. decide    CL-LLM: gemma3:27b reads the report and history and answers increase / decrease /
               accept. CL-rule: a fixed rule on the same report (isolates the LLM's role)
  5. move      to the next grid resolution (0.1-2.0) whose cluster count differs; stop on accept,
               on revisiting a resolution, or after MAX_STEPS; when stopped without an accept,
               the visited resolution with the best rule score is returned
Ground-truth labels are never used.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from openai import OpenAI

from src.benchmarks.journal_run import GRID
from src.config.settings import settings
from src.pipeline.cluster import run_leiden

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/kb/closed_loop_llm_cache.jsonl"
MODEL = "gemma3:27b"
MAX_STEPS = 6
NL = chr(10)
HIGH = 0.5          # z-score above which a cluster "expresses" a type's markers
GAP = 0.3           # best - runner-up below this (with runner-up high) = mixed cluster
# v2 (after development v1 failed): hill-climb on coherence - SPLIT_PENALTY * split fraction.
# Values fixed before running v2, not tuned: a move must improve the objective by > MIN_GAIN.
SPLIT_PENALTY = 0.5
MIN_GAIN = 0.02

EXPECT_PROMPT = """You are an expert single-cell biologist planning the annotation of a scRNA-seq dataset.
List the cell types you expect to find as distinct populations in this sample, at the level of
detail an expert would annotate in a single-cell atlas of this kind of sample (cell types, not
activation states or cell-cycle phases). For each, give 3-6 canonical marker genes as gene
symbols with the capitalisation used for this species.

DATASET
{facts}

Return ONLY a JSON object:
{{"cell_types": [{{"name": "...", "markers": ["...", "..."]}}]}}
"""

DECIDE_PROMPT = """You are tuning the Leiden resolution of a single-cell RNA-seq clustering.
Goal: every expected cell type that is present in the data forms its own cluster(s); no cluster
mixes two distinct cell types; and a cell type is not split into many clusters unless the
pieces are plausibly genuine subtypes.

DATASET
{facts}

EXPECTED CELL TYPES (markers found in the data)
{types}

CURRENT CLUSTERING: resolution {res}, {n} clusters, stability {stab}
{report}

HISTORY
{history}

Decide the next step. "increase" gives more, smaller clusters; "decrease" gives fewer, larger
clusters; "accept" keeps this clustering.
Return ONLY a JSON object: {{"action": "increase" | "decrease" | "accept", "reason": "<one sentence>"}}
"""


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
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "model": MODEL, "raw": raw}, ensure_ascii=False) + "\n")
    return raw


def facts_text(facts: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in facts.items() if k in ("tissue", "species", "sample", "platform", "n_cells"))


# ------------------------------------------------------------------ expected types
def expected_types(facts: dict, genes: pd.Index) -> list[dict]:
    raw = _ask(EXPECT_PROMPT.format(facts=facts_text(facts)))
    upper = {g.upper(): g for g in map(str, genes)}
    out = []
    for t in raw.get("cell_types", []):
        markers = [upper[m.upper()] for m in t.get("markers", []) if isinstance(m, str) and m.upper() in upper]
        markers = list(dict.fromkeys(markers))
        if len(markers) >= 2:                       # need at least two measured markers
            out.append({"name": str(t["name"]), "markers": markers})
    return out


# ------------------------------------------------------------------ diagnostics
@dataclass
class Diagnosis:
    resolution: float
    n_clusters: int
    stability: float | None
    assignment: dict[str, str | None]
    scores: pd.DataFrame
    mixed: list[tuple[str, str, str]] = field(default_factory=list)     # (cluster, type1, type2)
    hidden: list[str] = field(default_factory=list)
    split: dict[str, int] = field(default_factory=dict)
    found: list[str] = field(default_factory=list)

    @property
    def split_excess(self) -> int:
        return sum(n - 1 for n in self.split.values())

    @property
    def coherence(self) -> float:
        """Share of cells in clusters that cleanly match one expected type (assigned, not mixed)."""
        mixed = {c for c, _, _ in self.mixed}
        total = sum(self.sizes.values()) or 1
        return sum(n for c, n in self.sizes.items() if self.assignment.get(c) and c not in mixed) / total

    @property
    def split_fraction(self) -> float:
        return self.split_excess / max(self.n_clusters, 1)

    def objective(self) -> float:
        return self.coherence - SPLIT_PENALTY * self.split_fraction

    def rule_score(self) -> float:
        return self.objective()

    def report(self) -> str:
        rows = []
        for cid in self.scores.index:
            s = self.scores.loc[cid].sort_values(ascending=False)
            top = ", ".join(f"{t} {v:.2f}" for t, v in s.head(2).items())
            rows.append(f"- cluster {cid}: {self.sizes.get(cid, '?')} cells; best: {top}; assigned {self.assignment[cid] or 'none'}")
        lines = ["Cluster scores (mean marker z-score; >= 0.5 = expresses the markers):", *rows,
                 f"Types found as a cluster's best match: {', '.join(self.found) or 'none'}",
                 f"Hidden types (high only as runner-up, never best): {', '.join(self.hidden) or 'none'}",
                 f"Possibly mixed clusters: {', '.join(f'{c} ({a}+{b})' for c, a, b in self.mixed) or 'none'}",
                 f"Types split over several clusters: {', '.join(f'{t} x{n}' for t, n in self.split.items()) or 'none'}"]
        return "\n".join(lines)

    sizes: dict[str, int] = field(default_factory=dict)


def _zscores(expr: Any, types: list[dict]) -> tuple[np.ndarray, list[str]]:
    genes = sorted({g for t in types for g in t["markers"]})
    X = expr[:, genes].X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, genes


def diagnose(z: np.ndarray, genes: list[str], types: list[dict], labels: np.ndarray,
             resolution: float, stability: float | None) -> Diagnosis:
    gi = {g: i for i, g in enumerate(genes)}
    clusters = sorted(set(labels), key=lambda c: int(c) if str(c).isdigit() else str(c))
    scores = pd.DataFrame(index=clusters, columns=[t["name"] for t in types], dtype=float)
    sizes = {}
    for c in clusters:
        mask = labels == c
        sizes[c] = int(mask.sum())
        zc = z[mask].mean(axis=0)
        for t in types:
            scores.loc[c, t["name"]] = float(np.mean([zc[gi[g]] for g in t["markers"]]))
    assignment, mixed, wins = {}, [], {}
    for c in clusters:
        s = scores.loc[c].sort_values(ascending=False)
        best, b = s.index[0], s.iloc[0]
        second, b2 = (s.index[1], s.iloc[1]) if len(s) > 1 else (None, -np.inf)
        assignment[c] = best if b >= HIGH else None
        if assignment[c]:
            wins[best] = wins.get(best, 0) + 1
        if second is not None and b >= HIGH and b2 >= HIGH and (b - b2) < GAP:
            mixed.append((c, best, second))
    found = list(wins)
    hidden = [t["name"] for t in types if t["name"] not in wins
              and any(scores.loc[c, t["name"]] >= HIGH for c in clusters)]
    split = {t: n for t, n in wins.items() if n > 1}
    return Diagnosis(resolution, len(clusters), stability, assignment, scores, mixed, hidden, split, found, sizes)


def rule_decision(cur: Diagnosis, up: Diagnosis | None, down: Diagnosis | None) -> str:
    """Move to the neighbour that improves the objective by more than MIN_GAIN; else accept."""
    best, action = cur.objective() + MIN_GAIN, "accept"
    for d, a in ((up, "increase"), (down, "decrease")):
        if d is not None and d.objective() > best:
            best, action = d.objective(), a
    return action


def _summary(d: Diagnosis | None) -> str:
    if d is None:
        return "not available (edge of the resolution grid)"
    return (f"resolution {d.resolution:g}: {d.n_clusters} clusters, coherence {d.coherence:.2f} (share of cells in clusters "
            f"that cleanly match one expected type), types split over clusters: {d.split_excess}, mixed clusters: "
            f"{len(d.mixed)}, types found: {len(d.found)}, objective {d.objective():.3f}")


# ------------------------------------------------------------------ the loop
def run_agent(graph: Any, expr: Any, facts: dict, start: float, stability: dict[float, float] | None,
              mode: str = "llm", seed: int = 0) -> dict[str, Any]:
    """mode 'llm' (CL-LLM) or 'rule' (CL-rule). graph: AnnData with the shared neighbour graph;
    expr: log-normalised AnnData (same cells, all genes)."""
    types = expected_types(facts, expr.var_names)
    if not types:
        return {"resolution": start, "steps": [], "types": [], "stop": "no measurable expected types"}
    z, genes = _zscores(expr, types)
    partitions: dict[float, np.ndarray] = {}

    def part(r: float) -> np.ndarray:
        if r not in partitions:
            partitions[r] = run_leiden(graph.copy(), resolution=r, random_state=seed).obs["leiden"].astype(str).to_numpy()
        return partitions[r]

    def step_to(r: float, direction: int) -> float | None:
        i = GRID.index(r)
        n0 = len(set(part(r)))
        j = i + direction
        while 0 <= j < len(GRID):
            if len(set(part(GRID[j]))) != n0:
                return GRID[j]
            j += direction
        return None

    types_txt = NL.join(f"- {t['name']}: {', '.join(t['markers'])}" for t in types)
    diag: dict[float, Diagnosis] = {}

    def D(res: float | None) -> Diagnosis | None:
        if res is None:
            return None
        if res not in diag:
            diag[res] = diagnose(z, genes, types, part(res), res, (stability or {}).get(res))
        return diag[res]

    r, history, steps, stop, seen = start, [], [], "max steps", {start}
    for step in range(1, MAX_STEPS + 1):
        cur, up, down = D(r), D(step_to(r, 1)), D(step_to(r, -1))
        if mode == "llm":
            prompt = DECIDE_PROMPT.format(facts=facts_text(facts), types=types_txt, res=f"{r:g}", n=cur.n_clusters,
                                          stab="n/a" if cur.stability is None else f"{cur.stability:.3f}",
                                          report=cur.report() + NL + NL + "NEIGHBOURING RESOLUTIONS" + NL
                                          + "- higher: " + _summary(up) + NL + "- lower: " + _summary(down)
                                          + NL + "- current: " + _summary(cur),
                                          history=NL.join(history) or "none")
            try:
                ans = _ask(prompt)
                action, reason = str(ans.get("action", "")).lower(), str(ans.get("reason", ""))
            except Exception as exc:  # model failure: fall back to the rule, recorded
                action, reason = rule_decision(cur, up, down), f"rule fallback ({type(exc).__name__})"
            if action not in ("increase", "decrease", "accept"):
                action, reason = rule_decision(cur, up, down), f"rule fallback (invalid action {action!r})"
            if (action == "increase" and up is None) or (action == "decrease" and down is None):
                action, reason = "accept", reason + " [edge of grid]"
        else:
            action, reason = rule_decision(cur, up, down), "rule"
        steps.append({"step": step, "resolution": r, "n_clusters": cur.n_clusters, "coherence": round(cur.coherence, 4),
                      "split_excess": cur.split_excess, "mixed": len(cur.mixed), "found": cur.found,
                      "objective": round(cur.objective(), 4), "action": action, "reason": reason})
        history.append(f"step {step}: resolution {r:g}, objective {cur.objective():.3f} -> {action}")
        if action == "accept":
            stop = "accepted"
            break
        nxt = (up if action == "increase" else down).resolution
        if nxt in seen:
            stop = "revisit"
            r = max((diag[x] for x in seen), key=lambda d: (d.objective(), -abs(d.resolution - start))).resolution
            break
        seen.add(nxt)
        r = nxt
    return {"resolution": r, "start": start, "stop": stop, "steps": steps, "types": types, "mode": mode}
