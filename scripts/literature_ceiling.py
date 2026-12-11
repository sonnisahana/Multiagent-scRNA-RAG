# scripts/literature_ceiling.py — how good are published resolutions, even with perfect retrieval? (post hoc)
"""For each pre-registered dataset, every resolution stated for its tissue in the evidence review
sheet (all candidate statements, and the accepted ones only) is snapped to the nearest grid value
(0.1-2.0) and scored with the frozen run's mean ARI over 30 seeds. Compared with the oracle (C1).

Answers: if retrieval found every published value, how often would it land near the best one?
    python -m scripts.literature_ceiling [sheet.csv]  ->  benchmarks/journal_runs/literature_ceiling.v1.{json,md}
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHEET = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks/evidence_review/resolution_candidates.v1.csv"
OUT = ROOT / "benchmarks/journal_runs/literature_ceiling.v1.x"   # .x is replaced by .json / .md
TISSUE = {"baron": "pancreas", "muraro": "pancreas", "pbmc12k": "PBMC", "zheng68k": "PBMC",
          "ts_bone_marrow": "bone_marrow", "paul15": "bone_marrow", "ts_lung": "lung"}
NEAR = 0.02


def values(rows: list[dict], tissue: str, accepted_only: bool) -> list[float]:
    out = []
    for r in rows:
        if r["tissue"] != tissue or (accepted_only and r["decision"] != "accept"):
            continue
        if accepted_only:
            out.append(float(r["accepted_value"]))
        else:
            out += [float(v) for v in re.findall(r"\d*\.?\d+", r["values_found"] or "")]
    return out


def main() -> None:
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    result = {"sheet": SHEET.relative_to(ROOT).as_posix(), "sheet_sha256": hashlib.sha256(SHEET.read_bytes()).hexdigest(),
              "near_oracle": NEAR, "datasets": {}}
    md = ["| Dataset | Tissue | Oracle ARI (res) | Statements | Mean ARI of a stated value | Best stated | Share within 0.02 of oracle | Accepted: n, mean ARI, median-value ARI |",
          "|---|---|---|---|---|---|---|---|"]
    for ds, tissue in TISSUE.items():
        run = sorted((ROOT / "benchmarks/journal_runs" / ds).glob("*/grid.csv"))[-1]
        g = pd.read_csv(run)
        mean = g.groupby(g.resolution.round(1)).ari.mean()
        snap = lambda v: min(mean.index, key=lambda r: abs(r - v))  # noqa: E731
        entry = {"run": run.parent.relative_to(ROOT).as_posix(), "tissue": tissue,
                 "oracle": {"resolution": float(mean.idxmax()), "ari": round(float(mean.max()), 4)}}
        for name, acc in (("all_statements", False), ("accepted", True)):
            vals = values(rows, tissue, acc)
            aris = np.array([mean[snap(v)] for v in vals])
            entry[name] = {"n": len(vals), "min_value": min(vals), "max_value": max(vals),
                           "mean_ari": round(float(aris.mean()), 4), "best_ari": round(float(aris.max()), 4),
                           "share_near_oracle": round(float(np.mean(aris >= mean.max() - NEAR)), 3),
                           "median_value": float(np.median(vals)),
                           "median_value_ari": round(float(mean[snap(float(np.median(vals)))]), 4)}
        result["datasets"][ds] = entry
        a, c = entry["all_statements"], entry["accepted"]
        md.append(f"| {ds} | {tissue} | {entry['oracle']['ari']:.3f} ({entry['oracle']['resolution']:g}) | {a['n']} "
                  f"({a['min_value']:g}-{a['max_value']:g}) | {a['mean_ari']:.3f} | {a['best_ari']:.3f} | "
                  f"{a['share_near_oracle']:.2f} | {c['n']}, {c['mean_ari']:.3f}, {c['median_value_ari']:.3f} |")
        print(md[-1])
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    OUT.with_suffix(".md").write_text(
        "# Literature ceiling (post hoc, PROTOCOL.md section 10)\n\nEvery published resolution for the tissue, snapped to "
        "the grid and scored with the frozen run's mean ARI (30 seeds). Values outside 0.1-2.0 snap to the grid ends.\n\n"
        + "\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
