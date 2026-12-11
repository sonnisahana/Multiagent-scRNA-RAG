# scripts/review_view.py — compact view of candidate papers for the phase 3 first pass
"""python -m scripts.review_view <tissue> <start> <count>

Papers of the v2 sheet in the registered review order: a fixed random order per tissue
(numpy default_rng(0) over sorted PMC ids), skipping papers the gemma3:27b pre-filter rejected
(benchmarks/evidence_review/llm_prefilter.v2.csv). For each paper prints the title, the start of
the abstract, the candidate sentences and the Methods sentences that bear on the review rules
(PCs/dims, species, subsets, algorithm, integration)."""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "benchmarks/evidence_review/resolution_candidates.v2.csv"
PREFILTER = ROOT / "benchmarks/evidence_review/llm_prefilter.v2.csv"
CORPUS = ROOT / "data/kb/corpus_clean.v3.jsonl"
SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
RELEVANT = re.compile(r"principal component|\bPCs?\b|\bdims?\b|dimension|\bmice\b|\bmouse\b|murine|human|patient|donor|"
                      r"subset|sub-?cluster|re-?cluster|harmony|integrat|organoid|xenograft|"
                      r"spatial|Xenium|Visium|cell line|iPSC|PBMC|peripheral blood|bone marrow|islet|tumou?r|biops", re.I)
MAX_LINES, MAX_CHARS = 9, 260


def order(tissue: str) -> list[str]:
    with SHEET.open(encoding="utf-8-sig") as fh:
        papers = sorted({r["pmcid"] for r in csv.DictReader(fh) if r["tissue"] == tissue})
    rng = np.random.default_rng(0)
    return [papers[i] for i in rng.permutation(len(papers))]


def prefilter_accepted() -> set[str]:
    with PREFILTER.open(encoding="utf-8-sig") as fh:
        return {r["pmcid"] for r in csv.DictReader(fh) if r["decision"] == "accept"}


def main() -> None:
    tissue, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with SHEET.open(encoding="utf-8-sig") as fh:
        rows = defaultdict(list)
        for r in csv.DictReader(fh):
            rows[r["pmcid"]].append(r)
    keep = prefilter_accepted()
    seq = [p for p in order(tissue) if p in keep]
    need = set(seq[start:start + count])
    corpus = {}
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if p["pmcid"] in need:
            corpus[p["pmcid"]] = p
    print(f"{tissue}: {len(seq)} pre-filtered papers in review order; showing {start}..{start + count - 1}")
    for i, pmcid in enumerate(seq[start:start + count], start):
        p = corpus[pmcid]
        print(f"\n=== #{i} {pmcid} ({p['year']}) {p['title']}")
        print("ABS:", p["abstract"][:220].replace("\n", " "))
        for r in rows[pmcid]:
            print(f"  CAND {r['candidate_id']} [{r['section'][:30]}] {r['passage'][:300]}")
        seen, shown = {r["passage"] for r in rows[pmcid]}, 0
        for sec in p["methods"]:
            for s in SPLIT.split(sec["text"]):
                if shown < MAX_LINES and s not in seen and RELEVANT.search(s) and len(s) < 600:
                    print(f"  · {s[:MAX_CHARS]}")
                    shown += 1


if __name__ == "__main__":
    main()
