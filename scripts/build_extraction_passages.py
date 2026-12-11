# scripts/build_extraction_passages.py — passages for the extraction test (PROTOCOL.md section 6.4)
"""Writes benchmarks/extraction_test/passages.v1.csv:
  - every Methods sentence in the evidence review sheet (states a clustering resolution), and
  - 50 negative/distractor sentences drawn with a fixed seed from scRNA-seq Methods in the corpus:
      20 'resolution' used in another sense (imaging, spatial, inflammation...),
      15 clustering sentences without a resolution value,
      15 sentences with other analysis numbers (PCs, neighbours, genes) but no resolution.
Gold labels are written separately (gold_labels.v1.csv) by reading each passage."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path

REVIEW = Path("benchmarks/evidence_review/resolution_candidates.v1.csv")
CORPUS = Path("data/kb/corpus_clean.v2.jsonl")
OUT = Path("benchmarks/extraction_test/passages.v1.csv")
SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
SEED = 20261210


def main() -> None:
    rows = list(csv.DictReader(REVIEW.open(encoding="utf-8-sig")))
    used = {r["passage"] for r in rows}
    out = [{"passage_id": r["candidate_id"], "kind": "resolution_candidate", "pmcid": r["pmcid"],
            "tissue": r["tissue"], "passage": r["passage"]} for r in rows]

    pools = {"other_sense": [], "cluster_no_value": [], "other_numbers": []}
    for p in map(json.loads, CORPUS.read_text(encoding="utf-8").splitlines()):
        if not p["is_scrnaseq"]:
            continue
        for sec in p["methods"]:
            for s in SPLIT.split(sec["text"]):
                if s in used or not 60 <= len(s) <= 400:
                    continue
                item = {"pmcid": p["pmcid"], "tissue": p["tissue"], "passage": s}
                has_res = re.search(r"resolution", s, re.I)
                clus = re.search(r"cluster|leiden|louvain|FindClusters", s, re.I)
                if has_res and not clus:
                    pools["other_sense"].append(item)
                elif clus and not has_res and not re.search(r"\d", s):
                    pools["cluster_no_value"].append(item)
                elif not has_res and re.search(r"\b\d{1,4}\s+(principal components|PCs|neighbou?rs|highly variable genes|dimensions)", s, re.I):
                    pools["other_numbers"].append(item)
    rng = random.Random(SEED)
    for kind, n in (("other_sense", 20), ("cluster_no_value", 15), ("other_numbers", 15)):
        pool = sorted(pools[kind], key=lambda x: (x["pmcid"], x["passage"]))
        for item in rng.sample(pool, n):
            pid = "n" + hashlib.sha256(f"{item['pmcid']}|{item['passage']}".encode()).hexdigest()[:10]
            out.append({"passage_id": pid, "kind": kind, **item})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(out)} passages -> {OUT}  (pools: { {k: len(v) for k, v in pools.items()} })")


if __name__ == "__main__":
    main()
