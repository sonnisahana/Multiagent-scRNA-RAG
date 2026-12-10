# scripts/eval_retrieval.py — retrieval test (PROTOCOL.md section 6.4)
"""52 resolution queries (benchmarks/retrieval_test/queries.v1.csv) against the old
(data/kb/kb1_index) and cleaned/expanded (data/kb/kb1_index_v2) KB-1 indexes.

A retrieved chunk is correct when its paper is a known source for the query's tissue:
  lenient: any paper with a resolution statement for that tissue in the review sheet
           (benchmarks/evidence_review/resolution_candidates.v1.csv, 105 papers)
  strict : only the human-verified evidence papers (decision = accept, 15 papers)
Modes: raw FAISS similarity, and the pipeline Retriever (tissue re-ranking).
Metrics: recall@1, recall@5 (a correct chunk in the top k), MRR over the top 20."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.knowledge_base.vector_store import VectorStore  # noqa: E402

QUERIES = ROOT / "benchmarks/retrieval_test/queries.v1.csv"
REVIEW = ROOT / "benchmarks/evidence_review/resolution_candidates.v1.csv"
OUT = ROOT / "benchmarks/retrieval_test/results.v1.json"
INDEXES = {"v1_original": "data/kb/kb1_index", "v2_clean": "data/kb/kb1_index_v2"}
DEPTH, OVERFETCH = 20, 4


def paper_id(meta: dict) -> str:
    # v1 stored the numeric PMC id in the 'pmid' field (known defect fixed in v2)
    return meta.get("pmcid") or f"PMC{meta.get('pmid')}"


def rerank(hits: list[dict], tissue: str) -> list[dict]:
    # identical rule to src/rag/retriever.py::Retriever.retrieve
    def rank(h):
        t = h.get("tissue", "general")
        return 0 if t == tissue else 1 if t == "general" else 2
    return sorted(hits, key=lambda h: (rank(h), -h["score"]))


def scores(ranked: list[str], relevant: set[str]) -> dict:
    first = next((i for i, p in enumerate(ranked[:DEPTH], 1) if p in relevant), None)
    return {"r1": int(first == 1), "r5": int(first is not None and first <= 5),
            "rr": 1 / first if first else 0.0, "first_rank": first}


def main() -> None:
    queries = list(csv.DictReader(QUERIES.open(encoding="utf-8-sig")))
    review = list(csv.DictReader(REVIEW.open(encoding="utf-8-sig")))
    relevant = {lvl: {t: {r["pmcid"] for r in review if r["tissue"] == t and (lvl == "lenient" or r["decision"] == "accept")}
                      for t in {q["tissue"] for q in queries}} for lvl in ("lenient", "strict")}
    store = VectorStore()
    per_query, summary = [], {}
    for name, path in INDEXES.items():
        store.load(str(ROOT / path))
        present = {paper_id(m) for m in store.metadata}
        for q in queries:
            raw = store.search(q["query"], k=DEPTH * OVERFETCH)
            for mode, hits in (("faiss", raw[:DEPTH]), ("pipeline_rerank", rerank(raw, q["tissue"])[:DEPTH])):
                ranked = [paper_id(h) for h in hits]
                for lvl in ("lenient", "strict"):
                    s = scores(ranked, relevant[lvl][q["tissue"]])
                    per_query.append({"index": name, "mode": mode, "level": lvl, "query_id": q["query_id"],
                                      "tissue": q["tissue"], **s,
                                      "relevant_papers_in_index": len(relevant[lvl][q["tissue"]] & present)})
    for name in INDEXES:
        for mode in ("faiss", "pipeline_rerank"):
            for lvl in ("lenient", "strict"):
                rows = [r for r in per_query if (r["index"], r["mode"], r["level"]) == (name, mode, lvl)]
                key = f"{name}|{mode}|{lvl}"
                summary[key] = {m: round(sum(r[k] for r in rows) / len(rows), 3)
                                for m, k in (("recall@1", "r1"), ("recall@5", "r5"), ("MRR@20", "rr"))}
                summary[key]["by_tissue_recall@5"] = {
                    t: round(sum(r["r5"] for r in rows if r["tissue"] == t) / sum(r["tissue"] == t for r in rows), 3)
                    for t in sorted({r["tissue"] for r in rows})}
                summary[key]["relevant_papers_in_index"] = {
                    t: next(r["relevant_papers_in_index"] for r in rows if r["tissue"] == t)
                    for t in sorted({r["tissue"] for r in rows})}
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
        "review_sheet_sha256": hashlib.sha256(REVIEW.read_bytes()).hexdigest(),
        "n_queries": len(queries), "depth": DEPTH, "summary": summary, "per_query": per_query,
    }, indent=1), encoding="utf-8")
    print(f"{'index|mode|level':42} R@1   R@5   MRR")
    for k, v in summary.items():
        print(f"{k:42} {v['recall@1']:.3f} {v['recall@5']:.3f} {v['MRR@20']:.3f}  R@5 by tissue {v['by_tissue_recall@5']}")
    print("relevant papers present:", {k: v["relevant_papers_in_index"] for k, v in summary.items() if k.endswith("faiss|lenient") or k.endswith("faiss|strict")})


if __name__ == "__main__":
    main()
