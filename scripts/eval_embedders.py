# scripts/eval_embedders.py — choose the KB-1 embedding model (PROTOCOL.md section 10, phase 3)
"""Builds one index of the frozen v2 corpus per candidate model (data/kb/embedder_eval/, git-ignored)
and scores the frozen 52 retrieval queries exactly as scripts/eval_retrieval.py does.

Selection rule (registered before the run): highest strict recall@5 with the pipeline re-rank;
ties broken by strict MRR@20, then lenient MRR@20. Writes benchmarks/retrieval_test/embedders.v1.json.

    python -m scripts.eval_embedders            build missing indexes, then score
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.build_kb1_index import build
from scripts.eval_retrieval import DEPTH, OVERFETCH, QUERIES, REVIEW, paper_id, rerank, scores
from src.knowledge_base.embedders import CANDIDATES
from src.knowledge_base.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/kb/corpus_clean.v2.jsonl"
EVAL_DIR = ROOT / "data/kb/embedder_eval"
OUT = ROOT / "benchmarks/retrieval_test/embedders.v1.json"


def slug(model: str) -> str:
    return model.replace("/", "__")


def main() -> None:
    queries = list(csv.DictReader(QUERIES.open(encoding="utf-8-sig")))
    review = list(csv.DictReader(REVIEW.open(encoding="utf-8-sig")))
    relevant = {lvl: {t: {r["pmcid"] for r in review if r["tissue"] == t and (lvl == "lenient" or r["decision"] == "accept")}
                      for t in {q["tissue"] for q in queries}} for lvl in ("lenient", "strict")}
    summary, per_query, manifests = {}, [], {}
    for model in CANDIDATES:
        d = EVAL_DIR / slug(model)
        if not (d / "manifest.json").exists():
            print("building", model, flush=True)
            build(CORPUS, d, model)
        manifests[model] = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        store = VectorStore().load(str(d))
        rows = []
        for q in queries:
            raw = store.search(q["query"], k=DEPTH * OVERFETCH)
            for mode, hits in (("faiss", raw[:DEPTH]), ("pipeline_rerank", rerank(raw, q["tissue"])[:DEPTH])):
                ranked = [paper_id(h) for h in hits]
                for lvl in ("lenient", "strict"):
                    rows.append({"model": model, "mode": mode, "level": lvl, "query_id": q["query_id"],
                                 "tissue": q["tissue"], **scores(ranked, relevant[lvl][q["tissue"]])})
        per_query += rows
        for mode in ("faiss", "pipeline_rerank"):
            for lvl in ("lenient", "strict"):
                sel = [r for r in rows if (r["mode"], r["level"]) == (mode, lvl)]
                summary[f"{model}|{mode}|{lvl}"] = {m: round(sum(r[k] for r in sel) / len(sel), 3)
                                                    for m, k in (("recall@1", "r1"), ("recall@5", "r5"), ("MRR@20", "rr"))}
        print(model, {k.split("|", 1)[1]: v for k, v in summary.items() if k.startswith(model + "|")}, flush=True)

    def key(m):
        s, l_ = summary[f"{m}|pipeline_rerank|strict"], summary[f"{m}|pipeline_rerank|lenient"]
        return (s["recall@5"], s["MRR@20"], l_["MRR@20"])
    chosen = max(CANDIDATES, key=key)
    OUT.write_text(json.dumps({
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
        "review_sheet_sha256": hashlib.sha256(REVIEW.read_bytes()).hexdigest(),
        "rule": "max strict recall@5 (pipeline re-rank); ties: strict MRR@20, then lenient MRR@20",
        "chosen": chosen, "summary": summary,
        "index_manifests": {m: {k: v for k, v in man.items() if k != "files_sha256"} for m, man in manifests.items()},
        "per_query": per_query,
    }, indent=1), encoding="utf-8")
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
