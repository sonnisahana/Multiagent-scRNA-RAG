# scripts/phoenix_eval_retrieval.py — Phoenix LLM-judge evaluation of traced retrievals
r"""Run in the Phoenix environment after scripts/phoenix_trace_retrieval.py:
    venv-phoenix\Scripts\python scripts\phoenix_eval_retrieval.py
Judge: llama3.1 via Ollama (tool calling; a different model from the pipeline's gemma3:27b).
For every retrieved document: Phoenix RetrievalRelevanceEvaluator (input = query,
context = that document). Judgements are logged back to Phoenix as document annotations
('relevance'), and summarised in benchmarks/phoenix_eval/retrieval_relevance.v1.json together
with their agreement with the known-source labels of the retrieval test."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from phoenix.client import Client
from phoenix.evals import LLM, evaluate_dataframe
from phoenix.evals.metrics import RetrievalRelevanceEvaluator

PROJECT, JUDGE = "scrna-rag-retrieval", "llama3.1"
OLLAMA = {"base_url": "http://localhost:11434/v1", "api_key": "ollama"}
OUT = Path("benchmarks/phoenix_eval/retrieval_relevance.v1.json")


def main() -> None:
    client = Client(base_url="http://localhost:6006")
    spans = client.spans.get_spans_dataframe(project_identifier=PROJECT, limit=5000, timeout=60)
    spans = spans[spans["name"] == "kb1_retrieval"]
    rows = []
    for span_id, s in spans.iterrows():
        tissue = s.get("attributes.tissue")
        docs = s.get("attributes.retrieval.documents")
        if not isinstance(docs, list):
            continue
        for pos, d in enumerate(docs):
            content = d.get("document.content") or (d.get("document") or {}).get("content")
            doc_id = d.get("document.id") or (d.get("document") or {}).get("id")
            if isinstance(content, str) and content.strip():
                rows.append({"span_id": s.get("context.span_id", span_id), "document_position": pos, "tissue": tissue,
                             "doc_id": doc_id, "input": s.get("attributes.input.value"), "context": content})
    df = pd.DataFrame(rows)
    llm = LLM(provider="openai", model=JUDGE, sync_client_kwargs=OLLAMA, async_client_kwargs=OLLAMA)
    res = evaluate_dataframe(dataframe=df[["input", "context"]], evaluators=[RetrievalRelevanceEvaluator(llm=llm, temperature=0)],
                             hide_tqdm_bar=True)
    score_col = [c for c in res.columns if c.endswith("_score")][0]
    parsed = res[score_col].apply(lambda v: v if isinstance(v, dict) else json.loads(v) if isinstance(v, str) else {})
    df["label"] = parsed.apply(lambda d: d.get("label"))
    df["score"] = parsed.apply(lambda d: d.get("score"))
    df["explanation"] = parsed.apply(lambda d: d.get("explanation"))
    client.spans.log_document_annotations_dataframe(
        dataframe=df[["span_id", "document_position", "label", "score", "explanation"]].rename(columns={}),
        annotation_name="relevance", annotator_kind="LLM")
    # agreement with the known-source labels (paper reports a resolution for that tissue)
    review = list(csv.DictReader(open("benchmarks/evidence_review/resolution_candidates.v1.csv", encoding="utf-8-sig")))
    known = defaultdict(set)
    for r in review:
        known[r["tissue"]].add(r["pmcid"])
    df["known_source"] = [d in known[t] for d, t in zip(df["doc_id"], df["tissue"])]
    judged = df.dropna(subset=["score"])
    per_query = judged.groupby("span_id")
    summary = {
        "judge": JUDGE, "evaluator": "phoenix.evals RetrievalRelevanceEvaluator (per document)",
        "queries": int(judged["span_id"].nunique()), "documents_judged": int(len(judged)),
        "precision@5_llm_judge": round(float(judged["score"].mean()), 3),
        "queries_with_a_relevant_doc_in_top5": round(float(per_query["score"].max().mean()), 3),
        "precision@5_by_tissue": {t: round(float(g["score"].mean()), 3) for t, g in judged.groupby("tissue")},
        "agreement_with_known_source_labels": round(float(((judged["score"] >= 0.5) == judged["known_source"]).mean()), 3),
        "judge_relevant_but_not_known_source": int(((judged["score"] >= 0.5) & ~judged["known_source"]).sum()),
        "known_source_but_judged_irrelevant": int(((judged["score"] < 0.5) & judged["known_source"]).sum()),
        "unjudged_documents": int(len(df) - len(judged)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    df.drop(columns=["context"]).to_csv(OUT.with_suffix(".documents.csv"), index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
