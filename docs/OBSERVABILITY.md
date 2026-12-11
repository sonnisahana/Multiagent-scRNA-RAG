# Observability and LLM evaluation with Arize Phoenix

Phoenix runs locally; no account is needed and no data leaves the machine.

## Start Phoenix

```
venv-phoenix\Scripts\phoenix serve        # UI: http://localhost:6006
```

Phoenix lives in its own environment (`venv-phoenix`, `pip install arize-phoenix`) because
the full package would upgrade `openai`/`fastapi` in the project environment. The project
only needs `arize-phoenix-otel` and `openinference-instrumentation-openai`.

## Trace the pipeline

Set `TRACING=1` before starting the API (or any script). Traced:

| Span | Kind | What it records |
|---|---|---|
| `kb1_retrieval` | RETRIEVER | query, tissue, top documents (id = PMCID, score, text) |
| `ChatCompletion` | LLM | every gemma3:27b / llama3.1 call through Ollama (prompt, answer, tokens, latency) |
| `verify_claim` | EVALUATOR | parameter, value, PMID, tissue → evidence outcome and reasons |
| `router_decision` | CHAIN | dataset tissue → use/skip RAG, reason, model or rule fallback |

Tracing is off by default, so tests and benchmark runs are unaffected. Cached LLM answers
(extractor, router) do not produce LLM spans because no model call is made.

## Evaluate retrieval with an LLM judge

```
set TRACING=1 && venv\Scripts\python -m scripts.phoenix_trace_retrieval   # 52 queries -> project scrna-rag-retrieval
venv-phoenix\Scripts\python scripts\phoenix_eval_retrieval.py              # judge + log annotations
```

Judge: llama3.1 (supports tool calling; a different model from the pipeline's gemma3:27b),
Phoenix `RetrievalRelevanceEvaluator`, one judgement per retrieved document. Judgements
appear in the Phoenix UI as the `relevance` document annotation.

Result (2026-12-10, `benchmarks/phoenix_eval/retrieval_relevance.v1.json`):

| Measure | Value |
|---|---|
| Precision@5 (LLM judge) | 0.912 |
| Queries with ≥1 relevant document in top 5 | 1.000 |
| Precision@5 by tissue | PBMC 0.969, bone marrow 0.969, lung 0.908, pancreas 0.800 |
| Agreement with known-source labels | 0.496 |

The judge counts any passage about clustering in the tissue as relevant (118 such documents
are not from a paper that reports a resolution for that tissue). LLM-judge relevance is
therefore far more lenient than the known-source ground truth used in the retrieval test,
and should not be reported as retrieval accuracy on its own.
