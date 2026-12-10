# scripts/phoenix_trace_retrieval.py — send the 52 retrieval-test queries to Phoenix as traces
r"""Run with the Phoenix server up (venv-phoenix\Scripts\phoenix serve):
    set TRACING=1 && python -m scripts.phoenix_trace_retrieval
Each query becomes one RETRIEVER span (pipeline Retriever: kb1_index_v2, tissue re-ranking, k=5)
in the Phoenix project 'scrna-rag-retrieval'. scripts/phoenix_eval_retrieval.py then judges them."""
import csv
import os
import time

os.environ["TRACING"] = "1"
from src.observability.tracing import init_tracing  # noqa: E402

PROJECT = "scrna-rag-retrieval"

if __name__ == "__main__":
    assert init_tracing(PROJECT), "Phoenix tracing could not start (is the server running?)"
    from src.rag.retriever import Retriever
    retr = Retriever()
    queries = list(csv.DictReader(open("benchmarks/retrieval_test/queries.v1.csv", encoding="utf-8-sig")))
    for q in queries:
        retr.retrieve(q["query"], tissue=q["tissue"], k=5)
    from opentelemetry import trace
    trace.get_tracer_provider().force_flush()
    time.sleep(3)
    print(f"traced {len(queries)} queries into project {PROJECT}")
