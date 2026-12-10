# src/observability/tracing.py — optional Arize Phoenix tracing (OpenTelemetry / OpenInference)
r"""Turn on with TRACING=1 (or settings.tracing = True) and a running Phoenix server:

    venv-phoenix\Scripts\phoenix serve          # UI at http://localhost:6006

What is traced:
  - every LLM call (extractor, router, paper reader) via the OpenAI client -> Ollama (auto)
  - KB-1 retrieval: query, top documents with ids and scores (RETRIEVER spans)
  - verifier: one span per claim with its evidence outcome and reasons (EVALUATOR spans)
  - router: the use/skip decision with its reason (CHAIN span)
When tracing is off every helper is a no-op, so tests and benchmarks are unaffected.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

_TRACER = None


def enabled() -> bool:
    from src.config.settings import settings
    return bool(getattr(settings, "tracing", False)) or os.environ.get("TRACING") == "1"


def init_tracing(project: str = "scrna-rag") -> bool:
    """Register the Phoenix exporter and auto-instrument the OpenAI client. Safe to call twice."""
    global _TRACER
    if _TRACER is not None or not enabled():
        return _TRACER is not None
    try:
        from phoenix.otel import register
        from src.config.settings import settings
        provider = register(project_name=project, endpoint=f"{settings.phoenix_endpoint}/v1/traces",
                            auto_instrument=True, batch=True, verbose=False)
        _TRACER = provider.get_tracer("scrna-rag")
        return True
    except Exception:  # tracing must never break the pipeline
        _TRACER = None
        return False


@contextmanager
def span(name: str, kind: str = "CHAIN", **attrs: Any) -> Iterator[Any]:
    if _TRACER is None:
        yield None
        return
    with _TRACER.start_as_current_span(name) as s:
        s.set_attribute("openinference.span.kind", kind)
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
        yield s


def record_retrieval(s: Any, query: str, hits: list[dict]) -> None:
    if s is None:
        return
    s.set_attribute("input.value", query)
    for i, h in enumerate(hits):
        p = f"retrieval.documents.{i}.document"
        s.set_attribute(f"{p}.id", str(h.get("pmcid") or h.get("pmid") or i))
        s.set_attribute(f"{p}.score", float(h.get("score") or 0.0))
        s.set_attribute(f"{p}.content", str(h.get("text", ""))[:2000])
        s.set_attribute(f"{p}.metadata", json.dumps({"tissue": h.get("tissue"), "title": h.get("title")}, default=str))


def set_output(s: Any, value: Any) -> None:
    if s is not None:
        s.set_attribute("output.value", value if isinstance(value, str) else json.dumps(value, default=str))
