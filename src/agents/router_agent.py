# src/agents/router_agent.py — decides whether literature evidence should set parameters (arm A3)
"""RouterAgent: an LLM decides, before any clustering, whether the verified
literature evidence for a tissue is applicable to *this* dataset.

What it sees (all known before clustering; never labels or label counts):
  dataset: tissue, species, sample/condition, platform, number of cells
  evidence: the verified reported-use records for that tissue (value, title, year)
What it can do: answer use_rag yes/no with a one-sentence reason.
  - "no"  -> the dataset keeps the trusted default (A0's resolution).
  - "yes" -> the verified-RAG result is used (A2's resolution). The router cannot
            promote anything the verifier rejected.
If the model is unreachable or answers malformed JSON, the deterministic rule
(use RAG only when >= CONSENSUS_MIN_PAPERS verified papers exist) decides, and
the fallback is logged. Decisions are cached by (model, prompt hash, facts).
PROTOCOL.md section 10 (arm A3).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger
from openai import OpenAI

from src.agents.base import BaseAgent
from src.agents.verifier_agent import CONSENSUS_MIN_PAPERS
from src.config.settings import settings
from src.rag.evidence import normalize_tissue
from src.schemas.state import PipelineState

ROUTER_PROMPT = """You are the routing step of a single-cell RNA-seq analysis pipeline.
Decide whether clustering resolutions reported in published papers should be used
for the dataset below, or whether the pipeline should keep its default resolution.

Use the published evidence only if the papers' samples are comparable to this dataset.
Consider: species; tissue state (healthy, diseased, tumour); whether the sample is
whole tissue or a sorted cell subset; and how much the reported values agree.
The pipeline can only use the evidence when at least {min_papers} papers support it.

DATASET
{dataset}

PUBLISHED EVIDENCE (verified reported uses for this tissue)
{evidence}

Return ONLY a JSON object, no other text:
{{"use_rag": true or false, "reason": "<one sentence>"}}
"""
PROMPT_SHA256 = hashlib.sha256(ROUTER_PROMPT.encode("utf-8")).hexdigest()
# v1 listed "value | title (year)"; v2 adds the evidence species (PROTOCOL.md section 10)
EVIDENCE_FORMAT = 2


@dataclass
class RouterDecision:
    use_rag: bool
    reason: str
    decided_by: str                 # model name, or "rule_fallback"
    facts: dict[str, Any] = field(default_factory=dict)
    failure: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evidence_facts(tissue: str, manifest_path: str | None = None) -> list[dict[str, Any]]:
    """Verified reported-use resolution records for exactly this tissue."""
    from src.rag.reviewed_evidence_retriever import ReviewedEvidenceRetriever
    hits = ReviewedEvidenceRetriever(manifest_path).retrieve(parameter="resolution", tissue=tissue)
    t = normalize_tissue(tissue)
    return [{"value": h["value"], "species": h.get("species"), "title": h["title"],
             "year": h["year"], "pmid": h["pmid"]}
            for h in hits if normalize_tissue(h["tissue"]) == t and h.get("claim_scope") == "reported_use"]


def _format(dataset: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[str, str]:
    ds = "\n".join(f"- {k}: {v}" for k, v in dataset.items())
    if not evidence:
        ev = "- none"
    else:
        ev = "\n".join(f"- resolution {e['value']:g} | species: {e.get('species') or 'not stated'} | "
                       f"{e['title']} ({e['year']})" for e in evidence)
        ev += f"\n- {len(evidence)} papers in total"
    return ds, ev


class RouterAgent(BaseAgent):
    agent_id = "router"
    # Only these dataset fields reach the model; anything else (e.g. labels) is dropped.
    ALLOWED_FACTS = ("tissue", "species", "sample", "platform", "n_cells")

    def __init__(self, model: str | None = None, cache_path: str | Path | None = None,
                 manifest_path: str | None = None) -> None:
        self.model = model or settings.router_model
        self.cache_path = Path(cache_path or settings.router_cache)
        self.manifest_path = manifest_path

    # ---- cache -------------------------------------------------------------
    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}|{PROMPT_SHA256}|{prompt}".encode("utf-8")).hexdigest()

    def _cached(self, key: str) -> dict | None:
        if not self.cache_path.exists():
            return None
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec["key"] == key:
                    return rec["raw"]
        return None

    def _store(self, key: str, prompt: str, raw: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "model": self.model, "prompt_sha256": PROMPT_SHA256,
                                 "prompt": prompt, "raw": raw}, ensure_ascii=False) + "\n")

    def _ask(self, prompt: str) -> dict:
        client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        resp = client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        text = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
        raw = json.loads(text)
        if not isinstance(raw, dict) or not isinstance(raw.get("use_rag"), bool):
            raise ValueError("router output lacks a boolean use_rag")
        return raw

    # ---- decision ----------------------------------------------------------
    def decide(self, dataset: dict[str, Any]) -> RouterDecision:
        facts = {k: dataset[k] for k in self.ALLOWED_FACTS if dataset.get(k) not in (None, "")}
        evidence = evidence_facts(str(facts.get("tissue", "general")), self.manifest_path)
        ds, ev = _format(facts, evidence)
        prompt = ROUTER_PROMPT.format(min_papers=CONSENSUS_MIN_PAPERS, dataset=ds, evidence=ev)
        record = {"dataset": facts, "n_papers": len(evidence), "evidence_format": EVIDENCE_FORMAT,
                  "values": [e["value"] for e in evidence], "prompt_sha256": PROMPT_SHA256}
        key = self._key(prompt)
        try:
            raw = self._cached(key)
            if raw is None:
                raw = self._ask(prompt)
                self._store(key, prompt, raw)
            return RouterDecision(bool(raw["use_rag"]), str(raw.get("reason", "")), self.model, record)
        except Exception as exc:  # unreachable model or malformed output: deterministic rule, logged
            logger.warning("Router {} failed ({}); using the >= {} papers rule", self.model, exc,
                           CONSENSUS_MIN_PAPERS)
            ok = len(evidence) >= CONSENSUS_MIN_PAPERS
            return RouterDecision(ok, f"rule: {len(evidence)} verified papers", "rule_fallback",
                                  record, f"{self.model}:{type(exc).__name__}")

    def run(self, state: PipelineState) -> PipelineState:
        dataset = {"tissue": state.tissue, **(state.dataset_context or {})}
        if state.adata is not None and "n_cells" not in dataset:
            dataset["n_cells"] = int(state.adata.n_obs)
        from src.observability.tracing import set_output, span
        with span("router_decision", "CHAIN", tissue=str(dataset.get("tissue")), model=self.model) as s:
            decision = self.decide(dataset)
            set_output(s, {"use_rag": decision.use_rag, "reason": decision.reason, "decided_by": decision.decided_by})
        state.use_rag = decision.use_rag
        state.log_event(self.agent_id, "routed", decision.to_dict())
        return state

    def validate(self, state: PipelineState) -> bool:
        return state.use_rag is not None
