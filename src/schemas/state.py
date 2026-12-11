# src/schemas/state.py — the shared object passed between all agents (Member 3, Task 1)
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import time

from src.schemas.config import PipelineConfig   # the frozen Member 1 contract


@dataclass
class Claim:
    """A literature-backed parameter recommendation (produced by Member 2's RAG,
    verified by your Verifier in Task 3)."""
    parameter: str
    value: Any
    pmid: str = ""
    tissue: str = "general"   
    verified: bool = False
    confidence: str = "MED"          # HIGH / MED / LOW
    # Optional retrieval/evidence provenance. Defaults preserve the original
    # positional constructor and allow legacy callers to remain unchanged.
    pmcid: str | None = None
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    snippet: str | None = None
    retrieval_score: float | None = None
    evidence_id: str | None = None
    document_id: str | None = None
    source_passage: str | None = None
    source_passage_sha256: str | None = None
    claim_scope: str | None = None
    promotion_eligible: bool = False
    supports_recommendation: bool = False
    supports_optimality: bool = False
    retrieval_source: str | None = None
    extractor: str | None = None
    extractor_fallback_used: bool = False
    evidence_outcome: str | None = None
    evidence_detail: dict[str, Any] = field(default_factory=dict)

    def downgrade(self) -> None:
        order = ["HIGH", "MED", "LOW"]
        i = min(order.index(self.confidence) + 1, len(order) - 1)
        self.confidence = order[i]


@dataclass
class Annotation:
    """A cell-type label for one cluster (produced by your Annotation +
    Consensus tasks)."""
    cluster_id: str
    cell_type: str
    confidence: str                  # HIGH / MED / LOW
    cell_state: str | None = None          # <-- ADD: FR-18 cell-state (HIGH clusters only)
    sources: dict[str, str] = field(default_factory=dict)   # FR-19: {method: citation}
    marker_genes: list[str] = field(default_factory=list)
    method_votes: dict[str, str] = field(default_factory=dict)

    def needs_review(self) -> bool:
        return self.confidence == "LOW"


@dataclass
class PipelineState:
    """The single object every agent reads from and writes to. It flows
    Data -> Parameter -> Verifier -> Analysis -> Annotation -> Report,
    accumulating results at each step."""
    input_path: str
    config: PipelineConfig = field(default_factory=PipelineConfig)
    proposed_config: PipelineConfig | None = None
    trusted_config: PipelineConfig | None = None
    adata: Any = None                        # the AnnData (filled by DataAgent)
    tissue: str = "general"
    disease: str = ""
    # pre-clustering facts for the router (species, sample, platform...); never labels
    dataset_context: dict = field(default_factory=dict)
    use_rag: bool | None = None              # set by RouterAgent; None = router not run
    literature_check: dict | None = None     # set by LiteratureCheckAgent (literature vs chosen value)
    claims: list[Claim] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    log: list[dict] = field(default_factory=list)
    error: Optional[str] = None

    retry_count: dict[str, int] = field(default_factory=dict)   # per-agent retry tally
    max_retries: int = 2

    def __post_init__(self) -> None:
        if self.trusted_config is None:
            self.trusted_config = self.config.model_copy(deep=True)

    def log_event(self, agent: str, action: str, detail: Any = None) -> None:
        self.log.append({"t": round(time.time(), 3), "agent": agent,
                         "action": action, "detail": detail})

    def review_queue(self) -> list[Annotation]:
        return [a for a in self.annotations if a.needs_review()]
    
    def export_audit(self, path: str = "data/processed/audit_trail.json") -> str:
        """FR-26: persist the append-only audit trail to disk as JSON."""
        import json, os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cfg = self.config
        cfg_dict = cfg.model_dump() if hasattr(cfg, "model_dump") else vars(cfg)
        payload = {
            "input": self.input_path,
            "tissue": self.tissue,
            "config": cfg_dict,
            "claims": [{"parameter": c.parameter, "value": c.value, "pmid": c.pmid,
                        "pmcid": c.pmcid, "doi": c.doi, "title": c.title,
                        "retrieval_score": c.retrieval_score, "evidence_id": c.evidence_id,
                        "document_id": c.document_id, "evidence_outcome": c.evidence_outcome,
                        "claim_scope": c.claim_scope,
                        "promotion_eligible": c.promotion_eligible,
                        "supports_recommendation": c.supports_recommendation,
                        "supports_optimality": c.supports_optimality,
                        "retrieval_source": c.retrieval_source,
                        "evidence_detail": c.evidence_detail,
                        "verified": c.verified, "confidence": c.confidence}
                       for c in self.claims],
            "annotations": [{"cluster": a.cluster_id, "cell_type": a.cell_type,
                             "confidence": a.confidence, "cell_state": a.cell_state,
                             "sources": a.sources, "method_votes": a.method_votes}
                            for a in self.annotations],
            "log": self.log,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return path
