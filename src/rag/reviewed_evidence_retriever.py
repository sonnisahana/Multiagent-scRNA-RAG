"""Deterministic retrieval over reviewed evidence records only.

This is intentionally separate from the discovery-oriented FAISS corpus.  A
retrieved record is only a candidate: EvidenceValidator remains responsible
for authenticating its trust pin, bibliography, source, passage, and context.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.rag.evidence import EvidenceValidator, normalize_tissue


class ReviewedEvidenceRetriever:
    """Select structured, reviewed evidence candidates without embeddings."""

    def __init__(self, manifest_path: str | Path | None = None) -> None:
        self.validator = EvidenceValidator(manifest_path)

    def retrieve(self, *, parameter: str | None = None,
                 tissue: str = "general") -> list[dict[str, Any]]:
        requested_tissue = normalize_tissue(tissue)
        candidates: list[dict[str, Any]] = []
        for record in self.validator.records:
            if parameter is not None and record["parameter"] != parameter:
                continue
            if record["review_status"] != "reviewed":
                continue
            if record["applicability"] != "exact" or record["contradiction"]:
                continue
            if record["bibliography"].get("status") != "verified":
                continue
            if normalize_tissue(record["tissue"]) not in {requested_tissue, "general"}:
                continue
            candidates.append(self._as_hit(record))
        return sorted(candidates, key=lambda hit: hit["evidence_id"])

    @staticmethod
    def _as_hit(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "evidence_id": record["evidence_id"],
            "document_id": record["document_id"],
            "pmid": record["pmid"],
            "pmcid": record["pmcid"],
            "doi": record["doi"],
            "title": record["title"],
            "year": record["year"],
            "parameter": record["parameter"],
            "value": record["value"],
            "value_range": record["value_range"],
            "tissue": record["tissue"],
            "species": record.get("species"),
            "method": record["method"],
            "claim_scope": record.get("claim_scope"),
            "promotion_eligible": record.get("promotion_eligible", False),
            "supports_recommendation": record.get("supports_recommendation", False),
            "supports_optimality": record.get("supports_optimality", False),
            "source_passage": record["passage"],
            "source_passage_sha256": record["passage_sha256"],
            "source_document_sha256": record["source_document"]["sha256"],
            "applicability": record["applicability"],
            "review_status": record["review_status"],
            "retrieval_source": "reviewed_evidence_manifest",
        }
