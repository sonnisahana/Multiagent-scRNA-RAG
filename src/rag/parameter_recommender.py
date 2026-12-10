# src/rag/parameter_recommender.py — prose -> PipelineConfig + citations (Member 2, Task 3)
from __future__ import annotations

import re
import hashlib
from loguru import logger

from src.schemas.config import PipelineConfig     # the frozen Member 1 <-> 2 contract
from src.rag.retriever import Retriever
from src.rag.reviewed_evidence_retriever import ReviewedEvidenceRetriever
from src.rag.resolution_extractor import ResolutionExtractor
from src.config.settings import settings

# --- regex heuristics: find the number tied to each parameter's keyword ---
_MITO = re.compile(r"mitochondrial[^.]*?(\d+(?:\.\d+)?)\s*(?:to\s*(\d+(?:\.\d+)?)\s*)?percent", re.I)
_PCS  = re.compile(r"(\d+)\s*(?:to\s*(\d+)\s*)?principal components", re.I)
_RES  = re.compile(r"resolution[^.]*?(\d\.\d+)", re.I)


def _first_match(pattern: re.Pattern, hits: list[dict], upper: bool = False):
    """Scan hits in order; return (value, source_hit) for the first match.
    upper=True picks the top of a 'X to Y' range (e.g. '10 to 30' -> 30)."""
    for h in hits:
        m = pattern.search(h["text"])
        if m:
            val = m.group(1)
            if upper:
                try:
                    if m.group(2):
                        val = m.group(2)
                except IndexError:
                    pass
            return float(val), h
    return None, None


def _claim(parameter: str, value, hit: dict, extraction=None) -> dict:
    """A citation-backed claim. Member 3's Verifier checks and re-scores these."""
    passage = hit["text"]
    return {
        "parameter": parameter,
        "value": value,
        "pmid": hit["pmid"],
        "title": hit["title"],
        "tissue": hit.get("tissue", "general"),
        "snippet": hit["text"][:160],
        "retrieval_score": hit.get("score"),
        "evidence_id": hit.get("evidence_id"),
        "document_id": hit.get("document_id"),
        "pmcid": hit.get("pmcid"),
        "doi": hit.get("doi"),
        "year": hit.get("year"),
        "source_passage": passage,
        "source_passage_sha256": hashlib.sha256(passage.encode("utf-8")).hexdigest(),
        "claim_scope": "untrusted_discovery",
        "promotion_eligible": False,
        "supports_recommendation": False,
        "supports_optimality": False,
        "retrieval_source": "untrusted_faiss",
        "extractor": extraction.extractor if extraction else "regex",
        "extractor_fallback_used": bool(extraction and extraction.fallback_used),
        "extracted_sentence": extraction.sentence if extraction else None,
        "confidence": "MED",     # default; Verifier upgrades to HIGH or downgrades
    }



def _reviewed_claim(hit: dict) -> dict:
    """Preserve a reviewed record's structured value and exact provenance."""
    return {
        "parameter": hit["parameter"], "value": hit["value"],
        "pmid": hit.get("pmid", ""), "pmcid": hit.get("pmcid"),
        "doi": hit.get("doi"), "title": hit.get("title"),
        "year": hit.get("year"), "tissue": hit.get("tissue", "general"),
        "snippet": hit["source_passage"][:160], "retrieval_score": None,
        "evidence_id": hit["evidence_id"], "document_id": hit["document_id"],
        "source_passage": hit["source_passage"],
        "source_passage_sha256": hit["source_passage_sha256"],
        "claim_scope": hit.get("claim_scope"),
        "promotion_eligible": bool(hit.get("promotion_eligible", False)),
        "supports_recommendation": bool(hit.get("supports_recommendation", False)),
        "supports_optimality": bool(hit.get("supports_optimality", False)),
        "retrieval_source": hit.get("retrieval_source"), "confidence": "MED",
    }


def recommend_parameters(tissue: str = "general", disease: str = "") -> tuple[PipelineConfig, list[dict]]:
    """Retrieve tissue-matched literature and extract QC/PCA/resolution values.
    Returns a filled PipelineConfig (ready for Member 1's run_analysis) and the
    list of citation-backed claims behind it."""
    retr = Retriever(settings.kb1_index)
    query = (f"quality control mitochondrial threshold, number of principal "
             f"components, and Leiden clustering resolution for {tissue} {disease} "
             f"single-cell RNA-seq")
    hits = retr.retrieve(query, tissue=tissue, k=6)

    cfg = PipelineConfig()          # start from defaults; override what we find
    claims: list[dict] = []

    # Reviewed candidates are separate from FAISS and still require full
    # EvidenceValidator authentication before they can be trusted.
    reviewed = ReviewedEvidenceRetriever()
    for parameter in ("mito_pct", "n_pcs", "resolution"):
        for hit in reviewed.retrieve(parameter=parameter, tissue=tissue):
            claims.append(_reviewed_claim(hit))

    mito, h = _first_match(_MITO, hits, upper=True)
    if mito is not None:
        cfg.mito_pct = mito
        claims.append(_claim("mito_pct", mito, h))

    pcs, h = _first_match(_PCS, hits, upper=True)
    if pcs is not None:
        cfg.n_pcs = int(pcs)
        claims.append(_claim("n_pcs", int(pcs), h))

    # Resolution (the only parameter that differs between benchmark arms) is read
    # with the extractor chosen on the extraction test, sentence by sentence.
    extractor = ResolutionExtractor()
    for h in hits:
        ex = extractor.from_text(h["text"])
        if ex.value is not None:
            cfg.resolution = ex.value
            claims.append(_claim("resolution", ex.value, h, ex))
            break

    logger.info("RAG params for tissue='{}': mito_pct={}, n_pcs={}, resolution={} "
                "({} cited claims)", tissue, cfg.mito_pct, cfg.n_pcs, cfg.resolution, len(claims))
    return cfg, claims

def retrieve_alternative(parameter: str, tissue: str, exclude_pmids: set[str]) -> dict | None:
    """FR-08: fetch a DIFFERENT cited value for `parameter`, excluding sources
    already tried. Returns a claim dict or None if KB-1 has no alternative."""
    from src.rag.retriever import Retriever
    retr = Retriever(settings.kb1_index)
    query = f"{parameter} value for {tissue} single-cell RNA-seq analysis"
    hits = retr.retrieve(query, tissue=tissue, k=10)
    # regex map reused from this module
    pat = {"mito_pct": _MITO, "n_pcs": _PCS, "resolution": _RES}.get(parameter)
    if pat is None:
        return None
    extractor = ResolutionExtractor() if parameter == "resolution" else None
    for h in hits:
        if h["pmid"] in exclude_pmids or h.get("pmcid") in exclude_pmids:
            continue                      # skip sources already tried
        if extractor is not None:
            ex = extractor.from_text(h["text"])
            if ex.value is not None:
                return _claim(parameter, ex.value, h, ex)
            continue
        m = pat.search(h["text"])
        if m:
            val = m.group(2) if (m.lastindex and m.lastindex >= 2 and m.group(2)) else m.group(1)
            caster = int if parameter == "n_pcs" else float
            return _claim(parameter, caster(val), h)
    return None
