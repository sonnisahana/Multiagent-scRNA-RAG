# src/rag/paper_check.py — "Check a paper": would the pipeline trust this paper's clustering setting?
"""Given a methods-paper PDF and the user's dataset context, report:
  1. identity      DOI / PMCID found in the PDF, matched to the KB-1 corpus and PubMed snapshot
  2. statements    every sentence that mentions a clustering resolution, with the value read by
                   the frozen extractor (gemma3:27b, regex fallback logged)
  3. verification  whether the paper is in the human-reviewed evidence manifest and whether the
                   production EvidenceValidator accepts the extracted value for the dataset tissue
  4. applicability species and sample state of the paper (gemma3:27b reading the PDF text) compared
                   with the dataset context; mismatches are the same reasons the router uses
Nothing here changes the pipeline's configuration; it only explains what the pipeline would do.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from src.config.settings import settings
from src.rag.evidence import EvidenceValidator, expected_method_for_parameter, normalize_tissue
from src.rag.resolution_extractor import ResolutionExtractor, _SPLIT, _MENTIONS

ROOT = Path(__file__).resolve().parents[2]
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
PMC_RE = re.compile(r"\bPMC\d{5,9}\b")

STUDY_PROMPT = """Read the beginning of a single-cell RNA-seq paper and answer about the samples analysed.

TEXT
{text}

Return ONLY a JSON object:
{{"species": "human" | "mouse" | "other" | "unclear",
  "tissue_state": "healthy" | "disease" | "tumour" | "mixed" | "unclear",
  "tissue": "<main tissue>", "reason": "<one sentence>"}}
"""


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _identity(text: str) -> dict[str, Any]:
    doi = next((d.rstrip(".,;)") for d in DOI_RE.findall(text)), None)
    pmcid = next(iter(PMC_RE.findall(text)), None)
    corpus = ROOT / "data/kb/corpus_clean.v2.jsonl"
    match = None
    for line in corpus.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if (pmcid and p.get("pmcid") == pmcid) or (doi and str(p.get("doi") or "").lower() == doi.lower()):
            match = {k: p.get(k) for k in ("pmid", "pmcid", "doi", "title", "year", "journal", "tissue")}
            break
    return {"doi_in_pdf": doi, "pmcid_in_pdf": pmcid, "corpus_match": match}


def _statements(text: str, max_sentences: int = 12) -> list[dict[str, Any]]:
    flat = " ".join(text.split())
    sentences = [s for s in _SPLIT.split(flat) if _MENTIONS.search(s) and re.search(r"\d", s)]
    ex = ResolutionExtractor()
    out = []
    for s in sentences[:max_sentences]:
        value, used, failure = ex.from_sentence(s)
        valid = value is not None and 0 < value <= 3          # same validity range as arm A1
        out.append({"sentence": s[:500], "value": value if valid else None, "raw_value": value,
                    "flag": None if value is None or valid else "outside the valid range (0, 3]",
                    "extractor": used, "failure": failure})
    return out


def _study(text: str) -> dict[str, Any]:
    from openai import OpenAI
    try:
        client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
        resp = client.chat.completions.create(
            model=settings.router_model, temperature=0,
            messages=[{"role": "user", "content": STUDY_PROMPT.format(text=" ".join(text.split())[:6000])}])
        raw = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as exc:  # model unavailable: say so rather than guess
        return {"species": "unclear", "tissue_state": "unclear", "tissue": None,
                "reason": f"study reader unavailable ({type(exc).__name__})"}


def _verify(identity: dict, statements: list[dict], dataset: dict) -> dict[str, Any]:
    validator = EvidenceValidator()
    m = identity["corpus_match"] or {}
    pmcid = m.get("pmcid") or identity["pmcid_in_pdf"]
    record = next((r for r in validator.records if pmcid and r["pmcid"] == pmcid), None)
    if record is None:
        return {"in_verified_evidence": False, "outcome": "missing_evidence",
                "explanation": "This paper is not among the human-reviewed evidence records, so the verified "
                               "arm (A2) would not use it. The direct arm (A1) could still pick its value up."}
    from src.schemas.state import Claim
    value = next((s["value"] for s in statements if s["value"] is not None), record["value"])
    claim = Claim("resolution", value, pmid=record["pmid"], pmcid=record["pmcid"], tissue=record["tissue"],
                  evidence_id=record["evidence_id"], claim_scope="reported_use")
    tissue = dataset.get("tissue") or record["tissue"]
    if normalize_tissue(tissue) != normalize_tissue(record["tissue"]):
        return {"in_verified_evidence": True, "record_value": record["value"], "outcome": "tissue_mismatch",
                "explanation": f"Verified for {record['tissue']}, but your dataset is {tissue}."}
    verdict = validator.validate(claim, tissue=tissue, expected_method=expected_method_for_parameter("resolution"),
                                 preprocessing_context={"n_pcs": 50})
    return {"in_verified_evidence": True, "record_value": record["value"], "claimed_value": value,
            "outcome": verdict.outcome, "reasons": list(verdict.reasons),
            "explanation": ("Accepted: the passage, PubMed identity and context all check out. On its own it is "
                            "one of the papers counted toward the 3-paper consensus." if verdict.verified
                            else "Rejected by the evidence validator.")}


def _applicability(study: dict, dataset: dict) -> list[str]:
    issues = []
    sp, ds_sp = study.get("species"), (dataset.get("species") or "").lower()
    if sp in ("human", "mouse") and ds_sp in ("human", "mouse") and sp != ds_sp:
        issues.append(f"species differs: paper {sp}, dataset {ds_sp}")
    state = study.get("tissue_state")
    sample = (dataset.get("sample") or "").lower()
    healthy_ds = any(w in sample for w in ("healthy", "donor", "normal")) and not any(w in sample for w in ("tumour", "tumor", "cancer"))
    if healthy_ds and state in ("tumour", "disease"):
        issues.append(f"tissue state differs: paper studies {state} samples, dataset is healthy")
    return issues


def check_paper(data: bytes, dataset: dict[str, Any]) -> dict[str, Any]:
    text = pdf_text(data)
    if len(text.strip()) < 200:
        return {"error": "No readable text in this PDF (scanned image?)."}
    identity = _identity(text)
    statements = _statements(text)
    study = _study(text)
    verification = _verify(identity, statements, dataset)
    issues = _applicability(study, dataset)
    values = [s["value"] for s in statements if s["value"] is not None]
    if not statements:
        summary = "No clustering-resolution statement found."
    elif not values:
        summary = "Resolution mentioned, but no single value used (e.g. only a range explored)."
    else:
        summary = f"Reports resolution {values[0]:g}."
    would_use = bool(values) and verification.get("outcome") in ("verified_reported_use", "verified_support") and not issues
    return {"identity": identity, "statements": statements, "study": study, "verification": verification,
            "applicability_issues": issues, "summary": summary, "pipeline_would_use": would_use,
            "n_characters": len(text)}
