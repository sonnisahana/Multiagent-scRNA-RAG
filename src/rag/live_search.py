# src/rag/live_search.py — live PubMed Central search for published clustering resolutions
"""Searches PubMed Central (open-access subset) during a run, with the same query used to
build KB-1 (scripts/expand_pmc_corpus.py) plus the dataset's tissue, and reads the Methods of
the most recent papers for sentences that state a clustering resolution. Values are read with
the pipeline's ResolutionExtractor (gemma3:27b, regex fallback).

Everything found here is UNVERIFIED: no person has checked it and it is never used to set a
parameter. It only feeds the literature check (src/rag/literature_check.py), which compares the
data-driven choice with what papers report. Results are cached per (query, day) in
data/kb/live_search_cache.jsonl; with no network the check says so and carries on."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from loguru import logger

CACHE = Path("data/kb/live_search_cache.jsonl")
EMAIL = "scrnacapstone@gmail.com"
BASE = ('("single-cell RNA sequencing"[Abstract] OR "single-cell RNA-seq"[Abstract] '
        'OR "scRNA-seq"[Abstract] OR "single-cell transcriptomic"[Abstract]) '
        'AND (Seurat OR Scanpy) AND (Leiden OR Louvain OR FindClusters) AND resolution '
        'AND "open access"[filter]')
TISSUE_TERMS = {
    "PBMC": '(PBMC[Abstract] OR PBMCs[Abstract] OR "peripheral blood mononuclear"[Abstract])',
    "pancreas": '(pancreas[Abstract] OR pancreatic[Abstract] OR islet[Abstract] OR islets[Abstract])',
    "bone_marrow": '("bone marrow"[Abstract] OR hematopoietic[Abstract] OR haematopoietic[Abstract] '
                   'OR hematopoiesis[Abstract])',
    "lung": '(lung[Abstract] OR pulmonary[Abstract] OR bronchoalveolar[Abstract])',
}
SPECIES_TERMS = {"human": "(human[Abstract] OR patients[Abstract] OR donors[Abstract])",
                 "mouse": "(mouse[Abstract] OR mice[Abstract] OR murine[Abstract])"}
SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
STATES = re.compile(r"resolution[^.;]{0,45}?\d+(?:\.\d+)?", re.I)
CLUSTER = re.compile(r"cluster|leiden|louvain|findclusters", re.I)


def query_for(tissue: str, species: str | None) -> str | None:
    if tissue not in TISSUE_TERMS:
        return None
    q = f"{BASE} AND {TISSUE_TERMS[tissue]}"
    if species in SPECIES_TERMS:
        q += f" AND {SPECIES_TERMS[species]}"
    return q


def _cached(key: str) -> dict | None:
    if not CACHE.exists():
        return None
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["key"] == key:
            return row["result"]
    return None


def _store(key: str, result: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "result": result}) + "\n")


def _parse(xml: bytes) -> list[dict[str, Any]]:
    from lxml import etree

    from scripts.clean_pmc_corpus import _id, _methods_sections, _text, _year
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
    root = etree.fromstring(xml, parser)
    out = []
    for art in root.iter("article"):
        out.append({"pmcid": _id(art, "pmcid"), "pmid": _id(art, "pmid") or "", "doi": _id(art, "doi"),
                    "title": _text(art.find(".//article-meta/title-group/article-title")), "year": _year(art),
                    "methods": _methods_sections(art.find("body"))})
    return out


def search(tissue: str, species: str | None = None, n_papers: int = 8, extractor=None) -> dict[str, Any]:
    """Returns {"status": "ok"|"unavailable"|"not_applicable", "query", "papers_read", "findings": [...]}.
    Each finding: pmcid, pmid, title, year, sentence, value, extractor."""
    query = query_for(tissue, species)
    if query is None:
        return {"status": "not_applicable", "query": None, "papers_read": 0, "findings": [],
                "note": f"no live-search terms for tissue '{tissue}'"}
    key = hashlib.sha256(f"{query}|{n_papers}|{date.today().isoformat()}".encode()).hexdigest()
    hit = _cached(key)
    if hit is not None:
        return hit
    try:
        from Bio import Entrez
        Entrez.email = EMAIL
        ids = Entrez.read(Entrez.esearch(db="pmc", term=query, retmax=n_papers, sort="pub_date"))["IdList"]
        papers = _parse(Entrez.efetch(db="pmc", id=",".join(ids), retmode="xml").read()) if ids else []
    except Exception as exc:  # noqa: BLE001 - offline / NCBI error: report, do not fail the run
        logger.warning("live literature search unavailable: {}", exc)
        return {"status": "unavailable", "query": query, "papers_read": 0, "findings": [],
                "note": f"live search failed ({type(exc).__name__}); database evidence only"}
    if extractor is None:
        from src.rag.resolution_extractor import ResolutionExtractor
        extractor = ResolutionExtractor()
    findings = []
    for p in papers:
        for sec in p["methods"]:
            for sentence in SENT.split(sec["text"]):
                if not (STATES.search(sentence) and CLUSTER.search(sentence)):
                    continue
                value, used, _ = extractor.from_sentence(sentence)
                if value is not None:
                    findings.append({"pmcid": p["pmcid"], "pmid": p["pmid"], "title": p["title"], "year": p["year"],
                                     "sentence": sentence[:500], "value": value, "extractor": used})
                    break            # first stated value per Methods section
    result = {"status": "ok", "query": query, "papers_read": len(papers), "findings": findings,
              "searched_on": date.today().isoformat()}
    _store(key, result)
    return result
