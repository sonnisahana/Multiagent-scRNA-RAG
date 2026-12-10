# scripts/clean_pmc_corpus.py — turn the raw-XML KB-1 corpus into clean, sectioned documents
"""Parses each paper's JATS XML (stored verbatim in data/kb/corpus.jsonl) and writes
one clean record per unique paper: real identifiers (PMID, PMCID, DOI), title,
year, journal, abstract and Methods-section text, plus content-derived tissue tags.

The raw corpus is left untouched; output goes to data/kb/corpus_clean.v1.jsonl
with a report (counts + SHA-256) next to it.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from lxml import etree

RAW = Path("data/kb/corpus.jsonl")
OUT = Path("data/kb/corpus_clean.v1.jsonl")
REPORT = Path("data/kb/corpus_clean.v1.report.json")

METHODS_TITLE = re.compile(r"\bmethods?\b|methodolog|experimental procedures", re.I)
# elements whose text is not prose: tables, figures, formulas, supplementary blocks
DROP_TAGS = {"table-wrap", "table", "fig", "disp-formula", "inline-formula",
             "supplementary-material", "graphic", "media", "alternatives"}

SCRNA = re.compile(r"single[- ]cell rna|scrna-?seq|snrna-?seq|single[- ]nucle(?:us|i) rna|"
                   r"10x genomics|chromium|seurat|scanpy", re.I)
STATES_RESOLUTION = re.compile(r"(leiden|louvain|clustering|findclusters)[^.]{0,80}resolution|"
                               r"resolution[^.]{0,40}(leiden|louvain|cluster)", re.I)

TISSUE_PATTERNS = {
    "PBMC": r"\bpbmcs?\b|peripheral blood mononuclear|peripheral blood",
    "lung": r"\blungs?\b|pulmonary|bronchoalveolar|\bairways?\b|alveol",
    "tumor": r"tumou?r|cancer|carcinoma|malignan|neoplas",
    "pancreas": r"pancrea|\bislets?\b",
    "bone_marrow": r"bone marrow|hematopoie|haematopoie|myeloid progenitor",
}


def _text(el) -> str:
    if el is None:
        return ""
    for bad in el.xpath(".//*"):
        if isinstance(bad.tag, str) and bad.tag in DROP_TAGS:
            bad.getparent().remove(bad)
    return re.sub(r"\s+", " ", " ".join(el.itertext())).strip()


def _id(art, kind: str) -> str | None:
    node = art.find(f".//article-meta/article-id[@pub-id-type='{kind}']")
    return node.text.strip() if node is not None and node.text else None


def _year(art) -> int | None:
    for node in art.findall(".//article-meta/pub-date/year"):
        if node.text and node.text.strip().isdigit():
            return int(node.text.strip())
    return None


def _is_methods(sec) -> bool:
    title = (sec.findtext("title") or "")
    return "method" in (sec.get("sec-type") or "") or bool(METHODS_TITLE.search(title))


def _methods_sections(body) -> list[dict]:
    out = []
    if body is None:
        return out
    for sec in body.findall("sec"):
        if not _is_methods(sec):
            continue
        # keep subsection titles so chunks know their context
        for sub in [sec] + sec.findall(".//sec"):
            paras = [_text(p) for p in sub.findall("p")]
            paras = [p for p in paras if p]
            if paras:
                out.append({"section": (sub.findtext("title") or "Methods").strip(),
                            "text": " ".join(paras)})
    return out


def _tissues(text: str) -> dict[str, int]:
    found = {t: len(re.findall(p, text, re.I)) for t, p in TISSUE_PATTERNS.items()}
    return {t: n for t, n in found.items() if n}


def _primary_tissue(query_tissues: list[str], content: dict[str, int]) -> str:
    """Keep the query tissue when the paper's title/abstract supports it;
    'general' query papers stay general; otherwise use the dominant content tissue.
    A paper about none of the listed tissues is 'other', never 'general': the
    retriever ranks 'general' above other tissues and the verifier accepts it."""
    for q in query_tissues:
        if q == "general" or q in content:
            return q
    return max(content, key=content.get) if content else "other"


def clean() -> None:
    raw = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
    papers: dict[str, dict] = {}
    for row in raw:
        root = etree.fromstring(row["text"].encode("utf-8"), parser=parser)
        art = root.find(".//article")
        if art is None:
            continue
        pmcid = _id(art, "pmcid") or f"PMC{row['pmid']}"
        if pmcid in papers:                       # same paper fetched by two queries
            papers[pmcid]["query_tissues"].append(row["tissue"])
            continue
        title = _text(art.find(".//article-meta/title-group/article-title"))
        abstract = " ".join(_text(a) for a in art.findall(".//article-meta/abstract"))
        papers[pmcid] = {
            "pmcid": pmcid,
            "pmid": _id(art, "pmid") or "",
            "doi": _id(art, "doi"),
            "title": title,
            "year": _year(art),
            "journal": art.findtext(".//journal-meta//journal-title"),
            "query_tissues": [row["tissue"]],
            "abstract": abstract,
            "methods": _methods_sections(art.find("body")),
        }

    tissue_changes = Counter()
    with OUT.open("w", encoding="utf-8") as f:
        for p in papers.values():
            content = _tissues(f"{p['title']} {p['abstract']}")
            p["content_tissues"] = content
            p["tissue"] = _primary_tissue(p["query_tissues"], content)
            methods_text = " ".join(s["text"] for s in p["methods"])
            p["is_scrnaseq"] = bool(SCRNA.search(f"{p['abstract']} {methods_text}"))
            p["states_resolution"] = bool(STATES_RESOLUTION.search(methods_text))
            if p["tissue"] != p["query_tissues"][0]:
                tissue_changes[f"{p['query_tissues'][0]}->{p['tissue']}"] += 1
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    vals = list(papers.values())
    report = {
        "source": str(RAW), "source_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "output": str(OUT), "output_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "raw_records": len(raw), "unique_papers": len(vals),
        "with_pmid": sum(bool(p["pmid"]) for p in vals),
        "with_doi": sum(bool(p["doi"]) for p in vals),
        "with_year": sum(p["year"] is not None for p in vals),
        "with_methods": sum(bool(p["methods"]) for p in vals),
        "abstract_only": sum(not p["methods"] and bool(p["abstract"]) for p in vals),
        "primary_tissue_counts": dict(Counter(p["tissue"] for p in vals)),
        "tissue_reassigned_from_query": dict(tissue_changes),
        "methods_words_total": sum(len(s["text"].split()) for p in vals for s in p["methods"]),
        "scrnaseq_papers": sum(p["is_scrnaseq"] for p in vals),
        "scrnaseq_by_tissue": dict(Counter(p["tissue"] for p in vals if p["is_scrnaseq"])),
        "scrnaseq_stating_resolution_by_tissue": dict(
            Counter(p["tissue"] for p in vals if p["is_scrnaseq"] and p["states_resolution"])),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    clean()
