# scripts/expand_pmc_corpus.py — targeted PMC download of single-cell papers per benchmark tissue
"""Searches PubMed Central (open-access subset) for single-cell RNA-seq papers whose
Methods describe graph clustering with a resolution, one query per benchmark tissue.
Full-text XML is saved under data/raw/pmc_expansion/ (git-ignored) and parsed with the
same functions as scripts/clean_pmc_corpus.py. The cleaned original corpus (v1) and
the new papers are merged into data/kb/corpus_clean.v2.jsonl.

Source papers of the benchmark datasets are excluded so retrieval can never return
a dataset's own publication.

To add a tissue later (e.g. the chosen Tabula Sapiens tissue), add one entry to
TISSUE_TERMS and rerun; already-downloaded batches are reused.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from Bio import Entrez
from lxml import etree

from scripts.clean_pmc_corpus import (SCRNA, STATES_RESOLUTION, _id, _methods_sections,
                                      _primary_tissue, _text, _tissues, _year)

Entrez.email = "scrnacapstone@gmail.com"

V1 = Path("data/kb/corpus_clean.v1.jsonl")
OUT = Path("data/kb/corpus_clean.v2.jsonl")
REPORT = Path("data/kb/corpus_clean.v2.report.json")
RAW_DIR = Path("data/raw/pmc_expansion")
RETMAX = 200
BATCH = 20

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

# Publications that produced the benchmark datasets (journal-paper evaluation leakage guard)
EXCLUDED_DOIS = {
    "10.1038/ncomms14049": "Zheng et al. 2017 (Zheng68k)",
    "10.1016/j.cels.2016.08.011": "Baron et al. 2016 (Baron pancreas)",
    "10.1016/j.cels.2016.09.002": "Muraro et al. 2016 (Muraro pancreas)",
    "10.1016/j.cell.2015.11.013": "Paul et al. 2015 (Paul15)",
    "10.1016/j.cmet.2016.08.020": "Segerstolpe et al. 2016 (pancreas reference)",
    "10.1126/science.abl4896": "Tabula Sapiens Consortium 2022",
    "10.1038/s41592-018-0229-2": "Lopez et al. 2018 (PBMC-12k via scvi-tools)",
    "10.1038/s41591-020-0901-9": "Liao et al. 2020 (COVID-19 BALF)",
}


def _search(tissue: str) -> list[str]:
    term = f"{BASE} AND {TISSUE_TERMS[tissue]}"
    handle = Entrez.esearch(db="pmc", term=term, retmax=RETMAX)
    result = Entrez.read(handle)
    handle.close()
    print(f"{tissue}: {result['Count']} matches, taking {len(result['IdList'])}")
    return list(result["IdList"])


def _fetch(ids: list[str]) -> list[Path]:
    """Download full-text XML in batches; reuse batches already on disk."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for start in range(0, len(ids), BATCH):
        batch = sorted(ids[start:start + BATCH])
        key = hashlib.sha256(",".join(batch).encode()).hexdigest()[:16]
        path = RAW_DIR / f"batch_{key}.xml"
        if not path.exists():
            for attempt in range(3):
                try:
                    handle = Entrez.efetch(db="pmc", id=",".join(batch), retmode="xml")
                    path.write_bytes(handle.read())
                    handle.close()
                    break
                except Exception as e:          # NCBI throttling / transient errors
                    print(f"  retry {attempt + 1} for {path.name}: {e}")
                    time.sleep(3)
            time.sleep(0.5)
        if path.exists():
            paths.append(path)
    return paths


def _parse(path: Path, query_tissue: str) -> list[dict]:
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
    root = etree.parse(str(path), parser).getroot()
    out = []
    for art in root.iter("article"):
        abstract = " ".join(_text(a) for a in art.findall(".//article-meta/abstract"))
        out.append({
            "pmcid": _id(art, "pmcid"),
            "pmid": _id(art, "pmid") or "",
            "doi": (_id(art, "doi") or "").lower() or None,
            "title": _text(art.find(".//article-meta/title-group/article-title")),
            "year": _year(art),
            "journal": art.findtext(".//journal-meta//journal-title"),
            "query_tissues": [query_tissue],
            "abstract": abstract,
            "methods": _methods_sections(art.find("body")),
            "source_batch": f"v2_expansion_{query_tissue}",
        })
    return out


def expand() -> None:
    papers: dict[str, dict] = {}
    for line in V1.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            p.setdefault("source_batch", "v1_original")
            papers[p["pmcid"]] = p

    new_counts, skipped = Counter(), Counter()
    for tissue in TISSUE_TERMS:
        ids = _search(tissue)
        for path in _fetch(ids):
            for p in _parse(path, tissue):
                if not p["pmcid"]:
                    skipped["no_pmcid"] += 1
                    continue
                if p["doi"] in EXCLUDED_DOIS:
                    skipped[f"excluded_benchmark_source:{EXCLUDED_DOIS[p['doi']]}"] += 1
                    continue
                if p["pmcid"] in papers:
                    if tissue not in papers[p["pmcid"]]["query_tissues"]:
                        papers[p["pmcid"]]["query_tissues"].append(tissue)
                    skipped["already_in_corpus"] += 1
                    continue
                papers[p["pmcid"]] = p
                new_counts[tissue] += 1

    for pmcid in [k for k, p in papers.items() if (p.get("doi") or "").lower() in EXCLUDED_DOIS]:
        skipped["excluded_from_v1"] += 1
        del papers[pmcid]

    with OUT.open("w", encoding="utf-8") as f:
        for p in papers.values():
            content = _tissues(f"{p['title']} {p['abstract']}")
            methods_text = " ".join(s["text"] for s in p["methods"])
            p["content_tissues"] = content
            p["tissue"] = _primary_tissue(p["query_tissues"], content)
            p["is_scrnaseq"] = bool(SCRNA.search(f"{p['abstract']} {methods_text}"))
            p["states_resolution"] = bool(STATES_RESOLUTION.search(methods_text))
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    vals = list(papers.values())
    sc = [p for p in vals if p["is_scrnaseq"]]
    report = {
        "query_base": BASE, "tissue_terms": TISSUE_TERMS, "retmax_per_tissue": RETMAX,
        "excluded_dois": EXCLUDED_DOIS,
        "v1_input_sha256": hashlib.sha256(V1.read_bytes()).hexdigest(),
        "output": str(OUT), "output_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "papers_total": len(vals), "new_papers_by_query": dict(new_counts), "skipped": dict(skipped),
        "with_methods": sum(bool(p["methods"]) for p in vals),
        "scrnaseq_papers": len(sc),
        "scrnaseq_by_tissue": dict(Counter(p["tissue"] for p in sc)),
        "scrnaseq_stating_resolution_by_tissue": dict(
            Counter(p["tissue"] for p in sc if p["states_resolution"])),
        "raw_batches": sorted(p.name for p in RAW_DIR.glob("batch_*.xml")),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"query_base", "raw_batches", "tissue_terms", "excluded_dois"}}, indent=2))


if __name__ == "__main__":
    expand()
