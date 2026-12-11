# scripts/expand_pmc_corpus_v3.py — phase 3 corpus: more papers for the four benchmark tissues
"""Same PubMed Central query, tissue terms, parsing and exclusions as scripts/expand_pmc_corpus.py
(v2); only the number of papers taken per tissue rises from 200 to RETMAX. Input is the frozen
v2 corpus, which is copied unchanged; new papers are appended.

    python -m scripts.expand_pmc_corpus_v3   ->  data/kb/corpus_clean.v3.jsonl (+ .report.json)
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from Bio import Entrez

from scripts import expand_pmc_corpus as v2
from scripts.clean_pmc_corpus import SCRNA, STATES_RESOLUTION, _primary_tissue, _tissues

V2 = Path("data/kb/corpus_clean.v2.jsonl")
OUT = Path("data/kb/corpus_clean.v3.jsonl")
REPORT = Path("data/kb/corpus_clean.v3.report.json")
RETMAX = 1000
SORT = "relevance"


def _search(tissue: str) -> tuple[list[str], int]:
    term = f"{v2.BASE} AND {v2.TISSUE_TERMS[tissue]}"
    r = Entrez.read(Entrez.esearch(db="pmc", term=term, retmax=RETMAX, sort=SORT))
    print(f"{tissue}: {r['Count']} matches, taking {len(r['IdList'])}", flush=True)
    return list(r["IdList"]), int(r["Count"])


def expand() -> None:
    papers = {p["pmcid"]: p for p in map(json.loads, V2.read_text(encoding="utf-8").splitlines())}
    new_counts, skipped, available = Counter(), Counter(), {}
    for tissue in v2.TISSUE_TERMS:
        ids, available[tissue] = _search(tissue)
        for path in v2._fetch(ids):
            for p in v2._parse(path, tissue):
                if not p["pmcid"]:
                    skipped["no_pmcid"] += 1
                    continue
                if p["doi"] in v2.EXCLUDED_DOIS:
                    skipped[f"excluded_benchmark_source:{v2.EXCLUDED_DOIS[p['doi']]}"] += 1
                    continue
                if p["pmcid"] in papers:
                    skipped["already_in_corpus"] += 1
                    continue
                p["source_batch"] = f"v3_expansion_{tissue}"
                content = _tissues(f"{p['title']} {p['abstract']}")
                methods_text = " ".join(s["text"] for s in p["methods"])
                p["content_tissues"] = content
                p["tissue"] = _primary_tissue(p["query_tissues"], content)
                p["is_scrnaseq"] = bool(SCRNA.search(f"{p['abstract']} {methods_text}"))
                p["states_resolution"] = bool(STATES_RESOLUTION.search(methods_text))
                papers[p["pmcid"]] = p
                new_counts[tissue] += 1
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for p in papers.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    vals = list(papers.values())
    sc = [p for p in vals if p["is_scrnaseq"]]
    report = {
        "query_base": v2.BASE, "tissue_terms": v2.TISSUE_TERMS, "retmax_per_tissue": RETMAX, "sort": SORT,
        "matches_available": available, "excluded_dois": v2.EXCLUDED_DOIS,
        "v2_input_sha256": hashlib.sha256(V2.read_bytes()).hexdigest(),
        "output": OUT.as_posix(), "output_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "papers_total": len(vals), "new_papers_by_query": dict(new_counts), "skipped": dict(skipped),
        "scrnaseq_papers": len(sc),
        "scrnaseq_by_tissue": dict(Counter(p["tissue"] for p in sc)),
        "scrnaseq_stating_resolution_by_tissue": dict(Counter(p["tissue"] for p in sc if p["states_resolution"])),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"query_base", "tissue_terms", "excluded_dois"}}, indent=2))


if __name__ == "__main__":
    expand()
