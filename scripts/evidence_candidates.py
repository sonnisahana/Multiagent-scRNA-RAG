# scripts/evidence_candidates.py — resolution-evidence candidates for human review
"""Finds every sentence in the Methods of tissue-matched single-cell papers
(data/kb/corpus_clean.v2.jsonl) that states a clustering resolution, and writes
one review row per (paper, sentence) with automatically detected context:
clustering method, number of PCs, Harmony/other integration, species.

Nothing here is trusted. A person fills the `decision` column; only accepted
rows become manifest records (scripts/build_evidence_manifest.py).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

CORPUS = Path("data/kb/corpus_clean.v2.jsonl")
OUT_DIR = Path("benchmarks/evidence_review")
OUT = OUT_DIR / "resolution_candidates.v1.csv"
TISSUES = {"PBMC", "lung", "pancreas", "bone_marrow"}

SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
RES_VALUES = re.compile(r"resolution[^.;]{0,45}?(\d+(?:\.\d+)?)", re.I)
NPCS = [re.compile(p, re.I) for p in (
    r"(?:first|top)\s+(\d{1,3})\s+(?:principal components|PCs|PCA components|dimensions)",
    r"(\d{1,3})\s+(?:principal components|PCs|PCA components)",
    r"dims?\s*=\s*1\s*:\s*(\d{1,3})",
    r"(\d{1,3})\s+dimensions",
)]
OTHER_INTEGRATION = re.compile(r"\bCCA\b|IntegrateData|FindIntegrationAnchors|\bscVI\b|BBKNN|"
                               r"fastMNN|\bMNN\b|Scanorama|\bLIGER\b|ComBat|RPCA", re.I)


def _method(text: str) -> str:
    leiden = bool(re.search(r"leiden", text, re.I))
    louvain = bool(re.search(r"louvain", text, re.I)) or (
        bool(re.search(r"FindClusters", text)) and not leiden)
    return "ambiguous" if leiden and louvain else "leiden" if leiden else "louvain" if louvain else "unknown"


def _n_pcs(text: str) -> list[int]:
    found = {int(m) for p in NPCS for m in p.findall(text)}
    return sorted(v for v in found if 5 <= v <= 100)


def _species(text: str) -> str:
    mouse = bool(re.search(r"\bmice\b|\bmouse\b|murine", text, re.I))
    human = bool(re.search(r"\bhuman\b|\bpatients?\b|\bdonors?\b", text, re.I))
    return "both" if mouse and human else "mouse" if mouse else "human" if human else "unknown"


def main(corpus: Path = CORPUS, out: Path = OUT, exclude: set[str] = frozenset()) -> None:
    """exclude: PMC ids already reviewed in an earlier sheet (phase 3 writes only new papers)."""
    papers = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    papers = [p for p in papers if p["is_scrnaseq"] and p["tissue"] in TISSUES and p["methods"]
              and p["pmcid"] not in exclude]
    rows = []
    for p in papers:
        methods_text = " ".join(s["text"] for s in p["methods"])
        method, n_pcs = _method(methods_text), _n_pcs(methods_text)
        harmony = bool(re.search(r"harmony", methods_text, re.I))
        other = sorted({m.group(0) for m in OTHER_INTEGRATION.finditer(methods_text)})
        species = _species(f"{p['title']} {p['abstract']}")
        for sec in p["methods"]:
            for sentence in SENTENCE_SPLIT.split(sec["text"]):
                values = sorted({float(v) for v in RES_VALUES.findall(sentence) if 0.01 <= float(v) <= 5})
                if not values or not re.search(r"cluster|leiden|louvain|findclusters", sentence, re.I):
                    continue
                flags = []
                if len(values) > 1:
                    flags.append("several values: pick the one actually used")
                if method not in {"leiden", "louvain"}:
                    flags.append(f"method {method}")
                if len(n_pcs) != 1:
                    flags.append(f"n_pcs {n_pcs or 'not found'}")
                elif not 20 <= n_pcs[0] <= 50:
                    flags.append(f"n_pcs {n_pcs[0]} outside 20-50")
                if harmony:
                    pass  # recorded in harmony_detected; not a compatibility criterion (PROTOCOL §10)
                if other:
                    flags.append(f"other integration: {', '.join(other)}")
                if species != "human":
                    flags.append(f"species {species}")
                if not p["pmid"]:
                    flags.append("no PMID")
                cid = "c" + hashlib.sha256(f"{p['pmcid']}|{sentence}".encode()).hexdigest()[:10]
                rows.append({
                    "candidate_id": cid, "tissue": p["tissue"], "pmid": p["pmid"], "pmcid": p["pmcid"],
                    "doi": p["doi"], "year": p["year"], "title": p["title"], "section": sec["section"],
                    "passage": sentence, "values_found": ";".join(f"{v:g}" for v in values),
                    "method_detected": method, "n_pcs_detected": ";".join(map(str, n_pcs)),
                    "harmony_detected": harmony, "species_guess": species,
                    "auto_check": "looks usable" if not flags else "check: " + " | ".join(flags),
                    "decision": "", "accepted_value": "", "accepted_n_pcs": "",
                    "accepted_method": "", "accepted_harmony": "", "reviewer": "", "review_note": "",
                })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["tissue"], r["auto_check"] != "looks usable", r["pmcid"]))
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = Counter((r["tissue"], r["auto_check"] == "looks usable") for r in rows)
    papers_ok = Counter()
    for t in TISSUES:
        papers_ok[t] = len({r["pmcid"] for r in rows if r["tissue"] == t and r["auto_check"] == "looks usable"})
    print(f"{len(rows)} candidate rows from {len({r['pmcid'] for r in rows})} papers -> {out}")
    for t in sorted(TISSUES):
        print(f"  {t:12} rows={summary[(t, True)] + summary[(t, False)]:3}  "
              f"'looks usable' rows={summary[(t, True)]:3}  papers with a usable row={papers_ok[t]}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["v2"]:   # phase 3: v3 corpus, papers not in the v1 sheet
        with OUT.open(encoding="utf-8-sig") as fh:
            reviewed = {r["pmcid"] for r in csv.DictReader(fh)}
        main(Path("data/kb/corpus_clean.v3.jsonl"), OUT_DIR / "resolution_candidates.v2.csv", reviewed)
    else:
        main()
