# scripts/build_evidence_manifest.py — reviewed CSV rows -> data/kb/parameter_evidence.v2.json
"""Turns the human-accepted rows of benchmarks/evidence_review/resolution_candidates.v1.csv
into verifier-ready reported-use evidence records (PROTOCOL.md section 10).

Steps
  1. Read the review sheet; keep rows whose `decision` is "accept". Every accepted row
     must carry accepted_value, accepted_n_pcs, accepted_method (leiden|louvain),
     accepted_harmony (true|false) and reviewer, or the build stops.
  2. Re-find each passage verbatim in the paper's Methods in data/kb/corpus_clean.v2.jsonl.
  3. Write one source document per paper (data/kb/evidence_sources/<PMCID>.methods.txt,
     the Methods sections exactly as stored in the corpus) and record the passage's
     UTF-8 byte span in it, plus the file's SHA-256.
  4. --fetch: download the PubMed esummary for the accepted PMIDs and write a
     bibliography snapshot (data/kb/evidence_snapshots/). Without --fetch the existing
     snapshot is reused; it must cover every accepted PMID.
  5. Write the manifest, then validate every record with EvidenceValidator using the
     snapshot's hash as a test pin. Every record must come back verified_reported_use.

The snapshot hash printed at the end must be pinned by hand in
src/rag/evidence.py::PRODUCTION_TRUSTED_SNAPSHOT_PINS after checking the snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.evidence import EvidenceValidator  # noqa: E402
from src.schemas.state import Claim  # noqa: E402

REVIEW = ROOT / "benchmarks/evidence_review/resolution_candidates.v1.csv"
CORPUS = ROOT / "data/kb/corpus_clean.v2.jsonl"
KB = ROOT / "data/kb"
OUT = KB / "parameter_evidence.v2.json"
SOURCES = KB / "evidence_sources"
SNAPSHOTS = KB / "evidence_snapshots"
AUTHORITY_ID = "ncbi-pubmed-evidence-v2"
SNAPSHOT = SNAPSHOTS / f"{AUTHORITY_ID}.json"
RAW_RESPONSE = SNAPSHOTS / f"{AUTHORITY_ID}.esummary.raw.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
CONTACT = "scrnacapstone@gmail.com"  # same project address as scripts/expand_pmc_corpus.py
ACCEPT = {"accept", "accepted", "yes", "y"}
REJECT = {"reject", "rejected", "no", "n"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bool(text: str, where: str) -> bool:
    t = text.strip().lower()
    if t in {"true", "yes", "y", "1"}:
        return True
    if t in {"false", "no", "n", "0"}:
        return False
    raise SystemExit(f"{where}: accepted_harmony must be true or false, got {text!r}")


def accepted_rows() -> list[dict]:
    rows = list(csv.DictReader(REVIEW.open(encoding="utf-8-sig", newline="")))
    undecided = [r["candidate_id"] for r in rows if r["decision"].strip().lower() not in ACCEPT | REJECT]
    if undecided:
        print(f"note: {len(undecided)} rows have no accept/reject decision and are skipped")
    out, seen = [], {}
    for r in rows:
        if r["decision"].strip().lower() not in ACCEPT:
            continue
        where = f"row {r['candidate_id']} ({r['pmcid']})"
        missing = [k for k in ("accepted_value", "accepted_n_pcs", "accepted_method", "accepted_harmony",
                               "reviewer") if not r[k].strip()]
        if missing:
            raise SystemExit(f"{where}: accepted but missing {missing}")
        if not r["pmid"].strip():
            raise SystemExit(f"{where}: accepted rows need a PMID for the PubMed snapshot")
        method = r["accepted_method"].strip().lower()
        if method not in {"leiden", "louvain"}:
            raise SystemExit(f"{where}: accepted_method must be leiden or louvain")
        key = (r["pmcid"], "resolution")
        if key in seen:
            raise SystemExit(f"{where}: paper already accepted in row {seen[key]}; accept one row per paper")
        seen[key] = r["candidate_id"]
        out.append({**r, "value": float(r["accepted_value"]), "n_pcs": int(r["accepted_n_pcs"]),
                    "method": method, "harmony": _bool(r["accepted_harmony"], where)})
    if not out:
        raise SystemExit("no accepted rows yet: fill the decision column of the review sheet first")
    return out


def write_source(paper: dict) -> tuple[Path, bytes]:
    text = "".join(f"## {s['section']}\n{s['text']}\n\n" for s in paper["methods"])
    path = SOURCES / f"{paper['pmcid']}.methods.txt"
    data = text.encode("utf-8")
    path.write_bytes(data)
    return path, data


def fetch_snapshot(pmids: list[str]) -> None:
    query = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids), "retmode": "json",
                                    "tool": "scrna_evidence_manifest", "email": CONTACT})
    with urllib.request.urlopen(f"{EUTILS}?{query}", timeout=60) as resp:
        raw = resp.read()
    RAW_RESPONSE.write_bytes(raw)
    result = json.loads(raw)["result"]
    records = []
    for pmid in pmids:
        item = result.get(pmid)
        if not item or "error" in item:
            raise SystemExit(f"PubMed has no summary for PMID {pmid}")
        ids = {a["idtype"]: a["value"] for a in item.get("articleids", [])}
        sort_date = item.get("sortpubdate", "")[:10].replace("/", "-")
        records.append({
            "pmid": pmid, "pmcid": ids.get("pmc"), "doi": ids.get("doi"),
            "title": item["title"], "year": int(sort_date[:4]) if sort_date else None,
            "journal": item.get("fulljournalname"), "publication_date": sort_date or None,
        })
    snapshot = {
        "snapshot_schema_version": "1.0", "authority_id": AUTHORITY_ID,
        "authority": "NCBI PubMed (E-utilities esummary)",
        "source_reference": RAW_RESPONSE.name, "source_sha256": _sha(raw),
        "retrieved": date.today().isoformat(), "records": records,
    }
    SNAPSHOT.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="download a fresh PubMed snapshot")
    args = parser.parse_args()

    rows = accepted_rows()
    papers = {p["pmcid"]: p for p in map(json.loads, CORPUS.read_text(encoding="utf-8").splitlines())
              if p.get("pmcid")}
    SOURCES.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    if args.fetch or not SNAPSHOT.exists():
        fetch_snapshot(sorted({r["pmid"] for r in rows}))
    snapshot_bytes = SNAPSHOT.read_bytes()
    snapshot_sha = _sha(snapshot_bytes)
    bib = {b["pmid"]: b for b in json.loads(snapshot_bytes)["records"]}
    review_sha = _sha(REVIEW.read_bytes())

    records = []
    for r in rows:
        where = f"row {r['candidate_id']} ({r['pmcid']})"
        b = bib.get(r["pmid"])
        if b is None:
            raise SystemExit(f"{where}: PMID {r['pmid']} not in snapshot; rerun with --fetch")
        if (b["pmcid"] or "").upper() != r["pmcid"].upper():
            raise SystemExit(f"{where}: PubMed links PMID {r['pmid']} to {b['pmcid']}, corpus says {r['pmcid']}")
        path, data = write_source(papers[r["pmcid"]])
        passage = r["passage"].encode("utf-8")
        if data.count(passage) != 1:
            raise SystemExit(f"{where}: passage found {data.count(passage)} times in the Methods (need exactly 1)")
        start = data.index(passage)
        records.append({
            "evidence_id": f"{r['pmcid'].lower()}-resolution-{r['value']:g}-{r['candidate_id']}",
            "document_id": r["pmcid"], "pmid": r["pmid"], "pmcid": b["pmcid"], "doi": b["doi"],
            "title": b["title"], "year": b["year"], "journal": b["journal"],
            "publication_date": b["publication_date"],
            "bibliography": {
                "status": "verified", "authority_id": AUTHORITY_ID,
                "reference": SNAPSHOT.relative_to(KB).as_posix(), "sha256": snapshot_sha,
                "note": "Identity from the NCBI PubMed esummary snapshot built by scripts/build_evidence_manifest.py.",
            },
            "source_document": {"reference": path.relative_to(KB).as_posix(), "sha256": _sha(data)},
            "passage": r["passage"], "passage_sha256": _sha(passage),
            "passage_location": {
                "kind": "utf8_bytes", "start_byte": start, "end_byte": start + len(passage),
                "description": f"Sentence in the Methods ({r['section']}) of {r['pmcid']} as stored in "
                               "data/kb/corpus_clean.v2.jsonl.",
            },
            "parameter": "resolution", "value": r["value"], "value_range": None,
            "tissue": r["tissue"], "method": r["method"],
            # the review accepted human data only (benchmarks/evidence_review/README.md)
            "species": "human",
            "preprocessing_context": {"use_harmony": r["harmony"], "n_pcs": r["n_pcs"]},
            "applicability": "exact", "review_status": "reviewed", "contradiction": False,
            "claim_scope": "reported_use", "promotion_eligible": False,
            "supports_recommendation": False, "supports_optimality": False,
            "interpretation": "Supports only that this publication reported using this resolution "
                              "for clustering this tissue. It does not establish optimality.",
            "review": {"candidate_id": r["candidate_id"], "reviewer": r["reviewer"].strip(),
                       "note": r["review_note"].strip(), "review_sheet_sha256": review_sha},
            "manifest_version": "1.0",
        })

    manifest = {
        "manifest_version": "1.0",
        "description": "Human-reviewed reported-use resolution evidence for the verified arm (A2). "
                       "Built by scripts/build_evidence_manifest.py from "
                       "benchmarks/evidence_review/resolution_candidates.v1.csv.",
        "records": records,
    }
    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    validator = EvidenceValidator(OUT, trusted_snapshot_pins={AUTHORITY_ID: snapshot_sha})
    failures = []
    for rec in records:
        claim = Claim("resolution", rec["value"], pmid=rec["pmid"], pmcid=rec["pmcid"], tissue=rec["tissue"],
                      evidence_id=rec["evidence_id"], claim_scope="reported_use")
        verdict = validator.validate(claim, tissue=rec["tissue"], expected_method="leiden",
                                     preprocessing_context={"n_pcs": rec["preprocessing_context"]["n_pcs"]})
        if verdict.outcome != "verified_reported_use":
            failures.append((rec["evidence_id"], verdict.outcome, verdict.reasons))
    if failures:
        for f in failures:
            print("FAILED", *f)
        raise SystemExit(f"{len(failures)} records did not validate")

    per_tissue: dict[str, set] = {}
    for rec in records:
        per_tissue.setdefault(rec["tissue"], set()).add(rec["pmcid"])
    print(f"{len(records)} records -> {OUT.relative_to(ROOT)} (all validate as verified_reported_use)")
    for tissue, pmcids in sorted(per_tissue.items()):
        status = "consensus possible" if len(pmcids) >= 3 else "below 3 papers: default kept"
        print(f"  {tissue:12} papers={len(pmcids)}  {status}")
    print(f"\nsnapshot {SNAPSHOT.relative_to(ROOT)}\n  sha256 {snapshot_sha}")
    print(f"pin it in src/rag/evidence.py: \"{AUTHORITY_ID}\": \"{snapshot_sha}\"")


if __name__ == "__main__":
    main()
