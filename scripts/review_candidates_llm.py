# scripts/review_candidates_llm.py — AI first pass over a resolution-candidate sheet (phase 3)
"""python -m scripts.review_candidates_llm [sheet.csv]     (default: resolution_candidates.v2.csv)

Applies the review rules of benchmarks/evidence_review/README.md one paper at a time with
gemma3:27b (temperature 0): the model sees the title, abstract, the Methods section(s) holding
the candidate sentences and the candidate ids, and returns at most one accepted row per paper.
Every decision is signed "gemma3:27b (AI first pass)". Nothing it accepts enters the evidence
manifest until a person has verified it (PROTOCOL.md section 10, phase 3). Answers are cached
by (model, prompt sha) in data/kb/review_llm_cache.jsonl, so a rerun is reproducible."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from openai import OpenAI

from src.config.settings import settings

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "benchmarks/evidence_review/resolution_candidates.v2.csv"
CORPUS = ROOT / "data/kb/corpus_clean.v3.jsonl"   # contains every v2 paper unchanged
if not CORPUS.exists():
    CORPUS = ROOT / "data/kb/corpus_clean.v2.jsonl"
CACHE = ROOT / "data/kb/review_llm_cache.jsonl"
MODEL = "gemma3:27b"
REVIEWER = f"{MODEL} (AI first pass)"
MAX_SECTION = 6000

PROMPT = """You review a single-cell RNA-seq paper for a database of clustering resolutions.
Tissue of interest: {tissue}.

Accept AT MOST ONE candidate sentence, and only if ALL of these hold:
1. The data are HUMAN (not mouse/rat/other animals, not organoids, not xenografts, not cell lines).
2. The tissue is {tissue} itself (PBMC = peripheral blood mononuclear cells; pancreas includes islets
   and pancreatic tumours; lung includes lung tumours; bone marrow includes bone-marrow disease samples).
3. The resolution is for the MAIN clustering of the whole dataset, not a subclustering of one population.
4. The paper states ONE value for that clustering (not a range or several values without saying which was used).
5. The clustering is graph-based Leiden or Louvain (Seurat FindClusters without algorithm = 4 is Louvain).
6. The number of PCs (or Seurat dims, or Harmony dimensions) used for that clustering is stated, between 20 and 50.
7. It is scRNA-seq or snRNA-seq (not ATAC, not spatial-only).

Otherwise reject the paper.

Title: {title}
Abstract: {abstract}

Methods text:
{methods}

Candidate sentences:
{candidates}

Answer with JSON only:
{{"decision": "accept" or "reject", "candidate_id": "<id or null>", "value": <number or null>,
 "n_pcs": <int or null>, "method": "leiden" or "louvain" or null, "harmony": true or false,
 "reason": "<one sentence; for a rejection name the failed rule>"}}"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()


def _cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    return {r["key"]: r["answer"] for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}


def ask(prompt: str, cache: dict) -> dict:
    key = hashlib.sha256(f"{MODEL}|{prompt}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    client = OpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    resp = client.chat.completions.create(model=MODEL, temperature=0, messages=[{"role": "user", "content": prompt}])
    text = resp.choices[0].message.content.strip().replace("```json", "").replace("```", "").strip()
    answer = json.loads(text)
    with CACHE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "model": MODEL, "prompt_sha256": PROMPT_SHA256, "answer": answer}) + "\n")
    cache[key] = answer
    return answer


def main() -> None:
    sheet = Path(sys.argv[1]) if len(sys.argv) > 1 else SHEET
    with sheet.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    corpus = {p["pmcid"]: p for p in map(json.loads, CORPUS.read_text(encoding="utf-8").splitlines())}
    by_paper = defaultdict(list)
    for r in rows:
        by_paper[r["pmcid"]].append(r)
    cache, accepted = _cache(), defaultdict(int)
    for i, (pmcid, prs) in enumerate(sorted(by_paper.items()), 1):
        if all(r["reviewer"] for r in prs):
            continue                                   # already reviewed (by a person or an earlier pass)
        paper, tissue = corpus[pmcid], prs[0]["tissue"]
        sections = {r["section"] for r in prs}
        methods = "\n\n".join(f"[{s['section']}]\n{s['text'][:MAX_SECTION]}" for s in paper["methods"] if s["section"] in sections)
        cands = "\n".join(f"- {r['candidate_id']}: {r['passage']}" for r in prs)
        prompt = PROMPT.format(tissue=tissue, title=paper["title"], abstract=paper["abstract"][:2500],
                               methods=methods, candidates=cands)
        try:
            a = ask(prompt, cache)
        except Exception as e:                         # noqa: BLE001 - logged in the sheet, row left for a person
            a = {"decision": "reject", "candidate_id": None, "reason": f"model output unusable ({type(e).__name__}); review by hand"}
        ok = a.get("decision") == "accept" and a.get("candidate_id") in {r["candidate_id"] for r in prs}
        for r in prs:
            r["reviewer"] = REVIEWER
            if ok and r["candidate_id"] == a["candidate_id"]:
                r.update(decision="accept", accepted_value=a.get("value"), accepted_n_pcs=a.get("n_pcs"),
                         accepted_method=a.get("method"), accepted_harmony=str(bool(a.get("harmony"))).lower(),
                         review_note=a.get("reason", ""))
                accepted[tissue] += 1
            else:
                r.update(decision="reject", review_note=(a.get("reason", "") if not ok else
                                                         "another sentence of this paper was accepted"))
        if i % 20 == 0:
            print(f"{i}/{len(by_paper)} papers; accepted so far {dict(accepted)}", flush=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("accepted papers by tissue:", dict(accepted), "| prompt sha256", PROMPT_SHA256)


if __name__ == "__main__":
    main()
