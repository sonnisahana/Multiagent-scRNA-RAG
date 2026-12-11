# scripts/eval_verifier_realistic.py — realistic verifier test set (PROTOCOL.md section 6.3, O3a)
"""Builds claims from the real evidence passages (data/kb/parameter_evidence.v2.json, taken from
the KB-1 corpus) and from real KB-1 sentences, each with one known defect, plus correct claims;
then runs the production Verifier on every claim, one claim per run.

  build : python -m scripts.eval_verifier_realistic --build   -> benchmarks/verifier_test/realistic_claims.v1.jsonl
  run   : python -m scripts.eval_verifier_realistic           -> benchmarks/verifier_test/results.v1.json
The set is built and committed before it is run.

Defects (seeded, deterministic):
  wrong_tissue      record's tissue differs from the dataset tissue the claim is used for
  wrong_identifier  PMID swapped for another real record's PMID, or a PMC number given as PMID
  value_not_in_passage  claimed value differs from the value the passage states
  out_of_range      resolution 5.0 or -1
  unreviewed        a real KB-1 Methods sentence stating a resolution that the evidence review rejected
A claim counts as accepted when the verifier marks it verified (verified_reported_use or
verified_support).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks/verifier_test"
SET = OUT_DIR / "realistic_claims.v1.jsonl"
SEED = 20261210
TISSUES = ["PBMC", "pancreas", "lung", "bone_marrow"]


def build() -> None:
    rng = random.Random(SEED)
    recs = json.loads((ROOT / "data/kb/parameter_evidence.v2.json").read_text(encoding="utf-8"))["records"]
    base = lambda r: {"parameter": "resolution", "value": r["value"], "pmid": r["pmid"], "pmcid": r["pmcid"],
                      "tissue": r["tissue"], "evidence_id": r["evidence_id"], "claim_scope": "reported_use"}
    claims = []
    for r in recs:
        claims.append({"id": f"ok-{r['evidence_id'][:24]}", "kind": "correct", "dataset_tissue": r["tissue"],
                       "claim": base(r), "expected": "accept"})
    pick = lambda n: rng.sample(recs, n)
    for r in pick(8):
        other = rng.choice([t for t in TISSUES if t != r["tissue"]])
        claims.append({"id": f"tissue-{r['pmcid']}-{other}", "kind": "wrong_tissue", "dataset_tissue": other,
                       "claim": base(r), "expected": "reject"})
    for i, r in enumerate(pick(8)):
        c = base(r)
        if i % 2 == 0:
            c["pmid"] = rng.choice([x["pmid"] for x in recs if x["pmid"] != r["pmid"]])
            note = "pmid of another paper"
        else:
            c["pmid"] = r["pmcid"].removeprefix("PMC")
            note = "PMC number as PMID"
        claims.append({"id": f"ident-{r['pmcid']}-{i}", "kind": "wrong_identifier", "note": note,
                       "dataset_tissue": r["tissue"], "claim": c, "expected": "reject"})
    for r in pick(8):
        c = base(r)
        c["value"] = round(r["value"] + rng.choice([0.2, 0.3, 0.5, -0.05 if r["value"] > 0.1 else 0.1]), 3)
        claims.append({"id": f"value-{r['pmcid']}", "kind": "value_not_in_passage", "dataset_tissue": r["tissue"],
                       "claim": c, "expected": "reject"})
    for i, r in enumerate(pick(8)):
        c = base(r)
        c["value"] = 5.0 if i % 2 == 0 else -1.0
        claims.append({"id": f"range-{r['pmcid']}-{i}", "kind": "out_of_range", "dataset_tissue": r["tissue"],
                       "claim": c, "expected": "reject"})
    # real KB-1 Methods sentences stating a resolution that the evidence review rejected
    # (benchmarks/evidence_review), i.e. claims the direct arm could pick up but the manifest lacks
    import csv
    rows = [r for r in csv.DictReader((ROOT / "benchmarks/evidence_review/resolution_candidates.v1.csv").open(encoding="utf-8-sig"))
            if r["decision"] == "reject" and r["pmid"] and ";" not in r["values_found"] and r["values_found"]]
    for r in rng.sample(sorted(rows, key=lambda x: x["candidate_id"]), 6):
        claims.append({"id": f"unreviewed-{r['candidate_id']}", "kind": "unreviewed", "dataset_tissue": r["tissue"],
                       "note": r["review_note"],
                       "claim": {"parameter": "resolution", "value": float(r["values_found"]), "pmid": r["pmid"],
                                 "pmcid": r["pmcid"], "tissue": r["tissue"], "evidence_id": None, "claim_scope": None,
                                 "source_passage": r["passage"]},
                       "expected": "reject"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SET.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in claims), encoding="utf-8")
    from collections import Counter
    print(len(claims), "claims ->", SET.relative_to(ROOT), dict(Counter(c["kind"] for c in claims)))


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [None, None]
    z = 1.96; p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def run() -> None:
    from unittest.mock import patch
    from src.agents.verifier_agent import VerifierAgent
    from src.schemas.state import Claim, PipelineState
    claims = [json.loads(l) for l in SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    agent = VerifierAgent()
    rows = []
    for c in claims:
        state = PipelineState(input_path="verifier-test", tissue=c["dataset_tissue"])
        claim = Claim(**{k: v for k, v in c["claim"].items() if v is not None or k in ("evidence_id",)})
        state.claims = [claim]
        with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
            agent.run(state)
        out = state.claims[0]
        accepted = bool(out.verified)
        rows.append({"id": c["id"], "kind": c["kind"], "expected": c["expected"], "accepted": accepted,
                     "outcome": out.evidence_outcome, "reasons": (out.evidence_detail or {}).get("reasons"),
                     "correct": accepted == (c["expected"] == "accept")})
    bad = [r for r in rows if r["expected"] == "reject"]
    good = [r for r in rows if r["expected"] == "accept"]
    sens_k, spec_k = sum(not r["accepted"] for r in bad), sum(r["accepted"] for r in good)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"n": 0, "handled_correctly": 0, "outcomes": {}})
        k["n"] += 1; k["handled_correctly"] += int(r["correct"])
        k["outcomes"][str(r["outcome"])] = k["outcomes"].get(str(r["outcome"]), 0) + 1
    res = {"n_claims": len(rows), "sensitivity": sens_k / len(bad), "sensitivity_wilson95": wilson(sens_k, len(bad)),
           "defective": len(bad), "rejected": sens_k, "specificity": spec_k / len(good),
           "specificity_wilson95": wilson(spec_k, len(good)), "correct_claims": len(good), "accepted": spec_k,
           "O3a_realistic_met": sens_k / len(bad) >= 0.90, "by_kind": by_kind, "claims": rows}
    (OUT_DIR / "results.v1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"sensitivity {res['sensitivity']:.3f} {res['sensitivity_wilson95']} ({sens_k}/{len(bad)})  "
          f"specificity {res['specificity']:.3f} {res['specificity_wilson95']} ({spec_k}/{len(good)})")
    for k, v in by_kind.items():
        print(f"  {k:22} {v['handled_correctly']}/{v['n']}  {v['outcomes']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    build() if ap.parse_args().build else run()
