# scripts/record_review.py — write first-pass decisions into resolution_candidates.v2.csv (phase 3)
"""python -m scripts.record_review decisions.json

decisions.json: [{"pmcid": ..., "accept": "<candidate_id>" | null, "value": .., "n_pcs": .., "method": ..,
                  "harmony": bool, "note": "..."}]. All rows of the paper get the reviewer and note; at most
one row is accepted. Signed "Claude (AI first pass)"; a team member verifies accepted rows later."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

SHEET = Path("benchmarks/evidence_review/resolution_candidates.v2.csv")
REVIEWER = "Claude (AI first pass)"


def main() -> None:
    decisions = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    with SHEET.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])
    by = {d["pmcid"]: d for d in decisions}
    hit = set()
    for r in rows:
        d = by.get(r["pmcid"])
        if not d:
            continue
        hit.add(r["pmcid"])
        r["reviewer"], r["review_note"] = REVIEWER, d["note"]
        if d.get("accept") == r["candidate_id"]:
            r.update(decision="accept", accepted_value=d["value"], accepted_n_pcs=d["n_pcs"],
                     accepted_method=d["method"], accepted_harmony=str(bool(d.get("harmony"))).lower())
        else:
            r.update(decision="reject", accepted_value="", accepted_n_pcs="", accepted_method="", accepted_harmony="")
            if d.get("accept"):
                r["review_note"] = "another sentence of this paper was accepted"
    missing = set(by) - hit
    assert not missing, f"unknown papers: {missing}"
    for pmcid, d in by.items():
        if d.get("accept"):
            assert any(r["candidate_id"] == d["accept"] and r["pmcid"] == pmcid for r in rows), d
    with SHEET.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    done = {r["pmcid"] for r in rows if r["reviewer"]}
    acc = {}
    for r in rows:
        if r["decision"] == "accept":
            acc[r["tissue"]] = acc.get(r["tissue"], 0) + 1
    print(f"recorded {len(by)} papers; reviewed so far {len(done)}; accepted by tissue {acc}")


if __name__ == "__main__":
    main()
