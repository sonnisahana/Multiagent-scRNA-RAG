# scripts/eval_extraction.py — extraction test (PROTOCOL.md section 6.4)
"""Exact-match accuracy of clustering-resolution extraction on
benchmarks/extraction_test/passages.v1.csv against gold_labels.v1.csv.

Extractors (fixed before the run):
  regex       the pipeline pattern src/rag/parameter_recommender.py::_RES
  llama3.1, mistral, gemma3:27b   via src/rag/llm_extractor.py::extract_parameters_llm
              (the pipeline prompt, temperature 0, one passage per call)
A prediction is correct when gold is null and the prediction is null, or the
prediction equals one of the gold values. LLM failures (no JSON) count as null."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rag.parameter_recommender import _RES  # noqa: E402
from src.rag.llm_extractor import extract_parameters_llm  # noqa: E402

PASSAGES = ROOT / "benchmarks/extraction_test/passages.v1.csv"
GOLD = ROOT / "benchmarks/extraction_test/gold_labels.v1.csv"
OUT_DIR = ROOT / "benchmarks/extraction_test"
MODELS = ["regex", "llama3.1", "mistral", "gemma3:27b"]


def as_float(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def regex(passage: str):
    m = _RES.search(passage)
    return float(m.group(1)) if m else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def model_digests() -> dict:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10) as r:
            return {m["name"]: m["digest"] for m in json.load(r)["models"]}
    except OSError:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()
    passages = list(csv.DictReader(PASSAGES.open(encoding="utf-8-sig")))
    gold = {g["passage_id"]: g["gold_resolution"] for g in csv.DictReader(GOLD.open(encoding="utf-8-sig"))}
    digests = model_digests()
    results = {}
    for model in args.models:
        preds_path = OUT_DIR / f"predictions_{model.replace(':', '_')}.v1.jsonl"
        done = {}
        if preds_path.exists():
            done = {d["passage_id"]: d for d in map(json.loads, preds_path.read_text(encoding="utf-8").splitlines())}
        with preds_path.open("a", encoding="utf-8") as fh:
            for i, p in enumerate(passages):
                if p["passage_id"] in done:
                    continue
                if model == "regex":
                    raw, pred = None, regex(p["passage"])
                else:
                    raw = extract_parameters_llm([p["passage"]], model=model)
                    pred = as_float(raw.get("resolution")) if isinstance(raw, dict) else None
                rec = {"passage_id": p["passage_id"], "prediction": pred, "raw": raw}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                done[p["passage_id"]] = rec
                if i % 25 == 0:
                    print(f"  {model}: {i}/{len(passages)}", flush=True)
        rows = []
        for p in passages:
            g = gold[p["passage_id"]]
            pred = done[p["passage_id"]]["prediction"]
            gold_vals = None if g == "null" else [float(x) for x in g.split(";")]
            ok = pred is None if gold_vals is None else (pred is not None and any(abs(pred - v) < 1e-9 for v in gold_vals))
            cat = "gold_null" if gold_vals is None else "gold_value"
            rows.append((p["kind"], cat, ok, pred, gold_vals))
        n, k = len(rows), sum(r[2] for r in rows)
        res = {"accuracy": round(k / n, 3), "correct": k, "n": n, "wilson95": wilson(k, n)}
        for cat in ("gold_value", "gold_null"):
            sub = [r for r in rows if r[1] == cat]
            res[f"accuracy_{cat}"] = round(sum(r[2] for r in sub) / len(sub), 3)
            res[f"n_{cat}"] = len(sub)
        res["false_values_on_gold_null"] = sum(1 for r in rows if r[1] == "gold_null" and r[3] is not None)
        res["missed_on_gold_value"] = sum(1 for r in rows if r[1] == "gold_value" and r[3] is None)
        res["wrong_value_on_gold_value"] = sum(1 for r in rows if r[1] == "gold_value" and r[3] is not None and not r[2])
        res["model_digest"] = digests.get(model if ":" in model else f"{model}:latest")
        results[model] = res
        print(model, json.dumps({k: v for k, v in res.items() if k != "model_digest"}))
    summary_path = OUT_DIR / "results.v1.json"
    prev = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"results": {}}
    prev["results"].update(results)
    prev.update({"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "passages_sha256": hashlib.sha256(PASSAGES.read_bytes()).hexdigest(),
                 "gold_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest()})
    summary_path.write_text(json.dumps(prev, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
