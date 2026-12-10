# scripts/analyze_journal_run.py — O2 statistics for the Gate 3 run (PROTOCOL.md section 6.1)
"""Reads the latest benchmarks/journal_runs/<dataset>/*/per_seed.csv per dataset and writes
benchmarks/journal_runs/analysis.v1.json and a Markdown table.

Per dataset (30 paired seeds): two-sided paired Wilcoxon signed-rank for
  A1-A0, A2-A0, A2-C2, A2-C3 (protocol) and A3-A0, A3-A2 (arm A3, section 10);
  mean paired difference, wins/losses/ties, Holm correction across datasets per comparison.
  If the two arms used the same resolution the partitions are identical: reported as
  "identical resolution", no test.
Across datasets (the O2 test): one mean paired ARI difference per dataset, exact two-sided
Wilcoxon signed-rank. Zero handling fixed before the results: scipy default ("wilcox",
zeros dropped) is primary; "pratt" is reported as a sensitivity analysis. With fewer than
6 non-zero datasets no significance claim is made (protocol).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmarks/journal_runs"
COMPARISONS = [("A1", "A0"), ("A2", "A0"), ("A2", "C2"), ("A2", "C3"), ("A3", "A0"), ("A3", "A2")]
ACROSS = [("A2", "A0"), ("A1", "A0"), ("A3", "A0")]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def latest_runs() -> dict[str, Path]:
    out = {}
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        runs = sorted(glob.glob(str(d / "*" / "per_seed.csv")))
        if runs:
            out[d.name] = Path(runs[-1]).parent
    return out


def main() -> None:
    runs = latest_runs()
    per_ds, summary = {}, {}
    for ds, path in runs.items():
        df = pd.read_csv(path / "per_seed.csv")
        res = json.loads((path / "results.json").read_text(encoding="utf-8"))
        wide = df.pivot(index="seed", columns="arm", values="ari")
        summary[ds] = {arm: {"resolution": res["summary"][arm]["resolution"],
                             "mean_ari": round(res["summary"][arm]["mean_ari"], 4)} for arm in res["summary"]}
        per_ds[ds] = {"run": path.relative_to(ROOT).as_posix(), "comparisons": {}}
        for a, b in COMPARISONS:
            d = (wide[a] - wide[b]).to_numpy()
            entry = {"mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                     "ties": int((d == 0).sum())}
            if res["summary"][a]["resolution"] == res["summary"][b]["resolution"] or np.all(d == 0):
                entry.update(p=None, note="identical resolution: identical partitions, no test")
            else:
                entry["p"] = float(wilcoxon(wide[a], wide[b], alternative="two-sided").pvalue)
            per_ds[ds]["comparisons"][f"{a}-{b}"] = entry
    for a, b in COMPARISONS:
        key = f"{a}-{b}"
        ps = {ds: v["comparisons"][key]["p"] for ds, v in per_ds.items() if v["comparisons"][key]["p"] is not None}
        for ds, p in holm(ps).items():
            per_ds[ds]["comparisons"][key]["p_holm"] = p
    across = {}
    for a, b in ACROSS:
        diffs = {ds: v["comparisons"][f"{a}-{b}"]["mean_diff"] for ds, v in per_ds.items()}
        x = np.array(list(diffs.values()))
        nonzero = int((x != 0).sum())
        entry = {"per_dataset_mean_diff": diffs, "n_datasets": len(x), "n_nonzero": nonzero,
                 "positive": int((x > 0).sum()), "negative": int((x < 0).sum())}
        if nonzero >= 1:
            entry["p_exact_wilcox_zeros_dropped"] = float(wilcoxon(x, zero_method="wilcox", method="exact").pvalue) if nonzero == len(x) else (
                float(wilcoxon(x[x != 0], method="exact").pvalue))
            entry["p_pratt_sensitivity"] = float(wilcoxon(x, zero_method="pratt", method="approx").pvalue) if nonzero < len(x) else None
        entry["significance_claim_allowed"] = nonzero >= 6
        across[f"{a}-{b}"] = entry
    out = {"datasets": list(runs), "summary": summary, "per_dataset": per_ds, "across_datasets": across}
    (RUNS / "analysis.v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    lines = ["| Dataset | " + " | ".join(f"{arm} (res)" for arm in ("A0", "A1", "A2", "A3", "C1", "C2", "C3", "C4")) + " |",
             "|---" * 9 + "|"]
    for ds, s in summary.items():
        lines.append(f"| {ds} | " + " | ".join(f"{s[arm]['mean_ari']:.3f} ({s[arm]['resolution']:g})"
                                               for arm in ("A0", "A1", "A2", "A3", "C1", "C2", "C3", "C4")) + " |")
    lines += ["", "| Across datasets | n | non-zero | + / − | exact p (zeros dropped) | Pratt p | claim allowed |", "|---|---|---|---|---|---|---|"]
    for k, e in across.items():
        p = e.get("p_exact_wilcox_zeros_dropped")
        pr = e.get("p_pratt_sensitivity")
        lines.append(f"| {k} | {e['n_datasets']} | {e['n_nonzero']} | {e['positive']} / {e['negative']} | "
                     f"{'-' if p is None else f'{p:.4f}'} | {'-' if pr is None else f'{pr:.4f}'} | {e['significance_claim_allowed']} |")
    (RUNS / "analysis.v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
