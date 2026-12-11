# scripts/summarize_o1.py — O1 verdicts, loss breakdown and post-hoc sensitivity
"""Reads the latest benchmarks/o1_runs/<dataset>/*/ run per dataset and writes
benchmarks/o1_runs/o1_summary.v1.{json,md}.

Primary (protocol, PROTOCOL.md 6.2): SingleR lineage on the A0 clustering, pruned calls
are Unassigned and count as incorrect.
  O1a: lineage cluster-level accuracy >= 0.75 (each dataset)
  O1b: Zheng68k lineage annotation ARI >= 0.75 and cell accuracy >= 0.80 (SingleR-HPCA)
Post hoc (labelled as such, decided after seeing the primary result):
  - unpruned SingleR labels (the raw calls already saved in the run)
  - purity ceiling: best cell accuracy any cluster-level labelling could reach on this partition
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score

from src.benchmarks.o1_annotation import a0_partition

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "benchmarks/o1_runs"
U = "Unassigned"


def raw_mapper(dataset_id: str):
    lm = json.loads((ROOT / f"benchmarks/manifests/label_maps/{dataset_id}.json").read_text(encoding="utf-8"))
    if dataset_id == "zheng68k":
        return lambda raw: lm["lineage"]["singler_hpca_main_mapping"].get(raw, U), lambda t: lm["lineage"]["truth_mapping"].get(t, U)
    if dataset_id == "pbmc12k":
        from src.benchmarks.pbmc12k_annotation_benchmark import _map_singler
        proto = {"coarse_taxonomy": lm["lineage"], "fine_taxonomy": lm["fine"]}
        return lambda raw: _map_singler(raw, proto, "coarse"), lambda t: lm["lineage"]["truth_mapping"].get(t, U)
    from src.benchmarks.baron_pancreas_annotation_benchmark import map_prediction
    return lambda raw: map_prediction(raw, "main")[0], lambda t: t


def main() -> None:
    out, lines = {}, ["| Dataset | Clusters | Cluster acc (O1a) | ARI | Cell acc | Coverage | O1a | O1b | Post hoc: unpruned ARI / acc | Purity ceiling (acc) |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in ("zheng68k", "pbmc12k", "baron"):
        run = Path(sorted(glob.glob(str(RUNS / ds / "*" / "results.json")))[-1])
        res = json.loads(run.read_text(encoding="utf-8"))
        m = res["metrics"]["singler_lineage"]
        key = "singler_segerstolpe" if ds == "baron" else "singler_hpca_main"
        raw_calls = res["raw_calls"][key]
        map_raw, map_truth = raw_mapper(ds)
        _, leiden, labels, _ = a0_partition(ds)
        truth = labels.map(map_truth)
        unpruned = leiden.map({cid: map_raw(c["raw"]) for cid, c in raw_calls.items()})
        majority = truth.groupby(leiden).agg(lambda v: v.value_counts().idxmax())
        ceiling = float((truth == leiden.map(majority)).mean())
        o1a = m["cluster_level_accuracy"] >= 0.75
        o1b = (m["annotation_ari"] >= 0.75 and m["all_cell_accuracy"] >= 0.80) if ds == "zheng68k" else None
        entry = {"run": run.parent.relative_to(ROOT).as_posix(), "clusters": res["n_clusters"],
                 "primary": {k: m[k] for k in ("cluster_level_accuracy", "clusters_correct", "wilson95", "annotation_ari",
                                               "ari_ci95", "all_cell_accuracy", "accuracy_ci95", "macro_f1",
                                               "prediction_coverage", "accuracy_among_assigned")},
                 "O1a_met": o1a, "O1b_met": o1b,
                 "post_hoc": {"unpruned_ari": float(adjusted_rand_score(truth, unpruned)),
                              "unpruned_cell_accuracy": float(accuracy_score(truth, unpruned)),
                              "purity_ceiling_cell_accuracy": ceiling,
                              "note": "decided after seeing the primary result; not used for O1 verdicts"}}
        out[ds] = entry
        p, h = entry["primary"], entry["post_hoc"]
        lines.append(f"| {ds} | {res['n_clusters']} | {p['cluster_level_accuracy']:.3f} ({p['clusters_correct']}/{res['n_clusters']}) | "
                     f"{p['annotation_ari']:.3f} | {p['all_cell_accuracy']:.3f} | {p['prediction_coverage']:.3f} | "
                     f"{'met' if o1a else 'not met'} | {'-' if o1b is None else ('met' if o1b else 'not met')} | "
                     f"{h['unpruned_ari']:.3f} / {h['unpruned_cell_accuracy']:.3f} | {ceiling:.3f} |")
    (RUNS / "o1_summary.v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RUNS / "o1_summary.v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
