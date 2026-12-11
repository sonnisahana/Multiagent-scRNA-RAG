# scripts/make_figures.py — paper figures from the committed results
"""Writes reports/figures/fig*.png (300 dpi) and .pdf.

  fig1_arm_differences   paired ARI difference vs the 0.7 default, per dataset (A1, A2, A3, C2)
  fig2_resolution_curves mean ARI vs Leiden resolution per dataset, with the arms' choices marked
  fig3_retrieval         recall@5 and MRR, original vs cleaned KB-1 index
  fig4_extraction        extraction accuracy with 95% Wilson intervals
  fig5_annotation        O1 annotation metrics vs the pre-registered thresholds
Palette: validated categorical order (dataviz reference palette, light mode).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, ZERO = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
DEV = ["zheng68k", "pbmc12k", "baron", "muraro", "paul15", "ts_lung", "ts_bone_marrow"]
HELD = ["he_blood", "lawlor", "segerstolpe"]
NAMES = {"zheng68k": "Zheng68k", "pbmc12k": "PBMC-12k", "baron": "Baron", "muraro": "Muraro", "paul15": "Paul15 (mouse)",
         "ts_lung": "TS Lung", "ts_bone_marrow": "TS Bone Marrow", "he_blood": "He Blood*", "lawlor": "Lawlor*",
         "segerstolpe": "Segerstolpe*"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": ZERO, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 100})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def latest(ds: str) -> Path | None:
    root = "heldout_runs" if ds in HELD else "journal_runs"
    runs = sorted(glob.glob(str(ROOT / "benchmarks" / root / ds / "*" / "per_seed.csv")))
    return Path(runs[-1]).parent if runs else None


def datasets() -> list[str]:
    return [d for d in DEV + HELD if latest(d)]


def fig1() -> None:
    arms = [("A1", "A1 literature value (unverified)"), ("A2", "A2 verified evidence"),
            ("A3", "A3 router + verified"), ("C2", "C2 stability selector")]
    ds = datasets()
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.42 * len(ds) + 1.2), sharey=True)
    for ax, (arm, title) in zip(axes, arms):
        for i, d in enumerate(ds):
            w = pd.read_csv(latest(d) / "per_seed.csv").pivot(index="seed", columns="arm", values="ari")
            diff = w[arm] - w["A0"]
            m = diff.mean()
            ax.plot([diff.min(), diff.max()], [i, i], color=BLUE, lw=2, solid_capstyle="round", alpha=0.45)
            ax.plot(m, i, "o", ms=6, color=BLUE, mec="white", mew=1.5)
        ax.axvline(0, color=ZERO, lw=1)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("ARI change vs default (0.7)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ds)), [NAMES[d] for d in ds])
    axes[0].invert_yaxis()
    fig.text(0.0, -0.02, "Dot: mean over 30 Leiden seeds; line: range across seeds. * held-out dataset (not used in any design step).",
             fontsize=8, color=TEXT2)
    fig.suptitle("Change in clustering ARI relative to the default resolution", x=0.0, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    save(fig, "fig1_arm_differences")


def fig2() -> None:
    ds = datasets()
    cols = 5
    rows = int(np.ceil(len(ds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.6 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, d in zip(axes, ds):
        run = latest(d)
        g = pd.read_csv(run / "grid.csv")
        res = json.loads((run / "results.json").read_text(encoding="utf-8"))
        s = g.groupby("resolution")["ari"].agg(["mean", "min", "max"]).reset_index()
        s = s[s.resolution <= 2.0]
        ax.fill_between(s.resolution, s["min"], s["max"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(s.resolution, s["mean"], color=BLUE, lw=2)
        marks = [("A0", BLUE, "o", "default"), ("A2", ORANGE, "s", "A2"), ("C2", AQUA, "D", "C2")]
        for arm, col, mk, lab in marks:
            r = res["arms"][arm]["resolution"]
            y = s.loc[np.isclose(s.resolution, r), "mean"]
            if len(y):
                ax.plot(r, float(y.iloc[0]), mk, ms=7, color=col, mec="white", mew=1.5, label=lab, zorder=3)
        ax.set_title(NAMES[d], fontsize=9, color=TEXT, loc="left")
        ax.set_ylim(0, 1)
    for ax in axes[len(ds):]:
        ax.set_visible(False)
    for ax in axes[::cols]:
        ax.set_ylabel("ARI")
    for ax in axes[-cols:]:
        ax.set_xlabel("Leiden resolution")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, ["A0 default (0.7)", "A2 verified evidence", "C2 stability selector"], loc="upper right",
               ncol=3, fontsize=8)
    fig.text(0.0, -0.01, "When A2 chooses 0.7 its square covers the A0 dot; when C2 equals A2 the diamond is drawn last. "
             "* held-out dataset.", fontsize=8, color=TEXT2)
    fig.suptitle("Clustering ARI across the resolution grid (line: mean of 30 seeds; band: range)",
                 x=0.0, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig2_resolution_curves")


def fig3() -> None:
    r = json.loads((ROOT / "benchmarks/retrieval_test/results.v1.json").read_text(encoding="utf-8"))["summary"]
    groups = [("Any known source\nrecall@5", "lenient", "recall@5"), ("Any known source\nMRR@20", "lenient", "MRR@20"),
              ("Verified papers only\nrecall@5", "strict", "recall@5"), ("Verified papers only\nMRR@20", "strict", "MRR@20")]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, (idx, col, lab) in enumerate([("v1_original", ORANGE, "Original index"), ("v2_clean", BLUE, "Cleaned, expanded index")]):
        vals = [r[f"{idx}|pipeline_rerank|{lvl}"][m] for _, lvl, m in groups]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=col, label=lab, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Retrieval of known source papers (52 queries, pipeline re-ranking)", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig3_retrieval")


def fig4() -> None:
    r = json.loads((ROOT / "benchmarks/extraction_test/results.v1.json").read_text(encoding="utf-8"))["results"]
    order = ["regex", "mistral", "llama3.1", "gemma3:27b"]
    acc = [r[m]["accuracy"] for m in order]
    lo = [r[m]["accuracy"] - r[m]["wilson95"][0] for m in order]
    hi = [r[m]["wilson95"][1] - r[m]["accuracy"] for m in order]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    y = np.arange(len(order))
    ax.errorbar(acc, y, xerr=[lo, hi], fmt="o", color=BLUE, ms=7, mec="white", mew=1.5, ecolor=BLUE, elinewidth=2, capsize=0)
    for yi, a, h in zip(y, acc, hi):
        ax.text(a + h + 0.004, yi, f"{a:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, ["Regex (pipeline)", "mistral 7B", "llama3.1 8B", "gemma3 27B (chosen)"])
    ax.set_xlim(0.75, 1.0)
    ax.set_xlabel("Exact-match accuracy (95% Wilson interval)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Resolution extraction on 203 hand-labelled passages", loc="left", fontsize=11, color=TEXT)
    save(fig, "fig4_extraction")


def fig5() -> None:
    s = json.loads((ROOT / "benchmarks/o1_runs/o1_summary.v1.json").read_text(encoding="utf-8"))
    ds = ["zheng68k", "pbmc12k", "baron"]
    metrics = [("cluster_level_accuracy", "Cluster accuracy", 0.75), ("annotation_ari", "Annotation ARI", 0.75),
               ("all_cell_accuracy", "Cell accuracy", 0.80)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, (key, title, thr) in zip(axes, metrics):
        vals = [s[d]["primary"][key] for d in ds]
        ax.barh(range(len(ds)), vals, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(v - 0.015, i, f"{v:.3f}", va="center", ha="right", fontsize=8, color="white", fontweight="bold")
        if key != "cluster_level_accuracy":
            post = [s[d]["post_hoc"]["unpruned_ari" if key == "annotation_ari" else "unpruned_cell_accuracy"] for d in ds]
            ax.plot(post, range(len(ds)), "o", ms=7, mfc="white", mec=ORANGE, mew=2, label="Post hoc: no pruning")
        ax.axvline(thr, color=TEXT2, lw=1, ls="--")
        ax.set_xlim(0, 1.05)
        ax.set_title(f"{title} (target ≥ {thr:.2f}, dashed)", loc="left", fontsize=9, color=TEXT)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ds)), ["Zheng68k", "PBMC-12k", "Baron"])
    axes[0].invert_yaxis()
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, ["Post hoc (not the verdict): SingleR without pruning"], loc="upper right", fontsize=8)
    fig.suptitle("O1: SingleR lineage annotation on the default clustering (bars: pre-registered result)",
                 x=0.0, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig5_annotation")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
