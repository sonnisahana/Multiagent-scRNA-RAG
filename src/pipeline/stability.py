# src/pipeline/stability.py — label-free choice of the Leiden resolution (stability selector)
"""Same criterion as control arm C2 of the journal study (src/benchmarks/journal_run.py,
c2_stability): over the grid 0.1–2.0, the resolution whose Leiden partitions agree most across
20 random 80% subsamples of the neighbour graph (mean pairwise ARI; ties -> smaller value).
Across 14 datasets it beat the default 0.7 on 12 and matched the oracle on most.

Large datasets: above MAX_CELLS the selection runs on a random MAX_CELLS-cell induced
sub-graph (seed 0) to keep the app responsive; the full data are then clustered at the chosen value."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from anndata import AnnData

MAX_CELLS = 15000
ALT_WITHIN = 0.05


def select_resolution(adata: AnnData) -> dict[str, Any]:
    from src.benchmarks.journal_run import C2_FRACTION, C2_SUBSAMPLES, GRID, c2_stability
    t = time.perf_counter()
    graph = adata
    if adata.n_obs > MAX_CELLS:
        idx = np.sort(np.random.default_rng(0).choice(adata.n_obs, MAX_CELLS, replace=False))
        graph = adata[idx].copy()
    sel = c2_stability(graph)
    scores = {float(k): float(v) for k, v in sel["grid_scores"].items()}
    best = float(sel["resolution"])
    return {"resolution": best, "method": "stability selector",
            "grid_scores": {k: round(v, 4) for k, v in scores.items()},
            "alternatives": alternatives(adata, scores, best),
            "grid": list(GRID), "subsamples": C2_SUBSAMPLES, "fraction": C2_FRACTION,
            "cells_used": int(graph.n_obs), "seconds": round(time.perf_counter() - t, 1)}


def alternatives(adata: AnnData, scores: dict[float, float], best: float, within: float = ALT_WITHIN,
                 most: int = 3) -> list[dict[str, Any]]:
    """The chosen value and other local peaks of the stability curve scoring within `within` of the
    best, each with its cluster count on the full data. Lower resolutions are always somewhat more
    stable, so a near-equal peak at a finer resolution is a reasonable alternative for the user."""
    from src.pipeline.cluster import run_leiden
    grid = sorted(scores)
    peaks = [r for i, r in enumerate(grid)
             if scores[r] >= max(scores.values()) - within
             and (i == 0 or scores[r] >= scores[grid[i - 1]]) and (i == len(grid) - 1 or scores[r] >= scores[grid[i + 1]])]
    keep = [best] + sorted((r for r in peaks if r != best), key=lambda r: -scores[r])[:most - 1]
    out = []
    for r in sorted(keep):
        n = int(run_leiden(adata.copy(), resolution=r, random_state=0).obs["leiden"].nunique())
        out.append({"resolution": r, "stability": round(scores[r], 4), "n_clusters": n, "chosen": r == best})
    return out
