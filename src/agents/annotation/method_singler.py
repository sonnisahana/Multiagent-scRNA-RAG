# src/agents/annotation/method_singler.py — SingleR (celldex HPCA) cluster-level annotation
"""SingleR on cluster-mean log-normalised profiles against celldex HumanPrimaryCellAtlasData
(label.main), fine.tune=TRUE, prune=TRUE; pruned (low-confidence) calls are returned as
'Unknown' so the consensus does not count them.

R is called through Rscript (scripts/singler_run.R) rather than rpy2: rpy2 cannot start R on
machines without Rtools. The O1 benchmark uses the same bridge (src/benchmarks/o1_annotation.py).
Returns {} on any failure so the pipeline continues with the other methods.
"""
from __future__ import annotations

import numpy as np
from loguru import logger


def annotate_singler(adata) -> dict[str, str]:
    try:
        from src.benchmarks.o1_annotation import _singler_rscript
        raw = adata.raw.to_adata() if adata.raw is not None else adata
        if raw.n_vars < 100 or raw.n_obs < 50:
            logger.warning("SingleR skipped: matrix too small {}", raw.shape)
            return {}
        leiden = adata.obs["leiden"].astype(str).to_numpy()
        ids = sorted(set(leiden), key=lambda c: int(c) if c.isdigit() else c)
        cols = []
        for cid in ids:
            m = raw.X[leiden == cid]
            cols.append(np.asarray(m.mean(axis=0)).ravel() if hasattr(m, "toarray") else np.asarray(m).mean(axis=0))
        profiles = np.column_stack(cols).astype(np.float64)
        calls = _singler_rscript(profiles, list(map(str, raw.var_names)), ids,
                                 ["celldex", "HumanPrimaryCellAtlasData", "label.main"])
        result = {cid: ("Unknown" if c["pruned"] == "Unassigned" else c["pruned"].replace("_", " "))
                  for cid, c in calls.items()}
        logger.info("SingleR annotated {} clusters", len(result))
        return result
    except Exception as e:                       # noqa: BLE001
        logger.warning("SingleR failed ({}); returning no votes", e)
        return {}
