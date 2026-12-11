"""Journal runner mechanics on PBMC3k (not a benchmark dataset) with a small grid."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import journal_run as jr
from src.schemas.config import PipelineConfig

PBMC3K = Path("data/raw/pbmc3k/pbmc3k_raw.h5ad")


@pytest.fixture(scope="module")
def graph():
    if not PBMC3K.exists():
        pytest.skip("local data not present (git-ignored): data/raw/pbmc3k/pbmc3k_raw.h5ad")
    import anndata as ad
    adata = ad.read_h5ad(PBMC3K)
    g, info = jr.preprocess(adata, {"apply": True, "mt": True}, PipelineConfig())
    assert info["cells_after_qc"] <= info["cells_in"] and info["genes_used"] == 2000
    assert "connectivities" in g.obsp and g.obsm["X_pca"].shape[1] == 50
    return g


def test_partitions_are_deterministic_so_arms_can_share_them(graph):
    labels = pd.Series(np.where(np.arange(graph.n_obs) % 2, "a", "b"), index=graph.obs_names)
    t1 = jr.cluster_all(graph, labels, {0.5}, seeds=(0, 1))
    t2 = jr.cluster_all(graph, labels, {0.5}, seeds=(0, 1))
    assert t1[["ari", "n_clusters"]].equals(t2[["ari", "n_clusters"]])


def test_c2_picks_a_grid_value(graph, monkeypatch):
    monkeypatch.setattr(jr, "GRID", (0.3, 1.5))
    monkeypatch.setattr(jr, "C2_SUBSAMPLES", 3)
    out = jr.c2_stability(graph)
    assert out["resolution"] in (0.3, 1.5) and set(out["grid_scores"]) == {0.3, 1.5}


def test_registry_covers_the_seven_protocol_datasets():
    assert set(jr.DATASETS) == {"zheng68k", "pbmc12k", "baron", "muraro", "paul15", "ts_lung", "ts_bone_marrow"}
    assert jr.GRID[0] == 0.1 and jr.GRID[-1] == 2.0 and len(jr.GRID) == 20 and jr.BASELINE in jr.GRID
