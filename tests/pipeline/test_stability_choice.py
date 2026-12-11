"""Data-driven resolution (app): stability selection, user override, alternatives."""
from src.pipeline import stability
from src.pipeline.runner import run_analysis
from tests.pipeline.test_runner import _small_cfg, _synthetic


def test_stability_mode_chooses_a_grid_value_and_records_it(monkeypatch):
    monkeypatch.setattr(stability, "MAX_CELLS", 120)          # also exercises the large-data sub-graph path
    cfg = _small_cfg(resolution_mode="stability")
    adata = run_analysis(_synthetic(), cfg)
    sel = adata.uns["resolution_selection"]
    assert sel["method"] == "stability selector" and sel["cells_used"] == 120
    assert cfg.resolution == sel["resolution"] and 0.1 <= sel["resolution"] <= 2.0
    assert sel["replaced"] == 0.7 and len(sel["grid_scores"]) == 20
    assert sum(a["chosen"] for a in sel["alternatives"]) == 1


def test_user_mode_clusters_at_the_user_value():
    cfg = _small_cfg(resolution_mode="user", user_resolution=1.3)
    adata = run_analysis(_synthetic(), cfg)
    assert cfg.resolution == 1.3
    assert adata.uns["resolution_selection"]["method"] == "chosen by user"


def test_fixed_mode_is_unchanged():
    cfg = _small_cfg()
    adata = run_analysis(_synthetic(), cfg)
    assert cfg.resolution == 0.7 and "resolution_selection" not in adata.uns


def test_alternatives_are_near_best_local_peaks(monkeypatch):
    scores = {0.1: 0.99, 0.2: 0.90, 0.3: 0.80, 0.4: 0.90, 0.5: 0.965, 0.6: 0.95, 0.7: 0.80, 0.8: 0.946, 0.9: 0.90}

    class _Fake:
        def __init__(self, r):
            import pandas as pd
            self.obs = {"leiden": pd.Series([str(i) for i in range(int(r * 10))])}

    monkeypatch.setattr("src.pipeline.cluster.run_leiden", lambda a, resolution, random_state: _Fake(resolution))

    class _A:
        def copy(self):
            return self
    alts = stability.alternatives(_A(), scores, 0.1)
    assert [a["resolution"] for a in alts] == [0.1, 0.5, 0.8]        # 0.6 is not a peak; 0.4 is not near best
    assert [a["n_clusters"] for a in alts] == [1, 5, 8]
