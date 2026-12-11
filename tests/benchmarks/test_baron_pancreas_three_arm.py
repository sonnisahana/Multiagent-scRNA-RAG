from __future__ import annotations

import json
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, eye

from src.benchmarks.baron_pancreas_three_arm import (
    FORBIDDEN_LABEL_COLUMNS,
    PreparedPancreas,
    _load_labels,
    _validate_raw_input,
    execute_benchmark,
    summarize,
    write_outputs,
)
from src.benchmarks.pbmc12k_three_arm import ThreeArmSetup
from src.schemas.config import PipelineConfig


def fixture():
    rng = np.random.default_rng(3)
    x = csr_matrix(np.ones((20, 4), dtype=np.int32))
    a = ad.AnnData(x)
    a.obs_names = [f"c{i}" for i in range(20)]
    a.obs["donor_id"] = ["d1"] * 10 + ["d2"] * 10
    a.obs["library_batch"] = ["l1"] * 10 + ["l2"] * 10
    a.obsm["X_pca"] = np.r_[rng.normal(-2, .1, (10, 3)), rng.normal(2, .1, (10, 3))]
    main = pd.Series(["a"] * 10 + ["b"] * 10, index=a.obs_names)
    fine = pd.Series(["a1"] * 10 + ["b1"] * 10, index=a.obs_names)
    return PreparedPancreas(a, main, fine, {})


def setup(verified=.7):
    return ThreeArmSetup(PipelineConfig(resolution=.7), PipelineConfig(resolution=.8), PipelineConfig(resolution=verified), {}, [])


def test_raw_validation_rejects_labels(monkeypatch):
    a = ad.AnnData(csr_matrix(np.ones((2, 2), dtype=np.int32)))
    a.obs["donor_id"] = "d"
    a.obs["library_batch"] = "l"
    a.obs["Assigned_cluster"] = "x"
    monkeypatch.setattr("src.benchmarks.baron_pancreas_three_arm.EXPECTED_SHAPE", (2, 2))
    with pytest.raises(ValueError, match="leaked"):
        _validate_raw_input(a)


def test_label_file_requires_exact_cell_order(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"cell_id": ["b", "a"], "Assigned_cluster": ["x", "y"], "Assigned_subcluster": ["x1", "y1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="order"):
        _load_labels(path, ["a", "b"])


def test_one_graph_paired_seeds_independent_arms_and_dual_metrics():
    prepared = fixture()
    graph_calls, leiden_calls = [], []
    def graph(source, config, seed):
        graph_calls.append(seed)
        out = source.copy(); out.obsp["connectivities"] = eye(20, format="csr"); out.obsp["distances"] = eye(20, format="csr"); return out
    def leiden(source, resolution, random_state):
        leiden_calls.append((id(source), resolution, random_state))
        source.obs["leiden"] = pd.Categorical(["0"] * 10 + ["1"] * 10)
        return source
    with patch("src.benchmarks.baron_pancreas_three_arm.build_shared_neighbor_graph", side_effect=graph), patch("src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=leiden):
        rows, assignments, diagnostics = execute_benchmark(prepared, setup(), [0, 2], silhouette_sample_size=10)
    assert graph_calls == [0]
    assert [x[2] for x in leiden_calls] == [0, 0, 0, 2, 2, 2]
    assert len({x[0] for x in leiden_calls}) == 6
    assert rows[0]["baseline"]["main_ari"] == 1
    assert rows[0]["baseline"]["fine_ari"] == 1
    for metric in ("main_ari", "main_nmi", "fine_ari", "fine_nmi", "n_clusters", "sampled_silhouette_leiden_pca"):
        assert rows[0]["baseline"][metric] == rows[0]["verified_rag"][metric]
    assert set(assignments) == {"baseline", "direct_rag", "verified_rag"}
    assert diagnostics
    assert len({r["pca_sha256"] for r in rows}) == 1
    assert not FORBIDDEN_LABEL_COLUMNS.intersection(prepared.adata.obs.columns)


def test_summary_has_paired_win_loss_ties():
    prepared = fixture()
    def graph(source, config, seed):
        out = source.copy(); out.obsp["connectivities"] = eye(20, format="csr"); out.obsp["distances"] = eye(20, format="csr"); return out
    def leiden(source, resolution, random_state):
        source.obs["leiden"] = pd.Categorical(["0"] * 10 + ["1"] * 10); return source
    with patch("src.benchmarks.baron_pancreas_three_arm.build_shared_neighbor_graph", side_effect=graph), patch("src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=leiden):
        rows, _, _ = execute_benchmark(prepared, setup(), [0], silhouette_sample_size=10)
    summary = summarize(rows)
    paired = summary["paired_differences"]["verified_rag_minus_baseline"]["main_ari"]
    assert paired["ties"] == 1 and paired["wins"] == paired["losses"] == 0


def test_immutable_outputs_and_ledger(tmp_path):
    prepared = fixture()
    row_common = {"seed": 0, "effective_neighbor_seed": 0, "pca_sha256": "p", "connectivities_sha256": "c", "distances_sha256": "d", "cell_order_sha256": "o", "nearest_neighbor_backend": "unknown", "neighbor_graph_runtime_seconds": 0., "silhouette_sampling_method": "fixed", "silhouette_sampling_seed": 0, "silhouette_sample_size": 2, "silhouette_sampled_cell_ids_sha256": "s"}
    metric = {"main_ari": 1., "main_nmi": 1., "fine_ari": 1., "fine_nmi": 1., "n_clusters": 2, "sampled_silhouette_leiden_pca": .5, "silhouette_undefined_reason": None, "silhouette_runtime_seconds": .1, "silhouette_sample_size": 2, "resolution": .7, "effective_leiden_seed": 0, "leiden_runtime_seconds": .1}
    rows = [{**row_common, **{arm: dict(metric) for arm in ("baseline", "direct_rag", "verified_rag")}}]
    manifest = {"protocol": {"version": "test"}}
    assignments = {arm: {"cell_id": list(prepared.adata.obs_names), "leiden": ["0"] * 20} for arm in ("baseline", "direct_rag", "verified_rag")}
    first = write_outputs(tmp_path, manifest, setup(), rows, assignments, [], prepared)
    second = write_outputs(tmp_path, manifest, setup(), rows, assignments, [], prepared)
    assert first != second
    assert (first / "artifact_checksums.sha256").exists()
    assert json.loads((first / "results.json").read_text())["summary"]["n_paired_leiden_seeds"] == 1
