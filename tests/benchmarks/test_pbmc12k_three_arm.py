"""Offline deterministic tests for the PBMC-12k controlled three-arm benchmark."""
from __future__ import annotations

import csv
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import eye

from src.benchmarks.pbmc12k_three_arm import (
    ARMS,
    DIRECT_FALLBACK_POLICY,
    EXPERIMENT_PROTOCOL_VERSION,
    FIXED_NEIGHBOR_SEED,
    SILHOUETTE_SAMPLING_METHOD,
    STABILITY_SCOPE,
    ThreeArmSetup,
    build_three_arm_configs,
    calculate_metrics,
    cluster_three_arms,
    execute_prepared_benchmark,
    summarize,
    run_pbmc12k_three_arm_benchmark,
    select_silhouette_cell_ids,
    write_outputs,
)
from src.benchmarks.pbmc12k_preparation import PreparedPBMC12K
from src.schemas.config import PipelineConfig


def _trusted() -> PipelineConfig:
    return PipelineConfig(
        min_genes=321,
        min_cells=7,
        mito_pct=9.0,
        target_sum=20_000,
        n_hvg=1234,
        n_pcs=4,
        n_top_markers=17,
        use_harmony=True,
        batch_key="batch",
        random_state=17,
        resolution=0.7,
    )


def _recommendation(resolution=0.8, include_resolution=True):
    config = PipelineConfig(resolution=resolution, n_pcs=30, mito_pct=15.0)
    claims = []
    if include_resolution:
        claims.append(
            {"parameter": "resolution", "value": resolution, "pmid": "123", "tissue": "PBMC"}
        )
    claims.append(
        {"parameter": "n_pcs", "value": 30, "pmid": "124", "tissue": "PBMC"}
    )
    return config, claims


def _assert_non_resolution_parity(setup):
    baseline = setup.baseline_config.model_dump()
    for config in (setup.direct_rag_config, setup.verified_rag_config):
        for field, value in baseline.items():
            if field != "resolution":
                assert config.model_dump()[field] == value


def test_real_agents_supply_direct_and_verified_resolution_with_arm_parity():
    trusted = _trusted()
    before = trusted.model_dump()
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ) as alternative:
        setup = build_three_arm_configs(trusted)

    assert setup.baseline_config.resolution == 0.7
    assert setup.direct_rag_config.resolution == 0.8
    assert setup.verified_rag_config.resolution == 0.8
    assert setup.provenance["direct_resolution_status"] == "accepted_direct_proposal"
    assert setup.provenance["verification_outcome"] == "verified_support"
    assert {c["parameter"] for c in setup.provenance["full_original_rag_claims"]} == {"resolution", "n_pcs"}
    assert [c["parameter"] for c in setup.provenance["excluded_non_resolution_claims"]] == ["n_pcs"]
    _assert_non_resolution_parity(setup)
    assert trusted.model_dump() == before
    alternative.assert_not_called()


def test_missing_direct_resolution_uses_explicit_trusted_fallback():
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(include_resolution=False),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ):
        setup = build_three_arm_configs(_trusted())

    assert setup.direct_rag_config.resolution == 0.7
    assert setup.verified_rag_config.resolution == 0.7
    assert setup.provenance["direct_proposed_resolution"] is None
    assert setup.provenance["direct_resolution_status"] == "fallback_missing_resolution_claim"
    assert setup.provenance["direct_failure_reasons"] == ["missing_resolution_claim"]
    assert setup.provenance["direct_fallback_policy"] == DIRECT_FALLBACK_POLICY


def test_invalid_direct_proposal_falls_back_but_verifier_can_replace_it():
    alternative_value = {"value": 0.9, "pmid": "456", "tissue": "PBMC"}
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(resolution=99.0),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=alternative_value,
    ) as alternative:
        setup = build_three_arm_configs(_trusted())

    assert setup.provenance["direct_proposed_resolution"] == 99.0
    assert setup.direct_rag_config.resolution == 0.7
    assert setup.provenance["direct_resolution_status"] == "fallback_invalid_resolution_claim"
    assert "outside_predeclared_range_0_to_3" in setup.provenance["direct_failure_reasons"]
    assert setup.verified_rag_config.resolution == 0.9
    assert setup.provenance["verification_outcome"] == "verified_alternative"
    assert setup.provenance["full_original_rag_claims"][0]["value"] == 99.0
    alternative.assert_called_once()
    _assert_non_resolution_parity(setup)


def _cluster_fixture() -> tuple[AnnData, pd.Series]:
    rng = np.random.default_rng(4)
    pca = np.vstack([rng.normal(-3, 0.2, (10, 3)), rng.normal(3, 0.2, (10, 3))])
    adata = AnnData(np.ones((20, 3), dtype=np.float32))
    adata.obs_names = [f"cell-{i}" for i in range(20)]
    adata.obsm["X_pca"] = pca
    truth = pd.Series(["a"] * 10 + ["b"] * 10, index=adata.obs_names, name="truth")
    return adata, truth


def test_metrics_use_external_truth_and_pca_space():
    adata, truth = _cluster_fixture()
    adata.obs["leiden"] = pd.Categorical(["0"] * 10 + ["1"] * 10)
    sample_ids = list(map(str, adata.obs_names[:12]))
    metrics = calculate_metrics(adata, truth, silhouette_cell_ids=sample_ids)
    assert metrics["ari"] == 1.0
    assert metrics["nmi"] == 1.0
    assert metrics["n_clusters"] == 2
    assert metrics["sampled_silhouette_leiden_pca"] > 0.9
    assert metrics["silhouette_sample_size"] == 12
    assert metrics["silhouette_runtime_seconds"] >= 0.0
    assert "truth" not in adata.obs


def test_metrics_reject_misaligned_ground_truth():
    adata, truth = _cluster_fixture()
    adata.obs["leiden"] = pd.Categorical(["0"] * 10 + ["1"] * 10)
    with pytest.raises(ValueError, match="cell order"):
        calculate_metrics(adata, truth.iloc[::-1], silhouette_cell_ids=adata.obs_names[:10])


def _setup() -> ThreeArmSetup:
    return ThreeArmSetup(
        baseline_config=PipelineConfig(resolution=0.7),
        direct_rag_config=PipelineConfig(resolution=0.8),
        verified_rag_config=PipelineConfig(resolution=0.9),
        provenance={"direct_fallback_policy": DIRECT_FALLBACK_POLICY},
        verifier_audit=[],
    )


def test_seed_forwarding_and_independent_graph_copies():
    shared, _ = _cluster_fixture()
    shared.obsp["connectivities"] = eye(shared.n_obs, format="csr")
    shared.obsp["distances"] = eye(shared.n_obs, format="csr")
    original_connectivities = shared.obsp["connectivities"].copy()
    seen = []

    def fake_leiden(adata, resolution, random_state):
        seen.append((id(adata), resolution, random_state))
        adata.obs["leiden"] = pd.Categorical(["0"] * 10 + ["1"] * 10)
        return adata

    with patch("src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=fake_leiden):
        clustered = cluster_three_arms(shared, _setup(), seed=13)

    assert [item[1:] for item in seen] == [(0.7, 13), (0.8, 13), (0.9, 13)]
    assert len({item[0] for item in seen}) == 3
    assert all(clustered[arm] is not shared for arm in ARMS)
    assert (shared.obsp["connectivities"] != original_connectivities).nnz == 0


def test_execute_rejects_label_leakage_before_graph_construction():
    adata, truth = _cluster_fixture()
    adata.obs["str_labels"] = truth.values
    prepared = PreparedPBMC12K(adata, truth, {"input_sha256": "abc"})
    with pytest.raises(AssertionError, match="leaked"):
        execute_prepared_benchmark(prepared, _setup(), [0])


def test_fixed_silhouette_sample_is_deterministic():
    ids = [f"cell-{i}" for i in range(2500)]
    first, first_hash = select_silhouette_cell_ids(ids)
    second, second_hash = select_silhouette_cell_ids(ids)
    assert first == second
    assert first_hash == second_hash
    assert len(first) == 2000
    assert len(set(first)) == 2000


def test_execute_builds_one_fixed_graph_and_varies_only_leiden_seed():
    adata, truth = _cluster_fixture()
    prepared = PreparedPBMC12K(adata, truth, {"input_sha256": "abc"})
    graph_calls = []
    leiden_calls = []

    def fake_graph(source, config, seed):
        graph_calls.append(seed)
        result = source.copy()
        result.obsp["connectivities"] = eye(result.n_obs, format="csr")
        result.obsp["distances"] = eye(result.n_obs, format="csr")
        return result

    def fake_leiden(source, resolution, random_state):
        leiden_calls.append((id(source), resolution, random_state))
        source.obs["leiden"] = pd.Categorical(
            [str((i + random_state) % 2) for i in range(source.n_obs)]
        )
        return source

    with patch(
        "src.benchmarks.pbmc12k_three_arm.build_shared_neighbor_graph",
        side_effect=fake_graph,
    ), patch(
        "src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=fake_leiden
    ):
        rows = execute_prepared_benchmark(
            prepared, _setup(), [2, 7, 11], silhouette_sample_size=10
        )

    assert graph_calls == [0]
    assert [call[2] for call in leiden_calls] == [2] * 3 + [7] * 3 + [11] * 3
    assert len({call[0] for call in leiden_calls}) == 9
    assert {row["effective_neighbor_seed"] for row in rows} == {0}
    assert len({row["pca_sha256"] for row in rows}) == 1
    assert len({row["connectivities_sha256"] for row in rows}) == 1
    assert len({row["distances_sha256"] for row in rows}) == 1
    assert len({row["silhouette_sampled_cell_ids_sha256"] for row in rows}) == 1
    assert all(row["silhouette_sample_size"] == 10 for row in rows)
    for row in rows:
        for arm in ARMS:
            assert row[arm]["effective_leiden_seed"] == row["seed"]
            assert row[arm]["leiden_runtime_seconds"] >= 0.0
            assert row[arm]["silhouette_runtime_seconds"] >= 0.0


def test_baseline_and_verified_match_at_same_resolution_and_seed():
    adata, truth = _cluster_fixture()
    prepared = PreparedPBMC12K(adata, truth, {"input_sha256": "abc"})
    setup = ThreeArmSetup(
        baseline_config=PipelineConfig(resolution=0.7),
        direct_rag_config=PipelineConfig(resolution=0.8),
        verified_rag_config=PipelineConfig(resolution=0.7),
        provenance={},
        verifier_audit=[],
    )

    def fake_graph(source, config, seed):
        result = source.copy()
        result.obsp["connectivities"] = eye(result.n_obs, format="csr")
        result.obsp["distances"] = eye(result.n_obs, format="csr")
        return result

    def fake_leiden(source, resolution, random_state):
        offset = int(round(resolution * 10)) + random_state
        source.obs["leiden"] = pd.Categorical(
            [str((i + offset) % 2) for i in range(source.n_obs)]
        )
        return source

    with patch(
        "src.benchmarks.pbmc12k_three_arm.build_shared_neighbor_graph",
        side_effect=fake_graph,
    ), patch(
        "src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=fake_leiden
    ):
        rows = execute_prepared_benchmark(
            prepared, setup, [0, 1], silhouette_sample_size=10
        )

    for row in rows:
        for metric in ("ari", "nmi", "n_clusters", "sampled_silhouette_leiden_pca"):
            assert row["baseline"][metric] == row["verified_rag"][metric]


def test_execute_detects_arm_representation_or_cell_order_mutation():
    adata, truth = _cluster_fixture()
    prepared = PreparedPBMC12K(adata, truth, {"input_sha256": "abc"})

    def fake_graph(source, config, seed):
        result = source.copy()
        result.obsp["connectivities"] = eye(result.n_obs, format="csr")
        result.obsp["distances"] = eye(result.n_obs, format="csr")
        return result

    def mutating_leiden(source, resolution, random_state):
        source.obsm["X_pca"][0, 0] += 1
        source.obs["leiden"] = pd.Categorical(["0"] * source.n_obs)
        return source

    with patch(
        "src.benchmarks.pbmc12k_three_arm.build_shared_neighbor_graph",
        side_effect=fake_graph,
    ), patch(
        "src.benchmarks.pbmc12k_three_arm.run_leiden", side_effect=mutating_leiden
    ), pytest.raises(AssertionError, match="changed the shared PCA"):
        execute_prepared_benchmark(
            prepared, _setup(), [0], silhouette_sample_size=10
        )


def test_v2_manifest_records_fixed_seeds_sampling_and_runtimes(tmp_path):
    adata, truth = _cluster_fixture()
    prepared = PreparedPBMC12K(
        adata,
        truth,
        {
            "input_sha256": "input",
            "software_versions": {"scanpy": "test"},
        },
    )
    captured = {}

    def fake_write(output_root, manifest, setup, rows, ground_truth):
        captured["manifest"] = manifest
        return tmp_path / "not-written"

    with patch(
        "src.benchmarks.pbmc12k_three_arm.load_and_prepare_pbmc12k",
        return_value=prepared,
    ) as loader, patch(
        "src.benchmarks.pbmc12k_three_arm.build_three_arm_configs",
        return_value=_setup(),
    ), patch(
        "src.benchmarks.pbmc12k_three_arm.execute_prepared_benchmark",
        return_value=[_rows()[0]],
    ), patch(
        "src.benchmarks.pbmc12k_three_arm.write_outputs", side_effect=fake_write
    ):
        run_pbmc12k_three_arm_benchmark(
            output_root=tmp_path,
            trusted_config=PipelineConfig(random_state=99),
        )

    preparation_config = loader.call_args.kwargs["config"]
    assert preparation_config.random_state == 0
    manifest = captured["manifest"]
    assert manifest["experiment_protocol_version"] == "2.0"
    assert manifest["stability_scope"] == STABILITY_SCOPE
    assert manifest["fixed_preprocessing_pca_seed"] == 0
    assert manifest["fixed_neighbor_seed"] == 0
    assert manifest["variable_leiden_seeds"] == [0]
    assert manifest["silhouette_protocol"]["metric"] == "sampled_silhouette_leiden_pca"
    assert manifest["silhouette_protocol"]["historical_metric_comparability"] == "not_comparable_to_full_data_exact_silhouette"
    runtime = manifest["runtime_provenance"]
    assert runtime["dataset_load_validation_preprocessing_pca_runtime_seconds"] >= 0
    assert runtime["neighbor_graph_construction_runtime_seconds"] >= 0
    assert runtime["total_benchmark_runtime_seconds"] >= 0


def _metric(value, resolution, seed):
    return {
        "ari": value,
        "nmi": value,
        "n_clusters": int(value * 10),
        "sampled_silhouette_leiden_pca": value,
        "silhouette_undefined_reason": None,
        "silhouette_runtime_seconds": 0.01,
        "silhouette_sample_size": 10,
        "leiden_runtime_seconds": 0.02,
        "resolution": resolution,
        "effective_leiden_seed": seed,
    }


def _rows():
    rows = []
    for seed, values in enumerate(((0.4, 0.5, 0.6), (0.5, 0.7, 0.6))):
        rows.append(
            {
                "seed": seed,
                "effective_neighbor_seed": FIXED_NEIGHBOR_SEED,
                "nearest_neighbor_backend": "unknown",
                "pca_sha256": "pca",
                "connectivities_sha256": "conn",
                "distances_sha256": "dist",
                "cell_order_sha256": "cells",
                "neighbor_graph_runtime_seconds": 0.03,
                "silhouette_sampling_method": SILHOUETTE_SAMPLING_METHOD,
                "silhouette_sampling_seed": 0,
                "silhouette_sample_size": 10,
                "silhouette_sampled_cell_ids_sha256": "sample",
                "baseline": _metric(values[0], 0.7, seed),
                "direct_rag": _metric(values[1], 0.8, seed),
                "verified_rag": _metric(values[2], 0.9, seed),
            }
        )
    return rows


def test_summary_reports_all_arms_and_paired_differences():
    summary = summarize(_rows())
    assert summary["independent_biological_replicates"] is False
    assert summary["standard_deviation_ddof"] == 0
    assert summary["baseline_ari"]["mean"] == pytest.approx(0.45)
    assert summary["direct_rag_ari"]["std"] == pytest.approx(np.std([0.5, 0.7], ddof=0))
    assert summary["paired_direct_rag_minus_baseline_ari"] == pytest.approx([0.1, 0.2])
    paired = summary["paired_verified_rag_minus_direct_rag_ari_summary"]
    assert paired["median"] == pytest.approx(0.0)
    assert paired["range"] == pytest.approx(0.2)


def test_outputs_are_immutable_and_machine_readable(tmp_path):
    manifest = {
        "experiment": "test",
        "experiment_protocol_version": EXPERIMENT_PROTOCOL_VERSION,
        "stability_scope": STABILITY_SCOPE,
        "input_sha256": "input",
        "preparation_provenance_sha256": "prep",
    }
    historical = tmp_path / "pbmc12k_three_arm_historical"
    historical.mkdir()
    sentinel = historical / "results.json"
    sentinel.write_text("historical", encoding="utf-8")
    _, truth = _cluster_fixture()
    first = write_outputs(tmp_path, manifest, _setup(), _rows(), truth)
    before = sentinel.read_bytes()
    second = write_outputs(tmp_path, manifest, _setup(), _rows(), truth)
    assert first != second
    assert first.name.startswith("pbmc12k_three_arm_v2_")
    assert second.name.startswith("pbmc12k_three_arm_v2_")
    assert sentinel.read_bytes() == before
    assert json.loads((first / "experiment_manifest.json").read_text())["input_sha256"] == "input"
    results = json.loads((first / "results.json").read_text())
    assert len(results["per_seed"]) == 2
    assert "paired_verified_rag_minus_baseline_ari" in results["summary"]
    with (first / "per_seed_metrics.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 6
    assert [row["arm"] for row in csv_rows[:3]] == list(ARMS)
    assert "sampled_silhouette_leiden_pca" in csv_rows[0]
    assert "silhouette_leiden_pca" not in csv_rows[0]
    assert all(float(row["leiden_runtime_seconds"]) >= 0 for row in csv_rows)
    assert all(float(row["silhouette_runtime_seconds"]) >= 0 for row in csv_rows)
    truth_rows = pd.read_csv(first / "ground_truth_labels.csv")
    assert truth_rows.columns.tolist() == ["cell_id", "ground_truth_label"]
    assert len(truth_rows) == 20


def test_harmony_cannot_be_silently_ignored():
    with pytest.raises(ValueError, match="does not apply Harmony"):
        run_pbmc12k_three_arm_benchmark(
            trusted_config=PipelineConfig(use_harmony=True, batch_key="batch")
        )
