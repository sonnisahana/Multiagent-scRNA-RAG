"""Offline tests for the controlled verified-RAG resolution ablation."""
from __future__ import annotations

import csv
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from anndata import AnnData

from src.benchmarks.verified_rag_resolution_ablation import (
    REPLICATE_TYPE,
    STABILITY_SCOPE,
    VerifiedResolutionSetup,
    _effective_neighbor_backend,
    _matrix_checksum,
    _summarize,
    build_shared_neighbor_graph,
    build_verified_resolution_configs,
    calculate_metrics,
    cluster_from_shared_graph,
    write_outputs,
)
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


def _recommendation(resolution=0.8, include_non_resolution=False):
    cfg = PipelineConfig(resolution=resolution, mito_pct=15.0, n_pcs=30)
    claims = [
        {
            "parameter": "resolution",
            "value": resolution,
            "pmid": "123",
            "tissue": "PBMC",
        }
    ]
    if include_non_resolution:
        claims.extend(
            [
                {
                    "parameter": "mito_pct",
                    "value": 15.0,
                    "pmid": "124",
                    "tissue": "PBMC",
                },
                {
                    "parameter": "n_pcs",
                    "value": 30,
                    "pmid": "125",
                    "tissue": "PBMC",
                },
            ]
        )
    return cfg, claims


def test_real_agents_verify_resolution_and_preserve_config_parity():
    trusted = _trusted()
    before = trusted.model_dump()
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(include_non_resolution=True),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ):
        setup = build_verified_resolution_configs(trusted, "PBMC")

    assert setup.baseline_config.resolution == 0.7
    assert setup.rag_config.resolution == 0.8
    for field, value in setup.baseline_config.model_dump().items():
        if field != "resolution":
            assert setup.rag_config.model_dump()[field] == value
    assert trusted.model_dump() == before
    assert setup.provenance["verified"] is True
    assert setup.provenance["verification_outcome"] == "verified_support"
    assert len(setup.provenance["original_proposed_claims"]) == 3
    assert {
        claim["parameter"]
        for claim in setup.provenance["excluded_non_resolution_claims"]
    } == {"mito_pct", "n_pcs"}
    assert setup.provenance["original_proposed_claims"][0]["value"] == 0.8
    assert any(e["agent"] == "parameter" for e in setup.verifier_audit)
    assert any(e["agent"] == "verifier" for e in setup.verifier_audit)


def test_rejected_resolution_retains_baseline_offline():
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(resolution=99.0),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ) as alternative:
        setup = build_verified_resolution_configs(_trusted(), "PBMC")

    assert setup.provenance["proposed_resolution"] == 99.0
    assert setup.provenance["approved_resolution"] == 0.7
    assert setup.provenance["verified"] is False
    assert setup.provenance["verification_outcome"] == "safe_default"
    assert setup.baseline_config.model_dump() == setup.rag_config.model_dump()
    alternative.assert_called_once()


def test_alternative_is_verified_without_mutating_original_proposal():
    alternative = {"value": 0.9, "pmid": "456", "tissue": "PBMC"}
    with patch(
        "src.agents.parameter_agent.recommend_parameters",
        return_value=_recommendation(resolution=99.0),
    ), patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=alternative,
    ):
        setup = build_verified_resolution_configs(_trusted(), "PBMC")

    assert setup.provenance["original_proposed_claims"][0]["value"] == 99.0
    assert setup.provenance["verified_resolution_claims"][0]["value"] == 0.9
    assert setup.provenance["approved_resolution"] == 0.9
    assert setup.provenance["verification_outcome"] == "verified_alternative"
    assert setup.provenance["citation"]["pmid"] == "456"


def _synthetic() -> AnnData:
    rng = np.random.default_rng(4)
    x_pca = np.vstack(
        [rng.normal(-3, 0.2, (20, 4)), rng.normal(3, 0.2, (20, 4))]
    )
    adata = AnnData(np.ones((40, 5), dtype=np.float32))
    adata.obsm["X_pca"] = x_pca
    adata.obs["truth"] = pd.Categorical(["a"] * 20 + ["b"] * 20)
    return adata


def test_shared_graph_and_production_leiden_wrapper_arguments():
    shared = build_shared_neighbor_graph(_synthetic(), _trusted(), seed=11)
    before = shared.obsp["connectivities"].copy()
    with patch(
        "src.benchmarks.verified_rag_resolution_ablation.run_leiden",
        side_effect=lambda adata, resolution, random_state: adata,
    ) as leiden:
        result = cluster_from_shared_graph(shared, resolution=0.8, seed=11)

    leiden.assert_called_once()
    assert leiden.call_args.kwargs == {"resolution": 0.8, "random_state": 11}
    assert result is not shared
    assert np.array_equal(result.obsm["X_pca"], shared.obsm["X_pca"])
    assert (result.obsp["connectivities"] != before).nnz == 0


def test_checksums_include_shape_and_dtype_and_backend_is_not_guessed():
    base = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert _matrix_checksum(base) == _matrix_checksum(base.copy())
    assert _matrix_checksum(base) != _matrix_checksum(base.astype(np.float64))
    assert _matrix_checksum(base) != _matrix_checksum(base.reshape(3, 2))

    shared = build_shared_neighbor_graph(_synthetic(), _trusted(), seed=11)
    assert _effective_neighbor_backend(shared) == "unknown"
    shared.uns["neighbors"]["params"]["transformer"] = "sklearn"
    assert _effective_neighbor_backend(shared) == "sklearn"


def test_summary_documents_ddof_and_paired_delta_median_and_range():
    def arm(ari):
        return {
            "ari": ari,
            "nmi": ari,
            "n_clusters": int(ari),
            "silhouette_leiden_pca": ari,
        }

    rows = [
        {"baseline": arm(1.0), "verified_rag": arm(2.0)},
        {"baseline": arm(2.0), "verified_rag": arm(5.0)},
        {"baseline": arm(4.0), "verified_rag": arm(2.0)},
    ]
    summary = _summarize(rows)

    assert summary["stability_scope"] == STABILITY_SCOPE
    assert summary["standard_deviation_ddof"] == 0
    assert summary["baseline_ari"]["std"] == np.std([1.0, 2.0, 4.0], ddof=0)
    assert summary["paired_delta_ari"] == [1.0, 3.0, -2.0]
    assert summary["paired_delta_ari_summary"] == {
        "median": 1.0,
        "range": 5.0,
        "min": -2.0,
        "max": 3.0,
    }


def test_metrics_are_correct_and_use_pca_space():
    adata = _synthetic()
    adata.obs["leiden"] = pd.Categorical(["0"] * 20 + ["1"] * 20)
    metrics = calculate_metrics(adata, "truth")

    assert metrics["ari"] == 1.0
    assert metrics["nmi"] == 1.0
    assert metrics["n_clusters"] == 2
    assert metrics["silhouette_leiden_pca"] > 0.9
    assert metrics["silhouette_undefined_reason"] is None


def test_one_cluster_silhouette_is_explicitly_undefined():
    adata = _synthetic()
    adata.obs["leiden"] = pd.Categorical(["0"] * adata.n_obs)
    metrics = calculate_metrics(adata, "truth")
    assert metrics["silhouette_leiden_pca"] is None
    assert metrics["silhouette_undefined_reason"] == "fewer_than_two_clusters"


def test_outputs_are_unique_and_contain_no_significance_claim(tmp_path):
    setup = VerifiedResolutionSetup(
        baseline_config=PipelineConfig(resolution=0.7),
        rag_config=PipelineConfig(resolution=0.8),
        provenance={
            "baseline_resolution": 0.7,
            "approved_resolution": 0.8,
        },
        verifier_audit=[],
    )
    metrics = {
        "resolution": 0.7,
        "ari": 0.5,
        "nmi": 0.6,
        "n_clusters": 3,
        "silhouette_leiden_pca": 0.2,
        "silhouette_undefined_reason": None,
    }
    rows = [
        {
            "seed": 0,
            "effective_neighbor_seed": 0,
            "effective_baseline_leiden_seed": 0,
            "effective_verified_rag_leiden_seed": 0,
            "nearest_neighbor_backend": "unknown",
            "x_pca_sha256": "pca",
            "connectivities_sha256": "connectivities",
            "distances_sha256": "distances",
            "shared_graph_checksum": "abc",
            "baseline": metrics,
            "verified_rag": {**metrics, "resolution": 0.8, "ari": 0.55},
        }
    ]
    first = write_outputs(
        tmp_path, {"significance_tests": None}, setup, rows
    )
    second = write_outputs(
        tmp_path, {"significance_tests": None}, setup, rows
    )

    assert first != second
    assert first.parent == tmp_path and second.parent == tmp_path
    result = json.loads((first / "results.json").read_text())
    assert result["summary"]["replicate_type"] == REPLICATE_TYPE
    assert "p_value" not in result["summary"]
    assert result["summary"]["standard_deviation_ddof"] == 0
    assert result["summary"]["stability_scope"] == STABILITY_SCOPE
    per_seed = result["per_seed"][0]
    assert per_seed["effective_neighbor_seed"] == 0
    assert per_seed["effective_baseline_leiden_seed"] == 0
    assert per_seed["effective_verified_rag_leiden_seed"] == 0
    assert per_seed["nearest_neighbor_backend"] == "unknown"
    assert per_seed["x_pca_sha256"] == "pca"
    assert per_seed["connectivities_sha256"] == "connectivities"
    assert per_seed["distances_sha256"] == "distances"
    with (first / "per_seed_metrics.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["effective_leiden_seed"] for row in csv_rows] == ["0", "0"]
    assert all(row["effective_neighbor_seed"] == "0" for row in csv_rows)
    assert all(row["nearest_neighbor_backend"] == "unknown" for row in csv_rows)
    assert json.loads((first / "configuration.json").read_text())[
        "baseline_resolution"
    ] == 0.7
