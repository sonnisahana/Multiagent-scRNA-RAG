from __future__ import annotations

import inspect
import json
import builtins
from unittest.mock import patch

from tests.local_data import requires_local_data

import numpy as np

from src.benchmarks.pbmc12k_annotation_benchmark import (
    PREPARATION,
    UNASSIGNED,
    _map_marker,
    _map_singler,
    consensus_decision,
    generate_predictions,
    marker_family_decision,
    run_singler_cluster_profiles,
    score_frozen_predictions,
    verify_sha256_ledger,
)


@requires_local_data("benchmarks/annotation_preparation/pbmc12k_stage11b1_v1_20261028T140825Z/annotation_input.h5ad")
def test_prepared_artifact_ledger_and_frozen_shape_are_valid():
    hashes = verify_sha256_ledger(PREPARATION, "artifact_checksums.sha256")
    assert len(hashes) == 10
    assert "annotation_input.h5ad" in hashes


def test_marker_requires_two_distinct_hits_and_records_missing_markers():
    panels = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2"]}
    decision = marker_family_decision(["A1", "X"], panels, {"A1", "B1"})
    assert decision.label == UNASSIGNED
    assert decision.reason == "insufficient_marker_evidence"
    assert decision.scores == {"A": 1, "B": 0}
    assert decision.missing_markers == {"A": ["A2", "A3"], "B": ["B2"]}


def test_marker_equal_qualifying_scores_are_unassigned():
    panels = {"A": ["A1", "A2"], "B": ["B1", "B2"]}
    decision = marker_family_decision(
        ["A1", "A2", "B1", "B2"], panels, {"A1", "A2", "B1", "B2"}
    )
    assert decision.label == UNASSIGNED
    assert decision.reason == "equal_qualifying_scores"
    assert decision.margin == 0


def test_marker_unique_qualifying_winner_records_margin():
    panels = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2"]}
    decision = marker_family_decision(
        ["A1", "A2", "A3", "B1"], panels, {"A1", "A2", "A3", "B1", "B2"}
    )
    assert decision.label == "A"
    assert decision.reason == "unique_qualifying_winner"
    assert decision.margin == 2


def test_consensus_requires_two_available_agreeing_methods():
    assert consensus_decision("B cell", "B cell") == (
        "B cell", "two_distinct_method_agreement"
    )
    assert consensus_decision("B cell", "T cell") == (
        UNASSIGNED, "method_disagreement"
    )
    assert consensus_decision("B cell", UNASSIGNED) == (
        UNASSIGNED, "method_unavailable_or_unassigned"
    )


def test_taxonomy_mappings_are_exactly_the_frozen_protocol():
    protocol = json.loads((PREPARATION / "protocol.json").read_text(encoding="utf-8"))
    assert _map_marker("CD4 T cell", protocol, "fine") == "CD4 T cells"
    assert _map_marker("CD4 T cell", protocol, "coarse") == "T cell"
    assert _map_singler("T_cells", protocol, "coarse") == "T cell"
    assert _map_singler("T_cells", protocol, "fine") == UNASSIGNED
    assert _map_singler("unseen label", protocol, "coarse") == UNASSIGNED


def test_singler_dependency_failure_is_explicit_and_has_no_fallback():
    real_import = builtins.__import__

    def fail_rpy2(name, *args, **kwargs):
        if name.startswith("rpy2"):
            raise RuntimeError("offline failure")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fail_rpy2):
        rows, status = run_singler_cluster_profiles(
            np.ones((2, 1)), ["G1", "G2"], ["0"], smoke_only=True
        )
    assert rows == []
    assert status["available"] is False
    assert status["profiles_returned"] == 0
    assert status["failure"] == {"type": "RuntimeError", "message": "offline failure"}


def test_prediction_generation_cannot_load_evaluation_labels():
    prediction_source = inspect.getsource(generate_predictions)
    scoring_source = inspect.getsource(score_frozen_predictions)
    truth_load = 'preparation / "evaluation_labels.csv"'
    assert truth_load not in prediction_source
    assert truth_load in scoring_source
