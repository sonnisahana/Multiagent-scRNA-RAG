"""Offline checks for the frozen Stage 11B-1 annotation preparation."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from tests.local_data import requires_local_data

from src.benchmarks.pbmc12k_annotation_preparation import (
    FROZEN_RUN,
    assert_annotation_input_is_label_isolated,
    frozen_seed0_baseline,
)


ROOT = Path(__file__).resolve().parents[2]
PREPARATION = (
    ROOT / "benchmarks/annotation_preparation/"
    "pbmc12k_stage11b1_v1_20261028T140825Z"
)


@requires_local_data("benchmarks/annotation_preparation/pbmc12k_stage11b1_v1_20261028T140825Z/annotation_input.h5ad")
def test_frozen_seed0_baseline_is_predeclared_condition():
    row = frozen_seed0_baseline(ROOT / FROZEN_RUN)
    assert row["resolution"] == 0.7
    assert row["effective_neighbor_seed"] == 0
    assert row["effective_leiden_seed"] == 0
    assert row["n_clusters"] == 12


def test_protocol_predeclares_taxonomies_and_unknown_policy():
    protocol = json.loads((PREPARATION / "protocol.json").read_text(encoding="utf-8"))
    assert len(protocol["fine_taxonomy"]["labels"]) == 9
    assert protocol["coarse_taxonomy"]["truth_mapping"]["CD4 T cells"] == "T cell"
    assert protocol["coarse_taxonomy"]["truth_mapping"]["CD8 T cells"] == "T cell"
    assert protocol["unknown_and_ambiguity_policy"]["Unknown"] == "Unassigned"
    assert protocol["marker_family_policy"]["overlap_and_kb2_independence"] is False


def test_label_isolation_guard_rejects_truth_columns():
    a = ad.AnnData(np.asarray([[1.0], [2.0]]))
    a.obs["str_labels"] = ["A", "B"]
    with pytest.raises(AssertionError, match="Ground truth leaked"):
        assert_annotation_input_is_label_isolated(a)


@requires_local_data("benchmarks/annotation_preparation/pbmc12k_stage11b1_v1_20261028T140825Z/annotation_input.h5ad")
def test_preserved_annotation_input_is_label_isolated_and_aligned():
    a = ad.read_h5ad(PREPARATION / "annotation_input.h5ad", backed="r")
    try:
        assert_annotation_input_is_label_isolated(a)
        assignments = pd.read_csv(PREPARATION / "leiden_assignments.csv", dtype=str)
        evaluation = pd.read_csv(PREPARATION / "evaluation_labels.csv", dtype=str)
        ids = list(map(str, a.obs_names))
        assert assignments["cell_id"].tolist() == ids
        assert evaluation["cell_id"].tolist() == ids
        assert assignments["leiden"].tolist() == a.obs["leiden"].astype(str).tolist()
        assert a.n_obs == 11_990
        assert a.raw.n_vars == 3_346
    finally:
        a.file.close()


def test_reconstruction_report_matches_frozen_metrics_and_checksums():
    report = json.loads(
        (PREPARATION / "reconstruction_report.json").read_text(encoding="utf-8")
    )
    assert report["exact_reconstruction"] is True
    assert report["expected"] == report["observed"]
    assert report["ground_truth"]["annotation_input_obs_truth_columns"] == []
    assert report["ground_truth"]["annotation_input_uns_truth_keys"] == []


def test_singler_preflight_does_not_claim_prediction_execution():
    report = json.loads(
        (PREPARATION / "singler_reference_preflight.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "locally_available_not_prediction_validated"
    assert report["prediction_executed"] is False
    assert report["network_download_performed"] is False
    assert report["pbmc12k_gene_overlap"]["overlap"] == 3256
