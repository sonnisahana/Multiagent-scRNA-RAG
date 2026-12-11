"""Reconstruct and preserve the frozen PBMC-12k seed-0 annotation input.

This module performs no cell-type annotation and no annotation scoring. Ground
truth remains external and is used only for the required clustering
reproducibility comparison against the frozen v2 benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.benchmarks.pbmc12k_preparation import (
    PBMC12KPreprocessingConfig,
    load_and_prepare_pbmc12k,
)
from src.benchmarks.pbmc12k_three_arm import (
    FIXED_NEIGHBOR_SEED,
    FIXED_PREPROCESSING_SEED,
    _json_sha256,
    build_shared_neighbor_graph,
)
from src.benchmarks.verified_rag_resolution_ablation import _matrix_checksum
from src.pipeline.cluster import run_leiden
from src.schemas.config import PipelineConfig


FROZEN_RUN = Path(
    "benchmarks/controlled_runs/"
    "pbmc12k_three_arm_v2_20261027T191910Z_1bee0c33"
)
BASELINE_RESOLUTION = 0.7
LEIDEN_SEED = 0
TRUTH_COLUMNS = ("labels", "str_labels")
TRUTH_UNS_KEYS = ("cell_types",)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_seed0_baseline(run_dir: Path = FROZEN_RUN) -> dict[str, Any]:
    with (run_dir / "per_seed_metrics.csv").open(newline="", encoding="utf-8") as handle:
        matches = [
            row for row in csv.DictReader(handle)
            if row["seed"] == "0" and row["arm"] == "baseline"
        ]
    if len(matches) != 1:
        raise ValueError("Frozen run must contain exactly one seed-0 baseline row")
    row = matches[0]
    return {
        "ari": float(row["ari"]),
        "nmi": float(row["nmi"]),
        "n_clusters": int(row["n_clusters"]),
        "pca_sha256": row["pca_sha256"],
        "connectivities_sha256": row["connectivities_sha256"],
        "distances_sha256": row["distances_sha256"],
        "cell_order_sha256": row["cell_order_sha256"],
        "resolution": float(row["resolution"]),
        "effective_neighbor_seed": int(row["effective_neighbor_seed"]),
        "effective_leiden_seed": int(row["effective_leiden_seed"]),
    }


def assert_annotation_input_is_label_isolated(adata) -> None:
    leaked_obs = sorted(set(TRUTH_COLUMNS) & set(adata.obs.columns))
    leaked_uns = sorted(set(TRUTH_UNS_KEYS) & set(adata.uns.keys()))
    if leaked_obs or leaked_uns:
        raise AssertionError(
            f"Ground truth leaked into annotation input: obs={leaked_obs}, uns={leaked_uns}"
        )


def reconstruct(output_dir: str | Path, *, run_dir: str | Path = FROZEN_RUN) -> Path:
    output = Path(output_dir)
    protocol_path = output / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError("A frozen protocol.json must exist before reconstruction")
    reserved = [
        output / "annotation_input.h5ad", output / "leiden_assignments.csv",
        output / "evaluation_labels.csv", output / "reconstruction_report.json",
    ]
    if any(path.exists() for path in reserved):
        raise FileExistsError("Stage 11B-1 reconstruction outputs already exist")

    run_dir = Path(run_dir)
    expected = frozen_seed0_baseline(run_dir)
    if expected["resolution"] != BASELINE_RESOLUTION:
        raise AssertionError("Frozen baseline resolution is not 0.7")
    if expected["effective_neighbor_seed"] != FIXED_NEIGHBOR_SEED:
        raise AssertionError("Frozen neighbor seed differs from the v2 fixed seed")
    if expected["effective_leiden_seed"] != LEIDEN_SEED:
        raise AssertionError("Frozen Leiden seed differs from the predeclared seed")

    frozen_manifest = json.loads((run_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
    baseline_payload = frozen_manifest["rag_and_verifier"]["baseline_config"]
    config = PipelineConfig.model_validate(baseline_payload)
    if config.resolution != BASELINE_RESOLUTION or config.random_state != FIXED_PREPROCESSING_SEED:
        raise AssertionError("Frozen baseline configuration conflicts with Stage 11B-1")

    prep_config = PBMC12KPreprocessingConfig(
        target_sum=config.target_sum,
        n_hvg=config.n_hvg,
        n_pcs=config.n_pcs,
        random_state=FIXED_PREPROCESSING_SEED,
    )
    prepared = load_and_prepare_pbmc12k(config=prep_config)
    assert_annotation_input_is_label_isolated(prepared.adata)
    if not prepared.ground_truth.index.equals(prepared.adata.obs_names):
        raise AssertionError("External truth order does not match annotation-input cells")

    pca_sha256 = _matrix_checksum(prepared.adata.obsm["X_pca"])
    clustered = build_shared_neighbor_graph(prepared.adata, config, FIXED_NEIGHBOR_SEED)
    connectivities_sha256 = _matrix_checksum(clustered.obsp["connectivities"])
    distances_sha256 = _matrix_checksum(clustered.obsp["distances"])
    clustered = run_leiden(
        clustered, resolution=BASELINE_RESOLUTION, random_state=LEIDEN_SEED
    )
    assert_annotation_input_is_label_isolated(clustered)

    predicted = clustered.obs["leiden"].astype(str)
    truth = prepared.ground_truth.astype(str)
    observed = {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
        "n_clusters": int(predicted.nunique()),
        "pca_sha256": pca_sha256,
        "connectivities_sha256": connectivities_sha256,
        "distances_sha256": distances_sha256,
        "cell_order_sha256": _json_sha256(list(map(str, clustered.obs_names))),
        "resolution": BASELINE_RESOLUTION,
        "effective_neighbor_seed": FIXED_NEIGHBOR_SEED,
        "effective_leiden_seed": LEIDEN_SEED,
    }
    for metric in ("ari", "nmi"):
        if not np.isclose(observed[metric], expected[metric], rtol=0.0, atol=1e-12):
            raise AssertionError(
                f"Frozen {metric} mismatch: {observed[metric]} != {expected[metric]}"
            )
    for field in (
        "n_clusters", "pca_sha256", "connectivities_sha256",
        "distances_sha256", "cell_order_sha256",
    ):
        if observed[field] != expected[field]:
            raise AssertionError(
                f"Frozen {field} mismatch: {observed[field]} != {expected[field]}"
            )

    pd.DataFrame({
        "cell_id": list(map(str, clustered.obs_names)),
        "leiden": predicted.tolist(),
    }).to_csv(output / "leiden_assignments.csv", index=False)
    pd.DataFrame({
        "cell_id": list(map(str, truth.index)),
        "ground_truth_label": truth.tolist(),
    }).to_csv(output / "evaluation_labels.csv", index=False)

    # This is the annotation input, not a copy of the source count dataset:
    # scaled HVGs, fixed PCA/graph/Leiden, plus full log-normalized .raw genes.
    clustered.write_h5ad(output / "annotation_input.h5ad", compression="gzip")
    reopened_truth_fields = sorted(
        set(TRUTH_COLUMNS) & set(clustered.obs.columns)
    )
    report = {
        "stage": "11B-1",
        "protocol_sha256": sha256_file(protocol_path),
        "frozen_run": str(run_dir),
        "expected": expected,
        "observed": observed,
        "exact_reconstruction": True,
        "ground_truth": {
            "physically_separate": True,
            "annotation_input_obs_truth_columns": reopened_truth_fields,
            "annotation_input_uns_truth_keys": sorted(
                set(TRUTH_UNS_KEYS) & set(clustered.uns.keys())
            ),
            "used_for_annotation_or_marker_thresholds": False,
            "used_only_for_clustering_reconstruction_metrics": True,
        },
        "annotation_input": {
            "n_cells": int(clustered.n_obs),
            "hvg_matrix_genes": int(clustered.n_vars),
            "log_normalized_raw_genes": int(clustered.raw.n_vars),
            "x_sha256": _matrix_checksum(clustered.X),
            "raw_x_sha256": _matrix_checksum(clustered.raw.X),
            "pca_sha256": pca_sha256,
            "connectivities_sha256": connectivities_sha256,
            "distances_sha256": distances_sha256,
        },
        "files": {},
    }
    (output / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--frozen-run", default=str(FROZEN_RUN))
    args = parser.parse_args()
    print(reconstruct(args.output_dir, run_dir=args.frozen_run))


if __name__ == "__main__":
    main()
