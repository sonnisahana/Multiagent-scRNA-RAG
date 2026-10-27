"""Offline synthetic tests for PBMC-12k dataset preparation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from src.benchmarks.pbmc12k_preparation import (
    DEFAULT_MANIFEST,
    PBMC12KPreprocessingConfig,
    load_pbmc12k_manifest,
    prepare_pbmc12k_adata,
)


GENES = [f"ENSG_TEST_{index}" for index in range(6)]
SYMBOLS = [f"GENE{index}" for index in range(6)]
SOURCE_HASH = "a" * 64


def _manifest() -> dict:
    return {
        "dataset_id": "synthetic_pbmc12k",
        "display_name": "Synthetic PBMC-12k fixture",
        "sha256": SOURCE_HASH,
        "expected_shape": [16, 6],
        "label_column": "str_labels",
        "ground_truth_columns": ["labels", "str_labels"],
        "ground_truth_uns_keys": ["cell_types"],
        "expected_labels": ["A", "B"],
        "gene_id_namespace": "synthetic Ensembl",
        "expected_mitochondrial_gene_count": 0,
        "mitochondrial_qc": {
            "available": False,
            "reason": "Synthetic fixture contains no mitochondrial genes.",
        },
    }


def _adata(labels=None) -> AnnData:
    rng = np.random.default_rng(7)
    counts = rng.poisson(3, size=(16, 6)).astype(np.float32)
    counts[:8, :3] += 5
    counts[8:, 3:] += 5
    adata = AnnData(csr_matrix(counts))
    adata.obs_names = [f"cell-{index:02d}" for index in range(16)]
    adata.var_names = GENES
    labels = labels or (["A"] * 8 + ["B"] * 8)
    adata.obs["labels"] = pd.Categorical([0 if value == "A" else 1 for value in labels])
    adata.obs["str_labels"] = pd.Categorical(labels)
    adata.obs["batch"] = pd.Categorical(["one", "two"] * 8)
    adata.uns["cell_types"] = ["A", "B"]
    adata.obsm["design"] = np.ones((16, 2), dtype=np.float32)
    return adata


def _config() -> PBMC12KPreprocessingConfig:
    return PBMC12KPreprocessingConfig(n_hvg=4, n_pcs=3, random_state=11)


def _patch_mapping(monkeypatch, mapping=None):
    mapping = mapping or dict(zip(GENES, SYMBOLS))
    monkeypatch.setattr(
        "src.benchmarks.pbmc12k_preparation.load_ensembl_to_symbol",
        lambda: mapping,
    )


def test_canonical_manifest_identifies_existing_source_without_renaming():
    manifest = load_pbmc12k_manifest(DEFAULT_MANIFEST)
    assert manifest["dataset_id"] == "pbmc12k_scvi_tools"
    assert manifest["canonical_source_path"] == "data/raw/zheng68k/zheng68k_full.h5ad"
    assert manifest["sha256"] == "791bec985097756a2e3b646d09f5a6a8b26d5891eb1d6fd0bda36d052def8386"
    assert manifest["expected_shape"] == [11990, 3346]
    assert manifest["label_column"] == "str_labels"
    assert manifest["mitochondrial_qc"]["available"] is False


def test_preprocessing_is_deterministic_and_labels_are_isolated(monkeypatch):
    _patch_mapping(monkeypatch)
    source = _adata()
    source_x = source.X.copy()
    relabeled = _adata(["B"] * 8 + ["A"] * 8)

    first = prepare_pbmc12k_adata(
        source, _manifest(), source_sha256=SOURCE_HASH, config=_config()
    )
    second = prepare_pbmc12k_adata(
        relabeled, _manifest(), source_sha256=SOURCE_HASH, config=_config()
    )

    assert np.array_equal(first.adata.obsm["X_pca"], second.adata.obsm["X_pca"])
    assert first.adata.var_names.tolist() == second.adata.var_names.tolist()
    assert "labels" not in first.adata.obs
    assert "str_labels" not in first.adata.obs
    assert "cell_types" not in first.adata.uns
    assert "design" not in first.adata.obsm
    assert first.ground_truth.tolist() == ["A"] * 8 + ["B"] * 8
    assert first.ground_truth.index.tolist() == source.obs_names.tolist()
    assert source.obs.columns.tolist() == ["labels", "str_labels", "batch"]
    assert (source.X != source_x).nnz == 0
    assert first.provenance["ground_truth_used_for_preprocessing"] is False
    assert first.provenance["ground_truth_uns_keys_removed"] == ["cell_types"]
    assert first.provenance["preexisting_obsm_keys_removed"] == ["design"]
    assert first.provenance["retained_cell_ids"] == source.obs_names.tolist()
    assert first.provenance["preprocessing"]["effective_n_hvg"] == 4
    assert first.provenance["preprocessing"]["effective_n_pcs"] == 3
    assert first.provenance["preprocessing"]["order"] == [
        "normalize_total", "log1p", "HVG", "scale", "PCA"
    ]
    assert first.provenance["mitochondrial_qc"]["available"] is False
    assert set(first.provenance["software_versions"]) >= {"scanpy", "anndata", "numpy"}


@pytest.mark.parametrize("bad_value", [-1.0, 1.5, np.nan])
def test_count_validation_rejects_invalid_matrices(monkeypatch, bad_value):
    _patch_mapping(monkeypatch)
    adata = _adata()
    adata.X = adata.X.toarray()
    adata.X[0, 0] = bad_value
    with pytest.raises(ValueError, match="count matrix|raw counts"):
        prepare_pbmc12k_adata(
            adata, _manifest(), source_sha256=SOURCE_HASH, config=_config()
        )


def test_gene_mapping_rejects_unmapped_ids(monkeypatch):
    mapping = dict(zip(GENES[:-1], SYMBOLS[:-1]))
    _patch_mapping(monkeypatch, mapping)
    with pytest.raises(ValueError, match="unmapped Ensembl IDs"):
        prepare_pbmc12k_adata(
            _adata(), _manifest(), source_sha256=SOURCE_HASH, config=_config()
        )


def test_gene_mapping_rejects_duplicate_symbols(monkeypatch):
    mapping = dict(zip(GENES, SYMBOLS))
    mapping[GENES[1]] = mapping[GENES[0]]
    _patch_mapping(monkeypatch, mapping)
    with pytest.raises(ValueError, match="duplicate symbols"):
        prepare_pbmc12k_adata(
            _adata(), _manifest(), source_sha256=SOURCE_HASH, config=_config()
        )


def test_identity_and_hash_are_validated(monkeypatch):
    _patch_mapping(monkeypatch)
    wrong_shape = _manifest()
    wrong_shape["expected_shape"] = [15, 6]
    with pytest.raises(ValueError, match="shape mismatch"):
        prepare_pbmc12k_adata(
            _adata(), wrong_shape, source_sha256=SOURCE_HASH, config=_config()
        )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_pbmc12k_adata(
            _adata(), _manifest(), source_sha256="b" * 64, config=_config()
        )
