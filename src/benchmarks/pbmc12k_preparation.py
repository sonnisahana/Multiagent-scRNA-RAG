"""Strict, label-isolated preparation for the canonical PBMC-12k benchmark.

This module prepares a shared PCA representation for future controlled
clustering experiments. It does not cluster cells or modify the source H5AD.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse

from src.pipeline.gene_ids import load_ensembl_to_symbol


DEFAULT_MANIFEST = Path("benchmarks/manifests/pbmc12k.json")


@dataclass(frozen=True)
class PBMC12KPreprocessingConfig:
    """Predeclared preprocessing settings; none depend on reference labels."""

    target_sum: float = 10_000.0
    n_hvg: int = 2_000
    hvg_flavor: str = "seurat"
    scale_max_value: float = 10.0
    n_pcs: int = 50
    random_state: int = 0


@dataclass(frozen=True)
class PreparedPBMC12K:
    adata: ad.AnnData
    ground_truth: pd.Series
    provenance: dict[str, Any]


def load_pbmc12k_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest_path = Path(path)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identifier_sha256(values) -> str:
    payload = "\n".join(map(str, values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _software_versions() -> dict[str, str]:
    result = {}
    for package in ("anndata", "numpy", "pandas", "scanpy", "scipy", "scikit-learn"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unknown"
    return result


def _validate_counts(adata: ad.AnnData) -> None:
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("PBMC-12k count matrix must be non-empty")
    values = adata.X.data if issparse(adata.X) else np.asarray(adata.X).ravel()
    if not np.isfinite(values).all():
        raise ValueError("PBMC-12k count matrix contains NaN or infinite values")
    if (values < 0).any():
        raise ValueError("PBMC-12k count matrix contains negative values")
    if not np.allclose(values, np.rint(values)):
        raise ValueError("PBMC-12k matrix is not integer-valued raw counts")


def _validate_identity(adata: ad.AnnData, manifest: dict[str, Any]) -> None:
    expected_shape = tuple(manifest["expected_shape"])
    if adata.shape != expected_shape:
        raise ValueError(f"PBMC-12k shape mismatch: {adata.shape} != {expected_shape}")
    label_key = manifest["label_column"]
    if label_key not in adata.obs:
        raise ValueError(f"PBMC-12k label column is missing: {label_key}")
    if adata.obs[label_key].isna().any():
        raise ValueError(f"PBMC-12k label column contains missing values: {label_key}")
    observed = set(map(str, adata.obs[label_key].unique()))
    expected = set(map(str, manifest["expected_labels"]))
    if observed != expected:
        raise ValueError(f"PBMC-12k label set mismatch: {sorted(observed)}")
    if not all(str(gene).startswith("ENSG") for gene in adata.var_names):
        raise ValueError("PBMC-12k var_names must contain Ensembl gene IDs")
    _validate_counts(adata)


def prepare_pbmc12k_adata(
    adata: ad.AnnData,
    manifest: dict[str, Any],
    *,
    source_sha256: str,
    config: PBMC12KPreprocessingConfig = PBMC12KPreprocessingConfig(),
) -> PreparedPBMC12K:
    """Validate and prepare a copy while keeping truth labels out of analysis."""
    _validate_identity(adata, manifest)
    expected_hash = str(manifest["sha256"]).lower()
    if source_sha256.lower() != expected_hash:
        raise ValueError(
            f"PBMC-12k SHA-256 mismatch: {source_sha256.lower()} != {expected_hash}"
        )

    input_cell_ids = list(map(str, adata.obs_names))
    label_key = manifest["label_column"]
    ground_truth = adata.obs[label_key].astype(str).copy()
    ground_truth.name = label_key

    # Work only on a copy and remove every declared truth representation before
    # any feature selection or dimensionality reduction.
    work = adata.copy()
    truth_columns = list(manifest["ground_truth_columns"])
    work.obs.drop(
        columns=[column for column in truth_columns if column in work.obs],
        inplace=True,
    )
    if any(column in work.obs for column in truth_columns):
        raise AssertionError("Ground-truth columns remain in clustering AnnData")
    truth_uns_keys = list(manifest.get("ground_truth_uns_keys", []))
    for key in truth_uns_keys:
        work.uns.pop(key, None)
    removed_obsm_keys = list(work.obsm.keys())
    for key in removed_obsm_keys:
        del work.obsm[key]

    mapping = load_ensembl_to_symbol()
    ensembl_ids = list(map(str, work.var_names))
    unmapped = [gene for gene in ensembl_ids if gene not in mapping]
    if unmapped:
        raise ValueError(
            f"PBMC-12k contains {len(unmapped)} unmapped Ensembl IDs; "
            f"examples: {unmapped[:5]}"
        )
    symbols = [mapping[gene] for gene in ensembl_ids]
    duplicates = pd.Index(symbols)[pd.Index(symbols).duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(
            f"PBMC-12k gene mapping creates duplicate symbols: {duplicates[:5]}"
        )
    work.var["ensembl_id"] = ensembl_ids
    work.var_names = pd.Index(symbols)

    mitochondrial_gene_count = int(
        work.var_names.str.upper().str.startswith("MT-").sum()
    )
    expected_mito = int(manifest["expected_mitochondrial_gene_count"])
    if mitochondrial_gene_count != expected_mito:
        raise ValueError(
            "PBMC-12k mitochondrial-gene count mismatch: "
            f"{mitochondrial_gene_count} != {expected_mito}"
        )

    sc.pp.normalize_total(work, target_sum=config.target_sum)
    sc.pp.log1p(work)
    work.raw = work
    n_hvg = min(config.n_hvg, work.n_vars)
    sc.pp.highly_variable_genes(
        work, n_top_genes=n_hvg, flavor=config.hvg_flavor
    )
    work = work[:, work.var["highly_variable"]].copy()
    sc.pp.scale(work, max_value=config.scale_max_value)
    n_pcs = min(config.n_pcs, work.n_obs - 1, work.n_vars - 1)
    if n_pcs < 1:
        raise ValueError("PBMC-12k preprocessing requires at least two cells and genes")
    sc.tl.pca(work, n_comps=n_pcs, random_state=config.random_state)

    retained_cell_ids = list(map(str, work.obs_names))
    provenance = {
        "dataset_id": manifest["dataset_id"],
        "display_name": manifest["display_name"],
        "input_sha256": source_sha256.lower(),
        "input_shape": list(map(int, adata.shape)),
        "input_cell_ids_sha256": _identifier_sha256(input_cell_ids),
        "retained_cell_ids": retained_cell_ids,
        "retained_cell_ids_sha256": _identifier_sha256(retained_cell_ids),
        "retained_cell_count": len(retained_cell_ids),
        "ground_truth_column": label_key,
        "ground_truth_columns_removed": truth_columns,
        "ground_truth_uns_keys_removed": truth_uns_keys,
        "preexisting_obsm_keys_removed": removed_obsm_keys,
        "ground_truth_used_for_preprocessing": False,
        "gene_mapping": {
            "namespace": manifest["gene_id_namespace"],
            "mapped": len(symbols),
            "unmapped": 0,
            "duplicate_symbols": 0,
        },
        "mitochondrial_qc": {
            "available": False,
            "mitochondrial_gene_count": mitochondrial_gene_count,
            "reason": manifest["mitochondrial_qc"]["reason"],
        },
        "preprocessing": {
            **asdict(config),
            "effective_n_hvg": int(work.n_vars),
            "effective_n_pcs": int(n_pcs),
            "order": ["normalize_total", "log1p", "HVG", "scale", "PCA"],
            "cell_filtering": "none; source cells are retained",
        },
        "software_versions": _software_versions(),
        "source_preservation": "source H5AD is read-only; preparation operates on a copy",
    }
    return PreparedPBMC12K(work, ground_truth, provenance)


def load_and_prepare_pbmc12k(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    config: PBMC12KPreprocessingConfig = PBMC12KPreprocessingConfig(),
) -> PreparedPBMC12K:
    """Verify the canonical source file and prepare it without writing output."""
    project_root = Path(__file__).resolve().parents[2]
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path
    manifest = load_pbmc12k_manifest(manifest_path)
    source_path = project_root / manifest["canonical_source_path"]
    source_sha256 = _sha256_file(source_path)
    source = ad.read_h5ad(source_path)
    return prepare_pbmc12k_adata(
        source, manifest, source_sha256=source_sha256, config=config
    )
