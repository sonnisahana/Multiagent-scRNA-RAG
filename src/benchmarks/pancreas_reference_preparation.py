"""Prepare the independent Segerstolpe human-pancreas annotation reference.

The source format contains RPKM followed by raw counts for the same cells.
This module streams the file, validates every raw count, and materializes only
author-labelled quality-OK cells in a sparse reference object.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


CELL_ID = "Assay Name"
QUALITY = "Characteristics [single cell quality]"
AUTHOR_LABEL = "Characteristics [inferred cell type]"
DONOR = "Characteristics [individual]"
DISEASE = "Characteristics [disease]"

# Frozen before any annotation prediction or evaluation scoring.
MAIN_MAPPING = {
    "alpha cell": "alpha",
    "beta cell": "beta",
    "acinar cell": "acinar",
    "ductal cell": "ductal",
    "delta cell": "delta",
    "PSC cell": "stellate",
    "gamma cell": "gamma",
    "endothelial cell": "endothelial",
    "mast cell": None,
    "MHC class II cell": None,
    "epsilon cell": None,
    "co-expression cell": None,
    "unclassified endocrine cell": None,
    "unclassified cell": None,
}
FINE_MAPPING = {
    **{key: value for key, value in MAIN_MAPPING.items() if value is not None},
    "mast cell": "immune__mast",
}
BARON_MAIN_CLASSES = ["alpha", "beta", "acinar", "ductal", "delta", "stellate", "gamma", "other", "endothelial", "immune"]
BARON_FINE_CLASSES = ["alpha", "beta", "acinar", "ductal", "delta", "stellate", "gamma", "endothelial", "other__stressed_beta", "immune__t_cell", "immune__macrophage", "immune__mast", "immune__b_cell", "other__schwann"]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_and_align_metadata(metadata: pd.DataFrame, matrix_cell_ids: list[str]) -> pd.DataFrame:
    required = {CELL_ID, QUALITY, AUTHOR_LABEL, DONOR, DISEASE}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"SDRF missing required columns: {missing}")
    if metadata[CELL_ID].isna().any() or metadata[CELL_ID].duplicated().any():
        raise ValueError("SDRF cell identifiers are missing or duplicated")
    if len(matrix_cell_ids) != len(set(matrix_cell_ids)):
        raise ValueError("Expression matrix cell identifiers are duplicated")
    metadata_ids = set(metadata[CELL_ID])
    matrix_ids = set(matrix_cell_ids)
    if metadata_ids != matrix_ids:
        raise ValueError(
            f"Expression/SDRF cell mismatch: matrix_only={len(matrix_ids-metadata_ids)}, "
            f"metadata_only={len(metadata_ids-matrix_ids)}"
        )
    aligned = metadata.set_index(CELL_ID, drop=False).loc[matrix_cell_ids].copy()
    if aligned[CELL_ID].tolist() != matrix_cell_ids:
        raise AssertionError("SDRF alignment failed")
    return aligned


def selected_reference_metadata(aligned: pd.DataFrame) -> pd.DataFrame:
    selected = aligned[(aligned[QUALITY] == "OK") & aligned[AUTHOR_LABEL].isin(MAIN_MAPPING)].copy()
    if selected.empty or selected[AUTHOR_LABEL].isna().any():
        raise ValueError("No author-labelled quality-OK reference cells")
    selected["baron_main_mapping"] = selected[AUTHOR_LABEL].map(MAIN_MAPPING)
    selected["baron_fine_mapping"] = selected[AUTHOR_LABEL].map(FINE_MAPPING)
    selected["mapping_status_main"] = np.where(selected["baron_main_mapping"].isna(), "abstain_unsupported_or_ambiguous", "supported")
    selected["mapping_status_fine"] = np.where(selected["baron_fine_mapping"].isna(), "abstain_unsupported_or_ambiguous", "supported")
    return selected


def _gene_groups(expression_path: Path) -> tuple[list[str], list[str], list[int], dict[str, Any]]:
    metadata = pd.read_csv(expression_path, sep="\t", skiprows=1, header=None, usecols=[0, 1], dtype=str)
    symbols = metadata[0].tolist()
    refseq = metadata[1].tolist()
    group_by_symbol: dict[str, int] = {}
    unique_symbols: list[str] = []
    row_to_group: list[int] = []
    excluded = 0
    for symbol, accession in zip(symbols, refseq):
        if str(accession).startswith("ERCC-") or symbol == "eGFP":
            row_to_group.append(-1)
            excluded += 1
            continue
        if symbol not in group_by_symbol:
            group_by_symbol[symbol] = len(unique_symbols)
            unique_symbols.append(symbol)
        row_to_group.append(group_by_symbol[symbol])
    report = {
        "source_rows": len(symbols),
        "source_unique_gene_symbols": len(set(symbols)),
        "duplicate_symbol_rows": len(symbols) - len(set(symbols)),
        "excluded_spike_or_control_rows": excluded,
        "prepared_unique_gene_symbols": len(unique_symbols),
        "duplicate_policy": "sum raw counts for identical gene symbols in first-occurrence order",
    }
    return symbols, refseq, row_to_group, report


def stream_raw_counts(
    expression_path: str | Path,
    selected_source_positions: np.ndarray,
) -> tuple[sparse.csr_matrix, list[str], dict[str, Any]]:
    path = Path(expression_path)
    _, _, row_to_group, gene_report = _gene_groups(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        matrix_cell_ids = header[1:]
        n_cells = len(matrix_cell_ids)
        count_start = 2 + n_cells
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        data: list[np.ndarray] = []
        maximum = 0
        nonzero_source = 0
        parsed_rows = 0
        for source_row, line in enumerate(handle):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 2 + 2 * n_cells:
                raise ValueError(f"Malformed expression row {source_row}: {len(parts)} fields")
            try:
                raw_float = np.asarray(parts[count_start:], dtype=np.float64)
            except ValueError as exc:
                raise ValueError(f"Nonnumeric raw count at source row {source_row}") from exc
            if not np.isfinite(raw_float).all() or (raw_float < 0).any():
                raise ValueError(f"Nonfinite or negative raw count at source row {source_row}")
            if not np.equal(raw_float, np.rint(raw_float)).all():
                raise ValueError(f"Noninteger raw count at source row {source_row}")
            if raw_float.size:
                maximum = max(maximum, int(raw_float.max()))
                nonzero_source += int(np.count_nonzero(raw_float))
            group = row_to_group[source_row]
            if group >= 0:
                values = raw_float[selected_source_positions].astype(np.int64, copy=False)
                nz = np.flatnonzero(values)
                if nz.size:
                    rows.append(nz.astype(np.int32))
                    cols.append(np.full(nz.size, group, dtype=np.int32))
                    data.append(values[nz])
            parsed_rows += 1
    if parsed_rows != len(row_to_group):
        raise ValueError(f"Gene-row count changed between passes: {parsed_rows} != {len(row_to_group)}")
    n_selected = len(selected_source_positions)
    n_genes = gene_report["prepared_unique_gene_symbols"]
    matrix = sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_selected, n_genes), dtype=np.int64,
    ).tocsr()
    matrix.sum_duplicates()
    if matrix.data.size and matrix.data.max() <= np.iinfo(np.int32).max:
        matrix = matrix.astype(np.int32)
    gene_symbols = []
    seen = set()
    symbols = pd.read_csv(path, sep="\t", skiprows=1, header=None, usecols=[0, 1], dtype=str)
    for symbol, accession in symbols.itertuples(index=False, name=None):
        if str(accession).startswith("ERCC-") or symbol == "eGFP" or symbol in seen:
            continue
        seen.add(symbol)
        gene_symbols.append(symbol)
    validation = {
        **gene_report,
        "source_cells_validated": n_cells,
        "selected_cells_materialized": n_selected,
        "all_source_raw_counts_nonnegative_integer": True,
        "source_raw_count_maximum": maximum,
        "source_nonzero_values": nonzero_source,
        "prepared_nonzero_values": int(matrix.nnz),
        "prepared_dtype": str(matrix.dtype),
        "prepared_sparse_format": "csr",
    }
    return matrix, gene_symbols, validation


def _versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for package in ("anndata", "numpy", "pandas", "scanpy", "scipy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unknown"
    return result


def prepare_reference(source_dir: str | Path, output_dir: str | Path, baron_h5ad: str | Path) -> dict[str, Any]:
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    expression = source_dir / "pancreas_refseq_rpkms_counts_3514sc.txt"
    sdrf_path = source_dir / "E-MTAB-5061.sdrf.txt"
    with expression.open("r", encoding="utf-8") as handle:
        matrix_cell_ids = handle.readline().rstrip("\r\n").split("\t")[1:]
    metadata = pd.read_csv(sdrf_path, sep="\t", dtype=str)
    aligned = validate_and_align_metadata(metadata, matrix_cell_ids)
    selected = selected_reference_metadata(aligned)
    positions = np.flatnonzero(aligned[CELL_ID].isin(selected[CELL_ID]).to_numpy())
    if aligned.iloc[positions][CELL_ID].tolist() != selected[CELL_ID].tolist():
        raise AssertionError("Selected-cell order changed")
    counts, genes, count_report = stream_raw_counts(expression, positions)
    obs = pd.DataFrame(index=pd.Index(selected[CELL_ID].tolist(), name="cell_id"))
    obs["author_label"] = selected[AUTHOR_LABEL].to_numpy()
    obs["donor_id"] = selected[DONOR].to_numpy()
    obs["disease"] = selected[DISEASE].to_numpy()
    obs["baron_main_mapping"] = selected["baron_main_mapping"].to_numpy()
    obs["baron_fine_mapping"] = selected["baron_fine_mapping"].to_numpy()
    obs["mapping_status_main"] = selected["mapping_status_main"].to_numpy()
    obs["mapping_status_fine"] = selected["mapping_status_fine"].to_numpy()
    reference = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene_symbol")))
    logcounts = reference.copy()
    sc.pp.normalize_total(logcounts, target_sum=10_000)
    sc.pp.log1p(logcounts)
    reference.layers["logcounts"] = logcounts.X.astype(np.float32)
    reference.uns["normalization"] = {"layer": "logcounts", "method": "normalize_total_then_log1p", "target_sum": 10_000, "used_baron_labels": False}
    reference_path = output_dir / "segerstolpe_pancreas_reference.h5ad"
    reference.write_h5ad(reference_path, compression="gzip")

    target = ad.read_h5ad(baron_h5ad, backed="r")
    target_genes = set(map(str, target.var_names))
    target.file.close()
    reference_genes = set(genes)
    overlap = sorted(reference_genes & target_genes)
    overlap_report = {
        "reference_genes": len(reference_genes), "baron_genes": len(target_genes),
        "overlap_genes": len(overlap), "fraction_reference": len(overlap)/len(reference_genes),
        "fraction_baron": len(overlap)/len(target_genes),
        "overlap_sha256": hashlib.sha256("\n".join(overlap).encode()).hexdigest(),
    }
    taxonomy = {
        "mapping_frozen_before_predictions": True,
        "mapping_used_baron_evaluation_labels_or_accuracy": False,
        "main_mapping": MAIN_MAPPING, "fine_mapping": FINE_MAPPING,
        "baron_main_classes": BARON_MAIN_CLASSES, "baron_fine_classes": BARON_FINE_CLASSES,
        "supported_main": sorted({x for x in MAIN_MAPPING.values() if x is not None}),
        "unsupported_main": sorted(set(BARON_MAIN_CLASSES)-{x for x in MAIN_MAPPING.values() if x is not None}),
        "supported_fine": sorted({x for x in FINE_MAPPING.values() if x is not None}),
        "unsupported_fine": sorted(set(BARON_FINE_CLASSES)-{x for x in FINE_MAPPING.values() if x is not None}),
        "abstention_policy": "Any missing/None mapping is Unassigned; no post-evaluation remapping.",
        "notes": {"PSC cell": "mapped to stellate at the broad pancreas class level", "mast cell": "fine immune__mast only; insufficient to claim coverage of the broad immune class", "MHC class II cell": "ambiguous lineage; abstain", "epsilon/co-expression/unclassified": "not forced into Baron other"},
    }
    distributions = {
        "author_label": dict(Counter(obs["author_label"])),
        "donor": dict(Counter(obs["donor_id"])),
        "disease": dict(Counter(obs["disease"])),
        "main_mapping_including_null": {str(k): int(v) for k, v in obs["baron_main_mapping"].value_counts(dropna=False).items()},
        "fine_mapping_including_null": {str(k): int(v) for k, v in obs["baron_fine_mapping"].value_counts(dropna=False).items()},
    }
    reports = {
        "cell_gene_validation_report.json": count_report,
        "gene_overlap_report.json": overlap_report,
        "taxonomy_mapping_protocol.json": taxonomy,
        "reference_distributions.json": distributions,
        "software_environment.json": _versions(),
    }
    for name, payload in reports.items():
        (output_dir / name).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    manifest = {
        "stage": "12E-1", "status": "frozen_independent_annotation_reference",
        "reference": "Segerstolpe human pancreas", "accession": "E-MTAB-5061",
        "publication": {"pmid": "27667667", "doi": "10.1016/j.cmet.2016.08.020", "title": "Single-Cell Transcriptome Profiling of Human Pancreatic Islets in Health and Type 2 Diabetes"},
        "independence": "Different study, investigators, donors, accession, and cells from Baron GSE84133/GSE114412.",
        "cells_source": len(matrix_cell_ids), "cells_reference": reference.n_obs, "genes_reference": reference.n_vars,
        "source_hashes": {p.name: sha256_file(p) for p in source_dir.iterdir() if p.is_file() and not p.name.endswith(".partial")},
        "prepared_reference": {"path": str(reference_path), "sha256": sha256_file(reference_path)},
        "labels_source": "EMBL-EBI SDRF author-submitted Characteristics [inferred cell type]",
        "selection": "single cell quality == OK and non-null author label; independent of Baron labels",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "access_terms": "Publicly downloadable repository data; no dataset-specific reuse licence was asserted from accessibility alone. Publication copyright and EMBL-EBI terms remain applicable.",
    }
    (output_dir / "reference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files = sorted(p for p in output_dir.iterdir() if p.is_file() and p.name != "artifact_checksums.sha256")
    (output_dir / "artifact_checksums.sha256").write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baron-h5ad", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_reference(args.source_dir, args.output_dir, args.baron_h5ad), indent=2))


if __name__ == "__main__":
    main()
