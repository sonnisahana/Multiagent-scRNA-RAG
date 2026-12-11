"""Label-isolated preparation of the author-lab Baron pancreas data."""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy
from scipy import sparse


METADATA_SHA256 = "406eeec694b8af9c98659cc8ffe90e44aeb83aef1cc60dfc6bb938eb3cc07b36"
COUNTS_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3142nnn/GSM3142001/suppl/"
    "GSM3142001_Misc.GSE84133_HumanIslets.processed_counts.tsv.gz"
)
METADATA_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3142nnn/GSM3142001/suppl/"
    "GSM3142001_Misc.GSE84133_HumanIslets.cell_metadata.tsv.gz"
)
LABEL_COLUMNS = ("Assigned_cluster", "Assigned_subcluster")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_barcode_sets(count_ids: list[str], metadata_ids: list[str]) -> dict[str, Any]:
    count_duplicates = sorted(key for key, value in Counter(count_ids).items() if value > 1)
    metadata_duplicates = sorted(key for key, value in Counter(metadata_ids).items() if value > 1)
    count_set, metadata_set = set(count_ids), set(metadata_ids)
    missing_from_metadata = sorted(count_set - metadata_set)
    missing_from_counts = sorted(metadata_set - count_set)
    report = {
        "count_ids": len(count_ids),
        "metadata_ids": len(metadata_ids),
        "unique_count_ids": len(count_set),
        "unique_metadata_ids": len(metadata_set),
        "duplicate_count_ids": count_duplicates,
        "duplicate_metadata_ids": metadata_duplicates,
        "missing_from_metadata": missing_from_metadata,
        "missing_from_counts": missing_from_counts,
        "ambiguous_ids": sorted(set(count_duplicates) | set(metadata_duplicates)),
        "exact_set_equality": not any(
            (count_duplicates, metadata_duplicates, missing_from_metadata, missing_from_counts)
        ),
        "join_key": "count first column == metadata library.barcode",
        "indrops_barcode_sequence_used": False,
    }
    if not report["exact_set_equality"]:
        raise ValueError(f"Barcode matching gate failed: {json.dumps(report)}")
    return report


def validate_count_vector(values: np.ndarray, expected_genes: int) -> np.ndarray:
    if values.size != expected_genes:
        raise ValueError(f"Count row has {values.size} values; expected {expected_genes}")
    if not np.isfinite(values).all():
        raise ValueError("Count matrix contains non-finite values")
    if (values < 0).any():
        raise ValueError("Count matrix contains negative values")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Count matrix contains noninteger values")
    if values.max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError("Count matrix exceeds int32 range")
    return values.astype(np.int32, copy=False)


def stream_sparse_counts(path: Path, *, block_rows: int = 128) -> tuple[sparse.csr_matrix, list[str], list[str], dict[str, Any]]:
    """Read a cell-by-gene gzipped TSV into bounded sparse row blocks."""
    if block_rows < 1:
        raise ValueError("block_rows must be positive")
    blocks: list[sparse.csr_matrix] = []
    cell_ids: list[str] = []
    block_data: list[np.ndarray] = []
    block_columns: list[np.ndarray] = []
    block_indptr = [0]
    minimum: int | None = None
    maximum = 0

    def flush() -> None:
        nonlocal block_data, block_columns, block_indptr
        if len(block_indptr) == 1:
            return
        data = np.concatenate(block_data) if block_data else np.array([], dtype=np.int32)
        columns = np.concatenate(block_columns) if block_columns else np.array([], dtype=np.int32)
        blocks.append(sparse.csr_matrix(
            (data, columns, np.asarray(block_indptr, dtype=np.int64)),
            shape=(len(block_indptr) - 1, len(genes)),
            dtype=np.int32,
        ))
        block_data, block_columns, block_indptr = [], [], [0]

    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        header = handle.readline()
        if not header:
            raise ValueError("Count file is empty")
        fields = header.rstrip("\r\n").split("\t")
        if len(fields) < 2 or fields[0].lstrip("# ") != "library.barcode":
            raise ValueError("Unexpected count-file header")
        genes = fields[1:]
        duplicate_genes = sorted(key for key, value in Counter(genes).items() if value > 1)
        if duplicate_genes:
            raise ValueError(f"Duplicate gene identifiers: {duplicate_genes}")
        for line_number, line in enumerate(handle, start=2):
            identifier, separator, count_text = line.rstrip("\r\n").partition("\t")
            if not separator or not identifier:
                raise ValueError(f"Malformed count row at line {line_number}")
            values = validate_count_vector(
                np.fromstring(count_text, dtype=np.float64, sep="\t"), len(genes)
            )
            nonzero = np.flatnonzero(values)
            nonzero_values = values[nonzero]
            if nonzero_values.size:
                current_min = int(nonzero_values.min())
                minimum = current_min if minimum is None else min(minimum, current_min)
                maximum = max(maximum, int(nonzero_values.max()))
                block_data.append(nonzero_values)
                block_columns.append(nonzero.astype(np.int32, copy=False))
            block_indptr.append(block_indptr[-1] + nonzero.size)
            cell_ids.append(identifier)
            if len(block_indptr) - 1 == block_rows:
                flush()
        flush()
    matrix = sparse.vstack(blocks, format="csr", dtype=np.int32)
    stats = {
        "shape_cells_by_genes": list(matrix.shape),
        "nonzero_entries": int(matrix.nnz),
        "minimum_nonzero_count": minimum,
        "maximum_count": maximum,
        "all_counts_nonnegative": True,
        "all_counts_integer": True,
        "dtype": str(matrix.dtype),
        "zero_count_cells": int(np.count_nonzero(matrix.getnnz(axis=1) == 0)),
        "zero_count_genes": int(np.count_nonzero(matrix.getnnz(axis=0) == 0)),
        "block_rows": block_rows,
    }
    return matrix, cell_ids, genes, stats


def prepare_baron_pancreas(counts_path: Path, metadata_path: Path, output_dir: Path) -> dict[str, Any]:
    if sha256_file(metadata_path) != METADATA_SHA256:
        raise ValueError("Metadata SHA-256 does not match the Stage 12C verified artifact")
    metadata = pd.read_csv(metadata_path, sep="\t", dtype=str)
    required = {"library.barcode", "Lib_prep_batch", *LABEL_COLUMNS}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Metadata missing columns: {sorted(required - set(metadata.columns))}")

    matrix, count_ids, genes, count_stats = stream_sparse_counts(counts_path)
    barcode_report = validate_barcode_sets(count_ids, metadata["library.barcode"].tolist())
    ordered = metadata.set_index("library.barcode", verify_integrity=True).loc[count_ids]
    if ordered.index.tolist() != count_ids:
        raise AssertionError("Metadata order does not match count order")

    output_dir.mkdir(parents=True, exist_ok=False)
    obs = pd.DataFrame(index=pd.Index(count_ids, name="cell_id"))
    obs["donor_id"] = ordered["Lib_prep_batch"].str.extract(r"^(human\d+)", expand=False).to_numpy()
    obs["library_batch"] = ordered["Lib_prep_batch"].to_numpy()
    if obs.isna().any().any():
        raise ValueError("Donor or library-batch metadata is incomplete")
    adata = ad.AnnData(
        X=matrix,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(genes, name="gene_symbol")),
    )
    adata.uns["source"] = {
        "original_accession": "GSE84133",
        "reprocessed_accession": "GSE114412/GSM3142001",
        "count_representation": "raw integer UMIFM counts from the GEO processed-count file",
        "labels_present": False,
    }
    forbidden = set(LABEL_COLUMNS) & set(adata.obs.columns)
    if forbidden:
        raise AssertionError(f"Labels leaked into AnnData: {sorted(forbidden)}")
    input_path = output_dir / "clustering_input_counts.h5ad"
    adata.write_h5ad(input_path, compression="gzip")

    labels = ordered.reset_index()[["library.barcode", *LABEL_COLUMNS]].rename(
        columns={"library.barcode": "cell_id"}
    )
    label_path = output_dir / "evaluation_labels.csv"
    labels.to_csv(label_path, index=False)
    if labels["cell_id"].tolist() != list(adata.obs_names):
        raise AssertionError("Prepared input and evaluation-label orders differ")

    taxonomy = {
        "provenance": "author-lab reference annotations; not independently measured biological truth",
        "main_column": "Assigned_cluster",
        "fine_column": "Assigned_subcluster",
        "main_distribution": labels["Assigned_cluster"].value_counts().sort_index().to_dict(),
        "fine_distribution": labels["Assigned_subcluster"].value_counts().sort_index().to_dict(),
        "donor_distribution": obs["donor_id"].value_counts().sort_index().to_dict(),
        "library_batch_distribution": obs["library_batch"].value_counts().sort_index().to_dict(),
        "renaming_or_merging_performed": False,
    }
    (output_dir / "taxonomy_report.json").write_text(json.dumps(taxonomy, indent=2), encoding="utf-8")
    (output_dir / "barcode_matching_report.json").write_text(json.dumps(barcode_report, indent=2), encoding="utf-8")
    gene_report = {
        "namespace": "submitted GRCh38.88 gene symbols",
        "genes": len(genes),
        "unique_gene_identifiers": len(set(genes)),
        "duplicate_gene_identifiers": [],
        "zero_count_genes": count_stats["zero_count_genes"],
    }
    (output_dir / "gene_namespace_report.json").write_text(json.dumps(gene_report, indent=2), encoding="utf-8")
    provenance = {
        "python": platform.python_version(),
        "anndata": importlib.metadata.version("anndata"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "software_environment.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    manifest = {
        "stage": "12D-1",
        "status": "prepared_label_isolated_counts",
        "source_urls": {"counts": COUNTS_URL, "metadata": METADATA_URL},
        "source_files": {
            "counts": {"path": str(counts_path), "bytes": counts_path.stat().st_size, "sha256": sha256_file(counts_path)},
            "metadata": {"path": str(metadata_path), "bytes": metadata_path.stat().st_size, "sha256": sha256_file(metadata_path)},
        },
        "publication": {
            "original_pmid": "27667365",
            "reprocessing_pmid": "31068696",
        },
        "matrix_validation": count_stats,
        "barcode_gate_passed": True,
        "label_isolation": True,
        "normalization_or_clustering_performed": False,
    }
    (output_dir / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    files = sorted(path for path in output_dir.iterdir() if path.is_file() and path.name != "artifact_checksums.sha256")
    (output_dir / "artifact_checksums.sha256").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in files), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(prepare_baron_pancreas(arguments.counts, arguments.metadata, arguments.output), indent=2))
