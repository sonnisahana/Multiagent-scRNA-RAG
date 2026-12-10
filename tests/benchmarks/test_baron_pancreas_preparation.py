from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import src.benchmarks.baron_pancreas_preparation as prep


def _write_counts(path: Path, rows: list[tuple[str, list[object]]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("# library.barcode\tG1\tG2\tG3\n")
        for cell_id, values in rows:
            handle.write(cell_id + "\t" + "\t".join(map(str, values)) + "\n")


def _write_metadata(path: Path, ids: list[str]) -> None:
    frame = pd.DataFrame({
        "library.barcode": ids,
        "Assigned_cluster": ["alpha", "beta"][:len(ids)],
        "Assigned_subcluster": ["alpha", "beta"][:len(ids)],
        "Lib_prep_batch": ["human1_lib1", "human2_lib1"][:len(ids)],
        "Indrops_barcode_sequence": ["AAA-BBB", "CCC-DDD"][:len(ids)],
    })
    frame.to_csv(path, sep="\t", index=False, compression="gzip")


def test_exact_barcode_set_matching_accepts_reordering():
    report = prep.validate_barcode_sets(["c2", "c1"], ["c1", "c2"])
    assert report["exact_set_equality"] is True
    assert report["indrops_barcode_sequence_used"] is False


@pytest.mark.parametrize(
    "counts,metadata",
    [(["c1", "c1"], ["c1", "c2"]), (["c1"], ["c1", "c2"]), (["c1", "c3"], ["c1", "c2"])],
)
def test_duplicate_and_missing_barcodes_fail(counts, metadata):
    with pytest.raises(ValueError, match="Barcode matching gate failed"):
        prep.validate_barcode_sets(counts, metadata)


@pytest.mark.parametrize("values,message", [([-1, 0], "negative"), ([1.5, 0], "noninteger")])
def test_invalid_counts_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        prep.validate_count_vector(np.asarray(values, dtype=float), 2)


def test_streaming_sparse_conversion_is_exact(tmp_path):
    path = tmp_path / "counts.tsv.gz"
    _write_counts(path, [("c1", [0, 2, 0]), ("c2", [3, 0, 4])])
    matrix, ids, genes, stats = prep.stream_sparse_counts(path, block_rows=1)
    assert sparse.isspmatrix_csr(matrix)
    assert matrix.dtype == np.int32
    np.testing.assert_array_equal(matrix.toarray(), [[0, 2, 0], [3, 0, 4]])
    assert ids == ["c1", "c2"]
    assert genes == ["G1", "G2", "G3"]
    assert stats["zero_count_cells"] == 0
    assert stats["zero_count_genes"] == 0


def test_preparation_isolates_labels_and_preserves_order(tmp_path, monkeypatch):
    counts = tmp_path / "counts.tsv.gz"
    metadata = tmp_path / "metadata.tsv.gz"
    output = tmp_path / "prepared"
    _write_counts(counts, [("c2", [0, 2, 0]), ("c1", [3, 0, 4])])
    _write_metadata(metadata, ["c1", "c2"])
    digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    monkeypatch.setattr(prep, "METADATA_SHA256", digest)
    prep.prepare_baron_pancreas(counts, metadata, output)
    adata = ad.read_h5ad(output / "clustering_input_counts.h5ad")
    labels = pd.read_csv(output / "evaluation_labels.csv", dtype=str)
    assert list(adata.obs_names) == ["c2", "c1"]
    assert labels["cell_id"].tolist() == list(adata.obs_names)
    assert not set(prep.LABEL_COLUMNS) & set(adata.obs.columns)
    assert set(adata.obs.columns) == {"donor_id", "library_batch"}
    np.testing.assert_array_equal(adata.X.toarray(), [[0, 2, 0], [3, 0, 4]])
