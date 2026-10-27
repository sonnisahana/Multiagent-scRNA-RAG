# PBMC-12k v2 post-hoc reproducibility snapshot

This directory preserves small reproducibility metadata for the frozen PBMC-12k v2 run. It does not copy the dataset, model weights, FAISS index, credentials, or benchmark outputs.

Historical source identity is unproven; current best-available source preserved after execution.

Checksums establish the bytes observed during Stage 8B. Environment records describe the environment observed after execution. They do not prove that every observed package, cached model file, or current source byte was used by the historical run. The frozen run recorded the pre-preservation Git commit, but that commit did not include the then-untracked v2 implementation.

Key files:
- `source_and_test_hashes.csv`: current source, test, requirements, and runtime-dependency hashes captured before staging.
- `frozen_benchmark_hashes.csv`: hashes of the six frozen benchmark files.
- `stage6_analysis_hashes.csv`: hashes of all Stage 6 derived analysis files.
- `dependency_asset_hashes.csv`: dataset and scientific/retrieval asset checksums without copied assets.
- `embedding_model_provenance.json`: observed local model name, revision, and file hashes.
- `python_package_freeze.txt`, `platform.json`, `numpy_blas_openmp.txt`: post-execution environment observations.
- `relevant_tracked_files.patch`: pre-preservation patch for relevant tracked files only.
- `pre_preservation_*`: pre-commit Git state inventories.
- `snapshot_manifest.json`: machine-readable trust and limitation statement.
