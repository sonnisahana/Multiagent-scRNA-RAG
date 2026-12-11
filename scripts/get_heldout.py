# scripts/get_heldout.py — assemble held-out datasets (run get_heldout.R first)
"""Held-out datasets for the exploratory hybrid-method test (PROTOCOL.md section 10).
None was used to design the hybrid method. Filters, fixed before any run:
  he_blood            all cells with a label
  lawlor              drop 'None/Other' (unclear identity, as Muraro's 'unclear')
  segerstolpe         authors' quality 'OK' cells; drop unclassified / co-expression labels
                      (raw counts from the E-MTAB-5061 source file; used elsewhere only as the
                      Baron annotation reference, never for clustering or method design)
Writes data/raw/heldout/<id>/<id>.h5ad and benchmarks/manifests/heldout/<id>.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "he_blood": {"tissue": "PBMC", "display": "He et al. 2020 organ atlas - Blood (healthy adult)",
                 "doi": "10.1186/s13059-020-02210-0", "drop": lambda s: s.isna()},
    "lawlor": {"tissue": "pancreas", "display": "Lawlor et al. 2017 human islets (Fluidigm C1)",
               "doi": "10.1101/gr.212720.116", "drop": lambda s: s.isna() | (s == "None/Other")},
}
# Xin et al. 2016 was considered and dropped before any run: scRNAseq ships it as RPKM only (no counts).
SEGER_SRC = ROOT / "data/annotation_references/pancreas/segerstolpe_stage12e1_v1_20261028T160000Z/original_sources"
SEGER_UNCLEAR = {"unclassified endocrine cell", "unclassified cell", "co-expression cell"}
SPECS["segerstolpe"] = {"tissue": "pancreas", "display": "Segerstolpe et al. 2016 human islets (Smart-seq2)",
                        "doi": "10.1016/j.cmet.2016.08.020", "drop": lambda s: s.isna() | s.isin(SEGER_UNCLEAR)}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _segerstolpe() -> ad.AnnData:
    from src.benchmarks.pancreas_reference_preparation import (AUTHOR_LABEL, CELL_ID, QUALITY,
                                                              stream_raw_counts, validate_and_align_metadata)
    expression = SEGER_SRC / "pancreas_refseq_rpkms_counts_3514sc.txt"
    with expression.open("r", encoding="utf-8") as fh:
        ids = fh.readline().rstrip("\r\n").split("\t")[1:]
    aligned = validate_and_align_metadata(pd.read_csv(SEGER_SRC / "E-MTAB-5061.sdrf.txt", sep="\t", dtype=str), ids)
    pos = np.flatnonzero(((aligned[QUALITY] == "OK") & aligned[AUTHOR_LABEL].notna()).to_numpy())
    counts, genes, _ = stream_raw_counts(expression, pos)
    sel = aligned.iloc[pos]
    return ad.AnnData(sparse.csr_matrix(counts), obs=pd.DataFrame({"label": sel[AUTHOR_LABEL].to_numpy()},
                      index=sel[CELL_ID].astype(str).to_numpy()), var=pd.DataFrame(index=genes))


def build(ds: str) -> None:
    spec, src = SPECS[ds], ROOT / f"data/raw/heldout/{ds}/source"
    if ds == "segerstolpe":
        adata = _segerstolpe()
        src = SEGER_SRC
    else:
        X = sparse.csr_matrix(io.mmread(src / "matrix.mtx").T)
        genes, cells = pd.read_csv(src / "genes.csv"), pd.read_csv(src / "cells.csv", low_memory=False)
        sym = genes["symbol"].fillna(genes["gene"]).astype(str).values
        adata = ad.AnnData(X=X, obs=pd.DataFrame({"label": cells["label"].values}, index=cells["cell_id"].astype(str).values),
                           var=pd.DataFrame(index=sym))
    adata.var_names_make_unique()
    keep = ~spec["drop"](adata.obs["label"])
    n_all = adata.n_obs
    adata = adata[keep.values].copy()
    adata.obs["label"] = adata.obs["label"].astype(str)
    sample = adata.X[:500].toarray()
    integer = bool(np.allclose(sample, np.round(sample)))
    out = ROOT / f"data/raw/heldout/{ds}/{ds}.h5ad"
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write(out)
    mt = int(adata.var_names.str.upper().str.startswith("MT-").sum())
    counts = adata.obs["label"].value_counts()
    manifest = {
        "dataset_id": ds, "display_name": spec["display"], "doi": spec["doi"], "role": "held-out (exploratory)",
        "canonical_source_path": out.relative_to(ROOT).as_posix(), "sha256": sha(out),
        "tissue_query": spec["tissue"], "label_column": "label", "raw_counts": integer,
        "mitochondrial_qc": {"available": mt > 0, "reason": f"{mt} MT- genes in the matrix."},
        "expected_shape": list(adata.shape), "cells_in_source": int(n_all),
        "expected_label_counts": {k: int(v) for k, v in counts.items()},
        "source": {"export_info": (src / "export_info.txt").read_text().splitlines() if (src / "export_info.txt").exists()
                   else ["E-MTAB-5061 original files (ArrayExpress)"],
                   "source_files_sha256": {f.name: sha(f) for f in sorted(src.iterdir()) if f.is_file() and not f.name.endswith(".partial")}},
    }
    mdir = ROOT / "benchmarks/manifests/heldout"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / f"{ds}.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(ds, adata.shape, "integer" if integer else "non-integer", f"{counts.size} labels, {mt} MT genes")


if __name__ == "__main__":
    for ds in SPECS:
        build(ds)
