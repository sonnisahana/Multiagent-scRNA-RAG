# scripts/get_muraro.py — assemble Muraro et al. 2016 pancreas into an h5ad (run get_muraro.R first)
"""Keeps only cells with an author label (the authors' own QC removed the unlabelled
cells) and drops the 4 cells labelled 'unclear'. Gene names are symbols (made unique).
Writes data/raw/muraro/muraro.h5ad and a provenance JSON with checksums.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

SRC = Path("data/raw/muraro/source")
OUT = Path("data/raw/muraro/muraro.h5ad")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build() -> None:
    X = sparse.csr_matrix(io.mmread(SRC / "matrix.mtx").T)      # cells x genes
    genes = pd.read_csv(SRC / "genes.csv")
    cells = pd.read_csv(SRC / "cells.csv")
    adata = ad.AnnData(X=X, obs=cells.set_index("cell_id"),
                       var=pd.DataFrame(index=genes["symbol"].astype(str).values))
    adata.var["source_id"] = genes["gene"].values
    adata.var_names_make_unique()

    n_all = adata.n_obs
    adata = adata[adata.obs["label"].notna() & (adata.obs["label"] != "unclear")].copy()
    adata.obs["label"] = adata.obs["label"].astype(str)
    adata.obs["donor"] = adata.obs["donor"].astype(str)

    sample = adata.X[:1000].toarray()
    is_integer = bool(np.allclose(sample, np.round(sample)))
    adata.write(OUT)
    counts = adata.obs["label"].value_counts()
    prov = {
        "dataset": "Muraro et al. 2016, Cell Systems (CEL-seq2 human pancreas)",
        "doi": "10.1016/j.cels.2016.09.002",
        "source": "Bioconductor scRNAseq::MuraroPancreasData(ensembl=FALSE)",
        "export_info": (SRC / "export_info.txt").read_text().splitlines(),
        "source_files_sha256": {f.name: _sha256(f) for f in sorted(SRC.iterdir())},
        "output": str(OUT), "output_sha256": _sha256(OUT),
        "cells_in_source": int(n_all),
        "filter": "author label present and label != 'unclear'",
        "shape": list(adata.shape),
        "counts_are_integer": is_integer,
        "label_column": "label", "n_labels": int(counts.size),
        "label_counts": {k: int(v) for k, v in counts.items()},
        "donors": sorted(adata.obs["donor"].unique().tolist()),
        "mito_genes": int(adata.var_names.str.startswith("MT-").sum()),
    }
    OUT.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    build()
