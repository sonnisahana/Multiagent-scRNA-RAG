# scripts/get_tabula_sapiens.py — Tabula Sapiens Lung and Bone Marrow (CELLxGENE), 10x 3' v3 cells only
"""Downloads the curated CELLxGENE h5ad for each tissue, keeps only 10x 3' v3 cells
(one platform; Harmony is off in PROTOCOL.md), takes raw counts from .raw, uses gene
symbols as var_names, and keeps the curated `cell_type` label plus donor/assay metadata.
Writes data/raw/tabula_sapiens/ts_<tissue>_10x.h5ad and a provenance JSON per tissue.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np

OUT = Path("data/raw/tabula_sapiens")
COLLECTION = "https://api.cellxgene.cziscience.com/curation/v1/collections/e5f58829-1a66-40b5-a624-9046778e74f5"
DATASETS = {
    "lung": {"title": "Tabula Sapiens - Lung",
             "dataset_version_id": "fddf43a3-b7c8-49e9-ac0a-5e24b390849f"},
    "bone_marrow": {"title": "Tabula Sapiens - Bone_Marrow",
                    "dataset_version_id": "4aedb645-7487-4ab0-ad95-ee4db1b8eccd"},
    # Fresh held-out set for the closed-loop agent (PROTOCOL.md section 10). Rule, fixed before
    # download: the four smallest single-tissue TS datasets with >= 10,000 cells, excluding tissues
    # already used and the non-standard collections (Germline, Testis, Neural, Ear).
    "kidney": {"title": "Tabula Sapiens - Kidney", "dataset_version_id": "76b6cf23-56db-4eac-8ee8-d84ce64c0395", "heldout": True},
    "pancreas": {"title": "Tabula Sapiens - Pancreas", "dataset_version_id": "ba587dee-e050-4a31-bcb8-05e5418f9086", "heldout": True},
    "skin": {"title": "Tabula Sapiens - Skin", "dataset_version_id": "c240d5bc-a521-4330-a76b-7d566e939d87", "heldout": True},
    "prostate": {"title": "Tabula Sapiens - Prostate", "dataset_version_id": "4a289bf1-97c2-4616-8e1c-585088d28c3e", "heldout": True},
}
ASSAY = "10x 3' v3"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=600) as r, tmp.open("wb") as f:
        while block := r.read(1 << 22):
            f.write(block)
    tmp.rename(dest)


def prepare(tissue: str) -> None:
    meta = DATASETS[tissue]
    src = OUT / "source" / f"{meta['dataset_version_id']}.h5ad"
    src.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://datasets.cellxgene.cziscience.com/{meta['dataset_version_id']}.h5ad"
    print(f"{tissue}: downloading {url}")
    _download(url, src)

    full = ad.read_h5ad(src)
    keep = (full.obs["assay"].astype(str) == ASSAY).values
    raw = full.raw.to_adata() if full.raw is not None else full
    sub = raw[keep].copy()
    sub.var_names = full.var.loc[sub.var_names, "feature_name"].astype(str).values
    sub.var_names_make_unique()
    obs_cols = [c for c in ["cell_type", "donor_id", "assay", "tissue", "compartment",
                            "free_annotation", "method"] if c in full.obs]
    sub.obs = full.obs.loc[keep, obs_cols].copy()

    X = sub.X[:2000].toarray() if hasattr(sub.X, "toarray") else np.asarray(sub.X[:2000])
    assert np.allclose(X, np.round(X)) and X.min() >= 0, f"{tissue}: .raw is not raw counts"

    out = OUT / f"ts_{tissue}_10x.h5ad"
    sub.write(out)
    counts = sub.obs["cell_type"].value_counts()
    prov = {
        "dataset": meta["title"], "collection": COLLECTION,
        "collection_doi": "10.1126/science.abl4896",
        "dataset_version_id": meta["dataset_version_id"], "source_url": url,
        "source_sha256": _sha256(src), "output": str(out), "output_sha256": _sha256(out),
        "filter": f"assay == {ASSAY!r}", "counts_layer": ".raw (integer UMI counts)",
        "shape": list(sub.shape), "cells_in_source": int(full.n_obs),
        "label_column": "cell_type", "n_labels": int(counts.size),
        "label_counts": {k: int(v) for k, v in counts.items()},
        "donors": sorted(map(str, sub.obs["donor_id"].unique())),
        "mito_genes": int(sub.var_names.str.startswith("MT-").sum()),
    }
    (OUT / f"ts_{tissue}_10x.provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in prov.items() if k not in ("label_counts", "n_labels")}, indent=2))
    if not meta.get("heldout"):        # held-out label counts stay unseen until the agent is frozen
        print(counts.head(25).to_string())


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or list(DATASETS)):
        prepare(t)
