# scripts/get_zheng68k_real.py — real Zheng et al. 2017 68k PBMCs (Donor A) + published labels
import hashlib, tarfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc

OUT = Path("data/raw/zheng68k_real"); SRC = OUT / "source"; SRC.mkdir(parents=True, exist_ok=True)
URLS = {
    "matrices.tar.gz": "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/"
                       "fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz",
    "labels.tsv": "https://raw.githubusercontent.com/10XGenomics/single-cell-3prime-paper/"
                  "master/pbmc68k_analysis/68k_pbmc_barcodes_annotation.tsv",
}

def sha256(p): return hashlib.sha256(p.read_bytes()).hexdigest()

for name, url in URLS.items():
    dest = SRC / name
    if not dest.exists():
        print("downloading", name)
        # 10x's CDN returns 403 for Python's default user agent
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=600) as r:
            dest.write_bytes(r.read())

with tarfile.open(SRC / "matrices.tar.gz") as t:
    t.extractall(SRC, filter="data")
mtx_dir = next(SRC.rglob("matrix.mtx")).parent
adata = sc.read_10x_mtx(mtx_dir, var_names="gene_symbols", make_unique=True)

labels = pd.read_csv(SRC / "labels.tsv", sep="\t").set_index("barcodes")
shared = adata.obs_names.intersection(labels.index)
adata = adata[shared].copy()
adata.obs["celltype"] = labels.loc[shared, "celltype"].values

# checks
X = adata.X[:1000].toarray()
assert np.allclose(X, np.round(X)) and X.min() >= 0, "not raw counts"
mito = adata.var_names.str.startswith("MT-").sum()
print(adata.shape, "| mito genes:", mito, "| types:", adata.obs.celltype.nunique())
print(adata.obs.celltype.value_counts())

adata.write(OUT / "zheng68k_real.h5ad")
for f in [SRC / "matrices.tar.gz", SRC / "labels.tsv", OUT / "zheng68k_real.h5ad"]:
    print(sha256(f), f)