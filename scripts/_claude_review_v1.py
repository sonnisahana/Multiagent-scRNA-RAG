"""One-off: records Claude's first-pass review of resolution_candidates.v1.csv (2026-12-10).
Every decision is signed 'Claude (AI first pass)'; a person must verify accepted rows."""
import csv
from pathlib import Path

SHEET = Path("benchmarks/evidence_review/resolution_candidates.v1.csv")
REVIEWER = "Claude (AI first pass)"
# candidate_id -> (value, n_pcs, method, harmony, note)
ACCEPT = {
    # pancreas (all human PDAC, whole-sample clustering)
    "c8c5bb0aed5": (0.8, 20, "louvain", True, "PDAC; top 20 PCs, Harmony; Seurat FindClusters default Louvain"),
    "c13d8b66830": (0.05, 50, "louvain", True, "PDAC; 50 PCs, Harmony, Louvain stated"),
    "ce2162e2705": (0.6, 20, "louvain", False, "PDAC GSE155698/GSE205013; dims 1:20; Seurat default Louvain"),
    "c22acefe843": (1.2, 30, "louvain", True, "PDAC; dimension = 30 Harmony; Seurat default Louvain"),
    # bone marrow
    "c1a6e15a82c": (0.5, 30, "louvain", True, "AML bone marrow; PCA dims 1-30; Louvain stated"),
    "c10b578f711": (0.3, 30, "louvain", True, "Bone marrow GSE147287 (postmenopausal osteoporosis); 30 PCs Harmony"),
    "cee75f4f562": (1.0, 30, "louvain", True, "Donor-derived bone marrow cells after allo-HSCT; 30 PCs; Louvain stated"),
    # lung (human NSCLC/LUAD, whole-sample clustering)
    "cbe55a2ebeb": (0.2, 30, "louvain", True, "LUAD; top 30 PCs, Harmony; Seurat default Louvain"),
    "cc604d19722": (0.5, 30, "louvain", False, "NSCLC GSE148071; top 30 PCs; Seurat default Louvain"),
    "c280b0035dd": (0.5, 20, "louvain", True, "LUAD; first 20 Harmony dims; Seurat default Louvain"),
    "c9b33cb6b4e": (0.5, 20, "louvain", True, "LUAD (4 GEO cohorts); first 20 PCs, Harmony"),
    "c6770ea2bd2": (0.5, 30, "louvain", False, "LUAD GSE123902; top 30 PCs; Louvain stated"),
    "c9710ef6dc8": (0.5, 30, "louvain", True, "LUAD tumour + adjacent; first 30 Harmony dims"),
    # PBMC
    "c267cf51784": (0.8, 20, "louvain", True, "PBMC GSE217561 (gout); top 20 PCs, Harmony"),
    "c8fffca992d": (2.0, 20, "louvain", True, "PBMC (K. pneumoniae pneumonia); first 20 Harmony PCs; Louvain stated"),
    "c7eafc9884c": (0.1, 20, "louvain", True, "132,810 PBMCs; top 20 PCs, Harmony; Seurat default Louvain"),
    "c9b7d074957": (1.0, 30, "louvain", False, "PBMC (HIV, MACS cohort); dims 1:30; algorithm = 2 (Louvain, multilevel refinement)"),
    "c61ea66f91c": (0.8, 30, "louvain", False, "PBMC (stimulated and unstimulated); dims 1:30; Seurat default Louvain"),
}
# paper-level rejection reasons; rows of accepted papers that are not the accepted row are subclusterings/other analyses
PAPER_REASON = {
    "PMC13781643": "mouse study; n_pcs not stated", "PMC13340443": "mouse (NOD); subset clusterings",
    "PMC13526535": "mouse/multi-species, MultiVI latent space", "PMC13733896": "mouse",
    "PMC13754212": "snATAC-seq, not scRNA-seq", "PMC13757086": "n_pcs used for clustering not stated",
    "PMC13778706": "n_pcs not stated", "PMC13781873": "several resolutions, BBKNN, n_pcs not stated",
    "PMC13785285": "clustering per lineage, not whole sample", "PMC13785339": "T2D and PDAC cohorts mixed; tissue ambiguous",
    "PMC13803881": "15 PCs (outside 20-50)", "PMC13834915": "mouse islets", "PMC13834926": "stem-cell-derived islets grafted in mice",
    "PMC13836029": "clustering inside a virtual perturbation analysis, not main clustering",
    "PMC13760227": "mouse spleen", "PMC13684682": "mouse", "PMC13742677": "fetal liver + BM, per-sample parameters; clustering dims unclear",
    "PMC13753455": "mouse", "PMC13761453": "CNS tissue, xenograft", "PMC13767634": "mouse megakaryocytes",
    "PMC13768128": "non-human primate; 15 dims", "PMC13768172": "glioblastoma tissue", "PMC13772267": "liver",
    "PMC13781586": "multi-species, several resolutions, FastMNN", "PMC13793613": "mouse lung", "PMC13830313": "mouse; 10 PCs",
    "PMC13320021": "mouse (mm10), CD45+ only", "PMC13321394": "n_pcs not stated", "PMC13330088": "mouse; 10 PCs",
    "PMC13336439": "resolution range 0.4-1.2, final not stated", "PMC13345609": "ILC2 subset, likely mouse",
    "PMC13398952": "epithelial subset; mouse/human integration", "PMC13531628": "iPSC organoids",
    "PMC13554496": "resolution range only", "PMC13722981": "mouse lacrimal gland", "PMC13724559": "subcluster; 10 dims",
    "PMC13742655": "mouse cardiac fibroblasts", "PMC13744870": "neutrophil/T-cell datasets, tissue unclear",
    "PMC13770791": "clustering PCs not stated", "PMC13779269": "organoid/multi-step reclustering; PCs not stated",
    "PMC13781591": "tooth germ", "PMC13782565": "species of scRNA-seq not stated (sepsis model)",
    "PMC13785101": "several resolutions", "PMC13785613": "Xenium spatial data", "PMC13786906": "mouse",
    "PMC13788201": "thyroid", "PMC13792966": "mouse alveolar macrophages", "PMC13800839": "n_pcs not stated",
    "PMC13803376": "cervix", "PMC13804817": "mouse", "PMC13811430": "subset of key cells", "PMC13812306": "brain metastasis",
    "PMC13817905": "methods tool paper; dataset/tissue unclear", "PMC13823839": "n_pcs not stated", "PMC13824876": "mouse",
    "PMC13833573": "species of lung scRNA-seq not stated",
    "PMC13704593": "n_pcs not stated", "PMC13793541": "resolution range 0.2-1.0, final not stated",
    "PMC13833786": "cytometry markers, not scRNA-seq", "PMC13323225": "n_pcs not stated", "PMC13328136": "12 PCs",
    "PMC13334740": "blood and lung mixed", "PMC13343403": "human milk", "PMC13558900": "n_pcs not stated",
    "PMC13683384": "mouse lung", "PMC13687664": "glioblastoma/organoids", "PMC13690733": "10 PCs; tonsil+blood T cells",
    "PMC13710330": "mouse", "PMC13711577": "n_pcs not stated", "PMC13714790": "10 PCs", "PMC13728751": "lung cancer/lymph node",
    "PMC13731673": "Monocle3; 10 PCs", "PMC13734189": "Visium spatial", "PMC13745322": "sample type of GSE280401 not stated",
    "PMC13748255": "respiratory tissue", "PMC13749396": "iPSC-derived NK cells", "PMC13759824": "lung cancer",
    "PMC13770852": "porcine", "PMC13785617": "n_pcs not stated", "PMC13787421": "organoid Xenium",
    "PMC13796323": "methods paper (parameter search)", "PMC13796968": "pan-cancer spatial", "PMC13797290": "mouse skin",
    "PMC13813589": "10 PCs", "PMC13818354": "liver allograft; scVI latent", "PMC13835783": "endometrium",
    "PMC13845175": "resolution range; 15 PCs",
}
rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig", newline="")))
accepted_papers = {r["pmcid"] for r in rows if r["candidate_id"] in ACCEPT}
missing = []
for r in rows:
    cid = r["candidate_id"]
    r["reviewer"] = REVIEWER
    if cid in ACCEPT:
        v, n, m, h, note = ACCEPT[cid]
        r.update(decision="accept", accepted_value=f"{v:g}", accepted_n_pcs=str(n), accepted_method=m,
                 accepted_harmony=str(h).lower(), review_note=note)
    else:
        reason = ("not the main whole-sample clustering of this paper (subclustering or other analysis)"
                  if r["pmcid"] in accepted_papers else PAPER_REASON.get(r["pmcid"]))
        if reason is None:
            missing.append(r["pmcid"])
        r.update(decision="reject", accepted_value="", accepted_n_pcs="", accepted_method="",
                 accepted_harmony="", review_note=reason or "")
assert not missing, sorted(set(missing))
assert len(ACCEPT) == sum(r["decision"] == "accept" for r in rows)
with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows: {len(ACCEPT)} accepted, {len(rows) - len(ACCEPT)} rejected")
