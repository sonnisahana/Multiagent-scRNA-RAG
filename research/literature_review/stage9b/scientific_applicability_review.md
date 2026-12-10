# Stage 9B authoritative literature review

## Scope and decision rule

This review searched PubMed and PMC for an exact PBMC clustering protocol using Scanpy Leiden, an explicit numeric resolution, 50 principal components, and an explicit statement establishing that Harmony or another batch correction was not used. Absence of a method name was not interpreted as evidence of absence.

## Result

No exact publication match was identified. The frozen PBMC-12k resolution claim therefore remains unsupported by an exact real-publication record.

A separate, genuine positive verification case is feasible for the narrower claim that a specific published PBMC Scanpy workflow used 50 principal components. This is evidence of a reported procedure, not a universal recommendation that all PBMC analyses should use 50 PCs.

## Candidate assessments

### PMID 36697445 / PMCID PMC9876931

- Title: *Decision level integration of unimodal and multimodal single cell data with scTriangulate.*
- Journal/date: Nature Communications, 2023-01-25 (PMC); PubMed record entered 2023-01-26.
- DOI: 10.1038/s41467-023-36016-y
- Source: `original_sources/PMC9876931.xml`
- Location: paragraph `Par64`.
- Brief quotation: “dimension reduction (n_pc = 50), and Leiden clustering ... resolution of 1,2 and 3.”
- Assessment: exact support for a dataset-specific PBMC `n_pcs=50` claim and explicit Leiden resolutions 1, 2, and 3. Partial support for the frozen resolution protocol because the paragraph does not explicitly state that Harmony or all batch correction was absent.
- Additional location: `Par61` reports 50 PCs and Leiden resolutions 1, 2, and 3 for RNA from donor PBMC samples, but likewise lacks an explicit no-batch-correction statement.
- Additional parameter: `Par64` reports filtering at 20% mitochondrial counts. This is a dataset-specific procedure, not a general PBMC recommendation, and it is not applicable to the frozen PBMC-12k preparation where mitochondrial genes are absent.

### PMID 37492103 / PMCID PMC10363915

- Title: *Robust enhancer-gene regulation identified by single-cell transcriptomes and epigenomes.*
- Journal/date: Cell Genomics, 2023-06-19 (PMC); PubMed record entered 2023-07-26.
- DOI: 10.1016/j.xgen.2023.100342
- Source: `original_sources/PMC10363915.xml`
- Location: paragraph `p0355`.
- Brief quotation: “scanpy.tl.pca (n_comps = 50) ... scanpy.tl.leiden (resolution = 1–10).”
- Assessment: authentic PBMC-related Scanpy workflow with 50 PCs and numeric Leiden resolution range. Partial only: no explicit statement establishes absence of Harmony or other batch correction, and the clustering generated metacells for a multiome enhancer-linkage analysis rather than recommending a PBMC cell-type clustering resolution.

### PMID 42856347 / PMCID PMC13648483

- Title: *Macrophage-derived IL-27 sustains autoreactive CD8+ cytotoxic T cells in autoimmune hepatitis.*
- Journal/date: bioRxiv, 2026.
- DOI: 10.64898/2026.09.25.754422
- Source: `original_sources/PMC13648483.xml`
- Location: paragraph `P59`.
- Brief quotation: “top 50 Principal components, and Leiden resolution of 2.0 ... without batch correction.”
- Assessment: explicit Scanpy, 50-PC, numeric-resolution, and no-batch-correction procedure, but for spatial liver sections—not PBMC scRNA-seq. It is therefore related method evidence, not applicable support for the frozen protocol.

### PMID 32719530 / PMCID PMC7437817

- Title: *Cumulus provides cloud-based data analysis for large-scale single-cell and single-nucleus RNA-seq.*
- Journal/date: Nature Methods, 2020.
- DOI: 10.1038/s41592-020-0905-x
- Source: `original_sources/no_batch_candidates_pmc_efetch.xml`.
- Locations: paragraphs `P69`, `P90`, and `P94`.
- Assessment: reports a default Leiden resolution, a bone-marrow analysis without batch correction, and a separate 50-PC nearest-neighbor benchmark. These facts occur in different analyses and cannot be combined into one exact protocol claim.

### PMID 42105147 / PMCID PMC13328136

- Title: *Tofacitinib as a Successful Treatment for Hyper-IgE Syndrome and Autoimmunity Associated with Constitutive Activation of JAK3.*
- Journal/date: Journal of Clinical Immunology, 2026.
- DOI: 10.1007/s10875-026-02027-9
- Authoritative bibliography: `original_sources/pubmed_candidates.xml`.
- Assessment: unsuitable and contradictory to the frozen method context. The existing passage uses Seurat, Harmony, 12 PCs, and resolution 0.8. The RAG claim also supplied the numeric PMCID as a PMID.

## Trust classification

- The downloaded PubMed and PMC XML responses are preserved verbatim and hashed.
- PubMed XML authenticates bibliographic identity independently from the evidence manifest.
- PMC XML provides original article text and stable paragraph identifiers.
- Search responses and downloaded article files are research artifacts only. They are not production trust pins and do not alter verifier behavior.
- Existing local corpus summaries and vector-index metadata were not treated as authoritative source evidence.

## Scientific conclusion

An exact positive resolution-verification case for the frozen PBMC-12k protocol is not currently justified. A narrowly scoped real-publication positive test for `n_pcs=50`, explicitly phrased as a reported PBMC workflow rather than a universal recommendation, is scientifically feasible after independent review and a separate controlled trust-pinning stage.
