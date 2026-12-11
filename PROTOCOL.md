# Journal Evaluation Protocol (v1.0, draft)

**Status:** FROZEN. Binding from the tag `protocol-v1-frozen`.
**Drafted:** 2026-12-10
**Applies to:** every result reported in the journal paper. Earlier runs (Phase 1 ablation, PBMC-12k v2, Baron v1) count as exploratory only.

## 0. Rules

1. Nothing in this file changes after the freeze tag. Any later change goes in §10 (Deviation log), with the date, the reason, and whether results had already been seen.
2. Ground-truth labels are never used to choose parameters, references or mappings. The only exception is the oracle sweep arm (C1), which exists to estimate an upper bound and is reported as such.
3. All arms and datasets listed here are reported, including those where retrieval loses.
4. Frozen inputs are identified by SHA-256: the datasets, the KB-1 index, the evidence manifest and the label mappings. A run with a different input hash is a different experiment.

## 1. Objectives and hypotheses

These carry over from Project Work 1. Where a target changed, the reason is given.

| ID | Original objective (PW1) | Status here | Test |
|---|---|---|---|
| **O1a** | Correct cell type for ≥75% of clusters | Unchanged. Evaluated at the **lineage** level. | §6.2 |
| **O1b** | Annotation ARI ≥0.75 and accuracy ≥80% on Zheng68k | Unchanged. Evaluated at the **lineage** level. The 11-class level is reported without a target, because the 6 T-cell classes in Zheng68k are not reliably separable by reference correlation. | §6.2 |
| **O2** | Retrieved parameters beat defaults, Wilcoxon p<0.05 across ≥3 datasets | **Revised.** The test runs across datasets with **≥6 datasets**, because an exact two-sided Wilcoxon with n=5 cannot go below p=0.0625. Data-driven and random controls are added. | §6.1 |
| **O3a** | Verifier detects ≥90% of bad citations | Unchanged. A realistic claim set is added. | §6.3 |
| O3b | Expert agreement κ≥0.70 | **Dropped** (no expert reviewer available). Stated in the paper as a limitation. | none |

Hypotheses:
- **H1 (O2):** for datasets whose tissue is covered by KB-1, the verified retrieved resolution gives higher clustering ARI than the 0.7 baseline and than the random-paper control.
- **H2 (O3a):** the verifier rejects off-tissue and mis-identified claims before they are applied.
- **H3 (O1):** reference-based annotation reaches the O1 targets at the lineage level.

## 2. Datasets

### 2.1 Core datasets (required)

| ID | File | Manifest | Label key | Tissue query | Used for |
|---|---|---|---|---|---|
| zheng68k | `data/raw/zheng68k_real/zheng68k_real.h5ad` | `benchmarks/manifests/zheng68k_real.json` | `celltype` (11) | `PBMC` | O1, O2 |
| pbmc12k | `data/raw/zheng68k/zheng68k_full.h5ad` | `benchmarks/manifests/pbmc12k.json` | `str_labels` (9) | `PBMC` | O1, O2 |
| baron | as in `benchmarks/independent_runs/baron_pancreas/*/experiment_manifest.json` | same | `Assigned_cluster` | `pancreas` | O1, O2 |
| paul15 | `data/paul15/` (scanpy `paul15`) | to be written | `paul15_clusters` (19) | `bone marrow` | O2 only (mouse; no annotation target) |

### 2.2 Additional datasets (needed to reach ≥6 for O2)

Each one must have a manifest with checksums by **Gate 2** (§9). If it doesn't, it is excluded, and the exclusion is recorded in §10.

| Candidate | Tissue query | Note |
|---|---|---|
| Muraro human pancreas | `pancreas` | Second pancreas dataset, different platform (CEL-seq2) |
| Tabula Sapiens subset (one tissue) | that tissue | Source folder already in `data/raw/tabula_sapiens/` |
| A labelled human lung dataset | `lung` | KB-1 already has lung papers |

No dataset is added after Gate 2.

## 3. Shared preprocessing

These settings are fixed and identical for every dataset and arm. They match the existing frozen harness (`baron_pancreas_three_arm` `frozen_protocol.json`).

| Step | Setting |
|---|---|
| QC (raw-count datasets only) | `min_genes=200`, `min_cells=3`. `pct_counts_mt < 20` where MT- genes exist (Zheng68k yes, PBMC-12k no). |
| Normalisation | `normalize_total(target_sum=1e4)`, then `log1p` |
| HVG | 2,000 genes, flavor `seurat` |
| Scaling | `max_value=10` |
| PCA | 50 components, `random_state=0` |
| Neighbours | Scanpy default (k=15) on `X_pca`, seed 0, **built once per dataset and shared by all arms** |
| Clustering | `src.pipeline.cluster.run_leiden` (igraph, `n_iterations=2`, undirected) |
| Leiden seeds | 0–29 (30 paired seeds per arm) |
| Batch correction | None (Harmony off). Donor structure in Baron is reported, not corrected. |

Only the resolution differs between arms.

## 4. Arms

| Arm | Resolution | Uses labels? |
|---|---|---|
| **A0 baseline** | 0.7 (trusted default) | No |
| **A1 direct RAG** | First valid resolution claim retrieved from KB-1 for the tissue query. Falls back to 0.7 if none is found. | No |
| **A2 verified RAG** | A1's claim if `EvidenceValidator` accepts it. Otherwise 0.7, with the rejection reason logged. | No |
| **A3 router + verified RAG** (added 2026-12-10, §10) | A2's resolution if the router (gemma3:27b) judges the verified evidence applicable to the dataset, otherwise 0.7. The router sees only `benchmarks/router/dataset_facts.v1.json` and the evidence titles/values. | No |
| **C1 oracle sweep** | Best mean ARI over the grid 0.1, 0.2 … 2.0 | **Yes.** Upper bound only, never a competitor. |
| **C2 data-driven selector** | Resolution on the same grid that maximises mean pairwise ARI between Leiden runs on 20 random 80% cell subsamples (seed 0). A chooseR-style stability criterion. | No |
| **C3 random paper** | Resolution from a KB-1 claim drawn at random, with a fixed seed, from claims **not** matching the tissue | No |
| **C4 wrong tissue** | Resolution from the top claim for a deliberately mismatched tissue query (`tumor`) | No |

For every arm the run records the retrieved passage, its SHA-256, the source identifiers, and the verifier outcome.

## 5. Frozen knowledge inputs

These are frozen at Gate 2, each by checksum:
- the KB-1 index (`data/kb/kb1_index_v2/`), after corpus cleaning
- the evidence manifest (`data/kb/parameter_evidence.v2.json`), after fixing and expanding it
- the extractor setting: regex, or an LLM model name and version, chosen from the extraction test in §6.4

## 6. Metrics and tests

### 6.1 O2: clustering

- **Primary metric:** ARI against the dataset's main label key. NMI is secondary.
- **Per dataset:** two-sided paired Wilcoxon signed-rank test over the 30 seeds for A1 vs A0, A2 vs A0, A2 vs C2 and A2 vs C3. Report mean paired difference, wins/losses/ties, and Holm-corrected p-values across datasets.
- **Across datasets (the O2 test):** one value per dataset (mean paired ARI difference, A2 − A0, and separately A1 − A0), compared with an exact two-sided Wilcoxon signed-rank test. **Needs ≥6 datasets.** With fewer, report effect sizes only and state that no significance claim is made.
- Seeds are algorithmic replicates on one dataset. They are never described as independent samples.

### 6.2 O1: annotation (Zheng68k, PBMC-12k, Baron)

- Annotation runs on the **A0 baseline clustering**, Leiden seed 0, so the result does not depend on retrieval.
- **References**, fixed now:
  - blood, lineage level: celldex HPCA main labels
  - blood, fine level: celldex Monaco Immune fine labels
  - pancreas: Segerstolpe (as in the existing Baron benchmark)
- **Label mappings** (reference label → evaluation label) are written to `benchmarks/manifests/label_maps/*.json` and checksummed **before the first annotation run**. Unmapped labels become `Unassigned`.
- **Zheng68k lineage map:**
  - 6 T-cell classes → T cell
  - CD56+ NK → NK cell
  - CD19+ B → B cell
  - CD14+ Monocyte → Monocyte
  - Dendritic → Dendritic cell
  - CD34+ → Progenitor
- **Metrics** (reported for SingleR alone, marker overlap, and the 3-method consensus):
  - cluster-level accuracy (**O1a: ≥75%**)
  - annotation ARI and cell accuracy (**O1b: ARI ≥0.75 and accuracy ≥80%**, on Zheng68k at the lineage level)
  - macro-F1, per-class F1, and coverage
  - accuracy by HIGH/MED/LOW, with Wilson and cluster-bootstrap intervals (1,000 resamples)
- `Unassigned` counts as incorrect in closed-set scores. Coverage and accuracy among labelled cells are reported separately, following the existing annotation protocol.

### 6.3 O3a: verifier

- Synthetic set: the existing 20 adversarial claims.
- Realistic set: ≥30 claims built from real KB-1 passages, each with a known defect (wrong tissue, wrong identifier, value not in passage, out-of-range value), plus ≥10 correct claims.
- Report sensitivity and specificity with Wilson intervals, and the rejection reasons.

### 6.4 Retrieval and extraction (supporting O2)

- **Retrieval:** ≥50 queries with known correct source papers. Report recall@1, recall@5 and MRR, before and after corpus cleaning.
- **Extraction:** ≥100 passages with hand-labelled parameter values. Report exact-match accuracy for regex, llama3.1 and one other local model. The best is chosen **on this set only**, before Gate 2.

## 7. What counts as success

- **O1a:** met on a dataset if lineage cluster accuracy is ≥75%.
- **O1b:** met if Zheng68k lineage annotation ARI is ≥0.75 and accuracy ≥80%, by the method named in advance (**SingleR-HPCA**). Consensus results are reported but do not count toward O1b.
- **O2:** supported if the across-dataset test of A2 − A0 gives p<0.05 **and** A2 is not worse than C2 on average. Partial support (A1 significant but A2 not, or a positive effect without significance) is reported as such.
- **O3a:** met if synthetic and realistic sensitivity are both ≥90%.

## 8. Reproducibility outputs (every run)

Each run writes the following:
- a frozen protocol copy
- input checksums
- software versions and git commit
- per-seed metrics and seed-0 assignments
- retrieval and verifier provenance
- SHA-256 of all outputs

This follows the existing run folders.

## 9. Gates

| Gate | Date | Condition |
|---|---|---|
| G1 | 2026-12-12 | This file reviewed and tagged `protocol-v1-frozen` |
| G2 | 2026-12-20 | Datasets (≥6), cleaned KB-1, evidence manifest, extractor choice and label maps frozen by checksum |
| G3 | 2026-12-27 | Full run of all arms on all datasets complete |
| — | 2026-12-28 to 31 | Analysis and tables only. No code changes affecting results. |

## 10. Deviation log

| Date | Change | Reason | Results seen before? |
|---|---|---|---|
| 2026-12-10 | §2.2 datasets chosen: Muraro pancreas (`benchmarks/manifests/muraro.json`), Tabula Sapiens **Bone Marrow** as the TS tissue (`ts_bone_marrow.json`), and Tabula Sapiens **Lung** as the labelled lung dataset (`ts_lung.json`). Total: 7 datasets. | Choices deferred to G2 by §2.2. TS Bone Marrow adds a human bone-marrow set (Paul15 is mouse). TS Lung is a curated, healthy, labelled lung dataset. | No: no clustering or annotation run on any of the three. |
| 2026-12-10 | Tabula Sapiens: only 10x 3' v3 cells kept. | Source files mix 10x 3' v3, 10x 5' v2 and Smart-seq2; Harmony is off (§3), so mixing platforms would confound clustering. | No |
| 2026-12-10 | Muraro: only author-labelled cells kept (2,122 of 3,072); 4 'unclear' cells removed. Counts are non-integer UMI-corrected estimates and are normalised as counts. No MT- genes, so mito QC is unavailable (as for PBMC-12k). | Unlabelled cells cannot be scored; non-integer counts are a property of the published CEL-seq2 data. | No |
| 2026-12-11 | **Phase 3 first pass complete (Claude, AI).** In the registered order, 6 accepted per tissue: PBMC after 28 papers, pancreas 33, lung 39, bone marrow 170 (bone-marrow papers are mostly mouse, sorted HSPC or culture studies). 270 papers reviewed, 24 rows accepted, 10 flagged CHECK (in-vitro stimulation, BAL rather than tissue, per-sample clustering, possible enrichment). Rows past each stop point stay blank. Verification sheet for the team: `benchmarks/evidence_review/verify_v2_accepts.csv`. No accepted row enters the manifest before team verification. | Registered procedure. | Yes (values seen during review) |
| 2026-12-11 | **Phase 3 stop rule amended: 6 first-pass accepts per tissue** (was 12). First-pass yield on the first 8 PBMC papers in the registered order was 1 in 8, so 12 per tissue would need about 400 papers. Order and criteria unchanged; amended after one accepted value had been seen (PBMC 1.2), which does not bear on when review stops. | Team decision on effort; the app no longer sets parameters from evidence, and the ceiling analysis indicates diminishing value. | Yes (one value) |
| 2026-12-11 | **App behaviour (not a study arm): the data choose the resolution, the literature checks it.** In the app (`settings.app_resolution_mode = "stability"`) the Leiden resolution is chosen by the C2 stability criterion (`src/pipeline/stability.py`, same code as `journal_run.c2_stability`; above 15,000 cells on a 15,000-cell sub-graph), with near-best local peaks offered as alternatives and a user re-run at a chosen value. A new step (`src/agents/literature_agent.py`, `src/rag/literature_check.py`) compares the chosen value with verified records, resolution sentences in the KB-1 papers of the tissue and a live PubMed Central search (`src/rag/live_search.py`, unverified, cached per day); it never changes a parameter. Benchmarks and tests keep `resolution_mode = "fixed"`, so arms A0–A3, C1–C4 and all frozen results are unaffected. | Team feedback: with the router skipping evidence the app gave every dataset the same default; the study results support data-driven selection with literature as a check. | Yes |
| 2026-12-11 | **Phase 3a embedder chosen: pritamdeka/S-PubMedBert-MS-MARCO** by the registered rule (`benchmarks/retrieval_test/embedders.v1.json`; frozen v2 corpus, 52 queries, pipeline re-rank). Strict recall@5 / MRR@20: all-MiniLM-L6-v2 0.385 / 0.224; NeuML PubMedBERT 0.308 / 0.184; **S-PubMedBert-MS-MARCO 0.500 / 0.315**; MedCPT 0.346 / 0.240 (MedCPT best on raw similarity, strict R@5 0.250). Lenient recall@5 0.98–1.00 for all. The 52 queries are 13 phrasings × 4 tissues, so the differences rest on few independent cases. The v3 index uses this model. | Registered rule applied. | No |
| 2026-12-11 | **Phase 3 review order and stop rule.** v3 corpus: 3,687 papers (3,462 scRNA-seq; `corpus_clean.v3.report.json`); new candidate sheet `resolution_candidates.v2.csv`: 1,544 sentences from 988 papers not in the v1 sheet. Papers are reviewed per tissue in a fixed random order (numpy `default_rng(0)` permutation of the sorted PMC ids; `scripts/review_view.py`), skipping papers the gemma3:27b pre-filter rejected, and review of a tissue stops once 12 papers are accepted in the first pass (target ≥10 after team verification). The order does not depend on the stated values. Rows never reached stay blank (not reviewed). | Registered before the first pass. | No |
| 2026-12-11 | **LLM first-pass reviewer rejected (phase 3c).** gemma3:27b, applying the review rules one paper at a time (`scripts/review_candidates_llm.py`, prompt SHA-256 dc32b255…), was run blind on the 105 v1 papers and compared with the human-verified decisions: accepted 70, of which 14 correct (precision 0.20, recall 0.93); its stated reasons often claimed a failed rule was met (mouse data, 10 PCs, other tissues). The keyword auto-check: recall 0.13. Decision: the phase 3 first pass is done by Claude (AI) as in v1 (v1: 18 accepted, 15 kept by the team), with gemma3:27b only as a pre-filter that may drop papers it rejects (it missed 1 of 15); the team still verifies every accepted row. Output: `benchmarks/evidence_review/llm_reviewer_check.v1.{csv,json}`. | Checked before using the model on new papers. | Yes (v1 decisions) |
| 2026-12-11 | **Phase 3 registered: four-tissue scope, biomedical embedder, larger verified evidence (v3).** Registered before any v3 download, index build or run. **Scope:** claims about literature evidence are restricted to the four tissues the knowledge base covers (PBMC, pancreas, bone marrow, lung); results already logged for other tissues (closed-loop held-out set) stay reported as out of scope. **(a) Embedder:** candidates all-MiniLM-L6-v2 (current), NeuML/pubmedbert-base-embeddings, pritamdeka/S-PubMedBert-MS-MARCO and NCBI MedCPT (query/article encoders); each indexes the frozen v2 corpus and is scored on the frozen 52 retrieval queries (`scripts/eval_embedders.py`); chosen by highest strict recall@5 with the pipeline re-rank (ties: strict MRR@20, then lenient MRR@20). **(b) Corpus:** same PMC query and exclusions as v2, up to 1,000 papers per tissue by relevance (v2: 200), v2 papers kept unchanged (`scripts/expand_pmc_corpus_v3.py` → `corpus_clean.v3.jsonl`). **(c) Evidence:** candidate statements from papers not in the v1 sheet go to a new sheet (`resolution_candidates.v2.csv`) with the same acceptance criteria as v1 (human data; whole-sample clustering; one stated resolution; Leiden or Louvain; n_pcs stated); AI first pass signed as such; **a team member verifies every accepted row before it enters the manifest**; target ≥10 verified papers per tissue. **(d) Run:** v3 index (chosen embedder, v3 corpus) and manifest v3 frozen by a new lock, then the retrieval test, the literature-ceiling analysis and arms A1/A2/A3 rerun on the seven pre-registered datasets. **The pre-registered O2 result (v2) remains the primary result**; v3 is reported beside it as a sensitivity analysis whatever its outcome. Expected from the ceiling analysis below: more evidence narrows the consensus estimate but is unlikely to bring it to the oracle. | Team request after the knowledge-base review: test whether a biomedical embedder and more verified evidence change the RAG result. | Yes (v2 results); No (v3) |
| 2026-12-11 | **Literature ceiling (post hoc).** Every resolution stated for the dataset's tissue in the v1 review sheet (26–55 statements per tissue, values 0.01–3.0) snapped to the grid and scored with the frozen run's mean ARI (`scripts/literature_ceiling.py`, `benchmarks/journal_runs/literature_ceiling.v1.md`). The best stated value equals the oracle on every dataset, but only 7–16% of stated values lie within 0.02 ARI of it (Zheng68k 49%, Paul15 52%, where the ARI range is narrow); the mean stated value is 0.04–0.42 below the oracle. The paper text gives no way to tell which value fits a new dataset. | Asked by the team whether the knowledge base was too small or inaccurate. Exploratory. | Yes |
| 2026-12-11 | **Closed-loop agent: fresh held-out result (TS Kidney, Pancreas, Skin, Prostate).** Mean ARI: A0 0.375, C2 0.664, CL-rule 0.664 (identical to C2 on all four: accepted C2's choice at step 1), CL-LLM 0.473, oracle C1 0.665. C2 equals the oracle on 3 of 4. CL-LLM worse than C2 on 2 (Kidney 0.063: it raised the resolution five times; on reaching the step limit v2 keeps its last position rather than the best visited, a flaw found after the run and left as frozen). Across all 14 datasets (exploratory, C2 is a control arm): C2 − A0 positive on 12, negative on 2, mean +0.212, exact Wilcoxon p = 0.0023; CL-LLM − C2: 0 better, 8 worse, p = 0.0078; CL-rule − C2: 1 better, 1 worse. Conclusion: the closed-loop LLM agent does not improve on the data-driven stability selector; the LLM's decisions make it worse. | Exploratory result, reported as obtained. | No (held-out) |
| 2026-12-10 | **Closed-loop agent frozen (v2) before the held-out run.** Development (10 datasets): v1 (LLM decides from a diagnostic report) moved away from good resolutions (`benchmarks/closed_loop/dev_results.agent_v1.json`). v2 compares the current resolution with both neighbours on coherence − 0.5 × split fraction (move only for a gain > 0.02; values set, not tuned). v2 mean ARI: C2 0.667, CL-rule 0.652 (1 better, 1 worse vs C2), CL-LLM 0.607 (0 better, 5 worse). Development stopped here to avoid fitting the 10 datasets. Lawlor: no expected-type markers matched (Ensembl gene IDs), recorded as is. Code, prompts and held-out facts committed before running on TS Kidney/Pancreas/Skin/Prostate. | Team request; honest stop rule. | Yes (development) |
| 2026-12-10 | **Closed-loop agent (exploratory) and fresh held-out set.** After seeing the frozen results, the team asked for a closed-loop agent: an LLM lists expected cell types and markers from the dataset facts; the data are clustered starting at C2's resolution; label-free diagnostics (missing expected types, mixed clusters, split types) are reported; the LLM decides raise / lower / accept, up to 6 steps; a rule-based twin isolates the LLM's contribution. Developed on the 10 datasets already run (all count as development data). Fresh held-out set chosen by a rule fixed before download: the four smallest single-tissue Tabula Sapiens datasets with ≥10,000 cells, excluding tissues already used and the non-standard collections (Germline, Testis, Neural, Ear): **Kidney, Pancreas, Skin, Prostate** (10x 3′ v3 cells, `cell_type` labels). Their label counts are not inspected until the agent is frozen and committed. | Team request; held-out rule fixed in advance. | Yes (development); No (held-out) |
| 2026-12-10 | **Gate 2 lock regenerated: line endings only.** CI (Linux) failed the lock check because 8 locked text files were hashed as Windows CRLF working copies while git stores LF. Verified before regenerating: all 30 locked files are either byte-identical to the git blob (22) or differ only in CRLF vs LF (8); no content differs. Those files are now `-text` in `.gitattributes`, so bytes are identical on every OS. New lock differs from the old in exactly those 8 entries (datasets, models, prompts unchanged). Old lock SHA-256 `4454adb1f3f30b56…` as committed; the frozen run's results record `1ddbb6073d798ecc…`, which is the same file with Windows CRLF line endings (verified) → new `e10fb468912cf096…`. CI checks the lock without Ollama model digests (`include_models=False`); benchmark runs still check them. | CI portability. | No |
| 2026-12-10 | **Limitation found (not changed): evidence-review candidate finder.** `scripts/evidence_candidates.py` only kept sentences containing 'cluster'/'Leiden'/'Louvain'/'FindClusters'. In PMC13793541 the final value is stated as 'annotated at resolution 0.8', so the paper was rejected as range-only. The frozen evidence manifest is not changed; reported as a limitation (possible further false rejections). | Found by the paper-check demo feature after the frozen run. | Yes |
| 2026-12-10 | **Exploratory arms and held-out datasets (post hoc).** Designed after seeing the first frozen results (Muraro, PBMC-12k, Baron, Paul15): L1 LLM-only (gemma3:27b picks a grid resolution from dataset facts), H0 literature-K (RAG + gemma3:27b list the expected major cell types; resolution whose median cluster count is closest to K), H1 hybrid (H0 restricted to resolutions within 0.05 of the best C2 stability; 0.02/0.10 as sensitivity). Code: `src/benchmarks/exploratory_arms.py`. Tested on held-out datasets unused in any design step: He et al. 2020 Blood, Lawlor 2017 and Segerstolpe 2016 pancreas (`benchmarks/manifests/heldout/`, facts `dataset_facts_heldout.v1.json`, router decisions `decisions_heldout.v1.json`). Xin 2016 dropped before any run (RPKM only); He Bone Marrow and Lung could not be downloaded (server errors). Arms, data and facts committed before any held-out run. Reported separately from the pre-registered O2 result. | Team decision after the first frozen results: test whether a literature-informed method can fix the failures observed (literature values not transferring; stability selector over-merging). | **Yes** (development datasets); No (held-out datasets) |
| 2026-12-10 | **Gate 2 reached (early).** `reproducibility/gate2_lock.json` (`scripts/gate2_lock.py`; check with `--check`) records SHA-256 of the 7 dataset files and manifests, `kb1_index_v2`, `corpus_clean.v2.jsonl`, `parameter_evidence.v2.json` with its sources and PubMed snapshot, trust pins, extractor (gemma3:27b, Ollama digest, prompt hash), router (model, prompt hash, evidence format, facts, decisions v2) and the label maps. Label maps written before any annotation run: `benchmarks/manifests/label_maps/` (Zheng68k per §6.2 plus HPCA-main and Monaco-fine maps; PBMC-12k and Baron copied unchanged from their earlier frozen protocols, source hashes recorded). Annotation ARI added to both annotation scorers (O1b). The G3 runner must call `verify_lock()` first. | §9 G2 condition met; §5 now refers to `kb1_index_v2` and `parameter_evidence.v2.json`. | No |
| 2026-12-10 | **Router evidence format v2: evidence species shown.** Router decisions v1 (`benchmarks/router/decisions.v1.json`) used RAG for paul15 and ts_lung only; for paul15 (mouse) the router assumed the human bone-marrow papers were mouse, because the prompt asked it to weigh species but listed only title and value per paper. Evidence records now carry `species` (human for all 15; the review accepted human data only) and each evidence line shows it. Prompt template unchanged. All 7 decisions re-run as v2; **v2 is used for A3**, v1 and its error are reported. | Fixes a missing fact in the router input. Decided by the team before any clustering, so no outcome data was seen. | No |
| 2026-12-10 | **Arm A3 added: router + verified RAG.** `src/agents/router_agent.py` (prompt SHA-256 recorded per decision) asks gemma3:27b, temperature 0, whether the verified reported-use evidence for the tissue applies to the dataset, given only pre-clustering facts (tissue, species, sample, platform, cell count; `benchmarks/router/dataset_facts.v1.json`) and the evidence titles and values. A3 = A2 if yes, else A0; the router cannot promote evidence the verifier rejected. Model failure → rule (≥3 verified papers), logged. Analysis: A3 − A0 with the same paired test as A2 − A0; A3 vs A2; agreement of the router with the rule. Router prompt, facts and code committed before any A3 decision on a benchmark dataset. Also in the app pipeline: data → router → (parameter → verifier) or straight to analysis. | Team request: decide per dataset whether RAG should be used. Added as a new arm so A0–A2 and their hypotheses are unchanged. | No |
| 2026-12-10 | **Pipeline switched to Gate 2 inputs.** `src/config/settings.py` now names the KB-1 index (`kb1_index_v2`), evidence manifest (`parameter_evidence.v2.json`) and resolution extractor (`gemma3:27b`, regex fallback logged per claim). A1 reads the resolution sentence by sentence from the retrieved chunks (top k = 6, unchanged), as in the extraction test; LLM answers are cached by model, prompt hash and sentence. A1 now excludes reviewed-manifest records, which feed A2 only. mito_pct and n_pcs keep the regex (identical across arms). Smoke run: A1 = 0.7 (no claim, fallback) / 1.0 / 0.5 / 0.5 and A2 = 0.9 / 0.7 / 0.5 / 0.5 for PBMC / pancreas / lung / bone marrow. | With the v2 manifest the reviewed records would otherwise have become A1's first claim, mixing the arms. No outcome data used. | No |
| 2026-12-10 | **Extractor chosen: gemma3:27b** (Ollama, digest in `benchmarks/extraction_test/results.v1.json`). Extraction test 203 passages: gemma3:27b 0.956, llama3.1 0.901, mistral 0.901, regex 0.862 (McNemar p ≤ 0.0034 vs each). Retrieval test 52 queries: v2 index + re-rank R@5 1.000 lenient / 0.385 strict vs v1 0.231 / 0.000. Gold labels by Claude (AI). | §6.4 selection, made on the extraction set only, before Gate 2. mistral and gemma3:27b were the other local models tested. | No |
| 2026-12-10 | **Verified-arm evidence rule (A2).** The verifier now promotes the **median** resolution when **≥3 distinct publications** with **exactly the dataset's tissue** (not 'general') have reviewed, verified *reported-use* records (review sheet `benchmarks/evidence_review/resolution_candidates.v1.csv`: first pass by Claude (AI) accepted 18; a team member then removed 3 (PMC13738982, PMC13809634, PMC13840451); result 15 papers: PBMC 4 → 0.9, pancreas 4 → 0.7, lung 4 → 0.5, bone marrow 3 → 0.5). Compatible evidence: Leiden **or Louvain**; n_pcs equal to the pipeline's, or both within 20–50. **Harmony status is recorded but not matched** (amended same day: 89 of 153 candidate statements come from Harmony-integrated analyses, so requiring a match left pancreas with 1 eligible paper and made consensus impossible; Harmony corrects only the PCA embedding before the neighbour graph the resolution acts on). Below 3 papers the previous behaviour is unchanged (default kept). Code: `src/rag/evidence.py`, `src/agents/verifier_agent.py`; tests: `tests/agents/test_verifier_consensus.py`. | Under the previous rule only explicit recommendations with exactly matching preprocessing could be promoted, which almost no publication provides, so A2 could not differ from A0 by construction. Chosen by the team before any journal run. Limitations to report: Louvain and Leiden resolutions are not on identical scales; resolutions from batch-integrated analyses are applied to unintegrated data. | No |
| 2026-12-10 | KB-1 corpus source papers of all seven benchmark datasets excluded from the corpus (`scripts/expand_pmc_corpus.py`, `EXCLUDED_DOIS`). | Prevents retrieval from returning a dataset's own publication. | No |

## 11. To confirm before tagging (G1)

Confirmed by the team on 2026-12-10:

- [x] The lineage level is the target level for O1a and O1b. The 11-class level is reported without a target.
- [x] The baseline resolution is 0.7 for all datasets.
- [x] The references are HPCA (lineage), Monaco (fine) and Segerstolpe (pancreas).
- [x] The additional datasets are Muraro pancreas, one Tabula Sapiens tissue and one labelled lung dataset (§2.2). Either ≥6 total is reachable by G2, or O2 is reported descriptively.
- [x] QC thresholds in §3 are acceptable.
