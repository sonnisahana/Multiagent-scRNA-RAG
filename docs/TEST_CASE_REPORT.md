# Test Case Report: Multi-Agent RAG Framework for scRNA-seq Analysis

**Project:** A Multi-Agent Retrieval-Augmented Framework for Reliable scRNA-seq UMAP Analysis and Cell Type Annotation
**Report date:** 2026-12-10 (updated after the full run) · **Code version:** branch `paper/journal-v1` · **Frozen inputs:** tag `gate2-frozen`

This report summarises the results of every test case run on the project. It follows the
standard structure: test plan, test case specifications (Test Case ID, Objective,
Pre-requisite, Steps, Input Data, Expected Result, Actual Result, Status) and an execution
summary with a defect log.

---

## 1. Test plan

### 1.1 Scope of testing

| In scope | Out of scope |
|---|---|
| Five agents (Data, Router, Parameter, Verifier, Analysis, Annotation) and the LangGraph orchestrator | User-interface layout (Streamlit app); tested manually only |
| RAG components: KB-1 retrieval, resolution extraction, evidence verification, reviewed-evidence retrieval | Web deployment and multi-user load |
| scRNA-seq pipeline: QC, normalisation, PCA, neighbours, Leiden, UMAP, markers | |
| Benchmark harnesses and reproducibility controls (Gate 2 lock) | |
| Scientific acceptance tests for objectives O1 (annotation) and O2 (RAG vs defaults) | |

### 1.2 Testing approach

| Level | What it checks | How |
|---|---|---|
| **Unit** | One function or class in isolation (e.g. consensus scoring, tissue normalisation) | `pytest`, synthetic inputs, LLM and network mocked |
| **Integration** | Components working together (Parameter → Verifier, API → worker, agent graph) | `pytest` on small real data (PBMC3k) and frozen fixtures |
| **System** | The whole pipeline end to end on a real dataset | `tests/orchestrator/test_graph.py` (data → router → … → annotation) |
| **Evaluation / acceptance** | Whether the system meets the project objectives on real benchmark data | Pre-registered protocol (`PROTOCOL.md`), frozen inputs, fixed thresholds |

Test design techniques used: equivalence partitioning (valid, invalid and missing evidence),
boundary values (n_pcs 20/50, consensus at 2 vs 3 papers, resolution range 0–3), negative
and adversarial testing (fabricated PMIDs, tampered hashes), and regression tests for every
fixed defect.

### 1.3 Resources and environment

| Item | Value |
|---|---|
| OS / hardware | Windows 11 Pro, NVIDIA RTX A5000 (24 GB) |
| Software | Python 3.14, pytest 9.1, Scanpy, LangGraph; R 4.6.1 with SingleR 2.14.0 and celldex 1.22.0 |
| Local LLMs (Ollama) | gemma3:27b (chosen extractor and router), llama3.1 8B, mistral 7B |
| Test data | PBMC3k (functional tests); 7 benchmark datasets: Zheng68k, PBMC-12k, Baron, Muraro, Paul15, Tabula Sapiens Lung and Bone Marrow |

### 1.4 Timeline

| Milestone | Date | Status |
|---|---|---|
| Protocol frozen (G1) | 2026-12-12 | Done early |
| Inputs frozen by checksum (G2) | 2026-12-20 | Done 2026-12-10 (`gate2-frozen`) |
| Full benchmark run (G3) | 2026-12-27 | Done 2026-12-10 (7 datasets) plus 3 held-out datasets |
| Analysis and tables | 2026-12-28 to 31 | Not started |

### 1.5 Risk management

| Risk | Control |
|---|---|
| Results tuned after seeing outcomes | Protocol, test sets and code committed **before** each run; later changes logged in `PROTOCOL.md` §10 |
| Labels leaking into a method | Labels loaded only after predictions; tests assert label columns are absent; router facts exclude labels |
| Silent changes to data, models or prompts | `reproducibility/gate2_lock.json` (SHA-256 of every frozen input); runs refuse to start on mismatch |
| LLM unavailable or non-deterministic | Temperature 0, answers cached by model + prompt hash; logged fallback (regex / paper-count rule) |

---

## 2. Test case specifications: functional tests (automated)

Each test case below covers one component. Its automated checks are in the named test file;
the counts are from the run of 2026-12-10.

### TC-01: Data loading

| Field | Description |
|---|---|
| Test Case ID | TC-01 |
| Test Case Objective | Load `.h5ad` files and reject unsupported or already-normalised input |
| Pre-requisite | Python environment installed; PBMC3k raw file present |
| Steps | 1. Load a valid `.h5ad`. 2. Load a file with an unknown extension. 3. Load a log-normalised matrix |
| Input Data | `data/raw/pbmc3k/pbmc3k_raw.h5ad`; a `.txt` file; a normalised AnnData |
| Expected Result | Valid file loads; the other two raise a clear error |
| Actual Result | As expected (`tests/io/test_readers.py`, `tests/agents/test_agents.py`: 3 + 7 checks) |
| Status | **PASS** |

### TC-02: Preprocessing and clustering pipeline

| Field | Description |
|---|---|
| Test Case ID | TC-02 |
| Test Case Objective | QC, normalisation, HVG, scaling, PCA, neighbours, Leiden and UMAP behave as specified and reproducibly |
| Pre-requisite | TC-01 passed |
| Steps | Run each step on PBMC3k; rerun Leiden with the same seed; enable and disable Harmony |
| Input Data | PBMC3k; synthetic multi-batch data for Harmony |
| Expected Result | QC removes cells, raw counts kept, 2,000 HVGs, PCA embedding written, identical clusters for the same seed, Harmony used only when enabled |
| Actual Result | As expected (`tests/pipeline/*`: 18 checks) |
| Status | **PASS** |

### TC-03: KB-1 retrieval and resolution extraction

| Field | Description |
|---|---|
| Test Case ID | TC-03 |
| Test Case Objective | The pipeline uses the frozen index, evidence file and extractor; extraction handles integers, ranges, LLM failure and caching correctly |
| Pre-requisite | `kb1_index_v2` built; Ollama running (LLM mocked in tests) |
| Steps | 1. Check settings. 2. Extract from a chunk with "resolution of 1". 3. Extract from "tested 0.2–1.0". 4. Simulate Ollama down. 5. Repeat a call to test the cache |
| Input Data | Synthetic Methods chunks; mocked gemma3:27b responses |
| Expected Result | Only sentences that mention "resolution" are sent; 1 → 1.0; a range → no value; LLM down → regex fallback, recorded; repeated call served from cache |
| Actual Result | As expected (`tests/rag/test_resolution_extractor.py`: 12 checks) |
| Status | **PASS** |

### TC-04: Evidence verification (Verifier agent)

| Field | Description |
|---|---|
| Test Case ID | TC-04 |
| Test Case Objective | A claim is accepted only if its publication, passage, tissue, method and context are authentic and applicable; anything else fails closed |
| Pre-requisite | Evidence manifest and PubMed snapshot present; trust pin set |
| Steps | Submit genuine claims, then fabricated PMIDs, a PMC id used as a PMID, tampered snapshot/source/passage hashes, wrong tissue, wrong value, wrong method |
| Input Data | `parameter_evidence.v1/v2.json`, fixture manifests, 20 adversarial claims |
| Expected Result | Genuine claims verified; every tampered or mismatched claim rejected with the right reason; config falls back to the trusted default |
| Actual Result | As expected (`test_evidence_verification`, `test_verifier*`, `test_real_publication_evidence`, `test_reviewed_evidence_integration`: 66 checks; adversarial detection rate test passes) |
| Status | **PASS** |

### TC-05: Reported-use consensus rule (verified arm A2)

| Field | Description |
|---|---|
| Test Case ID | TC-05 |
| Test Case Objective | The resolution is changed only when ≥3 distinct same-tissue papers agree, and is set to their median |
| Pre-requisite | TC-04 passed |
| Steps | Submit 3 papers; 2 papers; 'general'-tissue papers; a duplicated paper; n_pcs inside and outside 20–50; differing tissue spellings |
| Input Data | Fixture reported-use records (values 0.4, 0.6, 1.0) |
| Expected Result | 3 papers → median 0.6; 2 papers → default kept; general/duplicate not counted; n_pcs 12 rejected; `bone_marrow` = `bone marrow` |
| Actual Result | As expected (`tests/agents/test_verifier_consensus.py`: 9 checks) |
| Status | **PASS** |

### TC-06: Router agent (arm A3)

| Field | Description |
|---|---|
| Test Case ID | TC-06 |
| Test Case Objective | The router decides use/skip RAG from pre-clustering facts only, never sees labels, and falls back safely |
| Pre-requisite | Evidence v2; router prompt committed |
| Steps | 1. Pass facts that include label fields. 2. Simulate model failure and malformed output. 3. Repeat a decision. 4. Route the graph with use_rag = false |
| Input Data | Dataset facts (`benchmarks/router/dataset_facts.v1.json`); mocked model answers |
| Expected Result | Label fields never reach the prompt; evidence species shown; failure → ≥3-papers rule; cached decision reused; skip goes straight to Analysis; A3 is always A2 or A0 |
| Actual Result | As expected (`tests/agents/test_router_agent.py`: 8 checks) |
| Status | **PASS** |

### TC-07: Annotation methods and consensus

| Field | Description |
|---|---|
| Test Case ID | TC-07 |
| Test Case Objective | Marker, KB-2 and SingleR votes are combined correctly; unsupported or pruned labels become Unassigned; Unassigned counts as wrong |
| Pre-requisite | Frozen label maps |
| Steps | Score unanimous, majority, tie and single-vote cases; score predictions with Unassigned; relabelled predictions for ARI |
| Input Data | Synthetic votes and label frames |
| Expected Result | 3/3 → HIGH, 2/3 → MED, tie → LOW; a single vote is not HIGH; Unassigned lowers accuracy and coverage; ARI = 1 for a consistent relabelling |
| Actual Result | As expected (`test_consensus`, Baron/PBMC-12k annotation tests: 20 checks) |
| Status | **PASS** |

### TC-08: Orchestration, retries and audit trail

| Field | Description |
|---|---|
| Test Case ID | TC-08 |
| Test Case Objective | The agent graph runs end to end, retries failed steps, gives up cleanly, and exports an audit trail |
| Pre-requisite | All agents importable; PBMC3k present |
| Steps | 1. Run the full graph on PBMC3k. 2. Force validation failures. 3. Export the audit |
| Input Data | PBMC3k (tissue PBMC) |
| Expected Result | Router decides first; annotations produced; claims verified only if RAG was used; retries then advance; audit JSON written |
| Actual Result | As expected (`tests/orchestrator/*`: 5 checks; the router skipped RAG for PBMC3k because the PBMC values disagree) |
| Status | **PASS** |

### TC-09: API, worker and failure handling

| Field | Description |
|---|---|
| Test Case ID | TC-09 |
| Test Case Objective | The REST API validates input and the worker reports failures and timing |
| Pre-requisite | FastAPI app importable |
| Steps | Call health; upload a bad extension; run with a missing file; query an unknown job; run on preprocessed data |
| Input Data | Test client requests |
| Expected Result | 200 for health; 4xx for bad input; failed status written; pipeline within the time budget |
| Actual Result | As expected (`tests/integration/*`: 14 checks, including the demo endpoints: examples, use-example path safety, PDF-only paper check, dataset context) |
| Status | **PASS** |

### TC-10: Benchmark harnesses (arm parity and label isolation)

| Field | Description |
|---|---|
| Test Case ID | TC-10 |
| Test Case Objective | Arms differ **only** in resolution, share one neighbour graph, never see labels, and write checksummed outputs |
| Pre-requisite | Prepared benchmark artifacts |
| Steps | Build arm configs with real agents; check every non-resolution field; check label columns are absent; check seeds and ledgers |
| Input Data | PBMC-12k and Baron fixtures; PBMC3k for the journal runner |
| Expected Result | Parity holds; A1 never uses reviewed (A2) records; labels absent; same seed → same partition; outputs hashed |
| Actual Result | As expected (three-arm, ablation, preparation and journal-runner tests: 58 checks) |
| Status | **PASS** |

### TC-11: Reproducibility lock (Gate 2)

| Field | Description |
|---|---|
| Test Case ID | TC-11 |
| Test Case Objective | Any change to a frozen input (data, index, evidence, model, prompt, label map) is detected before a run |
| Pre-requisite | `reproducibility/gate2_lock.json` committed |
| Steps | 1. Verify the committed lock. 2. Alter a label-map hash and the router prompt hash in a copy. 3. Verify with no lock file |
| Input Data | Committed lock; edited copy |
| Expected Result | Committed lock verifies; each change is named in the error; missing lock refused |
| Actual Result | As expected (`tests/reproducibility/test_gate2_lock.py`: 3 checks; `scripts/gate2_lock.py --check` also verifies all 7 dataset files) |
| Status | **PASS** |

### TC-12: Reporting

| Field | Description |
|---|---|
| Test Case ID | TC-12 |
| Test Case Objective | Scorecard, citation list and composition flags are computed correctly |
| Pre-requisite | None |
| Steps | Build a scorecard; deduplicate citations; flag compositions |
| Input Data | Synthetic results |
| Expected Result | Correct values, no duplicate citations |
| Actual Result | As expected (`tests/reporting/test_reporting.py`: 3 checks) |
| Status | **PASS** |

### TC-13: Demo front end, examples and paper check

| Field | Description |
|---|---|
| Test Case ID | TC-13 |
| Test Case Objective | The Streamlit app runs every page against the API, example datasets run end to end, and "Check a paper" returns a verdict |
| Pre-requisite | API (`uvicorn src.api.main:app`), Streamlit (`streamlit run src/ui/app.py`), Ollama, examples built (`scripts/build_examples.py`) |
| Steps | 1. Run example 04 (mouse bone marrow) and 05 (lung) through the API. 2. Check the six example papers. 3. Open Home, Analyse data, Results, Evidence & decisions and Check a paper in headless Chromium (Playwright) and screenshot |
| Input Data | `examples/datasets/*.h5ad`, `examples/papers/*.pdf` |
| Expected Result | Mouse → router skips RAG; lung → router uses RAG, resolution 0.5 from the 3-paper median; each paper gets the verdict in its file name; pages render with no console errors |
| Actual Result | As expected. Mouse: skipped ("human samples, not comparable"); lung: 0.5 via `verified_reported_use_consensus`, 6 claims shown; all six papers matched their expected verdict; 5 pages rendered, 0 console errors. Found and fixed D-12 and D-13 during this test |
| Status | **PASS** (after D-12, D-13) |

### TC-14: Observability (Arize Phoenix tracing)

| Field | Description |
|---|---|
| Test Case ID | TC-14 |
| Test Case Objective | With `TRACING=1`, retrievals, LLM calls, verifier outcomes and router decisions reach Phoenix; with tracing off nothing changes |
| Pre-requisite | Phoenix server running (`venv-phoenix\Scripts\phoenix serve`) |
| Steps | 1. Traced retrieval + paper check. 2. Query the Phoenix REST API for the project's spans. 3. Run the full test suite with tracing off |
| Input Data | One retrieval query; example paper PDF |
| Expected Result | RETRIEVER span with documents and an LLM span arrive; test suite unaffected |
| Actual Result | Spans `kb1_retrieval` (5 documents) and `ChatCompletion` received; 231/231 tests pass with tracing off |
| Status | **PASS** |

---

## 3. Test case specifications: evaluation and acceptance tests

These test the project objectives on real data. Thresholds were fixed in `PROTOCOL.md`
before any run. A FAIL here means a target was not reached, not that the code is broken.

### TC-EV-01: Retrieval quality (old vs cleaned index)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-01 |
| Test Case Objective | Measure whether the cleaned, expanded KB-1 finds known source papers better than the original |
| Pre-requisite | Both indexes built; queries frozen in git before the run |
| Steps | Run `scripts/eval_retrieval.py` (52 queries, 4 tissues × 13 phrasings) |
| Input Data | `benchmarks/retrieval_test/queries.v1.csv`; known sources from the evidence review sheet |
| Expected Result | Recall@1, recall@5 and MRR reported; the cleaned index improves on the original |
| Actual Result | Recall@5 (pipeline re-ranking): original 0.231 → cleaned **1.000** (any known source); 0.000 → **0.385** (verified papers only) |
| Status | **PASS** |

### TC-EV-02: Parameter extraction accuracy

| Field | Description |
|---|---|
| Test Case ID | TC-EV-02 |
| Test Case Objective | Choose the most accurate resolution extractor on hand-labelled passages |
| Pre-requisite | 203 passages and gold labels frozen in git before the run; 70 "no value" labels checked by a team member |
| Steps | Run `scripts/eval_extraction.py` for regex, llama3.1, mistral, gemma3:27b |
| Input Data | `benchmarks/extraction_test/passages.v1.csv`, `gold_labels.v1.csv` |
| Expected Result | Exact-match accuracy reported; best extractor chosen on this set only |
| Actual Result | regex 0.862, llama3.1 0.901, mistral 0.901, **gemma3:27b 0.956** (McNemar p ≤ 0.0034 vs each); gemma3:27b adopted |
| Status | **PASS** |

### TC-EV-03: Verifier sensitivity (O3a)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-03 |
| Test Case Objective | The verifier rejects ≥90% of defective claims on both the synthetic and the realistic set |
| Pre-requisite | Synthetic set (20 adversarial claims); realistic set (≥30 defective + ≥10 correct claims from real passages) |
| Steps | Run the verifier on both sets; compute sensitivity and specificity with Wilson intervals |
| Input Data | Synthetic adversarial claims; realistic set |
| Expected Result | Sensitivity ≥ 90% on both sets |
| Actual Result | Synthetic set: detection-rate test passes. Realistic set (`benchmarks/verifier_test/`, 53 claims built before running): **sensitivity 38/38 = 1.000** (95% CI 0.908–1.000), **specificity 15/15 = 1.000** (0.796–1.000); every rejection had the expected reason (tissue_mismatch, identifier_conflict, value_mismatch, malformed_evidence, missing_evidence) |
| Status | **PASS** |

### TC-EV-04: Router decisions on benchmark datasets

| Field | Description |
|---|---|
| Test Case ID | TC-EV-04 |
| Test Case Objective | The router makes one recorded, label-free decision per dataset that is consistent with the evidence it was given |
| Pre-requisite | Router, prompt and dataset facts committed before deciding |
| Steps | Run the router on the 7 datasets (v1), fix defect D-08, re-run (v2) |
| Input Data | `benchmarks/router/dataset_facts.v1.json`; evidence v2 |
| Expected Result | 7 decisions with reasons; mouse data with human evidence → skip |
| Actual Result | v1: Paul15 wrongly "use" (FAIL → defect D-08). v2: RAG used for TS Lung only; Paul15 correctly skipped |
| Status | **PASS** (after D-08) |

### TC-EV-05: O2, RAG vs default clustering (Gate 3 run)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-05 |
| Test Case Objective | Test whether the verified RAG resolution (A2) gives higher ARI than the 0.7 default (A0) across ≥6 datasets (exact Wilcoxon, p < 0.05) |
| Pre-requisite | Gate 2 lock verified; runner and analysis script committed before the run |
| Steps | `python -m src.benchmarks.journal_run <datasets>` (A0–A3, C1–C4, 30 seeds) then `scripts/analyze_journal_run.py` |
| Input Data | 7 benchmark datasets |
| Expected Result | Per-dataset paired tests and the across-dataset test reported |
| Actual Result | All 7 datasets complete. A2 − A0: +0.008 (PBMC-12k), +0.021 (TS Bone Marrow), +0.010 (TS Lung), −0.002 (Zheng68k), −0.021 (Paul15), 0 (Baron, Muraro); exact Wilcoxon p = 0.625. A1 − A0: 2 up / 3 down (down to −0.192), p = 0.44. C2 stability selector beats A2 on 5 of 7 datasets (up to +0.44) |
| Status | **FAIL** (O2 not supported: no significant improvement; verification removes the large losses of unverified values) |

### TC-EV-06: O1a, cluster-level annotation accuracy ≥ 75%

| Field | Description |
|---|---|
| Test Case ID | TC-EV-06 |
| Test Case Objective | SingleR lineage labels are correct for ≥75% of clusters on each annotation dataset |
| Pre-requisite | Label maps frozen; A0 clustering (Leiden 0.7, seed 0) |
| Steps | `python -m src.benchmarks.o1_annotation zheng68k pbmc12k baron`; `python -m scripts.summarize_o1` |
| Input Data | Zheng68k, PBMC-12k, Baron; HPCA / Segerstolpe references |
| Expected Result | ≥ 0.75 on each dataset |
| Actual Result | Zheng68k **0.897** (35/39); PBMC-12k **0.583** (7/12); Baron **0.684** (13/19) |
| Status | Zheng68k **PASS**; PBMC-12k **FAIL**; Baron **FAIL** |

### TC-EV-07: O1b, Zheng68k annotation ARI ≥ 0.75 and accuracy ≥ 80%

| Field | Description |
|---|---|
| Test Case ID | TC-EV-07 |
| Test Case Objective | SingleR-HPCA lineage annotation on Zheng68k reaches ARI ≥ 0.75 and cell accuracy ≥ 0.80 |
| Pre-requisite | As TC-EV-06 |
| Steps | As TC-EV-06 |
| Input Data | Zheng68k (68,579 cells, 39 clusters) |
| Expected Result | ARI ≥ 0.75 and accuracy ≥ 0.80 |
| Actual Result | ARI **0.622**, accuracy **0.774**. Cause: SingleR pruning marked two correct "T cell" calls (10,758 cells) as Unassigned, and one cluster mixes NK and T cells. Post hoc, not used for the verdict: unpruned accuracy 0.870, ceiling for this clustering 0.898 |
| Status | **FAIL** |

### TC-EV-08: Exploratory arms on held-out datasets (post hoc)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-08 |
| Test Case Objective | Test whether an LLM-only choice (L1) or a literature-informed hybrid (H1: expected cell-type count + stability) improves on the stability selector, on datasets unused in their design |
| Pre-requisite | Arms, held-out data, facts and router decisions committed before any held-out run |
| Steps | Run He Blood, Lawlor, Segerstolpe through the journal runner; `src/benchmarks/exploratory_arms.py` on all 10 datasets |
| Input Data | 7 development + 3 held-out datasets |
| Expected Result | H1 > C2 on held-out datasets |
| Actual Result | H1 chose the same resolution as C2 on 9 of 10 datasets (all 3 held-out); on Zheng68k +0.005. L1 beats the 0.7 default on 7 of 10 but stays below C2. Held-out datasets reproduce the main pattern (A1 down to −0.20; A2/A3 never below A0) |
| Status | **FAIL** (no improvement over C2; reported as a negative exploratory result) |

### TC-EV-09: LLM-judge retrieval evaluation (Phoenix evals)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-09 |
| Test Case Objective | Rate every retrieved passage with an independent LLM judge and compare with the known-source ground truth |
| Pre-requisite | 52 queries traced to Phoenix project `scrna-rag-retrieval` |
| Steps | `scripts/phoenix_eval_retrieval.py` (Phoenix RetrievalRelevanceEvaluator, judge llama3.1) |
| Input Data | 260 retrieved documents |
| Expected Result | Judgements logged to Phoenix; precision and agreement reported |
| Actual Result | Precision@5 0.912; all 52 queries have a relevant passage; agreement with known-source labels only 0.496 (the judge accepts any clustering passage for the tissue) |
| Status | **PASS** (evaluation ran; shows LLM-judge relevance is lenient) |

### TC-EV-10: Closed-loop agent on a fresh held-out set (post hoc)

| Field | Description |
|---|---|
| Test Case ID | TC-EV-10 |
| Test Case Objective | Test whether a closed-loop agent (LLM lists expected cell types and markers; label-free diagnostics; LLM or rule decides raise/lower/accept) beats the stability selector C2 on data never used in design |
| Pre-requisite | Agent v2 frozen and committed (`58417a1`); held-out tissues chosen by a rule fixed before download; labels not inspected |
| Steps | `python -m scripts.eval_closed_loop heldout` |
| Input Data | Tabula Sapiens Kidney, Pancreas, Skin, Prostate (10x 3′ v3) |
| Expected Result | CL-LLM or CL-rule mean ARI above C2 |
| Actual Result | A0 0.375, C2 0.664, CL-rule 0.664 (same choice as C2 on all four), CL-LLM 0.473, oracle 0.665. Over 14 datasets: CL-LLM worse than C2 on 8 (p = 0.0078); C2 better than A0 on 12 of 14 (+0.212, p = 0.0023) |
| Status | **FAIL** (no gain over C2; the LLM's decisions reduce accuracy). Flaw D-16 found after the run |

---

## 4. Execution summary

### 4.1 Automated tests (run of 2026-12-10)

| Level | Test files | Tests | Passed | Failed | Skipped |
|---|---|---|---|---|---|
| Unit + integration (agents, RAG, pipeline, API, reporting) | 25 | 150 | 150 | 0 | 0 |
| Benchmark harness tests | 11 | 77 | 77 | 0 | 0 |
| System (end-to-end graph, retries, audit) and reproducibility | 4 | 8 | 8 | 0 | 0 |
| **Total** | **40** | **235** | **235** | **0** | **0** |

Command: `venv\Scripts\python -m pytest -q` (≈125 s, run of 2026-12-10 evening).

### 4.2 Evaluation and acceptance tests

| Test case | Status |
|---|---|
| TC-EV-01 Retrieval | PASS |
| TC-EV-02 Extraction | PASS |
| TC-EV-03 Verifier sensitivity | PASS (38/38, 15/15) |
| TC-EV-04 Router decisions | PASS (after D-08) |
| TC-EV-05 O2 clustering | FAIL (no significant effect) |
| TC-EV-06 O1a | 1 PASS, 2 FAIL |
| TC-EV-07 O1b | FAIL |
| TC-EV-08 Exploratory hybrid (held-out) | FAIL (no gain over C2) |
| TC-EV-09 LLM-judge retrieval eval | PASS |
| TC-EV-10 Closed-loop agent (fresh held-out) | FAIL (no gain over C2) |

### 4.3 Defect log (defects found by testing)

| ID | Defect | Found by | Fix | Status |
|---|---|---|---|---|
| D-01 | `.gitignore` written in UTF-16 by PowerShell, so git ignored new files | Missing files after commit | Rewrote in UTF-8; re-committed missed files | Closed |
| D-02 | Off-topic corpus papers tagged as tissue "general" and accepted by the verifier | Corpus audit | Tagged "other"; corpus and index rebuilt | Closed |
| D-03 | New n_pcs compatibility rule broke 4 three-arm tests | Regression suite | Rule: equal, or both within 20–50 | Closed |
| D-04 | Excel would turn review IDs such as `8e26970082` into numbers | Data check before review | IDs prefixed with "c" | Closed |
| D-05 | Git line-ending conversion would change hash-pinned evidence files on clone | Fresh-clone test | `.gitattributes -text`; clone verified byte-identical | Closed |
| D-06 | With evidence v2, arm A1 would take A2's reviewed records as its claim | Code review + TC-10 | A1 excludes reviewed records; regression test added | Closed |
| D-07 | Reviewed-evidence retriever treated `bone_marrow` ≠ `bone marrow` | TC-05 design | Shared tissue normalisation | Closed |
| D-08 | Router assumed human evidence was mouse (Paul15) | TC-EV-04 | Evidence species added to the prompt; decisions re-run (v2); logged in §10 | Closed |
| D-09 | rpy2 could not start R on this machine (no Rtools) | O1 run | SingleR called through Rscript with identical settings | Closed |
| D-10 | Regex extractor read ranges as values and missed integers | TC-EV-02 | gemma3:27b adopted; regex kept only as logged fallback | Closed |
| D-11 | Old index stored the PMC number in the `pmid` field | TC-EV-01 | Handled in evaluation; fixed in v2 corpus | Closed |
| D-12 | App annotation silently ran without SingleR (rpy2 cannot start R without Rtools) | TC-13 | `method_singler` uses the Rscript bridge | Closed |
| D-13 | PBMC-only marker panels labelled lung cells as blood types | TC-13 | Marker and KB-2 methods abstain on non-PBMC tissue; regression test added | Closed |
| D-14 | Evidence-review candidate finder required the word "cluster" and missed "annotated at resolution 0.8" (PMC13793541, rejected as range-only) | Paper check | Logged as a limitation; frozen evidence unchanged | Open (limitation) |
| D-15 | Paper check listed an out-of-range value (resolution = 10) as usable | TC-13 | Values outside (0, 3] are flagged, as for arm A1 | Closed |
| D-16 | Closed-loop agent v2 keeps its last resolution when it hits the step limit instead of the best visited (v1 had this safeguard) | TC-EV-10 | Not fixed: agent was frozen; reported with the result | Open (limitation) |

### 4.4 Traceability: objectives to test cases

| Objective / requirement | Test cases |
|---|---|
| O1: annotation (O1a cluster accuracy, O1b Zheng68k ARI/accuracy) | TC-07, TC-EV-06, TC-EV-07 |
| O2: RAG improves clustering over defaults | TC-03, TC-05, TC-06, TC-10, TC-EV-01, TC-EV-02, TC-EV-04, TC-EV-05, TC-EV-08, TC-EV-09, TC-EV-10 |
| O3a: verifier rejects unsafe claims | TC-04, TC-EV-03 |
| Reliability and reproducibility | TC-08, TC-09, TC-11, TC-14 |
| Demonstration and usability | TC-13 |

### 4.5 Open items

1. The 133 extraction gold labels that have a value are labelled by Claude (AI) and not yet checked by a person (the 70 "no value" labels were checked).
2. D-14: the evidence review may contain other false rejections where the final value is stated without the word "cluster".
3. He et al. Bone Marrow and Lung could not be downloaded (server errors), so the held-out set has 3 datasets instead of 5.
