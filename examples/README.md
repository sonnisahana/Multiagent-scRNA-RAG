# Demo examples

Regenerate with `python scripts/build_examples.py`. Files here are not committed.

## Datasets (Analyse data page)

| File | Cells | Tissue | Species | What it shows |
|---|---|---|---|---|
| `01_PBMC_pbmc3k_10x.h5ad` | 2,700 | PBMC | human | Fast first demo (2,700 cells). |
| `02_PBMC_He2020_blood.h5ad` | 1,407 | PBMC | human | Held-out dataset from the paper (1,407 cells). |
| `03_pancreas_Segerstolpe2016_islets.h5ad` | 2,127 | pancreas | human | Router skips RAG: evidence is from tumour papers. |
| `04_bone_marrow_Paul15_MOUSE.h5ad` | 2,730 | bone_marrow | mouse | Router skips RAG: human evidence, mouse data. |
| `05_lung_TabulaSapiens_3k_subsample.h5ad` | 3,000 | lung | human | Router uses RAG: verified lung evidence agrees on 0.5 (random 3,000-cell subsample). |
| `06_bone_marrow_TabulaSapiens_3k_subsample.h5ad` | 3,000 | bone_marrow | human | Router skips RAG: the verified bone-marrow papers are disease samples, this donor is healthy (random 3,000-cell subsample). |

## Papers (Check a paper page)

| File | What the check should show |
|---|---|
| `VERIFIED_PBMC_gout_PMC13325085.pdf` | Verified evidence (PBMC, 0.8). Used for a gout-PBMC dataset; flagged for healthy PBMC (disease samples). |
| `VERIFIED_bone_marrow_PMC13806390.pdf` | Verified evidence (bone marrow, 0.3). Flagged for a healthy dataset: osteoporosis samples. |
| `FLAG_tumour_lung_PMC13806175.pdf` | Verified lung evidence (0.5) from lung adenocarcinoma: applicability warning for healthy lung. |
| `FAIL_mouse_bone_marrow_PMC13684682.pdf` | Mouse study: not in the verified evidence; species mismatch for human data. |
| `FAIL_range_only_PBMC_PMC13845175.pdf` | Only a range of resolutions explored (0.01-0.2): no single value to use. |
| `FAIL_not_reviewed_PBMC_PMC13738982.pdf` | States a resolution (0.8) but was removed in the human review: not in the verified evidence. |

Suggested demo order: 01 (pipeline end to end) → 04 (router skips RAG for mouse data) → papers PASS, FLAG, FAIL.
