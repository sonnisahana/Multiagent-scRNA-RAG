# Retrieval test (PROTOCOL.md §6.4)

`queries.v1.csv`: 52 queries, 4 tissues × 13 phrasings of "what clustering resolution is used for
this tissue" (template 9 is the pipeline's own query). Frozen in git before the run (`dbd8eb1`).

A retrieved chunk is correct when its paper is a known source for the tissue:
- **lenient**: any paper with a resolution statement for that tissue in the evidence review sheet (105 papers)
- **strict**: only the 15 verified evidence papers

Run: `python scripts/eval_retrieval.py` → `results.v1.json` (2026-12-10).

| Index | Mode | Lenient R@1 | R@5 | MRR@20 | Strict R@1 | R@5 | MRR@20 |
|---|---|---|---|---|---|---|---|
| v1 original | raw FAISS | 0.058 | 0.173 | 0.130 | 0.000 | 0.000 | 0.003 |
| v1 original | pipeline re-rank | 0.096 | 0.231 | 0.162 | 0.000 | 0.000 | 0.010 |
| v2 clean | raw FAISS | 0.288 | 0.558 | 0.438 | 0.000 | 0.096 | 0.058 |
| v2 clean | pipeline re-rank | **0.673** | **1.000** | **0.822** | 0.096 | 0.385 | 0.224 |

Known sources present in the index (lenient / strict): v1 PBMC 5/1, lung 5/0, pancreas 1/0, bone marrow 0/0;
v2 PBMC 36/4, lung 36/4, pancreas 18/4, bone marrow 15/3.

Notes for the paper:
- Most of the v1 → v2 gain is coverage: v1 holds 11 of the 105 known sources and none for bone marrow.
- The re-ranker promotes chunks whose paper is tagged with the query tissue; the lenient source set is
  also tissue-tagged, so part of the lenient re-rank gain comes from tagging. The strict level is the
  fairer measure of finding the *verified* evidence.
