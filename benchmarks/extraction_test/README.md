# Extraction test (PROTOCOL.md §6.4)

`passages.v1.csv`: 203 passages, the 153 review-sheet sentences that state a clustering resolution plus
50 distractors drawn with a fixed seed (`scripts/build_extraction_passages.py`). `gold_labels.v1.csv`:
correct answer per passage, labelled by Claude (AI) under rules fixed before labelling; all 70 "no value" labels were then checked by a team member (Sahana, 2026-12-10, `null_label_check.v1.csv`), with no changes. Rules:
one value used → that value; main and subclustering in one passage → the main value; parallel values
for different datasets → any of them; range explored without a final value → null; non-clustering
"resolution" → null. 133 passages have a value, 70 are null. Frozen in git before any run (`dbd8eb1`).

Run: `python scripts/eval_extraction.py` (pipeline regex and pipeline LLM prompt, temperature 0, one
passage per call) → `predictions_*.v1.jsonl`, `results.v1.json` (2026-12-10).

| Extractor | Accuracy (95% Wilson) | Value passages | Null passages | False values on null | Missed values |
|---|---|---|---|---|---|
| regex (`_RES`) | 0.862 (0.808–0.903) | 0.932 | 0.729 | 19 | 7 |
| llama3.1 8B | 0.901 (0.853–0.935) | 1.000 | 0.714 | 20 | 0 |
| mistral 7B | 0.901 (0.853–0.935) | 0.970 | 0.771 | 16 | 4 |
| **gemma3:27b** | **0.956 (0.918–0.977)** | 0.992 | 0.886 | 8 | 1 |

Paired exact McNemar, gemma3:27b vs regex p = 0.0001, vs llama3.1 p = 0.0034, vs mistral p = 0.0034.

**Chosen extractor: gemma3:27b** (best on this set, as §6.4 requires). Regex errors: ranges read as values
("explored 0.2–1.0" → 0.2) and integers missed ("resolution = 1"). The main remaining error for
every model is reporting a value when only a range was explored.
