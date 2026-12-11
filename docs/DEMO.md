# Running the demo

Four windows, in this order (PowerShell, from the project folder):

| # | What | Command | Address |
|---|---|---|---|
| 1 | Ollama (local LLMs) | already running as a service; check with `ollama list` (needs `gemma3:27b`) | http://localhost:11434 |
| 2 | Phoenix (traces, optional) | `venv-phoenix\Scripts\phoenix serve` | http://localhost:6006 |
| 3 | API | `$env:TRACING="1"; venv\Scripts\python -m uvicorn src.api.main:app --port 8000` | http://localhost:8000/docs |
| 4 | App | `venv\Scripts\python -m streamlit run src/ui/app.py` | http://localhost:8501 |

First time only: `venv\Scripts\python scripts\build_examples.py` (creates `examples/`).

## Suggested 10-minute demo

The app moves you along by itself: pressing **Run** opens **Progress**, and the finished run opens **Results**. From there each page ends with a **Next →** button (Evidence & decisions → Review → Report).

**How the resolution is chosen:** the data choose it (stability selector: the most reproducible Leiden partition
across 20 subsamples, about 2 minutes for 3,000 cells), and the literature checks it (verified papers, the indexed
corpus and a live PubMed Central search). Published values are shown, never copied.

1. **Home**: what the system does and the headline results.
2. **Analyse data → example 01 (PBMC)**: run it. On **Results**, show the UMAP, the stability curve with the
   published values as ticks underneath, and the **Other stable choices** (0.1 → 3 clusters, 0.5 → 7, 0.8 → 8).
   Press **Re-run at 0.5** to show a finer, nearly as stable partition.
3. **Evidence & decisions**: the literature table (verified / indexed / live PubMed) and the verdict
   ("within the published range 0.1–2 …"). The router explains why the verified papers do or do not fit.
4. **Example 04 (mouse bone marrow)**: the router rejects the human papers; the data still choose a value.
5. **Example 05 (lung)** or **06 (human bone marrow)**: compare a different tissue's curve and literature.
6. **Check a paper**: run `VERIFIED_PBMC_gout…` with sample "healthy donors" (verified, but flagged:
   disease samples), then with "PBMC from gout patients" (used), then `FAIL_mouse…`.
7. **Phoenix** (http://localhost:6006): open the trace of a run — retrieval documents, gemma3:27b
   calls, verifier outcomes and the router decision; project `scrna-rag-retrieval` shows the
   LLM-judge relevance annotations.

A finished job can be opened directly: `http://localhost:8501/?page=Results&job=<job id>`.
