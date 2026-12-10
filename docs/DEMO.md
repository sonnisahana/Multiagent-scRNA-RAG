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

1. **Home**: what the system does and the headline results.
2. **Analyse data → example 01 (PBMC)**: run it; on **Results** show the UMAP and the HIGH-confidence
   annotations where all three methods agree.
3. **Example 04 (mouse bone marrow)**: on **Evidence & decisions** the router skips the literature
   ("published papers use human samples").
4. **Example 05 (lung)**: the router uses the literature; resolution 0.5 comes from the median of
   verified lung papers, each with its quoted passage.
5. **Check a paper**: run `VERIFIED_PBMC_gout…` with sample "healthy donors" (verified, but flagged:
   disease samples), then with "PBMC from gout patients" (used), then `FAIL_mouse…`.
6. **Phoenix** (http://localhost:6006): open the trace of a run — retrieval documents, gemma3:27b
   calls, verifier outcomes and the router decision; project `scrna-rag-retrieval` shows the
   LLM-judge relevance annotations.

A finished job can be opened directly: `http://localhost:8501/?page=Results&job=<job id>`.
