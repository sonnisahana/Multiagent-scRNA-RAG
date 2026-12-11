# src/api/main.py — FastAPI application (Member 4, Task 2)
from __future__ import annotations
import json, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from src.config.settings import settings
from src.config.logging_config import setup_logging
from src.api.models import (UploadResponse, RunRequest, RunResponse, StatusResponse,
                            ResultsResponse, AnnotationOut, ClaimOut, ReviewDecision)
from src.api.jobs import job_manager

setup_logging()
from src.observability.tracing import init_tracing  # noqa: E402
init_tracing()                                       # no-op unless TRACING=1
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
app = FastAPI(title=settings.app_name, version="1.0",
              description="Multi-agent RAG scRNA-seq pipeline API")

_ALLOWED = {".h5", ".h5ad", ".loom"}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "app": settings.app_name}


@app.post("/api/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    ext = Path(file.filename).suffix.lower()
    if ext not in _ALLOWED:
        raise HTTPException(400, f"Unsupported format {ext}; use .h5/.h5ad/.loom")
    file_id = uuid.uuid4().hex[:12] + ext
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    dest = Path(settings.upload_dir) / file_id
    dest.write_bytes(await file.read())
    return UploadResponse(file_id=file_id, filename=file.filename)


@app.post("/api/run", response_model=RunResponse)
async def run(req: RunRequest) -> RunResponse:
    fpath = Path(settings.upload_dir) / req.file_id
    if not fpath.exists():
        raise HTTPException(404, "file_id not found; upload first")
    if req.resolution is not None and not 0.01 <= req.resolution <= 5:
        raise HTTPException(400, "resolution must be between 0.01 and 5")
    job_id = job_manager.submit(str(fpath), req.tissue, req.disease, req.dataset_context, req.resolution)
    return RunResponse(job_id=job_id)


@app.get("/api/status/{job_id}", response_model=StatusResponse)
async def status(job_id: str) -> StatusResponse:
    s = job_manager.status(job_id)
    if s["status"] == "not_found":
        raise HTTPException(404, "job not found")
    return StatusResponse(job_id=job_id, **s)


def _load_results(job_id: str) -> dict:
    f = Path(settings.runs_dir) / job_id / "results.json"
    if not f.exists():
        raise HTTPException(404, "results not ready")
    return json.loads(f.read_text())


@app.get("/api/results/{job_id}", response_model=ResultsResponse)
async def results(job_id: str) -> ResultsResponse:
    d = _load_results(job_id)
    return ResultsResponse(job_id=job_id, n_clusters=d["n_clusters"],
                           annotations=[AnnotationOut(**a) for a in d["annotations"]],
                           claims=[ClaimOut(**c) for c in d["claims"]],
                           review_queue=d["review_queue"], config=d.get("config", {}),
                           router=d.get("router"), parameter_decisions=d.get("parameter_decisions", []),
                           resolution_choice=d.get("resolution_choice"),
                           literature_check=d.get("literature_check"), umap=d.get("umap"))


@app.get("/api/review/{job_id}", response_model=list[AnnotationOut])
async def review_queue(job_id: str) -> list[AnnotationOut]:
    d = _load_results(job_id)
    return [AnnotationOut(**a) for a in d["annotations"] if a["confidence"] == "LOW"]


@app.post("/api/review/{job_id}")
async def review_decision(job_id: str, decision: ReviewDecision) -> dict:
    run_dir = Path(settings.runs_dir) / job_id
    rf = run_dir / "review_decisions.json"
    decisions = json.loads(rf.read_text()) if rf.exists() else []
    decisions.append(decision.model_dump())
    rf.write_text(json.dumps(decisions, indent=2))
    return {"ok": True, "recorded": decision.model_dump()}


@app.get("/api/report/{job_id}")
async def report(job_id: str, fmt: str = "pdf") -> FileResponse:
    ext = {"pdf": "report.pdf", "html": "report.html", "json": "report.json"}.get(fmt)
    if ext is None:
        raise HTTPException(400, "fmt must be pdf|html|json")
    path = Path(settings.runs_dir) / job_id / ext
    if not path.exists():
        raise HTTPException(404, "report not generated")
    return FileResponse(str(path), filename=ext)


@app.get("/api/examples")
async def examples() -> dict:
    """Demo datasets and paper excerpts (build with scripts/build_examples.py)."""
    def _load(name: str) -> list:
        f = EXAMPLES / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    return {"datasets": _load("datasets/datasets.json"), "papers": _load("papers/papers.json")}


@app.post("/api/use-example/{name}", response_model=UploadResponse)
async def use_example(name: str) -> UploadResponse:
    src = EXAMPLES / "datasets" / Path(name).name
    if not src.exists() or src.suffix != ".h5ad":
        raise HTTPException(404, "example dataset not found")
    file_id = uuid.uuid4().hex[:12] + ".h5ad"
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    (Path(settings.upload_dir) / file_id).write_bytes(src.read_bytes())
    return UploadResponse(file_id=file_id, filename=src.name)


@app.post("/api/check-paper")
async def check_paper_upload(file: UploadFile = File(...), tissue: str = Form("PBMC"),
                             species: str = Form("human"), sample: str = Form("")) -> dict:
    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(400, "upload a PDF")
    from src.rag.paper_check import check_paper
    return {"file": file.filename, **check_paper(await file.read(), {"tissue": tissue, "species": species, "sample": sample})}


@app.post("/api/check-example-paper/{name}")
async def check_example_paper(name: str, tissue: str = Form("PBMC"), species: str = Form("human"),
                              sample: str = Form("")) -> dict:
    src = EXAMPLES / "papers" / Path(name).name
    if not src.exists():
        raise HTTPException(404, "example paper not found")
    from src.rag.paper_check import check_paper
    return {"file": src.name, **check_paper(src.read_bytes(), {"tissue": tissue, "species": species, "sample": sample})}


if __name__ == "__main__":                     # required for Windows multiprocessing
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=False)