# src/ui/api_client.py — thin HTTP client to the FastAPI backend (Member 4, Task 3)
from __future__ import annotations
import requests
from src.config.settings import settings

_B = settings.api_base_url


def alive() -> bool:
    """True when the FastAPI backend answers its health check."""
    try:
        return requests.get(f"{_B}/health", timeout=3).ok
    except requests.RequestException:
        return False


def upload(file_bytes: bytes, filename: str) -> dict:
    return requests.post(f"{_B}/api/upload",
                         files={"file": (filename, file_bytes)}, timeout=120).json()


def run(file_id: str, tissue: str, disease: str) -> dict:
    return requests.post(f"{_B}/api/run",
                         json={"file_id": file_id, "tissue": tissue, "disease": disease},
                         timeout=30).json()


def status(job_id: str) -> dict:
    return requests.get(f"{_B}/api/status/{job_id}", timeout=30).json()


def results(job_id: str) -> dict:
    return requests.get(f"{_B}/api/results/{job_id}", timeout=30).json()


def review_queue(job_id: str) -> list[dict]:
    return requests.get(f"{_B}/api/review/{job_id}", timeout=30).json()


def submit_review(job_id: str, cluster_id: str, approved: bool, override: str | None) -> dict:
    return requests.post(f"{_B}/api/review/{job_id}",
                         json={"cluster_id": cluster_id, "approved": approved,
                               "override_label": override}, timeout=30).json()


def report_url(job_id: str, fmt: str) -> str:
    return f"{_B}/api/report/{job_id}?fmt={fmt}"

def run_with_context(file_id: str, tissue: str, disease: str, context: dict,
                     resolution: float | None = None) -> dict:
    return requests.post(f"{_B}/api/run", json={"file_id": file_id, "tissue": tissue, "disease": disease,
                                                "dataset_context": context, "resolution": resolution},
                         timeout=30).json()


def examples() -> dict:
    try:
        return requests.get(f"{_B}/api/examples", timeout=10).json()
    except Exception:
        return {"datasets": [], "papers": []}


def use_example(name: str) -> dict:
    return requests.post(f"{_B}/api/use-example/{name}", timeout=120).json()


def check_paper(pdf_bytes: bytes, filename: str, context: dict) -> dict:
    return requests.post(f"{_B}/api/check-paper", files={"file": (filename, pdf_bytes, "application/pdf")},
                         data=context, timeout=600).json()


def check_example_paper(name: str, context: dict) -> dict:
    return requests.post(f"{_B}/api/check-example-paper/{name}", data=context, timeout=600).json()
