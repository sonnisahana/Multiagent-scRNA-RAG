from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_upload_rejects_bad_ext():
    r = client.post("/api/upload", files={"file": ("x.txt", b"nope")})
    assert r.status_code == 400

def test_run_missing_file_404():
    r = client.post("/api/run", json={"file_id": "nonexistent.h5ad", "tissue": "PBMC"})
    assert r.status_code == 404

def test_status_unknown_job_404():
    assert client.get("/api/status/deadbeef").status_code == 404

def test_examples_endpoint_lists_datasets_and_papers():
    r = client.get("/api/examples")
    assert r.status_code == 200 and set(r.json()) == {"datasets", "papers"}


def test_use_example_rejects_unknown_and_path_tricks():
    assert client.post("/api/use-example/not_there.h5ad").status_code == 404
    assert client.post("/api/use-example/..%2F..%2Fsecret.h5ad").status_code == 404


def test_check_paper_requires_pdf():
    r = client.post("/api/check-paper", files={"file": ("x.txt", b"hello", "text/plain")}, data={"tissue": "PBMC"})
    assert r.status_code == 400


def test_run_accepts_dataset_context_field():
    from src.api.models import RunRequest
    req = RunRequest(file_id="f", tissue="lung", dataset_context={"species": "human", "sample": "healthy"})
    assert req.dataset_context["species"] == "human"
