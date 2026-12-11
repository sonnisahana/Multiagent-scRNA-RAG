# src/api/models.py — request/response schemas (Member 4, Task 2)
from __future__ import annotations
from typing import Any
from pydantic import BaseModel


class UploadResponse(BaseModel):
    file_id: str
    filename: str


class RunRequest(BaseModel):
    file_id: str
    tissue: str = "general"
    disease: str = ""
    # pre-clustering facts for the router (species, sample, platform); never labels
    dataset_context: dict[str, Any] = {}
    # set only when the user re-runs at a chosen resolution; otherwise the data choose it
    resolution: float | None = None


class RunResponse(BaseModel):
    job_id: str


class StatusResponse(BaseModel):
    job_id: str
    status: str            # queued | running | done | failed
    progress: int          # 0-100
    message: str
    error: str | None = None


class AnnotationOut(BaseModel):
    cluster_id: str
    cell_type: str
    confidence: str
    cell_state: str | None = None
    marker_genes: list[str] = []
    method_votes: dict[str, str] = {}
    sources: dict[str, str] = {}


class ClaimOut(BaseModel):
    parameter: str
    value: Any
    pmid: str
    verified: bool
    confidence: str
    pmcid: str | None = None
    title: str | None = None
    evidence_outcome: str | None = None
    retrieval_source: str | None = None
    extractor: str | None = None
    snippet: str | None = None


class ResultsResponse(BaseModel):
    job_id: str
    n_clusters: int
    annotations: list[AnnotationOut]
    claims: list[ClaimOut]
    review_queue: list[str]
    config: dict[str, Any] = {}
    router: dict[str, Any] | None = None
    parameter_decisions: list[dict[str, Any]] = []
    resolution_choice: dict[str, Any] | None = None
    literature_check: dict[str, Any] | None = None
    umap: dict[str, Any] | None = None


class ReviewDecision(BaseModel):
    cluster_id: str
    approved: bool
    override_label: str | None = None