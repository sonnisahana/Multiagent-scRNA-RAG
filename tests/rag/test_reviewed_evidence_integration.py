"""Offline ParameterAgent -> reviewed evidence -> VerifierAgent integration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agents.parameter_agent import ParameterAgent
from src.agents.verifier_agent import VerifierAgent
from src.rag.evidence import PRODUCTION_TRUSTED_SNAPSHOT_PINS
from src.schemas.config import PipelineConfig
from src.schemas.state import PipelineState


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/kb/parameter_evidence.v1.json"
SNAPSHOT = ROOT / "research/literature_review/stage9c_v1/ncbi_pubmed_bibliography_snapshot.v1.json"
SOURCE = ROOT / "research/literature_review/stage9b/original_sources/PMC9876931.xml"
EVIDENCE_ID = "pmc9876931-pbmc-n-pcs-50-reported-use"


class _NoUntrustedHits:
    def retrieve(self, *args, **kwargs):
        return []


class _NoUntrustedRetriever:
    def __init__(self, *args, **kwargs):
        pass

    def retrieve(self, *args, **kwargs):
        return []


def _parameter_then_verifier(n_pcs: int, *, verifier=None):
    state = PipelineState(
        input_path="offline", tissue="PBMC", config=PipelineConfig(n_pcs=n_pcs)
    )
    with patch("src.rag.parameter_recommender.Retriever", _NoUntrustedRetriever):
        ParameterAgent().run(state)
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        (verifier or VerifierAgent()).run(state)
    return state


@pytest.mark.parametrize("trusted_n_pcs", [30, 40, 50])
def test_real_reviewed_evidence_is_automatically_retrieved_but_not_promoted(trusted_n_pcs):
    state = _parameter_then_verifier(trusted_n_pcs)
    claim = next(c for c in state.claims if c.evidence_id == EVIDENCE_ID)

    assert claim.parameter == "n_pcs" and claim.value == 50
    assert claim.pmid == "36697445" and claim.pmcid == "PMC9876931"
    assert claim.claim_scope == "reported_use"
    assert claim.retrieval_source == "reviewed_evidence_manifest"
    assert claim.source_passage
    assert hashlib.sha256(claim.source_passage.encode("utf-8")).hexdigest() == claim.source_passage_sha256
    assert claim.verified is True
    assert claim.evidence_outcome == "verified_reported_use"
    assert state.config.n_pcs == trusted_n_pcs
    event = next(e for e in state.log if e["action"] == "parameter_finalized")
    assert event["detail"]["source"] == "verified_reported_use_no_promotion"


def test_missing_production_trust_pin_rejects_automatic_claim():
    state = _parameter_then_verifier(30, verifier=VerifierAgent(trusted_snapshot_pins={}))
    claim = next(c for c in state.claims if c.evidence_id == EVIDENCE_ID)
    assert claim.verified is False
    assert claim.evidence_outcome == "bibliography_unverified"
    assert state.config.n_pcs == 30


def _tampered_manifest(tmp_path: Path, mutation: str) -> Path:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record = next(r for r in payload["records"] if r["evidence_id"] == EVIDENCE_ID)
    record["bibliography"]["reference"] = str(SNAPSHOT)
    record["source_document"]["reference"] = str(SOURCE)

    if mutation == "bibliography":
        bad = tmp_path / "snapshot.json"
        bad.write_bytes(SNAPSHOT.read_bytes() + b"\n")
        record["bibliography"]["reference"] = str(bad)
    elif mutation == "source":
        bad = tmp_path / "source.xml"
        bad.write_bytes(SOURCE.read_bytes() + b"\n")
        record["source_document"]["reference"] = str(bad)
    elif mutation == "passage":
        record["passage"] += " altered"
    elif mutation == "identifier":
        record["pmid"] = "36697446"
    else:  # pragma: no cover - guards the test helper
        raise AssertionError(mutation)

    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutation", "outcome"),
    [
        ("bibliography", "bibliography_unverified"),
        ("source", "passage_hash_mismatch"),
        ("passage", "passage_hash_mismatch"),
        ("identifier", "bibliography_unverified"),
    ],
)
def test_automatic_claim_fails_closed_after_tampering(tmp_path, monkeypatch, mutation, outcome):
    manifest = _tampered_manifest(tmp_path, mutation)
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(manifest))
    state = _parameter_then_verifier(30, verifier=VerifierAgent(str(manifest)))
    claim = next(c for c in state.claims if c.evidence_id == EVIDENCE_ID)
    assert claim.verified is False
    assert claim.evidence_outcome == outcome
    assert state.config.n_pcs == 30


def test_untrusted_faiss_summary_cannot_promote_configuration():
    hit = {
        "text": "A PBMC workflow used 50 principal components.",
        "pmid": "36697445", "pmcid": "PMC9876931",
        "title": "Untrusted summary", "year": 2023, "tissue": "PBMC",
        "evidence_id": EVIDENCE_ID, "document_id": "PMC9876931-Par64",
        "doi": "10.1038/s41467-023-36016-y", "score": 1.0,
    }

    class FakeUntrustedRetriever:
        def __init__(self, *args, **kwargs):
            pass

        def retrieve(self, *args, **kwargs):
            return [hit]

    state = PipelineState(
        input_path="offline", tissue="PBMC", config=PipelineConfig(n_pcs=30)
    )
    with patch("src.rag.parameter_recommender.Retriever", FakeUntrustedRetriever), patch(
        "src.rag.parameter_recommender.ReviewedEvidenceRetriever.retrieve", return_value=[]
    ):
        ParameterAgent().run(state)
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        VerifierAgent().run(state)

    assert state.config.n_pcs == 30
    assert state.claims[0].retrieval_source == "untrusted_faiss"
    assert state.claims[0].verified is False


def test_conflicted_resolution_record_is_not_reviewed_retrieval_candidate():
    state = PipelineState(input_path="offline", tissue="PBMC")
    with patch("src.rag.parameter_recommender.Retriever", _NoUntrustedRetriever):
        ParameterAgent().run(state)
    assert not any(c.parameter == "resolution" for c in state.claims)
    assert any(c.evidence_id == EVIDENCE_ID for c in state.claims)


def test_production_pin_still_matches_preserved_snapshot():
    digest = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    assert PRODUCTION_TRUSTED_SNAPSHOT_PINS["ncbi-pubmed-stage9b-20261028"] == digest


@pytest.fixture(autouse=True)
def _pin_v1_manifest(monkeypatch):
    """These tests exercise the v1 records (PMC9876931 n_pcs); the pipeline default is now v2."""
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(MANIFEST))
