"""Offline checks for the real PMID 36697445 reported-use evidence record."""
from __future__ import annotations

import pytest

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from src.agents.verifier_agent import VerifierAgent
from src.rag.evidence import PRODUCTION_TRUSTED_SNAPSHOT_PINS
from src.schemas.state import Claim, PipelineState


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "kb" / "parameter_evidence.v1.json"
SNAPSHOT = (
    ROOT / "research" / "literature_review" / "stage9c_v1"
    / "ncbi_pubmed_bibliography_snapshot.v1.json"
)
PMC_SOURCE = (
    ROOT / "research" / "literature_review" / "stage9b"
    / "original_sources" / "PMC9876931.xml"
)
PUBMED_SOURCE = (
    ROOT / "research" / "literature_review" / "stage9b"
    / "original_sources" / "pubmed_candidates.xml"
)
EVIDENCE_ID = "pmc9876931-pbmc-n-pcs-50-reported-use"
AUTHORITY_ID = "ncbi-pubmed-stage9b-20261028"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _claim(*, value=50, pmid="36697445", pmcid="PMC9876931", tissue="PBMC"):
    return Claim(
        "n_pcs", value, pmid=pmid, pmcid=pmcid, tissue=tissue,
        evidence_id=EVIDENCE_ID,
        claim_scope="reported_use", promotion_eligible=False,
        supports_recommendation=False, supports_optimality=False,
    )


def _run(claim: Claim, *, tissue="PBMC", agent: VerifierAgent | None = None):
    state = PipelineState(input_path="offline", tissue=tissue)
    state.claims = [claim]
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        return (agent or VerifierAgent()).run(state)


def _record(payload: dict) -> dict:
    return next(r for r in payload["records"] if r["evidence_id"] == EVIDENCE_ID)


def _isolated_manifest(tmp_path: Path) -> tuple[Path, dict]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record = _record(payload)
    record["bibliography"]["reference"] = str(SNAPSHOT)
    record["source_document"]["reference"] = str(PMC_SOURCE)
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


def test_pubmed_snapshot_matches_independently_acquired_record():
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    expected = snapshot["records"][0]
    root = ET.parse(PUBMED_SOURCE).getroot()

    def text(element):
        return " ".join("".join(element.itertext()).split()) if element is not None else None

    article = next(
        item for item in root.findall(".//PubmedArticle")
        if text(item.find("./MedlineCitation/PMID")) == "36697445"
    )
    identifiers = {
        item.attrib.get("IdType"): text(item)
        for item in article.findall("./PubmedData/ArticleIdList/ArticleId")
    }
    published = article.find("./MedlineCitation/Article/ArticleDate")
    publication_date = "-".join(text(published.find(key)) for key in ("Year", "Month", "Day"))

    assert expected == {
        "pmid": "36697445",
        "pmcid": identifiers["pmc"],
        "doi": identifiers["doi"],
        "title": text(article.find("./MedlineCitation/Article/ArticleTitle")),
        "year": 2023,
        "journal": "Nature Communications",
        "publication_date": publication_date,
    }
    assert snapshot["source_sha256"] == _sha256(PUBMED_SOURCE)
    assert PRODUCTION_TRUSTED_SNAPSHOT_PINS[AUTHORITY_ID] == _sha256(SNAPSHOT)


def test_authentic_reported_use_claim_is_verified():
    state = _run(_claim())
    claim = state.claims[0]
    assert claim.verified is True
    assert claim.evidence_outcome == "verified_reported_use"
    assert state.config.n_pcs == 50
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record = _record(payload)
    assert record["claim_scope"] == "reported_use"
    assert record["supports_optimality"] is False
    assert record["supports_resolution_0_8"] is False
    assert record["preprocessing_context"]["harmony_status"] == "not stated; no inference made"


def test_authentic_record_fails_without_independent_pin():
    state = _run(_claim(), agent=VerifierAgent(trusted_snapshot_pins={}))
    assert state.claims[0].verified is False
    assert state.claims[0].evidence_outcome == "bibliography_unverified"
    assert "authority_not_independently_pinned" in state.claims[0].evidence_detail["reasons"]


def test_identifier_mismatch_fails():
    state = _run(_claim(pmid="36697446"))
    assert state.claims[0].evidence_outcome == "identifier_conflict"


def test_bibliographic_snapshot_tampering_fails(tmp_path):
    manifest, payload = _isolated_manifest(tmp_path)
    tampered = tmp_path / "snapshot.json"
    tampered.write_bytes(SNAPSHOT.read_bytes() + b"\n")
    _record(payload)["bibliography"]["reference"] = str(tampered)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    state = _run(_claim(), agent=VerifierAgent(str(manifest)))
    assert state.claims[0].evidence_outcome == "bibliography_unverified"
    assert "source_hash_mismatch" in state.claims[0].evidence_detail["reasons"]


def test_source_document_tampering_fails(tmp_path):
    manifest, payload = _isolated_manifest(tmp_path)
    tampered = tmp_path / "source.xml"
    tampered.write_bytes(PMC_SOURCE.read_bytes() + b"\n")
    _record(payload)["source_document"]["reference"] = str(tampered)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    state = _run(_claim(), agent=VerifierAgent(str(manifest)))
    assert state.claims[0].evidence_outcome == "passage_hash_mismatch"
    assert "source_hash_mismatch" in state.claims[0].evidence_detail["reasons"]


def test_passage_tampering_fails(tmp_path):
    manifest, payload = _isolated_manifest(tmp_path)
    _record(payload)["passage"] += " altered"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    state = _run(_claim(), agent=VerifierAgent(str(manifest)))
    assert state.claims[0].evidence_outcome == "passage_hash_mismatch"
    assert "source_passage_hash_failed" in state.claims[0].evidence_detail["reasons"]


def test_passage_location_tampering_fails(tmp_path):
    manifest, payload = _isolated_manifest(tmp_path)
    _record(payload)["passage_location"]["start_byte"] += 1
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    state = _run(_claim(), agent=VerifierAgent(str(manifest)))
    assert state.claims[0].evidence_outcome == "passage_hash_mismatch"
    assert "passage_location_mismatch" in state.claims[0].evidence_detail["reasons"]


def test_wrong_tissue_fails():
    state = _run(_claim(tissue="general"), tissue="lung")
    assert state.claims[0].evidence_outcome == "tissue_mismatch"


def test_wrong_numeric_value_fails():
    state = _run(_claim(value=49))
    assert state.claims[0].evidence_outcome == "value_mismatch"


def test_conflicted_resolution_record_remains_rejected():
    claim = Claim("resolution", 0.8, pmid="13328136", tissue="PBMC")
    state = _run(claim)
    assert state.claims[0].verified is False
    assert state.claims[0].evidence_outcome == "identifier_conflict"
    assert "numeric_pmc_identifier_supplied_as_pmid" in state.claims[0].evidence_detail["reasons"]


@pytest.fixture(autouse=True)
def _pin_v1_manifest(monkeypatch):
    """These tests exercise the v1 records (PMC9876931 n_pcs); the pipeline default is now v2."""
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(MANIFEST))
