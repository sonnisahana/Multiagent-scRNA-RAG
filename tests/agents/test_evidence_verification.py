"""Offline scientific-evidence verification with isolated synthetic records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import src.rag.evidence as evidence_module

from src.agents.verifier_agent import VerifierAgent
from src.agents.parameter_agent import ParameterAgent
from src.benchmarks.pbmc12k_three_arm import build_three_arm_configs
from src.rag.evidence import EvidenceManifestError, EvidenceValidator, sha256_text
from src.schemas.config import PipelineConfig
from src.schemas.state import Claim, PipelineState


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(
    *, evidence_id="ev-resolution", pmid="12345678", pmcid="PMC7654321",
    parameter="resolution", value=0.8, tissue="PBMC", method="leiden",
    passage="Leiden clustering was run at resolution 0.8 on PBMC data.",
    bibliography_status="verified", applicability="exact", reviewed=True,
    contradiction=False, use_harmony=False, n_pcs=50,
):
    return {
        "evidence_id": evidence_id,
        "document_id": f"doc-{evidence_id}",
        "pmid": pmid,
        "pmcid": pmcid,
        "doi": "10.0000/synthetic.test",
        "title": "Synthetic evidence fixture",
        "year": 2024,
        "journal": "Synthetic Test Journal",
        "publication_date": "2024-01-01",
        "bibliography": {"status": bibliography_status, "authority_id": "test-only-explicit-authority",
                         "reference": "snapshot.json", "sha256": None},
        "source_document": {"reference": "source.txt", "sha256": None},
        "passage": passage,
        "passage_sha256": sha256_text(passage) if passage else None,
        "passage_location": {"kind": "utf8_bytes", "start_byte": 0, "end_byte": 0},
        "parameter": parameter,
        "value": value,
        "value_range": None,
        "tissue": tissue,
        "method": method,
        "preprocessing_context": {"use_harmony": use_harmony, "n_pcs": n_pcs},
        "applicability": applicability,
        "review_status": "reviewed" if reviewed else "unreviewed",
        "contradiction": contradiction,
        "manifest_version": "1.0",
    }


def _manifest(tmp_path: Path, records: list[dict]) -> Path:
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({
        "snapshot_schema_version": "1.0",
        "authority_id": "test-only-explicit-authority",
        "records": [
            {key: record[key] for key in
             ("pmid", "pmcid", "doi", "title", "year", "journal", "publication_date")}
            for record in records
        ],
    }), encoding="utf-8")
    passages = "\n".join(record["passage"] for record in records if record["passage"])
    source = tmp_path / "source.txt"
    source.write_text(passages, encoding="utf-8")
    for record in records:
        record["bibliography"]["sha256"] = _file_hash(snapshot)
        record["source_document"]["sha256"] = _file_hash(source)
        passage_bytes = record["passage"].encode("utf-8")
        start = source.read_bytes().find(passage_bytes) if passage_bytes else 0
        record["passage_location"] = {
            "kind": "utf8_bytes", "start_byte": start,
            "end_byte": start + len(passage_bytes),
        }
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({"manifest_version": "1.0", "records": records}), encoding="utf-8")
    return path


def _test_pins(path: Path) -> dict[str, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    authority_id = manifest["records"][0]["bibliography"]["authority_id"]
    return {authority_id: _file_hash(path.parent / "snapshot.json")}


def _run(path: Path, claim: Claim, *, config=None, tissue="PBMC", alternative=None):
    state = PipelineState(input_path="x", tissue=tissue, config=config or PipelineConfig())
    state.claims = [claim]
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=alternative):
        return VerifierAgent(str(path), trusted_snapshot_pins=_test_pins(path)).run(state)


def _finalized(state):
    return [e for e in state.log if e["action"] == "parameter_finalized"][-1]["detail"]


def _run_without_alternative(agent, claim):
    state = PipelineState(input_path="x", tissue="PBMC")
    state.claims = [claim]
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        return agent.run(state)


def test_fabricated_pmid_fails_closed(tmp_path):
    path = _manifest(tmp_path, [_record()])
    state = _run(path, Claim("resolution", 0.8, pmid="99999999", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "missing_evidence"
    assert state.config.resolution == PipelineConfig().resolution
    assert not state.claims[0].verified


def test_production_pbmc_numeric_pmc_is_not_treated_as_pmid(monkeypatch):
    # exercises the v1 conflicted record (PMC13328136); the pipeline default is now v2
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", "data/kb/parameter_evidence.v1.json")
    state = PipelineState(input_path="x", tissue="PBMC")
    state.claims = [Claim("resolution", 0.8, pmid="13328136", tissue="PBMC")]
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        VerifierAgent().run(state)
    assert state.claims[0].evidence_outcome == "identifier_conflict"
    assert state.config.resolution == 0.7
    assert not state.claims[0].verified


def test_production_passage_hash_and_recorded_location_are_exact(monkeypatch):
    monkeypatch.delenv("SCRNA_EVIDENCE_MANIFEST", raising=False)
    validator = EvidenceValidator()
    record = validator.records[0]
    assert sha256_text(record["passage"]) == record["passage_sha256"]
    source = validator.path.parent / record["source_document"]["reference"]
    assert validator._local_file_status(record["source_document"])[0]
    assert validator._passage_matches_location(record, source)[0]


def test_fabricated_self_consistent_snapshot_is_not_authority(tmp_path):
    path = _manifest(tmp_path, [_record()])
    state = _run_without_alternative(
        VerifierAgent(str(path)), Claim("resolution", 0.8, pmid="12345678", tissue="PBMC")
    )
    assert state.claims[0].evidence_outcome == "bibliography_unverified"
    assert "authority_not_independently_pinned" in state.claims[0].evidence_detail["reasons"]


def test_untrusted_snapshot_with_valid_hashes_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record()])
    authority = "test-only-explicit-authority"
    state = _run_without_alternative(
        VerifierAgent(str(path), trusted_snapshot_pins={authority: "f" * 64}),
        Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"),
    )
    assert state.claims[0].evidence_outcome == "bibliography_unverified"
    assert "manifest_snapshot_hash_not_trusted" in state.claims[0].evidence_detail["reasons"]


@pytest.mark.parametrize("field,replacement", [("pmid", "99999999"), ("title", "Wrong title")])
def test_authoritative_identifier_or_title_mismatch_is_rejected(tmp_path, field, replacement):
    path = _manifest(tmp_path, [_record()])
    snapshot_path = tmp_path / "snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    snapshot["records"][0][field] = replacement
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["records"][0]["bibliography"]["sha256"] = _file_hash(snapshot_path)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    pins = {"test-only-explicit-authority": _file_hash(snapshot_path)}
    state = _run_without_alternative(
        VerifierAgent(str(path), trusted_snapshot_pins=pins),
        Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"),
    )
    assert state.claims[0].evidence_outcome == "bibliography_unverified"


def test_wrong_passage_offset_is_rejected(tmp_path):
    record = _record()
    path = _manifest(tmp_path, [record])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["records"][0]["passage_location"]["start_byte"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "passage_hash_mismatch"
    assert "passage_location_mismatch" in state.claims[0].evidence_detail["reasons"]


@pytest.mark.parametrize("missing", ["method", "use_harmony", "n_pcs"])
def test_missing_resolution_method_or_context_fails_closed(tmp_path, missing):
    record = _record()
    if missing == "method":
        record["method"] = "unspecified"
    else:
        record["preprocessing_context"].pop(missing)
    path = _manifest(tmp_path, [record])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert not state.claims[0].verified
    assert state.config.resolution == 0.7
    assert state.claims[0].evidence_outcome in {"method_mismatch", "related_only"}


def test_missing_authoritative_bibliography_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(bibliography_status="unverified")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "bibliography_unverified"


def test_missing_passage_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(passage="")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "missing_evidence"


def test_tampered_passage_hash_is_rejected(tmp_path):
    record = _record()
    record["passage_sha256"] = "0" * 64
    path = _manifest(tmp_path, [record])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "passage_hash_mismatch"


def test_wrong_tissue_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(tissue="tumor")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "tissue_mismatch"


def test_wrong_method_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(method="seurat")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "method_mismatch"


def test_unsupported_numeric_value_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(value=0.5)])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "value_mismatch"


def test_contradictory_evidence_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(applicability="contradictory", contradiction=True)])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "contradictory"


def test_related_but_non_exact_evidence_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(applicability="related_only")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "related_only"


def test_valid_synthetic_supported_claim_is_promoted(tmp_path):
    path = _manifest(tmp_path, [_record()])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", pmcid="PMC7654321", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "verified_support"
    assert state.claims[0].verified
    assert state.claims[0].confidence == "HIGH"
    assert state.config.resolution == 0.8
    assert _finalized(state)["source"] == "verified_support"


def test_unsupported_alternative_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(evidence_id="alt", pmid="22222222", value=0.9)])
    alternative = {"value": 0.8, "pmid": "22222222", "tissue": "PBMC", "evidence_id": "alt"}
    state = _run(path, Claim("resolution", 99, pmid="bad", tissue="PBMC"), alternative=alternative)
    assert state.config.resolution == 0.7
    assert not state.claims[0].verified
    assert state.claims[0].evidence_outcome == "value_mismatch"


def test_supported_alternative_is_verified(tmp_path):
    path = _manifest(tmp_path, [_record(evidence_id="alt", pmid="22222222", value=0.9,
                                                passage="Leiden clustering used resolution 0.9 on PBMC data.")])
    alternative = {"value": 0.9, "pmid": "22222222", "pmcid": "PMC7654321",
                   "tissue": "PBMC", "evidence_id": "alt"}
    state = _run(path, Claim("resolution", 99, pmid="bad", tissue="PBMC"), alternative=alternative)
    assert state.config.resolution == 0.9
    assert state.claims[0].verified
    assert _finalized(state)["source"] == "verified_alternative"


def test_alternative_retrieval_failure_fails_closed(tmp_path):
    path = _manifest(tmp_path, [_record()])
    state = PipelineState(input_path="x", tissue="PBMC", config=PipelineConfig(resolution=0.6))
    state.claims = [Claim("resolution", 0.9, pmid="99999999", tissue="PBMC")]
    with patch("src.rag.parameter_recommender.retrieve_alternative", side_effect=RuntimeError("offline")):
        VerifierAgent(str(path), trusted_snapshot_pins=_test_pins(path)).run(state)
    assert state.config.resolution == 0.6
    assert not state.claims[0].verified
    assert any(event["action"] == "alternative_retrieval_failed" for event in state.log)


def test_retry_is_deterministic_and_trusted_config_is_immutable(tmp_path):
    path = _manifest(tmp_path, [_record()])
    trusted = PipelineConfig(resolution=0.6, random_state=42, n_hvg=3000)
    state = PipelineState(input_path="x", tissue="PBMC", config=trusted)
    state.claims = [Claim("resolution", 0.8, pmid="12345678", tissue="PBMC")]
    before = state.trusted_config.model_dump()
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        VerifierAgent(str(path), trusted_snapshot_pins=_test_pins(path)).run(state)
        first = state.config.model_dump()
        VerifierAgent(str(path), trusted_snapshot_pins=_test_pins(path)).run(state)
    assert state.config.model_dump() == first
    assert state.trusted_config.model_dump() == before


def test_direct_rag_remains_independent_when_verification_rejects(monkeypatch, tmp_path):
    path = _manifest(tmp_path, [_record(value=0.5)])
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(path))
    monkeypatch.setattr(evidence_module, "PRODUCTION_TRUSTED_SNAPSHOT_PINS", _test_pins(path))
    proposed = PipelineConfig(resolution=0.8)
    claims = [{"parameter": "resolution", "value": 0.8, "pmid": "12345678", "tissue": "PBMC"}]
    with patch("src.agents.parameter_agent.recommend_parameters", return_value=(proposed, claims)), \
         patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        setup = build_three_arm_configs(PipelineConfig(resolution=0.7))
    assert setup.direct_rag_config.resolution == 0.8
    assert setup.verified_rag_config.resolution == 0.7


def test_manifest_rejects_ambiguous_value_definition(tmp_path):
    record = _record()
    record["value_range"] = [0.5, 1.0]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"manifest_version": "1.0", "records": [record]}), encoding="utf-8")
    with pytest.raises(EvidenceManifestError, match="ambiguous"):
        EvidenceValidator(path)


def test_parameter_agent_preserves_retrieval_provenance():
    recommendation = PipelineConfig(resolution=0.8)
    claim = {
        "parameter": "resolution", "value": 0.8, "pmid": "12345678",
        "pmcid": "PMC7654321", "doi": "10.0000/test", "title": "A title",
        "year": 2024, "tissue": "PBMC", "snippet": "exact snippet",
        "retrieval_score": 0.91, "evidence_id": "ev-resolution",
        "document_id": "doc-resolution", "source_passage": "full passage",
        "source_passage_sha256": sha256_text("full passage"),
    }
    state = PipelineState(input_path="x", tissue="PBMC")
    with patch("src.agents.parameter_agent.recommend_parameters", return_value=(recommendation, [claim])):
        ParameterAgent().run(state)
    saved = state.claims[0]
    assert saved.pmid == "12345678" and saved.pmcid == "PMC7654321"
    assert saved.title == "A title" and saved.retrieval_score == 0.91
    assert saved.evidence_id == "ev-resolution"
    assert saved.source_passage_sha256 == sha256_text("full passage")
