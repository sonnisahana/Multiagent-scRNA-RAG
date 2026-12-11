"""Reported-use consensus promotion and the relaxed evidence-compatibility rules."""
from __future__ import annotations

from tests.agents.test_evidence_verification import _manifest, _record, _run
from src.rag.evidence import normalize_tissue
from src.schemas.config import PipelineConfig
from src.schemas.state import Claim


def _reported(i: int, value: float, **kw) -> dict:
    rec = _record(evidence_id=f"ev-{i}", pmid=f"1000000{i}", pmcid=f"PMC200000{i}", value=value,
                  passage=f"Paper {i}: Leiden clustering at resolution {value} on PBMC data.", **kw)
    rec["claim_scope"] = "reported_use"
    return rec


def _claim(i: int, value: float, tissue="PBMC") -> Claim:
    return Claim("resolution", value, pmid=f"1000000{i}", pmcid=f"PMC200000{i}", tissue=tissue,
                 evidence_id=f"ev-{i}", claim_scope="reported_use")


def _consensus_event(state):
    events = [e["detail"] for e in state.log if e["action"] == "parameter_finalized"
              and e["detail"]["parameter"] == "resolution"]
    return events[-1]


def _run_claims(path, claims, tissue="PBMC"):
    from unittest.mock import patch
    from src.agents.verifier_agent import VerifierAgent
    from src.schemas.state import PipelineState
    from tests.agents.test_evidence_verification import _test_pins
    state = PipelineState(input_path="x", tissue=tissue, config=PipelineConfig())
    state.claims = claims
    with patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        return VerifierAgent(str(path), trusted_snapshot_pins=_test_pins(path)).run(state)


def test_three_papers_promote_the_median(tmp_path):
    values = [0.4, 0.6, 1.0]
    path = _manifest(tmp_path, [_reported(i, v) for i, v in enumerate(values, 1)])
    state = _run_claims(path, [_claim(i, v) for i, v in enumerate(values, 1)])
    assert state.config.resolution == 0.6
    event = _consensus_event(state)
    assert event["source"] == "verified_reported_use_consensus"
    assert len(event["evidence"]["papers"]) == 3
    assert all(c.verified for c in state.claims)


def test_two_papers_are_not_enough(tmp_path):
    path = _manifest(tmp_path, [_reported(i, v) for i, v in enumerate([0.4, 0.6], 1)])
    state = _run_claims(path, [_claim(i, v) for i, v in enumerate([0.4, 0.6], 1)])
    assert state.config.resolution == PipelineConfig().resolution
    assert _consensus_event(state)["source"] == "verified_reported_use_no_promotion"
    assert any(e["action"] == "consensus_not_reached" for e in state.log)


def test_general_tissue_records_do_not_count_toward_consensus(tmp_path):
    values = [0.4, 0.6, 1.0]
    path = _manifest(tmp_path, [_reported(i, v, tissue="general") for i, v in enumerate(values, 1)])
    state = _run_claims(path, [_claim(i, v, tissue="general") for i, v in enumerate(values, 1)])
    assert state.config.resolution == PipelineConfig().resolution


def test_harmony_status_is_not_matched(tmp_path):
    recs = [_reported(1, 0.4), _reported(2, 0.6), _reported(3, 1.0, use_harmony=True)]
    path = _manifest(tmp_path, recs)
    state = _run_claims(path, [_claim(1, 0.4), _claim(2, 0.6), _claim(3, 1.0)])
    assert state.config.resolution == 0.6


def test_duplicate_paper_counts_once(tmp_path):
    recs = [_reported(1, 0.4), _reported(2, 0.6)]
    dup = _reported(3, 1.0)
    dup["pmid"], dup["pmcid"] = recs[0]["pmid"], recs[0]["pmcid"]
    dup["evidence_id"] = "ev-dup"
    path = _manifest(tmp_path, recs + [dup])
    claims = [_claim(1, 0.4), _claim(2, 0.6),
              Claim("resolution", 1.0, pmid=recs[0]["pmid"], pmcid=recs[0]["pmcid"], tissue="PBMC",
                    evidence_id="ev-dup", claim_scope="reported_use")]
    state = _run_claims(path, claims)
    assert state.config.resolution == PipelineConfig().resolution


def test_louvain_counts_as_resolution_evidence(tmp_path):
    path = _manifest(tmp_path, [_record(method="louvain")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", pmcid="PMC7654321", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "verified_support"


def test_n_pcs_inside_compatible_range_is_accepted(tmp_path):
    path = _manifest(tmp_path, [_record(n_pcs=30)])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", pmcid="PMC7654321", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "verified_support"


def test_n_pcs_outside_compatible_range_is_rejected(tmp_path):
    path = _manifest(tmp_path, [_record(n_pcs=12)])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", pmcid="PMC7654321", tissue="PBMC"))
    assert state.claims[0].evidence_outcome == "related_only"


def test_tissue_names_are_normalised(tmp_path):
    assert normalize_tissue("bone_marrow") == normalize_tissue("Bone Marrow") == "bone marrow"
    path = _manifest(tmp_path, [_record(tissue="bone_marrow")])
    state = _run(path, Claim("resolution", 0.8, pmid="12345678", pmcid="PMC7654321",
                             tissue="bone marrow"), tissue="bone marrow")
    assert state.claims[0].evidence_outcome == "verified_support"
