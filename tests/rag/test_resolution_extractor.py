"""Resolution extractor wiring (gemma3:27b chosen on the extraction test; LLM mocked)."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src.config.settings import settings
from src.rag import llm_extractor
from src.rag.resolution_extractor import ResolutionExtractor

CHUNK = ("Cells with fewer than 200 genes were removed. PCA was run on 2,000 variable genes. "
         "Leiden clustering was performed at a resolution of 1, and UMAP was used for display.")
RANGE_CHUNK = "Clustering was tested across resolutions 0.2-1.0 to assess stability."


def _fake_llm(answers: dict[str, object], calls: list):
    def fake(chunks, model):
        calls.append((chunks[0], model))
        for key, value in answers.items():
            if key in chunks[0]:
                if isinstance(value, Exception):
                    raise value
                return {"mito_pct": None, "n_pcs": None, "resolution": value}
        return {"mito_pct": None, "n_pcs": None, "resolution": None}
    return fake


def test_defaults_point_at_gate2_choices():
    assert settings.resolution_extractor == "gemma3:27b"
    assert settings.kb1_index.endswith("kb1_index_v2")
    assert settings.evidence_manifest.endswith("parameter_evidence.v2.json")


def test_only_resolution_sentences_are_sent_and_integer_values_survive(tmp_path):
    calls = []
    with patch.object(llm_extractor, "extract_parameters_llm_strict", _fake_llm({"resolution of 1": 1}, calls)):
        ex = ResolutionExtractor("gemma3:27b", cache_path=tmp_path / "c.jsonl").from_text(CHUNK)
    assert ex.value == 1.0 and ex.extractor == "gemma3:27b" and not ex.fallback_used
    assert len(calls) == 1 and "resolution of 1" in calls[0][0]   # one sentence, not the chunk


def test_range_is_not_a_value(tmp_path):
    calls = []
    with patch.object(llm_extractor, "extract_parameters_llm_strict", _fake_llm({}, calls)):
        ex = ResolutionExtractor("gemma3:27b", cache_path=tmp_path / "c.jsonl").from_text(RANGE_CHUNK)
    assert ex.value is None


def test_unreachable_model_falls_back_to_regex_and_says_so(tmp_path):
    calls = []
    chunk = "Clustering used a resolution of 0.8 on the neighbour graph."
    with patch.object(llm_extractor, "extract_parameters_llm_strict",
                      _fake_llm({"resolution": ConnectionError("ollama down")}, calls)):
        ex = ResolutionExtractor("gemma3:27b", cache_path=tmp_path / "c.jsonl").from_text(chunk)
    assert ex.value == 0.8 and ex.extractor == "regex" and ex.fallback_used
    assert ex.failures == ("gemma3:27b:ConnectionError",)


def test_cache_reproduces_answers_without_calling_the_model(tmp_path):
    cache = tmp_path / "c.jsonl"
    calls = []
    with patch.object(llm_extractor, "extract_parameters_llm_strict", _fake_llm({"resolution of 1": 1}, calls)):
        ResolutionExtractor("gemma3:27b", cache_path=cache).from_text(CHUNK)
    with patch.object(llm_extractor, "extract_parameters_llm_strict", side_effect=AssertionError("called")):
        ex = ResolutionExtractor("gemma3:27b", cache_path=cache).from_text(CHUNK)
    assert ex.value == 1.0
    rec = json.loads(cache.read_text(encoding="utf-8").splitlines()[0])
    assert rec["prompt_sha256"] == llm_extractor.PROMPT_SHA256 and rec["model"] == "gemma3:27b"


def test_regex_mode_never_calls_an_llm(tmp_path):
    with patch.object(llm_extractor, "extract_parameters_llm_strict", side_effect=AssertionError("called")):
        ex = ResolutionExtractor("regex", cache_path=tmp_path / "c.jsonl").from_text(
            "Clustering at resolution 0.6 was used.")
    assert ex.value == 0.6 and ex.extractor == "regex"


@pytest.mark.parametrize("bad", [float("nan"), -1, "abc", None])
def test_non_resolution_outputs_are_rejected(tmp_path, bad):
    calls = []
    with patch.object(llm_extractor, "extract_parameters_llm_strict", _fake_llm({"resolution": bad}, calls)):
        ex = ResolutionExtractor("gemma3:27b", cache_path=tmp_path / "c.jsonl").from_text(
            "Clustering resolution was reported.")
    assert ex.value is None


def test_recommender_uses_extractor_and_records_it(tmp_path, monkeypatch):
    from src.rag import parameter_recommender as pr

    class FakeRetriever:
        def __init__(self, *a, **k): pass
        def retrieve(self, query, tissue="general", k=5):
            return [{"text": "No numbers here.", "pmid": "1", "title": "t1", "tissue": tissue, "score": .9},
                    {"text": CHUNK, "pmid": "2", "pmcid": "PMC2", "title": "t2", "tissue": tissue, "score": .8}]

    class NoReviewed:
        def __init__(self, *a, **k): pass
        def retrieve(self, **k): return []

    monkeypatch.setattr(settings, "extraction_cache", str(tmp_path / "c.jsonl"))
    calls = []
    with patch.object(pr, "Retriever", FakeRetriever), patch.object(pr, "ReviewedEvidenceRetriever", NoReviewed), \
         patch.object(llm_extractor, "extract_parameters_llm_strict", _fake_llm({"resolution of 1": 1}, calls)):
        cfg, claims = pr.recommend_parameters("PBMC")
    res = [c for c in claims if c["parameter"] == "resolution"]
    assert cfg.resolution == 1.0 and len(res) == 1
    assert res[0]["pmid"] == "2" and res[0]["extractor"] == "gemma3:27b"
    assert res[0]["retrieval_source"] == "untrusted_faiss"


def test_direct_arm_ignores_reviewed_records():
    from src.benchmarks import pbmc12k_three_arm as arm
    from src.schemas.config import PipelineConfig
    from src.schemas.state import Claim

    reviewed = Claim("resolution", 0.9, pmid="11", retrieval_source="reviewed_evidence_manifest",
                     claim_scope="reported_use")
    kb1 = Claim("resolution", 1.2, pmid="22", retrieval_source="untrusted_faiss")

    def fake_param_run(self, state):
        state.claims = [reviewed, kb1]
        state.proposed_config = state.config
        return state

    with patch("src.benchmarks.pbmc12k_three_arm.ParameterAgent.run", fake_param_run), \
         patch("src.rag.parameter_recommender.retrieve_alternative", return_value=None):
        setup = arm.build_three_arm_configs(PipelineConfig(), tissue="PBMC")
    assert setup.direct_rag_config.resolution == 1.2
