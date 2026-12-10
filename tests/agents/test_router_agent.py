"""RouterAgent (arm A3): facts filtering, fallback rule, cache, graph skip path. LLM mocked."""
from __future__ import annotations

from unittest.mock import patch

from src.agents.router_agent import RouterAgent, ROUTER_PROMPT
from src.benchmarks.router_arm import dataset_facts, router_arm_config
from src.schemas.config import PipelineConfig
from src.schemas.state import PipelineState


from pathlib import Path

V2 = str(Path(__file__).resolve().parents[2] / "data/kb/parameter_evidence.v2.json")


def _agent(tmp_path):
    # tests/agents/conftest.py swaps in a fixture manifest; the router tests need the real v2 file
    return RouterAgent(model="gemma3:27b", cache_path=tmp_path / "router.jsonl", manifest_path=V2)


def test_labels_never_reach_the_prompt(tmp_path):
    seen = []
    def fake_ask(self, prompt):
        seen.append(prompt)
        return {"use_rag": True, "reason": "comparable samples"}
    with patch.object(RouterAgent, "_ask", fake_ask):
        d = _agent(tmp_path).decide({"tissue": "PBMC", "species": "human",
                                     "expected_label_counts": {"B": 10}, "label_column": "celltype"})
    assert d.use_rag and d.decided_by == "gemma3:27b"
    assert "label" not in seen[0].lower() and "expected" not in seen[0]
    assert seen[0].count("| species: human |") == 4      # evidence species is shown
    assert d.facts["n_papers"] == 4 and sorted(d.facts["values"]) == [0.1, 0.8, 1.0, 2.0]


def test_model_failure_uses_the_paper_count_rule(tmp_path):
    with patch.object(RouterAgent, "_ask", side_effect=ConnectionError("down")):
        yes = _agent(tmp_path).decide({"tissue": "lung", "species": "human"})
        no = _agent(tmp_path).decide({"tissue": "kidney", "species": "human"})
    assert yes.use_rag and yes.decided_by == "rule_fallback" and yes.failure == "gemma3:27b:ConnectionError"
    assert not no.use_rag and no.facts["n_papers"] == 0


def test_malformed_output_falls_back(tmp_path):
    with patch.object(RouterAgent, "_ask", side_effect=ValueError("router output lacks a boolean use_rag")):
        d = _agent(tmp_path).decide({"tissue": "pancreas", "species": "human"})
    assert d.decided_by == "rule_fallback" and d.use_rag


def test_decisions_are_cached(tmp_path):
    with patch.object(RouterAgent, "_ask", return_value={"use_rag": False, "reason": "mouse"}):
        first = _agent(tmp_path).decide(dataset_facts("paul15"))
    with patch.object(RouterAgent, "_ask", side_effect=AssertionError("called")):
        again = _agent(tmp_path).decide(dataset_facts("paul15"))
    assert first.use_rag is again.use_rag is False and again.reason == "mouse"


def test_a3_is_a2_or_a0_only(tmp_path):
    base, ver = PipelineConfig(), PipelineConfig(resolution=0.5)
    with patch.object(RouterAgent, "_ask", return_value={"use_rag": True, "reason": "ok"}):
        yes = _agent(tmp_path).decide({"tissue": "lung"})
    assert router_arm_config(base, ver, yes).resolution == 0.5
    yes.use_rag = False
    assert router_arm_config(base, ver, yes).resolution == 0.7


def test_router_skip_routes_straight_to_analysis(tmp_path):
    from src.orchestrator import graph
    state = PipelineState(input_path="x", tissue="bone_marrow")
    state.use_rag = False
    assert graph._route("router")(state) == "analysis"
    state.use_rag = True
    assert graph._route("router")(state) == "parameter"


def test_agent_run_logs_decision_and_cell_count(tmp_path):
    class A: n_obs = 1234
    state = PipelineState(input_path="x", tissue="PBMC", dataset_context={"species": "human"})
    state.adata = A()
    with patch.object(RouterAgent, "_ask", return_value={"use_rag": True, "reason": "ok"}):
        _agent(tmp_path).run(state)
    event = next(e for e in state.log if e["action"] == "routed")
    assert state.use_rag is True and event["detail"]["facts"]["dataset"]["n_cells"] == 1234


def test_prompt_mentions_the_consensus_minimum():
    assert "{min_papers}" in ROUTER_PROMPT
