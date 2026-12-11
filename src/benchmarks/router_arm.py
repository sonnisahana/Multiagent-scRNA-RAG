# src/benchmarks/router_arm.py — arm A3 (router + verified RAG), PROTOCOL.md section 10
"""A3 resolution = A2's verified resolution when the router says use_rag, else A0's
trusted default. The router sees only pre-clustering facts
(benchmarks/router/dataset_facts.v1.json), so A3 never uses labels."""
from __future__ import annotations

import json
from pathlib import Path

from src.agents.router_agent import RouterAgent, RouterDecision
from src.schemas.config import PipelineConfig

FACTS = Path(__file__).resolve().parents[2] / "benchmarks/router/dataset_facts.v1.json"


def dataset_facts(dataset_id: str) -> dict:
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    return dict(facts[dataset_id])


def router_arm_config(baseline: PipelineConfig, verified: PipelineConfig,
                      decision: RouterDecision) -> PipelineConfig:
    chosen = verified if decision.use_rag else baseline
    return chosen.model_copy(deep=True)


def decide_for_dataset(dataset_id: str, router: RouterAgent | None = None) -> RouterDecision:
    return (router or RouterAgent()).decide(dataset_facts(dataset_id))
