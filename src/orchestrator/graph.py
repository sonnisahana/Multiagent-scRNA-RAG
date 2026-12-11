# src/orchestrator/graph.py — LangGraph orchestration with retry loop (Member 3, Task 6 + FR-25)
from __future__ import annotations
from langgraph.graph import StateGraph, END
from loguru import logger

from src.schemas.state import PipelineState
from src.agents.data_agent import DataAgent
from src.agents.parameter_agent import ParameterAgent
from src.agents.verifier_agent import VerifierAgent
from src.agents.analysis_agent import AnalysisAgent
from src.agents.annotation_agent import AnnotationAgent
from src.agents.router_agent import RouterAgent
from src.agents.literature_agent import LiteratureCheckAgent

_AGENTS = {
    "data": DataAgent(), "router": RouterAgent(), "parameter": ParameterAgent(), "verifier": VerifierAgent(),
    "analysis": AnalysisAgent(), "literature": LiteratureCheckAgent(), "annotation": AnnotationAgent(),
}
# the happy-path order
_NEXT = {"data": "router", "router": "parameter", "parameter": "verifier", "verifier": "analysis",
         "analysis": "literature", "literature": "annotation", "annotation": END}


def _node(name: str):
    agent = _AGENTS[name]
    def fn(state: PipelineState) -> PipelineState:
        state = agent.run(state)
        return state
    return fn


def _route(name: str):
    """Conditional edge: if validate() passed -> next node; if failed and retries
    remain -> loop back to this same node; if retries exhausted -> continue anyway."""
    agent = _AGENTS[name]
    def decide(state: PipelineState) -> str:
        if agent.validate(state):
            if name == "router" and state.use_rag is False:
                state.log_event("router", "rag_skipped", {"config": "trusted default"})
                return "analysis"                       # keep default parameters
            return _NEXT[name]                          # passed -> move on
        tries = state.retry_count.get(name, 0)
        if tries < state.max_retries:
            state.retry_count[name] = tries + 1
            logger.warning("{} failed validation; retry {}/{}", name, tries + 1, state.max_retries)
            return name                                 # loop back to retry
        logger.error("{} exhausted retries", name)
        if name == "data":                             # no data => cannot continue
            state.error = state.error or "Data loading failed after retries"
            return END                                 # stop the pipeline cleanly
        return _NEXT[name]                              # other agents: continue degraded
    return decide


def build_graph():
    g = StateGraph(PipelineState)
    for name in _AGENTS:
        g.add_node(name, _node(name))
    g.set_entry_point("data")
    for name in _AGENTS:
        targets = {_NEXT[name]: _NEXT[name], name: name}
        if name == "data":
            targets[END] = END          # allow data node to route to END on failure
        if name == "router":
            targets["analysis"] = "analysis"   # router may skip parameter + verifier
        g.add_conditional_edges(name, _route(name), targets)
    return g.compile()