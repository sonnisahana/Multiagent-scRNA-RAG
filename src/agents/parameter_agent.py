# src/agents/parameter_agent.py — wraps Member 2's RAG recommender (Member 3, Task 2)
from src.agents.base import BaseAgent
from src.schemas.state import PipelineState, Claim
from src.rag.parameter_recommender import recommend_parameters


class ParameterAgent(BaseAgent):
    agent_id = "parameter"

    def run(self, state: PipelineState) -> PipelineState:
        cfg, claims = recommend_parameters(state.tissue, state.disease)   # Member 2's code
        state.proposed_config = cfg
        for c in claims:
            state.claims.append(Claim(
                parameter=c["parameter"], value=c["value"], pmid=c.get("pmid", ""),
                tissue=c.get("tissue", state.tissue), confidence=c.get("confidence", "MED"),
                pmcid=c.get("pmcid"), doi=c.get("doi"), title=c.get("title"),
                year=c.get("year"), snippet=c.get("snippet"),
                retrieval_score=c.get("retrieval_score"), evidence_id=c.get("evidence_id"),
                document_id=c.get("document_id"), source_passage=c.get("source_passage"),
                source_passage_sha256=c.get("source_passage_sha256"),
                claim_scope=c.get("claim_scope"),
                promotion_eligible=bool(c.get("promotion_eligible", False)),
                supports_recommendation=bool(c.get("supports_recommendation", False)),
                supports_optimality=bool(c.get("supports_optimality", False)),
                retrieval_source=c.get("retrieval_source"),
                extractor=c.get("extractor"),
                extractor_fallback_used=bool(c.get("extractor_fallback_used", False)),
            ))
        state.log_event(self.agent_id, "recommended",
                        {"n_claims": len(claims), "resolution": cfg.resolution})
        return state

    def validate(self, state: PipelineState) -> bool:
        return state.config is not None      # always returns a config (defaults if RAG finds nothing)
