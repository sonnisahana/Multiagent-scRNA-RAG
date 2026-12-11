# src/agents/literature_agent.py — literature check after clustering (data picks, literature checks)
from __future__ import annotations

from src.agents.base import BaseAgent
from src.schemas.state import PipelineState


class LiteratureCheckAgent(BaseAgent):
    """Compares the resolution actually used with published values (verified records, KB-1 papers
    and a live PubMed Central search). Never changes the configuration."""
    agent_id = "literature"

    def __init__(self, live: bool | None = None) -> None:
        self.live = live

    def run(self, state: PipelineState) -> PipelineState:
        from src.config.settings import settings
        from src.rag.literature_check import check
        live = settings.live_literature_search if self.live is None else self.live
        sel = (state.adata.uns.get("resolution_selection") if state.adata is not None else None) or {}
        routed = next((e["detail"] for e in state.log if e.get("action") == "routed"), None) or {}
        try:
            state.literature_check = check(
                state.tissue, (state.dataset_context or {}).get("species"), float(state.config.resolution),
                sel.get("grid_scores"), live=live, verified_applies=state.use_rag, router_reason=routed.get("reason"))
            state.log_event(self.agent_id, "literature_checked",
                            {k: state.literature_check.get(k) for k in ("verdict", "n_values", "range", "median", "message")})
        except Exception as exc:  # noqa: BLE001 - the check is advisory; never fail the run
            state.literature_check = {"verdict": "error", "message": f"literature check failed: {exc}"}
            state.log_event(self.agent_id, "literature_check_failed", {"error": str(exc)})
        return state

    def validate(self, state: PipelineState) -> bool:
        return state.literature_check is not None
