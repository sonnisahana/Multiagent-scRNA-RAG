# Orchestrates the complete workflow
# src/orchestrator/run_pipeline.py — one-call entry point (Member 3, Task 6)
from __future__ import annotations
from src.schemas.state import PipelineState
from src.orchestrator.graph import build_graph


def run_pipeline(input_path: str, tissue: str = "general", disease: str = "",
                 dataset_context: dict | None = None, resolution_mode: str = "fixed",
                 user_resolution: float | None = None) -> PipelineState:
    """resolution_mode "stability": the data choose the Leiden resolution (the app's setting);
    "fixed": cluster at the configured/verified value (benchmarks, tests)."""
    from src.schemas.config import PipelineConfig
    graph = build_graph()
    initial = PipelineState(input_path=input_path, tissue=tissue, disease=disease,
                            config=PipelineConfig(resolution_mode="user" if user_resolution is not None else resolution_mode,
                                                  user_resolution=user_resolution),
                            dataset_context=dict(dataset_context or {}))
    final = graph.invoke(initial)

    # FR-26: persist audit trail to disk
    try:
        audit = PipelineState(input_path=input_path, tissue=tissue)
        audit.config = final["config"]
        audit.claims = final["claims"]
        audit.annotations = final["annotations"]
        audit.log = final["log"]
        audit.export_audit()
    except Exception as e:
        from loguru import logger
        logger.warning("audit export failed: {}", e)

    return final