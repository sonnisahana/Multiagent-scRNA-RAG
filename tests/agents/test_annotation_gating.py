"""PBMC-only marker methods abstain on other tissues; SingleR still votes."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agents.annotation_agent import AnnotationAgent
from src.schemas.state import PipelineState


class _A:
    def __init__(self):
        self.obs = pd.DataFrame({"leiden": pd.Categorical(["0", "0", "1"])})


def _run(tissue):
    state = PipelineState(input_path="x", tissue=tissue)
    state.adata = _A()
    calls = {"overlap": 0, "kb2": 0}
    def o(_): calls["overlap"] += 1; return {"0": "B cell", "1": "NK cell"}
    def k(_): calls["kb2"] += 1; return {"0": "B cell", "1": "NK cell"}
    table = pd.DataFrame({"cluster": ["0", "1"], "gene": ["MS4A1", "NKG7"], "rank": [1, 1], "score": [1.0, 1.0]})
    with patch("src.agents.annotation_agent.annotate_overlap", o), patch("src.agents.annotation_agent.annotate_kb2", k), \
         patch("src.agents.annotation_agent.annotate_singler", lambda _: {"0": "Epithelial cells", "1": "Endothelial cells"}), \
         patch("src.agents.annotation_agent.top_markers_table", lambda *a, **kw: table), \
         patch("src.agents.annotation_agent.AnnotationKB") as kb:
        kb.return_value.annotate.return_value = []
        AnnotationAgent().run(state)
    return state, calls


def test_lung_uses_singler_only():
    state, calls = _run("lung")
    assert calls == {"overlap": 0, "kb2": 0}
    assert [a.cell_type for a in state.annotations] == ["Epithelial cells", "Endothelial cells"]
    assert any(e["action"] == "methods_abstained" for e in state.log)


def test_pbmc_uses_all_methods():
    state, calls = _run("PBMC")
    assert calls == {"overlap": 1, "kb2": 1}
