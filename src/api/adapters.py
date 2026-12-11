# src/api/adapters.py — convert Members 1-3 objects to Member 4 dicts (single choke point)
from __future__ import annotations
from typing import Any


def annotation_to_dict(a: Any) -> dict:
    return {"cluster_id": str(a.cluster_id), "cell_type": a.cell_type,
            "confidence": a.confidence, "cell_state": getattr(a, "cell_state", None),
            "marker_genes": list(getattr(a, "marker_genes", [])),
            "method_votes": dict(getattr(a, "method_votes", {})),
            "sources": dict(getattr(a, "sources", {}))}


def claim_to_dict(c: Any) -> dict:
    return {"parameter": c.parameter, "value": c.value, "pmid": c.pmid or "",
            "verified": bool(c.verified), "confidence": c.confidence,
            "pmcid": getattr(c, "pmcid", None), "title": getattr(c, "title", None),
            "evidence_outcome": getattr(c, "evidence_outcome", None),
            "retrieval_source": getattr(c, "retrieval_source", None),
            "extractor": getattr(c, "extractor", None),
            "snippet": (getattr(c, "source_passage", None) or getattr(c, "snippet", None) or "")[:400] or None}


def _umap(adata: Any, max_points: int = 20000) -> dict | None:
    try:
        import numpy as np
        xy = adata.obsm["X_umap"]
        n = xy.shape[0]
        idx = np.sort(np.random.default_rng(0).choice(n, size=min(n, max_points), replace=False))
        return {"x": xy[idx, 0].round(3).tolist(), "y": xy[idx, 1].round(3).tolist(),
                "cluster": adata.obs["leiden"].astype(str).to_numpy()[idx].tolist(), "n_cells": int(n)}
    except Exception:
        return None


def config_to_dict(cfg: Any) -> dict:
    return cfg.model_dump() if hasattr(cfg, "model_dump") else vars(cfg)


def state_to_results(final: dict) -> dict:
    """The canonical results.json shape consumed by API + UI + reporting."""
    anns = [annotation_to_dict(a) for a in final.get("annotations", [])]
    return {"n_clusters": len(anns),
            "annotations": anns,
            "claims": [claim_to_dict(c) for c in final.get("claims", [])],
            "config": config_to_dict(final["config"]) if final.get("config") else {},
            "review_queue": [a["cluster_id"] for a in anns if a["confidence"] == "LOW"],
            "router": next((e["detail"] for e in final.get("log", []) if e.get("action") == "routed"), None),
            "parameter_decisions": [e["detail"] for e in final.get("log", [])
                                    if e.get("agent") == "verifier" and e.get("action") == "parameter_finalized"],
            "resolution_choice": next((e["detail"] for e in final.get("log", [])
                                       if e.get("action") == "resolution_selected"), None),
            "literature_check": final.get("literature_check"),
            "umap": _umap(final["adata"]) if final.get("adata") is not None else None,
            "error": final.get("error")}