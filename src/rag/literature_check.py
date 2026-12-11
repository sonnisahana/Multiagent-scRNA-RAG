# src/rag/literature_check.py — compare the data-driven resolution with what the literature reports
"""The app's resolution is chosen from the data (stability selector). The literature is then
consulted as a CHECK, never as the setting (PROTOCOL.md results: copied literature values hurt,
the label-free stability criterion beat the default on 12/14 datasets).

Three sources, kept apart and labelled:
  verified  reviewed, checksum-pinned evidence records (parameter_evidence manifest)
  indexed   resolution sentences read from the KB-1 papers retrieved for this tissue
  live      papers found by a live PubMed Central search during this run (unverified)

The check reports the published range, where the chosen value sits in it, and how stable the
clustering is at the literature's typical value compared with the chosen one."""
from __future__ import annotations

from statistics import median
from typing import Any

from loguru import logger

GRID_MIN, GRID_MAX = 0.1, 2.0


def _snap(v: float, grid: dict[float, float]) -> float:
    return min(grid, key=lambda r: abs(r - v))


def verified_values(tissue: str) -> list[dict[str, Any]]:
    from src.agents.router_agent import evidence_facts
    return [{"source": "verified", "value": float(e["value"]), "title": e["title"], "year": e["year"],
             "pmid": e["pmid"], "species": e.get("species")} for e in evidence_facts(tissue)]


def indexed_values(tissue: str, k: int = 6, extractor=None) -> list[dict[str, Any]]:
    from src.config.settings import settings
    from src.rag.resolution_extractor import ResolutionExtractor
    from src.rag.retriever import Retriever
    from src.rag.live_search import CLUSTER, STATES
    extractor = extractor or ResolutionExtractor()
    store = Retriever(settings.kb1_index).store
    # over-fetch, then keep chunks of this tissue's papers that actually state a clustering resolution
    # ("high-resolution data" and other tissues' chunks otherwise fill the top k)
    hits = [h for h in store.search(f"Leiden Louvain clustering resolution parameter {tissue} single-cell RNA-seq", k=400)
            if h.get("tissue") == tissue and STATES.search(h["text"]) and CLUSTER.search(h["text"])]
    out, seen = [], set()
    for h in hits:
        if len(out) >= k:
            break
        pid = h.get("pmcid")
        if pid in seen:
            continue
        ex = extractor.from_text(h["text"])
        if ex.value is not None:
            seen.add(pid)
            out.append({"source": "indexed", "value": float(ex.value), "title": h.get("title"), "year": h.get("year"),
                        "pmcid": pid, "pmid": h.get("pmid"), "sentence": ex.sentence, "tissue": h.get("tissue")})
    return out


def check(tissue: str, species: str | None, chosen: float, grid_scores: dict[float, float] | None,
          live: bool = True, verified_applies: bool | None = None, router_reason: str | None = None) -> dict[str, Any]:
    sources: dict[str, Any] = {}
    try:
        sources["verified"] = verified_values(tissue)
    except Exception as exc:  # noqa: BLE001
        logger.warning("verified evidence unavailable: {}", exc)
        sources["verified"] = []
    try:
        sources["indexed"] = indexed_values(tissue)
    except Exception as exc:  # noqa: BLE001
        logger.warning("KB-1 retrieval unavailable: {}", exc)
        sources["indexed"] = []
    if live:
        from src.rag.live_search import search
        sources["live"] = search(tissue, species)
    else:
        sources["live"] = {"status": "off", "findings": []}
    values = ([v["value"] for v in sources["verified"]] + [v["value"] for v in sources["indexed"]]
              + [f["value"] for f in sources["live"].get("findings", [])])
    result: dict[str, Any] = {"chosen": chosen, "sources": sources, "n_values": len(values),
                              "verified_applies": verified_applies, "router_reason": router_reason}
    if not values:
        result.update(verdict="no_literature",
                      message="No published resolution was found for this tissue; the data-driven choice stands alone.")
        return result
    lo, hi, med = min(values), max(values), float(median(values))
    below = sum(v < chosen for v in values) / len(values)
    result.update(range=[lo, hi], median=med, share_below_chosen=round(below, 2))
    if grid_scores:
        g = {round(float(k), 6): float(s) for k, s in grid_scores.items()}
        at = _snap(med, g)
        result["stability"] = {"chosen": round(g[_snap(chosen, g)], 3), "literature_median": round(g[at], 3),
                               "literature_median_on_grid": at}
    inside = lo <= chosen <= hi
    result["verdict"] = "within_published_range" if inside else "outside_published_range"
    stab = result.get("stability")
    msg = (f"Chosen resolution {chosen:g} lies {'within' if inside else 'OUTSIDE'} the published range "
           f"{lo:g}–{hi:g} ({len(values)} values; median {med:g}).")
    if stab:
        msg += (f" Clustering stability here: {stab['chosen']:.2f} at the chosen value vs "
                f"{stab['literature_median']:.2f} at the literature median.")
    if not inside:
        msg += " Worth a look: no paper reports a value this " + ("low." if chosen < lo else "high.")
    result["message"] = msg
    return result
