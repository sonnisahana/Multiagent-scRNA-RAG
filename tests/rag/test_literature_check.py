"""Literature check: compares the chosen resolution with published values; never sets it."""
import pytest

from src.rag import literature_check as lc
from src.rag import live_search


@pytest.fixture
def sources(monkeypatch):
    monkeypatch.setattr(lc, "verified_values", lambda t: [{"source": "verified", "value": 0.5, "title": "A", "year": 2026, "pmid": "1"}])
    monkeypatch.setattr(lc, "indexed_values", lambda t: [{"source": "indexed", "value": 0.8, "title": "B", "pmcid": "PMC2"}])
    monkeypatch.setattr(live_search, "search", lambda t, s: {"status": "ok", "papers_read": 3,
                                                             "findings": [{"value": 1.2, "title": "C", "pmcid": "PMC3", "sentence": "x"}]})


def test_within_range_reports_stability_at_literature_median(sources):
    r = lc.check("PBMC", "human", 0.6, {0.5: 0.9, 0.6: 0.95, 0.8: 0.7, 1.2: 0.6})
    assert r["verdict"] == "within_published_range" and r["range"] == [0.5, 1.2] and r["median"] == 0.8
    assert r["stability"] == {"chosen": 0.95, "literature_median": 0.7, "literature_median_on_grid": 0.8}
    assert r["n_values"] == 3 and r["chosen"] == 0.6


def test_outside_range_is_flagged(sources):
    r = lc.check("PBMC", "human", 0.1, None)
    assert r["verdict"] == "outside_published_range" and "OUTSIDE" in r["message"] and "low" in r["message"]


def test_no_literature(monkeypatch):
    monkeypatch.setattr(lc, "verified_values", lambda t: [])
    monkeypatch.setattr(lc, "indexed_values", lambda t: [])
    r = lc.check("general", None, 0.4, None, live=False)
    assert r["verdict"] == "no_literature" and r["sources"]["live"]["status"] == "off"


def test_live_search_query_scope():
    assert live_search.query_for("kidney", "human") is None
    q = live_search.query_for("lung", "mouse")
    assert "lung[Abstract]" in q and "mice[Abstract]" in q and '"open access"[filter]' in q


def test_live_search_offline_does_not_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(live_search, "CACHE", tmp_path / "c.jsonl")
    import Bio.Entrez as E

    def boom(**kw):
        raise OSError("no network")
    monkeypatch.setattr(E, "esearch", boom)
    r = live_search.search("PBMC", "human")
    assert r["status"] == "unavailable" and r["findings"] == []
