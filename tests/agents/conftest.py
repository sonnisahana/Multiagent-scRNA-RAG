"""Synthetic, offline evidence authority for legacy verifier unit tests only."""
import hashlib
import json

import pytest
import src.rag.evidence as evidence_module


@pytest.fixture(autouse=True)
def synthetic_agent_evidence(monkeypatch, tmp_path):
    definitions = [
        ("ev-123", "123", "resolution", 0.5, "general", "leiden", False, 50),
        ("ev-1", "1", "resolution", 0.5, "general", "leiden", False, 50),
        ("ev-100", "100", "resolution", 0.5, "PBMC", "leiden", False, 50),
        ("ev-101", "101", "mito_pct", 5.0, "PBMC", "not_applicable", False, 50),
        ("ev-102", "102", "n_pcs", 30, "general", "not_applicable", False, 50),
        ("ev-primary", "12345678", "resolution", 0.8, "blood", "leiden", False, 50),
        ("ev-alt", "87654321", "resolution", 0.8, "blood", "leiden", False, 50),
        ("ev-primary-harmony", "12345679", "resolution", 0.8, "blood", "leiden", True, 50),
        ("ev-alt-harmony", "87654322", "resolution", 0.8, "blood", "leiden", True, 50),
    ]
    passages = [f"Synthetic reviewed evidence: {p}={v} for {t} using {m}." for _, _, p, v, t, m, _, _ in definitions]
    source = tmp_path / "source.txt"
    source.write_text("\n".join(passages), encoding="utf-8")
    file_hash = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    authority_id = "test-only-agent-authority"
    snapshot_records = [
        {"pmid": pmid, "pmcid": None, "doi": None, "title": f"Synthetic test record {pmid}",
         "year": 2024, "journal": "Synthetic Test Journal", "publication_date": "2024-01-01"}
        for _, pmid, *_ in definitions
    ]
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"snapshot_schema_version": "1.0", "authority_id": authority_id,
                                    "records": snapshot_records}), encoding="utf-8")
    records = []
    for definition, passage in zip(definitions, passages):
        evidence_id, pmid, parameter, value, tissue, method, use_harmony, n_pcs = definition
        start = source.read_bytes().find(passage.encode("utf-8"))
        records.append({
            "evidence_id": evidence_id, "document_id": f"doc-{evidence_id}",
            "pmid": pmid, "pmcid": None, "doi": None,
            "title": f"Synthetic test record {pmid}", "year": 2024,
            "journal": "Synthetic Test Journal", "publication_date": "2024-01-01",
            "bibliography": {"status": "verified", "authority_id": authority_id,
                             "reference": "snapshot.json", "sha256": file_hash(snapshot)},
            "source_document": {"reference": "source.txt", "sha256": file_hash(source)},
            "passage": passage, "passage_sha256": hashlib.sha256(passage.encode()).hexdigest(),
            "passage_location": {"kind": "utf8_bytes", "start_byte": start,
                                 "end_byte": start + len(passage.encode("utf-8"))}, "parameter": parameter,
            "value": value, "value_range": None, "tissue": tissue, "method": method,
            "preprocessing_context": ({"use_harmony": use_harmony, "n_pcs": n_pcs}
                                      if parameter == "resolution" else {}), "applicability": "exact",
            "review_status": "reviewed", "contradiction": False, "manifest_version": "1.0",
        })
    manifest = tmp_path / "evidence.json"
    manifest.write_text(json.dumps({"manifest_version": "1.0", "records": records}), encoding="utf-8")
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(manifest))
    monkeypatch.setattr(evidence_module, "PRODUCTION_TRUSTED_SNAPSHOT_PINS",
                        {authority_id: file_hash(snapshot)})
