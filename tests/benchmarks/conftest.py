"""Synthetic offline evidence for benchmark configuration unit tests."""
import hashlib
import json

import pytest
import src.rag.evidence as evidence_module


@pytest.fixture(autouse=True)
def synthetic_benchmark_evidence(monkeypatch, tmp_path):
    definitions = [("ev-123", "123", 0.8), ("ev-456", "456", 0.9)]
    passages = [f"Leiden clustering used resolution {value} on PBMC data." for _, _, value in definitions]
    source = tmp_path / "source.txt"
    source.write_text("\n".join(passages), encoding="utf-8")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    authority_id = "test-only-benchmark-authority"
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({
        "snapshot_schema_version": "1.0", "authority_id": authority_id,
        "records": [{"pmid": pmid, "pmcid": None, "doi": None,
                     "title": f"Synthetic benchmark test record {pmid}", "year": 2024,
                     "journal": "Synthetic Test Journal", "publication_date": "2024-01-01"}
                    for _, pmid, _ in definitions],
    }), encoding="utf-8")
    records = []
    for (evidence_id, pmid, value), passage in zip(definitions, passages):
        start = source.read_bytes().find(passage.encode("utf-8"))
        records.append({
            "evidence_id": evidence_id, "document_id": f"doc-{evidence_id}",
            "pmid": pmid, "pmcid": None, "doi": None,
            "title": f"Synthetic benchmark test record {pmid}", "year": 2024,
            "journal": "Synthetic Test Journal", "publication_date": "2024-01-01",
            "bibliography": {"status": "verified", "authority_id": authority_id,
                             "reference": "snapshot.json", "sha256": digest(snapshot)},
            "source_document": {"reference": "source.txt", "sha256": digest(source)},
            "passage": passage, "passage_sha256": hashlib.sha256(passage.encode()).hexdigest(),
            "passage_location": {"kind": "utf8_bytes", "start_byte": start,
                                 "end_byte": start + len(passage.encode("utf-8"))}, "parameter": "resolution",
            "value": value, "value_range": None, "tissue": "PBMC", "method": "leiden",
            "preprocessing_context": {"use_harmony": True, "n_pcs": 4}, "applicability": "exact",
            "review_status": "reviewed", "contradiction": False, "manifest_version": "1.0",
        })
    manifest = tmp_path / "evidence.json"
    manifest.write_text(json.dumps({"manifest_version": "1.0", "records": records}), encoding="utf-8")
    monkeypatch.setenv("SCRNA_EVIDENCE_MANIFEST", str(manifest))
    monkeypatch.setattr(evidence_module, "PRODUCTION_TRUSTED_SNAPSHOT_PINS",
                        {authority_id: digest(snapshot)})
