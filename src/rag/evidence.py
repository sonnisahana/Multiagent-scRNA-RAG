"""Deterministic, offline validation of parameter-evidence manifests.

Retrieval relevance is deliberately separate from scientific verification.  A
claim is promotable only when a reviewed manifest record has verified
bibliography, intact local sources, and exact applicability to the claim.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any


MANIFEST_VERSION = "1.0"
BIBLIOGRAPHIC_SNAPSHOT_VERSION = "1.0"
def _default_manifest() -> Path:
    from src.config.settings import settings  # local import keeps this module light
    return Path(settings.evidence_manifest)


DEFAULT_EVIDENCE_MANIFEST = _default_manifest()
# Production intentionally has no trust anchor until an independently obtained
# authoritative snapshot is reviewed and its digest is pinned in code. Manifest
# fields and environment variables cannot add trust anchors.
PRODUCTION_TRUSTED_SNAPSHOT_PINS: dict[str, str] = {
    # Independently acquired NCBI PubMed record preserved by Stage 9B.  This
    # pin authenticates publication identity only; claim support is still
    # checked separately against the original PMC source passage and context.
    "ncbi-pubmed-stage9b-20261028":
        "acd6640c748a3d3e17261970f0389d71b22b2a8af30c49207b042fbad0859887",
    # NCBI PubMed esummary for the 18 reviewed reported-use papers of
    # data/kb/parameter_evidence.v2.json (scripts/build_evidence_manifest.py, 2026-12-10).
    "ncbi-pubmed-evidence-v2":
        "d5dd61780edb7d1b79334b17b0702db3a09c49d2483584b6a05c5f46cb1fcd3f",
}
# Clustering methods whose resolution parameter is treated as one evidence family
# (Seurat FindClusters defaults to Louvain; Scanpy to Leiden). PROTOCOL.md section 10.
METHOD_FAMILIES: dict[str, frozenset[str]] = {"leiden": frozenset({"leiden", "louvain"})}
# Evidence n_pcs inside this range counts as compatible with the pipeline's PCA.
COMPATIBLE_N_PCS = (20, 50)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PMID = re.compile(r"^[1-9][0-9]*$")
_PMCID = re.compile(r"^PMC[1-9][0-9]*$", re.IGNORECASE)
_OUTCOMES = {
    "verified_support",
    "verified_reported_use",
    "verified_recommendation_support",
    "verified_optimization_support",
    "related_only",
    "identifier_conflict",
    "bibliography_unverified",
    "value_mismatch",
    "method_mismatch",
    "tissue_mismatch",
    "missing_evidence",
    "passage_hash_mismatch",
    "contradictory",
    "malformed_evidence",
    "ambiguous_evidence",
}


class EvidenceManifestError(ValueError):
    """The manifest itself is unsafe to use."""


@dataclass(frozen=True)
class EvidenceVerdict:
    outcome: str
    reasons: tuple[str, ...] = ()
    evidence_id: str | None = None
    document_id: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.outcome in {
            "verified_support", "verified_reported_use",
            "verified_recommendation_support", "verified_optimization_support",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_tissue(value: Any) -> str:
    """'bone_marrow', 'Bone-Marrow' and 'bone marrow' are the same tissue."""
    return " ".join(re.split(r"[\s_\-]+", str(value or "").strip().lower()))


def _context_compatible(key: str, required: Any, evidence: Any) -> bool:
    if key == "n_pcs" and isinstance(evidence, int) and isinstance(required, int):
        lo, hi = COMPATIBLE_N_PCS
        return evidence == required or (lo <= evidence <= hi and lo <= required <= hi)
    return evidence == required


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value.lower()))


def _same_number(left: Any, right: Any) -> bool:
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError, OverflowError):
        return False


class EvidenceValidator:
    """Validate claims against a strict, versioned local evidence manifest."""

    def __init__(self, manifest_path: str | Path | None = None, *,
                 trusted_snapshot_pins: dict[str, str] | None = None) -> None:
        configured = manifest_path or os.environ.get("SCRNA_EVIDENCE_MANIFEST")
        path = Path(configured or DEFAULT_EVIDENCE_MANIFEST)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        self.path = path
        self.manifest = self._load(path)
        self.records = self.manifest["records"]
        self.trusted_snapshot_pins = dict(
            PRODUCTION_TRUSTED_SNAPSHOT_PINS
            if trusted_snapshot_pins is None else trusted_snapshot_pins
        )

    @staticmethod
    def _load(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvidenceManifestError(f"Cannot load evidence manifest {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("manifest_version") != MANIFEST_VERSION:
            raise EvidenceManifestError(
                f"Evidence manifest must declare manifest_version={MANIFEST_VERSION!r}"
            )
        records = payload.get("records")
        if not isinstance(records, list):
            raise EvidenceManifestError("Evidence manifest records must be a list")
        seen: set[str] = set()
        for index, record in enumerate(records):
            EvidenceValidator._validate_record_shape(record, index)
            evidence_id = record["evidence_id"]
            if evidence_id in seen:
                raise EvidenceManifestError(f"Duplicate evidence_id: {evidence_id}")
            seen.add(evidence_id)
        return payload

    @staticmethod
    def _validate_record_shape(record: Any, index: int) -> None:
        required = {
            "evidence_id", "document_id", "pmid", "pmcid", "doi", "title", "year",
            "journal", "publication_date",
            "bibliography", "source_document", "passage", "passage_sha256",
            "passage_location", "parameter", "value", "value_range", "tissue",
            "method", "preprocessing_context", "applicability", "review_status",
            "contradiction", "manifest_version",
        }
        if not isinstance(record, dict):
            raise EvidenceManifestError(f"Evidence record {index} must be an object")
        missing = sorted(required - record.keys())
        if missing:
            raise EvidenceManifestError(f"Evidence record {index} missing fields: {missing}")
        if record["manifest_version"] != MANIFEST_VERSION:
            raise EvidenceManifestError(f"Evidence record {index} has a version conflict")
        if not all(isinstance(record[key], str) and record[key] for key in ("evidence_id", "document_id", "parameter")):
            raise EvidenceManifestError(f"Evidence record {index} has an invalid identity")
        if not isinstance(record["title"], str) or not record["title"].strip():
            raise EvidenceManifestError(f"Evidence record {index} has an invalid title")
        if record["year"] is not None and not isinstance(record["year"], int):
            raise EvidenceManifestError(f"Evidence record {index} has an invalid year")
        if record["doi"] is not None and not isinstance(record["doi"], str):
            raise EvidenceManifestError(f"Evidence record {index} has an invalid DOI")
        if record["journal"] is not None and not isinstance(record["journal"], str):
            raise EvidenceManifestError(f"Evidence record {index} has an invalid journal")
        if record["publication_date"] is not None and not isinstance(record["publication_date"], str):
            raise EvidenceManifestError(f"Evidence record {index} has an invalid publication date")
        pmid, pmcid = record["pmid"], record["pmcid"]
        if pmid is not None and (not isinstance(pmid, str) or not _PMID.fullmatch(pmid)):
            raise EvidenceManifestError(f"Evidence record {index} has malformed PMID")
        if pmcid is not None and (not isinstance(pmcid, str) or not _PMCID.fullmatch(pmcid)):
            raise EvidenceManifestError(f"Evidence record {index} has malformed PMCID")
        if pmid is None and pmcid is None:
            raise EvidenceManifestError(f"Evidence record {index} has no bibliographic identifier")
        if record["value"] is not None and record["value_range"] is not None:
            raise EvidenceManifestError(f"Evidence record {index} has ambiguous value and range")
        value_range = record["value_range"]
        if value_range is not None and (
            not isinstance(value_range, list) or len(value_range) != 2
            or not all(isinstance(v, (int, float)) for v in value_range)
            or value_range[0] > value_range[1]
        ):
            raise EvidenceManifestError(f"Evidence record {index} has malformed value_range")
        if not isinstance(record["bibliography"], dict) or not isinstance(record["source_document"], dict):
            raise EvidenceManifestError(f"Evidence record {index} has malformed provenance")
        if record["bibliography"].get("status") not in {"verified", "unverified", "conflict"}:
            raise EvidenceManifestError(f"Evidence record {index} has invalid bibliography status")
        if not isinstance(record["bibliography"].get("authority_id"), str):
            raise EvidenceManifestError(f"Evidence record {index} has invalid bibliography authority")
        if not isinstance(record["source_document"].get("reference"), str):
            raise EvidenceManifestError(f"Evidence record {index} has invalid source reference")
        if not _valid_sha256(record["source_document"].get("sha256")):
            raise EvidenceManifestError(f"Evidence record {index} has invalid source hash")
        if not isinstance(record["passage_location"], dict):
            raise EvidenceManifestError(f"Evidence record {index} has invalid passage location")
        if record["passage_location"].get("kind") not in {"utf8_bytes", "jsonl_field_chars"}:
            raise EvidenceManifestError(f"Evidence record {index} has unsupported passage location kind")
        if not isinstance(record["tissue"], str) or not record["tissue"].strip():
            raise EvidenceManifestError(f"Evidence record {index} has invalid tissue")
        if not isinstance(record["method"], str) or not record["method"].strip():
            raise EvidenceManifestError(f"Evidence record {index} has invalid method")
        if not isinstance(record["preprocessing_context"], dict):
            raise EvidenceManifestError(f"Evidence record {index} has invalid preprocessing context")
        if record["applicability"] not in {"exact", "related_only", "contradictory"}:
            raise EvidenceManifestError(f"Evidence record {index} has invalid applicability")
        if record["review_status"] not in {"reviewed", "unreviewed"}:
            raise EvidenceManifestError(f"Evidence record {index} has invalid review_status")
        if not isinstance(record["contradiction"], bool):
            raise EvidenceManifestError(f"Evidence record {index} has invalid contradiction flag")

    def _record_for_claim(self, claim: Any) -> tuple[dict[str, Any] | None, EvidenceVerdict | None]:
        evidence_id = getattr(claim, "evidence_id", None)
        claim_pmid = str(getattr(claim, "pmid", "") or "")
        claim_pmcid = str(getattr(claim, "pmcid", "") or "")
        if claim_pmid.upper().startswith("PMC"):
            return None, EvidenceVerdict("identifier_conflict", ("pmcid_supplied_as_pmid",))

        if evidence_id:
            matches = [r for r in self.records if r["evidence_id"] == evidence_id]
        else:
            matches = [
                r for r in self.records
                if (claim_pmid and r["pmid"] == claim_pmid)
                or (claim_pmcid and str(r["pmcid"] or "").upper() == claim_pmcid.upper())
            ]
            # Detect the legacy failure mode where a numeric PMC identifier was
            # placed into the PMID field.  It must never be silently relabelled.
            if not matches and claim_pmid:
                pmcid_matches = [
                    r for r in self.records
                    if str(r["pmcid"] or "").upper().removeprefix("PMC") == claim_pmid
                ]
                if pmcid_matches:
                    r = pmcid_matches[0]
                    return None, EvidenceVerdict(
                        "identifier_conflict", ("numeric_pmc_identifier_supplied_as_pmid",),
                        r["evidence_id"], r["document_id"], r["pmid"], r["pmcid"],
                    )
        if not matches:
            return None, EvidenceVerdict("missing_evidence", ("no_manifest_record",))
        if len(matches) != 1:
            return None, EvidenceVerdict("ambiguous_evidence", ("multiple_manifest_records",))
        return matches[0], None

    def _local_file_status(self, descriptor: dict[str, Any]) -> tuple[bool, str | None]:
        reference, expected = descriptor.get("reference"), descriptor.get("sha256")
        if not reference or not _valid_sha256(expected):
            return False, "missing_or_invalid_source_reference"
        path = Path(reference)
        if not path.is_absolute():
            path = self.path.parent / path
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return False, "source_reference_unavailable"
        return actual == expected.lower(), None if actual == expected.lower() else "source_hash_mismatch"

    @staticmethod
    def _normal_text(value: Any) -> str:
        return " ".join(str(value or "").split()).casefold()

    def _verified_bibliography(self, record: dict[str, Any]) -> tuple[bool, str | None]:
        descriptor = record["bibliography"]
        authority_id = descriptor.get("authority_id")
        pinned = self.trusted_snapshot_pins.get(authority_id)
        if not _valid_sha256(pinned):
            return False, "authority_not_independently_pinned"
        if descriptor.get("sha256") != pinned:
            return False, "manifest_snapshot_hash_not_trusted"
        snapshot_ok, reason = self._local_file_status(descriptor)
        if not snapshot_ok:
            return False, reason
        path = Path(descriptor["reference"])
        if not path.is_absolute():
            path = self.path.parent / path
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, "authoritative_snapshot_malformed"
        if not isinstance(snapshot, dict) or snapshot.get("snapshot_schema_version") != BIBLIOGRAPHIC_SNAPSHOT_VERSION:
            return False, "authoritative_snapshot_schema_invalid"
        if snapshot.get("authority_id") != authority_id or not isinstance(snapshot.get("records"), list):
            return False, "authoritative_snapshot_identity_invalid"
        matches = [
            item for item in snapshot["records"]
            if isinstance(item, dict) and (
                (record["pmid"] and item.get("pmid") == record["pmid"])
                or (record["pmcid"] and str(item.get("pmcid") or "").upper() == record["pmcid"].upper())
            )
        ]
        if len(matches) != 1:
            return False, "authoritative_record_missing_or_ambiguous"
        item = matches[0]
        required = {"pmid", "pmcid", "doi", "title", "year", "journal", "publication_date"}
        if required - item.keys():
            return False, "authoritative_record_schema_invalid"
        exact_fields = ("pmid", "pmcid", "year", "publication_date")
        if any(item.get(key) != record.get(key) for key in exact_fields):
            return False, "authoritative_identifier_or_metadata_mismatch"
        if self._normal_text(item.get("doi")) != self._normal_text(record.get("doi")):
            return False, "authoritative_doi_mismatch"
        if self._normal_text(item.get("title")) != self._normal_text(record.get("title")):
            return False, "authoritative_title_mismatch"
        if self._normal_text(item.get("journal")) != self._normal_text(record.get("journal")):
            return False, "authoritative_journal_mismatch"
        return True, None

    def _passage_matches_location(self, record: dict[str, Any], source_path: Path) -> tuple[bool, str | None]:
        location = record["passage_location"]
        passage = record["passage"]
        try:
            if location["kind"] == "utf8_bytes":
                start, end = location["start_byte"], location["end_byte"]
                if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                    return False, "passage_location_invalid"
                extracted = source_path.read_bytes()[start:end].decode("utf-8")
            else:
                line_index = location["line_index"]
                field_name = location["field"]
                start, end = location["start_char"], location["end_char"]
                if not all(isinstance(v, int) for v in (line_index, start, end)) or line_index < 0 or start < 0 or end < start:
                    return False, "passage_location_invalid"
                lines = source_path.read_text(encoding="utf-8").splitlines()
                item = json.loads(lines[line_index])
                field_value = item[field_name]
                if not isinstance(field_value, str):
                    return False, "passage_location_invalid"
                extracted = field_value[start:end]
        except (OSError, IndexError, KeyError, UnicodeDecodeError, json.JSONDecodeError):
            return False, "passage_location_invalid"
        return extracted == passage, None if extracted == passage else "passage_location_mismatch"

    def validate(self, claim: Any, *, tissue: str, expected_method: str | None,
                 preprocessing_context: dict[str, Any] | None = None) -> EvidenceVerdict:
        record, early = self._record_for_claim(claim)
        if early is not None:
            return early
        assert record is not None
        base = {
            "evidence_id": record["evidence_id"], "document_id": record["document_id"],
            "pmid": record["pmid"], "pmcid": record["pmcid"],
        }

        claim_pmid = str(getattr(claim, "pmid", "") or "")
        claim_pmcid = str(getattr(claim, "pmcid", "") or "")
        if (claim_pmid and claim_pmid != str(record["pmid"] or "")) or (
            claim_pmcid and claim_pmcid.upper() != str(record["pmcid"] or "").upper()
        ) or record["bibliography"].get("status") == "conflict":
            return EvidenceVerdict("identifier_conflict", ("claim_and_record_identifiers_disagree",), **base)

        bibliography = record["bibliography"]
        if bibliography.get("status") != "verified":
            return EvidenceVerdict("bibliography_unverified", ("authoritative_bibliography_not_verified",), **base)
        snapshot_ok, snapshot_reason = self._verified_bibliography(record)
        if not snapshot_ok:
            return EvidenceVerdict("bibliography_unverified", (snapshot_reason or "snapshot_invalid",), **base)

        passage = record["passage"]
        if not isinstance(passage, str) or not passage.strip():
            return EvidenceVerdict("missing_evidence", ("source_passage_absent",), **base)
        if not _valid_sha256(record["passage_sha256"]) or sha256_text(passage) != record["passage_sha256"].lower():
            return EvidenceVerdict("passage_hash_mismatch", ("source_passage_hash_failed",), **base)
        claim_passage = getattr(claim, "source_passage", None)
        claim_passage_hash = getattr(claim, "source_passage_sha256", None)
        if claim_passage is not None:
            if not _valid_sha256(claim_passage_hash) or sha256_text(claim_passage) != claim_passage_hash.lower():
                return EvidenceVerdict("passage_hash_mismatch", ("retrieved_passage_hash_failed",), **base)
            if passage not in claim_passage:
                return EvidenceVerdict("related_only", ("retrieved_passage_does_not_contain_evidence",), **base)
        source_ok, source_reason = self._local_file_status(record["source_document"])
        if not source_ok:
            outcome = "passage_hash_mismatch" if source_reason == "source_hash_mismatch" else "missing_evidence"
            return EvidenceVerdict(outcome, (source_reason or "source_invalid",), **base)
        source_path = Path(record["source_document"]["reference"])
        if not source_path.is_absolute():
            source_path = self.path.parent / source_path
        location_ok, location_reason = self._passage_matches_location(record, source_path)
        if not location_ok:
            return EvidenceVerdict("passage_hash_mismatch", (location_reason or "passage_location_invalid",), **base)

        if record["contradiction"] or record["applicability"] == "contradictory":
            return EvidenceVerdict("contradictory", ("record_marks_claim_as_contradicted",), **base)
        if record["parameter"] != getattr(claim, "parameter", None):
            return EvidenceVerdict("related_only", ("parameter_mismatch",), **base)

        value = getattr(claim, "value", None)
        if record["value"] is not None:
            value_supported = _same_number(value, record["value"])
        elif record["value_range"] is not None:
            try:
                value_supported = float(record["value_range"][0]) <= float(value) <= float(record["value_range"][1])
            except (TypeError, ValueError, OverflowError):
                value_supported = False
        else:
            value_supported = False
        if not value_supported:
            return EvidenceVerdict("value_mismatch", ("claimed_value_not_supported",), **base)

        record_tissue = normalize_tissue(record["tissue"])
        if record_tissue not in {normalize_tissue(tissue), "general"}:
            return EvidenceVerdict("tissue_mismatch", ("evidence_tissue_not_applicable",), **base)
        if expected_method:
            family = METHOD_FAMILIES.get(expected_method.lower(), frozenset({expected_method.lower()}))
            if str(record["method"]).lower() not in family:
                return EvidenceVerdict("method_mismatch", ("evidence_method_not_pipeline_method",), **base)

        required_context = preprocessing_context or {}
        evidence_context = record["preprocessing_context"]
        if not isinstance(evidence_context, dict):
            return EvidenceVerdict("malformed_evidence", ("preprocessing_context_not_object",), **base)
        if record["parameter"] == "resolution":
            required_resolution_fields = {"use_harmony", "n_pcs"}
            if required_resolution_fields - evidence_context.keys():
                return EvidenceVerdict("related_only", ("required_resolution_context_missing",), **base)
            if not isinstance(evidence_context["use_harmony"], bool) or not isinstance(evidence_context["n_pcs"], int):
                return EvidenceVerdict("malformed_evidence", ("required_resolution_context_invalid",), **base)
            if not str(record["method"]).strip() or str(record["method"]).lower() in {"unknown", "unspecified"}:
                return EvidenceVerdict("method_mismatch", ("clustering_method_not_explicit",), **base)
        mismatches = [
            key for key, expected in required_context.items()
            if key not in evidence_context or not _context_compatible(key, expected, evidence_context[key])
        ]
        if mismatches:
            return EvidenceVerdict(
                "related_only", ("preprocessing_context_mismatch",), details={"fields": mismatches}, **base
            )
        if record["review_status"] != "reviewed":
            return EvidenceVerdict("bibliography_unverified", ("evidence_not_reviewed",), **base)
        if record["applicability"] != "exact":
            return EvidenceVerdict("related_only", ("record_not_exactly_applicable",), **base)
        scope = record.get("claim_scope")
        # Backward compatibility is limited to explicitly test-only authorities.
        # Production records with missing semantics still fail closed.
        if scope is None and str(record["bibliography"].get("authority_id", "")).startswith("test-only-"):
            return EvidenceVerdict("verified_support", (), **base)
        claim_scope = getattr(claim, "claim_scope", None)
        if scope not in {"reported_use", "recommendation", "optimization"}:
            return EvidenceVerdict("related_only", ("claim_scope_missing_or_unsupported",), **base)
        if claim_scope != scope:
            return EvidenceVerdict("related_only", ("claim_scope_mismatch",), **base)
        if scope == "reported_use":
            return EvidenceVerdict("verified_reported_use", (), **base)
        if record.get("promotion_eligible") is not True:
            return EvidenceVerdict("related_only", ("promotion_eligibility_not_explicit",), **base)
        if scope == "recommendation":
            if record.get("supports_recommendation") is not True:
                return EvidenceVerdict("related_only", ("recommendation_support_not_explicit",), **base)
            return EvidenceVerdict("verified_recommendation_support", (), **base)
        if record.get("supports_optimality") is not True:
            return EvidenceVerdict("related_only", ("optimization_support_not_explicit",), **base)
        return EvidenceVerdict("verified_optimization_support", (), **base)


def expected_method_for_parameter(parameter: str) -> str | None:
    return "leiden" if parameter == "resolution" else None


def ensure_known_outcome(outcome: str) -> str:
    if outcome not in _OUTCOMES:
        raise ValueError(f"Unknown evidence outcome: {outcome}")
    return outcome
