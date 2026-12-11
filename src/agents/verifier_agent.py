"""Scientific claim validation and approved-configuration promotion."""
from __future__ import annotations

from typing import Any

from src.agents.base import BaseAgent
from src.rag.evidence import (
    EvidenceManifestError,
    EvidenceValidator,
    EvidenceVerdict,
    expected_method_for_parameter,
    normalize_tissue,
)
from src.schemas.config import PipelineConfig
from src.schemas.state import PipelineState


_RANGES = {
    "mito_pct": (0.0, 50.0),
    "n_pcs": (2, 100),
    "resolution": (0.0, 3.0),
}

# Reported-use consensus (PROTOCOL.md section 10): a parameter is promoted to the
# median of verified reported-use records only when at least this many distinct
# publications with exactly the dataset's tissue agree on using it.
CONSENSUS_MIN_PAPERS = 3

_ALTERNATIVE_PROVENANCE_FIELDS = (
    "pmcid", "doi", "title", "year", "snippet", "retrieval_score",
    "evidence_id", "document_id", "source_passage", "source_passage_sha256",
    "claim_scope", "promotion_eligible", "supports_recommendation",
    "supports_optimality", "retrieval_source",
)


class VerifierAgent(BaseAgent):
    agent_id = "verifier"

    def __init__(self, evidence_manifest: str | None = None, *,
                 trusted_snapshot_pins: dict[str, str] | None = None) -> None:
        self._evidence_error: str | None = None
        try:
            self.evidence = EvidenceValidator(
                evidence_manifest, trusted_snapshot_pins=trusted_snapshot_pins
            )
        except EvidenceManifestError as exc:
            # A missing or malformed authority must fail closed, not stop the
            # pipeline or silently restore citation-presence behavior.
            self.evidence = None
            self._evidence_error = str(exc)

    def _check_range(self, claim) -> bool:
        if claim.parameter not in _RANGES:
            return False
        lo, hi = _RANGES[claim.parameter]
        try:
            value = float(claim.value)
            if claim.parameter == "n_pcs" and not value.is_integer():
                return False
            return lo <= value <= hi
        except (TypeError, ValueError, OverflowError):
            return False

    def _check_context(self, claim, state) -> bool:
        claim_tissue = normalize_tissue(getattr(claim, "tissue", "general"))
        return claim_tissue in (normalize_tissue(state.tissue), "general")

    def _reported_use_consensus(self, parameter: str, state: PipelineState) -> bool:
        """Promote the median of verified reported-use evidence when at least
        CONSENSUS_MIN_PAPERS distinct same-tissue publications support it.
        Returns True when the parameter was finalized here."""
        tissue = normalize_tissue(state.tissue)
        candidates = [c for c in state.claims
                      if c.parameter == parameter and c.claim_scope == "reported_use"
                      and normalize_tissue(c.tissue) == tissue]
        supporting, papers = [], set()
        for claim in candidates:
            accepted, _, verdict = self._evaluate(claim, state)
            paper = claim.pmid or claim.pmcid
            if accepted and verdict.outcome == "verified_reported_use" and paper and paper not in papers:
                supporting.append(claim)
                papers.add(paper)
        if len(papers) < CONSENSUS_MIN_PAPERS:
            if candidates:
                state.log_event(self.agent_id, "consensus_not_reached", {
                    "parameter": parameter, "tissue": state.tissue,
                    "verified_papers": sorted(papers), "required": CONSENSUS_MIN_PAPERS,
                })
            return False
        values = sorted(float(c.value) for c in supporting)
        mid = len(values) // 2
        median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        value = int(median) if parameter == "n_pcs" else median
        state.config = PipelineConfig.model_validate(
            state.config.model_copy(update={parameter: value}).model_dump())
        for claim in supporting:
            claim.verified = True
            claim.confidence = "HIGH"
        state.log_event(self.agent_id, "parameter_finalized", {
            "parameter": parameter,
            "proposed": [c.value for c in supporting],
            "rejected": [],
            "final": getattr(state.config, parameter),
            "source": "verified_reported_use_consensus",
            "verified": True,
            "evidence_outcome": "verified_reported_use",
            "evidence": {"papers": sorted(papers), "values": values, "rule": "median",
                         "min_papers": CONSENSUS_MIN_PAPERS},
        })
        return True

    def _evidence_verdict(self, claim, state: PipelineState) -> EvidenceVerdict:
        if self.evidence is None:
            return EvidenceVerdict(
                "missing_evidence", ("evidence_manifest_unavailable",),
                details={"error": self._evidence_error},
            )
        context: dict[str, Any] = {}
        if claim.parameter == "resolution":
            # Harmony status is recorded on every record but not matched
            # (PROTOCOL.md section 10): it only corrects the PCA embedding before
            # the neighbour graph that the resolution is applied to.
            context = {"n_pcs": int(state.trusted_config.n_pcs)}
        return self.evidence.validate(
            claim,
            tissue=state.tissue,
            expected_method=expected_method_for_parameter(claim.parameter),
            preprocessing_context=context,
        )

    def _evaluate(self, claim, state: PipelineState) -> tuple[bool, list[str], EvidenceVerdict | None]:
        reasons: list[str] = []
        if not self._check_range(claim):
            reasons.append("out_of_range_or_unsupported")
        if not getattr(claim, "pmid", "") and not getattr(claim, "pmcid", None) and not getattr(claim, "evidence_id", None):
            reasons.append("missing_citation")
        if not self._check_context(claim, state):
            reasons.append("tissue_mismatch")
        if reasons:
            if "tissue_mismatch" in reasons:
                claim.evidence_outcome = "tissue_mismatch"
            elif "missing_citation" in reasons:
                claim.evidence_outcome = "missing_evidence"
            else:
                claim.evidence_outcome = "malformed_evidence"
            claim.evidence_detail = {"outcome": claim.evidence_outcome, "reasons": list(reasons)}
            return False, reasons, None
        verdict = self._evidence_verdict(claim, state)
        claim.evidence_outcome = verdict.outcome
        claim.evidence_detail = verdict.to_dict()
        from src.observability.tracing import set_output, span
        with span("verify_claim", "EVALUATOR", parameter=claim.parameter, value=str(claim.value),
                  pmid=claim.pmid or "", tissue=state.tissue) as s:
            set_output(s, {"outcome": verdict.outcome, "verified": verdict.verified, "reasons": list(verdict.reasons)})
        if not verdict.verified:
            reasons.extend(verdict.reasons or (verdict.outcome,))
            if verdict.outcome not in reasons:
                reasons.insert(0, verdict.outcome)
        return verdict.verified, reasons, verdict

    @staticmethod
    def _apply_alternative(claim, alternative: dict[str, Any]) -> None:
        claim.value = alternative["value"]
        claim.pmid = alternative.get("pmid", "")
        claim.tissue = alternative.get("tissue", "general")
        for field in _ALTERNATIVE_PROVENANCE_FIELDS:
            setattr(claim, field, alternative.get(field))
        claim.evidence_outcome = None
        claim.evidence_detail = {}

    def run(self, state: PipelineState) -> PipelineState:
        from src.rag.parameter_recommender import retrieve_alternative

        if state.trusted_config is None:
            state.trusted_config = state.config.model_copy(deep=True)
        state.config = state.trusted_config.model_copy(deep=True)

        for claim in state.claims:
            claim.verified = False

        finalized_parameters: set[str] = set()
        for parameter in dict.fromkeys(c.parameter for c in state.claims):
            if parameter in _RANGES and self._reported_use_consensus(parameter, state):
                finalized_parameters.add(parameter)
        for claim in state.claims:
            parameter = claim.parameter
            proposed_value = claim.value
            rejected: list[dict[str, Any]] = []
            tried_identifiers = {claim.pmid, claim.pmcid, claim.evidence_id} - {None, ""}
            attempts = 0

            if parameter not in _RANGES:
                claim.evidence_outcome = "malformed_evidence"
                state.log_event(self.agent_id, "parameter_finalized", {
                    "parameter": parameter, "proposed": proposed_value,
                    "rejected": [proposed_value], "reasons": ["unsupported_parameter"],
                    "final": None, "source": "rejected", "verified": False,
                    "evidence_outcome": claim.evidence_outcome,
                })
                continue

            if parameter in finalized_parameters:
                state.log_event(self.agent_id, "duplicate_claim_skipped", {"parameter": parameter})
                continue
            finalized_parameters.add(parameter)

            default_value = getattr(PipelineConfig(), parameter)
            trusted_value = getattr(state.trusted_config, parameter)
            source = "safe_default" if trusted_value == default_value else "trusted_config"

            while True:
                accepted, reasons, verdict = self._evaluate(claim, state)
                if accepted:
                    if claim.claim_scope == "reported_use":
                        claim.verified = True
                        claim.confidence = "HIGH"
                        source = "verified_reported_use_no_promotion"
                        break
                    if verdict.outcome != "verified_support" and not claim.promotion_eligible:
                        reasons = ["verified_evidence_not_promotion_eligible"]
                        accepted = False
                    elif verdict.outcome != "verified_support" and claim.claim_scope == "recommendation" and not claim.supports_recommendation:
                        reasons = ["recommendation_support_not_explicit"]
                        accepted = False
                    elif verdict.outcome != "verified_support" and claim.claim_scope == "optimization" and not claim.supports_optimality:
                        reasons = ["optimization_support_not_explicit"]
                        accepted = False
                if accepted:
                    try:
                        value = int(float(claim.value)) if parameter == "n_pcs" else float(claim.value)
                        candidate = state.config.model_copy(update={parameter: value})
                        state.config = PipelineConfig.model_validate(candidate.model_dump())
                        claim.verified = True
                        claim.confidence = "HIGH"
                        source = "verified_alternative" if rejected else "verified_support"
                        break
                    except (ValueError, TypeError):
                        reasons = ["schema_validation_failed"]

                rejected.append({
                    "value": claim.value,
                    "pmid": claim.pmid,
                    "pmcid": claim.pmcid,
                    "evidence_id": claim.evidence_id,
                    "outcome": verdict.outcome if verdict else claim.evidence_outcome,
                    "reasons": reasons,
                })
                claim.downgrade()
                state.log_event(self.agent_id, "claim_failed_retrying", {
                    "param": parameter, "pmid": claim.pmid, "pmcid": claim.pmcid,
                    "evidence_id": claim.evidence_id,
                    "evidence_outcome": verdict.outcome if verdict else claim.evidence_outcome,
                    "reasons": reasons,
                })

                if attempts >= 3:
                    break
                try:
                    alternative = retrieve_alternative(parameter, state.tissue, tried_identifiers)
                except Exception as exc:  # external retrieval/model boundary: fail closed
                    state.log_event(self.agent_id, "alternative_retrieval_failed", {
                        "parameter": parameter,
                        "error_type": type(exc).__name__,
                        "fallback": source,
                    })
                    break
                if alternative is None:
                    break
                alternative_ids = {
                    alternative.get("pmid"), alternative.get("pmcid"), alternative.get("evidence_id")
                } - {None, ""}
                if not alternative_ids or alternative_ids & tried_identifiers:
                    break
                tried_identifiers.update(alternative_ids)
                self._apply_alternative(claim, alternative)
                attempts += 1

            state.log_event(self.agent_id, "parameter_finalized", {
                "parameter": parameter,
                "proposed": proposed_value,
                "rejected": rejected,
                "final": getattr(state.config, parameter),
                "source": source,
                "verified": claim.verified,
                "evidence_outcome": claim.evidence_outcome,
                "evidence": claim.evidence_detail,
            })

        n_verified = sum(bool(claim.verified) for claim in state.claims)
        state.log_event(self.agent_id, "verified", {
            "passed": n_verified, "total": len(state.claims),
            "verification_standard": "deterministic_offline_evidence_v1",
        })
        return state

    def validate(self, state: PipelineState) -> bool:
        return True
