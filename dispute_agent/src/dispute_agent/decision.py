from __future__ import annotations

from typing import Mapping

from dispute_agent.contracts import (
    Action,
    ConfidenceBreakdown,
    Decision,
    DisputeAnalysis,
    DisputeDecision,
    DisputeRequest,
    DisputeType,
    ToolResult,
)

AUTO_THRESHOLD = 0.85


def _reject(request, kind, confidence, reason, analysis) -> DisputeDecision:
    return DisputeDecision(
        dispute_id=request.dispute_id,
        dispute_type=kind,
        decision=Decision.REJECT,
        actions=(Action.REJECT_DISPUTE,),
        confidence=confidence,
        reason=reason,
        evidence_ids=analysis.evidence_ids if analysis else (),
        policy_ids=analysis.policy_ids if analysis else (),
    )


def decide(
    request: DisputeRequest,
    kind: DisputeType,
    results: Mapping[str, ToolResult],
    analysis: DisputeAnalysis | None,
    confidence: ConfidenceBreakdown,
    *,
    validation_errors: tuple[str, ...] = (),
    citations_valid: bool = True,
) -> DisputeDecision:
    if validation_errors:
        return DisputeDecision(
            dispute_id=request.dispute_id,
            dispute_type=kind,
            decision=Decision.REJECT,
            actions=(Action.REJECT_DISPUTE,),
            confidence=confidence,
            reason="; ".join(validation_errors),
        )
    if analysis is None or not citations_valid:
        return _reject(request, kind, confidence, "LLM report is missing or has invalid citations", analysis)
    if confidence.total < AUTO_THRESHOLD:
        return _reject(request, kind, confidence, "evidence is not complete enough for approval", analysis)

    evidence_ids, policy_ids = analysis.evidence_ids, analysis.policy_ids
    decision: Decision
    actions: tuple[Action, ...]
    reason: str

    if kind is DisputeType.UNAUTHORIZED_PAYMENT:
        ledger = results["verify_ledger"].data
        if ledger["authorization"] == "UNAUTHORIZED" and ledger["identity_verified"]:
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT, Action.KEEP_FROZEN_PENDING_RECOVERY)
            reason = "internal authorization evidence confirms an unauthorized payment"
        elif ledger["authorization"] == "AUTHORIZED":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "internal authorization evidence confirms the payment was authorized"
        else:
            return _reject(request, kind, confidence, "authorization evidence is unknown or conflicting", analysis)

    elif kind is DisputeType.FALSELY_FLAGGED_PAYMENT:
        risk = results["get_risk_evidence"].data
        payment = results["get_payment"].data
        if risk["assessment_status"] == "INVALID" and payment["status"] in ("HELD", "REJECTED"):
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.CANCEL_HELD_PAYMENT, Action.ALLOW_RESUBMISSION)
            reason = "the original risk evidence is invalid; cancel the old attempt and allow resubmission"
        elif risk["assessment_status"] == "VALID":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "the original risk evidence remains valid"
        else:
            return _reject(request, kind, confidence, "risk analysis is incomplete", analysis)

    elif kind is DisputeType.FALSELY_FROZEN_ACCOUNT:
        account = results["get_account_status"].data
        if account["status"] != "RESTRICTED":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "the account is not currently restricted"
        elif account["restriction_evidence_status"] == "INVALID":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.UNFREEZE_ACCOUNT)
            reason = "evidence for the current account restriction is invalid or stale"
        elif account["restriction_evidence_status"] == "VALID":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE, Action.KEEP_ACCOUNT_RESTRICTED)
            reason = "evidence for the current account restriction remains valid"
        else:
            return _reject(request, kind, confidence, "restriction evidence is missing or conflicting", analysis)

    elif kind is DisputeType.PROCESSING_ERROR:
        ledger = results["verify_ledger"].data
        if ledger["status"] == "CONFIRMED_ERROR":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.CORRECT_LEDGER, Action.REFUND_PAYMENT)
            reason = "ledger reconciliation confirmed: " + (", ".join(ledger["issues"]) or "processing error")
        elif ledger["status"] == "MATCH":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "ledger reconciliation found no processing error"
        else:
            return _reject(request, kind, confidence, "ledger reconciliation is incomplete", analysis)

    else:
        delivery = results["verify_service_delivery"].data
        status = delivery["status"]
        verified = delivery["evidence_verified"]
        if status == "NOT_DELIVERED" and verified:
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT)
            reason = "independently verified evidence confirms the service was not delivered"
        elif status == "DELIVERED" and verified:
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "independently verified evidence confirms the service was delivered"
        else:
            return _reject(
                request,
                kind,
                confidence,
                "service-delivery evidence is missing, unverified, or conflicting",
                analysis,
            )

    # The LLM is advisory. A disagreement with deterministic rules is escalated.
    if analysis.recommendation is not decision:
        return _reject(request, kind, confidence, "LLM recommendation conflicts with deterministic evidence", analysis)
    return DisputeDecision(
        dispute_id=request.dispute_id,
        dispute_type=kind,
        decision=decision,
        actions=actions,
        confidence=confidence,
        reason=reason,
        evidence_ids=evidence_ids,
        policy_ids=policy_ids,
    )
