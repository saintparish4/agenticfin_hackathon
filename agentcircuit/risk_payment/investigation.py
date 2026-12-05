"""Investigation records, issued evidence and finalization of held payments.

Finalization is the only place where an investigation can change a held
payment, and it can only do one thing: reject it under AML-002. It can never
approve, release or debit. The worker's lease is checked in the same unit of
work.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from agentcircuit.contracts import (
    Decision,
    Evidence,
    ExecutionStatus,
    PaymentDecision,
    PaymentRequest,
    iso,
)
from agentcircuit.risk_payment import hold_queue
from agentcircuit.risk_payment.reports import EnforcementOutcome


def create(uow: Any, *, run_id: str, investigation_id: str, payment_id: str, now: datetime, signals: list[dict]) -> None:
    uow.put(
        "investigations",
        investigation_id,
        {
            "run_id": run_id,
            "investigation_id": investigation_id,
            "payment_id": payment_id,
            "status": "OPEN",
            "opened_at": iso(now),
            "initial_signals": signals,
            "report": None,
            "enforcement": None,
        },
    )


def persist_evidence(repository: Any, run_id: str, drafts: list[dict[str, Any]]) -> list[str]:
    """Validate and store evidence drafts. Idempotent by evidence_id."""
    validated = [Evidence.model_validate(d) for d in drafts]

    def _put(uow: Any) -> list[str]:
        for ev in validated:
            if uow.get("evidence", ev.evidence_id) is None:
                uow.put("evidence", ev.evidence_id, ev.model_dump(mode="json"))
        return [ev.evidence_id for ev in validated]

    return repository.atomic(run_id, _put) if validated else []


def issued_evidence(uow: Any, investigation_id: str) -> dict[str, Evidence]:
    rows = uow.find("evidence", investigation_id=investigation_id)
    return {r["evidence_id"]: Evidence.model_validate(r) for r in rows}


def finalize(
    repository: Any,
    lease: hold_queue.Lease,
    *,
    now: datetime,
    status: str,
    report: Optional[dict[str, Any]],
    validation_errors: list[str],
    enforcement: EnforcementOutcome,
) -> Optional[PaymentDecision]:
    """Store the report and apply enforcement. Raises LeaseLost if the
    worker's lease is gone; then nothing is written."""

    def _fin(uow: Any) -> Optional[PaymentDecision]:
        hold_queue.assert_lease(uow, lease, now)
        inv = uow.get("investigations", lease.investigation_id)
        inv.update(
            status=status,
            report=report,
            validation_errors=validation_errors,
            enforcement={
                "action": enforcement.action,
                "rule_id": enforcement.rule_id,
                "reason_code": enforcement.reason_code,
                "reason": enforcement.reason,
                "verified_patterns": list(enforcement.verified_patterns),
                "evidence_ids": list(enforcement.evidence_ids),
            },
            closed_at=iso(now),
            closed_by=lease.worker_id,
            attempt=lease.attempt,
        )
        uow.put("investigations", lease.investigation_id, inv)

        resolution: Optional[PaymentDecision] = None
        payment = uow.get("payment_requests", lease.payment_id)
        if enforcement.action == "REJECT" and payment["status"] == Decision.HELD.value:
            resolution = reject_held(
                uow,
                payment,
                now=now,
                rule_id=enforcement.rule_id,
                reason_code=enforcement.reason_code,
                reason=enforcement.reason,
                actor=f"worker:{lease.worker_id}",
            )
            request = PaymentRequest.model_validate(payment["request"])
            flag_relationship(
                uow,
                run_id=lease.run_id,
                sender=request.sender_account_id,
                receiver=request.receiver_account_id,
                reason=f"AML-002 rejection of {lease.payment_id}",
                actor=f"worker:{lease.worker_id}",
                now=now,
            )
        hold_queue.complete(uow, lease, now=now, outcome=enforcement.action)
        return resolution

    return repository.atomic(lease.run_id, _fin)


def reject_held(
    uow: Any,
    payment: dict[str, Any],
    *,
    now: datetime,
    rule_id: str,
    reason_code: str,
    reason: str,
    actor: str,
) -> PaymentDecision:
    """HELD -> REJECTED. No money moved at hold time, so none moves now."""
    held = PaymentDecision.model_validate(uow.get("decisions", payment["payment_id"]))
    resolution = PaymentDecision(
        run_id=held.run_id,
        payment_id=held.payment_id,
        idempotency_key=held.idempotency_key,
        decision=Decision.REJECTED,
        execution=ExecutionStatus.NOT_EXECUTED,
        rule_ids=(rule_id,),
        reason_codes=(reason_code,),
        reason=reason,
        risk_score=held.risk_score,
        investigation_id=held.investigation_id,
        decided_at=now,
    )
    uow.put("decisions", held.payment_id, resolution.model_dump(mode="json"))
    history = list(payment.get("history", []))
    history.append({"from": "HELD", "to": "REJECTED", "rule_id": rule_id, "actor": actor, "at": iso(now)})
    payment.update(status=Decision.REJECTED.value, history=history)
    uow.put("payment_requests", held.payment_id, payment)
    return resolution


def flag_relationship(uow: Any, *, run_id: str, sender: str, receiver: str, reason: str, actor: str, now: datetime) -> None:
    uow.put(
        "flagged_relationships",
        f"{sender}->{receiver}",
        {"run_id": run_id, "sender": sender, "receiver": receiver, "reason": reason,
         "actor": actor, "flagged_at": iso(now), "active": True},
    )
