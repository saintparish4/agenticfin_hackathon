"""Hold-queue worker logic (CLI wrapper: scripts/worker.py).

claim lease -> run/resume the investigator -> deterministic enforcement ->
finalize under the lease. A worker that lost its lease writes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from agentcircuit.contracts import PaymentRequest
from agentcircuit.shared.observability import emit
from agentcircuit.risk_payment import hold_queue, investigation
from agentcircuit.risk_payment.assessment import assess
from agentcircuit.risk_payment.detectors import DetectorConfig
from agentcircuit.risk_payment.reports import ReportValidation, InvestigationReport, decide_enforcement
from agentcircuit.risk_payment.scoring import ScoringConfig
from agentcircuit.risk_payment.workflow import Investigator

COMPONENT = "risk_worker"


@dataclass(frozen=True)
class WorkResult:
    payment_id: str
    investigation_id: str
    attempt: int
    replay: bool
    status: str
    action: Optional[str]
    lease_lost: bool = False


def held_at(uow: Any, payment_id: str) -> tuple[PaymentRequest, datetime]:
    payment = uow.get("payment_requests", payment_id)
    request = PaymentRequest.model_validate(payment["request"])
    first = payment.get("history", [{}])[0]
    at = datetime.fromisoformat(first["at"]) if first.get("at") else request.requested_at
    return request, at


def process_one(
    *,
    repository: Any,
    investigator: Investigator,
    run_id: str,
    worker_id: str,
    clock: Callable[[], datetime],
    lease_for: timedelta = timedelta(minutes=5),
    mode: str = "batch",
    detector_cfg: DetectorConfig = DetectorConfig(),
    scoring_cfg: ScoringConfig = ScoringConfig(),
) -> Optional[WorkResult]:
    lease = hold_queue.claim(repository, run_id=run_id, worker_id=worker_id, now=clock(), lease_for=lease_for)
    if lease is None:
        return None
    emit(event_type="hold.lease", run_id=run_id, component=COMPONENT, transaction_id=lease.payment_id,
         investigation_id=lease.investigation_id, agent_ids=[worker_id], decision="LEASED",
         reason_code="LEASE_EXPIRED" if lease.replay else "OK", attempt=lease.attempt,
         data={"replay": lease.replay, "expires_at": lease.expires_at})

    with repository.read(run_id) as uow:
        request, at = held_at(uow, lease.payment_id)
    context = {
        "payment_id": lease.payment_id,
        "sender_account_id": request.sender_account_id,
        "receiver_account_id": request.receiver_account_id,
        "amount_cents": request.amount_cents,
        "currency": request.currency,
    }
    state = investigator.run(
        run_id=run_id, investigation_id=lease.investigation_id, payment_id=lease.payment_id,
        context=context, mode=mode, attempt=lease.attempt, trace_id=request.trace_id or lease.payment_id,
    )

    with repository.read(run_id) as uow:
        issued = investigation.issued_evidence(uow, lease.investigation_id)
    report = InvestigationReport.model_validate(state["report"]) if state.get("report") else None
    validation = ReportValidation(report, list(state.get("validation_errors", [])))
    if state.get("status") != "COMPLETE":
        validation = ReportValidation(None, validation.errors or [state.get("stop_reason") or "incomplete"])

    def reverify() -> set[str]:
        with repository.read(run_id) as uow:
            outcome, assessment = assess(uow, request, payment_id=lease.payment_id, at=at,
                                         detector_cfg=detector_cfg, scoring_cfg=scoring_cfg)
        return {s.detector for s in outcome.signals} if assessment.complete else set()

    enforcement = decide_enforcement(validation, issued, reverify)
    try:
        resolution = investigation.finalize(
            repository, lease, now=clock(), status=state.get("status") or "INCOMPLETE",
            report=state.get("report"), validation_errors=validation.errors, enforcement=enforcement,
        )
    except hold_queue.LeaseLost:
        emit(event_type="hold.lease", run_id=run_id, component=COMPONENT, transaction_id=lease.payment_id,
             investigation_id=lease.investigation_id, agent_ids=[worker_id], decision="LEASE_LOST",
             reason_code="LEASE_EXPIRED", attempt=lease.attempt)
        return WorkResult(lease.payment_id, lease.investigation_id, lease.attempt, lease.replay,
                          state.get("status", ""), None, lease_lost=True)

    emit(event_type="enforcement.decision", run_id=run_id, component=COMPONENT,
         trace_id=request.trace_id or lease.payment_id, transaction_id=lease.payment_id,
         investigation_id=lease.investigation_id, agent_ids=list(enforcement.agent_ids),
         decision="REJECTED" if enforcement.action == "REJECT" else "MAINTAIN_HOLD",
         reason_code=enforcement.reason_code, reason=enforcement.reason, rule_id=enforcement.rule_id,
         attempt=lease.attempt,
         data={"verified_patterns": list(enforcement.verified_patterns),
               "evidence_ids": list(enforcement.evidence_ids),
               "model_recommendation": (state.get("report") or {}).get("recommendation"),
               "advisory_only": True})
    if resolution is not None:
        emit(event_type="risk.resolution", run_id=run_id, component=COMPONENT,
             trace_id=request.trace_id or lease.payment_id, transaction_id=lease.payment_id,
             investigation_id=lease.investigation_id, agent_ids=list(enforcement.agent_ids),
             decision="REJECTED", reason_code=enforcement.reason_code, reason=enforcement.reason,
             rule_id=enforcement.rule_id, sender_id=request.sender_account_id,
             receiver_id=request.receiver_account_id, amount_cents=request.amount_cents,
             attempt=lease.attempt, data={"execution": "NOT_EXECUTED"})
    return WorkResult(lease.payment_id, lease.investigation_id, lease.attempt, lease.replay,
                      state.get("status", ""), enforcement.action)
