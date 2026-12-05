"""Ledger: the only code that moves money.

Every function here takes a writable unit of work and must be called inside
``repository.atomic`` / ``repository.transaction``. If anything raises, the
whole unit (debit, credit, transfer, decision, idempotency record) rolls back.

The low-risk path makes no external calls: no model, tool, ML or network.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from agentcircuit.contracts import (
    Account,
    Decision,
    ExecutionStatus,
    PaymentDecision,
    PaymentRequest,
    Transfer,
    iso,
)
from agentcircuit.risk_payment.policy import PolicyViolation, daily_key, evaluate_policy, load_account


class LedgerError(RuntimeError):
    pass


def record_decision(uow: Any, request: PaymentRequest, decision: PaymentDecision) -> None:
    """Persist the decision and bind the idempotency key to the full request."""
    uow.put("decisions", decision.payment_id, decision.model_dump(mode="json"))
    uow.put(
        "idempotency_keys",
        request.idempotency_key,
        {
            "run_id": request.run_id,
            "idempotency_key": request.idempotency_key,
            "fingerprint": request.fingerprint(),
            "payment_id": decision.payment_id,
        },
    )


def record_violation(uow: Any, request: PaymentRequest, violation: PolicyViolation, now: datetime) -> None:
    key = f"{request.idempotency_key}:{violation.rule_id}"
    uow.put(
        "violations",
        key,
        {
            "run_id": request.run_id,
            "account_id": request.sender_account_id,
            "rule_id": violation.rule_id,
            "reason_code": violation.reason_code,
            "recorded_at": iso(now),
        },
    )


def reject(
    uow: Any,
    request: PaymentRequest,
    *,
    payment_id: str,
    violation: PolicyViolation,
    now: datetime,
    risk_score: Optional[float] = None,
) -> PaymentDecision:
    decision = PaymentDecision(
        run_id=request.run_id,
        payment_id=payment_id,
        idempotency_key=request.idempotency_key,
        decision=Decision.REJECTED,
        execution=ExecutionStatus.NOT_EXECUTED,
        rule_ids=(violation.rule_id,),
        reason_codes=(violation.reason_code,),
        reason=violation.detail,
        risk_score=risk_score,
        decided_at=now,
    )
    record_violation(uow, request, violation, now)
    record_decision(uow, request, decision)
    return decision


def settle(
    uow: Any,
    request: PaymentRequest,
    *,
    payment_id: str,
    risk_score: float,
    now: datetime,
    reason_codes: tuple[str, ...] = ("LOW_RISK",),
) -> PaymentDecision:
    """Final policy revalidation, then debit + credit + transfer + decision."""
    violation = evaluate_policy(uow, request)
    if violation is not None:
        return reject(uow, request, payment_id=payment_id, violation=violation, now=now, risk_score=risk_score)

    sender = load_account(uow, request.sender_account_id)
    receiver = load_account(uow, request.receiver_account_id)
    if sender is None or receiver is None:  # pragma: no cover - guarded by policy
        raise LedgerError("account disappeared during settlement")

    new_sender = sender.model_copy(update={"balance_cents": sender.balance_cents - request.amount_cents})
    new_receiver = receiver.model_copy(update={"balance_cents": receiver.balance_cents + request.amount_cents})
    # Re-validate so a negative balance can never be written.
    Account.model_validate(new_sender.model_dump())
    Account.model_validate(new_receiver.model_dump())
    uow.put("accounts", sender.account_id, new_sender.model_dump(mode="json"))
    uow.put("accounts", receiver.account_id, new_receiver.model_dump(mode="json"))

    dk = daily_key(sender.account_id, request.requested_at)
    spent = uow.get("daily_totals", dk) or {"run_id": request.run_id, "amount_cents": 0}
    spent["amount_cents"] = int(spent["amount_cents"]) + request.amount_cents
    uow.put("daily_totals", dk, spent)

    transfer = Transfer(
        run_id=request.run_id,
        transaction_id=payment_id,
        idempotency_key=request.idempotency_key,
        sender_id=sender.account_id,
        receiver_id=receiver.account_id,
        amount_cents=request.amount_cents,
        currency=request.currency,
        timestamp=now,
    )
    uow.put("transactions", transfer.transaction_id, transfer.model_dump(mode="json"))

    decision = PaymentDecision(
        run_id=request.run_id,
        payment_id=payment_id,
        idempotency_key=request.idempotency_key,
        decision=Decision.APPROVED,
        execution=ExecutionStatus.EXECUTED,
        rule_ids=(),
        reason_codes=reason_codes,
        reason="policy passed and risk below hold threshold",
        risk_score=risk_score,
        transfer_id=transfer.transaction_id,
        decided_at=now,
    )
    record_decision(uow, request, decision)
    return decision
