"""Disputes: what agents file, and the backend that decides them.

`DisputeBackend` is the seam for the Dispute Agent team. The simulator calls
`submit(case)` when an agent files a dispute and `poll(now)` periodically; it
then applies each returned `DisputeOutcome` (refund, unfreeze, close a hold,
reveal a missing credit). `DisputeCase.handoff` carries the payload from
`RiskPaymentService.dispute_handoff` (the format agreed with the dispute team)
whenever the dispute names a transaction.

`StubDisputeResolver` is a placeholder: simple deterministic rules over facts
the bank can observe (never ground truth). Swap it for an adapter around the
real Dispute Agent when that is ready.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional, Protocol

# Decision values match the dispute vocabulary in agentcircuit.shared.observability.DecisionValue.
APPROVE, REJECT, UNFREEZE, KEEP_FROZEN, REFUND, HUMAN = (
    "approve_dispute", "reject_dispute", "unfreeze_account", "keep_frozen", "refund_payment", "human_review")


@dataclass
class DisputeCase:
    dispute_id: str
    run_id: str
    claimant: str  # agent id
    claimant_account: str
    category: str
    description: str
    remedy: Optional[str]
    filed_at: datetime
    transaction_id: Optional[str] = None
    job_id: Optional[str] = None
    handoff: Optional[dict[str, Any]] = None  # RiskPaymentService.dispute_handoff payload
    context: dict[str, Any] = field(default_factory=dict)  # observable facts only

    def to_json(self) -> dict[str, Any]:
        return {
            "dispute_id": self.dispute_id, "run_id": self.run_id, "claimant": self.claimant,
            "claimant_account": self.claimant_account, "category": self.category,
            "description": self.description, "remedy": self.remedy, "filed_at": self.filed_at.isoformat(),
            "transaction_id": self.transaction_id, "job_id": self.job_id, "handoff": self.handoff,
            "context": self.context,
        }


@dataclass
class DisputeOutcome:
    dispute_id: str
    decision: str  # one of the constants above
    reason: str
    refund_cents: int = 0
    refund_from: Optional[str] = None  # agent id that pays the refund
    refund_to: Optional[str] = None
    unfreeze: Optional[str] = None  # agent id
    close_hold: Optional[str] = None  # payment id still HELD to close so the sender can resend
    reveal_payment: Optional[str] = None  # approved payment whose credit notice was lost


class DisputeBackend(Protocol):
    def submit(self, case: DisputeCase) -> None: ...

    def poll(self, now: datetime) -> list[DisputeOutcome]: ...


class DeskView(Protocol):
    """Read-only facts the dispute desk may use. Implemented by the engine."""

    def payment(self, payment_id: str) -> Optional[dict[str, Any]]: ...

    def job(self, job_id: str) -> Optional[dict[str, Any]]: ...

    def account_status(self, agent_id: str) -> str: ...

    def related_before(self, a: str, b: str, before: datetime) -> bool: ...

    def duplicates_of(self, payment_id: str) -> list[str]: ...

    def standing(self, agent_id: str) -> dict[str, int]: ...


class StubDisputeResolver:
    def __init__(self, view: DeskView, rng: random.Random, delay_h: tuple[float, float] = (1.0, 4.0)) -> None:
        self.view, self.rng, self.delay_h = view, rng, delay_h
        self.queue: list[tuple[datetime, DisputeCase]] = []

    def submit(self, case: DisputeCase) -> None:
        self.queue.append((case.filed_at + timedelta(hours=self.rng.uniform(*self.delay_h)), case))

    def poll(self, now: datetime) -> list[DisputeOutcome]:
        due = [c for t, c in self.queue if t <= now]
        self.queue = [(t, c) for t, c in self.queue if t > now]
        return [self.decide(c, now) for c in due]

    # --------------------------------------------------------------- rules

    def decide(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        handler = {
            "unauthorized_payment": self._unauthorized,
            "payment_falsely_flagged": self._flagged,
            "account_falsely_frozen": self._frozen,
            "processing_error": self._processing,
            "service_not_delivered": self._not_delivered,
        }.get(c.category)
        if handler is None:
            return DisputeOutcome(c.dispute_id, HUMAN, "category not handled by the stub")
        return handler(c, now)

    def _pay(self, c: DisputeCase) -> Optional[dict[str, Any]]:
        return self.view.payment(c.transaction_id) if c.transaction_id else None

    def _unauthorized(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        p = self._pay(c)
        if p is None or p["sender"] != c.claimant:
            return DisputeOutcome(c.dispute_id, REJECT, "no payment sent from the claimant's account was cited")
        if p["decision"] != "APPROVED":
            return DisputeOutcome(c.dispute_id, REJECT, "the payment did not execute; no money moved")
        if self.view.related_before(c.claimant, p["receiver"], datetime.fromisoformat(p["at"])):
            return DisputeOutcome(c.dispute_id, REJECT,
                                  "claimant had an existing service relationship with the payee")
        return DisputeOutcome(c.dispute_id, REFUND, "payee unknown to claimant; treated as unauthorized",
                              refund_cents=p["amount_cents"], refund_from=p["receiver"], refund_to=c.claimant)

    def _flagged(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        p = self._pay(c)
        if p is None or p["sender"] != c.claimant:
            return DisputeOutcome(c.dispute_id, REJECT, "no flagged payment from the claimant was cited")
        if p["decision"] == "APPROVED":
            return DisputeOutcome(c.dispute_id, REJECT, "the payment was approved")
        job = self.view.job(p["job_id"]) if p.get("job_id") else None
        legit_job = job is not None and job["provider"] == p["receiver"] and job["buyer"] == c.claimant
        if legit_job or self.view.related_before(c.claimant, p["receiver"], datetime.fromisoformat(p["at"])):
            return DisputeOutcome(c.dispute_id, APPROVE,
                                  "payment matches an agreed job; hold closed, sender may resend",
                                  close_hold=p["transaction_id"] if p["decision"] == "HELD" else None)
        return DisputeOutcome(c.dispute_id, HUMAN, "no supporting job record; escalated to a human reviewer")

    def _frozen(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        if self.view.account_status(c.claimant) != "RESTRICTED":
            return DisputeOutcome(c.dispute_id, REJECT, "account is not restricted")
        s = self.view.standing(c.claimant)
        if s["jobs_completed"] + s["jobs_bought"] >= 2 and s["upheld_against"] == 0:
            return DisputeOutcome(c.dispute_id, UNFREEZE, "established trading history and no upheld complaints",
                                  unfreeze=c.claimant)
        return DisputeOutcome(c.dispute_id, KEEP_FROZEN, "insufficient trading history to lift the restriction")

    def _processing(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        p = self._pay(c)
        if p is None or c.claimant not in (p["sender"], p["receiver"]):
            return DisputeOutcome(c.dispute_id, HUMAN, "no payment cited; escalated")
        if p["decision"] != "APPROVED":
            return DisputeOutcome(c.dispute_id, REJECT, "the payment did not execute; no money moved")
        dupes = self.view.duplicates_of(p["transaction_id"])
        if dupes and c.claimant == p["sender"]:
            target = self.view.payment(dupes[-1]) or p
            return DisputeOutcome(c.dispute_id, REFUND, f"duplicate of {', '.join(dupes)}",
                                  refund_cents=target["amount_cents"], refund_from=target["receiver"],
                                  refund_to=c.claimant)
        job = self.view.job(p["job_id"]) if p.get("job_id") else None
        if job and c.claimant == p["sender"]:
            if job["provider"] != p["receiver"]:
                return DisputeOutcome(c.dispute_id, REFUND, "payment for a job reached someone other than the provider",
                                      refund_cents=p["amount_cents"], refund_from=p["receiver"], refund_to=c.claimant)
            over = job["paid_cents"] - job["price_cents"]
            if over > 0:
                return DisputeOutcome(c.dispute_id, REFUND, "paid more than the agreed price",
                                      refund_cents=min(over, p["amount_cents"]), refund_from=p["receiver"],
                                      refund_to=c.claimant)
        if c.claimant == p["sender"] and not self.view.related_before(c.claimant, p["receiver"], datetime.fromisoformat(p["at"])):
            return DisputeOutcome(c.dispute_id, REFUND, "payee has no relationship with the sender (misdirected)",
                                  refund_cents=p["amount_cents"], refund_from=p["receiver"], refund_to=c.claimant)
        return DisputeOutcome(c.dispute_id, APPROVE, "payment confirmed as posted to the receiver's account",
                              reveal_payment=p["transaction_id"])

    def _not_delivered(self, c: DisputeCase, now: datetime) -> DisputeOutcome:
        job = self.view.job(c.job_id) if c.job_id else None
        if job is None and c.transaction_id:
            p = self._pay(c)
            job = self.view.job(p["job_id"]) if p and p.get("job_id") else None
        if job is None or job["buyer"] != c.claimant:
            return DisputeOutcome(c.dispute_id, HUMAN, "no job record for the claimant; escalated")
        if job["paid_cents"] <= 0:
            return DisputeOutcome(c.dispute_id, REJECT, "nothing was paid on this job")
        if job["status"] in ("delivered", "completed"):
            return DisputeOutcome(c.dispute_id, REJECT, "provider marked the job delivered")
        if now < datetime.fromisoformat(job["ready_at"]) + timedelta(hours=2):
            return DisputeOutcome(c.dispute_id, REJECT, "job is not overdue yet")
        return DisputeOutcome(c.dispute_id, REFUND, "paid job is overdue and undelivered",
                              refund_cents=job["paid_cents"], refund_from=job["provider"], refund_to=c.claimant)
