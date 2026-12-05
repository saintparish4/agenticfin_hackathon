from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agentcircuit.contracts import Account, PaymentRequest, Role
from agentcircuit.shared.observability import capture_events
from agentcircuit.shared.repository import InMemoryRepository
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService

RUN = "run-1"


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw) -> None:
        self.now += timedelta(**kw)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def repo() -> InMemoryRepository:
    return InMemoryRepository()


@pytest.fixture
def service(repo, clock) -> RiskPaymentService:
    return RiskPaymentService(repo, clock=clock)


@pytest.fixture
def admin() -> Caller:
    return Caller("admin", RUN, frozenset({Role.ADMIN}))


@pytest.fixture
def reviewer() -> Caller:
    return Caller("rev-1", RUN, frozenset({Role.REVIEWER}))


@pytest.fixture
def events():
    with capture_events() as evs:
        yield evs


def owner(account_id: str) -> Caller:
    return Caller(f"agent-{account_id}", RUN, frozenset({Role.AGENT}), frozenset({account_id}))


def open_accounts(service, admin, ids, balance=1_000_000, **kw):
    for a in ids:
        service.open_account(
            Account(run_id=RUN, account_id=a, agent_id=f"agent-{a}", currency="USD", balance_cents=balance, **kw),
            caller=admin,
        )


_counter = [0]


def pay(service, clock, sender, receiver, amount, key=None, **kw):
    _counter[0] += 1
    req = PaymentRequest(
        run_id=RUN,
        idempotency_key=key or f"k{_counter[0]}",
        sender_account_id=sender,
        receiver_account_id=receiver,
        amount_cents=amount,
        currency=kw.pop("currency", "USD"),
        requested_at=clock(),
        **kw,
    )
    return service.process_transaction(req, caller=owner(sender))


def balances(repo, ids):
    with repo.read(RUN) as uow:
        return {a: uow.get("accounts", a)["balance_cents"] for a in ids}
