from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from agentcircuit.contracts import Decision, ExecutionStatus, PaymentDecision, PaymentRequest
from agentcircuit.shared.observability import capture_events, emit, read_events, redact, trace_for

BASE = dict(
    run_id="r1", idempotency_key="k1", sender_account_id="a", receiver_account_id="b",
    amount_cents=100, currency="USD", requested_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
)


def test_valid_request():
    assert PaymentRequest(**BASE).amount_cents == 100


@pytest.mark.parametrize("override", [
    {"amount_cents": 1.5},
    {"amount_cents": "100"},
    {"amount_cents": True},
    {"amount_cents": 0},
    {"requested_at": datetime(2026, 1, 1)},
    {"currency": "usd"},
    {"receiver_account_id": "a"},
    {"extra_field": 1},
    {"is_malicious": True},
    {"ground_truth": "bad"},
])
def test_rejects_bad_requests(override):
    with pytest.raises(ValidationError):
        PaymentRequest(**{**BASE, **override})


def test_timestamps_normalised_to_utc():
    from datetime import timedelta
    tz = timezone(timedelta(hours=3))
    req = PaymentRequest(**{**BASE, "requested_at": datetime(2026, 1, 1, 3, tzinfo=tz)})
    assert req.requested_at.utcoffset().total_seconds() == 0
    assert req.requested_at.hour == 0


def test_fingerprint_binds_whole_request_but_not_trace():
    a = PaymentRequest(**BASE)
    assert a.fingerprint() == PaymentRequest(**{**BASE, "trace_id": "t-9"}).fingerprint()
    assert a.fingerprint() != PaymentRequest(**{**BASE, "amount_cents": 101}).fingerprint()


def test_decision_consistency():
    with pytest.raises(ValidationError):
        PaymentDecision(run_id="r", payment_id="p", idempotency_key="k", decision=Decision.HELD,
                        execution=ExecutionStatus.NOT_EXECUTED, reason="x",
                        decided_at=datetime.now(timezone.utc))  # missing investigation_id
    with pytest.raises(ValidationError):
        PaymentDecision(run_id="r", payment_id="p", idempotency_key="k", decision=Decision.REJECTED,
                        execution=ExecutionStatus.EXECUTED, reason="x", decided_at=datetime.now(timezone.utc))


def test_redaction():
    out = redact({"api_key": "x", "headers": {"Authorization": "Bearer abc"}, "note": "use sk-ABCDEFGHIJKL",
                  "prompt": "secret prompt", "messages": [1], "reasoning": "..."})
    assert out["api_key"] == "[REDACTED]"
    assert out["headers"]["Authorization"] == "[REDACTED]"
    assert "sk-" not in out["note"]
    assert out["prompt"] == out["messages"] == out["reasoning"] == "[OMITTED]"


def test_emit_validates_literals():
    with pytest.raises(ValidationError):
        emit(event_type="risk.decisoin", run_id="r", component="c", decision="APPROVED", reason_code="OK")
    with pytest.raises(ValidationError):
        emit(event_type="risk.decision", run_id="r", component="c", decision="APPROVE", reason_code="OK")


def test_log_file_and_reader(tmp_path, monkeypatch):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("AGENTCIRCUIT_EVENT_LOG", str(log))
    monkeypatch.setenv("AGENTCIRCUIT_SEED", "42")
    with capture_events() as evs:
        emit(event_type="risk.decision", run_id="r", component="c", decision="APPROVED",
             reason_code="OK", transaction_id="t1", amount_cents=5)
        emit(event_type="risk.decision", run_id="r", component="c", decision="HELD",
             reason_code="RISK_HOLD", transaction_id="t2")
    assert evs[0]["terminal"] is True and evs[1]["terminal"] is False
    assert evs[0]["seed"] == 42 and evs[1]["seq"] > evs[0]["seq"]
    with log.open("a") as fh:
        fh.write('{"partial": ')  # writer mid-write
    rows = list(read_events(log))
    assert len(rows) == 2
    assert [e["transaction_id"] for e in trace_for(rows, transaction_id="t1")] == ["t1"]
