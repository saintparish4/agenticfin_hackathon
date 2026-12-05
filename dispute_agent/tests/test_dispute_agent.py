from __future__ import annotations

import pytest

from dispute_agent.contracts import Decision, DisputeType
from dispute_agent.policy import PolicyError, SimulatedCogneePolicyRetriever, production_policy_retriever
from dispute_agent.model import LLMError, production_llm_provider
from dispute_agent.ragas_export import build_ragas_records
from dispute_agent.simulator import build_case, load_scenarios, run_scenario
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.tools import ToolContext, ToolError, ToolRegistry
from dispute_agent.workflow import DisputeAgent
from dispute_agent.contracts import AccountSnapshot, LedgerSnapshot, RiskSnapshot
from dispute_agent.handoff import request_from_handoff, snapshot_from_handoff

SCENARIOS = load_scenarios()


@pytest.mark.parametrize("raw", SCENARIOS, ids=[row["id"] for row in SCENARIOS])
def test_simulated_dispute_scenario(raw):
    result = run_scenario(raw)
    assert result.actual is Decision(raw["expected"])
    assert result.decision.policy_ids or result.actual is Decision.REJECT


def test_catalog_has_broad_coverage():
    assert len(SCENARIOS) >= 40
    counts = {kind: 0 for kind in DisputeType}
    decisions = set()
    for row in SCENARIOS:
        counts[DisputeType(row["dispute_type"])] += 1
        decisions.add(Decision(row["expected"]))
    assert all(count >= 9 for count in counts.values())
    assert decisions == {Decision.APPROVE, Decision.REJECT, Decision.HUMAN_REVIEW}


def test_llm_calls_all_read_only_tools_and_cognee():
    request, snapshot = build_case(SCENARIOS[0])
    agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
    decision = agent.run(request)
    assert set(agent.llm.requested_tools) == {
        "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
        "get_uploaded_evidence", "search_policy"
    }
    assert decision.policy_ids
    assert agent.cognee.name == "cognee-simulator"


def test_workflow_is_read_only():
    request, snapshot = build_case(SCENARIOS[0])
    store = ReadOnlyCaseStore(snapshot)
    before = store.export()
    DisputeAgent.simulated(store).run(request)
    assert store.export() == before


def test_tools_cannot_cross_payment_scope():
    request, snapshot = build_case(SCENARIOS[0])
    ctx = ToolContext(request, ReadOnlyCaseStore(snapshot), SimulatedCogneePolicyRetriever())
    with pytest.raises(ToolError):
        ToolRegistry().call(ctx, "get_payment", {"payment_id": "another-payment"})


def test_cognee_returns_case_policy_and_human_review_policy():
    hits = SimulatedCogneePolicyRetriever().search(
        DisputeType.PROCESSING_ERROR, "I was debited twice"
    )
    assert {hit.policy_id for hit in hits} == {"DSP-004", "DSP-005"}


def test_production_requires_cognee_url(monkeypatch):
    monkeypatch.delenv("COGNEE_API_URL", raising=False)
    with pytest.raises(PolicyError):
        production_policy_retriever()


def test_production_requires_llm_model(monkeypatch):
    monkeypatch.setenv("DISPUTE_LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("DISPUTE_LLM_MODEL", raising=False)
    with pytest.raises(LLMError):
        production_llm_provider()


def test_ragas_export_contains_every_scenario():
    rows = build_ragas_records()
    assert len(rows) == len(SCENARIOS)
    assert all(row["retrieved_contexts"] and row["reference"] for row in rows)


def test_existing_gateway_handoff_is_accepted():
    payload = {
        "trace_id": "trace-1",
        "parent_span_id": None,
        "transaction_id": "pay-1",
        "complainant_id": "agent-a",
        "complaint": "This legitimate payment was falsely held",
        "risk_report": {
            "decision": "HELD", "rule_ids": ["AML-001"], "reason_codes": ["CYCLE_DETECTED"],
            "risk_score": 0.9, "investigation": None,
        },
        "transaction": {
            "transaction_id": "pay-1", "sender_id": "acct-a", "receiver_id": "acct-b",
            "amount": 10000, "amount_cents": 10000, "currency": "USD",
            "requested_at": "2026-01-01T00:00:00+00:00",
        },
        "uploaded_evidence": [],
    }
    request = request_from_handoff(
        payload, run_id="run-1", dispute_id="dsp-1",
        claimed_type=DisputeType.FALSELY_FLAGGED_PAYMENT,
    )
    snapshot = snapshot_from_handoff(
        payload,
        run_id="run-1",
        sender_account=AccountSnapshot(account_id="acct-a", owner_id="agent-a", status="ACTIVE"),
        ledger=LedgerSnapshot(status="MATCH", identity_verified=True),
        risk=RiskSnapshot(assessment_status="INVALID", risk_score=0.9),
        authorized_complainants=("agent-a", "agent-b"),
    )
    decision = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot)).run(request)
    assert decision.decision is Decision.APPROVE
