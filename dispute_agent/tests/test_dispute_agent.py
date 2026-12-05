from __future__ import annotations

import pytest

from dispute_agent.contracts import Decision, DisputeType
from dispute_agent.policy import (
    APPROVED_EMBEDDING_DIMENSIONS,
    APPROVED_EMBEDDING_MODEL,
    EmbeddingSettings,
    LocalCogneeClient,
    PolicyError,
    SimulatedCogneePolicyRetriever,
    production_policy_retriever,
)
from dispute_agent.model import (
    LLMError,
    LiteLLMProvider,
    SimulatedLLMProvider,
    production_llm_provider,
)
from dispute_agent.ragas_export import build_ragas_records
from dispute_agent.evaluation import evaluate_scenarios
from dispute_agent.observability import JsonlTraceSink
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
    assert len(SCENARIOS) >= 100
    counts = {kind: 0 for kind in DisputeType}
    decisions = set()
    for row in SCENARIOS:
        counts[DisputeType(row["dispute_type"])] += 1
        decisions.add(Decision(row["expected"]))
    assert all(count >= 25 for count in counts.values())
    assert decisions == {Decision.APPROVE, Decision.REJECT}


def test_llm_calls_all_read_only_tools_and_cognee():
    request, snapshot = build_case(SCENARIOS[0])
    agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
    decision = agent.run(request)
    assert set(agent.llm.requested_tools) == {
        "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
        "verify_service_delivery", "get_uploaded_evidence", "search_policy"
    }
    assert decision.policy_ids
    assert agent.cognee.name == "cognee-simulator"


def test_workflow_is_read_only():
    request, snapshot = build_case(SCENARIOS[0])
    store = ReadOnlyCaseStore(snapshot)
    before = store.export()
    DisputeAgent.simulated(store).run(request)
    assert store.export() == before


def test_observability_trace_is_complete_and_secret_free(tmp_path):
    request, snapshot = build_case(SCENARIOS[0])
    path = tmp_path / "traces.jsonl"
    agent = DisputeAgent(
        store=ReadOnlyCaseStore(snapshot),
        llm=SimulatedLLMProvider(),
        cognee=SimulatedCogneePolicyRetriever(),
        trace_sink=JsonlTraceSink(path),
    )
    agent.run(request)
    trace = agent.last_trace
    assert trace is not None
    assert set(trace.tool_calls) == {
        "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
        "verify_service_delivery", "get_uploaded_evidence", "search_policy",
    }
    assert trace.citations_valid and trace.policy_ids and trace.evidence_ids
    saved = path.read_text(encoding="utf-8")
    assert request.complaint not in saved
    assert "API_KEY" not in saved


def test_evaluation_report_covers_verification_gates():
    report = evaluate_scenarios()
    assert report.total_cases >= 100
    assert report.decision_accuracy == 1.0
    assert report.tool_coverage == 1.0
    assert report.citation_gate_accuracy == 1.0
    assert report.policy_context_precision == 1.0
    assert report.policy_context_recall == 1.0
    assert report.scope_guard_accuracy == 1.0
    assert report.rejection_accuracy == 1.0


def test_tools_cannot_cross_payment_scope():
    request, snapshot = build_case(SCENARIOS[0])
    ctx = ToolContext(request, ReadOnlyCaseStore(snapshot), SimulatedCogneePolicyRetriever())
    with pytest.raises(ToolError):
        ToolRegistry().call(ctx, "get_payment", {"payment_id": "another-payment"})


def test_cognee_returns_case_policy_and_insufficient_evidence_policy():
    hits = SimulatedCogneePolicyRetriever().search(
        DisputeType.PROCESSING_ERROR, "I was debited twice"
    )
    assert {hit.policy_id for hit in hits} == {"DSP-004", "DSP-005"}


def test_cognee_returns_service_delivery_policy():
    hits = SimulatedCogneePolicyRetriever().search(
        DisputeType.SERVICE_NOT_DELIVERED, "The service was not delivered"
    )
    assert {hit.policy_id for hit in hits} == {"DSP-005", "DSP-006"}


def test_production_requires_cognee_url(monkeypatch):
    monkeypatch.setenv("COGNEE_MODE", "cloud")
    monkeypatch.delenv("COGNEE_API_URL", raising=False)
    with pytest.raises(PolicyError):
        production_policy_retriever()


def test_local_cognee_uses_approved_open_weight_embedding(monkeypatch, tmp_path):
    monkeypatch.setenv("COGNEE_MODE", "local")
    monkeypatch.setenv("COGNEE_LOCAL_ROOT", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("EMBEDDING_MODEL", APPROVED_EMBEDDING_MODEL)
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", str(APPROVED_EMBEDDING_DIMENSIONS))
    retriever = production_policy_retriever()
    assert isinstance(retriever.client, LocalCogneeClient)
    assert retriever.client.settings == EmbeddingSettings(
        "fastembed", APPROVED_EMBEDDING_MODEL, APPROVED_EMBEDDING_DIMENSIONS
    )


def test_wrong_embedding_configuration_fails_closed(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "another/model")
    with pytest.raises(PolicyError):
        EmbeddingSettings.from_env()


def test_production_requires_llm_model(monkeypatch):
    monkeypatch.setenv("DISPUTE_LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("DISPUTE_LLM_MODEL", raising=False)
    with pytest.raises(LLMError):
        production_llm_provider()


def test_hosted_qwen_requires_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("DISPUTE_LLM_PROVIDER", "qwen")
    monkeypatch.setenv(
        "DISPUTE_LLM_MODEL", "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
    )
    monkeypatch.delenv("DISPUTE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("DISPUTE_LLM_API_KEY", raising=False)
    with pytest.raises(LLMError):
        production_llm_provider()


def test_clear_duplicate_dispute_does_not_depend_on_llm_guessing():
    provider = LiteLLMProvider(
        "qwen",
        "openrouter/qwen/qwen3-30b-a3b-instruct-2507",
        api_base="https://openrouter.ai/api/v1",
        api_key="test-key",
    )
    kind = provider.classify(
        {"complaint": "The merchant charged me twice for the same purchase."}, timeout_s=1
    )
    assert kind is DisputeType.PROCESSING_ERROR


def test_clear_non_delivery_dispute_does_not_depend_on_llm_guessing():
    provider = LiteLLMProvider(
        "qwen",
        "openrouter/qwen/qwen3-30b-a3b-instruct-2507",
        api_base="https://openrouter.ai/api/v1",
        api_key="test-key",
    )
    kind = provider.classify(
        {"complaint": "I paid but the service was not delivered."}, timeout_s=1
    )
    assert kind is DisputeType.SERVICE_NOT_DELIVERED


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
