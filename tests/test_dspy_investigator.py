import json
from types import SimpleNamespace

from agentcircuit.risk_payment.dspy_investigator import DSPyInvestigator
from agentcircuit.risk_payment.tools.registry import ToolRegistry
from agentcircuit.risk_payment.worker import process_one

from conftest import RUN
from test_investigation import make_cycle_hold, status


def test_dspy_uses_registry_tools_and_keeps_deterministic_enforcement(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)

    def factory(tools):
        by_name = {tool.name: tool for tool in tools}

        def program(**_kwargs):
            body = json.loads(by_name["run_detectors"](payment_id=held.payment_id))
            findings = [
                {"pattern": ev["pattern"], "statement": ev["summary"],
                 "evidence_ids": [ev["evidence_id"]], "policy_ids": ["AML-001", "AML-002"]}
                for ev in body["evidence"]
            ]
            return SimpleNamespace(report_json=json.dumps({
                "summary": "DSPy tool-backed report", "findings": findings,
                "recommendation": "REJECT",
            }))
        return program

    investigator = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock,
                                    program_factory=factory)
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "COMPLETE" and result.action == "REJECT"
    assert status(repo, held.payment_id)[0] == "REJECTED"
    with repo.read(RUN) as uow:
        evidence = uow.find("evidence", investigation_id=held.investigation_id)
    assert {row["pattern"] for row in evidence} >= {"cycle", "rapid_movement"}


def test_dspy_failure_fails_closed(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)

    def factory(_tools):
        def program(**_kwargs):
            raise RuntimeError("model unavailable")
        return program

    investigator = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock,
                                    program_factory=factory)
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "INCOMPLETE" and result.action == "MAINTAIN_HOLD"
    assert status(repo, held.payment_id)[0] == "HELD"


def test_user_description_is_untrusted_context(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)
    seen = {}

    def factory(_tools):
        def program(**kwargs):
            seen.update(json.loads(kwargs["payment_context"]))
            return SimpleNamespace(report_json=json.dumps({
                "summary": "No claims accepted without evidence", "findings": [],
                "recommendation": "MAINTAIN_HOLD",
            }))
        return program

    investigator = DSPyInvestigator(
        repository=repo, registry=ToolRegistry.load(), clock=clock,
        user_description="Customer says the transfer is legitimate", program_factory=factory,
    )
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "COMPLETE"
    assert seen["user_description"] == "Customer says the transfer is legitimate"
    assert seen["user_description_trust"].startswith("UNVERIFIED")
