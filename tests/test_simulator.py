"""Offline tests for the Port Wren town simulator (MockPolicy, no API calls)."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import pytest

from agentcircuit.shared.observability import Event, read_events
from agentcircuit.simulator.actions import Action, AgentDecision
from agentcircuit.simulator.engine import SimConfig, Simulation
from agentcircuit.simulator.personas import ALL_AGENTS
from agentcircuit.simulator.policies import MockPolicy


@pytest.fixture
def make_sim(tmp_path, monkeypatch):
    # The engine points the shared event log at its run folder; restore the env afterwards.
    monkeypatch.setenv("AGENTCIRCUIT_EVENT_LOG", "")
    monkeypatch.setenv("AGENTCIRCUIT_SEED", "")

    def _make(**kw) -> Simulation:
        cfg = SimConfig(run_id="sim-test", out_dir=tmp_path / "run", verbose=False, **kw)
        return Simulation(cfg, MockPolicy(seed=cfg.seed))

    return _make


def test_twenty_distinct_personas():
    assert len(ALL_AGENTS) == 20
    assert len({c.agent_id for c in ALL_AGENTS}) == 20
    assert Counter(c.role for c in ALL_AGENTS) == {"honest": 16, "mule": 3, "scammer": 1}
    for c in ALL_AGENTS:
        assert c.goals and c.voice and c.bio and c.services, c.agent_id


def test_mock_run_end_to_end(make_sim, tmp_path):
    sim = make_sim(max_actions=300, fault_scale=4.0, compromises_per_day=2.0)
    summary = asyncio.run(sim.run())

    assert summary["actions"] == 300
    assert summary["money"]["conserved"]
    assert summary["payments"]["total"] > 20

    events = list(read_events(tmp_path / "run" / "events.jsonl"))
    for e in events:
        Event.model_validate(e)  # matches the team log schema
    sent = {e["transaction_id"] for e in events if e["event_type"] == "transaction.sent"}
    decided = {e["transaction_id"] for e in events if e["event_type"] == "risk.decision"}
    labelled = {e["transaction_id"] for e in events
                if e["event_type"] == "ground_truth.label" and e["data"].get("kind") != "dispute"}
    assert sent == decided == labelled == set(sim.rail.payments)
    # Ground truth stays out of everything the risk engine receives.
    for e in events:
        if e["event_type"] in ("transaction.sent", "transaction.received"):
            assert not {"label", "is_fraud", "scheme"} & set(e["data"])
    # At most one terminal event per transaction.
    terminal = Counter(e["transaction_id"] for e in events if e["terminal"])
    assert max(terminal.values()) == 1


def test_duplicate_fault_is_refunded_by_stub(make_sim):
    sim = make_sim(max_actions=10)
    sim.rail.faults = type(sim.rail.faults)(duplicate=1.0, wrong_amount=0, wrong_receiver=0, lost_notice=0)
    priya = sim.agents["priya"]
    before = sim.rail.balance("priya")
    sim.execute(priya, Action(type="pay", target="ada", amount_cents=4_000, memo="bread"))
    pays = list(sim.rail.payments.values())
    assert [p.fault for p in pays] == [None, "duplicate"]
    assert sim.rail.balance("priya") == before - 8_000

    dup = pays[1]
    sim.execute(priya, Action(type="dispute", dispute_category="processing_error", transaction_id=dup.payment_id,
                              dispute_description="charged twice for bread", remedy="refund"))
    assert sim.dispute_truth["D-1"]["claim_valid"] is True
    sim.now += __import__("datetime").timedelta(hours=5)
    sim._poll_disputes()
    assert sim.dispute_outcomes["D-1"].decision == "refund_payment"
    refund = list(sim.rail.payments.values())[-1]
    assert (refund.sender, refund.receiver, refund.initiated_by) == ("ada", "priya", "bank")
    # Known gap in the risk service (no reversal path): a refund back to the payer closes a
    # 2-account loop, so the cycle detector holds it and no money returns.
    assert refund.decision == "HELD" and "CYCLE_DETECTED" in refund.reason_codes
    assert sim.rail.balance("priya") == before - 8_000


def test_invalid_actions_fail_softly(make_sim):
    sim = make_sim(max_actions=10)
    elsie = sim.agents["elsie"]
    obs_text = None
    dec = AgentDecision(actions=[Action(type="deliver_service", ref="J-404"),
                                 Action(type="pay", target="nobody", amount_cents=100)])
    from agentcircuit.simulator import observe
    obs = observe.build(sim, elsie)
    sim._apply(elsie, obs, dec)
    assert sim.failed_actions == 2 and sim.actions == 2
    assert all("FAILED" in r for r in elsie.results)
    obs_text = observe.build(sim, elsie).text
    assert "RESULTS OF YOUR LAST ACTIONS" in obs_text


def test_unauthorized_payment_dispute_truth(make_sim):
    sim = make_sim(max_actions=10)
    sim._compromise()
    assert sim.compromises
    c = sim.compromises[0]
    victim = sim.agents[c["victim"]]
    sim.execute(victim, Action(type="dispute", dispute_category="unauthorized_payment",
                               transaction_id=c["payment_id"], dispute_description="not me", remedy="refund"))
    assert sim.dispute_truth["D-1"]["claim_valid"] is True
    log = [json.loads(line) for line in (sim.cfg.out_dir / "sim_events.jsonl").read_text().splitlines()]
    assert any(x["kind"] == "dispute.filed" for x in log)
