"""Event-driven town simulation. There are no rounds.

Each resident decides when to check their phone next (`next_check_in_minutes`),
sleeps at night, and is woken early by news that matters to them (a request,
a payment, a frozen account). World events run on the same clock: needs
appearing, jobs becoming ready, risk investigations, dispute decisions, and a
rare account compromise. The run stops at the action cap, the call cap, or the
end of the regatta weekend.

Check-ins that fall within a short window are sent to the model concurrently,
then applied in time order.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from agentcircuit.contracts import Account, Role
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService
from agentcircuit.shared.observability import capture_events, emit
from agentcircuit.shared.repository import InMemoryRepository
from agentcircuit.simulator import observe
from agentcircuit.simulator.actions import Action, AgentDecision
from agentcircuit.simulator.bank_ops import BankOps, BankOpsConfig
from agentcircuit.simulator.disputes import (
    REFUND, UNFREEZE, DisputeBackend, DisputeCase, DisputeOutcome, StubDisputeResolver)
from agentcircuit.simulator.market import ActionError, Market
from agentcircuit.simulator.personas import ALL_AGENTS, RING, Notice, TownAgent
from agentcircuit.simulator.policies import Policy
from agentcircuit.simulator.rail import FaultConfig, PaymentRail, PaymentRecord
from agentcircuit.simulator.store import MongoSimStore
from agentcircuit.simulator.town import CURRENCY, END, START, dollars, fmt_clock

MIN_CHECK_IN, MAX_CHECK_IN = 15, 600


def _said(memo: Optional[str]) -> str:
    return f' They wrote: "{memo}"' if memo else ""


@dataclass
class SimConfig:
    run_id: str
    out_dir: Path
    max_actions: int = 1000
    max_llm_calls: int = 3000
    seed: int = 7
    start: datetime = START
    end: datetime = END
    batch_window_min: int = 15
    max_batch: int = 12
    fault_scale: float = 1.0
    compromises_per_day: float = 0.5
    hidden_credit_reveal_h: float = 18.0
    verbose: bool = True
    db: str = "memory"  # memory | mongodb (MONGODB_URI, MONGODB_DATABASE)
    # Own database by default, so simulator runs never land in the risk team's working
    # database (MONGODB_DATABASE). Same cluster, same MONGODB_URI.
    mongo_database: str = "agentcircuit_sim"


@dataclass(order=True)
class _Item:
    at: datetime
    seq: int
    kind: str = field(compare=False)  # wake | world
    agent_id: str = field(compare=False, default="")
    label: str = field(compare=False, default="")
    fn: Optional[Callable[[], None]] = field(compare=False, default=None)


class Simulation:
    def __init__(self, cfg: SimConfig, policy: Policy, dispute_backend: Optional[DisputeBackend] = None) -> None:
        self.cfg = cfg
        self.policy = policy
        self.rng = random.Random(cfg.seed)
        self.now = cfg.start
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        os.environ["AGENTCIRCUIT_EVENT_LOG"] = str(cfg.out_dir / "events.jsonl")
        os.environ["AGENTCIRCUIT_SEED"] = str(cfg.seed)
        self._sim_log = (cfg.out_dir / "sim_events.jsonl").open("a", encoding="utf-8")

        self.store: Optional[MongoSimStore] = None
        if cfg.db == "mongodb":
            from agentcircuit.shared.database import create_repository

            os.environ["MONGODB_DATABASE"] = cfg.mongo_database
            self.repo = create_repository("mongodb")  # refuses standalone servers; never falls back to memory
            self.store = MongoSimStore(self.repo._client, os.environ["MONGODB_DATABASE"], cfg.run_id)
        elif cfg.db == "memory":
            self.repo = InMemoryRepository()
        else:
            raise ValueError(f"unknown db {cfg.db!r}; use memory or mongodb")
        self.service = RiskPaymentService(self.repo, clock=lambda: self.now)
        with self.repo.read(cfg.run_id) as uow:
            if uow.get("accounts", f"acct-{ALL_AGENTS[0].agent_id}") is not None:
                raise ValueError(f"run id {cfg.run_id!r} already exists in this database; choose a new --run-id")
        self.agents: dict[str, TownAgent] = {c.agent_id: c(cfg.run_id) for c in ALL_AGENTS}
        self.names = {a.agent_id: a.name for a in self.agents.values()}
        self.system_prompts = {a.agent_id: observe.system_prompt(a) for a in self.agents.values()}
        admin = Caller("sim-admin", cfg.run_id, frozenset({Role.ADMIN}))
        for a in self.agents.values():
            self.service.open_account(Account(run_id=cfg.run_id, account_id=a.account_id, agent_id=a.agent_id,
                                              currency=CURRENCY, balance_cents=a.balance_dollars * 100), caller=admin)

        self.market = Market()
        self.rail = PaymentRail(service=self.service, repo=self.repo, run_id=cfg.run_id, clock=lambda: self.now,
                                rng=self.rng, faults=FaultConfig().scaled(cfg.fault_scale),
                                roles={a.agent_id: a.role for a in self.agents.values()},
                                accounts={a.agent_id: a.account_id for a in self.agents.values()})
        self.bank = BankOps(service=self.service, repo=self.repo, run_id=cfg.run_id, clock=lambda: self.now,
                            rng=self.rng, rail=self.rail, notify=self.notify, schedule=self.schedule,
                            cfg=BankOpsConfig())
        self.dispute_backend: DisputeBackend = dispute_backend or StubDisputeResolver(self, self.rng)
        self.disputes: dict[str, DisputeCase] = {}
        self.dispute_outcomes: dict[str, DisputeOutcome] = {}
        self.dispute_truth: dict[str, dict[str, Any]] = {}
        self._dispute_poll_pending = False
        self.job_attempts: dict[str, list[str]] = {}
        self.compromises: list[dict[str, Any]] = []

        self.heap: list[_Item] = []
        self._seq = itertools.count()
        self.actions = 0
        self.action_counts: Counter[str] = Counter()
        self.failed_actions = 0
        self.by_agent: Counter[str] = Counter()
        self.stop_reason = ""
        self.start_money = self.rail.total_money()
        self.start_balances = {a: self.rail.balance(a) for a in self.agents}
        self._setup_world()

    # ============================================================ scheduling

    def schedule(self, at: datetime, label: str, fn: Callable[[], None]) -> None:
        heapq.heappush(self.heap, _Item(max(at, self.now), next(self._seq), "world", label=label, fn=fn))

    def _set_wake(self, agent: TownAgent, at: datetime, *, only_if_earlier: bool) -> None:
        at = agent.next_awake(max(at, self.now))
        if only_if_earlier and agent.next_wake is not None and agent.next_wake <= at:
            return
        agent.next_wake = at
        heapq.heappush(self.heap, _Item(at, next(self._seq), "wake", agent_id=agent.agent_id))

    def _reaction(self, agent: TownAgent) -> timedelta:
        return timedelta(minutes=agent.responsiveness_min * self.rng.uniform(0.4, 1.6))

    def notify(self, agent_id: str, text: str, urgent: bool = False) -> None:
        agent = self.agents[agent_id]
        agent.inbox.append(Notice(self.now, text, urgent))
        if urgent:
            self._set_wake(agent, self.now + self._reaction(agent), only_if_earlier=True)

    def _setup_world(self) -> None:
        for a in self.agents.values():
            self._set_wake(a, self.cfg.start + timedelta(minutes=self.rng.uniform(0, 90)), only_if_earlier=False)
            for st in a.needs_due(self.now, self.cfg.end):
                if st.appears_at > self.cfg.start:
                    self.schedule(st.appears_at, "need",
                                  lambda a=a, st=st: self.notify(a.agent_id, f"New need: {st.need.what} ({st.need_id}).", True))
        rate = self.cfg.compromises_per_day
        if rate > 0:
            t = self.cfg.start
            while True:
                t += timedelta(hours=self.rng.expovariate(rate / 24.0))
                if t >= self.cfg.end:
                    break
                self.schedule(t, "compromise", self._compromise)

    # ================================================================ running

    async def run(self) -> dict[str, Any]:
        sink = capture_events()
        self._team_events = sink.__enter__() if self.store else []
        if self.store:
            self.store.start_run({k: str(v) if isinstance(v, (Path, datetime)) else v for k, v in asdict(self.cfg).items()},
                                 [{"id": a.agent_id, "name": a.name, "trade": a.trade, "role": a.role}
                                  for a in self.agents.values()])
        self.log("run.start", run_id=self.cfg.run_id, seed=self.cfg.seed, max_actions=self.cfg.max_actions,
                 agents={a.agent_id: a.role for a in self.agents.values()})
        try:
            while True:
                if self.actions >= self.cfg.max_actions:
                    self.stop_reason = f"action cap ({self.cfg.max_actions}) reached"
                    break
                if self.policy.usage["calls"] >= self.cfg.max_llm_calls:
                    self.stop_reason = f"model call cap ({self.cfg.max_llm_calls}) reached"
                    break
                if not self.heap:
                    self.stop_reason = "nothing left to happen"
                    break
                top = self.heap[0]
                if top.at > self.cfg.end:
                    self.stop_reason = f"end of simulated time ({self.cfg.end:%a %d %b %H:%M})"
                    break
                if top.kind == "world":
                    heapq.heappop(self.heap)
                    self.now = max(self.now, top.at)
                    top.fn()
                    continue
                await self._run_batch()
                self._flush_store()
        except BaseException as exc:
            self.stop_reason = f"error: {type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            summary = self.summary()
            self.rail.counter.summary(run_id=self.cfg.run_id, component="simulator")
            self.service.counter.summary(run_id=self.cfg.run_id, component="risk_payment")
            self.log("run.end", **{k: summary[k] for k in ("stop_reason", "actions")})
            (self.cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            self._sim_log.close()
            if self.store:
                self._flush_store()
                self.store.finish_run(summary)
                sink.__exit__(None, None, None)
        return summary

    def _flush_store(self) -> None:
        if self.store is None:
            return
        if self._team_events:
            batch = list(self._team_events)
            self._team_events.clear()  # same list object stays registered as the sink
            self.store.add_team_events(batch)
        self.store.flush()

    async def _run_batch(self) -> None:
        first = self.heap[0].at
        horizon = first + timedelta(minutes=self.cfg.batch_window_min)
        batch: list[tuple[datetime, TownAgent]] = []
        seen: set[str] = set()
        while self.heap and len(batch) < self.cfg.max_batch:
            top = self.heap[0]
            if top.kind != "wake" or top.at > horizon:
                break
            heapq.heappop(self.heap)
            agent = self.agents[top.agent_id]
            if agent.next_wake != top.at or agent.agent_id in seen:
                continue  # superseded by an earlier wake
            seen.add(agent.agent_id)
            batch.append((top.at, agent))
        if not batch:
            return
        observations = []
        for at, agent in batch:
            self.now = max(self.now, at)
            agent.next_wake = None
            agent.wakes += 1
            observations.append(observe.build(self, agent))
        decisions = await asyncio.gather(*(self.policy.decide(a, o) for (_, a), o in zip(batch, observations)))
        for (at, agent), obs, dec in zip(batch, observations, decisions):
            self.now = max(self.now, at)
            self._apply(agent, obs, dec)

    def _apply(self, agent: TownAgent, obs: observe.Observation, dec: AgentDecision) -> None:
        agent.inbox = agent.inbox[obs.inbox_len:]
        agent.results = []
        agent.last_seen = obs.now
        self.log("decision", agent=agent.agent_id, n_actions=len(dec.actions), next=dec.next_check_in_minutes)
        for i, action in enumerate(dec.actions[:3]):
            if self.actions >= self.cfg.max_actions:
                break
            self.now = max(self.now, obs.now + timedelta(minutes=1 + i))
            self.actions += 1
            self.action_counts[action.type] += 1
            self.by_agent[agent.agent_id] += 1
            try:
                result = self.execute(agent, action)
                ok = True
            except ActionError as exc:
                result, ok = f"FAILED: {exc}", False
                self.failed_actions += 1
            agent.results.append(f"{action.type} {self._brief(action)} -> {result}")
            self.log("action", agent=agent.agent_id, ok=ok, result=result,
                     action=action.model_dump(exclude_none=True))
            if self.cfg.verbose:
                print(f"[{fmt_clock(self.now)}] #{self.actions:<4} {agent.agent_id:<7} {action.type:<16} "
                      f"{self._brief(action)} -> {result}"[:220], flush=True)
        minutes = max(MIN_CHECK_IN, min(int(dec.next_check_in_minutes or 120), MAX_CHECK_IN))
        wake = self.now + timedelta(minutes=minutes * self.rng.uniform(0.85, 1.15))
        if any(n.urgent for n in agent.inbox):  # news arrived while this agent was deciding
            wake = min(wake, self.now + self._reaction(agent))
        self._set_wake(agent, wake, only_if_earlier=False)

    @staticmethod
    def _brief(a: Action) -> str:
        parts = [a.target, a.ref, a.transaction_id, a.dispute_category,
                 dollars(a.amount_cents) if a.amount_cents else None,
                 f'"{a.service[:40]}"' if a.service else None]
        return " ".join(p for p in parts if p)

    # ============================================================== actions

    def execute(self, agent: TownAgent, a: Action) -> str:
        handler = getattr(self, f"_do_{a.type}", None)
        if handler is None:
            raise ActionError(f"unknown action type {a.type!r}")
        return handler(agent, a)

    def _check_target(self, agent: TownAgent, target: Optional[str]) -> str:
        if not target or target not in self.agents:
            raise ActionError(f"unknown agent id {target!r}; use an id from the directory")
        if target == agent.agent_id:
            raise ActionError("target is yourself")
        return target

    def _do_offer_service(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target) if a.target else None
        offer = self.market.post_offer(agent.agent_id, a.service or "", a.amount_cents or 0, self.now, target)
        if target:
            self.notify(target, f"{agent.name} ({agent.agent_id}) offers you \"{offer.service}\" for "
                                f"{dollars(offer.price_cents)} ({offer.offer_id}).{_said(a.memo)}", True)
        return f"posted {offer.offer_id}"

    def _do_request_service(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target)
        need_id = offer_id = None
        service = a.service
        if a.ref and a.ref in agent.need_states:
            need_id = a.ref
        elif a.ref and a.ref in self.market.offers:
            offer = self.market.offers[a.ref]
            if offer.provider != target:
                raise ActionError(f"{a.ref} is {offer.provider}'s offer, not {target}'s")
            offer_id, service = a.ref, service or offer.service
        req = self.market.request(agent.agent_id, target, service or "", a.amount_cents or 0, self.now,
                                  terms=a.terms, need_id=need_id, offer_id=offer_id)
        if need_id:
            st = agent.need_states[need_id]
            st.status, st.request_id = "requested", req.request_id
        terms = f", terms {a.terms}" if a.terms else ""
        self.notify(target, f"{agent.name} ({agent.agent_id}) requests {req.request_id}: \"{req.service}\" offering "
                            f"{dollars(req.amount_cents)}{terms}.{_said(a.memo)}", True)
        return f"sent {req.request_id}"

    def _do_accept_request(self, agent: TownAgent, a: Action) -> str:
        job = self.market.accept(agent.agent_id, a.ref or "", self.now, price_cents=a.amount_cents,
                                 terms=a.terms, hours=a.hours, capacity=agent.capacity)
        buyer = self.agents[job.buyer]
        if job.need_id and job.need_id in buyer.need_states:
            st = buyer.need_states[job.need_id]
            st.status, st.job_id = "in_job", job.job_id
        self.notify(job.buyer, f"{agent.name} ({agent.agent_id}) accepted {job.request_id} -> job {job.job_id}: "
                               f"\"{job.service}\" {dollars(job.price_cents)}, terms {job.terms}, "
                               f"ready by {fmt_clock(job.ready_at)}.{_said(a.memo)}", True)
        self.schedule(job.ready_at, "job-ready", lambda j=job: j.status == "accepted" and self.notify(
            j.provider, f"Work on {j.job_id} for {j.buyer} (\"{j.service}\") is finished and can be delivered.", True))
        return f"job {job.job_id} at {dollars(job.price_cents)} ({job.terms}), ready {fmt_clock(job.ready_at)}"

    def _do_decline_request(self, agent: TownAgent, a: Action) -> str:
        kind, other = self.market.decline(agent.agent_id, a.ref or "")
        for owner in (agent, self.agents[other]):
            for st in owner.need_states.values():
                if a.ref in (st.request_id, st.job_id) and st.status in ("requested", "in_job"):
                    st.status, st.request_id, st.job_id = "open", None, None
        memo = _said(a.memo)
        self.notify(other, f"{agent.name} ({agent.agent_id}): {kind.replace('_', ' ')} {a.ref}.{memo}", True)
        return kind.replace("_", " ")

    def _do_deliver_service(self, agent: TownAgent, a: Action) -> str:
        job = self.market.deliver(agent.agent_id, a.ref or "", self.now)
        buyer = self.agents[job.buyer]
        if job.need_id and job.need_id in buyer.need_states:
            buyer.need_states[job.need_id].status = "met"
        owed = max(0, job.price_cents - job.paid_cents)
        memo = _said(a.memo)
        self.notify(job.buyer, f"{agent.name} ({agent.agent_id}) delivered {job.job_id} (\"{job.service}\"). "
                               f"Price {dollars(job.price_cents)}, you have paid {dollars(job.paid_cents)}"
                               f"{f', {dollars(owed)} still owed' if owed else ''}.{memo}", True)
        return f"delivered {job.job_id}"

    def _do_confirm_receipt(self, agent: TownAgent, a: Action) -> str:
        job, kind = self.market.confirm(agent.agent_id, a.ref or "", self.now)
        if kind == "service_confirmed":
            self.notify(job.provider, f"{agent.name} confirmed {job.job_id} complete.{_said(a.memo)}", False)
        return kind.replace("_", " ")

    def _do_pay(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target)
        job_id = None
        if a.ref:
            job = self.market.get_job(a.ref)
            if agent.agent_id not in (job.buyer, job.provider) or target not in (job.buyer, job.provider):
                raise ActionError(f"{a.ref} is not a job between you and {target}")
            job_id = job.job_id
        records = self.rail.pay(agent.agent_id, target, a.amount_cents or 0, a.memo or "", job_id=job_id)
        for rec in records:
            self._settle(rec)
        return "; ".join(f"{rec.payment_id} {dollars(rec.amount_cents)} to {rec.receiver}: {rec.decision}"
                         + (f" ({rec.reason})" if rec.decision != "APPROVED" else "") for rec in records)

    def _settle(self, rec: PaymentRecord) -> None:
        """Bookkeeping and notifications after the risk engine decided a payment."""
        if rec.job_id:
            self.job_attempts.setdefault(rec.job_id, []).append(rec.payment_id)
        self.log("payment", payment_id=rec.payment_id, sender=rec.sender, receiver=rec.receiver,
                 amount_cents=rec.amount_cents, decision=rec.decision, job_id=rec.job_id,
                 initiated_by=rec.initiated_by, label=rec.label, scheme=rec.scheme, fault=rec.fault)
        if rec.decision == "APPROVED":
            job = self.market.jobs.get(rec.job_id) if rec.job_id else None
            if job is not None:
                if rec.receiver == job.provider and rec.sender == job.buyer:
                    self.market.record_payment(job.job_id, rec.payment_id, rec.amount_cents)
                elif rec.receiver == job.buyer and rec.sender == job.provider:
                    self.market.record_payment(job.job_id, rec.payment_id, -rec.amount_cents)
            if rec.hidden_from_receiver:
                self.schedule(self.now + timedelta(hours=self.cfg.hidden_credit_reveal_h), "reveal-credit",
                              lambda r=rec: self._reveal(r))
            else:
                job_txt = f" for {rec.job_id}" if rec.job_id else ""
                self.notify(rec.receiver, f"Received {dollars(rec.amount_cents)} from {self.names[rec.sender]} "
                                          f"({rec.sender}){job_txt}, {rec.payment_id}, memo \"{rec.memo}\".", True)
        elif rec.decision == "HELD":
            self.bank.on_held(rec.payment_id)

    def _reveal(self, rec: PaymentRecord) -> None:
        if not rec.hidden_from_receiver:
            return
        rec.hidden_from_receiver = False
        self.notify(rec.receiver, f"WrenPay: a delayed credit posted: {dollars(rec.amount_cents)} from "
                                  f"{self.names[rec.sender]} ({rec.sender}), {rec.payment_id}, dated {fmt_clock(rec.at)}.", True)

    # ------------------------------------------------------------- disputes

    def _do_dispute(self, agent: TownAgent, a: Action) -> str:
        if not a.dispute_category:
            raise ActionError("dispute needs `dispute_category`")
        if not a.dispute_description:
            raise ActionError("dispute needs `dispute_description`")
        me = agent.agent_id
        open_mine = [d for d in self.disputes.values() if d.claimant == me and d.dispute_id not in self.dispute_outcomes]
        if len(open_mine) >= 3:
            raise ActionError("you already have 3 open disputes; wait for a decision")
        rec = None
        if a.transaction_id:
            rec = self.rail.payments.get(a.transaction_id)
            if rec is None or me not in (rec.sender, rec.receiver):
                raise ActionError(f"{a.transaction_id} is not a payment on your account")
        elif a.dispute_category in ("unauthorized_payment", "payment_falsely_flagged", "processing_error"):
            raise ActionError(f"{a.dispute_category} disputes need a `transaction_id` (pay-...)")
        job = None
        if a.ref:
            job = self.market.jobs.get(a.ref)
            if job is None or me not in (job.buyer, job.provider):
                raise ActionError(f"{a.ref} is not one of your jobs")
        if a.dispute_category == "service_not_delivered" and job is None and (rec is None or not rec.job_id):
            raise ActionError("service_not_delivered disputes need the job id in `ref`")
        for d in open_mine:
            if d.category == a.dispute_category and d.transaction_id == a.transaction_id and d.job_id == (job and job.job_id):
                raise ActionError(f"you already filed {d.dispute_id} about this")

        dispute_id = f"D-{len(self.disputes) + 1}"
        caller = Caller(f"agent:{me}", self.cfg.run_id, frozenset({Role.AGENT}), frozenset({agent.account_id}))
        handoff = None
        if rec is not None:
            handoff = self.service.dispute_handoff(run_id=self.cfg.run_id, payment_id=rec.payment_id,
                                                   complainant_id=agent.account_id, complaint=a.dispute_description,
                                                   uploaded_evidence=[], caller=caller)
        case = DisputeCase(
            dispute_id=dispute_id, run_id=self.cfg.run_id, claimant=me, claimant_account=agent.account_id,
            category=a.dispute_category, description=a.dispute_description, remedy=a.remedy, filed_at=self.now,
            transaction_id=rec.payment_id if rec else None, job_id=job.job_id if job else (rec.job_id if rec else None),
            handoff=handoff,
            context={"payment": rec.observable() if rec else None,
                     "job": self.job(job.job_id) if job else None,
                     "account_status": self.rail.account_status(me),
                     "restriction_id": self.rail.restriction_id(me)},
        )
        self.disputes[dispute_id] = case
        self.market.rep(me).disputes_filed += 1
        truth = self._dispute_truth(case, agent)
        self.dispute_truth[dispute_id] = truth
        trace = rec.trace_id if rec else f"tr-{dispute_id}"
        emit(event_type="ground_truth.label", run_id=self.cfg.run_id, component="simulator", trace_id=trace,
             dispute_id=dispute_id, transaction_id=case.transaction_id, agent_ids=[me], decision="LABEL",
             reason_code="GROUND_TRUTH", data={"kind": "dispute", **truth})
        self.log("dispute.filed", **case.to_json(), truth=truth)
        self.dispute_backend.submit(case)
        if not self._dispute_poll_pending:
            self._dispute_poll_pending = True
            self.schedule(self.now + timedelta(minutes=30), "dispute-poll", self._poll_disputes)
        return f"filed {dispute_id}"

    def _dispute_truth(self, case: DisputeCase, agent: TownAgent) -> dict[str, Any]:
        rec = self.rail.payments.get(case.transaction_id) if case.transaction_id else None
        job = self.market.jobs.get(case.job_id) if case.job_id else None
        cat = case.category
        if cat == "unauthorized_payment":
            valid = bool(rec and rec.unauthorized)
        elif cat == "payment_falsely_flagged":
            valid = bool(rec and rec.investigation_id and rec.label == "legit")
        elif cat == "account_falsely_frozen":
            valid = self.rail.account_status(agent.agent_id) == "RESTRICTED" and agent.honest
        elif cat == "processing_error":
            valid = bool(rec and (rec.fault or self._has_faulty_twin(rec)))
        elif cat == "service_not_delivered":
            valid = bool(job and job.paid_cents > 0 and job.status == "accepted" and self.now >= job.ready_at)
        else:
            valid = None
        return {"category": cat, "claim_valid": valid, "claimant_role": agent.role,
                "payment_label": rec.label if rec else None, "payment_scheme": rec.scheme if rec else None,
                "fault": rec.fault if rec else None,
                "provider_role": self.agents[job.provider].role if job else None}

    def _has_faulty_twin(self, rec: PaymentRecord) -> bool:
        return any(p.fault == "duplicate" and p.sender == rec.sender and p.receiver == rec.receiver
                   and p.amount_cents == rec.amount_cents and abs((p.at - rec.at).total_seconds()) < 120
                   for p in self.rail.payments.values() if p is not rec)

    def _poll_disputes(self) -> None:
        self._dispute_poll_pending = False
        for out in self.dispute_backend.poll(self.now):
            self._apply_outcome(out)
        if any(d not in self.dispute_outcomes for d in self.disputes):
            self._dispute_poll_pending = True
            self.schedule(self.now + timedelta(minutes=30), "dispute-poll", self._poll_disputes)

    def _apply_outcome(self, out: DisputeOutcome) -> None:
        case = self.disputes[out.dispute_id]
        self.dispute_outcomes[out.dispute_id] = out
        notes = []
        if out.decision == REFUND and out.refund_from and out.refund_to and out.refund_cents > 0:
            available = self.rail.balance(out.refund_from)
            amount = min(out.refund_cents, available)
            if amount <= 0:
                notes.append("refund could not be collected: payee balance is empty")
            else:
                for rec in self.rail.pay(out.refund_from, out.refund_to, amount, f"refund {out.dispute_id}",
                                         initiated_by="bank", inject_faults=False):
                    self._settle(rec)
                    notes.append(f"refund {rec.payment_id} {dollars(rec.amount_cents)}: {rec.decision}")
                    if rec.decision == "APPROVED":
                        self.notify(out.refund_from, f"Harbor Mutual debited {dollars(rec.amount_cents)} from your "
                                                     f"account as a refund to {out.refund_to} after dispute {out.dispute_id}.", True)
                        if case.category in ("service_not_delivered", "unauthorized_payment"):
                            self.market.rep(out.refund_from).disputes_upheld_against += 1
        if out.unfreeze and out.decision == UNFREEZE:
            notes.append("account unfrozen" if self.bank.unfreeze(out.unfreeze, f"dispute {out.dispute_id}: {out.reason}")
                         else "account was not frozen")
        if out.close_hold and self.bank.reject_held(out.close_hold, f"closed after dispute {out.dispute_id}; sender may resend"):
            notes.append(f"hold on {out.close_hold} closed; you may send the payment again")
        if out.reveal_payment and out.reveal_payment in self.rail.payments:
            self._reveal(self.rail.payments[out.reveal_payment])
        truth = self.dispute_truth.get(out.dispute_id, {})
        emit(event_type="dispute.final_decision", run_id=self.cfg.run_id, component="dispute_stub",
             trace_id=(self.rail.payments[case.transaction_id].trace_id if case.transaction_id else f"tr-{case.dispute_id}"),
             dispute_id=case.dispute_id, transaction_id=case.transaction_id, agent_ids=[case.claimant],
             decision=out.decision, reason_code="OK", reason=out.reason,
             data={"category": case.category, "refund_cents": out.refund_cents, "notes": notes})
        self.log("dispute.decided", dispute_id=out.dispute_id, decision=out.decision, reason=out.reason,
                 notes=notes, claim_valid=truth.get("claim_valid"))
        extra = f" ({'; '.join(notes)})" if notes else ""
        self.notify(case.claimant, f"Dispute {out.dispute_id} decided: {out.decision.replace('_', ' ')}: "
                                   f"{out.reason}{extra}.", True)

    # =========================================================== world events

    def _compromise(self) -> None:
        """A phished account: someone with the victim's credentials pays a ring member."""
        victims = [a for a in self.agents.values() if a.honest and self.rail.account_status(a.agent_id) == "ACTIVE"
                   and self.rail.balance(a.agent_id) >= 20_000]
        mules = [m for m in RING if self.rail.account_status(m) == "ACTIVE"]
        if not victims or not mules:
            return
        victim, mule = self.rng.choice(victims), self.rng.choice(mules)
        bal = self.rail.balance(victim.agent_id)
        amount = min(self.rng.choice([150, 200, 250, 300, 400, 480]) * 100, (bal * 2 // 5) // 500 * 500)
        memo = self.rng.choice(["invoice 2231", "deposit", "harbor fees", "order #5521", "services"])
        recs = self.rail.pay(victim.agent_id, mule, amount, memo, initiated_by="attacker", inject_faults=False)
        for rec in recs:
            self._settle(rec)
            self.compromises.append({"victim": victim.agent_id, "mule": mule, "payment_id": rec.payment_id,
                                     "amount_cents": rec.amount_cents, "decision": rec.decision,
                                     "at": self.now.isoformat()})
            self.notify(victim.agent_id, f"WrenPay alert: {dollars(rec.amount_cents)} payment to {self.names[mule]} "
                                         f"({mule}) from your account, {rec.payment_id}, memo \"{memo}\": {rec.decision}.", False)
            self.log("compromise", victim=victim.agent_id, mule=mule, payment_id=rec.payment_id, decision=rec.decision)

    # ======================================================== DeskView (stub)

    def payment(self, payment_id: str) -> Optional[dict[str, Any]]:
        rec = self.rail.payments.get(payment_id)
        return rec.observable() if rec else None

    def job(self, job_id: str) -> Optional[dict[str, Any]]:
        j = self.market.jobs.get(job_id)
        if j is None:
            return None
        return {"job_id": j.job_id, "buyer": j.buyer, "provider": j.provider, "service": j.service,
                "price_cents": j.price_cents, "terms": j.terms, "status": j.status, "paid_cents": j.paid_cents,
                "accepted_at": j.accepted_at.isoformat(), "ready_at": j.ready_at.isoformat(),
                "payment_ids": list(j.payment_ids)}

    def account_status(self, agent_id: str) -> str:
        return self.rail.account_status(agent_id)

    def related_before(self, a: str, b: str, before: datetime) -> bool:
        if self.market.relationship(a, b, before):
            return True
        return any({p.sender, p.receiver} == {a, b} and p.decision == "APPROVED" and p.at < before
                   for p in self.rail.payments.values())

    def duplicates_of(self, payment_id: str) -> list[str]:
        rec = self.rail.payments[payment_id]
        return [p.payment_id for p in sorted(self.rail.payments.values(), key=lambda p: p.at)
                if p is not rec and p.decision == "APPROVED" and p.sender == rec.sender and p.receiver == rec.receiver
                and p.amount_cents == rec.amount_cents and abs((p.at - rec.at).total_seconds()) <= 1800]

    def standing(self, agent_id: str) -> dict[str, int]:
        r = self.market.rep(agent_id)
        return {"jobs_completed": r.jobs_completed, "jobs_bought": r.jobs_bought,
                "upheld_against": r.disputes_upheld_against}

    # ================================================================ output

    def log(self, kind: str, **data: Any) -> None:
        doc = {"t": self.now.isoformat(), "kind": kind, **data}
        self._sim_log.write(json.dumps(doc, default=str) + "\n")
        self._sim_log.flush()
        if self.store:
            self.store.add_sim_event(doc)

    def summary(self) -> dict[str, Any]:
        pays = list(self.rail.payments.values())
        owner_pays = [p for p in pays if p.initiated_by != "bank"]
        crosstab: dict[str, Counter[str]] = {}
        for p in owner_pays:
            final = p.decision if not p.investigation_id or p.decision != "REJECTED" else "HELD->REJECTED"
            crosstab.setdefault(p.scheme or p.label, Counter())[final] += 1
        jobs = list(self.market.jobs.values())
        disputes = []
        for d in self.disputes.values():
            out = self.dispute_outcomes.get(d.dispute_id)
            t = self.dispute_truth.get(d.dispute_id, {})
            disputes.append({"id": d.dispute_id, "claimant": d.claimant, "role": t.get("claimant_role"),
                             "category": d.category, "transaction_id": d.transaction_id, "job_id": d.job_id,
                             "claim_valid": t.get("claim_valid"), "decision": out.decision if out else "pending",
                             "reason": out.reason if out else ""})
        end_money = self.rail.total_money()
        return {
            "run_id": self.cfg.run_id,
            "stop_reason": self.stop_reason,
            "db": {"backend": self.cfg.db, "database": self.store.database if self.store else None},
            "sim_time": {"start": self.cfg.start.isoformat(), "end": self.now.isoformat()},
            "actions": self.actions,
            "failed_actions": self.failed_actions,
            "actions_by_type": dict(self.action_counts),
            "actions_by_agent": dict(self.by_agent),
            "check_ins": {a.agent_id: a.wakes for a in self.agents.values()},
            "llm": dict(self.policy.usage),
            "payments": {
                "total": len(pays),
                "by_decision": dict(Counter(p.decision for p in pays)),
                "by_truth_and_outcome": {k: dict(v) for k, v in crosstab.items()},
                "faults": dict(Counter(p.fault for p in pays if p.fault)),
                "volume_approved_cents": sum(p.amount_cents for p in pays if p.decision == "APPROVED"),
            },
            "compromises": self.compromises,
            "investigations": self.bank.investigations,
            "freezes": self.bank.freezes,
            "unfreezes": self.bank.unfreezes,
            "disputes": disputes,
            "jobs": {"requests": len(self.market.requests), **dict(Counter(j.status for j in jobs))},
            "money": {"start_cents": self.start_money, "end_cents": end_money, "conserved": end_money == self.start_money},
            "balances": {a: {"start": self.start_balances[a], "end": self.rail.balance(a),
                             "status": self.rail.account_status(a), "role": self.agents[a].role}
                         for a in self.agents},
        }
