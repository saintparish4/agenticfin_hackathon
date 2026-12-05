"""Deterministic risk detectors over the settled-transfer graph.

Each detector is bounded. If a bound is hit or a detector fails, the analysis
is marked incomplete rather than silently passing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from agentcircuit.contracts import RiskSignal, iso
from agentcircuit.risk_payment.graph import Edge, TemporalMultigraph


@dataclass(frozen=True)
class DetectorConfig:
    graph_window: timedelta = timedelta(days=7)
    max_edges: int = 5_000
    max_cycle_length: int = 6
    max_cycle_expansions: int = 20_000
    fan_window: timedelta = timedelta(hours=1)
    fan_threshold: int = 5
    velocity_window: timedelta = timedelta(minutes=10)
    velocity_threshold: int = 5
    rapid_window: timedelta = timedelta(minutes=15)
    rapid_ratio: float = 0.8
    violation_window: timedelta = timedelta(hours=24)
    violation_threshold: int = 3


@dataclass(frozen=True)
class Candidate:
    """The payment being assessed. It is not a settled transfer and never
    enters the graph; detectors reason about it on the side."""

    payment_id: str
    sender: str
    receiver: str
    amount_cents: int
    at: datetime


@dataclass
class DetectorOutcome:
    signals: list[RiskSignal] = field(default_factory=list)
    complete: bool = True
    incomplete_reasons: list[str] = field(default_factory=list)

    def incomplete(self, reason: str) -> None:
        self.complete = False
        self.incomplete_reasons.append(reason)


class _Bound(Exception):
    pass


def detect_cycle(g: TemporalMultigraph, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    """Is there a time-respecting path receiver -> ... -> sender that the
    candidate edge sender -> receiver would close into a cycle?"""
    expansions = 0
    best: Optional[list[Edge]] = None

    def dfs(node: str, after: datetime, path: list[Edge], seen: set[str]) -> None:
        nonlocal expansions, best
        if best is not None:
            return
        if len(path) >= cfg.max_cycle_length - 1:
            return
        for edge in g.out_edges.get(node, []):
            if edge.at < after or edge.at > c.at:
                continue
            expansions += 1
            if expansions > cfg.max_cycle_expansions:
                raise _Bound()
            if edge.dst == c.sender:
                best = path + [edge]
                return
            if edge.dst in seen:
                continue
            seen.add(edge.dst)
            dfs(edge.dst, edge.at, path + [edge], seen)
            seen.discard(edge.dst)
            if best is not None:
                return

    dfs(c.receiver, g.window_start, [], {c.receiver, c.sender})
    if best is None:
        return None
    loop = [c.sender, c.receiver] + [e.dst for e in best[:-1]]
    return RiskSignal(
        detector="cycle",
        score=0.9,
        reason_code="CYCLE_DETECTED",
        detail=f"payment closes a {len(loop)}-account loop of settled transfers",
        agent_ids=tuple(loop),
        transfer_ids=tuple(e.transfer_id for e in best),
    )


def detect_fan_out(g: TemporalMultigraph, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    since = c.at - cfg.fan_window
    edges = g.outgoing(c.sender, since)
    receivers = {e.dst for e in edges} | {c.receiver}
    if len(receivers) < cfg.fan_threshold:
        return None
    return RiskSignal(
        detector="fan_out",
        score=min(0.4 + 0.05 * (len(receivers) - cfg.fan_threshold), 0.8),
        reason_code="FAN_OUT",
        detail=f"sender paid {len(receivers)} distinct accounts within {cfg.fan_window}",
        agent_ids=tuple(sorted(receivers | {c.sender})),
        transfer_ids=tuple(e.transfer_id for e in edges),
    )


def detect_fan_in(g: TemporalMultigraph, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    since = c.at - cfg.fan_window
    edges = g.incoming(c.receiver, since)
    senders = {e.src for e in edges} | {c.sender}
    if len(senders) < cfg.fan_threshold:
        return None
    return RiskSignal(
        detector="fan_in",
        score=min(0.4 + 0.05 * (len(senders) - cfg.fan_threshold), 0.8),
        reason_code="FAN_IN",
        detail=f"receiver was paid by {len(senders)} distinct accounts within {cfg.fan_window}",
        agent_ids=tuple(sorted(senders | {c.receiver})),
        transfer_ids=tuple(e.transfer_id for e in edges),
    )


def detect_velocity(g: TemporalMultigraph, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    edges = g.outgoing(c.sender, c.at - cfg.velocity_window)
    count = len(edges) + 1
    if count < cfg.velocity_threshold:
        return None
    return RiskSignal(
        detector="velocity",
        score=min(0.35 + 0.05 * (count - cfg.velocity_threshold), 0.7),
        reason_code="VELOCITY",
        detail=f"{count} outgoing payments within {cfg.velocity_window}",
        agent_ids=(c.sender,),
        transfer_ids=tuple(e.transfer_id for e in edges),
    )


def detect_rapid_movement(g: TemporalMultigraph, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    """Pass-through: funds received shortly before are forwarded on."""
    recent_in = g.incoming(c.sender, c.at - cfg.rapid_window)
    if not recent_in:
        return None
    received = sum(e.amount_cents for e in recent_in)
    if received <= 0 or c.amount_cents < cfg.rapid_ratio * received:
        return None
    return RiskSignal(
        detector="rapid_movement",
        score=0.55,
        reason_code="RAPID_MOVEMENT",
        detail=f"forwards {c.amount_cents} of {received} cents received within {cfg.rapid_window}",
        agent_ids=tuple(sorted({e.src for e in recent_in} | {c.sender, c.receiver})),
        transfer_ids=tuple(e.transfer_id for e in recent_in),
    )


def detect_repeated_violations(uow: Any, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    since, until = iso(c.at - cfg.violation_window), iso(c.at)
    rows = uow.find(
        "violations",
        lambda d: d["account_id"] == c.sender and since <= d["recorded_at"] <= until,
    )
    if len(rows) < cfg.violation_threshold:
        return None
    return RiskSignal(
        detector="repeated_violations",
        score=0.5,
        reason_code="REPEATED_VIOLATIONS",
        detail=f"{len(rows)} policy violations within {cfg.violation_window}",
        agent_ids=(c.sender,),
    )


def detect_flagged_relationship(uow: Any, c: Candidate, cfg: DetectorConfig) -> Optional[RiskSignal]:
    hits = [
        uow.get("flagged_relationships", key)
        for key in (f"{c.sender}->{c.receiver}", f"{c.receiver}->{c.sender}")
    ]
    until = iso(c.at)
    hits = [h for h in hits if h and h.get("active", True) and h["flagged_at"] <= until]
    if not hits:
        return None
    return RiskSignal(
        detector="flagged_relationship",
        score=0.7,
        reason_code="FLAGGED_RELATIONSHIP",
        detail="sender/receiver relationship was flagged by a reviewer or prior enforcement",
        agent_ids=(c.sender, c.receiver),
    )


GRAPH_DETECTORS: dict[str, Callable[[TemporalMultigraph, Candidate, DetectorConfig], Optional[RiskSignal]]] = {
    "cycle": detect_cycle,
    "fan_out": detect_fan_out,
    "fan_in": detect_fan_in,
    "velocity": detect_velocity,
    "rapid_movement": detect_rapid_movement,
}
STORE_DETECTORS: dict[str, Callable[[Any, Candidate, DetectorConfig], Optional[RiskSignal]]] = {
    "repeated_violations": detect_repeated_violations,
    "flagged_relationship": detect_flagged_relationship,
}


def run_detectors(
    uow: Any, graph: TemporalMultigraph, candidate: Candidate, cfg: DetectorConfig
) -> DetectorOutcome:
    out = DetectorOutcome()
    for name, fn in GRAPH_DETECTORS.items():
        try:
            sig = fn(graph, candidate, cfg)
        except _Bound:
            out.incomplete(f"{name}: search bound reached")
            continue
        except Exception as exc:  # a failing detector must not pass silently
            out.incomplete(f"{name}: {type(exc).__name__}")
            continue
        if sig:
            out.signals.append(sig)
    for name, fn in STORE_DETECTORS.items():
        try:
            sig = fn(uow, candidate, cfg)
        except Exception as exc:
            out.incomplete(f"{name}: {type(exc).__name__}")
            continue
        if sig:
            out.signals.append(sig)
    # The graph is fetched lazily, so truncation is only known once detectors have run.
    if graph.truncated:
        out.incomplete(f"graph truncated at {graph.max_edges} edges")
    return out
