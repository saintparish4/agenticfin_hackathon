"""Invariant checks: properties that must hold in ANY correct run, whatever the metrics say.

Each check returns PASS (True), FAIL (False) or PENDING (None). PENDING exists
because the same code judges a live run: a transaction sent but not yet
decided is in flight, not lost, until run_end says the run is over. Evidence
that can never become legal (a second decision, an approval after a freeze)
fails immediately, even mid-run.

These have one implementation, not two. What proves them is fault injection:
obs/faults.py breaks the log on purpose and tests/test_invariants.py pins
exactly which checks go red for each fault.

"After a freeze" is judged on timestamps, so it assumes one process (see
events.py). A frozen agent may neither send nor receive.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import NamedTuple

from obs.events import Event

EPS = 0.005  # half a cent: amounts may be floats in the real pipeline


class Check(NamedTuple):
    name: str
    ok: bool | None
    detail: str
    offenders: list[str]  # transaction ids worth opening in the provenance view


def _verdict(name: str, hard: list[str], in_flight: list[str], done: bool, unit: str) -> Check:
    bad = hard + (in_flight if done else [])
    if bad:
        return Check(name, False, f"{len(bad)} {unit}: {', '.join(bad[:5])}", bad)
    if in_flight:
        return Check(name, None, f"{len(in_flight)} in flight", [])
    return Check(name, True, "", [])


def money_conserved(events: list[Event], sent: dict[str, Event], decisions: dict[str, list[Event]]) -> Check:
    name = "money conserved"
    start = next((e.attrs.get("balances") for e in events if e.kind == "run_start"), None)
    end = next((e.attrs.get("balances") for e in events if e.kind == "run_end"), None)
    if start is None or end is None:
        return Check(name, None, "needs balances on run_start and run_end", [])
    ledger = defaultdict(float, start)
    for tx, ds in decisions.items():
        if ds[0].decision == "approve" and tx in sent:
            ledger[sent[tx].src] -= sent[tx].amount
            ledger[sent[tx].dst] += sent[tx].amount
    drift = sum(end.values()) - sum(start.values())
    off = sorted(a for a in set(ledger) | set(end) if abs(ledger[a] - end.get(a, 0)) > EPS)
    detail = f"total drift {drift:+.2f}; {len(off)} balances differ from the replayed ledger"
    return Check(name, not off and abs(drift) <= EPS, detail + (f": {', '.join(off[:5])}" if off else ""), [])


def no_approval_after_freeze(events: list[Event], sent: dict[str, Event], decisions: dict[str, list[Event]]) -> Check:
    frozen_at: dict[str, int] = {}
    for e in events:
        if e.kind == "freeze":
            for a in e.agents:
                frozen_at[a] = min(frozen_at.get(a, e.t_start_ns), e.t_start_ns)
    bad = []
    for tx, ds in decisions.items():
        who = sent.get(tx, ds[0])
        for d in ds:
            after = any(d.t_start_ns >= frozen_at.get(a, d.t_start_ns + 1) for a in (who.src, who.dst))
            if d.decision == "approve" and after:
                bad.append(tx)
    return _verdict("no approvals after a freeze", bad, [], True, "approved for a frozen agent")


def one_terminal_decision(sent: dict[str, Event], decisions: dict[str, list[Event]], done: bool) -> Check:
    hard = [tx for tx, ds in decisions.items() if len(ds) > 1 or tx not in sent]
    missing = [tx for tx in sent if tx not in decisions]
    return _verdict("one terminal decision per transaction", hard, missing, done, "with 0, 2+ or orphan decisions")


def received_equals_sent(events: list[Event], sent: dict[str, Event], done: bool) -> Check:
    got = Counter(e.tx_id for e in events if e.kind == "tx_received")
    hard = [tx for tx, n in got.items() if n > 1 or tx not in sent]
    missing = [tx for tx in sent if tx not in got]
    return _verdict("events received equal events sent", hard, missing, done, "sent/received mismatches")


def cycles_are_real(events: list[Event]) -> Check:
    first_sent: dict[tuple, int] = {}
    for e in events:
        if e.kind == "tx_sent":
            first_sent.setdefault((e.src, e.dst), e.t_start_ns)
    bad = []
    for e in events:
        if e.kind == "cycle_detected":
            hops = zip(e.agents, e.agents[1:] + e.agents[:1])
            if any(first_sent.get(hop, e.t_end_ns + 1) > e.t_end_ns for hop in hops):
                bad.append(e.tx_id or e.trace_id)
    return _verdict("every flagged cycle is backed by logged transactions", bad, [], True, "cycles with a missing edge")


def log_integrity(events: list[Event]) -> Check:
    errors = [e for e in events if e.kind == "obs_error"]
    gaps, expected = 0, {}
    for e in events:
        if e.pid >= 0:
            gaps += e.seq != expected.get(e.pid, 0)
            expected[e.pid] = e.seq + 1
    ok = not errors and not gaps
    detail = "" if ok else f"{len(errors)} malformed events, {gaps} seq gaps"
    return Check("log is complete and well-formed", ok, detail, [e.trace_id for e in errors if e.trace_id != "?"])


def check_all(events: list[Event]) -> list[Check]:
    done = any(e.kind == "run_end" for e in events)
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    decisions: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        if e.kind == "tx_decision":
            decisions[e.tx_id].append(e)
    return [
        money_conserved(events, sent, decisions),
        no_approval_after_freeze(events, sent, decisions),
        one_terminal_decision(sent, decisions, done),
        received_equals_sent(events, sent, done),
        cycles_are_real(events),
        log_integrity(events),
    ]


if __name__ == "__main__":
    import sys

    from obs.events import read_events

    results = check_all(read_events(sys.argv[1]))
    for c in results:
        print({True: "PASS", False: "FAIL", None: "PEND"}[c.ok], c.name, c.detail, sep="  ")
    sys.exit(any(c.ok is False for c in results))
