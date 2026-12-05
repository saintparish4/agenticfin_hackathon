"""Shared, deterministic risk assessment of one payment at one point in time.

Used by the gateway (at decision time), by the run_detectors tool, and by
enforcement (independent re-verification). Same inputs give the same result.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from agentcircuit.contracts import PaymentRequest, RiskAssessment
from agentcircuit.risk_payment.detectors import Candidate, DetectorConfig, DetectorOutcome, run_detectors
from agentcircuit.risk_payment.graph import load_graph
from agentcircuit.risk_payment.scoring import ScoringConfig, score


def assess(
    uow: Any,
    request: PaymentRequest,
    *,
    payment_id: str,
    at: datetime,
    detector_cfg: DetectorConfig,
    scoring_cfg: ScoringConfig,
) -> tuple[DetectorOutcome, RiskAssessment]:
    graph = load_graph(uow, now=at, window=detector_cfg.graph_window, max_edges=detector_cfg.max_edges)
    candidate = Candidate(
        payment_id=payment_id,
        sender=request.sender_account_id,
        receiver=request.receiver_account_id,
        amount_cents=request.amount_cents,
        at=at,
    )
    outcome = run_detectors(uow, graph, candidate, detector_cfg)
    return outcome, score(outcome, scoring_cfg)
