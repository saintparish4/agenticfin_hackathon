"""Heuristic risk scoring.

The score is a noisy-OR over detector signals. It is a heuristic, not a
calibrated probability. Incomplete analysis always holds the payment.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentcircuit.contracts import RiskAssessment
from agentcircuit.risk_payment.detectors import DetectorOutcome


@dataclass(frozen=True)
class ScoringConfig:
    hold_threshold: float = 0.5


def score(outcome: DetectorOutcome, cfg: ScoringConfig = ScoringConfig()) -> RiskAssessment:
    remaining = 1.0
    for sig in outcome.signals:
        remaining *= 1.0 - sig.score
    combined = round(1.0 - remaining, 6)
    hold = (not outcome.complete) or combined >= cfg.hold_threshold
    return RiskAssessment(
        score=combined,
        complete=outcome.complete,
        signals=tuple(outcome.signals),
        incomplete_reasons=tuple(outcome.incomplete_reasons),
        hold=hold,
    )
