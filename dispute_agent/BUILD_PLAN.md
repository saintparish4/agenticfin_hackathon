# Dispute Agent build plan

This package is intentionally separate from `agentcircuit`. It accepts a read-only
handoff payload and returns a recommendation. It never writes to the payment ledger
or changes an account.

## Supported dispute types

1. `UNAUTHORIZED_PAYMENT`
2. `FALSELY_FLAGGED_PAYMENT`
3. `FALSELY_FROZEN_ACCOUNT`
4. `PROCESSING_ERROR`
5. `SERVICE_NOT_DELIVERED`

## Flow

```text
handoff payload
    -> validate caller and payment
    -> Qwen requests read-only tools
    -> tools collect payment, account, ledger, risk and service-delivery evidence
    -> policy search through Cognee
    -> Qwen produces a cited JSON analysis
    -> deterministic confidence calculation
    -> deterministic decision rules
    -> APPROVE or REJECT recommendation
```

The LLM explains and organizes evidence. Python rules make the final recommendation.
Any real refund, account recovery, or ledger correction must be executed by an
authorized service outside this package.

## Components

- `contracts.py`: strict request, evidence, analysis and decision schemas.
- `handoff.py`: adapter for the existing `RiskPaymentService.dispute_handoff` payload.
- `store.py`: read-only case data source used by tools.
- `tools.py`: scoped, read-only investigator tools.
- `model.py`: required LiteLLM provider plus a protocol-compatible test simulator.
- `policy.py`: required Cognee client plus a protocol-compatible test simulator.
- `workflow.py`: LangGraph tool-calling workflow.
- `scoring.py`: deterministic confidence calculation.
- `decision.py`: deterministic approve/reject/review rules.
- `simulator.py`: runs the scenario catalog.
- `scenarios/scenarios.json`: test cases for all five dispute types.

## Safety rules

- The LLM cannot mutate accounts, payments or the ledger.
- Tool arguments are validated and scoped to the current payment.
- A report may cite only evidence and policies returned by tools.
- Missing, unverified or conflicting facts fail closed to rejection.
- There is no human-review or escalation outcome.
- Confidence measures certainty in the evidence, not the probability that the
  customer is honest.
- Ragas is an offline evaluation tool; it is not used to approve live disputes.
- Production startup fails closed when Qwen or Cognee configuration is missing.

