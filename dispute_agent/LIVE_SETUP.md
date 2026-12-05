# Live integration checklist

The agent is complete and tested with protocol-compatible LLM and Cognee
simulators. Live mode intentionally fails closed unless both services are present.

## Cognee

Required environment values:

```bash
COGNEE_API_URL=https://tenant-889ff981-c7ef-46bc-8044-8d0376f867a6.gcp.cognee.ai
COGNEE_API_KEY=your-key
COGNEE_DATASET=agentcircuit-dispute-policies
```

Use the tenant-specific Cognee API host. The web dashboard URL
(`platform.cognee.ai`) is not the API URL.

Once reachable, ingest policies:

```bash
set -a; source dispute_agent/.env; set +a
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ingest_policies
```

## Claude

Required environment values:

```bash
DISPUTE_LLM_PROVIDER=anthropic
DISPUTE_LLM_MODEL=anthropic/claude-sonnet-5-5
ANTHROPIC_API_KEY=your-key
```

No custom base URL is required when calling Anthropic directly.

Install the live transport:

```bash
python3 -m pip install -e 'dispute_agent[live]'
```

## Verify both services

```bash
set -a; source dispute_agent/.env; set +a
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.verify_live
```

The command prints provider names and retrieved policy IDs. It never prints keys.

## Payment data

The existing `RiskPaymentService.dispute_handoff()` payload is supported by
`handoff.py`. The current handoff does not include authorization logs, ledger
reconciliation, or complete restriction evidence. The caller must supply those
read-only facts to `snapshot_from_handoff()`. If the dispute agent runs as a separate
service, this will require a read-only internal payment-data endpoint; if it runs in
the same process, a repository-backed `ReadOnlyCaseStore` adapter is enough.

