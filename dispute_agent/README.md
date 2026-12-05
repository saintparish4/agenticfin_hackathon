# Standalone Dispute Agent

An evidence-grounded dispute investigator for the four AgentCircuit dispute types.
It is isolated from the existing risk/payment package and produces recommendations
only.

## Run the simulations

From the repository root:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.simulator
```

Run the tests:

```bash
PYTHONPATH=dispute_agent/src python3 -m pytest dispute_agent/tests -q
```

## Live Claude

The simulations use a protocol-compatible LLM simulator, so no credentials are
required. A configured LLM is mandatory for a live run. Install the `live` extra
and configure Claude through LiteLLM:

```bash
pip install -e 'dispute_agent[live]'
export DISPUTE_LLM_PROVIDER='anthropic'
export DISPUTE_LLM_MODEL='anthropic/claude-sonnet-5-5'
export ANTHROPIC_API_KEY='...'
```

The live model is still read-only. Final recommendations are produced by the same
deterministic decision engine.

## Cognee

The offline tests use a protocol-compatible Cognee simulator over the policy source
file. Cognee is mandatory for a live run; there is no local production fallback.
To ingest the policy file into Cognee:

```bash
export COGNEE_API_URL='http://localhost:8000'
export COGNEE_API_KEY=''
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ingest_policies
```

Cognee is policy memory only. Transaction and ledger facts always come from the
case store/payment system.

See [`LIVE_SETUP.md`](LIVE_SETUP.md) for the exact Cognee/Claude variables and the
combined live verification command.

## Ragas dataset

Export all simulated cases in Ragas-ready JSONL format:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ragas_export
```

