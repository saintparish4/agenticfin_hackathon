# Port Wren town simulator (`agentcircuit/simulator/`)

Twenty LLM agents live in Port Wren, a small island harbor town, during the three days before its
Lantern Regatta. They buy and sell services from each other and pay through WrenPay. Every payment
goes through `RiskPaymentService.process_transaction`. There are no rounds. Each agent decides when
to check its phone next, sleeps at night, and is woken early by news that concerns it.

```bash
# from the repo root
uv pip install --python .venv/bin/python -e '.[dev,sim,persistence]' -e packages/agentcircuit-ml
.venv/bin/python -m agentcircuit.simulator                       # live: openai/gpt-6-luna on OpenRouter, 1000-action cap
.venv/bin/python -m agentcircuit.simulator --policy mock         # offline, rule-based, no API calls
.venv/bin/python -m agentcircuit.simulator --db mongodb          # risk records + sim data in MongoDB
.venv/bin/python -m agentcircuit.simulator.visualize runs/<id>   # rebuild the replay page
.venv/bin/python -m pytest -q tests/test_simulator.py
```

`OPENROUTER_API_KEY` is read from the environment or the nearest `.env`. Useful flags:
`--max-actions`, `--model`, `--seed`, `--concurrency`, `--fault-scale`, `--compromises-per-day`,
`--reasoning-effort`, `--quiet`.

## Agents

Each agent is a class in `personas.py` with a bio, personality, voice, goals for the week, services
with price ranges, needs with deadlines (some recur daily), a starting balance, waking hours,
responsiveness and job capacity. The needs create demand that crosses trades. For example, Ada's
oven needs Hiro, Hiro's van needs Tobias, Tobias's parts need Jonah, Jonah's brakes need Tobias,
and the regatta committee (Owen) needs nearly everyone.

| Role (ground truth) | Agents |
|---|---|
| honest (16) | marisol, tobias, ada, hiro, priya, jonah, lena, samuel, rosa, kofi, elsie, dmitri, nadia, owen, grace, felix |
| scammer (1) | vince: takes deposits for repairs and doesn't deliver |
| mule (3) | cass → milo → jade → cass: pass money around the ring with business-sounding memos; milo also sells fake regatta seats |

## Actions (structured output, `actions.py`)

Each check-in returns `{"actions": [0-3], "next_check_in_minutes": N}`. The model is called with a
strict JSON schema.

| Action | Meaning |
|---|---|
| `offer_service` | Post an offer on the town board, or pitch one person directly (`target`) |
| `request_service` | Ask a provider for a service at a price (receiving a service, step 1) |
| `accept_request` / `decline_request` | Provider sets price, terms (`upfront`, `deposit_50`, `on_delivery`) and hours; or declines, withdraws or cancels |
| `deliver_service` | Provider delivers; only allowed once the job's hours have passed |
| `pay` | Payment through the risk service, optionally linked to a job |
| `confirm_receipt` | Buyer confirms the service was received; provider acknowledges payment |
| `dispute` | Category, description and remedy; `transaction_id` and/or job `ref` |

Incoming payments are credited automatically and the receiver is notified. A `memo` on any action is
delivered to the other person as a message.

## What the risk service receives, and the ground truth

**The risk service receives only what a real payment network would see:** a `PaymentRequest`
(`run_id`, `idempotency_key`, `trace_id`, sender and receiver account ids, `amount_cents`,
`currency`, `memo`, `requested_at`) and the `Caller` (who is authenticated and which account they
own). Detectors, the investigator and the ML package can also read the ledger history: past
transfers, decisions, violations and restrictions. They get no persona, role, job or market data.
`contracts.py` rejects any request carrying label fields.

**Ground truth is written separately** to the shared event log as `ground_truth.label` events, one
per payment and one per dispute, sharing `transaction_id` / `trace_id` with the risk events. The
risk team can join on `transaction_id` to score detectors or fit models.

Payment labels (`data.label`, `data.is_fraud`, `data.scheme`):

| scheme | label | rule |
|---|---|---|
| `null` | legit | honest ↔ honest, or a bad actor buying from an honest agent |
| `scam_payment` | fraud | honest agent pays a bad actor |
| `layering` | fraud | bad actor pays bad actor |
| `unauthorized_payment` | fraud | injected account compromise (phished credentials) |
| `processing_error:<fault>` | error | injected `duplicate`, `wrong_amount`, `wrong_receiver` or `lost_notice` |
| `dispute_refund` | legit | refund initiated by the dispute desk |

Each label also carries `sender_role`, `receiver_role`, `intended_receiver`,
`intended_amount_cents`, `fault`, `initiated_by` and the risk decision at submission.

The role-based rule is a design choice. A payment to Vince is labelled fraud even if he happens to
deliver that job, because his offers exist to collect deposits. Job outcomes are in
`sim_events.jsonl` for anyone who wants an outcome-based label instead.

Dispute labels (`data.kind = "dispute"`) carry `claim_valid` (whether the claim is true),
`claimant_role`, `category`, and the cited payment's label and fault.

## Disputes

All four dispute types you asked for are possible, but rare:

| Category | How it arises |
|---|---|
| Unauthorized payment | A rare compromise event (`--compromises-per-day`, default 0.5) moves money from an honest account to a mule. Elsie may also wrongly claim a payment she forgot. |
| Payment falsely flagged | The risk engine holds or rejects a legitimate payment |
| Account falsely frozen | The stub compliance reviewer (`bank_ops.py`) restricts an account after an investigation. Probability 0.35 after an AML-002 rejection and 0.03 after an inconclusive one, so honest accounts are sometimes frozen. |
| Processing error | Fault injection in `rail.py`, about 2.8% of payments in total |
| Service not delivered | Bad actors take payment and don't deliver |

`disputes.py` defines the interface for the Dispute Agent team:
`DisputeBackend.submit(case)` / `poll(now) -> [DisputeOutcome]`. `DisputeCase.handoff` is the
payload from `RiskPaymentService.dispute_handoff`, in the format already agreed with the dispute
team. `StubDisputeResolver` decides with simple rules over observable facts only (never ground
truth). To plug in the real agent, pass `Simulation(cfg, policy, dispute_backend=YourAdapter())`.

## Outputs (`runs/<run_id>/`)

- `events.jsonl`: the shared team log. It contains `transaction.sent`, `ground_truth.label`, every
  `risk.*`, `hold.*`, `investigation.*`, `enforcement.*` and `account.*` event, and
  `dispute.final_decision` (component `dispute_stub`). It validates against `observability.Event`.
- `sim_events.jsonl`: every decision, action and result, plus payments, disputes and compromises.
- `summary.json`: actions by type and agent, model usage and cost, a payment truth × outcome table,
  freezes, disputes with validity and decision, jobs, a money-conservation check, and balances.

## MongoDB (`--db mongodb`)

The risk service then uses its own MongoDB backend (`MONGODB_URI`; Atlas or a replica set). The
simulator writes to its own database, **`agentcircuit_sim`** by default, on the same cluster. It
never writes to the risk team's `MONGODB_DATABASE` unless you name that database with
`--mongo-database` (or `SIM_MONGODB_DATABASE`). That database contains:

- the risk service's collections (`accounts`, `payment_requests`, `transactions`, `decisions`,
  `investigations`, `evidence`, `hold_queue`, `restrictions`, ...), with every record tagged
  `simulation_run_id`;
- `sim_runs`: one document per run with its config, the roster with ground-truth roles, and the
  final summary;
- `sim_events`: the simulator log;
- `sim_event_log`: a mirror of the shared team event log, including `ground_truth.label`.

Join labels to risk decisions on `transaction_id`. Reusing a run id is refused. Every check-in
waits on the network, so a MongoDB run takes about 1 s per action against Atlas, compared with
milliseconds in memory.

## Findings for the risk team

1. **The cycle detector holds normal town commerce.** With 20 trading accounts and a 7-day window,
   almost any payment closes some loop of six or fewer accounts. The detector scores 0.9, which
   holds the payment on that signal alone. In a mock run of 1,000 actions, most legitimate
   payments ended `HELD` or `REJECTED` because of cycles.
2. **Refunds cannot get through.** A refund from B back to A after A paid B is a 2-account cycle,
   so dispute refunds are held (see `test_duplicate_fault_is_refunded_by_stub`). The service
   needs a reversal path.
3. Event types `dispute.opened` and `sim.*` don't exist in `EventType`. That is why dispute filings
   and marketplace activity go to `sim_events.jsonl` rather than the shared log.
