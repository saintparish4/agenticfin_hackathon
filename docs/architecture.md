# AgentCircuit risk section: architecture

```
 Simulator (Saint's team)                         Dispute Agent (Sari's team)
   transaction.sent, ground_truth.label              ▲ dispute_handoff() payload
          │                                          │ (trace_id, risk_report, transaction)
          ▼                                          │
┌──────────────────────────────────────────────────────────────────────────────┐
│ RiskPaymentService (gateway.py)  ◄── only mutation boundary                  │
│   process_transaction(request, *, caller)                                    │
│   review_held_payment · restrict_account · recover_account · flag_relationship│
└──────┬───────────────────────────────────────────────────────────────────────┘
       │ 1. contracts.py: strict Pydantic (integer cents, UTC, extra=forbid, no sim labels)
       │ 2. Caller check: run match + sender ownership
       │    idempotency: run-scoped, bound to request fingerprint
       ▼
┌─────────────────────── ONE repository.atomic(run, operation) ───────────────┐
│ 3. policy.py        funds · ACTIVE · currency · per-payment · daily limits   │
│        │ violation ───────────────────────────► REJECTED / NOT_EXECUTED      │
│        ▼                                                                     │
│ 4. graph.py + detectors.py + scoring.py                                      │
│    bounded temporal multigraph (settled transfers only)                      │
│    cycle · fan-in/out · velocity · rapid movement · violations · flagged     │
│    noisy-OR heuristic; incomplete analysis ⇒ hold                            │
│        │ low risk                           │ elevated / incomplete          │
│        ▼                                    ▼                                │
│ 5. ledger.py                         hold: decision HELD + investigation +   │
│    re-check policy, debit, credit,   hold_queue entry. NO debit.             │
│    transaction, decision, idempotency                                        │
│    ► APPROVED / EXECUTED             ► HELD / NOT_EXECUTED (investigation_id)│
│    (no external calls on this path)                                          │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │ rollback on any failure
                                   ▼
┌───────────────── Repository (shared/repository.py, database.py) ────────────┐
│ InMemoryRepository (dev/test only)   MongoRepository (replica set / Atlas)   │
│   per-run lock                         run fence: $inc simulation_runs.version│
│                                        snapshot read → pure op → diff write   │
│                                        majority, max_commit_time_ms=5000     │
│ docs: {simulation_run_id, record_id, data}; unique idempotency indexes       │
│ DB failure ⇒ ServiceError. Never falls back to memory.                       │
└──────────────────────────────────────────────────────────────────────────────┘

         HELD payments (async, outside the payment transaction)
┌──────────────────────────────────────────────────────────────────────────────┐
│ worker (worker.py, scripts/worker.py)                                        │
│   claim lease (own atomic, closed before model call)                         │
│        ▼                                                                     │
│ Investigator (workflow.py) LangGraph StateGraph                              │
│   model ⇄ tools loop → validate (1 correction) → finalize                    │
│   budgets: steps / model calls / tool calls / tokens / time                  │
│   checkpoint after every node: MemorySaver | MongoDBSaver (TTL)              │
│     │                │                                                       │
│     ▼                ▼                                                       │
│  model_provider   tools/registry.py + tools.toml (read-only, validated,      │
│  LiteLLM live |     run-scoped, bounded; FUNCTIONS map, no import paths)     │
│  mock offline       ├ get_payment · get_account_activity · run_detectors     │
│                     ├ get_policy                                             │
│                     ├ ml_fraud_score · ml_similar_accounts ─► packages/      │
│                     │    (RF/MLP/GNN, exact cosine; UNVERIFIED)  agentcircuit-ml│
│                     ├ public_name_lookup ─► integrations/nimble.py (UNVERIFIED)│
│                     └ code mode ─► integrations/sandbox.py                   │
│                          opt-in; Deno + Pyodide; bridge → registry; fail-closed│
│        ▼                                                                     │
│ reports.py: findings must cite issued evidence + catalog policies            │
│   ENFORCEMENT: 2 independent VERIFIED internal patterns + deterministic      │
│   re-assessment ⇒ AML-002 narrow REJECT. Otherwise stays HELD.               │
│   finalize re-enters atomic and checks the lease (STALE_INVESTIGATION_WORKER)│
└──────────────────────────────────────────────────────────────────────────────┘

         Humans: reviewer/admin → MAINTAIN_HOLD | REJECT (never release)
                 restriction needs explicit action (AML-003)
                 recovery needs evidence attesting current restriction (REC-001)

         Observability (shared/observability.py)
   emit() per decision/node → append-only JSONL (filelock) → UI trace + dashboard
   run_id, seed, seq, recorded_at_ns, trace_id; credentials redacted; no prompts
   UI reads the log only; it never calls the model on refresh
```

## Trust boundaries

| Layer | Role | Can change money or state? |
|---|---|---|
| Policy, ledger, detectors, AML-002 | Deterministic enforcement | Yes, only through `atomic` |
| Model, ML scores, similarity, Nimble | Advisory (UNVERIFIED) | No |
| Held payment | Reviewer or AML-002 can only reject it | Never released by timeout, model or recovery |

## Verification status

- Tested: the offline suite (59 passed) and the live MongoDB tests (9 passed, run against the test database).
- Not tested live: LiteLLM, Nimble, and the MongoDBSaver investigator resume path with a real model.
- Deno is the only code-mode provider. Archil is a noted possibility only (not implemented or verified).
