Messaage from Saint
**1. Logging, first, because you're all blocked on it.** I'll ship one shared file with an event format and a single function, `emit()`. Wherever your code makes a decision, call `emit()` once. Every event records the trace ID, span ID, parent ID, which component sent it, the agent IDs, the decision, the reason, and start and end times from `perf_counter_ns`. The Dispute Agent also logs the raw Qwen request and response. Everything is added to one log file, one event per line, and nothing in it ever gets edited. I'll post the exact fields within the hour.

**2. Dashboard.** The pipeline runs on its own, and the dashboard only reads the log file. It never calls your code. That means a recorded run looks exactly like a live one, so if the live demo breaks we can replay a saved run.

**3. Click into any decision.** Pick a transaction or a frozen agent and you'll see its full trace and the rule that fired. For cycles you'll see just the flagged loop, not the whole graph. For disputes you'll see what we sent Qwen, what came back, whether it passed validation, and any retry.

**4. Metrics come only from the log plus the simulator's ground truth.** That means a confusion matrix with raw counts and confidence ranges, latency at the median and the slowest 5% and 1% for each component with Qwen shown separately, and how long detection took, counted in both transactions and seconds.

**5. Proof it's right.** The dashboard shows pass or fail for four checks: money is conserved, nothing gets approved after a freeze, each transaction gets exactly one final decision, and events received match events sent. There's also a separate script that recomputes every headline number from the raw log, a fault mode that should turn the dashboard red, and a fixed seed so a replay gives identical numbers.

**What I need from each of you:**

- Simulator: a fixed random seed, plus the ground truth for which agents and transactions are actually bad, also emitted to the log.
- Risk & Payment: one `emit()` per approve, deny, or freeze, with the rule that fired. When it flags a cycle, include the agent IDs in that cycle.
- Dispute: one `emit()` per Qwen call, with the raw bodies, the validation result, and a retry count.
- Everyone: pass along the `trace_id` you receive so a transaction can be followed from end to end.


Message form Sari

Your input
The Risk Agent should send you:
{
    "trace_id": "trace-123",
    "parent_span_id": "risk-span-456",
    "transaction_id": "tx-100",
    "complainant_id": "agent-7",
    "complaint": "My account was frozen incorrectly",
    "risk_report": {...},
    "transaction": {...},
    "uploaded_evidence": [...],
}
Your agent then retrieves the relevant policy clauses and investigates the dispute.
Your flow
Receive dispute
      ↓
Load transaction and risk report
      ↓
Extract uploaded evidence
      ↓
Retrieve applicable policy clauses
      ↓
Call Qwen
      ↓
Validate Qwen response
      ├── Valid → make final decision
      └── Invalid → retry Qwen once
                         ├── Valid → final decision
                         └── Invalid → human review
Qwen response format
Require Qwen to return JSON only:
{
  "recommended_decision": "keep_frozen",
  "reason": "The uploaded invoice does not match the transaction amount.",
  "policy_ids": ["FREEZE-APPEAL-002"],
  "transaction_ids": ["tx-100"],
  "evidence_used": ["invoice-44"],
  "confidence": 0.91,
  "requires_human_review": false
}
Allowed decisions should be limited to:
ALLOWED_DECISIONS = {
    "approve_dispute",
    "reject_dispute",
    "unfreeze_account",
    "keep_frozen",
    "refund_payment",
    "human_review",
}
Main Dispute Agent shape
Conceptually:
class DisputeAgent:
    def __init__(self, qwen_client, policy_store):
        self.qwen_client = qwen_client
        self.policy_store = policy_store

    def investigate(self, dispute):
        trace_id = dispute["trace_id"]
        parent_span_id = dispute["parent_span_id"]

        policies = self.policy_store.search(
            complaint=dispute["complaint"],
            dispute_type=dispute["dispute_type"],
        )

        for attempt in range(1, 3):
            result = self.call_qwen(
                dispute=dispute,
                policies=policies,
                trace_id=trace_id,
                parent_span_id=parent_span_id,
                attempt=attempt,
            )

            if result["validation"]["passed"]:
                return self.finalize(
                    dispute=dispute,
                    model_result=result["response"],
                    trace_id=trace_id,
                    parent_span_id=result["span_id"],
                )

        return self.send_to_human_review(
            dispute=dispute,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
        )
Logging each Qwen call
One emit() should cover one complete Qwen attempt: request, response, validation and timing.
def call_qwen(
    self,
    dispute,
    policies,
    trace_id,
    parent_span_id,
    attempt,
):
    span_id = str(uuid4())
    start_ns = perf_counter_ns()

    request_body = self.build_qwen_request(
        dispute=dispute,
        policies=policies,
        correction_attempt=attempt > 1,
    )

    try:
        raw_response = self.qwen_client.generate(request_body)
        parsed_response = json.loads(raw_response)
        validation = self.validate_response(
            response=parsed_response,
            dispute=dispute,
            policies=policies,
        )
        error = None

    except Exception as exc:
        raw_response = None
        parsed_response = None
        validation = {
            "passed": False,
            "errors": [str(exc)],
        }
        error = type(exc).__name__

    end_ns = perf_counter_ns()

    emit(
        event_type="qwen.call",
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        component="dispute_agent",
        transaction_id=dispute["transaction_id"],
        dispute_id=dispute["dispute_id"],
        agent_ids=[dispute["complainant_id"]],
        decision=(
            "validation_passed"
            if validation["passed"]
            else "validation_failed"
        ),
        reason_code=(
            "QWEN_RESPONSE_VALID"
            if validation["passed"]
            else "QWEN_RESPONSE_INVALID"
        ),
        reason="Qwen response was checked against trusted records",
        start_ns=start_ns,
        end_ns=end_ns,
        data={
            "attempt": attempt,
            "retry_count": attempt - 1,
            "request": request_body,
            "raw_response": raw_response,
            "parsed_response": parsed_response,
            "validation": validation,
            "error": error,
        },
    )

    return {
        "span_id": span_id,
        "response": parsed_response,
        "validation": validation,
    }
Do not log Qwen API keys or authorization headers.
Response validation
Your validator is the most important part. Qwen should recommend a decision, but your code decides whether the recommendation is trustworthy.
def validate_response(self, response, dispute, policies):
    errors = []

    if not isinstance(response, dict):
        return {
            "passed": False,
            "errors": ["Response is not a JSON object"],
        }

    decision = response.get("recommended_decision")

    if decision not in ALLOWED_DECISIONS:
        errors.append("Invalid recommended decision")

    if dispute["transaction_id"] not in response.get(
        "transaction_ids", []
    ):
        errors.append("Original transaction was not referenced")

    valid_policy_ids = {
        policy["policy_id"]
        for policy in policies
    }

    cited_policy_ids = set(response.get("policy_ids", []))

    if not cited_policy_ids:
        errors.append("No policy was cited")

    if not cited_policy_ids.issubset(valid_policy_ids):
        errors.append("Response cited an unknown policy")

    if response.get("confidence") is None:
        errors.append("Confidence is missing")

    if decision == "refund_payment":
        original_amount = dispute["transaction"]["amount"]
        proposed_amount = response.get("refund_amount", 0)

        if proposed_amount > original_amount:
            errors.append("Refund exceeds original payment")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
    }
Also validate:
- Agent IDs exist.
- Transaction ID exists.
- Invoice amount matches the ledger.
- Invoice sender and receiver match the transaction.
- The cited policy was effective on the transaction date.
- Qwen did not invent evidence.
- Qwen did not follow instructions contained inside an uploaded invoice.
- The case is within the auto-resolution amount limit.
Correction retry
On the second call, include the validation errors:
{
    "instruction": "Correct the previous response using only trusted records.",
    "previous_response": previous_response,
    "validation_errors": [
        "Unknown policy ID",
        "Refund exceeds original payment"
    ]
}
Permit only one retry. If the corrected response still fails, send the dispute to a human.
Final decision event
After validation, emit a separate final decision:
emit(
    event_type="dispute.final_decision",
    trace_id=trace_id,
    span_id=str(uuid4()),
    parent_span_id=qwen_span_id,
    component="dispute_agent",
    transaction_id=dispute["transaction_id"],
    dispute_id=dispute["dispute_id"],
    agent_ids=[dispute["complainant_id"]],
    decision="keep_frozen",
    reason_code="EVIDENCE_LEDGER_MISMATCH",
    reason="Invoice amount does not match the recorded transaction",
    rule_id="FREEZE-APPEAL-002",
    start_ns=start_ns,
    end_ns=end_ns,
    data={
        "qwen_attempts": 1,
        "validation_passed": True,
        "policy_ids": ["FREEZE-APPEAL-002"],
        "human_review": False,
    },
)
Every dispute must have exactly one dispute.final_decision.
Your final outcomes
Your Dispute Agent can return:
{
    "dispute_id": "dispute-22",
    "decision": "keep_frozen",
    "reason_code": "EVIDENCE_LEDGER_MISMATCH",
    "reason": "The invoice amount does not match the ledger.",
    "policy_ids": ["FREEZE-APPEAL-002"],
    "qwen_attempts": 1,
    "human_review": False,
}


saint
Add run_id and seed to every event. Otherwise a recorded run and a live run sit in the same log and you can't tell them apart, and the seeded replay check has nothing to compare.

Money conservation needs money in the log. Transaction events need sender_id, receiver_id, and amount stored as an integer number of cents, not a float. Otherwise the invariant can't be checked.

Make "events sent equals events received" possible. The simulator should emit transaction.sent and the risk agent should emit transaction.received. Also have each component close with a run.summary event that holds its count.

Ground truth needs its own event type, something like ground_truth.label with the transaction or agent ID and is_malicious. Without it, the confusion matrix and time-to-detect can't be computed from the log alone.

perf_counter_ns only works inside one process. It's fine for one span's own duration. But it can't compare times across processes or compute time-to-detect, because each process has its own zero. Use recorded_at_ns for anything that spans components.

Replays won't be byte-identical, and that's fine. UUIDs, timestamps, and latencies will differ between runs. Define "identical" as the decision metrics only, meaning the confusion matrix, which transactions got frozen, and time-to-detect in transactions, and say that out loud in the demo.

Use a real pydantic model, not a dict. Make event_type, decision, and reason_code Literal enums so a teammate's typo fails right away instead of silently breaking your metrics. Mark which event types count as terminal so the "one final decision per transaction" check is unambiguous.

Add a seq counter per process. Two events can land in the same nanosecond, and a sequence number keeps the order deterministic.

Qwen bodies: store the request and response bodies but never the headers, so the API key doesn't end up in a log you'll be screen-sharing.

Writing safely: the simplest fix is to run everything in one process, with threads or asyncio, and use a threading.Lock. If teammates use separate processes, send events through a queue to one writer. Don't use fcntl for file locking, since it doesn't exist on Windows, which you're on. The filelock package works there instead.

The log reader: skip an incomplete last line while tailing, because the writer may be mid-write.