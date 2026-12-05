from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from dispute_agent.contracts import Decision, DisputeType, ToolCall


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResponse:
    content: Optional[str]
    tool_calls: tuple[ToolCall, ...] = ()
    total_tokens: int = 0


class LLMProvider(Protocol):
    name: str

    def classify(self, request: dict[str, Any], *, timeout_s: float) -> DisputeType: ...

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, timeout_s: float
    ) -> LLMResponse: ...


class SimulatedLLMProvider:
    """Deterministic test double implementing the live tool-calling protocol."""

    name = "llm-simulator"

    def __init__(self) -> None:
        self.calls = 0
        self.requested_tools: list[str] = []

    def classify(self, request: dict[str, Any], *, timeout_s: float) -> DisputeType:
        del timeout_s
        self.calls += 1
        if request.get("claimed_type"):
            return DisputeType(request["claimed_type"])
        complaint = request.get("complaint", "").lower()
        if any(word in complaint for word in ("freeze", "frozen", "restricted")):
            return DisputeType.FALSELY_FROZEN_ACCOUNT
        if any(word in complaint for word in ("duplicate", "wrong amount", "not received", "processing")):
            return DisputeType.PROCESSING_ERROR
        if any(word in complaint for word in ("held", "flagged", "rejected")):
            return DisputeType.FALSELY_FLAGGED_PAYMENT
        return DisputeType.UNAUTHORIZED_PAYMENT

    @staticmethod
    def _request(messages: list[dict[str, Any]]) -> dict[str, Any]:
        for message in messages:
            if message.get("role") == "user":
                return json.loads(message["content"])
        raise LLMError("request message is missing")

    def complete(self, messages, tools, *, timeout_s: float) -> LLMResponse:
        del timeout_s
        self.calls += 1
        request = self._request(messages)
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if not tool_messages:
            payment_id = request["payment_id"]
            dispute_type = request["claimed_type"]
            calls = (
                ToolCall(call_id="llm-1", name="get_payment", arguments={"payment_id": payment_id}),
                ToolCall(call_id="llm-2", name="get_account_status", arguments={"payment_id": payment_id}),
                ToolCall(call_id="llm-3", name="verify_ledger", arguments={"payment_id": payment_id}),
                ToolCall(call_id="llm-4", name="get_risk_evidence", arguments={"payment_id": payment_id}),
                ToolCall(call_id="llm-5", name="get_uploaded_evidence", arguments={"payment_id": payment_id}),
                ToolCall(call_id="llm-6", name="search_policy", arguments={"dispute_type": dispute_type}),
            )
            self.requested_tools.extend(call.name for call in calls)
            return LLMResponse(content=None, tool_calls=calls, total_tokens=50)

        results = {m["name"]: json.loads(m["content"]) for m in tool_messages}
        kind = DisputeType(request["claimed_type"])
        recommendation = Decision.HUMAN_REVIEW
        if kind is DisputeType.UNAUTHORIZED_PAYMENT:
            auth = results["verify_ledger"]["data"]["authorization"]
            identity = results["verify_ledger"]["data"]["identity_verified"]
            if auth == "UNAUTHORIZED" and identity:
                recommendation = Decision.APPROVE
            elif auth == "AUTHORIZED":
                recommendation = Decision.REJECT
        elif kind is DisputeType.FALSELY_FLAGGED_PAYMENT:
            status = results["get_risk_evidence"]["data"]["assessment_status"]
            recommendation = (
                Decision.APPROVE if status == "INVALID"
                else Decision.REJECT if status == "VALID"
                else Decision.HUMAN_REVIEW
            )
        elif kind is DisputeType.FALSELY_FROZEN_ACCOUNT:
            account = results["get_account_status"]["data"]
            status = account["restriction_evidence_status"]
            if account["status"] != "RESTRICTED":
                recommendation = Decision.REJECT
            else:
                recommendation = (
                    Decision.APPROVE if status == "INVALID"
                    else Decision.REJECT if status == "VALID"
                    else Decision.HUMAN_REVIEW
                )
        elif kind is DisputeType.PROCESSING_ERROR:
            status = results["verify_ledger"]["data"]["status"]
            recommendation = (
                Decision.APPROVE if status == "CONFIRMED_ERROR"
                else Decision.REJECT if status == "MATCH"
                else Decision.HUMAN_REVIEW
            )

        evidence_ids = sorted({
            ev for result in results.values() for ev in result.get("evidence_ids", [])
        })
        policy_ids = sorted({
            pid for result in results.values() for pid in result.get("policy_ids", [])
        })
        facts = [
            f"ledger_status={results['verify_ledger']['data']['status']}",
            f"authorization={results['verify_ledger']['data']['authorization']}",
            f"account_status={results['get_account_status']['data']['status']}",
            f"risk_status={results['get_risk_evidence']['data']['assessment_status']}",
        ]
        report = {
            "dispute_type": kind.value,
            "summary": f"The LLM reviewed {len(evidence_ids)} internal evidence records and Cognee policy context.",
            "facts": facts,
            "evidence_ids": evidence_ids,
            "policy_ids": policy_ids,
            "recommendation": recommendation.value,
        }
        return LLMResponse(content=json.dumps(report), total_tokens=120)


class LiteLLMProvider:
    """Live Anthropic, OpenAI or Qwen provider through LiteLLM."""

    def __init__(self, provider: str, model: str, *, api_base: str = "") -> None:
        provider = provider.strip().lower()
        if provider not in {"anthropic", "openai", "qwen"}:
            raise LLMError("DISPUTE_LLM_PROVIDER must be anthropic, openai or qwen")
        if not model:
            raise LLMError("DISPUTE_LLM_MODEL is required")
        self.provider = provider
        self.model = model
        self.api_base = api_base
        self.name = f"{provider}:{model}"

    def classify(self, request: dict[str, Any], *, timeout_s: float) -> DisputeType:
        if request.get("claimed_type"):
            # The LLM still validates the supplied category instead of trusting UI text.
            allowed = [kind.value for kind in DisputeType]
        else:
            allowed = [kind.value for kind in DisputeType]
        prompt = {
            "role": "user",
            "content": json.dumps({
                "instruction": "Classify this dispute. Return JSON only with one field: dispute_type.",
                "allowed": allowed,
                "request": request,
            }),
        }
        response = self.complete(
            [{"role": "system", "content": "You are a payment-dispute classifier."}, prompt],
            [],
            timeout_s=timeout_s,
        )
        try:
            return DisputeType(json.loads(response.content or "{}")["dispute_type"])
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            raise LLMError(f"{self.provider} returned an invalid dispute classification") from exc

    def complete(self, messages, tools, *, timeout_s: float) -> LLMResponse:
        try:
            import litellm
        except ImportError as exc:
            raise LLMError("install the dispute-agent live extra for LiteLLM") from exc
        try:
            kwargs: dict[str, Any] = dict(
                model=self.model,
                messages=messages,
                max_tokens=2_048,
                timeout=timeout_s,
            )
            if self.provider != "anthropic":
                kwargs["temperature"] = 0
            if tools:
                kwargs.update(tools=tools, tool_choice="auto")
            if self.api_base:
                kwargs["api_base"] = self.api_base
            response = litellm.completion(**kwargs)
        except Exception as exc:
            raise LLMError(f"{self.provider} call failed: {type(exc).__name__}") from exc
        message = response.choices[0].message
        calls: list[ToolCall] = []
        for raw in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(raw.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                raise LLMError(f"{self.provider} returned invalid tool arguments") from exc
            calls.append(ToolCall(call_id=raw.id, name=raw.function.name, arguments=arguments))
        usage = getattr(response, "usage", None)
        total = getattr(usage, "total_tokens", 0) or 0
        return LLMResponse(content=message.content, tool_calls=tuple(calls), total_tokens=total)


def production_llm_provider() -> LiteLLMProvider:
    """Production factory: the configured provider is mandatory; no fallback."""
    return LiteLLMProvider(
        os.environ.get("DISPUTE_LLM_PROVIDER", ""),
        os.environ.get("DISPUTE_LLM_MODEL", ""),
        api_base=os.environ.get("DISPUTE_LLM_BASE_URL", ""),
    )

