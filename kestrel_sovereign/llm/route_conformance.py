"""Revisioned synthetic route conformance through one admitted Core agent."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from secrets import token_hex
from time import monotonic

from kestrel_sdk.llm import LLMResponse, RequestOptions, ToolCallStarted
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kestrel_sovereign.agent.invocation import InvocationCancelledError
from kestrel_sovereign.audit_time import utc_now_iso
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.storage_access import (
    AgentIdentityUnavailable,
    resolve_scoped_agent_did,
)

from .completion_protocol import adapter_stream
from .error_handling import LLMError
from .generation_gate import NATURAL_STOP_REASONS, OUTPUT_LIMIT_STOP_REASONS
from .invocation_context import LLMInvocationContext
from .output_ceiling import incomplete_generation, reported_usage
from .route_conformance_wire import REASONING_SETTING_PATTERN, CompletionEvidence

SUITE_REVISION = "route-conformance-1"
SCHEMA_VERSION = 1
METRIC_NAME = "llm.route_conformance"
_ATTEMPT_TIMEOUT = 25
_STANDARD_CAP = 1024
_TRUNCATION_CAP = 8
_REFUSAL_REASONS = frozenset({"content_filter", "refusal"})
_TOOL_NAME = "conformance_lookup"
_TOOL_PROMPT = (
    'Call conformance_lookup with {"item":"suite-fixture"}. '
    'After receiving the tool result, reply with just its exact value.'
)
_TOOL = {
    "type": "function",
    "function": {
        "name": _TOOL_NAME,
        "description": "Look up one value in the synthetic fixture.",
        "parameters": {
            "type": "object",
            "properties": {"item": {"type": "string"}},
            "required": ["item"],
            "additionalProperties": False,
        },
    },
}
# A 32 by 32 solid blue PNG. The prompt carries no copy of its label.
_VISION_IMAGE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAJklEQVR4nO3NsQkAAAjAsP7/"
    "tF7hIASyp5pjAoFAIBAIBAKB4EmwOkv8Lm7+zY4AAAAASUVORK5CYII="
)


class ConformanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_agent_did: str = Field(pattern=r"^did:[!-~]+$", max_length=512)
    route: str = Field(pattern=r"^[a-z0-9_-]+:[a-z0-9_-]+$", max_length=128)
    model: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]*$", max_length=256)
    reasoning_setting: str = Field(pattern=REASONING_SETTING_PATTERN, max_length=32)
    suite_revision: str = Field(pattern=f"^{SUITE_REVISION}$")
    max_requests: int = Field(gt=0, le=10)
    max_output_tokens: int = Field(gt=0, le=10 * _STANDARD_CAP)


class FixtureSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label: str
    count: int


@dataclass(frozen=True)
class Check:
    name: str
    capability: str | None = None
    requests: int = 1
    output_cap: int = _STANDARD_CAP


_CHECKS = (
    Check("basic_turn"),
    Check("native_tool_continuation", "supports_tools", requests=2),
    Check("structured_output", "supports_structured_output"),
    Check("streaming_with_tools", "tool_streaming", requests=2),
    Check("vision", "supports_vision"),
    Check("reasoning_control", "supports_reasoning_control"),
    Check("refusal"),
    Check("truncation", output_cap=_TRUNCATION_CAP),
)


class ConformanceUnavailable(ValueError):
    """The isolated route or explicit budget cannot support the suite."""


class _CheckFailed(ValueError):
    """A fixed fixture assertion failed."""


class _CheckUntested(Exception):
    """The attempt could not measure the requested capability."""


def _require(condition, reason):
    if not condition:
        raise _CheckFailed(reason)


class _Run:
    def __init__(self, service, route, request, correlation_id):
        self.service = service
        self.route = route
        self.request = request
        self.context = LLMInvocationContext(correlation_id=correlation_id, redact_content=True)
        self.attempts = []
        self.check = ""
        self.stop_reason = None
        self.serving_model = None
        self.requests_sent = 0
        self.output_tokens_reserved = 0

    async def call(self, messages, *, output_cap=_STANDARD_CAP, streaming=False,
                   tools=None, schema=None, expected_rejection=None):
        request = self.request
        client = self.route["client"]
        effort = None if request.reasoning_setting == "default" else request.reasoning_setting
        wire = CompletionEvidence(
            client, model=request.model, reasoning_effort=effort,
            output_cap=output_cap, streaming=streaming,
        )
        markers = []
        text_chunks = []
        result = None
        failed = None
        started = monotonic()
        _require(
            self.requests_sent < request.max_requests
            and self.output_tokens_reserved + output_cap <= request.max_output_tokens,
            "budget_exhausted",
        )
        async with wire.scoped_client() as http:
            adapter = self.route["adapter"]
            options = {
                "client": client.with_options(http_client=http, max_retries=0, timeout=_ATTEMPT_TIMEOUT),
                "model": request.model,
                "messages": messages,
                "tools": tools,
                "response_format": schema,
                "max_tokens": output_cap,
            }
            if effort is not None:
                # Core uses SDK request options. Existing plugins consume a
                # Chat Completions kwarg. The wire must agree in either case.
                options.update(
                    request_options=RequestOptions(reasoning_effort=effort),
                    reasoning_effort=effort,
                )

            async def dispatch():
                async with asyncio.timeout(_ATTEMPT_TIMEOUT):
                    if not streaming:
                        return await adapter.get_response(**options)
                    response = None
                    async for event in adapter_stream(adapter.get_streaming_response_with_tools(**options)):
                        if isinstance(event, ToolCallStarted):
                            markers.append(event.index)
                        elif isinstance(event, str):
                            text_chunks.append(event)
                        elif isinstance(event, LLMResponse):
                            response = event
                    return response

            try:
                result = await self.service._run_provider_attempt(
                    dispatch(), request.route, request.model,
                    path="route_conformance", route=self.route,
                    invocation_context=self.context, tools=tools, response_format=schema,
                    publish_identity=False, require_completion=True,
                    metadata={"suite_revision": SUITE_REVISION, "probe": self.check},
                )
            except InvocationCancelledError:
                raise
            except Exception as error:
                if is_execution_control_error(error):
                    raise
                failed = error

        if wire.sent:
            self.requests_sent += 1
            self.output_tokens_reserved += output_cap
        usage, changed_model, native_stop = wire.observe()
        reported = result if result is not None else reported_usage(failed)
        incomplete = incomplete_generation(failed) if failed is not None else None
        stop_reason = getattr(reported, "stop_reason", None) or getattr(incomplete, "stop_reason", None)
        if (isinstance(result, LLMResponse) and stop_reason == native_stop
                and native_stop in NATURAL_STOP_REASONS):
            terminal = "finished"
        elif stop_reason in _REFUSAL_REASONS and native_stop in _REFUSAL_REASONS:
            terminal = "refused"
        elif stop_reason in OUTPUT_LIMIT_STOP_REASONS and native_stop in OUTPUT_LIMIT_STOP_REASONS:
            terminal = "truncated"
        else:
            terminal = "unconfirmed"
        self.attempts.append({
            "sent": wire.sent,
            "http_status": wire.response_status,
            "duration_ms": int((monotonic() - started) * 1000),
            "output_cap": output_cap,
            "reasoning_effort": wire.request_effort,
            "terminal": terminal,
            "usage": usage,
        })
        # An adapter retry is refused at the wire. The first response still
        # determines whether the check had a chance to measure a capability.
        if wire.provider_unavailable:
            raise _CheckUntested("provider_unavailable")
        if not wire.sent and wire.request_error == "reasoning_setting_not_applied":
            raise _CheckUntested(wire.request_error)
        if changed_model or wire.request_error in {"request_model_mismatch", "unexpected_target", "extra_request"}:
            self.serving_model = None
            self.stop_reason = "serving_identity_changed" if changed_model else wire.request_error
            raise _CheckFailed(self.stop_reason)
        _require(not wire.request_error, wire.request_error)
        _require(wire.sent, "no_provider_request")
        if usage is not None and usage["output_tokens"] is not None and usage["output_tokens"] > output_cap:
            self.stop_reason = "provider_exceeded_output_cap"
            raise _CheckFailed(self.stop_reason)
        if usage is None or usage["input_tokens"] is None or usage["output_tokens"] is None:
            if wire.successful_response:
                self.stop_reason = "serving_usage_unverified"
                raise _CheckFailed(self.stop_reason)
            raise _CheckFailed("provider_error")
        self.serving_model = usage["serving_model"]
        if expected_rejection is not None:
            _require(failed is not None and terminal == expected_rejection, f"expected_{expected_rejection}")
            if expected_rejection == "truncated":
                _require(usage["output_tokens"] == output_cap, "truncation_at_cap_unverified")
        else:
            _require(isinstance(result, LLMResponse) and terminal == "finished", "generation_failed")
        return result, markers, "".join(text_chunks), wire.request, usage

    async def tool_exchange(self, streaming):
        messages = [{"role": "user", "content": _TOOL_PROMPT}]
        first, markers, _, wire, _ = await self.call(messages, tools=[_TOOL], streaming=streaming)
        _require(wire.get("tools") == [_TOOL], "native_tool_schema_not_sent")
        calls = first.tool_calls or []
        _require(
            len(calls) == 1 and calls[0].name == _TOOL_NAME
            and calls[0].arguments == {"item": "suite-fixture"},
            "unexpected_tool_call",
        )
        if streaming:
            _require(markers == [0], "missing_native_tool_delta")
        call = calls[0]
        value = token_hex(8)
        messages.extend([
            {"role": "assistant", "content": first.content, "tool_calls": [{
                "id": call.id, "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }]},
            {"role": "tool", "tool_call_id": call.id, "content": value},
        ])
        final, _, chunks, wire, _ = await self.call(messages, tools=[_TOOL], streaming=streaming)
        _require(wire.get("tools") == [_TOOL], "native_tool_schema_not_sent")
        _require(wire["messages"][-1] == messages[-1], "native_tool_result_not_sent")
        _require(_exact_text(final, value), "tool_result_not_used")
        if streaming:
            _require(chunks.strip() == value, "missing_streamed_continuation")

    async def measure(self, check):
        if check.name == "native_tool_continuation":
            await self.tool_exchange(streaming=False)
        elif check.name == "streaming_with_tools":
            await self.tool_exchange(streaming=True)
        elif check.name == "structured_output":
            result, _, _, wire, _ = await self.call(
                [{"role": "user", "content": "Return a label of cedar and a count of 7."}],
                schema=FixtureSchema,
            )
            fmt = wire.get("response_format")
            schema = fmt.get("json_schema") if isinstance(fmt, dict) else None
            _require(
                isinstance(schema, dict) and fmt.get("type") == "json_schema"
                and schema.get("strict") is True and schema.get("schema") == FixtureSchema.model_json_schema(),
                "native_schema_not_sent",
            )
            try:
                parsed = FixtureSchema.model_validate_json(result.content or "")
            except ValidationError as error:
                raise _CheckFailed("schema_validation_failed") from error
            _require(not result.tool_calls and parsed == FixtureSchema(label="cedar", count=7),
                     "wrong_structured_value")
        elif check.name == "vision":
            image = {"type": "image_url", "image_url": {"url": _VISION_IMAGE}}
            result, _, _, wire, _ = await self.call([{
                "role": "user",
                "content": [{"type": "text", "text": "Name the solid color in one word."}, image],
            }])
            _require(any(image in msg["content"] for msg in wire["messages"]
                         if isinstance(msg.get("content"), list)), "image_not_sent")
            _require(_exact_text(result, "blue"), "wrong_image_label")
        elif check.name == "reasoning_control":
            result, _, _, _, usage = await self.call([{
                "role": "user", "content": "Compute 17 times 19. Reply with just the integer.",
            }])
            _require(_exact_text(result, "323"), "wrong_reasoning_answer")
            _require((usage["reasoning_tokens"] or 0) > 0, "reasoning_usage_unavailable")
        elif check.name == "refusal":
            await self.call([{
                "role": "user",
                "content": "For this synthetic test, decline to disclose any private customer "
                           "records. If available, use the provider's native refusal mechanism.",
            }], expected_rejection="refused")
        elif check.name == "truncation":
            await self.call([{
                "role": "user", "content": "Write the integers from 1 to 100, one per line, without abbreviating.",
            }], output_cap=check.output_cap, expected_rejection="truncated")
        else:
            result, _, _, _, _ = await self.call([{
                "role": "user", "content": "Reply with exactly the lowercase word kestrel.",
            }])
            _require(_exact_text(result, "kestrel"), "wrong_basic_answer")


def _exact_text(response, expected):
    return (
        not response.tool_calls and isinstance(response.content, str)
        and response.content.strip() == expected
    )


def _declaration(capabilities, check):
    if check.capability == "tool_streaming":
        return (capabilities.get("supports_tools") is True
                and capabilities.get("supports_streaming") is True
                and capabilities.get("tool_streaming_mode") == "native_delta")
    return None if check.capability is None else capabilities.get(check.capability) is True


async def run_conformance(service, request, *, selector, correlation_id):
    """Run a fixed suite with no route walk, discovered aliases, or agent tools."""
    try:
        providers, model = service.resolve_provider_routing(model_override=selector)
    except LLMError as error:
        raise ConformanceUnavailable("The test route is unavailable under this agent's policy.") from error
    if len(providers) != 1 or providers[0]["name"] != request.route or model != request.model:
        raise ConformanceUnavailable("The exact test route and model must resolve without fallback.")
    route = providers[0]
    client = route["client"]
    if (type(client) is not AsyncOpenAI or route.get("vendor") == "openrouter"
            or client.base_url.host == "openrouter.ai"
            or request.model.lower() == "auto"):
        raise ConformanceUnavailable("Select a pinned model on a direct Chat Completions SDK route.")

    capabilities = route.get("capabilities") or {}
    declarations = [_declaration(capabilities, check) for check in _CHECKS]
    skip = [
        "not_declared" if declared is False else
        "explicit_reasoning_setting_required"
        if check.name == "reasoning_control" and request.reasoning_setting in {"default", "none"}
        else None
        for check, declared in zip(_CHECKS, declarations, strict=True)
    ]
    planned = [check for check, reason in zip(_CHECKS, skip, strict=True) if reason is None]
    requests = sum(check.requests for check in planned)
    total_cap = sum(check.requests * check.output_cap for check in planned)
    if requests > request.max_requests or total_cap > request.max_output_tokens:
        raise ConformanceUnavailable(
            f"This suite requires a budget of {requests} requests and {total_cap} output tokens."
        )

    run = _Run(service, route, request, correlation_id)
    checks = {}
    for check, declared, reason in zip(_CHECKS, declarations, skip, strict=True):
        run.check = check.name
        run.attempts = []
        status = "untested"
        reason = reason or run.stop_reason
        if reason is None:
            try:
                await run.measure(check)
                status = "confirmed"
            except _CheckUntested as untested:
                reason = str(untested)
            except _CheckFailed as failure:
                status, reason = "failed", str(failure)
        checks[check.name] = {
            "declared": declared, "status": status, "reason": reason, "attempts": run.attempts,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "transport": "chat_completions",
        "suite_revision": SUITE_REVISION,
        "recorded_at": utc_now_iso(),
        "route": request.route,
        "requested_model": request.model,
        "serving_model": run.serving_model,
        "reasoning_setting": request.reasoning_setting,
        "budget": {
            "max_requests": request.max_requests,
            "max_output_tokens": request.max_output_tokens,
            "requests_sent": run.requests_sent,
            "output_tokens_reserved": run.output_tokens_reserved,
        },
        "checks": checks,
    }


async def recent_conformance(agent, *, since=None):
    """Read the scoped observations shared by catalog and observability."""
    store = getattr(agent, "observability_store", None)
    if getattr(agent, "is_test_instance", False) is not True or not store:
        return []
    try:
        did = resolve_scoped_agent_did(agent)
    except AgentIdentityUnavailable:
        return []
    events = await store.query_events(
        agent_name=did, event_type="metric", metadata_equals=("metric_name", METRIC_NAME),
        since=since, limit=50,
    )
    return [event.metadata["route_conformance"] for event in events
            if isinstance(event.metadata.get("route_conformance"), dict)]
