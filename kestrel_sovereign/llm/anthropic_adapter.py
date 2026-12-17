"""
Anthropic Claude Adapter

Adapter for Anthropic's Claude API with support for:
- Tool/function calling
- Vision (image inputs)
- Streaming responses
- API-based model discovery
"""

from contextlib import aclosing

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Union, AsyncIterator, Type

import httpx2
from pydantic import BaseModel

from kestrel_sdk.llm import LLMProtocolError, ToolCallStarted

from .completion_protocol import GenerationProtocolError, decode_tool_arguments
from .adapter import LLMAdapter, LLMResponse, ThinkingContentSplitter, ThinkingDelta, ToolCall
from .call_progress import report_call_progress
from .cancellation import (
    CancelToken,
    anext_or_cancelled,
    await_or_cancelled,
    raise_if_cancelled,
)
from kestrel_sdk.llm import (
    PromptCacheMode,
    ProviderCapabilities,
    RawResponse,
    StructuredOutputMode,
    TokenCount,
    TokenCountMode,
    ToolStreamingMode,
    VisionInputMode,
)
from .model_metadata import ModelInfo, ModelCategory
from .image_utils import process_images
from .output_ceiling import (
    OutputCeilingUnknownError,
    OutputCeilings,
    attach_stop_reason,
    context_window_notice,
    join_output_ceiling_notice,
    output_ceiling_notice_chunk,
    output_limit_cut_notice,
    reported_token_limit,
)
from .rate_limit_headers import (
    RESPONSE_HEADER_NAMES,
    ResponseHeaders,
    attach_rate_limit_headers,
    attempt_line,
    names_line,
    read_response_headers,
)
from contextlib import asynccontextmanager

from .retry import with_retry
import sys
from kestrel_sovereign.kestrel_config.constants import HTTP_TIMEOUT_DEFAULT
from kestrel_sovereign.execution_custody import (
    owned_native_http_client,
    native_execution_response_owner, native_sdk_operation,
    retain_native_execution_http_client_close,
    is_execution_control_error,
)

logger = logging.getLogger(__name__)


def anthropic_model_info(model_data: Any) -> ModelInfo:
    """Translate an Anthropic API/SDK model record into shared metadata."""
    if isinstance(model_data, dict):
        get = model_data.get
    else:
        get = lambda field, default=None: getattr(model_data, field, default)

    model_id = get("id", "")
    created_at = get("created_at")
    if hasattr(created_at, "isoformat"):
        created_at = created_at.isoformat()
    return ModelInfo(
        id=model_id,
        provider="anthropic",
        display_name=get("display_name", model_id),
        category=ModelCategory.CHAT,
        created_at=created_at,
        context_limit=get("max_input_tokens"),
        output_limit=get("max_tokens"),
        supports_vision=True,
        supports_tools=True,
        supports_streaming=True,
    )


class ResponseHeaderSlot:
    """Where one call's successful stream open leaves the copy of its
    response headers (#4114), for the adapter to attach to the response it
    builds. Each successful open replaces the copy, so it is always the one
    from the response the call actually read."""

    __slots__ = ("captured",)

    def __init__(self) -> None:
        self.captured: Optional[ResponseHeaders] = None


def _capture_response_headers(
    response: Any, *, route: Optional[str],
) -> Optional[ResponseHeaders]:
    """Copy what may be kept of one response's headers (#4114).

    The one helper both points in ``_anthropic_stream_with_retry`` call, an
    opened stream and a failed open, so what is kept cannot differ between
    them. It copies strings and keeps no reference to ``response``. When the
    route's set of header names is new to this process, or has changed, one
    names-only line records them.
    """
    captured = read_response_headers(response)
    if captured is not None and RESPONSE_HEADER_NAMES.changed(route, captured.names):
        logger.info("llm.response_header_names: %s", names_line(route, captured.names))
    return captured


def _record_failed_open_headers(error: Exception, *, route: Optional[str]) -> None:
    """Record the matched headers of a failed open's response, if any, as one
    ``llm.attempt_headers:`` line. It runs before ``with_retry`` decides
    anything, so a retried, declined or non-retryable failure is recorded
    alike. Nothing is taken from the error's message or body. Never raises:
    the provider's error is what the caller must see."""
    try:
        captured = _capture_response_headers(getattr(error, "response", None), route=route)
        if captured is None:
            return
        status = getattr(error, "status_code", None)
        line = attempt_line(route, captured, status if type(status) is int else None)
        if line is not None:
            logger.info("llm.attempt_headers: %s", line)
    except Exception as capture_error:  # noqa: BLE001 - never replaces the provider's error
        logger.warning(
            "Could not record the response headers of a failed %s stream open: %s",
            route, type(capture_error).__name__,
        )


def _record_opened_headers(stream: Any, *, route: Optional[str]) -> Optional[ResponseHeaders]:
    """Copy what may be kept of an opened stream's response headers. An
    ordinary error in the copy is logged and yields ``None``: it never fails,
    delays or retries the call. Control errors propagate."""
    try:
        return _capture_response_headers(getattr(stream, "response", None), route=route)
    except Exception as capture_error:
        if is_execution_control_error(capture_error):
            raise
        logger.warning(
            "Could not record the response headers of a %s stream: %s",
            route, type(capture_error).__name__,
        )
        return None


@asynccontextmanager
async def _anthropic_stream_with_retry(
    client, api_params, *, route: Optional[str], retry_open=True,
    response_headers: Optional[ResponseHeaderSlot] = None,
):
    """Open an Anthropic streaming response, retrying the OPEN on transient
    errors — especially a 429 throttle on the plan/OAuth route.

    The throttle fails at request time, before any chunk is yielded, so
    retrying the open cannot duplicate output; and it stops a rate-limited
    plan route from immediately falling through to the metered API route.
    This streaming open was previously the one Anthropic provider call NOT
    wrapped in ``with_retry`` (unlike non-streaming ``get_response`` and the
    OpenAI adapter), which is why a plan throttle silently billed the API.
    Mid-stream failures are not retried — partial text has already shipped.

    Every open attempt's response headers are copied (#4114), keyed by
    ``route``, the ``<vendor>:<route>`` name the adapter was built for. An
    opened stream's copy is left in ``response_headers``; a failed open's
    matched headers are logged, and its error is re-raised as the same
    object.
    """
    async def _enter():
        from kestrel_sovereign.execution_custody import retain_native_execution_stream_close

        retain_native_execution_http_client_close(getattr(client, "_client", None))
        async with native_execution_response_owner(getattr(client, "_client", None)) as responses:
            cm = client.messages.stream(**api_params)
            try:
                stream = await cm.__aenter__()
            except Exception as open_error:
                _record_failed_open_headers(open_error, route=route)
                raise
            captured = _record_opened_headers(stream, route=route)
            if response_headers is not None:
                response_headers.captured = captured
            retain_native_execution_stream_close(stream)
            responses.handles.clear()
            return cm, stream

    async def close_acquired(pair):
        from kestrel_sovereign._async_ownership import OwnedTaskAdmission, await_owned_task, create_owned_task
        from kestrel_sovereign.execution_custody import bind_execution_cleanup
        from kestrel_sovereign.execution_custody import execution_terminal_error

        original = sys.exc_info()[1]

        async def owned_close():
            with bind_execution_cleanup(None):
                await pair[0].__aexit__(None, None, None)
        admission = OwnedTaskAdmission()
        opening = None
        try:
            with bind_execution_cleanup(None):
                task = create_owned_task(
                    owned_close(), retirement_resource=pair[1], retain_originals=True,
                    admission=admission,
                )
        except BaseException as admission_error:
            opening = admission_error
            task = admission.task
            if task is None:
                raise execution_terminal_error(
                    original, opening,
                    retain_originals=True, isolate_control_originals=True,
                )
        outcome = await await_owned_task(task)
        retirement = None
        if outcome.error is not None:
            retirement = RuntimeError("original Anthropic context retirement failed")
            retirement._kestrel_native_retirement_debts = ((pair[1], task),)
        if opening is not None or outcome.error is not None or outcome.cancellation is not None:
            raise execution_terminal_error(
                original, opening, outcome.error, retirement, outcome.cancellation,
                retain_originals=True, isolate_control_originals=True,
            )

    if retry_open:
        stream_cm, stream = await with_retry(_enter, acquired_result_cleanup=close_acquired)
    else:
        from kestrel_sovereign.execution_custody import await_execution_work
        stream_cm, stream = await await_execution_work(
            None, _enter, acquired_result_cleanup=close_acquired,
        )
    try:
        _report_body_progress(stream)
        yield stream
    finally:
        await close_acquired((stream_cm, stream))


class _ProgressReportingBody(httpx2.AsyncByteStream):
    """An Anthropic response body that reports each chunk it reads as call
    progress (#3357)."""

    def __init__(self, body: httpx2.AsyncByteStream) -> None:
        self._body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._body:
            report_call_progress()
            yield chunk

    async def aclose(self) -> None:
        await self._body.aclose()


def _report_body_progress(stream: Any) -> None:
    """Report every chunk of ``stream``'s response body as call progress.

    Thinking that is not displayed reaches the client as ``ping`` events
    alone. With ``display: "omitted"``, the default on current Claude models,
    a thinking block streams one empty ``thinking_delta`` and then its
    ``signature_delta``, however long the model thinks; the stream between
    them carries only pings. The SDK consumes pings itself, so no event the
    adapter reads stands for them. The response body is the one place they
    are visible, and each chunk read off it is reported, whatever it carries.

    Must run before the stream is first read; the SDK reads the body lazily.
    A stream with no HTTP body behind it is left alone. Its events are still
    reported one by one (:func:`_next_stream_event`).
    """
    response = getattr(stream, "response", None)
    body = getattr(response, "stream", None)
    if isinstance(body, httpx2.AsyncByteStream) and not isinstance(
        body, _ProgressReportingBody
    ):
        response.stream = _ProgressReportingBody(body)


async def _next_stream_event(
    stream_iter: AsyncIterator[Any],
    cancel_token: Optional[CancelToken],
) -> Any:
    """The next event off an Anthropic stream, reported as call progress.

    Every event is the provider still answering, including the many that
    yield nothing to the caller: a tool call's ``input_json_delta`` (the
    call is announced only once it is whole), redacted thinking and the
    empty deltas of thinking that is not displayed, block and message
    boundaries. Reporting each one lets an inactivity bound around the
    stream measure provider silence rather than the gaps between yielded
    items (#3357). The report carries nothing, so no partial tool call or
    other artefact reaches a consumer. Pings never surface as events; the
    response body reports them (:func:`_report_body_progress`).
    """
    event = await anext_or_cancelled(stream_iter, cancel_token)
    report_call_progress()
    return event


async def _anthropic_final_message(
    client, api_params, *, route: Optional[str],
    response_headers: Optional[ResponseHeaderSlot] = None,
):
    """One complete (non-incremental) Anthropic response, carried over a stream.

    ``max_tokens`` is the model's own output ceiling (#3300) — 128,000 on
    current Opus models — and the Anthropic SDK refuses a non-streaming
    ``messages.create`` whose ``max_tokens`` implies a response that may run
    past ten minutes ("Streaming is required for operations that may take
    longer than 10 minutes"). Reading the response off a stream and awaiting
    ``get_final_message()`` is the SDK's own answer: the same ``Message`` the
    non-streaming call returns, over a connection that stays live while it is
    generated.

    The whole request is retried on transient errors, exactly as the
    ``with_retry(client.messages.create, ...)`` it replaces was: nothing has
    been shown to anyone until the final message exists, so a retry cannot
    duplicate visible output.

    Each event read off the stream is reported as call progress (#3552), and
    so is each chunk of its body, which carries the pings of thinking that is
    not displayed (#3357). An inactivity bound around this call therefore
    measures provider silence, not the length of the answer.

    ``route`` and ``response_headers`` are passed to the stream open
    (:func:`_anthropic_stream_with_retry`, #4114).
    """
    async def _once():
        # The outer retry still owns this whole non-incremental request; do
        # not multiply its retry budget with a second open retry policy.
        async with _anthropic_stream_with_retry(
            client, api_params, route=route, retry_open=False,
            response_headers=response_headers,
        ) as stream:
            _report_body_progress(stream)
            async for _event in stream:
                report_call_progress()
            return await stream.get_final_message()

    return await with_retry(_once)


#: Anthropic's ``stop_reason`` for a response cut at ``max_tokens``.
_MAX_TOKENS_STOP_REASON = "max_tokens"

#: Anthropic's ``stop_reason`` for a response cut because input plus output
#: filled the model's context window. On Claude 4.5 and newer models the API
#: accepts a ``max_tokens`` larger than the room the prompt leaves and stops
#: here instead of rejecting the request; earlier models need
#: :data:`_CONTEXT_WINDOW_EXCEEDED_BETA` for the same behaviour.
_CONTEXT_WINDOW_EXCEEDED_STOP_REASON = "model_context_window_exceeded"
_CONTEXT_WINDOW_EXCEEDED_BETA = "model-context-window-exceeded-2025-08-26"

#: Stop reasons that cut generation inside its last content block.
_CUT_STOP_REASONS = frozenset({
    _MAX_TOKENS_STOP_REASON,
    _CONTEXT_WINDOW_EXCEEDED_STOP_REASON,
})


# --------------------------------------------------------------------------
# Prompt caching helpers (issue #705)
# --------------------------------------------------------------------------
# Anthropic's prompt cache is opt-in via `cache_control: {"type": "ephemeral"}`
# markers attached to content blocks.  Up to 4 breakpoints per request.
# Cache hits are charged at 0.1× input tokens; misses at 1× ; writes at
# 1.25× .  Default TTL is 5 min (1 hour opt-in).
#
# Anthropic silently no-ops when the prefix is below the per-model minimum
# (1024 tokens for Opus/Sonnet, 2048 for Haiku), so the marker placement
# code doesn't need its own threshold check — Anthropic handles it.

_DEFAULT_CACHE_TTL = "1h"  # default; bumped from "5m" to widen the warm window
# Activates the longer TTLs (5m, 1h) — without it, Anthropic ignores the `ttl`
# field and falls back to its 5-minute default cache.
_EXTENDED_CACHE_TTL_BETA = "extended-cache-ttl-2025-04-11"

CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral", "ttl": _DEFAULT_CACHE_TTL}


# --------------------------------------------------------------------------
# Claude subscription (OAuth / plan route) request shaping
# --------------------------------------------------------------------------
# Anthropic's subscription endpoint rejects ``sk-ant-oat`` OAuth tokens with a
# (misleading) ``rate_limit_error`` unless the request is shaped like Claude
# Code: the FIRST system block must be exactly this identity string, as its
# own discrete block. Verified live — identity in a later block, or merged
# into the system string, still 429s. Applies to the plan/OAuth route ONLY,
# never the metered API-key route (which authenticates by x-api-key).
CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."
_CLAUDE_CODE_BETA = "claude-code-20250219"
_OAUTH_BETA = "oauth-2025-04-20"


def _ensure_anthropic_beta_header(api_params: Dict[str, Any], beta: str) -> None:
    """Merge ``beta`` into ``api_params['extra_headers']['anthropic-beta']``.

    Anthropic accepts the header as comma-separated for multiple beta opt-ins;
    callers may have already added one (e.g. `prompt-caching-2024-07-31`), so
    we append rather than overwrite when present.
    """
    headers = dict(api_params.get("extra_headers") or {})
    existing = headers.get("anthropic-beta", "")
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    if beta not in parts:
        parts.append(beta)
    headers["anthropic-beta"] = ",".join(parts)
    api_params["extra_headers"] = headers


def _native_structured_output_config(
    response_format: Type[BaseModel],
) -> Dict[str, Any]:
    """The ``output_config`` asking Anthropic for ``response_format`` (#3492).

    Native structured output constrains the response text itself to the JSON
    schema. It replaces a synthetic tool forced with ``tool_choice``, which
    current models refuse: Claude Opus 5.5 and Sonnet 5.5 reject ``tool_choice``
    type "tool" and "any" outright, and do not allow thinking to be disabled to
    make room for it. Native output is accepted by every model in the live
    catalog, with or without thinking.

    ``transform_schema`` is the SDK's own conversion: it closes every object
    (``additionalProperties: false``, which the API requires) and moves the
    constraints the API does not enforce into the field description. Closing
    an open object (a map field) would leave the model room only for ``{}``,
    so such a schema is refused rather than sent.
    """
    from anthropic import transform_schema

    schema = response_format.model_json_schema()
    open_path = _open_object_path(schema)
    if open_path is not None:
        raise TypeError(
            f"{response_format.__name__} field {open_path!r} is an open object "
            "(additionalProperties or patternProperties). Anthropic native "
            "structured output closes every object, so it could only return "
            "{} for that field; declare its keys as model fields."
        )
    return {
        "format": {
            "type": "json_schema",
            "schema": transform_schema(schema),
        }
    }


def _open_object_path(schema: Dict[str, Any], path: str = "") -> Optional[str]:
    """The path of the first object in ``schema`` that accepts undeclared keys.

    Walks the keywords ``transform_schema`` descends into (``properties``,
    ``anyOf``/``oneOf``/``allOf``, ``items``, ``$defs``), which are the places
    it closes an object. Returns None when every object is closed or declares
    only named properties.
    """
    if (
        schema.get("additionalProperties", False) is not False
        or "patternProperties" in schema
    ):
        return path or "<root>"
    children = [
        (f"{path}.{name}" if path else name, sub)
        for name, sub in schema.get("properties", {}).items()
    ]
    for keyword in ("anyOf", "oneOf", "allOf"):
        children.extend((path, sub) for sub in schema.get(keyword) or ())
    if isinstance(schema.get("items"), dict):
        children.append((f"{path}[]", schema["items"]))
    children.extend(
        (f"$defs.{name}", sub) for name, sub in schema.get("$defs", {}).items()
    )
    for child_path, child in children:
        found = _open_object_path(child, child_path)
        if found is not None:
            return found
    return None


def _attach_cache_control(block: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of `block` with ``cache_control: {"type":"ephemeral"}``
    attached.  Input blocks are not mutated so callers passing shared
    structures (e.g. tool schemas reused across requests) are safe.
    """
    new_block = dict(block)
    new_block["cache_control"] = CACHE_CONTROL_EPHEMERAL
    return new_block


def _system_as_cacheable_array(system_text: str) -> List[Dict[str, Any]]:
    """Convert the plain-string system prompt to the content-block array
    form that Anthropic requires for `cache_control` attachment, with the
    marker on the single (and therefore final) block.  Covers marker #1:
    end-of-system.
    """
    return [
        {
            "type": "text",
            "text": system_text,
            "cache_control": CACHE_CONTROL_EPHEMERAL,
        }
    ]


def _tools_with_final_cache_marker(
    tools: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return a new list of tools with `cache_control` attached to the
    final tool — covers marker #2: end-of-tools.  Caching tool schemas is
    valuable because they rarely change across turns in a conversation.
    """
    if not tools:
        return tools
    marked = list(tools[:-1])
    marked.append(_attach_cache_control(tools[-1]))
    return marked


def _mark_message_content(msg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of *msg* with ``cache_control`` attached to its content.
    Handles plain-string and content-block-array forms. Returns the input
    unchanged when content is empty/None so the caller never emits a
    malformed request. Thinking-only turns can leave empty assistant text in
    history, and Anthropic rejects cache_control on empty text blocks.
    """
    content = msg.get("content")
    if isinstance(content, str) and content:
        marked = dict(msg)
        marked["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": CACHE_CONTROL_EPHEMERAL,
            }
        ]
        return marked
    if isinstance(content, list) and content:
        last = content[-1]
        if (
            isinstance(last, dict)
            and last.get("type") == "text"
            and not last.get("text")
        ):
            return msg
        marked = dict(msg)
        blocks = list(content[:-1])
        blocks.append(_attach_cache_control(last))
        marked["content"] = blocks
        return marked
    return msg


def _messages_with_penultimate_cache_marker(
    messages: List[Dict[str, Any]],
    volatile_tail_size: int = 1,
) -> List[Dict[str, Any]]:
    """Attach ``cache_control`` to the history messages before the current
    user turn — covers end-of-history caching.

    **Why two markers, not one.** Anthropic's prompt cache is indexed by
    marker position, not by arbitrary longest-prefix match. A marker at
    ``messages[-2]`` alone creates a cache entry at THIS turn's [-2]
    position, but NEXT turn's cache lookup only queries entries that
    correspond to NEXT turn's markers. Next turn's [-2] is a new position
    (the just-generated assistant response), so the previous turn's
    cached entry is never queried.

    To hit the previous turn's cache entry, mark ``messages[-4]`` — which
    at turn N+1 is the same position that was ``messages[-2]`` at turn N,
    i.e. the end-of-history boundary from the prior request. That lookup
    hits the cached entry and produces a compound cache read.

    Markers placed (when sufficient history exists):
        • ``messages[-2]`` — end of latest completed exchange
        • ``messages[-4]`` — end of second-to-last exchange (matches the
          prior turn's [-2] position so cache entries compound)

    Verified empirically against ``api.anthropic.com`` in a 3-turn
    benchmark: dropping the [-4] marker collapses T3 cache_read to the
    system-only size (Anthropic stops compounding). See
    ``tests/integration/test_anthropic_cache_real.py``.

    The current user turn is never marked because it changes every request by
    definition. When a trailing inline system message has just been appended,
    the volatile tail is the current user/tool-result turn plus that new
    system turn, so callers pass ``volatile_tail_size=2`` and the marker stays
    on the stable turn before both.

    Compound caching only works when the bytes at ``messages[-4]`` of
    turn N+1 are byte-identical to ``messages[-2]`` of turn N. That is
    the atomic-storage contract in ``agent/context_builder.py`` —
    user/system-turn sent-form is persisted verbatim with
    ``metadata.sent_form=True`` and replayed byte-exactly on load.
    """
    if volatile_tail_size < 1:
        volatile_tail_size = 1
    latest_stable_index = len(messages) - volatile_tail_size - 1
    if latest_stable_index < 0:
        return messages

    mark_at = {latest_stable_index}
    previous_stable_index = _previous_completed_turn_index(
        messages,
        latest_stable_index,
    )
    if previous_stable_index is not None:
        mark_at.add(previous_stable_index)

    return [
        _mark_message_content(msg) if i in mark_at else msg
        for i, msg in enumerate(messages)
    ]


def _previous_completed_turn_index(
    messages: List[Dict[str, Any]],
    latest_stable_index: int,
) -> Optional[int]:
    """Return the previous stable cache breakpoint before ``latest_stable``.

    Normal chat alternates user/assistant, so this is usually two slots back.
    Inline system turns can sit between the user turn and assistant response;
    in that shape we skip the system+user pair so the marker still points at
    the prior completed response and can read the cache entry from the turn
    where the inline system message was introduced.
    """
    candidate = latest_stable_index - 1
    while candidate >= 0 and messages[candidate].get("role") == "system":
        candidate -= 1
    if candidate >= 0 and messages[candidate].get("role") == "user":
        candidate -= 1
    while candidate >= 0 and messages[candidate].get("role") == "system":
        candidate -= 1
    return candidate if candidate >= 0 else None


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    if content is None:
        return ""
    return str(content)


def _system_content_blocks(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": _message_content_to_text(content)}]


def _validate_sampling_parameters(kwargs: Dict[str, Any], options: Any = None) -> None:
    """Reject settings removed from the Anthropic 1.x Messages API."""
    supplied = set(kwargs)
    if options is None:
        options = kwargs.get("request_options")
    raw = getattr(options, "raw", None)
    if isinstance(raw, dict):
        supplied.update(raw)
    unsupported = [
        name for name in ("temperature", "top_p", "top_k")
        if name in supplied
    ]
    if unsupported:
        raise ValueError(
            "Anthropic 1.x does not support sampling parameters: "
            + ", ".join(unsupported)
            + "; remove these settings from this provider request"
        )


class AnthropicAdapter(LLMAdapter):
    """
    Adapter for Anthropic Claude API.

    Note: Anthropic uses a different message format than OpenAI.
    The system prompt is passed separately, not in messages.
    """

    # Anthropic surfaces input_tokens at message_start and output_tokens at
    # message_delta — both before the terminal LLMResponse — so a mid-stream
    # abort can still flush partial usage via the service's usage_sink (#1684).
    supports_partial_usage_flush: bool = True

    def __init__(self, *, route: Optional[str] = None) -> None:
        super().__init__()
        # The ``<vendor>:<route>`` name this adapter serves, as the provider
        # registry configured it and as ``llm.usage`` records carry it under
        # ``provider``. It keys the response headers this adapter records
        # (#4114), and is never derived from the client, its URL or its
        # credential. ``None`` for an adapter built outside the registry.
        self._route = route
        # Output ceilings the provider reported, keyed by wire model id
        # (#3300). Filled by model discovery (``list_models``) and, for a
        # model discovery has not described, by one Models API lookup on
        # first use. Per adapter instance, so each route asks with its own
        # credentials.
        self._output_ceilings = OutputCeilings()

    # ---- Output ceiling (#3300) --------------------------------------------

    def _learn_output_ceilings(self, models: List[ModelInfo]) -> None:
        """Remember the output ceiling each discovered model reports."""
        self._output_ceilings.learn(models)

    @native_sdk_operation
    async def _model_output_ceiling(
        self,
        client: Any,
        model: str,
        cancel_token: Optional[CancelToken] = None,
    ) -> int:
        """The largest ``max_tokens`` Anthropic accepts for ``model``.

        Anthropic's Messages API requires ``max_tokens``; the value the model
        can actually use is what its Models API record reports as
        ``max_tokens``. Ask for the model's full ceiling rather than a
        framework number: a smaller literal silently cut every turn (#3300).
        Raises :class:`OutputCeilingUnknownError` when the provider does not
        report one — a guess is never sent.
        """
        wire_model = self._resolve_wire_model_id(model)
        known = self._output_ceilings.get(wire_model)
        if known is not None:
            return known
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        record = await await_or_cancelled(
            with_retry(client.models.retrieve, wire_model),
            cancel_token,
        )
        limit = reported_token_limit(anthropic_model_info(record).output_limit)
        if limit is None:
            raise OutputCeilingUnknownError(wire_model, provider="Anthropic")
        # Keyed by the id that was asked for: an alias may come back as a
        # dated snapshot id, and the next request will ask by the alias.
        self._output_ceilings.remember(wire_model, limit)
        return limit

    async def _apply_output_ceiling(
        self,
        client: Any,
        model: str,
        api_params: Dict[str, Any],
        call_kwargs: Dict[str, Any],
        cancel_token: Optional[CancelToken] = None,
    ) -> Optional[int]:
        """Set ``api_params["max_tokens"]``; return the model's ceiling if used.

        A ``max_tokens`` the caller chose — the ``max_tokens`` kwarg, or a raw
        request option already merged into ``api_params`` (which wins, as it
        always has) — is sent as given, and ``None`` is returned: a cut at a
        budget the caller picked is the caller's to read from ``stop_reason``.
        Otherwise the model's own ceiling is sent and returned, so the caller
        of this helper can tell a response that exhausted the model's whole
        output from one that stopped at a smaller, deliberate budget.
        """
        if "max_tokens" in api_params:
            return None
        requested = call_kwargs.get("max_tokens")
        if requested is not None:
            api_params["max_tokens"] = requested
            return None
        ceiling = await self._model_output_ceiling(client, model, cancel_token)
        api_params["max_tokens"] = ceiling
        # The model's full ceiling can exceed the room a long prompt leaves in
        # the context window. Claude 4.5+ accepts that and stops with
        # ``model_context_window_exceeded`` when the window fills; earlier
        # models opt in with this beta (without it they reject the request).
        # The provider enforces the real bound itself, from the real token
        # count, so no input size is estimated here. Not sent on the
        # Claude-Code-shaped plan route: that endpoint is shaped exactly like
        # Claude Code's requests, which do not carry this beta.
        if not self._uses_claude_code_identity():
            _ensure_anthropic_beta_header(api_params, _CONTEXT_WINDOW_EXCEEDED_BETA)
        return ceiling

    @staticmethod
    def _output_ceiling_notice(
        model: str,
        stop_reason: Optional[str],
        model_ceiling: Optional[int],
    ) -> Optional[str]:
        """The notice for a response cut at the model's own ceiling, else None.

        Only a cut at the model's full ceiling earns the notice: that response
        could not have been finished at all, and presenting it as an answer is
        the #3300 defect. A caller-chosen budget is the caller's contract, and
        its responses keep their text untouched (``stop_reason`` still says
        where they stopped).
        """
        if stop_reason == _CONTEXT_WINDOW_EXCEEDED_STOP_REASON:
            # Never a budget anyone chose: the conversation filled the window.
            logger.warning(
                "Anthropic response for %s filled the model's context window "
                "(stop_reason=%s); the response is incomplete",
                model, stop_reason,
            )
            return context_window_notice(stop_reason=stop_reason)
        # ``_apply_output_ceiling`` returns no ceiling exactly when the caller
        # chose the budget.
        return output_limit_cut_notice(
            provider="Anthropic",
            model=model,
            stop_reason=stop_reason,
            cut_reason=_MAX_TOKENS_STOP_REASON,
            caller_budget=model_ceiling is None,
            model_ceiling=model_ceiling,
        )

    def provider_capabilities(self) -> ProviderCapabilities:
        # Data-plane features that hit api.anthropic.com directly — the
        # count_tokens endpoint and raw passthrough — need API-key access. The
        # OAuth/plan route (ClaudeMaxAdapter) overrides _has_platform_api_access()
        # to False, so it advertises only request-level prompt caching (which
        # works on both routes, genuinely applied via cache_control breakpoints).
        # Reasoning control is intentionally NOT advertised: Anthropic's thinking
        # surface is model-version-specific (budget_tokens is removed on Opus
        # 4.7/4.8 and deprecated on 4.6 in favor of adaptive thinking), so a
        # route-wide capability would over-claim — deferred to a follow-up.
        platform = self._has_platform_api_access()
        kwargs = {
            "supports_tools": True,
            "supports_streaming": True,
            "supports_vision": True,
            "supports_structured_output": True,
            "supports_prompt_cache": True,
            "supports_token_counting": platform,
            "supports_raw_passthrough": platform,
            "structured_output_mode": StructuredOutputMode.JSON_SCHEMA,
            "tool_streaming_mode": ToolStreamingMode.NATIVE_DELTA,
            "vision_input_mode": VisionInputMode.ANTHROPIC_CONTENT_BLOCK,
            "prompt_cache_mode": PromptCacheMode.EXPLICIT_BREAKPOINTS,
            "max_cache_breakpoints": 4,
            "token_count_mode": (
                TokenCountMode.PROVIDER_NATIVE if platform else TokenCountMode.NONE
            ),
            "raw_operations": (
                ("messages.count_tokens", "messages.create") if platform else ()
            ),
            "model_dependent": ("supports_inline_system",),
            "notes": (
                "Structured output uses Anthropic's native output_config JSON schema; "
                "open-map fields (additionalProperties, patternProperties) are refused.",
                "Streaming with response_format falls back to non-streaming structured generation.",
                "Mid-conversation system messages are route- and model-gated to Opus 4.8+.",
                "Prompt caching uses cache_control breakpoints (max 4), applied automatically.",
            ),
        }
        if "supports_inline_system" in ProviderCapabilities.__dataclass_fields__:
            kwargs["supports_inline_system"] = True
        return ProviderCapabilities(**kwargs)

    def _has_platform_api_access(self) -> bool:
        """Whether this route can reach api.anthropic.com platform endpoints
        (count_tokens, and — when added — batches/files). True for API-key
        routes; the OAuth/plan route overrides to False."""
        return True

    def contract_features(self) -> frozenset:
        features = {"prompt_cache"}
        if self._has_platform_api_access():
            features |= {"token_counting", "raw_passthrough"}
        return frozenset(features)

    @native_sdk_operation
    async def count_tokens(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Optional[TokenCount]:
        """Count input tokens via Anthropic's real count_tokens endpoint
        (/v1/messages/count_tokens) — exact, not an estimate."""
        system_prompt = kwargs.get("system_prompt")
        filtered_messages, combined_system = self._convert_messages_to_anthropic(
            messages, system_prompt, keep_trailing_system=False, model=model,
        )
        params: Dict[str, Any] = {
            "model": self._resolve_wire_model_id(model),
            "messages": filtered_messages,
        }
        if combined_system:
            params["system"] = combined_system
        if tools:
            params["tools"] = self._convert_tools_to_anthropic_format(tools)
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        result = await client.messages.count_tokens(**params)
        input_tokens = getattr(result, "input_tokens", None)
        return TokenCount(input_tokens=input_tokens, raw=result)

    def apply_request_options(
        self,
        request_kwargs: Dict[str, Any],
        options: Any,
        *,
        model: str,
    ) -> Dict[str, Any]:
        """Translate neutral request options into Anthropic request kwargs.

        Prompt-cache markers are already applied automatically by
        _apply_cache_control (so cache_markers here are a no-op), and reasoning
        control is not advertised on this route (see provider_capabilities). The
        only thing honored is an explicit ``raw`` dict escape hatch, merged into
        the outbound request.
        """
        _validate_sampling_parameters(request_kwargs, options)
        out = request_kwargs
        raw = getattr(options, "raw", None)
        if isinstance(raw, dict):
            for key, value in raw.items():
                out[key] = value
        return out

    @native_sdk_operation
    async def raw_request(
        self,
        client: Any,
        operation: str,
        payload: Optional[Any] = None,
        *,
        http_method: Optional[str] = None,
        path: Optional[str] = None,
        **kwargs: Any,
    ) -> RawResponse:
        """Escape hatch for Anthropic endpoints the typed surface doesn't cover.

        Routes a dotted ``operation`` (e.g. "messages.count_tokens") through the
        pre-initialized SDK client, so auth headers (x-api-key / version),
        base_url and retries are all reused. Path-based passthrough is NOT
        supported — hitting the raw httpx2 transport directly would bypass the
        SDK's auth headers and reach Anthropic unauthenticated.
        """
        if not operation:
            raise ValueError(
                "raw_request requires a named SDK operation "
                "(e.g. 'messages.count_tokens'); raw path passthrough is "
                "unsupported because it would bypass SDK authentication"
            )
        target: Any = client
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        for part in operation.split("."):
            target = getattr(target, part)
        # Support both the dict-payload form and the SDK-style keyword form
        # (raw_request(client, "messages.count_tokens", model=..., messages=...)).
        if isinstance(payload, dict) or payload is None:
            result = await target(**{**(payload or {}), **kwargs})
        else:
            result = await target(payload, **kwargs)
        return RawResponse(operation=operation, data=result, raw=result)

    def _maybe_apply_request_options(
        self, api_params: Dict[str, Any], call_kwargs: Dict[str, Any], model: str
    ) -> Dict[str, Any]:
        """Apply RequestOptions (thinking budget / effort) into api_params when
        the caller passed ``request_options``. Invoked from every Anthropic
        request path so the advertised supports_reasoning_control capability
        actually takes effect rather than being silently dropped."""
        options = call_kwargs.get("request_options")
        if options is not None:
            api_params = self.apply_request_options(api_params, options, model=model)
        return api_params

    @staticmethod
    def _resolve_wire_model_id(model: str) -> str:
        """Strip a leading ``anthropic/`` prefix from a stored model id
        before sending it to api.anthropic.com.

        Why: the Vendor/Route/Model design lets ``kestrel model set
        anthropic/claude-opus-4-5-20251101`` persist a prefix-bearing id,
        and the prefix is meaningful for OpenRouter and other proxies that
        re-route by vendor. But the canonical Anthropic Messages API
        rejects prefixed ids — it expects bare ``claude-opus-4-5-...``.
        Both ``AnthropicAdapter`` and ``ClaudeMaxAdapter`` route through
        ``anthropic.AsyncAnthropic`` against api.anthropic.com, so both
        must strip at the transport boundary.

        Mirrors openclaw commit ``aa0a29099f`` (#87181) in spirit. We
        keep prefix-bearing ids in stored config; the strip is the last
        thing before the wire.
        """
        if model and model.lower().startswith("anthropic/"):
            return model[len("anthropic/"):]
        return model

    # Models whose native Anthropic Messages route accepts a mid-conversation
    # ``{"role": "system"}`` turn.
    #
    # This is a published CAPABILITY MATRIX, not a version ordering, and the
    # distinction is load-bearing: Sonnet 5 postdates Opus 4.8 and does NOT
    # support inline system turns, while Fable 5 and Mythos 5 do. A ">= 4.8"
    # comparison would be wrong in both directions — it would drop Fable and
    # Mythos, and would advertise the capability on Sonnet 5, whose route
    # rejects the turn (the 400-wedge #2009 exists to prevent exactly that).
    #
    # Deliberately an allowlist so an unrecognised model fails CLOSED: the
    # fallback relays the notice as a visible user turn, which is merely
    # suboptimal, whereas claiming support that isn't there breaks the turn.
    # A newly-supporting model is a one-line addition to the alternation.
    #
    # FULLY ANCHORED, with an optional dated-snapshot suffix as the only
    # permitted trailer. An unanchored search would fail OPEN on any id that
    # merely STARTS with a supported lineage — ``claude-opus-5-1``,
    # ``claude-fable-50``, ``claude-mythos-5-preview`` — which is exactly the
    # route-wedge this gate exists to avoid (codex review, #2846).
    _INLINE_SYSTEM_MODEL_RE = re.compile(
        r"^claude-(?:opus-5|opus-4-8|fable-5|mythos-5)(?:-\d{8})?$"
    )

    @staticmethod
    def _model_supports_inline_system(model: str) -> bool:
        """Whether ``model`` accepts a mid-conversation system turn.

        Anthropic ships mid-conversation system messages on Claude Opus 5,
        Opus 4.8, Fable 5 and Mythos 5 — no beta header. Before #2846 this
        matched ONLY ``claude-opus-4-8`` despite a docstring claiming "4.8+",
        so every current production route (Opus 5, Fable 5) failed the gate
        and had its operator notices downgraded to visible
        ``<operator_notice>`` user turns — off the non-spoofable operator
        channel and into the replayed conversation history.

        Accepts the id in any form Kestrel stores it: bare, dated-snapshot,
        ``anthropic/``-prefixed, or route-qualified ``vendor:route/model``
        (:meth:`_resolve_wire_model_id` only strips the bare ``anthropic/``
        form, so the route segment is dropped here before matching).
        """
        wire_model = AnthropicAdapter._resolve_wire_model_id(model or "")
        normalized = re.sub(r"[._]", "-", wire_model.lower())
        # "vendor:route/model" -> "model"; a bare id is unaffected.
        bare = normalized.rsplit("/", 1)[-1]
        return bool(AnthropicAdapter._INLINE_SYSTEM_MODEL_RE.match(bare))

    def _route_supports_inline_system(self) -> bool:
        """This adapter targets native Anthropic-compatible Messages routes.

        Bedrock, Vertex, Foundry, and OpenAI-compatible routes use separate
        adapters in Kestrel, so they do not inherit this affirmative gate.
        """
        return True

    def _should_keep_inline_system(
        self,
        model: str,
        keep_trailing_system: bool,
    ) -> bool:
        return (
            keep_trailing_system
            and self._route_supports_inline_system()
            and self._model_supports_inline_system(model)
        )

    def _convert_messages_to_anthropic(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        *,
        keep_trailing_system: bool = False,
        model: str = "",
    ) -> tuple[List[Dict[str, Any]], str]:
        """Convert OpenAI-style chat turns into Anthropic Messages params."""
        preserve_inline_system = self._should_keep_inline_system(
            model,
            keep_trailing_system,
        )
        system_messages: List[str] = []
        filtered_messages: List[Dict[str, Any]] = []
        pending_tool_results: List[Dict[str, Any]] = []
        demoted_inline_system = False

        def flush_tool_results() -> None:
            nonlocal pending_tool_results
            if pending_tool_results:
                filtered_messages.append({
                    "role": "user",
                    "content": pending_tool_results,
                })
                pending_tool_results = []

        for index, msg in enumerate(messages):
            role = msg.get("role")

            if role == "system":
                content = msg.get("content", "")
                if index == 0 or not preserve_inline_system:
                    if index != 0:
                        demoted_inline_system = True
                    system_messages.append(_message_content_to_text(content))
                    continue

                flush_tool_results()
                if (
                    filtered_messages
                    and filtered_messages[-1].get("role") == "system"
                ):
                    filtered_messages[-1]["content"].extend(
                        _system_content_blocks(content)
                    )
                else:
                    filtered_messages.append({
                        "role": "system",
                        "content": _system_content_blocks(content),
                    })
                continue

            if role == "tool":
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id", ""),
                    "content": msg.get("content", ""),
                })
                continue

            flush_tool_results()
            filtered_messages.append(self._convert_chat_message(msg))

        flush_tool_results()

        if preserve_inline_system:
            filtered_messages, repaired_system = (
                self._repair_inline_system_messages(filtered_messages)
            )
            if repaired_system:
                logger.info(
                    "Anthropic inline system message(s) in an illegal "
                    "position; demoting %d block(s) to the top-level system "
                    "prefix to avoid wedging the route (#2009).",
                    len(repaired_system),
                )
                system_messages.extend(repaired_system)
        elif keep_trailing_system and demoted_inline_system:
            logger.info(
                "Anthropic inline system requested but unsupported for model "
                "%s on %s; demoting non-leading system message(s) to the "
                "top-level system prefix.",
                model,
                type(self).__name__,
            )

        combined_system = "\n\n".join(filter(None, system_messages))
        if system_prompt:
            combined_system = (
                f"{combined_system}\n\n{system_prompt}"
                if combined_system
                else system_prompt
            )
        return filtered_messages, combined_system

    def _convert_chat_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        role = msg.get("role")
        converted_msg = {"role": role}
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")

        if role == "assistant" and tool_calls:
            content_blocks = []
            if content:
                if isinstance(content, str):
                    content_blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    content_blocks.extend(content)
            for tc in tool_calls:
                tool_input = tc.get(
                    "function",
                    {},
                ).get("arguments", tc.get("arguments", {}))
                tool_input = decode_tool_arguments(tool_input)
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get(
                        "name",
                        tc.get("name", ""),
                    ),
                    "input": tool_input,
                })
            converted_msg["content"] = content_blocks
        elif content is not None:
            converted_msg["content"] = (
                content if isinstance(content, (str, list)) else str(content)
            )
        else:
            converted_msg["content"] = ""
        return converted_msg

    def _inline_system_position_ok(
        self,
        messages: List[Dict[str, Any]],
        index: int,
    ) -> bool:
        """Whether the inline (mid-conversation) ``system`` message at
        ``index`` sits in an Anthropic-legal position: not first, not
        adjacent to another system turn, following a valid predecessor,
        and either last or immediately followed by an ``assistant`` turn."""
        if index == 0:
            return False
        previous = messages[index - 1]
        if previous.get("role") == "system":
            return False
        if not self._inline_system_can_follow(previous):
            return False
        if index + 1 < len(messages):
            nxt = messages[index + 1].get("role")
            if nxt == "system" or nxt != "assistant":
                return False
        return True

    def _repair_inline_system_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[str]]:
        """Repair, rather than hard-fail, an illegally-positioned inline
        ``system`` message.

        Anthropic requires a mid-conversation ``system`` block to be last
        or immediately followed by an ``assistant`` turn (and to follow a
        valid predecessor). When a producer wedges one into an invalid
        slot — most visibly the operator-signal poison-pill, where a
        persisted standalone ``system`` turn replays as
        ``[..., system, user]`` on the next turn (#2009) — hard-failing
        breaks every subsequent turn on the route until the orphan is
        purged. Instead, demote the offending block to the top-level
        ``system`` param: the content is still delivered, only its
        position changes. Legal inline blocks are preserved in place so
        the cache-position benefit is retained.

        Returns ``(repaired_messages, demoted_system_texts)`` — the caller
        appends the demoted texts to the top-level system prefix. Validity
        is evaluated against the input arrangement; because demotion only
        ever removes ``system`` turns (never an ``assistant`` successor or
        a non-system predecessor a surviving block depended on), the kept
        inline blocks remain legal after repair.
        """
        repaired: List[Dict[str, Any]] = []
        demoted: List[str] = []
        for index, msg in enumerate(messages):
            if (
                msg.get("role") == "system"
                and not self._inline_system_position_ok(messages, index)
            ):
                demoted.append(_message_content_to_text(msg.get("content", "")))
                continue
            repaired.append(msg)
        return repaired, demoted

    @staticmethod
    def _inline_system_can_follow(message: Dict[str, Any]) -> bool:
        role = message.get("role")
        if role == "user":
            return True
        if role != "assistant":
            return False
        content = message.get("content")
        if not isinstance(content, list) or not content:
            return False
        last = content[-1]
        return isinstance(last, dict) and last.get("type") == "server_tool_use"

    @staticmethod
    def _apply_cache_control(
        api_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Attach ``cache_control: ephemeral`` markers at the canonical
        positions in the Anthropic request, respecting the 4-breakpoint
        limit.  Takes and returns a new ``api_params`` dict so callers
        keep their input intact for logging/retry.

        Markers placed (all 4 slots consumed):
            1. End of ``system`` (converts string → content-block array).
            2. End of ``tools`` (final tool gets the marker).
            3. ``messages[-2]`` — end of latest completed exchange.
            4. ``messages[-4]`` — end of second-to-last exchange. Needed
               so turn N+1's lookup hits the cache entry turn N wrote
               at its own [-2] position (which is N+1's [-4] position).

        Why both history markers. Anthropic's cache is indexed by marker
        position, not longest-prefix match. A single marker at [-2]
        alone creates entries at THIS turn's [-2] but never queries the
        PREVIOUS turn's [-2] entry — so cache_read stays flat at the
        system-prefix size across turns. The [-4] marker is what asks
        Anthropic to look up the entry the prior turn wrote.
        See ``tests/integration/test_anthropic_cache_real.py``'s 3-turn
        compound-caching test for the empirical check.

        Compound caching additionally requires ``messages[-4]`` of turn
        N+1 to be byte-identical to ``messages[-2]`` of turn N. The
        atomic-storage contract (``metadata.sent_form=True`` on user
        rows, honored by ``context_builder.format_conversation_history``)
        is what keeps the bytes stable so the marker actually hits.

        Anthropic silently no-ops markers whose prefix is below the
        per-model minimum (1024 tokens for Opus/Sonnet, 2048 for Haiku),
        so no explicit threshold check is needed here.
        """
        updated = dict(api_params)

        system = updated.get("system")
        if isinstance(system, str) and system:
            updated["system"] = _system_as_cacheable_array(system)
        elif isinstance(system, list) and system:
            # Already block-form (e.g. the OAuth identity prepend builds an
            # array). Mark the final text block so the breakpoint still covers
            # the whole system prefix.
            last = system[-1]
            if isinstance(last, dict) and last.get("type") == "text" and last.get("text"):
                updated["system"] = [*system[:-1], _attach_cache_control(last)]

        tools = updated.get("tools")
        if isinstance(tools, list) and tools:
            updated["tools"] = _tools_with_final_cache_marker(tools)

        messages = updated.get("messages")
        if isinstance(messages, list) and len(messages) >= 2:
            volatile_tail_size = (
                2 if messages[-1].get("role") == "system" else 1
            )
            updated["messages"] = _messages_with_penultimate_cache_marker(
                messages,
                volatile_tail_size=volatile_tail_size,
            )

        return updated

    # ---- Claude subscription (OAuth / plan route) shaping ------------------

    def _credential_identity(self) -> str:
        """The credential this adapter is bound to, for error reporting."""
        manager = getattr(self, "_oauth_token_manager", None)
        if manager is None:
            return "api-key"
        try:
            return manager.credential_identity()
        except Exception:
            return "<unknown>"

    def _uses_claude_code_identity(self) -> bool:
        """Whether requests must carry the Claude Code identity shaping.

        ``False`` for the metered API-key route. ``ClaudeMaxAdapter`` (the
        ``anthropic:plan`` OAuth route) overrides this to ``True`` — its
        ``sk-ant-oat`` token is rejected by Anthropic's subscription endpoint
        unless the request is shaped like Claude Code. See ``CLAUDE_CODE_IDENTITY``.
        """
        return False

    def _apply_oauth_request_shaping(self, api_params: Dict[str, Any]) -> Dict[str, Any]:
        """Prepend the Claude Code identity system block and add the
        Claude-Code/OAuth beta headers, for the OAuth/plan route only.

        Runs AFTER :meth:`_apply_cache_control`, so ``system`` is already a
        cache-marked block array (or absent). The identity block goes first
        (required by Anthropic); the cache breakpoint stays on the trailing
        real-system block and therefore covers the identity prefix too.
        """
        if not self._uses_claude_code_identity():
            return api_params

        updated = dict(api_params)
        identity = {"type": "text", "text": CLAUDE_CODE_IDENTITY}
        system = updated.get("system")
        if isinstance(system, list) and system:
            updated["system"] = [identity, *system]
        elif isinstance(system, str) and system:
            updated["system"] = [
                identity,
                {"type": "text", "text": system, "cache_control": CACHE_CONTROL_EPHEMERAL},
            ]
        else:
            # No system prompt — identity alone, cache-marked as a stable anchor.
            updated["system"] = [{**identity, "cache_control": CACHE_CONTROL_EPHEMERAL}]

        _ensure_anthropic_beta_header(updated, _CLAUDE_CODE_BETA)
        _ensure_anthropic_beta_header(updated, _OAUTH_BETA)
        return updated

    async def _ensure_fresh_oauth_token(self, client: Any) -> None:
        """Refresh the OAuth access token before a request when it is near
        expiry, mutating the live SDK client.

        No-ops unless a refreshable credential manager was attached for the
        plan route (see ``provider_registry``). The SDK reads ``auth_token``
        per request, so updating the attribute is sufficient. ``api_key`` stays
        ``None`` so only the Bearer header is sent (see the OAuth note in
        ``provider_registry``).
        """
        manager = getattr(self, "_oauth_token_manager", None)
        if manager is None:
            return
        token = await manager.access_token()
        if token:
            client.auth_token = token
            client.api_key = None

    def create_messages(
        self,
        user_prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        images: Optional[List[Union[str, bytes]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Create messages in Anthropic format.

        Note: System prompts are included with role "system" for consistency
        with OpenAI format. The get_response method will extract them and
        pass them via Anthropic's top-level system parameter.
        """
        messages = []
        
        # Include system prompt in messages array for consistency with OpenAI format.
        # get_response will extract it and pass via Anthropic's system parameter.
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if user_prompt or images:
            content = []

            if user_prompt:
                content.append({"type": "text", "text": user_prompt})

            # Handle images using centralized image_utils
            # Pass provider for auto-resize to Anthropic's 1568x1568 limit
            if images:
                for processed in process_images(images, provider="anthropic"):
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": processed.mime_type,
                            "data": processed.data
                        }
                    })

            messages.append({"role": "user", "content": content})

        return messages

    def _project_tool_names(
        self, params: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Return the outbound request and its wire-to-registry tool names."""
        return params, {}

    def _convert_tools_to_anthropic_format(
        self,
        tools: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Convert OpenAI-format tools to Anthropic format.

        OpenAI format:
        {
            "type": "function",
            "function": {
                "name": "...",
                "description": "...",
                "parameters": {...}
            }
        }

        Anthropic format:
        {
            "name": "...",
            "description": "...",
            "input_schema": {...}
        }
        """
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}})
                })
        return anthropic_tools

    @native_sdk_operation
    async def get_response(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        format: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Get response from Anthropic Claude API.

        Args:
            client: Anthropic AsyncClient instance
            model: Model name (e.g., 'claude-sonnet-4-6')
            messages: List of message dicts
            format: Response format (ignored for Anthropic)
            tools: Optional tools in OpenAI format (will be converted)
            response_format: Optional Pydantic model for structured output
            system_prompt: System prompt (passed separately)
            **kwargs: Additional parameters

        Returns:
            LLMResponse with content and/or tool calls
        """
        _validate_sampling_parameters(kwargs)
        cancel_token: Optional[CancelToken] = kwargs.pop("cancel_token", None)
        input_tokens = output_tokens = total_tokens = None
        cache_creation_input_tokens = cache_read_input_tokens = None
        stop_reason = None
        try:
            raise_if_cancelled(cancel_token)
            filtered_messages, combined_system = self._convert_messages_to_anthropic(
                messages,
                system_prompt,
                keep_trailing_system=kwargs.get("keep_trailing_system", False),
                model=model,
            )
            
            api_params = {
                "model": self._resolve_wire_model_id(model),
                "messages": filtered_messages,
            }

            if combined_system:
                api_params["system"] = combined_system

            if response_format is not None and issubclass(response_format, BaseModel):
                api_params["output_config"] = _native_structured_output_config(
                    response_format
                )
            elif tools:
                # Convert and add tools
                api_params["tools"] = self._convert_tools_to_anthropic_format(tools)

            # Apply prompt-cache markers at up to three positions:
            # end-of-system, end-of-tools, and end-of-history (the message
            # just before the current user turn).  See issue #705 and the
            # helper docstrings in this module.  Anthropic silently no-ops
            # below the per-model minimum cache size, so we don't gate.
            api_params = self._apply_cache_control(api_params)
            api_params = self._maybe_apply_request_options(api_params, kwargs, model)

            # CACHE_CONTROL_EPHEMERAL carries `ttl: "1h"` (issue #797), which
            # Anthropic only honors when this beta header is present. Without
            # it the cache silently falls back to the 5-minute default.
            _ensure_anthropic_beta_header(api_params, _EXTENDED_CACHE_TTL_BETA)
            # OAuth/plan route only: shape the request like Claude Code and
            # refresh the access token if it is near expiry. No-ops on the
            # API-key route. See _apply_oauth_request_shaping / CLAUDE_CODE_IDENTITY.
            api_params = self._apply_oauth_request_shaping(api_params)
            api_params, tool_names = self._project_tool_names(api_params)
            await self._ensure_fresh_oauth_token(client)
            model_ceiling = await self._apply_output_ceiling(
                client, model, api_params, kwargs, cancel_token,
            )

            response_headers = ResponseHeaderSlot()
            response = await await_or_cancelled(
                _anthropic_final_message(
                    client, api_params, route=self._route,
                    response_headers=response_headers,
                ),
                cancel_token,
            )

            # Extract token usage from response
            input_tokens = None
            output_tokens = None
            total_tokens = None
            cache_creation_input_tokens = None
            cache_read_input_tokens = None
            if hasattr(response, 'usage') and response.usage:
                input_tokens = getattr(response.usage, 'input_tokens', None)
                output_tokens = getattr(response.usage, 'output_tokens', None)
                # Anthropic reports cache usage separately; either may be 0
                # (no write/read on this call) or absent on older API versions.
                cache_creation_input_tokens = getattr(
                    response.usage, 'cache_creation_input_tokens', None
                )
                cache_read_input_tokens = getattr(
                    response.usage, 'cache_read_input_tokens', None
                )
                if input_tokens is not None and output_tokens is not None:
                    total_tokens = input_tokens + output_tokens

            # #3300: the provider's own verdict on whether the response is
            # finished. A ``max_tokens`` or ``model_context_window_exceeded``
            # stop means generation was cut inside its LAST content block; when that block is a tool call, its
            # arguments are incomplete and it must not be handed on as a call
            # to execute.
            stop_reason = getattr(response, 'stop_reason', None)
            blocks = list(response.content)
            cut_block = (
                blocks[-1]
                if stop_reason in _CUT_STOP_REASONS and blocks
                and blocks[-1].type == "tool_use"
                else None
            )
            if cut_block is not None:
                logger.warning(
                    "Dropping tool call %s from an Anthropic response cut by "
                    "%s: its arguments are incomplete",
                    tool_names.get(cut_block.name, cut_block.name), stop_reason,
                )

            # Parse response. The text is every text block in order, joined as
            # the streaming paths join their text deltas: keeping only the
            # last block dropped whatever the model wrote before it (found
            # while diagnosing #3436).
            text_blocks: List[str] = []
            parsed_tool_calls = None

            for block in blocks:
                if block is cut_block:
                    continue
                if block.type == "text":
                    text_blocks.append(block.text)
                elif block.type == "tool_use":
                    if parsed_tool_calls is None:
                        parsed_tool_calls = []
                    parsed_tool_calls.append(ToolCall(
                        id=block.id,
                        name=tool_names.get(block.name, block.name),
                        arguments=decode_tool_arguments(block.input)
                    ))
            content = "".join(text_blocks) if text_blocks else None

            notice = self._output_ceiling_notice(model, stop_reason, model_ceiling)
            if notice is not None:
                content = join_output_ceiling_notice(content, notice)

            return attach_rate_limit_headers(attach_stop_reason(LLMResponse(
                content=content,
                tool_calls=parsed_tool_calls,
                raw=response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cache_creation_input_tokens=cache_creation_input_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
            ), stop_reason), response_headers.captured)

        except LLMProtocolError as error:
            if is_execution_control_error(error) or isinstance(error, GenerationProtocolError):
                raise
            raise GenerationProtocolError(LLMResponse(
                input_tokens=input_tokens, output_tokens=output_tokens,
                total_tokens=(input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None else None),
                cache_creation_input_tokens=cache_creation_input_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
                stop_reason=stop_reason,
            ) if any(value is not None for value in (
                input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens,
            )) else None) from error
        except Exception as e:
            logger.error(
                "Anthropic API error [credential=%s]: %s",
                self._credential_identity(), type(e).__name__,
            )
            raise

    async def get_streaming_response(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, LLMResponse]]:
        """Yield plain text and one terminal response from the canonical stream."""
        async with aclosing(self._plain_stream(
            client=client, model=model, messages=messages, tools=tools,
            response_format=response_format, system_prompt=system_prompt, **kwargs,
        )) as stream:
            async for item in stream:
                yield item

    async def get_streaming_response_with_tools(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, ThinkingDelta, LLMResponse]]:
        """
        Stream response with tool call detection.

        This method streams text content as it arrives AND detects tool calls
        from the streaming events. Anthropic uses content_block events with
        different types for text vs tool_use.

        Args:
            client: Anthropic AsyncClient
            model: Model name (e.g., 'claude-sonnet-4-6')
            messages: Chat messages
            tools: Optional tools in OpenAI format (will be converted)
            response_format: Optional Pydantic model (native JSON-schema output)
            system_prompt: System prompt
            **kwargs: Additional parameters

        Yields:
            str: Text content chunks as they arrive
            LLMResponse: Terminal response at end-of-stream carrying token usage (and tool_calls when present)

        Example:
            async for item in adapter.get_streaming_response_with_tools(...):
                if isinstance(item, str):
                    print(item, end='', flush=True)  # Stream text to user
                elif isinstance(item, LLMResponse):
                    if item.has_tool_calls:
                        for tc in item.tool_calls:
                            result = execute_tool(tc)
        """
        # Optional mutable dict the service passes so a mid-stream abort can
        # still flush partial usage (#1684). Popped before building api_params
        # so it is never forwarded to the Anthropic SDK.
        usage_sink = kwargs.pop("usage_sink", None)
        _validate_sampling_parameters(kwargs)
        cancel_token: Optional[CancelToken] = kwargs.pop("cancel_token", None)
        input_tokens = output_tokens = total_tokens = None
        cache_creation_input_tokens = cache_read_input_tokens = None
        stop_reason = None
        try:
            raise_if_cancelled(cancel_token)
            filtered_messages, combined_system = self._convert_messages_to_anthropic(
                messages,
                system_prompt,
                keep_trailing_system=kwargs.get("keep_trailing_system", False),
                model=model,
            )
            
            api_params = {
                "model": self._resolve_wire_model_id(model),
                "messages": filtered_messages,
            }

            if combined_system:
                api_params["system"] = combined_system

            # Native structured output streams the JSON as ordinary text deltas.
            structured = (
                response_format is not None and issubclass(response_format, BaseModel)
            )
            if structured:
                api_params["output_config"] = _native_structured_output_config(
                    response_format
                )
            elif tools:
                api_params["tools"] = self._convert_tools_to_anthropic_format(tools)

            # Attach cache_control markers — see issue #705 and _apply_cache_control.
            api_params = self._apply_cache_control(api_params)
            api_params = self._maybe_apply_request_options(api_params, kwargs, model)
            _ensure_anthropic_beta_header(api_params, _EXTENDED_CACHE_TTL_BETA)
            # OAuth/plan route only: shape the request like Claude Code and
            # refresh the access token if it is near expiry. No-ops on the
            # API-key route. See _apply_oauth_request_shaping / CLAUDE_CODE_IDENTITY.
            api_params = self._apply_oauth_request_shaping(api_params)
            api_params, tool_names = self._project_tool_names(api_params)
            await self._ensure_fresh_oauth_token(client)
            model_ceiling = await self._apply_output_ceiling(
                client, model, api_params, kwargs, cancel_token,
            )

            logger.info(f"Starting Anthropic stream with tools for model: {model}")

            # Accumulators for tool calls
            # Anthropic sends content_block_start with tool info, then input_json_delta for args
            tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
            current_tool_block_index: Optional[int] = None
            text_content = ""
            chunk_count = 0
            # #3300: the terminal stop_reason, and the last content block the
            # stream opened — a ``max_tokens`` stop cuts that block short.
            stop_reason = None
            last_block_index: Optional[int] = None
            last_block_type: Optional[str] = None
            pending_tool_marker: Optional[ToolCallStarted] = None
            # #3492: structured text is the JSON document itself, and a string
            # field in it may quote a literal ``<think>``. The model's own
            # reasoning arrives as thinking deltas, so that text is passed
            # through verbatim rather than split on tags.
            splitter = (
                None if structured
                else ThinkingContentSplitter(provider="anthropic")
            )

            response_headers = ResponseHeaderSlot()
            async with _anthropic_stream_with_retry(
                client, api_params, route=self._route,
                response_headers=response_headers,
            ) as stream:
                stream_iter = stream.__aiter__()
                while True:
                    try:
                        event = await _next_stream_event(
                            stream_iter, cancel_token
                        )
                    except StopAsyncIteration:
                        break
                    # Handle different event types
                    event_type = getattr(event, 'type', None)

                    # Message start - contains usage info
                    if event_type == 'message_start':
                        if hasattr(event, 'message') and hasattr(event.message, 'usage'):
                            usage = event.message.usage
                            input_tokens = getattr(usage, 'input_tokens', None)
                            output_tokens = getattr(usage, 'output_tokens', None)
                            cache_creation_input_tokens = getattr(
                                usage, 'cache_creation_input_tokens', None
                            )
                            cache_read_input_tokens = getattr(
                                usage, 'cache_read_input_tokens', None
                            )
                            if usage_sink is not None and input_tokens is not None:
                                # Flush input usage immediately — Anthropic bills
                                # input the moment the request is accepted, so an
                                # abort after this must still record it (#1684).
                                usage_sink["input_tokens"] = input_tokens
                            if (
                                usage_sink is not None
                                and cache_creation_input_tokens is not None
                            ):
                                usage_sink["cache_creation_input_tokens"] = (
                                    cache_creation_input_tokens
                                )
                            if (
                                usage_sink is not None
                                and cache_read_input_tokens is not None
                            ):
                                usage_sink["cache_read_input_tokens"] = (
                                    cache_read_input_tokens
                                )

                    # Message delta - contains output token count at end
                    elif event_type == 'message_delta':
                        if hasattr(event, 'usage'):
                            output_tokens = getattr(event.usage, 'output_tokens', None)
                            if usage_sink is not None and output_tokens is not None:
                                usage_sink["output_tokens"] = output_tokens
                        # #3300: Anthropic reports why generation ended on the
                        # message_delta's ``delta`` — the only in-stream
                        # evidence that the output was cut at max_tokens.
                        stop_reason = getattr(
                            getattr(event, 'delta', None), 'stop_reason', None,
                        ) or stop_reason

                    # Content block start - marks beginning of text or tool_use block
                    elif event_type == 'content_block_start':
                        if hasattr(event, 'content_block'):
                            block = event.content_block
                            block_index = getattr(event, 'index', 0)
                            # A new block means the previous one ended
                            # whole — a max_tokens cut can only fall in the
                            # LAST block — so its held marker is now true.
                            if pending_tool_marker is not None:
                                yield pending_tool_marker
                                pending_tool_marker = None
                            last_block_index = block_index
                            last_block_type = block.type

                            if block.type == 'tool_use':
                                tool_name = tool_names.get(block.name, block.name)
                                initial_arguments = decode_tool_arguments(block.input)
                                # Start accumulating a new tool call
                                tool_calls_accumulator[block_index] = {
                                    "id": block.id,
                                    "name": tool_name,
                                    "arguments": json.dumps(initial_arguments) if initial_arguments else ""
                                }
                                current_tool_block_index = block_index

                                # The SDK 0.7.0 ToolCallStarted marker.
                                # Anthropic populates both ``id`` and ``name``
                                # at content_block_start, so we surface them
                                # in the marker — the constitutional honesty
                                # layer (#1042 layer 2 / #1045) reads this
                                # as the deterministic "stop yielding pre-tool
                                # prose" signal.
                                #
                                # #3300: held until the block is known to be
                                # whole — the next block starting, or the
                                # stream ending on anything but max_tokens.
                                # A call cut at max_tokens is dropped below;
                                # announcing it first would tell consumers a
                                # tool call is coming that never arrives.
                                # Nothing visible streams while a tool
                                # block's arguments do, so holding the marker
                                # moves no prose across it.
                                pending_tool_marker = ToolCallStarted(
                                    index=block_index,
                                    id=block.id,
                                    name=tool_name,
                                )

                    # Content block delta - actual content chunks
                    elif event_type == 'content_block_delta':
                        if hasattr(event, 'delta'):
                            delta = event.delta
                            delta_type = getattr(delta, 'type', None)

                            if delta_type == 'text_delta':
                                # Text content - yield immediately
                                text = getattr(delta, 'text', '')
                                if text:
                                    chunk_count += 1
                                    items = (
                                        [text] if splitter is None
                                        else splitter.feed(text)
                                    )
                                    for item in items:
                                        if isinstance(item, str):
                                            text_content += item
                                        yield item

                            elif delta_type == 'thinking_delta':
                                thinking = getattr(delta, 'thinking', None)
                                if thinking is None:
                                    thinking = getattr(delta, 'text', None)
                                if thinking:
                                    yield ThinkingDelta(thinking, provider="anthropic")

                            elif delta_type == 'input_json_delta':
                                # Tool input JSON chunk - accumulate
                                partial_json = getattr(delta, 'partial_json', '')
                                if partial_json and current_tool_block_index is not None:
                                    if current_tool_block_index in tool_calls_accumulator:
                                        tool_calls_accumulator[current_tool_block_index]["arguments"] += partial_json

                    # Content block stop - marks end of a block
                    elif event_type == 'content_block_stop':
                        # Reset current tool block when it ends
                        current_tool_block_index = None

            logger.info(f"Stream completed. Text chunks: {chunk_count}, Tool calls: {len(tool_calls_accumulator)}")
            for item in (splitter.flush() if splitter is not None else ()):
                if isinstance(item, str):
                    text_content += item
                yield item

            # #3300: a marker still held belongs to the LAST block. It is
            # announced unless a cut stop reason cut that block — then the call is
            # dropped just below and never announced.
            if (
                pending_tool_marker is not None
                and stop_reason not in _CUT_STOP_REASONS
            ):
                yield pending_tool_marker

            # #3300: a cut stop (max_tokens, or the context window filling)
            # falls in the last block the stream opened. When that block is a tool call its arguments are incomplete, so
            # it is not handed on as a call to execute.
            if (
                stop_reason in _CUT_STOP_REASONS
                and last_block_type == 'tool_use'
                and last_block_index in tool_calls_accumulator
            ):
                cut_call = tool_calls_accumulator.pop(last_block_index)
                logger.warning(
                    "Dropping tool call %s from an Anthropic stream cut by "
                    "%s: its arguments are incomplete", cut_call["name"],
                    stop_reason,
                )

            # Assemble any tool calls collected during the stream.
            parsed_tool_calls = None
            if tool_calls_accumulator:
                parsed_tool_calls = []
                for tc_data in tool_calls_accumulator.values():
                    args = decode_tool_arguments(tc_data["arguments"] or "{}")

                    parsed_tool_calls.append(ToolCall(
                        id=tc_data["id"],
                        name=tc_data["name"],
                        arguments=args
                    ))

            # Calculate total tokens
            total_tokens = None
            if input_tokens is not None and output_tokens is not None:
                total_tokens = input_tokens + output_tokens

            # #3300: the text has already streamed, so a cut at the model's
            # own ceiling is marked by a final chunk — and carried on the
            # terminal response's content, which mirrors what was shown.
            notice = self._output_ceiling_notice(model, stop_reason, model_ceiling)
            if notice is not None:
                notice_chunk = output_ceiling_notice_chunk(
                    notice, follows_text=bool(text_content),
                )
                text_content += notice_chunk
                yield notice_chunk

            # Always emit a terminal LLMResponse carrying token usage, even for
            # text-only / structured turns. The service layer meters streamed
            # turns from this terminal response; previously it was emitted ONLY
            # when tool calls were present (nested under `if
            # tool_calls_accumulator`), so text-only streams — the common case —
            # dropped their token usage entirely, a silent billing undercount.
            # Consumers read this only for tool_calls / usage; visible content
            # was already streamed as chunks.
            yield attach_rate_limit_headers(attach_stop_reason(LLMResponse(
                content=text_content if text_content else None,
                tool_calls=parsed_tool_calls,
                raw=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cache_creation_input_tokens=cache_creation_input_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
            ), stop_reason), response_headers.captured)

        except LLMProtocolError as error:
            if is_execution_control_error(error) or isinstance(error, GenerationProtocolError):
                raise
            raise GenerationProtocolError(LLMResponse(
                input_tokens=input_tokens, output_tokens=output_tokens,
                total_tokens=(input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None else None),
                cache_creation_input_tokens=cache_creation_input_tokens,
                cache_read_input_tokens=cache_read_input_tokens,
                stop_reason=stop_reason,
            ) if any(value is not None for value in (
                input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens,
            )) else None) from error
        except Exception as e:
            logger.error(
                "Anthropic streaming with tools failed [credential=%s]: %s",
                self._credential_identity(), type(e).__name__,
            )
            raise

    async def continue_with_tool_results(
        self,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Continue conversation after executing tool calls.

        Anthropic expects tool results in a specific format with tool_use_id.
        """
        extended_messages = messages.copy()

        # Anthropic expects a user message with tool_result blocks
        tool_result_content = []
        for result in tool_results:
            tool_result_content.append({
                "type": "tool_result",
                "tool_use_id": result["tool_call_id"],
                "content": result["content"]
            })

        extended_messages.append({
            "role": "user",
            "content": tool_result_content
        })

        return await self.get_response(
            client=client,
            model=model,
            messages=extended_messages,
            tools=tools,
            system_prompt=system_prompt,
            **kwargs
        )

    @native_sdk_operation
    async def list_models(self, client: Any = None) -> List[ModelInfo]:
        """List available models from Anthropic API.

        ``client`` is accepted for contract symmetry with
        :meth:`get_response` (the SDK 0.5.0 contract requires the
        framework-initialized client be passed to discovery so routes
        with custom ``base_url`` reach the right endpoint). This
        implementation uses an ``httpx2.AsyncClient`` directly because
        the Anthropic ``/v1/models`` endpoint does not require the
        Anthropic SDK client; the parameter is ignored here.

        Uses the /v1/models endpoint to discover available Claude models.
        See: https://docs.anthropic.com/en/api/models

        Returns:
            List of ModelInfo objects for each available model
        """
        try:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                logger.warning("ANTHROPIC_API_KEY not set, returning empty model list")
                return []

            async with owned_native_http_client(httpx2.AsyncClient()) as client:
                retain_native_execution_http_client_close(client)
                response = await client.get(
                    "https://api.anthropic.com/v1/models",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    timeout=HTTP_TIMEOUT_DEFAULT
                )
                response.raise_for_status()
                data = response.json()

            models = []
            for model_data in data.get("data", []):
                # Keep API-key and OAuth discovery metadata identical.
                models.append(anthropic_model_info(model_data))
            self._learn_output_ceilings(models)

            logger.info(f"Anthropic returned {len(models)} models")
            return models

        except httpx2.HTTPStatusError as e:
            logger.error(f"Anthropic API HTTP error: {e.response.status_code} - {e.response.text}")
            if is_execution_control_error(e):
                raise
            return []
        except httpx2.RequestError as e:
            logger.error(f"Anthropic API connection error: {e}")
            if is_execution_control_error(e):
                raise
            return []
        except Exception as e:
            logger.error(f"Failed to list Anthropic models: {e}", exc_info=True)
            if is_execution_control_error(e):
                raise
            return []

    # ---- Provider metadata (SDK 0.6.0) -------------------------------------

    def cost_per_1m_tokens(self) -> Optional[Dict[str, float]]:
        # Sonnet-class pricing as the conservative default; framework
        # cost-aware routing reads ModelInfo for per-model overrides
        # when the council needs Haiku/Opus precision.
        return {"input": 3.00, "output": 15.00}

    def substrate_type(self) -> Optional[str]:
        return "claude"

    def display_name(self) -> Optional[str]:
        return "Anthropic"

    def key_env_var(self) -> Optional[str]:
        return "ANTHROPIC_API_KEY"

    def deliberation_style(self) -> Optional[str]:
        # Claude shines on careful, single-pass deliberation with
        # extended-thinking budgets — sequential routing gets the most
        # out of it. Fast-and-cheap parallel rounds belong to other
        # vendors.
        return "sequential"
