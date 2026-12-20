"""
Ollama LLM Adapter

Adapter for local Ollama instance with support for:
- Tool/function calling (Ollama 0.4+)
- Streaming responses
- Vision models (llama-vision, llava)
- Structured output via JSON schema (Pydantic models)
- API-based model discovery
"""

from contextlib import aclosing
import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from kestrel_sovereign._async_ownership import await_owned_task
from kestrel_sovereign.execution_custody import (
    owned_native_http_client, native_sdk_operation,
    owned_execution_stream, close_native_execution_stream, retain_native_execution_http_client_close,
    is_execution_control_error,
    current_execution_custody, bind_execution_cleanup, require_execution_work,
    execution_terminal_error, retained_execution_error,
)
from collections.abc import Mapping
from typing import (
    Any, AsyncIterator, Awaitable, Dict, List, Optional, Tuple, Type, TypeVar,
    Union, TYPE_CHECKING,
)

import httpx
from pydantic import BaseModel

from .completion_protocol import decode_tool_arguments
from .adapter import (
    LLMAdapter,
    LLMResponse,
    ReportedUsage,
    ThinkingContentSplitter,
    ThinkingDelta,
    ToolCall,
    split_thinking_from_content,
)
from .lifecycle import harvest_llm_close_task, llm_close_observation_control, start_llm_close_task
from kestrel_sdk.llm import (
    ProviderCapabilities,
    RawResponse,
    StructuredOutputMode,
    ToolStreamingMode,
    VisionInputMode,
)
from kestrel_sdk.llm.decisions import (
    DecisionModelInfo,
    DecisionTransportError,
    ValidatedDecisionRequest,
)
from .call_progress import report_call_progress
from .cancellation import (
    CancelToken,
    anext_or_cancelled,
    await_or_cancelled,
    raise_if_cancelled,
)
from .decisions.http import post_systemone, systemone_body
from .discovery_deadline import (
    DEFAULT_DISCOVERY_ROUTE_DEADLINE_SECONDS,
    DISCOVERY_ROUTE_DEADLINE_KEY,
    discovery_route_deadline_seconds,
)
from .model_metadata import ModelInfo, ModelCategory
from .image_utils import get_base64_only
from .generation_gate import NoCompletionEvidenceError
from .output_ceiling import (
    OutputCapReachedError,
    attach_stop_reason,
    reported_token_limit,
)
from .retry import with_retry

# Optional ollama import (not available in remote-only containers)
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    ollama = None
    OLLAMA_AVAILABLE = False

if TYPE_CHECKING:
    import ollama
    from .embedding_discovery import EmbeddingModelInfo

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Ollama's published ``/v1/systemone`` limits (docs.ollama.com/api/systemone,
#: v0.35): 1–64 questions, 2–26 options, 64 KiB body without images. Ollama
#: evaluates questions one after another on Qwen3.5-family models.
OLLAMA_DECISION_MAX_QUESTIONS = 64
OLLAMA_DECISION_MAX_OPTIONS = 26
OLLAMA_DECISION_MAX_REQUEST_BYTES = 64 * 1024

#: Ollama's ``done_reason`` for a generation that stopped at ``num_predict``.
_LENGTH_DONE_REASON = "length"


def _options_mapping(value: Any) -> Dict[str, Any]:
    """A chat call's merged ``options`` as a dict its output budget can be set on.

    ``RequestOptions.raw`` may replace the dict with an ``ollama.Options`` model
    or with ``None``; both still carry the budget. Anything else is not an
    Ollama options value and fails the call.
    """
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    raise TypeError(
        f"Ollama chat options must be a mapping or ollama.Options, got "
        f"{type(value).__name__}"
    )


def _show_field(info: Any, name: str) -> Any:
    if isinstance(info, dict):
        return info.get(name)
    return getattr(info, name, None)


def _num_ctx(parameters: Any) -> Optional[int]:
    """The serving ``num_ctx`` from ``/api/show`` ``parameters`` text, if set.

    This is the effective limit; ``model_info.<arch>.context_length`` is the
    base model's, which for decision fine-tunes is far larger than what the
    model is served with (Nimble: 256K base, ``num_ctx 8194``).
    """
    if not isinstance(parameters, str):
        return None
    for line in parameters.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "num_ctx":
            try:
                value = int(parts[1])
            except ValueError:
                return None
            return value if value > 0 else None
    return None


def _reported_counts(payload: Any) -> tuple[Any, Any]:
    """Return ``(prompt_eval_count, eval_count)`` from an Ollama chat payload:
    the input and output tokens Ollama reports, on a reply or on the final
    (``done``) chunk of a stream. Either is ``None`` when not reported."""
    if isinstance(payload, dict):
        return payload.get("prompt_eval_count"), payload.get("eval_count")
    return (
        getattr(payload, "prompt_eval_count", None),
        getattr(payload, "eval_count", None),
    )


def _extract_message_fields(payload: Any) -> tuple[Optional[str], Optional[str]]:
    """Return ``(thinking, content)`` from an Ollama chat payload.

    Handles both dict shapes (raw HTTP / aiohttp paths) and the Pydantic-
    style ``ChatResponse`` objects returned by the ollama-python SDK.
    ``thinking`` is the native ``message.thinking`` field populated by
    Ollama for thinking-capable models (Gemma 4, gpt-oss, etc.); empty
    or missing fields are returned as ``None`` rather than ``""`` so
    callers can branch with a simple truthiness check.
    """
    if payload is None:
        return None, None

    if isinstance(payload, dict):
        message = payload.get("message") or {}
        if not isinstance(message, dict):
            return None, None
        thinking = message.get("thinking")
        content = message.get("content")
    else:
        message = getattr(payload, "message", None)
        if message is None:
            return None, None
        thinking = getattr(message, "thinking", None)
        content = getattr(message, "content", None)

    return (thinking or None), (content or None)


def _is_names(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(member, str) for member in value)


def _without_orphans(projected: Dict[str, Any], kept_beside_ref: tuple) -> Dict[str, Any]:
    """``projected`` less the fields that would constrain more once the SDK
    drops their partner.

    The SDK drops a ``$ref``, and in drafts before 2019-09 nothing beside
    one applies, so only ``kept_beside_ref`` stays beside it. It drops
    ``prefixItems`` too, and ``items`` beside them applies only past them.
    """
    if "$ref" in projected:
        projected = {key: projected[key] for key in ("$ref", *kept_beside_ref) if key in projected}
    if "prefixItems" in projected:
        projected.pop("items", None)
    return projected


def _ollama_property(schema: Any) -> Any:
    """One property's schema as the SDK's ``Parameters.Property`` takes it:
    a ``type`` that is not a string or list of strings, a ``description``
    that is not a string, or an ``enum`` that is not a list is dropped, and
    a schema that is not an object (``true``) becomes ``{}``. Beside a
    ``$ref`` only its ``description`` stays."""
    if not isinstance(schema, dict):
        return {}
    projected = _without_orphans(dict(schema), ("description",))
    member_type = projected.get("type")
    if "type" in projected and not (isinstance(member_type, str) or _is_names(member_type)):
        del projected["type"]
    if "description" in projected and not isinstance(projected["description"], str):
        del projected["description"]
    if "enum" in projected and not isinstance(projected["enum"], list):
        del projected["enum"]
    return projected


def _ollama_parameters(parameters: Any) -> Any:
    """A tool's JSON Schema as the Ollama SDK's ``Tool.Function.Parameters``
    takes it.

    The SDK validates each tool with pydantic models, keeping only the
    fields they declare (a property's ``type``, ``items``, ``description``
    and ``enum``) and refusing the whole request over a value outside them.
    An isolated service's schema reaches the adapter whole (#3925), so one
    tool advertising ``{"anything": true}`` or a root ``["object", "null"]``
    would otherwise fail every Ollama turn it is offered on. This is the
    one place such a schema is weakened for Ollama.

    A tool's arguments are always an object, and the SDK can send no other
    root ``type``: one that says anything else is dropped, and the SDK sends
    ``"object"``. Below the root every rule keeps what the schema says or
    admits more than it does: a ``required`` that is not a list of names is
    dropped, a property whose schema is ``false`` is omitted, each property
    is projected by :func:`_ollama_property`, and beside a root ``$ref``
    only ``type`` and ``$defs`` stay. The tool definition itself is not
    edited.
    """
    if not isinstance(parameters, dict):
        return parameters
    projected = _without_orphans(dict(parameters), ("type", "$defs"))
    if "type" in projected and projected["type"] not in (None, "object"):
        del projected["type"]
    if "required" in projected and not _is_names(projected["required"]):
        del projected["required"]
    properties = projected.get("properties")
    if isinstance(properties, dict):
        projected["properties"] = {
            name: _ollama_property(schema)
            for name, schema in properties.items()
            if schema is not False
        }
    elif properties is not None:
        del projected["properties"]
    return projected


def _ollama_tools(tools: List[Dict[str, Any]]) -> List[Any]:
    """OpenAI-format tool definitions with their parameters projected by
    :func:`_ollama_parameters`; anything else is passed on for the SDK to
    judge."""
    projected = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and "parameters" in function:
            tool = {**tool, "function": {
                **function, "parameters": _ollama_parameters(function["parameters"]),
            }}
        projected.append(tool)
    return projected



# Go's time.ParseDuration grammar, which Ollama applies to a string
# keep_alive: "0", or signed number-and-unit pairs such as "24h" or "1h30m".
# A bare number in a string ("-1", "3600") is refused by the server.
_KEEP_ALIVE_UNIT_NS = {
    "ns": 1, "us": 1_000, "\u00b5s": 1_000, "\u03bcs": 1_000, "ms": 1_000_000,
    "s": 1_000_000_000, "m": 60_000_000_000, "h": 3_600_000_000_000,
}
_KEEP_ALIVE_PART = r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|\u00b5s|\u03bcs|ms|s|m|h)"
_KEEP_ALIVE_DURATION = re.compile(rf"([-+]?)(0|(?:{_KEEP_ALIVE_PART})+)")
_KEEP_ALIVE_PARTS = re.compile(_KEEP_ALIVE_PART)
# Go's time.Duration is an int64 count of nanoseconds; Ollama refuses more.
_MAX_KEEP_ALIVE_NS = 2**63 - 1


def _validated_keep_alive(value):
    """Return ``value`` as Ollama accepts ``keep_alive``, or raise.

    A number is seconds, and a negative number keeps the model loaded
    indefinitely. A string must be a Go duration such as ``"24h"`` or
    ``"1h30m"``: Ollama refuses a bare number in a string, so ``"-1"`` is
    refused here too, as are non-finite numbers and durations past Go's
    limit. Anything else fails the route at construction, because a request
    Ollama refuses would fail every embedding.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # abs(inf) and nan both fail this bound, so it also refuses non-finite values.
        if abs(value) * 1_000_000_000 <= _MAX_KEEP_ALIVE_NS:
            return value
    elif isinstance(value, str):
        text = value.strip()
        match = _KEEP_ALIVE_DURATION.fullmatch(text)
        if match:
            total = sum(
                float(number) * _KEEP_ALIVE_UNIT_NS[unit]
                for number, unit in _KEEP_ALIVE_PARTS.findall(match.group(2))
            )
            if total <= _MAX_KEEP_ALIVE_NS:
                return text
    raise ValueError(
        f"Ollama embedding_keep_alive must be a number of seconds (-1 keeps the model "
        f"loaded) or a duration string such as '24h', got {value!r}"
    )


class OllamaAdapter(LLMAdapter):
    """
    Adapter for interacting with a local Ollama instance.

    Supports:
    - Chat completions with tool calling (Ollama 0.4+)
    - Streaming responses
    - Vision models with base64 images
    """

    DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
    DEFAULT_EMBEDDING_DIM = 768
    #: Output cap sent as ``num_predict`` on every chat call unless the route
    #: configures ``max_output_tokens`` (#3552).
    DEFAULT_MAX_OUTPUT_TOKENS = 4096

    def __init__(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        discovery_timeout_seconds: Optional[float] = None,
        embedding_keep_alive: Optional[Union[int, float, str]] = None,
    ):
        """Ollama is a local runtime; embeddings default to nomic-embed-text.

        A route may pin a different open-weight model (#2290) — e.g.
        ``qwen3-embedding-0.6b`` served locally to share a coordinate space
        with the same weights served in the cloud. ``embedding_dim`` is
        forwarded as the ``dimensions`` param for Matryoshka-capable models and
        keys the model-identity embedding space (``<model>@<dim>``).

        ``max_output_tokens`` is the route's output cap (#3552). Ollama itself
        applies none, so without one a small model stuck in a repetition loop
        generates until its context is exhausted while the turn waits on it.

        ``embedding_keep_alive`` is sent as Ollama's ``keep_alive`` on every
        embedding request: how long the server keeps the embedding model loaded
        after the request (a duration string such as ``"24h"``, seconds as a
        number, or the number ``-1`` for indefinitely). Every turn embeds its query, and Ollama's default of five
        minutes lets a model shared with other workloads be evicted between
        turns, so the next turn waits for a reload (#4578). Unset leaves the
        server default.

        ``discovery_timeout_seconds`` bounds each listing operation (the chat,
        embedding and decision catalogs), defaulting to the per-route discovery
        deadline (#3646). Only listing: the route's chat client carries no
        timeout, and generation is bounded elsewhere.
        """
        if discovery_timeout_seconds is None:
            discovery_timeout_seconds = DEFAULT_DISCOVERY_ROUTE_DEADLINE_SECONDS
        self._discovery_timeout_seconds = discovery_route_deadline_seconds(
            {DISCOVERY_ROUTE_DEADLINE_KEY: discovery_timeout_seconds}
        )
        if max_output_tokens is None:
            max_output_tokens = self.DEFAULT_MAX_OUTPUT_TOKENS
        cap = reported_token_limit(max_output_tokens)
        if cap is None:
            raise ValueError(
                f"Ollama max_output_tokens must be a positive integer, got "
                f"{max_output_tokens!r}"
            )
        self._max_output_tokens = cap
        self._embedding_model = (
            str(embedding_model) if embedding_model else self.DEFAULT_EMBEDDING_MODEL
        )
        self._embedding_dim = (
            int(embedding_dim) if embedding_dim else self.DEFAULT_EMBEDDING_DIM
        )
        # Only forward the ``dimensions`` param when a route explicitly pinned an
        # embedding model/dim (#2290). The bare default (nomic-embed-text) is a
        # fixed-768 model with no Matryoshka truncation, and the native
        # ``client.embed`` should not receive an unrequested ``dimensions``
        # kwarg — so an unconfigured adapter behaves exactly as before.
        self._embedding_configured = (
            embedding_model is not None or embedding_dim is not None
        )
        self._embedding_keep_alive = _validated_keep_alive(embedding_keep_alive)
        self._discovery_clients = {}
        self._discovery_borrowers = {}
        self._discovery_closed = False
        self._discovery_control = None

    def _retain_discovery_control(self, error):
        if is_execution_control_error(error):
            # Once fenced, no new discovery borrower can enter. This finite
            # aggregate is bounded by already admitted original owners, not
            # an append-only catalog history. Never retain observer withdrawal.
            self._discovery_control = execution_terminal_error(
                self._discovery_control, error, retain_originals=True,
                isolate_control_originals=True,
            )

    async def _retire_discovery_client(self, client, scopes):
        if client not in self._discovery_clients:
            # A concurrent borrower/retirement waiter already joined the SAME
            # successful close. Failed closes are never removed from this map.
            if self._discovery_control is not None:
                raise retained_execution_error(self._discovery_control)
            return
        # The native client owns its canonical close registry. The adapter's
        # existing map retains that SAME Task, not another wrapper/registry
        # capable of spending a second physical close. Successful private
        # clients can leave both the adapter inventory and its object graph.
        key = "ollama-discovery-pool"
        try:
            with bind_execution_cleanup(self, scopes):
                task = start_llm_close_task(client, key, client.aclose, resource=client)
        except BaseException as error:
            self._retain_discovery_control(vars(client).get("_llm_close_control"))
            self._retain_discovery_control(error)
            raise
        self._discovery_clients[client] = task
        outcome = await await_owned_task(task) if task is not None else None
        failure = harvest_llm_close_task(client, key, task, observation_error=llm_close_observation_control(outcome)) if task is not None else None
        publication = vars(client).get("_llm_close_control")
        self._retain_discovery_control(failure)
        self._retain_discovery_control(publication)
        if failure is None:
            self._discovery_clients.pop(client, None)
        terminal = execution_terminal_error(
            self._discovery_control, failure, publication,
            outcome.error if outcome is not None else None,
            outcome.cancellation if outcome is not None else None,
            retain_originals=True, isolate_control_originals=True,
        )
        if terminal is not None:
            raise terminal

    @asynccontextmanager
    async def _discovery_client(self, client=None):
        if self._discovery_control is not None:
            raise retained_execution_error(self._discovery_control)
        require_execution_work(self)
        if self._discovery_closed:
            raise RuntimeError("Ollama discovery owner is retired")
        if client is not None:
            yield client
            return  # Borrowed route clients belong to the service, not this call.
        scopes = current_execution_custody(self)
        client = ollama.AsyncClient()
        native = client._client
        self._discovery_clients[native] = None
        borrower = asyncio.get_running_loop().create_future()
        self._discovery_borrowers[native] = borrower
        original = None
        try:
            retain_native_execution_http_client_close(native)
            yield client
        except BaseException as error:
            original = error
        finally:
            # The borrower has exited native discovery before a concurrent
            # shutdown may retire its transport. This is not a close receipt.
            borrower.set_result(None)
            self._discovery_borrowers.pop(native, None)
        try:
            await self._retire_discovery_client(native, scopes)
        except BaseException as error:
            original = execution_terminal_error(
                original, error, retain_originals=True, isolate_control_originals=True,
            )
        if original is not None:
            raise original

    async def aclose(self):
        """Join exact discovery pool owners; a failed close is never repeated."""
        self._discovery_closed = True
        terminal = self._discovery_control
        for client in tuple(self._discovery_clients):
            try:
                borrower = self._discovery_borrowers.get(client)
                if borrower is not None:
                    joined = await await_owned_task(borrower)
                    terminal = execution_terminal_error(
                        terminal, joined.error, joined.cancellation,
                        retain_originals=True, isolate_control_originals=True,
                    )
                await self._retire_discovery_client(client, current_execution_custody(self))
            except BaseException as error:
                terminal = execution_terminal_error(
                    terminal, error, retain_originals=True, isolate_control_originals=True,
                )
        if terminal is not None:
            raise terminal

    def provider_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_streaming=True,
            supports_vision=True,
            supports_structured_output=True,
            supports_embeddings=True,
            supports_raw_passthrough=True,
            # Ollama >= 0.35 serves /v1/systemone; which installed models are
            # decision models is discovery state (#3424).
            supports_decisions=True,
            structured_output_mode=StructuredOutputMode.SCHEMA_FORMAT,
            tool_streaming_mode=ToolStreamingMode.NONSTREAM_FALLBACK,
            vision_input_mode=VisionInputMode.OLLAMA_IMAGES,
            embedding_model=self._embedding_model,
            embedding_dim=self._embedding_dim,
            raw_operations=("chat", "generate", "embed", "show", "list", "ps", "pull"),
            model_dependent=("tools", "vision", "structured_output"),
            notes=(
                "Tool and vision support are model-dependent in Ollama.",
                "Structured output passes a JSON schema via Ollama's format option.",
                "Ollama is a local runtime: no batch/files/prompt-cache/token-count "
                "platform APIs. Ollama-specific options (keep_alive, num_ctx, "
                "options, think) flow via RequestOptions.raw; raw_request reaches "
                "ollama client methods (pull/show/ps/...).",
            ),
        )

    def contract_features(self) -> frozenset:
        return frozenset({"raw_passthrough"})

    def apply_request_options(
        self,
        request_kwargs: Dict[str, Any],
        options: Any,
        *,
        model: str,
    ) -> Dict[str, Any]:
        """Translate neutral request options into Ollama request kwargs.

        Ollama exposes no effort/thinking-budget/prompt-cache/server-tool
        request parameters, so the structured neutral fields don't map. The
        ``raw`` escape hatch is honored — merged into the outbound request — so
        callers can pass Ollama-native options (``keep_alive``, ``num_ctx``,
        ``options``, ``think``, ...).
        """
        out = request_kwargs
        raw = getattr(options, "raw", None)
        if isinstance(raw, dict):
            for key, value in raw.items():
                # Deep-merge the nested ``options`` dict so a raw escape hatch
                # composes with the sampling options already built from
                # neutral kwargs (temperature) instead of replacing them
                # wholesale; per-key, raw wins. The chat paths then clamp
                # ``num_predict`` to the route's cap (#3552).
                if (
                    key == "options"
                    and isinstance(value, dict)
                    and isinstance(out.get("options"), dict)
                ):
                    merged = dict(out["options"])
                    merged.update(value)
                    out["options"] = merged
                else:
                    out[key] = value
        return out

    def _maybe_apply_request_options(
        self, extra_kwargs: Dict[str, Any], call_kwargs: Dict[str, Any], model: str
    ) -> Dict[str, Any]:
        """Apply RequestOptions into the outbound chat kwargs when the caller
        passed ``request_options`` — invoked from the chat request paths so the
        advertised supports_raw_passthrough capability actually takes effect
        rather than being silently dropped."""
        options = call_kwargs.get("request_options")
        if options is not None:
            extra_kwargs = self.apply_request_options(extra_kwargs, options, model=model)
        return extra_kwargs

    def _chat_kwargs(
        self,
        extra_kwargs: Dict[str, Any],
        call_kwargs: Dict[str, Any],
        model: str,
    ) -> Tuple[Dict[str, Any], int]:
        """Finish one chat call's request kwargs; return them and its output budget.

        The budget is computed once, after ``RequestOptions.raw`` is merged
        (#3552): the route's cap, lowered by a caller's ``max_tokens`` or a raw
        ``options.num_predict`` that asks for fewer tokens. A value that is not
        a positive integer, or is larger than the cap, cannot remove or raise
        it. The request sends this budget as ``num_predict``, and the stream
        guard bounds by the same value.
        """
        options: Dict[str, Any] = {}
        if "temperature" in call_kwargs:
            options["temperature"] = call_kwargs["temperature"]
        extra_kwargs["options"] = options
        extra_kwargs = self._maybe_apply_request_options(extra_kwargs, call_kwargs, model)
        merged = _options_mapping(extra_kwargs.get("options"))
        budget = self._max_output_tokens
        for requested in (call_kwargs.get("max_tokens"), merged.get("num_predict")):
            limit = reported_token_limit(requested)
            if limit is not None and limit < budget:
                budget = limit
        merged["num_predict"] = budget
        extra_kwargs["options"] = merged
        return extra_kwargs, budget

    def _output_cap_reached(
        self,
        model: str,
        budget: int,
        *,
        done_reason: Optional[str] = None,
        input_tokens: Any = None,
        output_tokens: Any = None,
    ) -> OutputCapReachedError:
        """The failure for a generation that stopped at its output budget.

        Raised for a stop at any budget, the route's or a smaller one the call
        asked for: an unfinished response is never an answer. The error
        carries the token counts Ollama reported for the attempt, and none of
        its text, so the failed attempt is recorded with the tokens it
        consumed (#3577).
        """
        return OutputCapReachedError(
            provider="ollama", model=model, cap=budget,
            route_cap=self._max_output_tokens,
            stop_reason=done_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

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
        """Escape hatch for Ollama client methods the typed surface doesn't cover
        (e.g. ``pull``, ``show``, ``ps``). Routes a named ``operation`` through
        the initialized Ollama client so host/transport are reused. Path-based
        passthrough is unsupported (the typed client owns the endpoint mapping)."""
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        if not operation:
            raise ValueError(
                "raw_request requires a named Ollama client operation "
                "(e.g. 'show', 'pull', 'ps')"
            )
        target: Any = client
        for part in operation.split("."):
            target = getattr(target, part)
        if isinstance(payload, dict) or payload is None:
            result = await target(**{**(payload or {}), **kwargs})
        else:
            result = await target(payload, **kwargs)
        return RawResponse(operation=operation, data=result, raw=result)

    @staticmethod
    def _client_host(client: Any) -> Optional[str]:
        """The daemon URL the route's ``ollama.AsyncClient`` was built for."""
        http_client = getattr(client, "_client", None)
        return str(getattr(http_client, "base_url", "") or "") or None

    async def probe_reachable(
        self,
        client: Any,
        *,
        base_url: Optional[str] = None,
        timeout: float = 1.5,
    ) -> Optional[bool]:
        """Probe Ollama's lightweight model-tags endpoint."""
        host = base_url or self._client_host(client)
        if not host:
            return None

        url = f"{str(host).rstrip('/')}/api/tags"
        try:
            async with owned_native_http_client(httpx.AsyncClient(timeout=timeout)) as http:
                retain_native_execution_http_client_close(http)
                response = await http.get(url)
            return response.status_code < 500
        except httpx.HTTPError as error:
            if is_execution_control_error(error):
                raise
            return False

    def embedding_space_id(self) -> Optional[str]:
        """Model-identity embedding-space key for this local route (#2290).

        Keyed on the served open-weight model + dimension (``<model>@<dim>``),
        NOT on ``"ollama"``. This is what lets a locally-served open-weight
        model (e.g. ``qwen3-embedding-0.6b`` at 768 dims →
        ``qwen3-embedding-0.6b@768``) share a coordinate space with the SAME
        weights served in the cloud (OpenRouter emits the identical key).
        Matryoshka truncation makes the same model at a different dimension a
        different space, so the dim is part of the key. Returns ``None`` when no
        embedding model / dimension is configured (nothing to stamp).
        """
        if not self._embedding_model or not self._embedding_dim:
            return None
        upstream = self._embedding_model.split("/", 1)[-1]
        return f"{upstream}@{int(self._embedding_dim)}"

    def _embed_kwargs(self, dimensions: Optional[int]) -> Dict[str, Any]:
        """Build optional embed kwargs, forwarding ``dimensions`` for Matryoshka.

        Ollama's OpenAI-compatible ``/v1/embeddings`` honors ``dimensions`` for
        MRL-capable models (qwen3-embedding: 32 → native). Fall back to the
        route-configured dim so a pinned local member truncates to the SAME
        dimension its cloud sibling does. Only sent when known, so models that
        don't support truncation are unaffected.
        """
        if dimensions is not None:
            dim = dimensions
        elif self._embedding_configured:
            dim = self._embedding_dim
        else:
            dim = None
        embed_kwargs: Dict[str, Any] = {"dimensions": int(dim)} if dim else {}
        if self._embedding_keep_alive is not None:
            embed_kwargs["keep_alive"] = self._embedding_keep_alive
        return embed_kwargs

    @staticmethod
    def _report_embedding_usage(
        usage_sink: Optional[ReportedUsage], response: Any
    ) -> None:
        """Copy ``/api/embed``'s ``prompt_eval_count`` into ``usage_sink`` (#3426)."""
        if usage_sink is None:
            return
        if isinstance(response, dict):
            tokens, served = response.get("prompt_eval_count"), response.get("model")
        else:
            tokens = getattr(response, "prompt_eval_count", None)
            served = getattr(response, "model", None)
        usage_sink.add(input_tokens=tokens, model=served)

    @native_sdk_operation
    async def aembed(
        self,
        client: "ollama.AsyncClient",
        text: str,
        *,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        usage_sink: Optional[ReportedUsage] = None,
        **kwargs: Any,
    ) -> Optional[List[float]]:
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        try:
            response = await client.embed(
                model=model or self._embedding_model,
                input=text,
                **self._embed_kwargs(dimensions),
            )
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            logger.warning("Ollama embedding failed: %s", exc)
            return None
        self._report_embedding_usage(usage_sink, response)
        embeddings = response.get("embeddings", []) if isinstance(response, dict) else getattr(response, "embeddings", [])
        return list(embeddings[0]) if embeddings else None

    @native_sdk_operation
    async def aembed_batch(
        self,
        client: "ollama.AsyncClient",
        texts: List[str],
        *,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        usage_sink: Optional[ReportedUsage] = None,
        **kwargs: Any,
    ) -> List[Optional[List[float]]]:
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        if not texts:
            return []
        try:
            response = await client.embed(
                model=model or self._embedding_model,
                input=texts,
                **self._embed_kwargs(dimensions),
            )
        except Exception as exc:
            if is_execution_control_error(exc):
                raise
            logger.warning("Ollama batch embedding failed: %s", exc)
            return [None] * len(texts)
        self._report_embedding_usage(usage_sink, response)
        embeddings = response.get("embeddings", []) if isinstance(response, dict) else getattr(response, "embeddings", [])
        out = [list(item) if item is not None else None for item in embeddings]
        return (out + [None] * len(texts))[:len(texts)]

    def create_messages(
        self,
        user_prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        images: Optional[List[Union[str, bytes]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Creates messages for Ollama.

        Ollama expects content as plain string, not OpenAI's structured format.
        Images are passed as base64 in a separate 'images' key.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if user_prompt or images:
            msg = {"role": "user", "content": user_prompt or ""}

            # Handle images for vision models using centralized image_utils
            # Pass provider for auto-resize to Ollama's 1120x1120 limit
            if images:
                images_data = get_base64_only(images, provider="ollama")
                if images_data:
                    msg["images"] = images_data

            messages.append(msg)

        return messages

    async def _final_chat_response(
        self, client, *, model, messages, request, budget, cancel_token,
    ):
        """Collect one logical completion from the original native SDK stream.

        The SDK stream is lazy: acquisition alone does not perform HTTP. Retry
        the complete acquire/read/aggregate operation, just as the former
        eager chat call did. No content or incomplete tool call escapes here.
        """
        async def once():
            stream = await client.chat(model=model, messages=messages,
                                       stream=True, **request)
            content, thinking, tool_calls, logprobs = [], [], [], []
            content_seen = thinking_seen = False
            logprobs_seen = False
            input_tokens = output_tokens = None
            generated_chunks = 0
            terminal = None
            try:
                chunks = stream.__aiter__()
                while True:
                    try:
                        chunk = await anext_or_cancelled(chunks, cancel_token)
                    except StopAsyncIteration:
                        break
                    # Genuine parsed provider events only, never polling,
                    # request start or private text in the observation channel.
                    report_call_progress()
                    if terminal is not None:
                        raise ValueError("Ollama sent an event after its terminal response")
                    message = chunk.message
                    raw_content = message.content
                    raw_thinking = message.thinking
                    calls = message.tool_calls
                    probabilities = chunk.logprobs
                    if probabilities is not None:
                        logprobs_seen = True
                        logprobs.extend(probabilities)
                    if raw_content is not None:
                        content_seen = True
                        content.append(raw_content)
                    if raw_thinking is not None:
                        thinking_seen = True
                        thinking.append(raw_thinking)
                    if calls:
                        # SDK tool records are complete Mapping arguments. A
                        # repeated function name can be a distinct call; never
                        # infer identity or merge partial JSON by its name.
                        tool_calls.extend(calls)
                    it, ot = _reported_counts(chunk)
                    if it is not None:
                        input_tokens = it
                    if ot is not None:
                        output_tokens = ot
                    if raw_content or raw_thinking or calls:
                        generated_chunks += 1
                        if generated_chunks > budget:
                            raise self._output_cap_reached(model, budget,
                                input_tokens=input_tokens, output_tokens=output_tokens)
                    done = chunk.done
                    if done is True:
                        terminal = chunk
            finally:
                # Includes read failure/Stop/abandoned lazy entry. Native
                # response custody retains the original close and its debt.
                await close_native_execution_stream(stream, self)
            if terminal is None:
                raise NoCompletionEvidenceError(provider="ollama", model=model)
            fields = {"content": "".join(content) if content_seen else None,
                      "thinking": "".join(thinking) if thinking_seen else None,
                      "tool_calls": tool_calls or None}
            counts = {"prompt_eval_count": input_tokens, "eval_count": output_tokens,
                      "logprobs": logprobs if logprobs_seen else None}
            return terminal.model_copy(update={**counts,
                "message": terminal.message.model_copy(update=fields)})

        return await with_retry(once)

    @native_sdk_operation
    async def get_response(
        self,
        client: "ollama.AsyncClient",
        model: str,
        messages: List[Dict[str, Any]],
        format: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Gets a response from the Ollama model.

        Args:
            client: Ollama async client
            model: Model name to use
            messages: Chat messages
            format: Response format (e.g., "json") - DEPRECATED, use response_format
            tools: Optional list of tools in OpenAI function calling format
            response_format: Optional Pydantic model for structured output
            **kwargs: Additional parameters (max_tokens, temperature, etc.)

        Returns:
            LLMResponse with content and/or tool calls

        Raises:
            asyncio.CancelledError: ``cancel_token`` fired before the response
                arrived (#3572). The pending request was cancelled, which
                closed its HTTP response, so the daemon stops generating.
        """
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is not available in this environment")

        cancel_token: Optional[CancelToken] = kwargs.pop("cancel_token", None)
        try:
            raise_if_cancelled(cancel_token)
            extra_kwargs = {}

            # Handle structured output via Pydantic model
            # Ollama accepts JSON schema directly via format parameter
            if response_format is not None and issubclass(response_format, BaseModel):
                extra_kwargs["format"] = response_format.model_json_schema()
            elif format == "json":
                extra_kwargs["format"] = "json"

            # Ollama tool calling (Ollama 0.4+)
            if tools:
                extra_kwargs["tools"] = _ollama_tools(tools)

            extra_kwargs, budget = self._chat_kwargs(extra_kwargs, kwargs, model)

            # Logical completions remain buffered. Raw native streaming is a
            # separate raw_request contract, not a lazy iterator as an answer.
            if extra_kwargs.pop("stream", False) is not False:
                raise ollama.RequestError(
                    "Ollama logical completions require raw stream=False"
                )
            response = await await_or_cancelled(
                self._final_chat_response(client, model=model, messages=messages,
                    request=extra_kwargs, budget=budget, cancel_token=cancel_token),
                cancel_token,
            )

            if isinstance(response, dict):
                done_reason = response.get("done_reason")
            else:
                done_reason = getattr(response, "done_reason", None)
            input_tokens, output_tokens = _reported_counts(response)
            if done_reason == _LENGTH_DONE_REASON:
                raise self._output_cap_reached(
                    model, budget, done_reason=done_reason,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                )

            # Extract content - handle both dict and Pydantic model responses
            if isinstance(response, dict):
                content = response.get('message', {}).get('content')
            elif hasattr(response, 'message'):
                content = response.message.content if hasattr(response.message, 'content') else None
            else:
                content = None

            should_split_thinking = content and "<think" in content.lower()
            if (
                response_format is None
                and not kwargs.get("_preserve_thinking_content")
                and should_split_thinking
            ):
                _, content = split_thinking_from_content(content)

            # Native `message.thinking` (Ollama 0.x+ thinking-capable models —
            # Gemma 4, gpt-oss, etc.) is preserved on the raw response so
            # streaming-with-tools fallback can re-surface it as a
            # ThinkingDelta. Non-streaming callers that only want the visible
            # content already get it cleanly via `LLMResponse.content`.

            # If using structured output, validate against the Pydantic model
            if response_format is not None and content:
                try:
                    # Content should be JSON - validate it
                    validated = response_format.model_validate_json(content)
                    # Return as JSON string for consistency with other adapters
                    content = validated.model_dump_json()
                except (json.JSONDecodeError, ValueError) as e:
                    # Validation errors include the rejected provider content.
                    logger.warning("Ollama structured output validation failed: %s", type(e).__name__)
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    logger.error("Unexpected Ollama structured output validation failure: %s", type(e).__name__)
                    # Return raw content if validation fails

            # Parse tool calls if present (Ollama returns them in message.tool_calls)
            parsed_tool_calls = None
            if isinstance(response, dict):
                raw_tool_calls = response.get('message', {}).get('tool_calls')
            elif hasattr(response, 'message') and hasattr(response.message, 'tool_calls'):
                raw_tool_calls = response.message.tool_calls
            else:
                raw_tool_calls = None

            if raw_tool_calls:
                parsed_tool_calls = []
                for i, tc in enumerate(raw_tool_calls):
                    # Ollama tool call format - handle both dict and object
                    if isinstance(tc, dict):
                        func = tc.get('function', {})
                        args = func.get('arguments', {})
                    elif hasattr(tc, 'function'):
                        func = tc.function
                        args = func.arguments if hasattr(func, 'arguments') else {}
                    else:
                        continue

                    args = decode_tool_arguments(args)

                    parsed_tool_calls.append(ToolCall(
                        id=f"ollama_call_{i}",  # Ollama doesn't provide IDs
                        name=func.get('name', 'unknown') if isinstance(func, dict) else getattr(func, 'name', 'unknown'),
                        arguments=args
                    ))

            total_tokens = None
            if input_tokens is not None and output_tokens is not None:
                total_tokens = input_tokens + output_tokens

            return attach_stop_reason(LLMResponse(
                content=content,
                tool_calls=parsed_tool_calls,
                raw=response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ), done_reason)

        except OutputCapReachedError:
            raise
        except ollama.ResponseError as e:
            logger.error("Ollama API error: %s", type(e).__name__)
            raise
        except Exception as e:
            logger.error("Ollama adapter failed: %s", type(e).__name__)
            raise

    async def _stream_with_usage(
        self,
        client: "ollama.AsyncClient",
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, ThinkingDelta, LLMResponse]]:
        """Stream text/thinking chunks then emit one terminal LLMResponse.

        Shared by both streaming methods. The plain facade retains the
        terminal response, omits thinking deltas, and refuses tool evidence.
        The with-tools facade also carries reasoning and tools. Ollama reports
        ``prompt_eval_count`` / ``eval_count`` on the final (``done``) chunk.

        A fired ``cancel_token`` ends the stream with ``CancelledError`` even
        while the daemon sends nothing, as it does while it evaluates a long
        prompt (#3572): the pending read is cancelled, which closes the HTTP
        response, so the daemon stops generating.
        """
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is not available in this environment")

        cancel_token: Optional[CancelToken] = kwargs.pop("cancel_token", None)
        try:
            raise_if_cancelled(cancel_token)
            logger.info(f"Starting Ollama stream for model: {model}")

            extra_kwargs = {}

            # Handle structured output via Pydantic model
            if response_format is not None and issubclass(response_format, BaseModel):
                extra_kwargs["format"] = response_format.model_json_schema()

            # The budget the server is asked to honor is enforced here as well:
            # a server that ignores ``num_predict`` must not stream without end.
            extra_kwargs, budget = self._chat_kwargs(extra_kwargs, kwargs, model)

            # Ollama returns an async generator rather than an SDK stream
            # exposing .response. Own its native HTTP response BEFORE the
            # generator can reach HTTPX's implicit EOF close.
            stream = await await_or_cancelled(
                with_retry(
                    client.chat,
                    model=model,
                    messages=messages,
                    stream=True,
                    acquired_result_cleanup=close_native_execution_stream,
                    **extra_kwargs
                ),
                cancel_token,
                abandoned_result_cleanup=close_native_execution_stream,
            )

            chunk_count = 0
            generated_chunks = 0
            done_reason = None
            response_accum = ""
            text_content = ""
            input_tokens = None
            output_tokens = None
            splitter = ThinkingContentSplitter(provider="ollama")
            try:
                chunks = stream.__aiter__()
                while True:
                    try:
                        chunk = await anext_or_cancelled(chunks, cancel_token)
                    except StopAsyncIteration:
                        break
                    # Usage and the stop reason arrive on the final (done)
                    # chunk; keep the latest.
                    it, ot = _reported_counts(chunk)
                    if isinstance(chunk, dict):
                        reason = chunk.get('done_reason')
                    else:
                        reason = getattr(chunk, 'done_reason', None)
                    if it is not None:
                        input_tokens = it
                    if ot is not None:
                        output_tokens = ot
                    if reason:
                        done_reason = reason

                    thinking, content = _extract_message_fields(chunk)

                    if thinking or content:
                        # Each chunk carries at least one generated token, so
                        # more chunks than ``num_predict`` means the server is
                        # not honoring the cap.
                        generated_chunks += 1
                        if generated_chunks > budget:
                            raise self._output_cap_reached(
                                model, budget,
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                            )

                    if thinking and response_format is None:
                        yield ThinkingDelta(thinking, provider="ollama")

                    if content:
                        chunk_count += 1
                        text_content += content
                        if response_format is not None:
                            # Accumulate for final validation
                            response_accum += content
                            yield content
                        else:
                            for event in splitter.feed(content):
                                yield event
            finally:
                # Closing the response is what stops the server generating
                # when this stream is abandoned or fails part-way.
                await close_native_execution_stream(stream, self)

            if done_reason == _LENGTH_DONE_REASON:
                raise self._output_cap_reached(
                    model, budget, done_reason=done_reason,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                )

            if response_format is None:
                for event in splitter.flush():
                    yield event

            logger.info(f"Ollama stream completed. Total chunks: {chunk_count}")

            # For structured output, validate the accumulated response at the end
            # Note: This is logged but not yielded since we already yielded chunks
            if response_format is not None and response_accum:
                try:
                    response_format.model_validate_json(response_accum)
                    logger.info("Ollama streaming structured output validated successfully")
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning("Ollama streaming structured output validation failed: %s", type(e).__name__)
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    logger.error("Unexpected Ollama streaming structured output validation failure: %s", type(e).__name__)

            total_tokens = None
            if input_tokens is not None and output_tokens is not None:
                total_tokens = input_tokens + output_tokens
            yield attach_stop_reason(LLMResponse(
                content=text_content if text_content else None,
                tool_calls=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ), done_reason)

        except OutputCapReachedError:
            raise
        except ollama.ResponseError as e:
            logger.error("Ollama streaming API error: %s", type(e).__name__)
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Ollama streaming failed: %s", type(e).__name__)
            raise

    async def get_streaming_response(
        self,
        client: "ollama.AsyncClient",
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, LLMResponse]]:
        """Yield plain text and one terminal response from the canonical stream."""
        async with aclosing(self._plain_stream(
            client=client, model=model, messages=messages, tools=tools,
            response_format=response_format, **kwargs,
        )) as stream:
            async for item in stream:
                yield item

    async def get_streaming_response_with_tools(
        self,
        client: "ollama.AsyncClient",
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs
    ) -> AsyncIterator[Union[str, ThinkingDelta, LLMResponse]]:
        """
        Stream response with tool call detection.

        Tools use one logically buffered get_response. It consumes the native
        SDK stream internally and reports genuine progress, but no partial
        tool calls escape. A completed tool response is yielded once; otherwise
        its completed thinking/text and terminal usage retain this facade's
        existing shape. No second inference request is made.

        Args:
            client: Ollama async client
            model: Model name
            messages: Chat messages
            tools: Optional tools in OpenAI format
            response_format: Optional Pydantic model for structured output
            **kwargs: Additional parameters

        Yields:
            str: Text content chunks as they arrive
            LLMResponse: Terminal response at end-of-stream carrying token usage (and tool_calls when present)
        """
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is not available in this environment")

        try:
            logger.info(f"Starting Ollama stream with tools for model: {model}")

            # With tools, retain the logical buffered response until completion
            if tools:
                response = await self.get_response(
                    client=client,
                    model=model,
                    messages=messages,
                    tools=tools,
                    response_format=response_format,
                    _preserve_thinking_content=True,
                    **kwargs
                )

                # If tool calls detected, yield the response immediately
                if response.has_tool_calls:
                    logger.info(f"Ollama detected {len(response.tool_calls)} tool calls")
                    yield response
                    return

                # No tool calls - yield native thinking (if any) + text content.
                # Structured-output mode suppresses thinking to keep the
                # caller's JSON stream clean (matches the regular streaming
                # path's `response_format is None` guard).
                if response_format is None:
                    native_thinking, _ = _extract_message_fields(response.raw)
                    if native_thinking:
                        yield ThinkingDelta(native_thinking, provider="ollama")
                if response.content:
                    should_split_thinking = "<think" in response.content.lower()
                    if not should_split_thinking:
                        yield response.content
                    else:
                        thinking, clean = split_thinking_from_content(response.content)
                        if thinking:
                            yield ThinkingDelta(thinking, provider="ollama")
                        response.content = clean
                        if response.content:
                            yield response.content
                # Terminal LLMResponse carrying usage so the service layer meters
                # this turn (#1684); content was already streamed above. `response`
                # holds the token counts from the buffered logical completion.
                yield response
                return

            # No tools - stream text and forward the terminal usage response so
            # the service layer meters text-only streamed turns (#1684).
            async with owned_execution_stream(self, self._stream_with_usage(
                client=client,
                model=model,
                messages=messages,
                response_format=response_format,
                **kwargs
            )) as owned_stream:
                async for item in owned_stream:
                    yield item

        except OutputCapReachedError:
            raise
        except ollama.ResponseError as e:
            logger.error("Ollama streaming with tools API error: %s", type(e).__name__)
            raise
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error("Ollama streaming with tools failed: %s", type(e).__name__)
            raise

    async def continue_with_tool_results(
        self,
        client: "ollama.AsyncClient",
        model: str,
        messages: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> LLMResponse:
        """
        Continue a conversation after executing tool calls.

        Args:
            client: Ollama async client
            model: Model name
            messages: Original messages
            tool_results: List of tool results
            tools: Optional tools for multi-turn

        Returns:
            LLMResponse with the model's follow-up
        """
        # Ollama expects tool results in a specific format
        extended_messages = messages.copy()

        # Add assistant's tool call message (should already be in messages)
        # Add tool results
        for result in tool_results:
            extended_messages.append({
                "role": "tool",
                "content": result["content"]
            })

        return await self.get_response(
            client=client,
            model=model,
            messages=extended_messages,
            tools=tools
        )

    async def _bounded_listing(self, listing: Awaitable[T], what: str) -> T:
        """Await one listing operation within the discovery timeout (#3646).

        The route's chat ``AsyncClient`` deliberately carries no timeout: a
        long generation is bounded by the cancellable generation path and the
        call watchdog, never cut off by a read timeout. A listing is not a
        generation. A daemon that accepts the connection and has not answered
        ``/api/tags`` or ``/api/show`` by now is down for discovery, so the
        listing raises ``TimeoutError`` for discovery to record, instead of
        leaving its caller waiting.
        """
        seconds = self._discovery_timeout_seconds
        try:
            async with asyncio.timeout(seconds) as scope:
                return await listing
        except TimeoutError as exc:
            if not scope.expired():
                raise
            raise TimeoutError(
                f"Ollama {what} did not answer within {seconds:g}s"
            ) from exc

    @staticmethod
    def _is_decision_only(info: Any) -> bool:
        """The runtime reports decision capability and no chat (completion).

        Decided from Ollama's own capability report, never the model name, so
        a decision model is kept out of chat listings while a model that
        serves both stays selectable for chat (#3424).
        """
        capabilities = _show_field(info, "capabilities") or []
        return "decision" in capabilities and "completion" not in capabilities

    @native_sdk_operation
    async def _check_tool_support(self, client: "ollama.AsyncClient", model_name: str) -> bool:
        """Check if a model supports tool calling via /api/show metadata.

        Ollama exposes tool capability directly in recent versions and older
        templates include ``.Tools`` when the chat template knows how to render
        function schemas. Trust those provider signals; parameter-count gates
        falsely mark small but tool-capable models such as qwen2.5:0.5b as
        unsupported.

        Returns:
            True if the model advertises tool calling support.
        """
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        try:
            info = await client.show(model_name)
        except Exception as e:
            logger.warning(f"Could not check tool support for {model_name}: {e}")
            return False
        return self._tool_support_from_show(model_name, info)

    @staticmethod
    def _tool_support_from_show(model_name: str, info: Any) -> bool:
        """Tool support from one ``/api/show`` result (capabilities or template)."""
        template = ""
        capabilities = []
        if isinstance(info, dict):
            template = info.get("template", "")
            capabilities = info.get("capabilities") or []
        elif hasattr(info, "template"):
            template = info.template or ""
            capabilities = getattr(info, "capabilities", None) or []

        has_tools_template = ".Tools" in template
        supports = "tools" in capabilities or has_tools_template
        logger.debug(
            f"Tool support for {model_name}: template={has_tools_template}, "
            f"capabilities={capabilities}, supports_tools={supports}"
        )
        return supports

    async def list_models(self, client: Any = None) -> List[ModelInfo]:
        """List available models from the route's Ollama daemon.

        Uses the caller-provided ``client`` (built during provider init from
        the route's ``host``/``OLLAMA_HOST``) so the catalog comes from the
        daemon the route serves from, as embedding and decision discovery do.
        Only falls back to a default ``AsyncClient()`` when no client is
        passed. Before #3646 this always used that default, so a route whose
        own daemon never answered still resolved ``auto`` from another one and
        its turn then waited on a chat the route could not serve.

        Uses ollama.list() to discover locally available models,
        then ollama.show() per model to detect tool calling capability.
        The whole listing is bounded by the discovery timeout, and an overrun
        raises ``TimeoutError`` rather than reading as an empty catalog.

        Returns:
            List of ModelInfo objects for each available model
        """
        if not OLLAMA_AVAILABLE:
            logger.warning("Ollama library not available, returning empty model list")
            return []
        async with self._discovery_client(client) as local:
            return await self._bounded_listing(
                self._list_chat_models(local), "model listing"
            )

    @native_sdk_operation
    async def _list_chat_models(self, client: Any) -> List[ModelInfo]:
        """:meth:`list_models` without its timeout."""
        try:
            retain_native_execution_http_client_close(getattr(client, "_client", None))
            response = await client.list()

            # Handle both dict response (older ollama) and Pydantic model (newer ollama)
            if hasattr(response, 'models'):
                raw_models = response.models  # Pydantic model
            elif isinstance(response, dict):
                raw_models = response.get("models", [])
            else:
                raw_models = []

            models = []
            for model_data in raw_models:
                # Handle both dict and Pydantic model objects
                # Newer ollama library uses .model attribute, older used .name or dict
                if hasattr(model_data, 'model'):
                    # Newer Pydantic model (ollama 0.4+)
                    model_name = model_data.model or ""
                    size_bytes = model_data.size if hasattr(model_data, 'size') else 0
                elif hasattr(model_data, 'name'):
                    # Older Pydantic model
                    model_name = model_data.name or ""
                    size_bytes = model_data.size if hasattr(model_data, 'size') else 0
                elif isinstance(model_data, dict):
                    # Dict response
                    model_name = model_data.get("name", "") or model_data.get("model", "")
                    size_bytes = model_data.get("size", 0)
                else:
                    continue

                # Skip models with empty names
                if not model_name:
                    continue

                # Parse size in GB
                size_gb = round(size_bytes / (1024**3), 2) if size_bytes else None

                # Extract display name (remove tag if simple)
                display_name = model_name
                if ":" in model_name:
                    base, tag = model_name.rsplit(":", 1)
                    if tag == "latest":
                        display_name = base
                    else:
                        display_name = f"{base} ({tag})"

                # Detect embedding models
                category = ModelCategory.CHAT
                lower_name = model_name.lower()
                if "embed" in lower_name or "nomic" in lower_name or "minilm" in lower_name:
                    category = ModelCategory.EMBEDDING

                try:
                    show_info = await client.show(model_name)
                except Exception as e:  # noqa: BLE001 - per-model metadata is best-effort
                    if is_execution_control_error(e):
                        raise
                    logger.warning(f"Could not read metadata for {model_name}: {e}")
                    show_info = None
                if show_info is not None and self._is_decision_only(show_info):
                    logger.debug(f"Skipping decision-only model {model_name} in chat listing")
                    continue

                # Concrete daemon metadata is authoritative. A name can both
                # miss a vision model (gemma4/qwen-vl) and falsely admit a blind
                # one (llama3.2 text models). Missing metadata grants no vision.
                supports_vision = "vision" in (_show_field(show_info, "capabilities") or []) if show_info is not None else False

                # Detect tool support from the same /api/show metadata
                supports_tools = (
                    self._tool_support_from_show(model_name, show_info)
                    if show_info is not None
                    else False
                )

                models.append(ModelInfo(
                    id=model_name,
                    provider="ollama",
                    display_name=display_name,
                    category=category,
                    supports_vision=supports_vision,
                    supports_tools=supports_tools,
                    supports_streaming=True,
                    size_gb=size_gb,
                ))

            logger.info(f"Ollama returned {len(models)} local models")
            return models

        except ollama.ResponseError as e:
            logger.error(f"Ollama API error while listing models: {e}")
            if is_execution_control_error(e):
                raise
            return []
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.error(f"Failed to list Ollama models: {e}", exc_info=True)
            return []

    async def adecide(
        self,
        client: Any,
        model: str,
        request: ValidatedDecisionRequest,
        *,
        timeout: float,
    ) -> Dict[str, Any]:
        """Answer a decision request via Ollama's ``/v1/systemone`` (>= 0.35, #3424).

        Posts to the same daemon the route's client targets, with an explicit
        ``timeout`` (the chat ``AsyncClient`` carries none). A runtime too old
        to serve the endpoint answers 404, which surfaces as a transport error.
        """
        host = self._client_host(client)
        if not host:
            raise DecisionTransportError("ollama: route has no daemon host")
        return await post_systemone(
            f"{host.rstrip('/')}/v1/systemone",
            systemone_body(model, request),
            timeout=timeout,
            route="ollama",
        )

    async def list_decision_models(self, client: Any = None) -> List[DecisionModelInfo]:
        """Installed models whose ``/api/show`` capabilities include ``"decision"``.

        ``context_limit`` is the served ``num_ctx`` parameter; a model without
        one has an unknown limit and cannot pass the fit check unless pinned
        with ``decision_context_limit``. Failures propagate so discovery can
        mark the route stale.
        """
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        if not OLLAMA_AVAILABLE or client is None:
            return []
        return await self._bounded_listing(
            self._list_decision_models(client), "decision model listing"
        )

    @native_sdk_operation
    async def _list_decision_models(self, client: Any) -> List[DecisionModelInfo]:
        """:meth:`list_decision_models` without its timeout."""
        response = await client.list()
        raw_models = getattr(response, "models", None)
        if raw_models is None and isinstance(response, dict):
            raw_models = response.get("models", [])
        results: List[DecisionModelInfo] = []
        for entry in raw_models or []:
            name = _show_field(entry, "model") or _show_field(entry, "name")
            if not name:
                continue
            info = await client.show(name)
            if "decision" not in (_show_field(info, "capabilities") or []):
                continue
            modified = _show_field(entry, "modified_at")
            results.append(DecisionModelInfo(
                id=str(name),
                vendor="ollama",
                route="",
                context_limit=_num_ctx(_show_field(info, "parameters")),
                max_questions=OLLAMA_DECISION_MAX_QUESTIONS,
                max_options=OLLAMA_DECISION_MAX_OPTIONS,
                max_request_bytes=OLLAMA_DECISION_MAX_REQUEST_BYTES,
                parallel_questions=False,
                created_at=str(modified) if modified is not None else None,
            ))
        logger.info(f"Ollama: discovered {len(results)} decision models")
        return results

    @native_sdk_operation
    async def _check_embedding_support(
        self, client: "ollama.AsyncClient", model_name: str
    ) -> bool:
        """Check if a local model serves embeddings via /api/show capabilities.

        Ollama reports per-model ``capabilities`` (``/api/show``); an embedding
        model lists ``"embedding"`` there (verified live 2026-07-10 for
        nomic-embed-text, qwen3-embedding:*). Trusting that provider signal
        replaces the name-substring heuristic in :meth:`list_models`, so a
        differently-named embedding model is still discovered.
        """
        retain_native_execution_http_client_close(getattr(client, "_client", None))
        try:
            info = await client.show(model_name)
            if isinstance(info, dict):
                capabilities = info.get("capabilities") or []
            else:
                capabilities = getattr(info, "capabilities", None) or []
            return "embedding" in capabilities
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Could not check embedding support for {model_name}: {e}")
            return False

    async def list_embedding_models(
        self, client: Any = None, chat_models: Any = None
    ) -> List["EmbeddingModelInfo"]:
        """Borrow a route client or own the whole temporary discovery pool."""
        if not OLLAMA_AVAILABLE:
            return []
        async with self._discovery_client(client) as local:
            return await self._bounded_listing(
                self._list_embedding_models(local), "embedding model listing"
            )

    @native_sdk_operation
    async def _list_embedding_models(
        self, client: Any
    ) -> List["EmbeddingModelInfo"]:
        """Discover locally-available embedding models (#2338).

        ``/api/tags`` lists installed models, ``/api/show`` reports each model's
        ``capabilities``; we keep only those advertising ``"embedding"``. This
        is the local counterpart to OpenRouter's dedicated embedding endpoint,
        and makes local models (nomic-embed-text, qwen3-embedding:*)
        discoverable without a config pin.

        Uses the caller-provided ``client`` (built during provider init from the
        route's ``host``/``OLLAMA_HOST``) so discovery queries the SAME daemon
        the route serves from. Only falls back to a default ``AsyncClient()``
        when no client was passed — otherwise a route pointed at a remote or
        non-default Ollama would be silently probed against localhost (#2338).

        The whole listing is bounded by the discovery timeout. An overrun
        raises ``TimeoutError`` (#3646): unlike an error answer, it is not an
        empty catalog, and discovery records it as the route's failure.
        """
        from .embedding_discovery import EmbeddingModelInfo
        retain_native_execution_http_client_close(getattr(client, "_client", None))

        try:
            response = await client.list()

            if hasattr(response, "models"):
                raw_models = response.models
            elif isinstance(response, dict):
                raw_models = response.get("models", [])
            else:
                raw_models = []

            results: List[EmbeddingModelInfo] = []
            for model_data in raw_models:
                if hasattr(model_data, "model"):
                    model_name = model_data.model or ""
                elif hasattr(model_data, "name"):
                    model_name = model_data.name or ""
                elif isinstance(model_data, dict):
                    model_name = model_data.get("model", "") or model_data.get("name", "")
                else:
                    continue
                if not model_name:
                    continue
                if not await self._check_embedding_support(client, model_name):
                    continue
                results.append(EmbeddingModelInfo(
                    id=model_name,
                    provider="ollama",
                    display_name=model_name.split(":")[0],
                ))

            logger.info(f"Ollama: discovered {len(results)} embedding models")
            return results
        except Exception as e:
            logger.error(f"Failed to list Ollama embedding models: {e}", exc_info=True)
            if is_execution_control_error(e):
                raise
            return []

    # ---- Provider metadata (SDK 0.6.0) -------------------------------------

    def cost_per_1m_tokens(self) -> Optional[Dict[str, float]]:
        # Local inference — no per-token cost. Returning a real
        # ``{"input": 0.0, "output": 0.0}`` (rather than ``None``) lets
        # cost-aware routing prefer Ollama as the cheap option without
        # falling through to the conservative fallback.
        return {"input": 0.0, "output": 0.0}

    def substrate_type(self) -> Optional[str]:
        # Ollama serves many model families (Llama, Mistral, Phi,
        # DeepSeek, Qwen, ...). No single substrate captures it; the
        # substrate-aware paths read the per-model id when they need
        # specifics.
        return None

    def display_name(self) -> Optional[str]:
        return "Ollama"

    def key_env_var(self) -> Optional[str]:
        # Local-only, no API key. None signals "no key-env-var pattern"
        # so the keys UI doesn't prompt for one.
        return None
