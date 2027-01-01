"""Streaming response logic for LLM Service.

Extracted from service.py to reduce file size. These methods handle:
- Basic streaming responses with provider fallback
- Streaming with pre-built message arrays
- Streaming with tool call detection and assembly
- Unified streaming with remote GPU fallback

No-silent-fallback rule
-----------------------
When ``resolve_provider_routing`` narrows the candidate list by an explicit
mandate or ``model_override``, the streaming loop must NOT silently fall
through to a different provider on failure. The user selected a specific
backend; answering from a different one without saying so is lying. We
enforce this by failing loudly (``LLMStreamingError``) whenever the
provider list has exactly one entry — that covers every mandate-restricted
or override-restricted case. Multi-provider default chains still retry
through the list, but the fallback happens in server logs, not by
injecting a ``[Provider X unavailable, trying next...]`` note into the
chat stream where it corrupts the agent's response.

No fallback after output
------------------------
A chain falls back only while the failing route has sent nothing to the
caller. Once a route's stream has yielded output, its failure ends the call
(#3552): another route's answer would be appended to the text already sent,
and the turn would record the two as one answer. The call raises
``LLMStreamingError`` over the attempt's verdict from the generation gate
(:func:`~kestrel_sovereign.llm.generation_gate.judge_generation`) — the
route's own incomplete generation (an output cap, an unfinished stop), or
:class:`StreamInterruptedError` — so the turn fails and records no answer.
A route that fails before sending anything contributes nothing, and the next
route's answer stands alone.

No fallback after an inline tool
--------------------------------
Nor does a chain fall back when the gate rejects a terminal response whose
route already ran tools inside its call (``executed_tool_calls``), even if it
streamed nothing: those tools may have acted, and another route could run
them again. The call raises ``LLMStreamingError`` over
:class:`~kestrel_sovereign.llm.generation_gate.UnfinishedAfterInlineToolsError`
instead; the turn records no answer and checkpoints the tools that completed.
(A route that raises after its tools ran is #3574.)

``stream_with_tool_detection`` holds every attempt to that gate: a stream
ends only with a terminal response whose stop reason is a natural end.

Per-candidate bounds
--------------------
Under a bounded call (the orchestrator's ``LLMCallWatchdog``) each candidate
attempt runs under its own route's inactivity bound (#1968, see
:mod:`~kestrel_sovereign.llm.call_progress`). A candidate abandoned on it
raises ``AttemptInactivityTimeout``, which a loop handles as any other failure
of that candidate: the rules above decide whether it moves on. A route whose
harness owns its transport (the Codex app-server) does not rotate on it, just
as it does not on the harness's own stall (:func:`is_harness_owned_stall`,
which the service's non-streaming loops apply too).
"""
import asyncio
from dataclasses import replace
import inspect
import logging
import time
from contextlib import nullcontext
from typing import (
    Awaitable,
    Callable,
    Iterator,
    List,
    Dict,
    Any,
    Mapping,
    NamedTuple,
    Protocol,
    Optional,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
    Type,
    AsyncIterator,
)

from pydantic import BaseModel

from kestrel_sdk.llm import (
    LLMAdapter,
    ProviderCapabilities,
    StructuredOutputMode,
    ToolCallStarted,
)

from kestrel_sovereign.llm.retry import state_aggregate_verdicts
from kestrel_sovereign.execution_custody import (
    is_tool_execution_terminal_error,
    ExecutionAuthorityError, bind_execution_custody_snapshot,
    current_execution_custody, require_execution_work, require_native_execution_admission,
    bind_execution_cleanup, execution_work_stream, is_execution_control_error,
    execution_terminal_error,
    owned_execution_stream as _owned_stream,
)
from .adapter import (
    LLMResponse,
    ThinkingDelta,
    messages_for,
    response_usage_available,
)
from .call_progress import (
    AttemptInactivityTimeout,
    bound_attempt_call,
    bound_attempt_stream,
    report_call_attempt,
)
from .cancellation import CancelToken
from .completion_protocol import adapter_call, adapter_stream, response_usage_only
from .codex_adapter import CodexAdapter, CodexPromptTurn, CodexRetriedPromptTurn
from .anthropic_adapter import AnthropicAdapter
from .codex_app_server import CodexAppServerTransportError
from .error_handling import LLMError, provider_error_text
from .image_transport import CODEX_CATALOG, VisionAdmission
from .generation_gate import (
    UnfinishedAfterInlineToolsError,
    judge_generation,
    ran_inline_tools,
)
from .output_ceiling import (
    IncompleteGenerationError,
    incomplete_generation,
    reported_usage,
)
from .provider_policy import ProviderPolicyRefusal, fallback_selection
from .provider_registry import provider_cache_body
from .remote_backend import REMOTE_ROUTE_NAME

if TYPE_CHECKING:
    from kestrel_sovereign.agent.streaming import PreparedTurnAttempt

    from .invocation_context import LLMInvocationContext

logger = logging.getLogger(__name__)


# v5 typed negotiation (#1983). Routing gates read the adapter's typed
# ``ProviderCapabilities`` plus its ``contract_features()`` opt-in set instead
# of matching on bare vendor names — composite route names (``"openai:api"``)
# never matched the old ``provider_name in [...]`` literals, so those gates
# were dead. The contract-feature opt-in keeps every in-tree adapter's
# behavior unchanged until it explicitly advertises the feature.
_FEATURE_STREAMING_STRUCTURED_OUTPUT = "streaming_structured_output"
_FEATURE_TOOL_STREAM_SYSTEM_PROMPT = "tool_stream_system_prompt"

# Structured-output modes that can be produced while streaming. ``TOOL_FORCED``
# cannot — it assembles the object from a buffered tool call — and
# ``NONE``/``UNKNOWN`` carry no streamable guarantee.
_STREAMABLE_STRUCTURED_MODES = frozenset(
    {
        StructuredOutputMode.JSON_OBJECT,
        StructuredOutputMode.JSON_SCHEMA,
        StructuredOutputMode.SCHEMA_FORMAT,
        StructuredOutputMode.PROVIDER_NATIVE,
    }
)


def _route_capabilities(provider: Any) -> Tuple[ProviderCapabilities, frozenset]:
    """Return a route's typed capabilities and the adapter's opt-in feature set.

    Prefers the **route-scoped** capabilities carried on the provider dict — an
    entry-point factory may set these precisely on ``ProviderInfo`` and they can
    differ from the adapter's own ``provider_capabilities()`` (e.g. an
    OpenAI-compatible adapter reused across vendors). Falls back to the adapter
    when the route didn't carry them. ``contract_features()`` always comes from
    the adapter. Returns empty defaults when nothing can answer, so callers can
    use plain attribute access.
    """
    adapter = provider.get("adapter") if isinstance(provider, dict) else provider
    raw = provider.get("capabilities") if isinstance(provider, dict) else None
    caps: Optional[ProviderCapabilities] = None
    if isinstance(raw, ProviderCapabilities):
        caps = raw
    elif isinstance(raw, dict) and raw:
        try:
            caps = ProviderCapabilities.from_mapping(raw)
        except Exception as execution_error:
            if is_execution_control_error(execution_error):
                raise
            caps = None
    if caps is None and adapter is not None:
        try:
            caps = adapter.provider_capabilities()
        except Exception as execution_error:
            if is_execution_control_error(execution_error):
                raise
            caps = None
    if not isinstance(caps, ProviderCapabilities):
        caps = ProviderCapabilities()
    features: frozenset = frozenset()
    if adapter is not None:
        try:
            features = frozenset(adapter.contract_features() or ())
        except Exception as execution_error:
            if is_execution_control_error(execution_error):
                raise
            features = frozenset()
    return caps, features


def _route_supports_streaming_structured(provider: Any) -> bool:
    """Whether this route can stream while honoring a ``response_format``.

    Typed replacement for the dead ``provider_name in ["openai", "vertex_ai"]``
    literal. Reads route-scoped capabilities (honoring factory-set values on
    entry-point routes) and evaluates False for every in-tree adapter until one
    opts in via ``contract_features()`` — i.e. no behavior change yet (#1983).
    """
    caps, features = _route_capabilities(provider)
    if _FEATURE_STREAMING_STRUCTURED_OUTPUT not in features:
        return False
    if not caps.supports_streaming:
        return False
    return caps.structured_output_mode in _STREAMABLE_STRUCTURED_MODES


def _route_wants_tool_stream_system_prompt(provider: Any) -> bool:
    """Whether to forward ``system_prompt`` separately into tool streaming.

    Typed replacement for the dead ``provider_name == "anthropic"`` literal.
    Anthropic-family routes carry the system prompt as a top-level field rather
    than an inline message; the typed signal is ``supports_inline_system``.
    Reads route-scoped capabilities and is gated behind ``contract_features()``
    so no in-tree adapter changes behavior until it opts in (#1983).
    """
    caps, features = _route_capabilities(provider)
    if _FEATURE_TOOL_STREAM_SYSTEM_PROMPT not in features:
        return False
    return caps.supports_inline_system


class PromptAttempt(NamedTuple):
    """The admitted adapter route and the model passed to it."""

    route: str
    vendor: str
    model: str
    codex_prompt_turn: Optional[CodexPromptTurn] = None
    provisional_model: bool = False

    @property
    def budget_model(self) -> str:
        return f"{self.route}/{self.model}"

    @classmethod
    def for_provider(cls, provider: Mapping[str, Any], model: str) -> "PromptAttempt":
        route = provider["name"]
        adapter = provider["adapter"]
        if isinstance(adapter, AnthropicAdapter):
            model = adapter._resolve_wire_model_id(model)
        return cls(route, provider.get("vendor") or route.partition(":")[0], model)


class PreparePromptAttempt(Protocol):
    def __call__(
        self, attempt: PromptAttempt, provider: Dict[str, Any],
        messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], *,
        format_images: Optional[Callable[[list[dict[str, Any]], int], list[dict[str, Any]]]] = None,
        project_images_only: bool = False,
    ) -> Awaitable["PreparedTurnAttempt"]: ...



class RoutingMeta(NamedTuple):
    """No-silent-fallback authorization metadata for a routing decision.

    Computed once by :meth:`StreamingMixin._compute_route_authorization` and
    carried on every :class:`RoutingResolution` so the fallback loops never
    re-derive it (the drift bug class that produced five rounds of edge cases).

    * ``explicit_selection`` — True iff a SINGLE concrete route was deliberately
      pinned (a route-qualified ``vendor:route`` override/mandate, or a
      vendor-only selection that resolved to exactly one route). When True the
      dispatch loops fail loudly on that route's error rather than fall through.
      It is NEVER ``len(providers) == 1``: a lone incidental credentialed route
      is a blind fallback target, not a deliberate selection.

    * ``authorized_vendors`` — the vendors the operator/user/mandate actually
      authorized for THIS call, computed with the SAME branch conditions
      :meth:`LLMService.resolve_provider_routing` uses (override-precedence,
      active-mandate match, fallback-only-when-unmatched, force_local_only).
      Routes whose vendor is outside this set are unconfigured incidental
      routes the blind-fallback guard must skip.
    """

    explicit_selection: bool
    authorized_vendors: Set[str]


class RoutingResolution:
    """Result of :meth:`LLMService.resolve_provider_routing`.

    The single source of truth for a routing decision. Unpacks as the historic
    ``(providers, target_model)`` 2-tuple so every existing call site keeps
    working unchanged, while also exposing :attr:`meta` — the no-silent-fallback
    authorization computed by the SAME resolution pass. The streaming/dispatch
    loops read ``resolution.meta`` instead of re-deriving authorization in a
    parallel ``resolve_routing_meta`` that could drift.

    :attr:`mandate_pin` is True when the routes and target model came from the
    agent's persisted mandate (a ``{vendor, model, route?}`` preference with a
    vendor, matched to available routes) rather than from an override or the
    mandate fallbacks. It is set by the branch that made that choice, not
    re-derived (#3196).
    """

    __slots__ = ("providers", "target_model", "meta", "mandate_pin")

    def __init__(
        self,
        providers: List[Dict[str, Any]],
        target_model: Optional[str],
        meta: RoutingMeta,
        *,
        mandate_pin: bool = False,
    ) -> None:
        self.providers = providers
        self.target_model = target_model
        self.meta = meta
        self.mandate_pin = mandate_pin

    def __iter__(self) -> Iterator[Any]:
        # Back-compat: ``providers, target_model = resolve_provider_routing(...)``
        yield self.providers
        yield self.target_model

    def __getitem__(self, index: int) -> Any:
        return (self.providers, self.target_model)[index]

    def __len__(self) -> int:
        return 2


def _is_harness_owned_transport_error(exc: BaseException) -> bool:
    """True when ``exc`` is a *transport* failure from a harness that
    owns its own transport (timeouts, retries, websocket lifecycle)
    and therefore must NOT be treated as evidence the route is broken.

    Sovereign's only such harness today is the codex app-server bridge
    (``openai:plan``): a transient codex/ChatGPT-Plus stall raises
    ``CodexAppServerTransportError`` (idle timeout, RPC timeout,
    app-server connection closed) and is **not** a signal that openai
    is down. Rotating to a different provider on this error gives the
    user a wrong-model response without warning — the upstream
    antipattern openclaw fixed in commit ``3a64dc7623`` ("keep turn
    timeouts inside Codex").

    Narrowed to ``CodexAppServerTransportError`` specifically (not the
    supertype ``CodexAppServerError``) so caller-config / protocol /
    codex-reported-turn-failure errors retain their normal fallback
    semantics — those *should* let the chain try the next provider.
    """
    return isinstance(exc, CodexAppServerTransportError)


def is_harness_owned_stall(provider: Any, exc: BaseException) -> bool:
    """True when ``provider``, a route whose harness owns its transport, was
    abandoned on its own inactivity bound (#1968).

    That is the stall the harness itself reports
    (:func:`_is_harness_owned_transport_error`), seen first by Kestrel's
    watchdog, and rotating away from it would answer from the wrong model just
    the same. Before #1968 the call's one bound ended such a call outright, so
    every dispatch loop, streaming or not, refuses to fall through on it.

    ``exc`` may carry the timeout through an explicit link
    (:func:`~kestrel_sovereign.llm.output_ceiling.incomplete_generation`):
    ``handle_llm_errors`` wraps it as an ``LLMProviderError`` on the
    ``get_response`` path.
    """
    adapter = provider.get("adapter") if isinstance(provider, Mapping) else None
    return isinstance(adapter, CodexAdapter) and isinstance(
        incomplete_generation(exc), AttemptInactivityTimeout
    )


def is_harness_owned_failure(provider: Any, exc: BaseException) -> bool:
    """True when ``provider`` failed in a way its harness owns: the harness's
    own transport failure (:func:`_is_harness_owned_transport_error`), or its
    stall abandoned on the route's bound (:func:`is_harness_owned_stall`)."""
    return _is_harness_owned_transport_error(exc) or is_harness_owned_stall(
        provider, exc
    )


class LLMStreamingError(LLMError):
    """Raised when streaming operation fails.

    Carries the failing provider's composite name and the underlying error
    so callers (and ultimately the user) get a specific actionable message
    instead of ``"all providers failed"``.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        underlying: Optional[BaseException] = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.underlying = underlying


class StreamInterruptedError(IncompleteGenerationError):
    """A route's stream failed after part of its response reached the caller.

    The attempt ended unfinished, so it is an incomplete generation like an
    output cap (#3552). Its ``__cause__`` is the route's error.
    """

    summary = "failed partway through its response"

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(
            f"Route {provider} failed after streaming part of its response; "
            f"the attempt failed."
        )


def _failed_after_output(provider: str, error: Exception, *, redact: bool) -> LLMStreamingError:
    """What a route loop raises when ``provider`` failed after sending output.

    See "No fallback after output" in the module docstring. The error carries
    the gate's verdict on the attempt: ``error``'s own incomplete generation
    when it has one, else a :class:`StreamInterruptedError` caused by
    ``error``. Its message says ``error`` as :func:`provider_error_text` does:
    only the type on a redacted turn (#4784).
    """
    underlying = judge_generation(error=error, provider=provider)
    if not isinstance(underlying, IncompleteGenerationError):
        underlying = StreamInterruptedError(provider)
        underlying.__cause__ = error
    return LLMStreamingError(
        f"Route {provider} failed after streaming part of its response; not "
        f"falling back to another route: {provider_error_text(error, redact=redact)}",
        provider=provider,
        underlying=underlying,
    )


def _failed_after_inline_tools(
    provider: str, error: UnfinishedAfterInlineToolsError, *, redact: bool,
) -> LLMStreamingError:
    """What a route loop raises when the gate rejected ``provider``'s response
    after its call ran tools inside it, before sending any output.

    See "No fallback after an inline tool" in the module docstring. On a
    redacted turn its message names the verdict's type only (#4784).
    """
    return LLMStreamingError(
        error.describe(redact=redact), provider=provider, underlying=error,
    )


class StreamingMixin:
    """Mixin class providing streaming methods for LLMService.

    Expects the following attributes on the host class:
    - providers: List[Dict[str, Any]]
    - _backend: BackendType
    - _remote_client: Optional[AsyncOpenAI]
    - _remote_adapter: OpenAIAdapter
    - _remote_lease: Optional[InferenceLease]
    - _remote_route_attempt(...): async context manager
    - _last_remote_error: Optional[str]
    - _mandate_preference: Dict[str, Optional[str]]
    - resolve_provider_routing(...) -> RoutingResolution
    - _available_providers() -> List[Dict[str, Any]]
    - discover_all_models(use_cache: bool) -> Awaitable[...]
    """

    async def _ensure_models_discovered(self, *, force_local_only: bool = False) -> None:
        """Trigger model discovery once if any route is still seeded ``"auto"``.

        Routes start with ``model = "auto"`` in ``kestrel.toml`` and only
        resolve to a concrete id when the disk cache is populated
        (``_load_from_disk_cache`` at ``__init__``) or the model picker UI
        calls ``discover_all_models`` via ``/api/models``. On a fresh
        deployment neither has happened when the first chat arrives, so the
        cache that backs ``resolve_provider_default`` is empty: every route
        fails auto-resolution in ``_resolve_concrete_model`` and the fallback
        walk surfaces the *last* route's ``ModelNotAvailableForRoute`` (e.g.
        ``ollama:local``) as a hard error, even when a key-backed vendor is
        configured (#2069).

        Trigger discovery here, once, on demand. ``use_cache=True`` makes
        repeat calls a cache hit, and ``discover_all_models`` re-resolves the
        provider list's ``"auto"`` entries (``_resolve_auto_providers``), so
        the guard short-circuits on subsequent turns. Discovery failure is
        non-fatal — the route walk still runs and fails loudly per route.

        ``force_local_only``: privacy gate. ``discover_all_models`` enumerates
        *every* configured vendor (via ``_select_discovery_routes`` over
        ``self.providers``) and writes the merged result to the shared/disk
        cache — contacting cloud vendors and poisoning the cache for a
        local-only turn (ISOLATED/EPHEMERAL privacy session). So for a
        local-only turn we never call it; instead, if a LOCAL route is still
        ``"auto"``, we warm via :meth:`_resolve_local_auto_routes`, which scopes
        discovery to local routes only (no cloud contact, no cache write) so a
        cold-cache local route still resolves to a concrete model — covering
        both all-local and mixed cloud/local configs.
        """
        providers = self._available_providers() or []
        if force_local_only:
            if any(p.get("model") == "auto" and p.get("is_local") for p in providers):
                try:
                    await self._resolve_local_auto_routes()
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    logger.warning(
                        "Local-only model discovery failed (continuing with "
                        "provider['model'] as-is): %s", exc,
                    )
            return
        if any(
            p.get("model") == "auto" and not isinstance(p.get("adapter"), CodexAdapter)
            for p in providers
        ):
            try:
                await self.discover_all_models(use_cache=True, include_scoped_routes=False)
            except Exception as exc:
                if is_execution_control_error(exc):
                    raise
                logger.warning(
                    "Lazy model discovery failed (continuing with "
                    "provider['model'] as-is): %s", exc,
                )

    async def _resolve_routing_with_discovery(
        self,
        *,
        model_override: Optional[str] = None,
        force_local_only: bool = False,
    ) -> "RoutingResolution":
        """:meth:`resolve_provider_routing` preceded by a lazy discovery
        warm-up (#2069).

        The async generation entry points (``get_response`` and the streaming
        paths) call this instead of ``resolve_provider_routing`` directly so a
        cold-cache fresh boot resolves ``"auto"`` to a real model rather than
        hard-failing the route walk. Sync callers of ``resolve_provider_routing``
        (e.g. embedding resolution) keep their own no-warm-up behavior.
        """
        await self._ensure_models_discovered(force_local_only=force_local_only)
        return self.resolve_provider_routing(
            model_override=model_override,
            force_local_only=force_local_only,
        )

    def _configured_route_vendors(self) -> set:
        """Vendors the operator EXPLICITLY chose via ``route_priority``.

        ``ProviderRegistry.initialize_providers`` brings up every *credentialed*
        route, but lists the operator's ``route_priority`` entries FIRST and
        appends every other credentialed route afterward (merely because its
        auth env happens to be set). So ``self.providers`` for an operator who
        configured ``route_priority = ["openai:plan", "openai:api"]`` is
        ``[openai:plan, openai:api, <anthropic:* if ANTHROPIC_API_KEY set>, ...]``.

        The vendors named in ``route_priority`` are the operator's *chosen*
        vendors; any vendor that appears ONLY because its key is in the env is
        an auto-appended fallback the operator never asked for. Falling back to
        the latter silently is the blind-fallback bug.
        """
        config = getattr(self, "config", None) or {}
        try:
            priority = config.get("route_priority") or []
        except AttributeError:
            priority = []
        vendors = set()
        for key in priority:
            if isinstance(key, str) and key:
                vendors.add(key.split(":", 1)[0])
        return vendors

    def _allow_paid_fallback(self) -> bool:
        """Whether the operator permits falling from a plan/free route to a
        metered ``:api`` route within the fallback chain.

        Defaults to **True** to preserve the historical availability-over-cost
        behavior (the whole fallback chain — and its test suite — assumes a
        failed ``:plan`` route may drop to a same-/cross-vendor paid route).

        Set ``[llm] allow_paid_fallback = false`` for cost-over-availability:
        a 429 throttle or failure on a subscription ``:plan`` route then means
        "wait / try again", and the chain refuses to silently start billing the
        metered API — it reaches another plan/free route or fails loudly.
        """
        config = getattr(self, "config", None) or {}
        try:
            return bool(config.get("allow_paid_fallback", True))
        except AttributeError:
            return True

    @staticmethod
    def _route_is_paid(provider: dict) -> bool:
        """True when ``provider`` is a per-token METERED route (bills the operator
        for usage), as opposed to a subscription ``:plan`` route (flat-rate Claude
        Max / ChatGPT plan) or a free ``:local`` one.

        A ``route == "api"`` name is the canonical metered route, but NOT the only
        one: a cloud route under any other name (e.g. ``google:vertex``, which
        bills GCP per token) is also metered. Classifying only ``:api`` as paid
        let strict-mode (``allow_paid_fallback=false``) silently fall through to
        such routes — the exact silent billing the flag refuses (#2074/P2). So
        treat a route as paid when it is an explicit ``:api`` route OR a cloud
        (non-local) route that is not a flat-rate subscription plan. ``is_cloud``/
        ``is_local`` ride on every provider dict via _convert_providers_format.

        Derives the route from the explicit ``route`` field, falling back to the
        ``vendor:route`` name so it works on the minimal provider dicts the loop
        carries.
        """
        route = provider.get("route")
        if not route:
            name = provider.get("name", "") or ""
            route = name.rsplit(":", 1)[-1] if ":" in name else ""
        # Subscription plans and local routes are never per-token metered.
        if route in ("plan", "local") or provider.get("is_local"):
            return False
        # Explicit metered route, or any other cloud route (vertex, gemini, …).
        return route == "api" or bool(provider.get("is_cloud"))

    def _skip_paid_fallback(self, provider: dict, providers: list, index: int) -> bool:
        """True when the loop must NOT silently fall to a metered ``:api`` route
        past a plan/free route the operator preferred.

        Once the chain has passed a non-paid (``:plan``/``:local``) route, a
        later paid route is refused — the loop reaches another plan/free route
        or raises loudly, but never silently starts billing on a throttle or
        plan failure. Gated off by ``[llm] allow_paid_fallback = true``, and it
        never fires for an all-paid config (no preceding non-paid route to
        prefer), so a deliberately metered deployment is unaffected.
        """
        if self._allow_paid_fallback():
            return False
        if not self._route_is_paid(provider):
            return False
        # Only refuse when a non-paid route preceded this one — i.e. we'd be
        # downgrading away from a route the operator would rather use. A paid
        # route reached as the primary (all-paid config) is legitimate.
        return any(not self._route_is_paid(p) for p in providers[:index])

    def _skip_unconfigured_route(
        self, provider: dict, configured_vendors: Optional[set] = None
    ) -> bool:
        """True when the loop must NOT even *attempt* ``provider``.

        When the operator declared ``route_priority`` (or an explicit mandate
        with fallbacks), only the vendors in ``configured_vendors`` are
        legitimate fallback targets. ``ProviderRegistry`` appends every other
        *credentialed* route after the chosen ones (merely because its auth env
        is set), so the chain can contain unconfigured-vendor routes
        interleaved among — even *before* — the operator's own later routes.
        Attempting such a route would produce a blind cross-vendor answer the
        operator never asked for (``feedback_no_blind_fallbacks``).

        We therefore skip these candidates *before dispatch*: the decision is
        made on the route actually about to be tried, not on whether some
        later route in the tail happens to be configured. This closes the gap
        where an unconfigured vendor positioned ahead of a configured route
        would still be hit first.

        ``configured_vendors`` is the resolved authorized-vendor set from
        :meth:`_compute_route_authorization` — the vendors authorized for THIS
        call (``route_priority`` ∪ the explicitly selected route's vendor ∪ any
        operator-declared ``_mandate_fallbacks`` vendor that an active unmatched
        mandate actually engages). Callers pass it so a mandate fallback to a
        vendor outside ``route_priority`` is still attempted. When omitted we
        fall back to the static ``route_priority`` set.

        When the authorized set is empty we can't distinguish a chosen vendor
        from an incidental one, so we never skip — preserving the historical
        default-chain behavior.
        """
        if configured_vendors is None:
            configured_vendors = self._configured_route_vendors()
        if not configured_vendors:
            return False  # No explicit operator choice — keep legacy chain.
        return provider.get("vendor") not in configured_vendors

    def _configured_routes_exhausted(
        self,
        providers: list,
        failed_index: int,
        configured_vendors: Optional[set] = None,
    ) -> bool:
        """True when a *configured* route at ``failed_index`` has failed and no
        remaining route belongs to an operator-configured vendor.

        Falling through here would land only on unconfigured-vendor routes
        (which :meth:`_skip_unconfigured_route` skips), so the chain has no
        legitimate next candidate. The caller must raise the loud diagnostic
        naming the failed route + underlying error instead of degrading into a
        generic "all providers failed" — the operator's chosen routes really
        are spent.

        ``configured_vendors`` is the resolved authorized-vendor set from
        :meth:`_compute_route_authorization` (route_priority ∪ explicitly-selected
        vendor ∪ engaged mandate-fallback vendors); callers pass it so a mandate
        fallback to a vendor outside ``route_priority`` counts as a legitimate
        remaining candidate. When omitted we fall back to the static
        ``route_priority`` set.

        Returns False (don't raise yet) when:
          - no vendor is authorized (legacy default chain), or
          - the failed route belongs to an unconfigured vendor (we're already
            past the operator's chosen routes — which only happens for routes
            the loop chose to attempt; in practice such routes are skipped), or
          - at least one remaining route is from a configured vendor (a
            legitimate same-/configured-cross-vendor fallback exists).
        """
        if not providers:
            return False
        if configured_vendors is None:
            configured_vendors = self._configured_route_vendors()
        if not configured_vendors:
            return False  # No explicit operator choice — keep legacy chain.
        failed_vendor = providers[failed_index].get("vendor")
        if failed_vendor not in configured_vendors:
            return False  # Already past the operator's chosen vendors.
        remaining = providers[failed_index + 1:]
        if not remaining:
            return False  # Nothing left — normal "all providers failed".
        # A legitimate next candidate exists only if some remaining route is
        # from a configured vendor; unconfigured routes will be skipped.
        if any(p.get("vendor") in configured_vendors for p in remaining):
            return False
        # Every remaining route is an unconfigured vendor (the loop will skip
        # them all) — the operator's chosen routes are spent. Raise loudly.
        return True

    @staticmethod
    def _match_selector(providers: list, selector: str) -> list:
        """Vendor-or-composite-route match (mirrors
        ``LLMService._filter_providers_by_selector``). Kept local so the
        no-silent-fallback signals are computable on any ``StreamingMixin``
        host without depending on the full service surface.
        """
        if not selector:
            return []
        if ":" in selector:
            return [p for p in providers if p.get("name") == selector]
        return [p for p in providers if p.get("vendor") == selector]

    def _compute_route_authorization(
        self,
        *,
        model_override: Optional[str] = None,
        force_local_only: bool = False,
    ) -> RoutingMeta:
        """Single implementation of "what's authorized + is it explicit".

        This is the ONE place the no-silent-fallback signals are derived. Both
        :meth:`LLMService.resolve_provider_routing` (chat/streaming paths, which
        wraps the result in a :class:`RoutingResolution`) and
        :meth:`LLMService.generate_with_messages` (which resolves routing inline)
        call it, so there is exactly one copy of the branching logic. The prior
        ``resolve_routing_meta`` re-derived these signals in PARALLEL to
        ``resolve_provider_routing`` and the two drifted — that drift is the root
        cause of the five rounds of edge bugs.

        The branch conditions MIRROR ``resolve_provider_routing`` exactly:

        1. **Override precedence.** A concrete ``model_override`` (``vendor/...``
           or ``vendor:route/...``) wins. ``resolve_provider_routing`` takes the
           override branch and does NOT consult the persisted mandate, so when an
           override is present we do NOT fold the mandate vendor — nor the mandate
           fallbacks — into the authorized set (P2a). Authorizing a stale
           mandate's vendor alongside a bare override let
           ``_skip_unconfigured_route`` drop the very route serving the override.

        2. **Active-mandate match.** With no override, a persisted
           ``{vendor, model, route?}`` mandate authorizes its vendor and — when it
           narrows to exactly one route (route-qualified, or vendor-only matching
           a single route) — marks the selection explicit.

        3. **Fallback-only-when-unmatched.** ``_mandate_fallbacks`` vendors are
           authorized ONLY when an active mandate exists AND its preferred route
           did NOT match an available route — the exact condition under which
           ``resolve_provider_routing`` builds the fallback chain. Folding stale
           fallbacks in unconditionally (P2b) let a leftover fallback list wrongly
           authorize/drop default providers on requests that have no active
           mandate.

        4. **force_local_only.** A deliberate privacy constraint (#1492): every
           local route's vendor is authorized even when absent from
           ``route_priority``.

        Reads host attributes (``_available_providers``, ``_mandate_preference``,
        ``_mandate_fallbacks``) defensively so process-local hosts that omit them
        degrade to the ``route_priority``-only set.
        """
        # Mirror resolve_provider_routing's "auto" normalization so a bare
        # "auto" override is treated as no-override here too.
        model_override = model_override.strip() if model_override else None
        if model_override == "auto":
            model_override = None

        authorized_vendors: Set[str] = set(self._configured_route_vendors())
        explicit_selection = False

        available_fn = getattr(self, "_available_providers", None)
        if callable(available_fn):
            try:
                available = available_fn()
            except Exception as execution_error:
                if is_execution_control_error(execution_error):
                    raise
                available = list(getattr(self, "providers", None) or [])
        else:
            available = list(getattr(self, "providers", None) or [])

        # --- force_local_only (resolve order step 3, privacy pin) ---
        # The local routes it pins are authorized even when their vendor (e.g.
        # ``ollama``) is absent from ``route_priority`` — they are the
        # operator/privacy-layer's chosen targets, not blind incidental
        # fallbacks. Fold every local vendor in so the unconfigured-route skip
        # never strips the only privacy-safe route.
        if force_local_only:
            for p in available:
                if p.get("is_local") and p.get("vendor"):
                    authorized_vendors.add(p["vendor"])

        # A concrete vendor(:route) prefix on the override is what triggers
        # override-precedence in resolve_provider_routing.
        override_has_prefix = bool(
            model_override and (
                "/" in model_override or ":" in model_override or self._match_selector(available, model_override)
            )
        )
        override_parser = getattr(type(self), "_call_override_selection", None)
        if callable(override_parser):
            override_has_prefix = override_parser(self, model_override) is not None

        # --- 1. model_override branch (override precedence) ---
        if override_has_prefix:
            # Vendor or vendor:route prefix. The left side before the first
            # "/" is the route selector; a bare ":" with no "/" is itself a
            # vendor:route selector with no model.
            if "/" in model_override:
                left = model_override.split("/", 1)[0]
            else:
                left = model_override
            override_vendor = left.split(":", 1)[0]
            if override_vendor:
                authorized_vendors.add(override_vendor)
            # Explicit only when the selector pins ONE concrete route. A
            # route-qualified selector (``vendor:route``, contains ":") names a
            # single route by composite key, so it is always explicit when it
            # matches. A vendor-only selector (``vendor``, no ":") matches every
            # route for that vendor — it is explicit only if it narrows to
            # EXACTLY ONE route. A vendor-wide selector that matches 2+ routes
            # (e.g. "openai" → openai:plan AND openai:api) must NOT be explicit,
            # so same-vendor fallback among the matched routes still works.
            matched = self._match_selector(available, left)
            if matched and (":" in left or len(matched) == 1):
                explicit_selection = True
            # P2a: override precedence — resolve_provider_routing ignores the
            # persisted mandate (and therefore its fallbacks) entirely when a
            # concrete override is present. Return now so neither the mandate
            # vendor nor stale mandate fallbacks contaminate the authorized set.
            return RoutingMeta(explicit_selection, authorized_vendors)

        # --- 2. mandate branch (no override) ---
        pref = getattr(self, "_mandate_preference", None) or {}
        pref_vendor = pref.get("vendor")
        pref_route = pref.get("route")
        mandate_active = bool(pref.get("model") and pref_vendor)
        if mandate_active:
            authorized_vendors.add(pref_vendor)
            selector = f"{pref_vendor}:{pref_route}" if pref_route else pref_vendor
            mandate_matched = self._match_selector(available, selector)
            # Explicit only when the mandate pins ONE concrete route: a
            # route-qualified selector (``pref_route`` set → "vendor:route")
            # names a single route, while a vendor-only mandate ("vendor")
            # matches every route for that vendor and is explicit only if it
            # narrows to exactly one. A vendor-wide mandate matching 2+ routes
            # must NOT be explicit so same-vendor fallback still works.
            if mandate_matched and (pref_route or len(mandate_matched) == 1):
                explicit_selection = True

            # --- 3. mandate fallbacks (only when the mandate is active AND
            # its preferred route did NOT match) — the exact condition under
            # which resolve_provider_routing builds the fallback chain. P2b:
            # NEVER fold these in for a default-routing request with no active
            # mandate, or a stale fallback list would wrongly authorize/drop
            # default providers.
            #
            # A host with a provider policy narrows the fallbacks to those it
            # still admits (``_admitted_mandate_fallbacks``), so a refused
            # fallback's vendor is never authorized (#2652). A ``vendor:route``
            # fallback authorizes its vendor.
            if not mandate_matched:
                admitted_fn = getattr(self, "_admitted_mandate_fallbacks", None)
                if callable(admitted_fn):
                    fallbacks = admitted_fn()[0]
                else:
                    fallbacks = getattr(self, "_mandate_fallbacks", None) or []
                for fb in fallbacks:
                    selection = fallback_selection(fb)
                    if selection is not None:
                        authorized_vendors.add(selection["vendor"])

        return RoutingMeta(explicit_selection, authorized_vendors)

    def _check_model_tool_support(
        self,
        providers: list,
        tools: Optional[list],
        model_override: Optional[str] = None,
    ) -> Optional[list]:
        """Check if the target model supports tools; strip them if not.

        Cloud routes always support tools (every cloud vendor's chat API does).
        Local routes may run small models that can't tool-call — we fall
        through to the discovered ``ModelInfo.supports_tools`` flag.
        """
        if not tools:
            return tools

        if not providers:
            return tools
        target_route = providers[0]
        is_cloud = (
            target_route.get("is_cloud")
            if isinstance(target_route, dict)
            else getattr(target_route, "is_cloud", True)
        )
        if is_cloud:
            return tools  # Cloud routes always support tools.

        # Resolve which model we'll actually use
        target_model = model_override
        if target_model and "/" in target_model:
            _, target_model = target_model.split("/", 1)
        if not target_model and providers:
            p = providers[0]
            target_model = p["model"] if isinstance(p, dict) else getattr(p, "model", None)

        if not target_model:
            return tools  # Can't determine model, pass tools through

        # Check discovered model info (exact match only — no substring matching)
        from .model_cache import get_shared_model_cache
        cache = get_shared_model_cache().get_any()
        if not cache:
            return tools  # No discovery data yet, pass tools through

        for model_info in cache:
            if model_info.id == target_model:
                if not model_info.supports_tools:
                    logger.info(
                        f"Model {target_model} does not support tools "
                        f"({model_info.size_gb or '?'}GB) — sending without tools"
                    )
                    return None
                return tools

        return tools  # Model not in cache, pass tools through

    def _get_local_provider_names(self) -> set:
        """Route keys (``"vendor:route"``) for all local routes.

        Retained as a convenience for call sites that pre-date the
        ``is_local`` flag on provider dicts; prefer reading ``p["is_local"]``
        directly in new code.
        """
        try:
            if hasattr(self, 'provider_registry') and self.provider_registry:
                locals_ = self.provider_registry.get_local_providers()
                if locals_:
                    return {p.name for p in locals_}
        except (TypeError, AttributeError):
            pass
        return set()

    def _streamed_call_cost(self, response: Any) -> Optional[float]:
        """Per-call cost for a streamed turn (#1806), if the composed service
        exposes the extractor. Defensive so a StreamingMixin-only consumer
        (e.g. a unit fake) doesn't break — returns None when unavailable."""
        extractor = getattr(self, "_extract_provider_cost", None)
        if extractor is None:
            return None
        try:
            return extractor(response)
        except Exception as execution_error:  # noqa: BLE001 - cost is best-effort
            if is_execution_control_error(execution_error):
                raise
            return None

    @staticmethod
    def _require_finished_generation(
        response: Any, *, provider_name: str, model: str,
    ) -> Any:
        """``response``, if the generation gate accepts it; else raise the
        gate's failure (:func:`~kestrel_sovereign.llm.generation_gate.judge_generation`).

        For a non-streaming attempt of a call a turn's answer comes from. A
        streamed attempt is judged in :meth:`_stream_adapter_with_usage`. A
        rejected response that reports tools its route already ran inside the
        call raises :class:`UnfinishedAfterInlineToolsError`, so the route
        walk does not fall back and run them again.
        """
        failure = judge_generation(response, provider=provider_name, model=model)
        if failure is None:
            return response
        if ran_inline_tools(response):
            raise UnfinishedAfterInlineToolsError(provider_name, failure) from failure
        raise failure

    @staticmethod
    def _adapter_has_usage_stream(adapter: Any) -> bool:
        """Whether ``adapter`` implements the usage-bearing stream contract.

        ``hasattr`` is insufficient because the SDK base class deliberately
        exposes a ``NotImplementedError`` stub.  Instance overrides are also
        recognized so tests and third-party adapters can supply the contract
        without manufacturing a subclass.
        """

        namespace = getattr(adapter, "__dict__", {})
        if "get_streaming_response_with_tools" in namespace:
            return callable(namespace["get_streaming_response_with_tools"])
        implementation = getattr(
            type(adapter), "get_streaming_response_with_tools", None
        )
        return (
            implementation is not None
            and implementation is not LLMAdapter.get_streaming_response_with_tools
        )

    def _dispatch_streamed_attempt(
        self,
        provider_name: str,
        model: str,
        *,
        route: Optional[Mapping[str, Any]],
        path: str,
        invocation_context: Optional["LLMInvocationContext"],
    ) -> Any:
        """Report the attempt to its bound and write its dispatch line (rv-3712-1b).

        The line is written where this host writes ``llm.usage:`` lines, by the
        same owner (``LLMService._log_attempt_dispatch``, beside
        ``_log_llm_call``), so the two are present or absent together. Returns
        the dispatch, or ``None`` on a host that writes neither.
        """
        report_call_attempt(provider_name, model)
        log_dispatch = getattr(self, "_log_attempt_dispatch", None)
        if log_dispatch is None:
            return None
        return log_dispatch(
            provider_name, model, route=route, path=path, invocation_context=invocation_context,
        )

    async def _record_streamed_usage(
        self,
        response: Any,
        model: str,
        provider_name: str,
        *,
        duration_ms: int,
        partial: bool = False,
        path: str = "stream_with_tool_detection",
        success: bool = True,
        error_message: Optional[str] = None,
        usage_available: Optional[bool] = None,
        publish_identity: bool = True,
        invocation_context: Optional["LLMInvocationContext"] = None,
        meter_usage: Optional[bool] = None,
        dispatch: Any = None,
    ) -> None:
        """Finalize one streamed provider attempt from honest usage evidence.

        The streaming path never reached ``_track_model_usage`` /
        ``_log_llm_call`` (the non-streaming chokepoint), so every streamed
        turn silently bypassed usage tracking and the billing meter. This
        mirrors the non-streaming recording (service.py) from the terminal
        response. Best-effort: a recording failure must never break the
        stream the user is consuming.

        ``partial=True`` flags a mid-stream-abort flush (no terminal response
        arrived). Tokens were still consumed/billed by the provider, so the
        usage is recorded; the metadata flag lets telemetry tell it apart.
        ``meter_usage`` overrides whether the usage is billed (``success`` by
        default), for a failed attempt the provider still billed.
        """
        require_execution_work(self)
        if not isinstance(response, LLMResponse):
            return
        metadata = {"streamed": True, "path": path}
        if partial:
            metadata["partial_abort"] = True
        if usage_available is None:
            usage_available = response_usage_available(response)
        if not usage_available:
            metadata["usage_available"] = False

        # The full service owns a single finalization boundary.  The supplied
        # invocation context is already frozen at public API entry; deliberately
        # do not call the resolver here after the provider await.
        finalizer = getattr(self, "_finalize_invocation", None)
        if finalizer is not None and invocation_context is not None:
            try:
                await finalizer(
                    response,
                    provider_name,
                    model,
                    success=success,
                    path=path,
                    invocation_context=invocation_context,
                    duration_ms=duration_ms,
                    metadata=metadata,
                    tools_used=bool(getattr(response, "tool_calls", None)),
                    error_message=error_message,
                    publish_identity=publish_identity,
                    usage_available=usage_available,
                    track_model_usage=bool(usage_available),
                    meter_usage=meter_usage,
                    locality=None if dispatch is None else dispatch.locality,
                    attempt_id=None if dispatch is None else dispatch.attempt_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - telemetry is best-effort
                if is_execution_control_error(exc):
                    raise
                logger.warning("Failed to record streamed usage: %s", exc)
            return

        # Compatibility for StreamingMixin-only consumers and test fakes.
        input_tokens = response.input_tokens
        output_tokens = response.output_tokens
        tracker = getattr(self, "_track_model_usage", None)
        if tracker is not None and usage_available:
            try:
                total_tokens = (input_tokens or 0) + (output_tokens or 0)
                cache_usage: Dict[str, int] = {}
                cache_creation_input_tokens = getattr(
                    response, "cache_creation_input_tokens", None
                )
                cache_read_input_tokens = getattr(
                    response, "cache_read_input_tokens", None
                )
                if cache_creation_input_tokens is not None:
                    cache_usage["cache_creation_input_tokens"] = (
                        cache_creation_input_tokens
                    )
                if cache_read_input_tokens is not None:
                    cache_usage["cache_read_input_tokens"] = cache_read_input_tokens
                await tracker(
                    model,
                    provider_name,
                    tokens=total_tokens,
                    **cache_usage,
                )
                require_execution_work(self)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - independent test-fake sink
                if is_execution_control_error(exc):
                    raise
                logger.warning("Failed to track streamed usage: %s", exc)

        call_logger = getattr(self, "_log_llm_call", None)
        if call_logger is not None:
            require_execution_work(self)
            # Passed only when it overrides ``success``, so a host logger
            # without the parameter still records every other attempt.
            billing: Dict[str, Any] = (
                {} if meter_usage in (None, success)
                else {"meter_usage": meter_usage}
            )
            try:
                await call_logger(
                    provider=provider_name,
                    model=model,
                    duration_ms=duration_ms,
                    success=success,
                    error_message=error_message,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_creation_input_tokens=getattr(
                        response, "cache_creation_input_tokens", None
                    ),
                    cache_read_input_tokens=getattr(
                        response, "cache_read_input_tokens", None
                    ),
                    tools_used=bool(getattr(response, "tool_calls", None)),
                    metadata=metadata,
                    cost=self._streamed_call_cost(response),
                    usage_available=usage_available,
                    **billing,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - telemetry is best-effort
                if is_execution_control_error(exc):
                    raise
                logger.warning("Failed to log streamed usage: %s", exc)

    def _guard_stream_dispatch(
        self,
        provider_name: str,
        model: str,
        *,
        path: str,
        force_local_only: Optional[bool],
    ) -> None:
        """Run the host's provider-policy dispatch check, when it has one (#2652).

        ``LLMService._guard_dispatch``; a process-local host with no provider
        policy has nothing to check.
        """
        guard = getattr(self, "_guard_dispatch", None)
        if guard is not None:
            guard(provider_name, model, path=path, force_local_only=force_local_only)

    @execution_work_stream
    async def _stream_adapter_with_usage(
        self,
        *,
        adapter: Any,
        client: Any,
        model: str,
        messages: List[Dict[str, Any]],
        provider_name: str,
        path: str,
        invocation_context: Optional["LLMInvocationContext"],
        expose_protocol_events: bool,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        session_id: Optional[str] = None,
        keep_trailing_system: bool = False,
        tool_executor: Optional[
            Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]]
        ] = None,
        cancel_token: Optional[CancelToken] = None,
        error_message_override: Optional[str] = None,
        require_completion: bool = False,
        force_local_only: Optional[bool] = None,
        route: Optional[Mapping[str, Any]] = None,
        eager_images: Optional[list[Union[str, bytes]]] = None,
        eager_image_message_end: Optional[int] = None,
        codex_prompt_turn: Optional[CodexPromptTurn] = None,
    ) -> AsyncIterator[Union[str, ThinkingDelta, ToolCallStarted, LLMResponse]]:
        """The sole adapter streaming leaf and attempt-finalization boundary.

        In-tree adapters expose token usage on their tool-aware stream even for
        text-only turns.  Public plain-stream APIs consume the same stream but
        hide its terminal protocol response, preserving their historical return
        shape. A third-party basic stream must also end in one terminal
        response. An unknown usage count stays unknown; a missing terminal
        is a protocol failure, never an invented successful response.

        ``require_completion`` holds the attempt to the generation gate
        (:func:`~kestrel_sovereign.llm.generation_gate.judge_generation`,
        #3552): its terminal response is judged before anyone sees it, and a
        stream that ends without one has given no evidence it finished. A
        rejected attempt raises the gate's failure instead of ending, and is
        recorded as a failed attempt with the usage and stop reason its
        provider reported (#3576). So is a stream whose adapter refused its
        own unfinished generation, from the usage carried on the error it
        raised (#3577).

        A host with a provider policy refuses the dispatch here, before the
        adapter is called, when the policy gives the route no authority
        (``_guard_dispatch``, #2652); ``force_local_only`` is the call's own
        local-only flag, which that check honors.

        ``route`` is the candidate's provider entry when the attempt is one
        candidate of a fallback chain: the adapter's stream then runs under
        the bound the caller set for that candidate, if any
        (:func:`~kestrel_sovereign.llm.call_progress.bound_attempt_stream`,
        #1968). A candidate that goes its bound without progress raises
        :class:`~kestrel_sovereign.llm.call_progress.AttemptInactivityTimeout`
        here, and is recorded as a failed attempt like any other failure.
        """

        from ..services.sponsor_dispatch import require_sponsor_adapter

        require_sponsor_adapter(adapter, model, route=route, force_local_only=force_local_only)
        self._guard_stream_dispatch(
            provider_name, model, path=path, force_local_only=force_local_only
        )

        common_kwargs: Dict[str, Any] = {}
        if extra_body:
            common_kwargs["extra_body"] = extra_body
        if session_id:
            common_kwargs["session_id"] = session_id
        if keep_trailing_system:
            common_kwargs["keep_trailing_system"] = True
        if tool_executor is not None:
            common_kwargs["tool_executor"] = tool_executor
        if cancel_token is not None:
            common_kwargs["cancel_token"] = cancel_token
        if codex_prompt_turn is not None:
            common_kwargs["codex_prompt_turn"] = codex_prompt_turn
        if eager_images:
            common_kwargs["eager_images"] = eager_images
            if eager_image_message_end is not None:
                common_kwargs["eager_image_message_end"] = eager_image_message_end

        usage_sink: Dict[str, Any] = {}
        use_usage_stream = self._adapter_has_usage_stream(adapter)
        usage_kwargs = dict(common_kwargs)
        if system_prompt is not None:
            usage_kwargs["system_prompt"] = system_prompt
        if (
            use_usage_stream
            and getattr(adapter, "supports_partial_usage_flush", False) is True
        ):
            usage_kwargs["usage_sink"] = usage_sink

        dispatch = self._dispatch_streamed_attempt(
            provider_name, model, route=route, path=path, invocation_context=invocation_context,
        )
        started = time.monotonic()
        final_response: Optional[LLMResponse] = None
        completed = False
        emitted = False
        failure: Optional[BaseException] = None
        admitted_custody = current_execution_custody(self)
        rejected: Optional[IncompleteGenerationError] = None

        def reject_unfinished(response: Optional[LLMResponse]) -> None:
            nonlocal rejected
            if require_completion:
                try:
                    self._require_finished_generation(
                        response, provider_name=provider_name, model=model,
                    )
                except IncompleteGenerationError as unfinished:
                    rejected = unfinished
                    raise

        def recorded_message(error: BaseException) -> str:
            if error_message_override is not None:
                return error_message_override
            return str(error)

        terminal_delivered = False

        async def forward(stream: AsyncIterator[Any]) -> AsyncIterator[Any]:
            nonlocal emitted, final_response, terminal_delivered

            def retain_terminal(response: LLMResponse) -> None:
                nonlocal final_response
                final_response = response_usage_only(response)

            async with _owned_stream(self, adapter_stream(stream, on_terminal=retain_terminal)) as iterator:
                while True:
                    with bind_execution_custody_snapshot(admitted_custody):
                        require_execution_work(self)
                        try:
                            item = await anext(iterator)
                        except StopAsyncIteration:
                            require_execution_work(self)
                            return
                        require_execution_work(self)
                    emitted = True
                    if isinstance(item, LLMResponse):
                        final_response = item
                        # Identity must be available before a consumer chooses to
                        # stop immediately after the terminal protocol event.
                        self._stamp_response_identity(
                            item, model=model, provider=provider_name,
                            locality=None if dispatch is None else dispatch.locality,
                        )
                        reject_unfinished(item)
                        terminal_delivered = True
                        if expose_protocol_events:
                            yield item
                        continue
                    if isinstance(item, ToolCallStarted) and not expose_protocol_events:
                        continue
                    yield item

        try:
            require_execution_work(self)
            if use_usage_stream:
                try:
                    stream = bound_attempt_stream(
                        route, provider_name, model,
                        adapter.get_streaming_response_with_tools(
                            client=client,
                            model=model,
                            messages=messages,
                            tools=tools,
                            response_format=response_format,
                            **usage_kwargs,
                        ),
                    )
                    async with _owned_stream(self, forward(stream)) as forwarded_stream:
                        async for item in forwarded_stream:
                            yield item
                except NotImplementedError as execution_error:
                    if is_execution_control_error(execution_error):
                        raise
                    # A dynamic third-party adapter can still expose the SDK
                    # stub.  Falling back is safe only before any output escaped.
                    if emitted:
                        raise
                    require_execution_work(self)
                    use_usage_stream = False

            if not use_usage_stream:
                require_execution_work(self)
                stream = bound_attempt_stream(
                    route, provider_name, model,
                    adapter.get_streaming_response(
                        client=client,
                        model=model,
                        messages=messages,
                        response_format=response_format,
                        **common_kwargs,
                    ),
                )
                async with _owned_stream(self, forward(stream)) as forwarded_stream:
                    async for item in forwarded_stream:
                        yield item
            if final_response is None:
                # A stream that ends without a terminal response reported no
                # stop reason at all.
                reject_unfinished(None)
            completed = True
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if failure is not None and is_execution_control_error(failure):
                # Explicit control must never invoke ordinary accounting,
                # even for legacy/unbound consumers with no custody guard.
                raise failure
            try:
                aborted = isinstance(failure, (asyncio.CancelledError, GeneratorExit)) or (
                    failure is not None and is_execution_control_error(failure)
                )
                # An ordinary provider failure does not revoke a live turn's
                # usage/attempt accounting. Actual cancellation, explicit
                # close or authority control retains cleanup-only custody;
                # binding the original snapshot also rejects a lost runtime.
                with (bind_execution_cleanup(self, admitted_custody) if aborted else bind_execution_custody_snapshot(admitted_custody)):
                    duration_ms = int((time.monotonic() - started) * 1000)
                    rejection_message = (
                        recorded_message(rejected) if rejected is not None
                        else recorded_message(failure) if failure is not None and not aborted
                        else None
                    )
                    refused_usage = None if failure is None else reported_usage(failure)
                    if final_response is not None:
                        await self._record_streamed_usage(
                            final_response,
                            model,
                            provider_name,
                            duration_ms=duration_ms,
                            path=path,
                            success=rejected is None and (failure is None or (terminal_delivered and aborted)),
                            error_message=rejection_message,
                            # The terminal response was stamped before it was exposed.
                            publish_identity=False,
                            invocation_context=invocation_context,
                            meter_usage=True,
                            dispatch=dispatch,
                        )
                    elif refused_usage is not None:
                        # Main's adapter-side refusal retains token counts,
                        # never text. Original native custody still governs.
                        await self._record_streamed_usage(
                            refused_usage, model, provider_name,
                            duration_ms=duration_ms, path=path, success=False,
                            error_message=recorded_message(failure),
                            publish_identity=False,
                            invocation_context=invocation_context,
                            meter_usage=True,
                            dispatch=dispatch,
                        )
                    elif usage_sink:
                        # Preserve the existing partial-usage billing behavior.  The
                        # metadata makes clear that the stream itself did not finish.
                        # A rejected or failed stream is a failed attempt; a
                        # cancelled or closed one is not (#3938).
                        partial_failure = (
                            rejected if rejected is not None
                            else None if aborted
                            else failure
                        )
                        await self._record_streamed_usage(
                            LLMResponse(
                                input_tokens=usage_sink.get("input_tokens"),
                                output_tokens=usage_sink.get("output_tokens"),
                                cache_creation_input_tokens=usage_sink.get(
                                    "cache_creation_input_tokens"
                                ),
                                cache_read_input_tokens=usage_sink.get(
                                    "cache_read_input_tokens"
                                ),
                            ),
                            model,
                            provider_name,
                            duration_ms=duration_ms,
                            partial=True,
                            path=path,
                            success=partial_failure is None,
                            error_message=(
                                None if partial_failure is None
                                else recorded_message(partial_failure)
                            ),
                            publish_identity=False,
                            invocation_context=invocation_context,
                            meter_usage=True,
                            dispatch=dispatch,
                        )
                    elif completed:
                        await self._record_streamed_usage(
                            LLMResponse(),
                            model,
                            provider_name,
                            duration_ms=duration_ms,
                            path=path,
                            usage_available=False,
                            publish_identity=True,
                            invocation_context=invocation_context,
                            dispatch=dispatch,
                        )
                    elif failure is not None and not isinstance(
                        failure, (asyncio.CancelledError, GeneratorExit)
                    ):
                        await self._record_streamed_usage(
                            LLMResponse(),
                            model,
                            provider_name,
                            duration_ms=duration_ms,
                            path=path,
                            success=False,
                            error_message=(
                                error_message_override
                                if error_message_override is not None
                                else str(failure)
                            ),
                            usage_available=False,
                            publish_identity=False,
                            invocation_context=invocation_context,
                            dispatch=dispatch,
                        )
            except BaseException as accounting_error:
                # Cancellation/close does not prove that accounting control
                # belongs only to this caller. Preserve both finite originals
                # through the canonical authority/commit/debt classifier.
                raise execution_terminal_error(
                    failure, accounting_error, retain_originals=True,
                    prefer_cancellation=True, isolate_control_originals=True,
                )

    async def _run_stream_fallback_attempt(
        self,
        attempt: Awaitable[Any],
        *,
        provider_name: str,
        model: str,
        path: str,
        invocation_context: Optional["LLMInvocationContext"],
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Type[BaseModel]] = None,
        force_local_only: Optional[bool] = None,
        require_completion: bool = False,
        route: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Finalize a non-streaming fallback through the same attempt runner.

        ``require_completion`` holds the attempt to the generation gate
        before it is finalized, as ``_run_provider_attempt`` does: a rejected
        response is recorded as a failed attempt and the gate's failure is
        raised (#3576). ``route`` is the candidate's provider entry, whose
        bound the attempt runs under (#1968), as in ``_run_provider_attempt``.
        """

        if (
            getattr(self, "_run_provider_attempt", None) is not None
            and invocation_context is not None
        ):
            return await self._run_provider_attempt(
                attempt,
                provider_name,
                model,
                path=path,
                invocation_context=invocation_context,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tools=tools,
                response_format=response_format,
                force_local_only=force_local_only,
                metadata={"streaming_fallback": True},
                require_completion=require_completion,
                route=route,
            )

        try:
            self._guard_stream_dispatch(
                provider_name, model, path=path, force_local_only=force_local_only
            )
        except ProviderPolicyRefusal:
            # Refused before the adapter runs: its call is never awaited.
            if inspect.iscoroutine(attempt):
                attempt.close()
            raise

        dispatch = self._dispatch_streamed_attempt(
            provider_name, model, route=route, path=path, invocation_context=invocation_context,
        )
        started = time.monotonic()
        response = await adapter_call(bound_attempt_call(route, provider_name, model, attempt))
        rejected: Optional[IncompleteGenerationError] = None
        if require_completion:
            try:
                self._require_finished_generation(
                    response, provider_name=provider_name, model=model,
                )
            except IncompleteGenerationError as unfinished:
                rejected = unfinished
        if isinstance(response, LLMResponse):
            await self._record_streamed_usage(
                response,
                model,
                provider_name,
                duration_ms=int((time.monotonic() - started) * 1000),
                path=path,
                success=rejected is None,
                error_message=None if rejected is None else str(rejected),
                publish_identity=rejected is None,
                invocation_context=invocation_context,
                meter_usage=True,
                dispatch=dispatch,
            )
        if rejected is not None:
            raise rejected
        return response

    @execution_work_stream
    async def get_streaming_response(
        self,
        system_prompt: str,
        user_prompt: str,
        force_local_only: bool = False,
        model_override: str = None,
        response_format: Optional[Type[BaseModel]] = None,
        cancel_token: Optional[CancelToken] = None,
        invocation_context: Optional["LLMInvocationContext"] = None,
    ):
        """Stream a prompt while freezing request identity exactly once."""

        self._check_policy()
        resolver = getattr(self, "_resolve_invocation_context", None)
        if resolver is not None:
            invocation_context = resolver(invocation_context)
        async with _owned_stream(self, self._get_streaming_response_frozen(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            force_local_only=force_local_only,
            model_override=model_override,
            response_format=response_format,
            cancel_token=cancel_token,
            invocation_context=invocation_context,
            path="get_streaming_response",
        )) as forwarded_stream:
            async for item in forwarded_stream:
                yield item

    async def _get_streaming_response_frozen(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        force_local_only: bool = False,
        model_override: str = None,
        response_format: Optional[Type[BaseModel]] = None,
        cancel_token: Optional[CancelToken] = None,
        invocation_context: Optional["LLMInvocationContext"],
        path: str = "get_streaming_response",
    ):
        """Get a streaming response from the LLM.

        Args:
            system_prompt: System prompt for the LLM
            user_prompt: User message
            force_local_only: Only use local providers (Ollama)
            model_override: Override the model selection (format: "provider/model")
            response_format: Optional Pydantic model for structured output.
                Note: Not all providers support streaming with structured output.
                OpenAI supports it natively, others may fall back to non-streaming.

        Yields:
            Text chunks as they arrive
        """
        resolution = await self._resolve_routing_with_discovery(
            model_override=model_override,
            force_local_only=force_local_only,
        )
        providers_to_use, target_model = resolution
        explicit_selection, configured_vendors = resolution.meta

        # #4784: on a redacted turn (an enforcing audit's buffered turn) a
        # provider's error text, which can echo the withheld prompt, reaches
        # no log line or raised message of this walk: only its type, as in
        # the non-streaming walks (#4729). Every line below formats the
        # error through provider_error_text.
        redact = bool(getattr(invocation_context, "redact_content", False))
        last_error = None
        route_errors: list[BaseException] = []
        last_provider_name = None
        for provider_index, provider in enumerate(providers_to_use):
            if not explicit_selection and self._skip_paid_fallback(
                provider, providers_to_use, provider_index
            ):
                logger.warning(
                    "Refusing silent plan->paid downgrade to %s (a plan/free "
                    "route was preferred; set llm.allow_paid_fallback=true to "
                    "permit). Not billing the metered API on a plan failure.",
                    provider.get("name"),
                )
                continue
            if not explicit_selection and self._skip_unconfigured_route(
                provider, configured_vendors
            ):
                logger.warning(
                    "Skipping unconfigured-vendor route %s (vendor %s not "
                    "authorized); refusing blind cross-vendor fallback.",
                    provider.get("name"), provider.get("vendor"),
                )
                continue
            # Whether this route has yielded anything to the caller: after
            # that, its failure ends the call (no fallback after output).
            route_emitted = False
            try:
                provider_name = provider["name"]
                last_provider_name = provider_name
                model_to_use = self._resolve_concrete_model(
                    target_model, provider,
                    budgeted_plan_model=getattr(invocation_context, "budgeted_plan_model", None),
                )

                logger.info(f"Attempting streaming from {provider_name} with {model_to_use}")
                messages = messages_for(provider["adapter"], user_prompt=user_prompt, system_prompt=system_prompt)

                adapter = provider["adapter"]

                # For structured output, only routes whose typed capabilities
                # advertise a streamable structured-output mode (and opt in via
                # contract_features) can stream a response_format. Every other
                # route stays on the non-streaming fallback below.
                supports_streaming_structured = _route_supports_streaming_structured(provider)

                # Use streaming if supported (or no structured output requested)
                if callable(getattr(adapter, "get_streaming_response", None)) or (
                    self._adapter_has_usage_stream(adapter)
                ):
                    if response_format is None or supports_streaming_structured:
                        async with _owned_stream(self, self._stream_adapter_with_usage(
                            adapter=adapter,
                            client=provider["client"],
                            model=model_to_use,
                            messages=messages,
                            provider_name=provider_name,
                            path=path,
                            invocation_context=invocation_context,
                            expose_protocol_events=False,
                            response_format=response_format,
                            extra_body=provider_cache_body(provider),
                            cancel_token=cancel_token,
                            force_local_only=force_local_only,
                            route=provider,
                        )) as forwarded_stream:
                            async for chunk in forwarded_stream:
                                route_emitted = True
                                yield chunk
                        logger.info(f"Streaming completed from {provider_name}")
                        return

                # Fallback: use non-streaming response (required for Anthropic with structured output)
                response = await self._run_stream_fallback_attempt(
                    adapter.get_response(
                        client=provider["client"],
                        model=model_to_use,
                        messages=messages,
                        response_format=response_format,
                        extra_body=provider_cache_body(provider),
                        cancel_token=cancel_token,
                    ),
                    provider_name=provider_name,
                    model=model_to_use,
                    path=f"{path}.fallback",
                    invocation_context=invocation_context,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_format=response_format,
                    force_local_only=force_local_only,
                    route=provider,
                )
                # Yield content as string (LLMResponse.content) to match streaming behavior
                route_emitted = True
                yield response.content or ""
                logger.info(f"Non-streaming fallback from {provider_name}")
                return

            except ExecutionAuthorityError:
                raise
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                require_execution_work(self)
                diagnostic = provider_error_text(e, redact=redact)
                logger.error(f"Provider {provider['name']} failed: {diagnostic}")
                last_error = e
                route_errors.append(e)
                if is_harness_owned_failure(provider, e):
                    # Harness-owned transport error (codex app-server idle
                    # stall, app-server connection closed, etc.). Don't
                    # rotate to a different provider — that would answer
                    # the user from a wrong model on a transient codex
                    # stall. Also skip ``_maybe_disable_route``: even an
                    # auth-shaped codex message ("session expired",
                    # "unauthorized") is the harness's responsibility, not
                    # evidence the kestrel route is broken — disabling it
                    # for the rest of the process would skip codex on
                    # every future turn even after the operator
                    # re-authenticates. See #1429 and openclaw commit
                    # 3a64dc7623.
                    raise LLMStreamingError(
                        f"Harness-owned route {provider_name} failed: {diagnostic}",
                        provider=provider_name,
                        underlying=e,
                    )
                self._maybe_disable_route(provider, e, redact_content=redact)
                if route_emitted:
                    raise _failed_after_output(provider_name, e, redact=redact)
                if explicit_selection:
                    # No silent fallthrough when the user has explicitly narrowed
                    # routing. Fail loudly — the caller / agent / user must see
                    # the specific error, not a response from a different model.
                    raise LLMStreamingError(
                        f"Selected route {provider_name} failed: {diagnostic}",
                        provider=provider_name,
                        underlying=e,
                    )
                if self._configured_routes_exhausted(
                    providers_to_use, provider_index, configured_vendors
                ):
                    logger.error(
                        "Configured routes exhausted: preferred vendor %s route "
                        "%s failed and every remaining route is an unconfigured "
                        "vendor. Error: %s",
                        providers_to_use[0].get("vendor"), provider_name, diagnostic,
                    )
                    exhausted = LLMStreamingError(
                        f"Preferred route {provider_name} failed and the only "
                        f"remaining routes are unconfigured vendors; refusing to "
                        f"silently swap vendors: {diagnostic}",
                        provider=provider_name,
                        underlying=e,
                    )
                    # An aggregate of every attempted route: its verdicts
                    # describe them all, not this route's error.
                    state_aggregate_verdicts(exhausted, route_errors)
                    raise exhausted
                # Default multi-provider chain: log the fallback server-side;
                # don't corrupt the stream with a note about it.
                logger.warning(
                    "Falling through from %s to next provider in chain: %s",
                    provider_name, diagnostic,
                )
                continue

        provider_type = "local" if force_local_only else "all"
        last_diagnostic = "None" if last_error is None else provider_error_text(last_error, redact=redact)
        logger.error(f"All {provider_type} providers failed for streaming. Last error: {last_diagnostic}")
        aggregate = LLMStreamingError(
            f"All {provider_type} providers failed: {last_diagnostic}",
            provider=last_provider_name,
            underlying=last_error,
        )
        # The aggregate states its own verdicts (see state_aggregate_verdicts).
        state_aggregate_verdicts(aggregate, route_errors)
        raise aggregate

    @execution_work_stream
    async def generate_stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        force_local_only: bool = False,
        model_override: Optional[str] = None,
        response_format: Optional[Type[BaseModel]] = None,
        cancel_token: Optional[CancelToken] = None,
        invocation_context: Optional["LLMInvocationContext"] = None,
    ):
        """Stream text using the active backend with automatic fallback.

        Args:
            system_prompt: System prompt for the LLM
            user_prompt: User message
            force_local_only: Only use local providers
            model_override: Override model selection
            response_format: Optional Pydantic model for structured output.
                Note: Streaming with structured output is provider-dependent.
                OpenAI supports it natively, others may fall back to non-streaming.

        Yields:
            Text chunks as they arrive (JSON chunks if response_format provided)
        """
        self._check_policy()
        resolver = getattr(self, "_resolve_invocation_context", None)
        if resolver is not None:
            invocation_context = resolver(invocation_context)
        async with self._remote_route_attempt(
            force_local_only=force_local_only,
            model_override=model_override,
            required_capabilities=(
                "chat",
                "streaming",
                *(("structured_output",) if response_format else ()),
            ),
        ) as remote_route:
            if remote_route is not None:
                try:
                    messages = messages_for(
                        remote_route.adapter,
                        user_prompt=user_prompt,
                        system_prompt=system_prompt,
                    )
                    model = self._scrub_auto(model_override) or remote_route.model
                    async with _owned_stream(self, self._stream_adapter_with_usage(
                        adapter=remote_route.adapter,
                        client=remote_route.client,
                        model=model,
                        messages=messages,
                        provider_name=REMOTE_ROUTE_NAME,
                        path="generate_stream.remote_gpu",
                        invocation_context=invocation_context,
                        expose_protocol_events=False,
                        response_format=response_format,
                        cancel_token=cancel_token,
                        error_message_override=(
                            self._managed_remote_failure_message
                        ),
                    )) as forwarded_stream:
                        async for chunk in forwarded_stream:
                            yield chunk
                except ExecutionAuthorityError:
                    raise
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    self._raise_managed_remote_failure(exc)
                return

        # Fall back to standard streaming
        async with _owned_stream(self, self._get_streaming_response_frozen(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            force_local_only=force_local_only,
            model_override=model_override,
            response_format=response_format,
            cancel_token=cancel_token,
            invocation_context=invocation_context,
            path="generate_stream",
        )) as forwarded_stream:
            async for chunk in forwarded_stream:
                yield chunk

    @execution_work_stream
    async def stream_with_messages(
        self,
        *,
        messages: List[Dict[str, Any]],
        force_local_only: bool = False,
        model_override: Optional[str] = None,
        session_id: Optional[str] = None,
        cancel_token: Optional[CancelToken] = None,
        invocation_context: Optional["LLMInvocationContext"] = None,
    ) -> AsyncIterator[str]:
        """Stream response using a pre-built messages array.

        Use this for streaming the final response after tool execution,
        where you need to pass the full conversation history including
        tool results.

        Args:
            messages: Pre-built message list including tool results
            force_local_only: Only use local providers
            model_override: Override model selection
            session_id: See ``generate_with_messages``. #808.

        Yields:
            Text chunks as they arrive from the LLM
        """
        self._check_policy()
        resolver = getattr(self, "_resolve_invocation_context", None)
        if resolver is not None:
            invocation_context = resolver(
                invocation_context,
                session_id=session_id,
            )
        async with self._remote_route_attempt(
            force_local_only=force_local_only,
            model_override=model_override,
            required_capabilities=("chat", "streaming"),
        ) as remote_route:
            if remote_route is not None:
                try:
                    model = self._scrub_auto(model_override) or remote_route.model
                    async with _owned_stream(self, self._stream_adapter_with_usage(
                        adapter=remote_route.adapter,
                        client=remote_route.client,
                        model=model,
                        messages=messages,
                        provider_name=REMOTE_ROUTE_NAME,
                        path="stream_with_messages.remote_gpu",
                        invocation_context=invocation_context,
                        expose_protocol_events=False,
                        session_id=session_id,
                        cancel_token=cancel_token,
                        error_message_override=(
                            self._managed_remote_failure_message
                        ),
                    )) as forwarded_stream:
                        async for chunk in forwarded_stream:
                            yield chunk
                except ExecutionAuthorityError:
                    raise
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    self._raise_managed_remote_failure(exc)
                return

        # Fall back to standard providers — use centralized routing
        resolution = await self._resolve_routing_with_discovery(
            model_override=model_override,
            force_local_only=force_local_only,
        )
        providers, target_model = resolution
        explicit_selection, configured_vendors = resolution.meta

        # #4784: on a redacted turn (an enforcing audit's buffered turn) a
        # provider's error text, which can echo the withheld prompt, reaches
        # no log line or raised message of this walk: only its type, as in
        # the non-streaming walks (#4729). Every line below formats the
        # error through provider_error_text.
        redact = bool(getattr(invocation_context, "redact_content", False))
        last_error = None
        route_errors: list[BaseException] = []
        last_provider_name = None
        for provider_index, provider in enumerate(providers):
            if not explicit_selection and self._skip_paid_fallback(
                provider, providers, provider_index
            ):
                logger.warning(
                    "Refusing silent plan->paid downgrade to %s (a plan/free "
                    "route was preferred; set llm.allow_paid_fallback=true to "
                    "permit). Not billing the metered API on a plan failure.",
                    provider.get("name"),
                )
                continue
            if not explicit_selection and self._skip_unconfigured_route(
                provider, configured_vendors
            ):
                logger.warning(
                    "Skipping unconfigured-vendor route %s (vendor %s not "
                    "authorized) in stream_with_messages; refusing blind "
                    "cross-vendor fallback.",
                    provider.get("name"), provider.get("vendor"),
                )
                continue
            # No fallback after output (module docstring).
            route_emitted = False
            try:
                last_provider_name = provider["name"]
                adapter = provider["adapter"]
                model = self._resolve_concrete_model(
                    target_model, provider,
                    budgeted_plan_model=getattr(invocation_context, "budgeted_plan_model", None),
                )

                if callable(getattr(adapter, "get_streaming_response", None)) or (
                    self._adapter_has_usage_stream(adapter)
                ):
                    async with _owned_stream(self, self._stream_adapter_with_usage(
                        adapter=adapter,
                        client=provider["client"],
                        model=model,
                        messages=messages,
                        provider_name=provider["name"],
                        path="stream_with_messages",
                        invocation_context=invocation_context,
                        expose_protocol_events=False,
                        extra_body=provider_cache_body(provider),
                        session_id=session_id,
                        cancel_token=cancel_token,
                        force_local_only=force_local_only,
                        route=provider,
                    )) as forwarded_stream:
                        async for chunk in forwarded_stream:
                            route_emitted = True
                            yield chunk
                    return
                else:
                    # Fallback to non-streaming if adapter doesn't support it
                    response = await self._run_stream_fallback_attempt(
                        adapter.get_response(
                            client=provider["client"],
                            model=model,
                            messages=messages,
                            extra_body=provider_cache_body(provider),
                            session_id=session_id,
                            cancel_token=cancel_token,
                        ),
                        provider_name=provider["name"],
                        model=model,
                        path="stream_with_messages.fallback",
                        invocation_context=invocation_context,
                        force_local_only=force_local_only,
                        route=provider,
                    )
                    route_emitted = True
                    yield response.content if hasattr(response, 'content') else str(response)
                    return
            except ExecutionAuthorityError:
                raise
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                require_execution_work(self)
                diagnostic = provider_error_text(e, redact=redact)
                logger.error(f"Provider {provider['name']} failed: {diagnostic}")
                last_error = e
                route_errors.append(e)
                if is_harness_owned_failure(provider, e):
                    # See #1429: skip _maybe_disable_route too — harness
                    # owns auth, kestrel doesn't disable the route on its
                    # behalf.
                    raise LLMStreamingError(
                        f"Harness-owned route {provider['name']} failed: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                self._maybe_disable_route(provider, e, redact_content=redact)
                if route_emitted:
                    raise _failed_after_output(provider["name"], e, redact=redact)
                if explicit_selection:
                    raise LLMStreamingError(
                        f"Selected route {provider['name']} failed: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                if self._configured_routes_exhausted(
                    providers, provider_index, configured_vendors
                ):
                    logger.error(
                        "Configured routes exhausted in stream_with_messages: "
                        "preferred vendor %s route %s failed and every remaining "
                        "route is an unconfigured vendor. Error: %s",
                        providers[0].get("vendor"), provider["name"], diagnostic,
                    )
                    exhausted = LLMStreamingError(
                        f"Preferred route {provider['name']} failed and the "
                        f"only remaining routes are unconfigured vendors; "
                        f"refusing to silently swap vendors: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                    # An aggregate of every attempted route: its verdicts
                    # describe them all, not this route's error.
                    state_aggregate_verdicts(exhausted, route_errors)
                    raise exhausted
                logger.warning(
                    "Falling through from %s: %s", provider["name"], diagnostic,
                )
                continue

        last_diagnostic = "None" if last_error is None else provider_error_text(last_error, redact=redact)
        logger.error(f"All providers failed for stream_with_messages: {last_diagnostic}")
        aggregate = LLMStreamingError(
            f"All providers failed: {last_diagnostic}",
            provider=last_provider_name,
            underlying=last_error,
        )
        # The aggregate states its own verdicts (see state_aggregate_verdicts).
        state_aggregate_verdicts(aggregate, route_errors)
        raise aggregate

    @staticmethod
    def _adapter_supports_vision(adapter: Any) -> bool:
        """True when the adapter *family* can accept image input."""
        try:
            caps = adapter.provider_capabilities()
        except Exception as execution_error:
            if is_execution_control_error(execution_error):
                raise
            return False
        return bool(getattr(caps, "supports_vision", False))

    @staticmethod
    def _discovered_model_supports_vision(provider_name: str, model: str):
        """Per-model vision support from discovery, or ``None`` if unknown.

        The adapter-family flag is too coarse: an Ollama/OpenAI/OpenRouter
        route reports ``supports_vision=True`` at the adapter level even when
        the *configured* model is text-only (vision is in ``model_dependent``).
        Discovery already computes per-model ``supports_vision``; consult it so
        an image isn't shipped to a model that will reject it.
        """
        try:
            from .model_cache import get_shared_model_cache
            models = get_shared_model_cache().get_any() or []
        except Exception as execution_error:
            if is_execution_control_error(execution_error):
                raise
            return None
        # Route names are ``vendor:route`` (e.g. ``openai:api``) but
        # ModelInfo.provider is the bare vendor (``openai``); compare on vendor.
        vendor = (provider_name or "").split(":", 1)[0]
        for info in models:
            if getattr(info, "id", None) != model:
                continue
            # Only this route's own vendor speaks for the model. Model IDs
            # collide across vendors, and an entry that names no provider
            # (``ModelInfo.provider`` is required, so only a malformed record
            # lacks one) is evidence about no vendor in particular: it must
            # not admit images for this route (#4699 item 4).
            if getattr(info, "provider", None) in (provider_name, vendor):
                return bool(getattr(info, "supports_vision", False))
        return None

    def _turn_can_see_images(self, adapter: Any, provider_name: str, model: str) -> bool:
        """Whether this concrete provider+model can accept image input.

        Concrete-model metadata wins when discovery knows the model; otherwise
        fall back to the adapter-family capability (the conservative default
        for models discovery hasn't catalogued).
        """
        model_vision = self._discovered_model_supports_vision(provider_name, model)
        if model_vision is not None:
            return model_vision
        return self._adapter_supports_vision(adapter)

    def _apply_eager_vision(
        self,
        adapter: Any,
        messages: List[Dict[str, Any]],
        images: Optional[List[Union[str, bytes]]],
        provider_name: str,
        model: str,
        *,
        message_end: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fold this turn's eager image attachments (#1662) into the last user
        message in the *resolved* provider's native vision format.

        Vision shape is provider-specific and routing is dynamic, so the fold
        happens here — after a provider is chosen — not at the agent layer. If
        the resolved model can't see images, leave the messages untouched and
        warn LOUDLY rather than silently dropping the user's image (no blind
        fallbacks): the turn still runs as text, and the log says why.
        """
        if not images:
            return messages
        if not self._turn_can_see_images(adapter, provider_name, model):
            logger.warning(
                "Eager vision: %s/%s is not vision-capable; %d image "
                "attachment(s) were NOT sent to the model this turn. Switch to "
                "a vision-capable model to let the agent see pasted images.",
                provider_name, model, len(images),
            )
            return messages
        if not hasattr(adapter, "attach_images_to_last_user_message"):
            # Vision-capable, but a third-party adapter that doesn't implement
            # the fold helper — say THAT, don't mislabel the model as blind.
            logger.error(
                "Eager vision: %s/%s reports vision support but cannot fold "
                "images (no attach_images_to_last_user_message); %d "
                "attachment(s) dropped this turn.",
                provider_name, model, len(images),
            )
            return messages
        return self._fold_images(adapter, messages, images, message_end=message_end)

    @staticmethod
    def _fold_images(adapter: Any, messages: List[Dict[str, Any]], images, *, message_end: Optional[int] = None):
        """Attach ``images`` to the last user message before ``message_end``.

        The fold alone, with no say over whether the model sees images: the
        eager path above decides that from discovery, the strict gate from
        its own checks.
        """
        if message_end is None:
            return adapter.attach_images_to_last_user_message(messages, images)
        return (
            adapter.attach_images_to_last_user_message(messages[:message_end], images)
            + messages[message_end:]
        )

    async def _prepare_route_turn(
        self, prepare_attempt, provider, model, messages, tools, images, *,
        force_local_only, cancel_token, require_images=False, admission=None,
    ):
        async def render(attempt):
            return await self._prepare_multimodal_attempt(
                prepare_attempt, attempt, provider, messages, tools, images,
                force_local_only=force_local_only, require_images=require_images,
                admission=admission,
            )

        attempt = await self._resolve_prompt_attempt(provider, model, force_local_only, cancel_token)
        prepared, codex_images = await render(attempt)
        codex_prompt_turn = attempt.codex_prompt_turn
        if codex_prompt_turn is None:
            return attempt.model, prepared, codex_images, None

        async def prepare_after_restart(error):
            await prepared.notice.settle_interrupted(error, phase="attempt")
            replacement = await self._resolve_prompt_attempt(
                provider, model, force_local_only, cancel_token, recover_runtime=False,
            )
            refreshed, refreshed_images = await render(replacement)
            # The dispatch scope settles whichever notice reached its first output,
            # and the turn records the prompt that did.
            prepared.messages = refreshed.messages
            prepared.sends_pinned_summary = refreshed.sends_pinned_summary
            prepared.notice = refreshed.notice
            prepared.injected_clauses = refreshed.injected_clauses
            prepared.dropped_clauses = refreshed.dropped_clauses
            assert replacement.codex_prompt_turn is not None
            return CodexRetriedPromptTurn(
                replacement.codex_prompt_turn,
                replacement.model, refreshed.messages, refreshed.keep_trailing_system, refreshed_images,
                refreshed.eager_image_message_end,
            )

        codex_prompt_turn = replace(
            codex_prompt_turn,
            refresh_after_runtime_change=prepare_after_restart,
        )
        return attempt.model, prepared, codex_images, codex_prompt_turn

    async def _prepare_multimodal_attempt(
        self, prepare_attempt, attempt, provider, messages, tools, images, *,
        force_local_only, require_images=False, admission=None,
    ):
        if not images:
            return await prepare_attempt(attempt, provider, messages, tools), None
        if require_images and admission is None:
            admission = VisionAdmission()

        adapter = provider["adapter"]
        codex_images = None
        if isinstance(adapter, CodexAdapter):
            await require_native_execution_admission(self)
            self._guard_dispatch(
                attempt.route, attempt.model, path="prepare_attempt_images",
                force_local_only=force_local_only,
            )
            if require_images:
                self._required_image_messages(
                    adapter, messages, images, attempt.route, attempt.model, provider.get("capabilities"),
                    admission=admission,
                )
            assert attempt.codex_prompt_turn is not None
            supports_images = adapter._catalog_supports_eager_images(attempt.codex_prompt_turn.catalog, attempt.model)
            if not supports_images:
                if require_images:
                    # Still before dispatch: the strict gate's Codex model
                    # check, refused by name (rv-3712-3a). When it passes,
                    # the attempt records its own check on the model it sends.
                    from .service import VisionAdmissionRefused

                    admission.refused(CODEX_CATALOG)
                    raise VisionAdmissionRefused(CODEX_CATALOG, tuple(admission.checks))
                logger.warning("Eager vision: %s/%s cannot transport the attachments", attempt.route, attempt.model)
                return await prepare_attempt(attempt, provider, messages, tools), None
            codex_images = images

            def format_images(payload, end):
                return adapter.attach_images_to_last_user_message(payload[:end], images) + payload[end:]

        elif require_images:
            def format_images(payload, end):
                return self._required_image_messages(
                    adapter, payload, images, attempt.route, attempt.model, provider.get("capabilities"),
                    message_end=end, admission=admission,
                )
        else:
            def format_images(payload, end):
                return self._apply_eager_vision(
                    adapter, payload, images, attempt.route, attempt.model, message_end=end,
                )

        prepared = await prepare_attempt(
            attempt, provider, messages, tools, format_images=format_images,
            project_images_only=codex_images is not None,
        )
        return prepared, codex_images

    @execution_work_stream
    async def stream_with_tool_detection(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        force_local_only: bool = False,
        model_override: Optional[str] = None,
        system_prompt: Optional[str] = None,
        session_id: Optional[str] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]]] = None,
        images: Optional[List[Union[str, bytes]]] = None,
        keep_trailing_system: bool = False,
        cancel_token: Optional[CancelToken] = None,
        invocation_context: Optional["LLMInvocationContext"] = None,
        prepare_attempt: Optional[PreparePromptAttempt] = None,
    ) -> AsyncIterator[Union[str, ThinkingDelta, ToolCallStarted, LLMResponse]]:
        """
        Stream response with tool call detection.

        Unified streaming-with-tools across all providers. Yields the
        SDK 0.7+ tagged union from
        :meth:`LLMAdapter.get_streaming_response_with_tools`:

        * ``str`` — text content chunks as they arrive.
        * :class:`ToolCallStarted` — emitted the moment a tool call
          first appears in the provider stream (one event per
          distinct ``index``, in stream order). The constitutional
          honesty layer (#1042 layer 2 / #1045) gates pre-tool prose
          on this signal — consumers that pipe text directly to a
          chat UI should clear or revise the in-flight bubble when a
          marker arrives. ``stream_with_tool_detection`` does not
          itself process or filter markers; it forwards them
          unchanged from the underlying adapter.
        * :class:`ThinkingDelta` — provider-separated model reasoning
          that should be displayed as expandable UI affordance, not as
          assistant answer text or persisted conversation content.
        * :class:`LLMResponse` — exactly once at end-of-stream when
          tool calls were detected. Source of truth for the assembled
          tool calls (id, name, arguments) and token usage.

        This eliminates the "double LLM call" pattern where you first
        called non-streaming to detect tools then streaming for text.

        A turn's answer and tool calls come from here, so every attempt is
        held to the generation gate (#3552): the stream ends normally only
        when the provider's terminal stop reason is a natural end. Otherwise
        it raises, and what it already yielded is not an answer.

        Args:
            messages: Pre-built message list
            prepare_attempt: Optional turn-owned formatter for a resolved
                route. The route walk keeps custody of tool schemas and dispatch.
            tools: Optional tools for function calling
            force_local_only: Only use local providers (Ollama)
            model_override: Override model selection (format:
                ``"provider/model"`` or just ``"model"``)
            system_prompt: Optional system prompt (only used for
                Anthropic adapter)
            images: Optional eager image attachments for *this* turn
                (#1662). Folded into the last user message in the resolved
                provider's native vision format once a provider is chosen;
                ignored with a loud warning if that provider can't see images.

        Yields:
            ``Union[str, ToolCallStarted, LLMResponse]`` per the
            stream contract above.

        Example:
            tool_response = None
            async for item in service.stream_with_tool_detection(messages=msgs, tools=tools):
                if isinstance(item, str):
                    print(item, end='', flush=True)  # stream text to user
                elif isinstance(item, ToolCallStarted):
                    # Stop optimistic text rendering; a tool call is
                    # about to fire. Frontend may clear the in-flight
                    # message bubble here.
                    on_tool_starting(item)
                elif isinstance(item, LLMResponse):
                    tool_response = item

            if tool_response and tool_response.has_tool_calls:
                # Execute tools and continue
                for tc in tool_response.tool_calls:
                    result = await execute_tool(tc)
        """
        self._check_policy()
        resolver = getattr(self, "_resolve_invocation_context", None)
        if resolver is not None:
            invocation_context = resolver(
                invocation_context,
                session_id=session_id,
            )
        async with self._remote_route_attempt(
            force_local_only=force_local_only,
            model_override=model_override,
            required_capabilities=(
                "chat",
                "streaming",
                *(("tools",) if tools else ()),
                *(("vision",) if images else ()),
            ),
        ) as remote_route:
            if remote_route is not None:
                try:
                    model = self._scrub_auto(model_override) or remote_route.model
                    attempt = PromptAttempt(REMOTE_ROUTE_NAME, REMOTE_ROUTE_NAME, model)
                    provider = {"name": REMOTE_ROUTE_NAME, "adapter": remote_route.adapter}
                    # The lease admitted "vision" above. This turn's images
                    # reach it the way they reach every other route: through
                    # the attempt's formatter and budget when there is one,
                    # else folded into the human request (#4583).
                    prepared = None
                    if prepare_attempt:
                        prepared, _ = await self._prepare_multimodal_attempt(
                            prepare_attempt, attempt, provider, messages, tools, images,
                            force_local_only=force_local_only,
                        )
                    async with prepared or nullcontext():
                        attempt_messages = prepared.messages if prepared else self._apply_eager_vision(
                            remote_route.adapter, messages, images, REMOTE_ROUTE_NAME, model,
                        )
                        async with _owned_stream(self, self._stream_adapter_with_usage(
                            adapter=remote_route.adapter,
                            client=remote_route.client,
                            model=model,
                            messages=attempt_messages,
                            provider_name=REMOTE_ROUTE_NAME,
                            path="stream_with_tool_detection",
                            invocation_context=invocation_context,
                            expose_protocol_events=True,
                            tools=tools,
                            cancel_token=cancel_token,
                            error_message_override=(
                                self._managed_remote_failure_message
                            ),
                            require_completion=True,
                            keep_trailing_system=prepared.keep_trailing_system if prepared else False,
                        )) as forwarded_stream:
                            async for item in forwarded_stream:
                                if prepared:
                                    await prepared.accept()
                                yield item
                except ExecutionAuthorityError:
                    raise
                except Exception as exc:
                    if is_execution_control_error(exc):
                        raise
                    self._raise_managed_remote_failure(exc)
                return

        # Use centralized provider routing
        resolution = await self._resolve_routing_with_discovery(
            model_override=model_override,
            force_local_only=force_local_only,
        )
        providers, target_model = resolution
        explicit_selection, configured_vendors = resolution.meta

        # Strip tools if the target model can't handle them
        tools = self._check_model_tool_support(providers, tools, model_override)

        # #4784: on a redacted turn (an enforcing audit's buffered turn) a
        # provider's error text, which can echo the withheld prompt, reaches
        # no log line or raised message of this walk: only its type, as in
        # the non-streaming walks (#4729). Every line below formats the
        # error through provider_error_text.
        redact = bool(getattr(invocation_context, "redact_content", False))
        last_error = None
        route_errors: list[BaseException] = []
        last_provider_name = None
        for provider_index, provider in enumerate(providers):
            if not explicit_selection and self._skip_paid_fallback(
                provider, providers, provider_index
            ):
                logger.warning(
                    "Refusing silent plan->paid downgrade to %s (a plan/free "
                    "route was preferred; set llm.allow_paid_fallback=true to "
                    "permit). Not billing the metered API on a plan failure.",
                    provider.get("name"),
                )
                continue
            if not explicit_selection and self._skip_unconfigured_route(
                provider, configured_vendors
            ):
                logger.warning(
                    "Skipping unconfigured-vendor route %s (vendor %s not "
                    "authorized) in stream_with_tool_detection; refusing "
                    "blind cross-vendor fallback.",
                    provider.get("name"), provider.get("vendor"),
                )
                continue
            # No fallback after output, or after an inline tool (module
            # docstring).
            route_emitted = False
            try:
                adapter = provider["adapter"]
                model = self._resolve_concrete_model(
                    target_model, provider,
                    budgeted_plan_model=(
                        None if prepare_attempt else getattr(invocation_context, "budgeted_plan_model", None)
                    ),
                )
                provider_name = provider["name"]
                prepared = None
                codex_images = images if isinstance(adapter, CodexAdapter) else None
                codex_prompt_turn = None
                if prepare_attempt:
                    model, prepared, codex_images, codex_prompt_turn = await self._prepare_route_turn(
                        prepare_attempt, provider, model, messages, tools, images,
                        force_local_only=force_local_only, cancel_token=cancel_token,
                    )

                logger.info(f"Attempting streaming with tools from {provider_name} with {model}")

                async with prepared or nullcontext():
                    attempt_messages = prepared.messages if prepared else messages
                    attempt_system = prepared.system_prompt if prepared else system_prompt
                    attempt_keep_system = (
                        prepared.keep_trailing_system if prepared else keep_trailing_system
                    )
                    # Fold this turn's eager images into the last user message in
                    # the resolved provider's native format BEFORE either dispatch
                    # branch, so the non-streaming fallback (e.g. Gemini, which has
                    # no get_streaming_response_with_tools) sees them too (#1662).
                    image_end = prepared.eager_image_message_end if prepared else None
                    adapter_messages = attempt_messages
                    if not prepared and not codex_images:
                        adapter_messages = self._apply_eager_vision(
                            adapter, attempt_messages, images, provider_name, model,
                        )

                    # Check if adapter supports streaming with tool detection
                    if self._adapter_has_usage_stream(adapter):
                        tool_system_prompt = (
                            attempt_system
                            if attempt_system
                            and _route_wants_tool_stream_system_prompt(provider)
                            else None
                        )
                        async with _owned_stream(self, self._stream_adapter_with_usage(
                            adapter=adapter,
                            client=provider["client"],
                            model=model,
                            messages=adapter_messages,
                            provider_name=provider_name,
                            path="stream_with_tool_detection",
                            invocation_context=invocation_context,
                            expose_protocol_events=True,
                            tools=tools,
                            extra_body=provider_cache_body(provider),
                            system_prompt=tool_system_prompt,
                            session_id=session_id,
                            keep_trailing_system=attempt_keep_system,
                            tool_executor=tool_executor,
                            cancel_token=cancel_token,
                            require_completion=True,
                            force_local_only=force_local_only,
                            route=provider,
                            eager_images=codex_images,
                            eager_image_message_end=image_end,
                            codex_prompt_turn=codex_prompt_turn,
                        )) as forwarded_stream:
                            async for item in forwarded_stream:
                                route_emitted = True
                                if prepared:
                                    await prepared.accept()
                                yield item
                        logger.info(f"Streaming with tools completed from {provider_name}")
                        return
                    else:
                        # Fallback: use non-streaming for tool detection, then stream text
                        logger.warning(f"{provider_name} doesn't support streaming with tools, using fallback")
                        if tools:
                            response = await self._run_stream_fallback_attempt(
                                adapter.get_response(
                                    client=provider["client"],
                                    model=model,
                                    messages=adapter_messages,
                                    tools=tools,
                                    extra_body=provider_cache_body(provider),
                                    session_id=session_id,
                                    keep_trailing_system=attempt_keep_system,
                                    cancel_token=cancel_token,
                                    **({"codex_prompt_turn": codex_prompt_turn} if codex_prompt_turn else {}),
                                    **({"eager_images": codex_images, "eager_image_message_end": image_end}
                                       if codex_images else {}),
                                ),
                                provider_name=provider_name,
                                model=model,
                                path="stream_with_tool_detection.fallback",
                                invocation_context=invocation_context,
                                tools=tools,
                                force_local_only=force_local_only,
                                require_completion=True,
                                route=provider,
                            )
                            route_emitted = True
                            if prepared:
                                await prepared.accept()
                            if response.has_tool_calls:
                                yield response
                                return
                            # No tool calls, yield content
                            if response.content:
                                yield response.content
                            return
                        else:
                            # No tools, just stream
                            async with _owned_stream(self, self._stream_adapter_with_usage(
                                adapter=adapter,
                                client=provider["client"],
                                model=model,
                                messages=adapter_messages,
                                provider_name=provider_name,
                                path="stream_with_tool_detection",
                                invocation_context=invocation_context,
                                expose_protocol_events=True,
                                extra_body=provider_cache_body(provider),
                                session_id=session_id,
                                keep_trailing_system=attempt_keep_system,
                                cancel_token=cancel_token,
                                require_completion=True,
                                force_local_only=force_local_only,
                                route=provider,
                                eager_images=codex_images,
                                eager_image_message_end=image_end,
                                codex_prompt_turn=codex_prompt_turn,
                            )) as forwarded_stream:
                                async for chunk in forwarded_stream:
                                    route_emitted = True
                                    if prepared:
                                        await prepared.accept()
                                    yield chunk
                            return

            except ExecutionAuthorityError:
                raise
            except Exception as e:
                if is_execution_control_error(e) or is_tool_execution_terminal_error(e):
                    raise
                require_execution_work(self)
                diagnostic = provider_error_text(e, redact=redact)
                logger.error(f"Provider {provider['name']} failed: {diagnostic}")
                last_error = e
                route_errors.append(e)
                last_provider_name = provider["name"]
                if is_harness_owned_failure(provider, e):
                    # See #1429: skip _maybe_disable_route too — harness
                    # owns auth, kestrel doesn't disable the route on its
                    # behalf.
                    raise LLMStreamingError(
                        f"Harness-owned route {provider['name']} failed: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                self._maybe_disable_route(provider, e, redact_content=redact)
                if route_emitted:
                    raise _failed_after_output(provider["name"], e, redact=redact)
                if isinstance(e, UnfinishedAfterInlineToolsError):
                    raise _failed_after_inline_tools(provider["name"], e, redact=redact)
                if explicit_selection:
                    raise LLMStreamingError(
                        f"Selected route {provider['name']} failed: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                if self._configured_routes_exhausted(
                    providers, provider_index, configured_vendors
                ):
                    logger.error(
                        "Configured routes exhausted in "
                        "stream_with_tool_detection: preferred vendor %s route "
                        "%s failed and every remaining route is an unconfigured "
                        "vendor. Error: %s",
                        providers[0].get("vendor"), provider["name"], diagnostic,
                    )
                    exhausted = LLMStreamingError(
                        f"Preferred route {provider['name']} failed and the "
                        f"only remaining routes are unconfigured vendors; "
                        f"refusing to silently swap vendors: {diagnostic}",
                        provider=provider["name"],
                        underlying=e,
                    )
                    # An aggregate of every attempted route: its verdicts
                    # describe them all, not this route's error.
                    state_aggregate_verdicts(exhausted, route_errors)
                    raise exhausted
                logger.warning(
                    "Falling through from %s: %s", provider["name"], diagnostic,
                )
                continue

        last_diagnostic = "None" if last_error is None else provider_error_text(last_error, redact=redact)
        logger.error(f"All providers failed for stream_with_tool_detection: {last_diagnostic}")
        aggregate = LLMStreamingError(
            f"All providers failed: {last_diagnostic}",
            provider=last_provider_name,
            underlying=last_error,
        )
        # The aggregate states its own verdicts (see state_aggregate_verdicts).
        state_aggregate_verdicts(aggregate, route_errors)
        raise aggregate
