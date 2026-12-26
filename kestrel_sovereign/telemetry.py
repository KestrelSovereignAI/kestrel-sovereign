"""
OpenTelemetry tracing integration for Kestrel Sovereign.

Provides optional distributed tracing across the agent lifecycle.
All OTEL functionality gracefully degrades to no-ops when the
opentelemetry packages are not installed.

Configuration via standard OTEL environment variables:
    OTEL_EXPORTER_OTLP_ENDPOINT  - OTLP collector endpoint
    OTEL_SERVICE_NAME            - Service name (default: kestrel-sovereign)
    OTEL_TRACES_SAMPLER          - Sampling strategy
    KESTREL_TRACING_ENABLED      - Master switch (default: auto-detect)
    OTEL_PYTHON_FASTAPI_EXCLUDED_URLS / OTEL_PYTHON_EXCLUDED_URLS
                                 - Extra request URLs to leave untraced
                                   (comma-separated regexes)

HTTP request spans come from FastAPI's native telemetry. Every Kestrel FastAPI
application is built with :func:`fastapi_telemetry_config`, whose
:func:`untraced_request` hook decides which requests get no span. The
``[tracing]`` section of kestrel.toml (:class:`HttpTraceSettings`) turns
collection of the high-volume requests on.
"""
import functools
import json
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Dict, Optional

from kestrel_sovereign.turn_scope import turn_scoped

logger = logging.getLogger(__name__)

# Sentinel: are OTEL packages available?
_OTEL_AVAILABLE = False
_tracer = None
# The SDK-owned OpenInference tracer used for LLM-call-site spans (issue #2573).
# Configured lazily by get_kestrel_tracer() / setup_tracing() through
# kestrel_sdk.tracing.configure(), so the whole process shares ONE
# TracerProvider rather than standing up a second competing exporter pipeline.
_kestrel_tracer = None

# The canonical cooperative-Stop address for the task's live cognition turn.
# It lives in telemetry rather than an agent module so every span builder can
# stamp one source of truth without importing the agent package (and creating a
# cycle). TurnLifecycleMixin owns the scope; child tasks inherit it naturally.
_CURRENT_TURN_ID: ContextVar[Optional[str]] = ContextVar(
    "kestrel_telemetry_current_turn_id",
    default=None,
)
# Every enclosing capture, innermost last, each paired with the turn that was
# live when it opened. A tuple rather than one list so a nested capture (a turn
# entry point recording its own address) cannot shadow an outer one (the
# dispatcher recording which turn its wake produced).
_TURN_ID_CAPTURE: ContextVar[tuple[tuple[Optional[str], list[str]], ...]] = (
    ContextVar("kestrel_telemetry_turn_id_capture", default=())
)

try:
    from opentelemetry import trace
    from opentelemetry.trace import StatusCode
    from opentelemetry.propagate import set_global_textmap
    from opentelemetry.propagators.composite import CompositePropagator
    from opentelemetry.trace.propagation.tracecontext import (
        TraceContextTextMapPropagator,
    )

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional otel install
    pass


def is_tracing_enabled() -> bool:
    """Check whether tracing is enabled.

    Tracing is enabled when:
    1. OTEL packages are installed, AND
    2. KESTREL_TRACING_ENABLED is not explicitly set to a falsy value

    When KESTREL_TRACING_ENABLED is unset, auto-detect based on package
    availability and whether an OTLP endpoint is configured.
    """
    if not _OTEL_AVAILABLE:
        return False

    env_val = os.environ.get("KESTREL_TRACING_ENABLED", "").lower()
    if env_val in ("0", "false", "no", "off"):
        return False
    if env_val in ("1", "true", "yes", "on"):
        return True

    # Auto-detect: enable if OTLP endpoint is set
    return bool(os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))


TRACING_SECTION = "tracing"


@dataclass(frozen=True)
class HttpTraceSettings:
    """Which high-volume HTTP requests are collected: kestrel.toml ``[tracing]``.

    Both default to off. Neither setting reaches the private-route, credential
    or operator exclusions, which :func:`untraced_request` checks first.
    """

    #: Console status reads (:data:`_POLLED_STATUS_PATH`).
    status_polling: bool = False
    #: Requests through the host's own ``/phoenix`` proxy. Viewing traces
    #: then records traces.
    phoenix_proxy: bool = False


def load_http_trace_settings() -> HttpTraceSettings:
    """Read ``[tracing]``; raise ``ValueError`` on an unknown key or non-boolean.

    A mistyped setting would otherwise look like a setting that does nothing.
    """
    from kestrel_sovereign.config import load_section

    section = load_section(TRACING_SECTION)
    known = {field.name for field in fields(HttpTraceSettings)}
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(
            f"kestrel.toml [{TRACING_SECTION}] has unknown setting(s) "
            f"{', '.join(unknown)}; known settings: {', '.join(sorted(known))}"
        )
    for name, value in section.items():
        if not isinstance(value, bool):
            raise ValueError(
                f"kestrel.toml [{TRACING_SECTION}] {name} must be true or false, "
                f"not {value!r}"
            )
    return HttpTraceSettings(**section)


def _http_trace_settings(scope) -> HttpTraceSettings:
    # FastAPI puts the app on the scope before it consults the hook. An app
    # whose startup has not set them (or a bare test app) gets the defaults.
    app = scope.get("app")
    settings = getattr(getattr(app, "state", None), "http_trace_settings", None)
    return settings if settings is not None else HttpTraceSettings()


#: Console status reads the UI polls every few seconds. Each is a content-free
#: GET; traced, they were ~94% of all exported spans and buried the agent
#: traces (#4278), so they are collected only on request. Matched for GET/HEAD only: ``POST /api/host/hold`` engages
#: a Hold and stays traced. ``/health`` and the approval queue are also polled
#: per agent, through the ``/api/agents/<name>`` prefix.
_POLLED_STATUS_PATH = re.compile(
    r"\A(?:"
    r"/api/agents"
    r"|/api/host/stop/status"
    r"|/api/host/stop/circuit"
    r"|/api/host/hold"
    r"|(?:/api/agents/[^/]+)?/health"
    r"|(?:/api/agents/[^/]+)?/api/security/pending"
    r")/?\Z"
)
_POLLING_METHODS = frozenset({"GET", "HEAD"})


@functools.lru_cache(maxsize=8)
def _compile_excluded_urls(configured: str) -> Optional[re.Pattern[str]]:
    patterns = [part.strip() for part in configured.split(",") if part.strip()]
    if not patterns:
        return None
    try:
        return re.compile("|".join(patterns))
    except re.error as exc:
        raise ValueError(
            f"OTEL_PYTHON_FASTAPI_EXCLUDED_URLS / OTEL_PYTHON_EXCLUDED_URLS is not "
            f"a valid comma-separated regex list: {exc}"
        ) from exc


def _operator_excluded_urls() -> Optional[re.Pattern[str]]:
    # OTel contrib's names and precedence: the FastAPI-specific variable wins
    # over the generic one. Comma-separated regexes, searched in the full URL.
    return _compile_excluded_urls(
        os.environ.get(
            "OTEL_PYTHON_FASTAPI_EXCLUDED_URLS",
            os.environ.get("OTEL_PYTHON_EXCLUDED_URLS", ""),
        )
    )


@functools.lru_cache(maxsize=1)
def _fixed_untraced_rules():
    # Imported on first request, not at module import: telemetry is imported
    # by nearly everything, and these pull in the Phoenix supervisor's HTTP stack.
    from kestrel_sovereign.phoenix_supervisor import PHOENIX_ROOT_PATH
    from kestrel_sovereign.security.access_log import (
        PRIVATE_CAPABILITY_URL_PATTERN,
        query_carries_credentials,
    )

    return (
        re.compile(PRIVATE_CAPABILITY_URL_PATTERN),
        query_carries_credentials,
        PHOENIX_ROOT_PATH,
    )


def _request_url(scope) -> str:
    # The URL OTel contrib matched its excluded URLs against, so operator
    # patterns written for it keep their meaning: scheme://host[:port]path.
    host, port = scope.get("server") or ("0.0.0.0", 80)
    authority = host if str(port) == "80" else f"{host}:{port}"
    return f"{scope.get('scheme', 'http')}://{authority}{scope.get('path', '')}"


def untraced_request(scope) -> bool:
    """FastAPI native telemetry ``exclude`` hook: True means no span at all.

    FastAPI records the raw ``url.path`` and ``url.query`` when the request
    starts, before any handler, middleware or the access-log redactor runs, so
    the only safe place to keep a request out of the trace store is here.
    One predicate for every reason, checked in this order:

    - private capability routes (artifacts, visual computer, MCP OAuth and
      consent, legacy workflow artifacts), on any method;
    - any request whose query names a credential (the names the access-log
      redactor covers). FastAPI records ``url.query`` with only its own short
      list of names redacted, so such a request is not traced at all;
    - operator patterns from the OTel excluded-URL variables;
    - the host's own Phoenix proxy, so viewing traces does not create traces,
      unless ``[tracing] phoenix_proxy`` collects it;
    - console status polling, GET and HEAD only, unless ``[tracing]
      status_polling`` collects it.
    """
    private, query_carries_credentials, phoenix_root = _fixed_untraced_rules()
    # The decoded ASGI path, which is what FastAPI records. The private
    # pattern also recognizes encoded segments a double-escaped target leaves.
    path = scope.get("path", "")
    if private.search(path):
        return True
    if query_carries_credentials(scope.get("query_string", b"")):
        return True
    operator = _operator_excluded_urls()
    if operator is not None and operator.search(_request_url(scope)):
        return True
    settings = _http_trace_settings(scope)
    if path == phoenix_root or path.startswith(phoenix_root + "/"):
        return not settings.phoenix_proxy
    return (
        not settings.status_polling
        and scope.get("type") == "http"
        and scope.get("method", "").upper() in _POLLING_METHODS
        and _POLLED_STATUS_PATH.match(path) is not None
    )


def fastapi_telemetry_config() -> Dict[str, Any]:
    """FastAPI native telemetry settings for every Kestrel FastAPI app.

    Pass as ``FastAPI(telemetry=fastapi_telemetry_config())``. FastAPI turns
    its request spans on by itself once a global tracer provider exists, so
    an app built without this hook traces every request unfiltered. Raises
    ``ValueError`` here, at app construction, on an invalid operator pattern,
    rather than failing every request later.

    Server exceptions already go through the configured Python logger.
    FastAPI's separate OpenTelemetry exception logger uses a call signature
    that OpenTelemetry 1.46 no longer accepts.
    """
    _operator_excluded_urls()
    return {"exclude": untraced_request, "logs": False}


def setup_tracing() -> bool:
    """Initialize OpenTelemetry tracing.

    Call once during server startup. If OTEL packages are not installed
    or tracing is disabled, this is a silent no-op. HTTP request spans need
    no setup here: FastAPI emits them through the global provider this
    installs, filtered by :func:`untraced_request`.

    Returns:
        True if tracing was successfully initialized, False otherwise.
    """
    global _tracer, _kestrel_tracer

    if not is_tracing_enabled():
        logger.debug("OpenTelemetry tracing disabled or packages not installed")
        return False

    try:
        service_name = os.environ.get("OTEL_SERVICE_NAME", "kestrel-sovereign")

        # Route provider + exporter setup through the SDK's tracing helper so the
        # whole process shares ONE TracerProvider: the LLM-call-site OpenInference
        # spans (issue #2573) and these generic lifecycle spans export through the
        # same pipeline instead of a second, competing provider. set_global=True
        # installs it as the global provider so ``optional_span``/``start_span``
        # (which read the global provider) share it too.
        _kestrel_tracer = _configure_kestrel_tracer(
            service_name=service_name, set_global=True
        )

        # W3C Trace Context propagation
        propagator = CompositePropagator([TraceContextTextMapPropagator()])
        set_global_textmap(propagator)

        _tracer = trace.get_tracer("kestrel-sovereign")

        endpoint = _resolved_otlp_endpoint()
        logger.info(
            f"OpenTelemetry tracing initialized (service={service_name}, "
            f"endpoint={endpoint or 'none'})"
        )
        return True

    except Exception as e:
        logger.warning(f"Failed to initialize OpenTelemetry tracing: {e}")
        _tracer = None
        return False


def get_tracer() -> Optional[Any]:
    """Return the configured OTEL tracer, or None if tracing is disabled."""
    return _tracer


@contextmanager
def optional_span(name: str, attributes: Optional[Dict[str, Any]] = None):
    """Context manager that creates an OTEL span if tracing is enabled.

    If tracing is disabled, yields None and does nothing.

    Usage:
        with optional_span("agent.process_input", {"session_id": sid}) as span:
            # ... do work ...
            if span:
                span.set_attribute("result.length", len(result))
    """
    tracer = get_tracer()
    if tracer is None:
        yield None
        return

    with tracer.start_as_current_span(name) as span:
        effective_attributes = dict(attributes or {})
        effective_attributes.update(current_turn_span_attributes())
        if effective_attributes:
            for key, value in effective_attributes.items():
                if value is not None:
                    span.set_attribute(key, value)
        try:
            yield span
        except Exception as exc:
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise


def start_span(name: str, attributes: Optional[Dict[str, Any]] = None):
    """Start a new span and return it (or None if tracing is disabled).

    The caller is responsible for ending the span. Prefer optional_span()
    context manager when possible.
    """
    tracer = get_tracer()
    if tracer is None:
        return None

    span = tracer.start_span(name)
    effective_attributes = dict(attributes or {})
    effective_attributes.update(current_turn_span_attributes())
    if effective_attributes:
        for key, value in effective_attributes.items():
            if value is not None:
                span.set_attribute(key, value)
    return span


def end_span(span, error: Optional[Exception] = None):
    """End a span, optionally recording an error."""
    if span is None:
        return

    if error is not None:
        span.set_status(StatusCode.ERROR, str(error))
        span.record_exception(error)
    span.end()


# ---------------------------------------------------------------------------
# How a turn ENDED (issue #3159)
#
# A turn span that simply stops emitting says nothing: a cooperative Stop, a
# client that walked away, and a host shutdown all used to read as "nothing
# arrived", while a pre-admission Stop read as a failure. The outcome below is
# the one attribute that distinguishes them, and it is computed from the
# request lifecycle's own record rather than from the exception type — a Stop
# and a disconnect can both surface as ``CancelledError``.
# ---------------------------------------------------------------------------

KESTREL_TURN_OUTCOME = "kestrel.turn.outcome"


class TurnOutcome(str, Enum):
    """The truthful terminal disposition of one cognition turn."""

    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"
    DISCONNECTED = "disconnected"
    INTERRUPTED = "interrupted"


def annotate_turn_outcome(span, outcome: "TurnOutcome", *, error=None) -> None:
    """Stamp ``kestrel.turn.outcome`` and the status that outcome implies.

    Only ``failed`` is an ERROR. A stopped turn did exactly what an operator
    asked of it, a disconnected turn lost its reader, and an interrupted turn
    was cancelled by neither — marking any of them ERROR would put an operator
    act, a browser tab closing, and a bug in one bucket. The exception is
    recorded only for ``failed`` for the same reason.
    """

    if span is None:
        return
    if not isinstance(outcome, TurnOutcome):
        raise TypeError("turn outcome must be a TurnOutcome")
    set_attribute = getattr(span, "set_attribute", None)
    if callable(set_attribute):
        set_attribute(KESTREL_TURN_OUTCOME, outcome.value)
    if outcome is not TurnOutcome.FAILED:
        return
    if _OTEL_AVAILABLE:
        span.set_status(StatusCode.ERROR, str(error) if error is not None else "")
    if error is not None:
        record_exception = getattr(span, "record_exception", None)
        if callable(record_exception):
            record_exception(error)


@contextmanager
def turn_span(name: str, attributes: Optional[Dict[str, Any]] = None):
    """A current-context turn span whose OUTCOME, not its exception, sets status.

    ``optional_span`` lets OpenTelemetry mark any escaping ``BaseException`` as
    ERROR. For a turn that is wrong: the pre-admission Stop path raises, and a
    stopped turn is not a failed one. The span is still ended on every exit —
    including ``BaseException`` — by the underlying context manager; the caller
    supplies the outcome through :func:`annotate_turn_outcome` before it exits.
    """

    tracer = get_tracer()
    if tracer is None:
        yield None
        return

    with tracer.start_as_current_span(
        name,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        effective_attributes = dict(attributes or {})
        effective_attributes.update(current_turn_span_attributes())
        for key, value in effective_attributes.items():
            if value is not None:
                span.set_attribute(key, value)
        yield span


# ---------------------------------------------------------------------------
# OpenInference LLM-call-site tracing (issue #2573)
#
# Every agent model call becomes an OpenInference LLM span carrying the real
# prompt/response. Spans are emitted through ``kestrel_sdk.tracing`` — the ONE
# implementation of the OpenInference span conventions, shared by core, talon,
# and the observability feature. Core imports it directly (the SDK ships it
# behind the ``[tracing]`` extra), which keeps this on the right side of the
# core-never-imports-features boundary.
# ---------------------------------------------------------------------------

# Env var + default for prompt/response truncation (talon#71 convention).
KESTREL_OTEL_MAX_IO_CHARS_ENV = "KESTREL_OTEL_MAX_IO_CHARS"
_DEFAULT_MAX_IO_CHARS = 20000

# Standard OTLP endpoint env vars — presence of either enables export.
_OTLP_TRACES_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
_OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
# Every variable an OTLP exporter reads its trace destination from.
OTLP_ENDPOINT_VARIABLES = (_OTLP_ENDPOINT_ENV, _OTLP_TRACES_ENDPOINT_ENV)

# OpenInference attribute keys used to annotate the span after the call (the
# served model and response text are only known post-call). Prefer the semconv
# constants; fall back to the literal convention strings.
try:
    from openinference.semconv.trace import (
        OpenInferenceSpanKindValues as _OISpanKindValues,
        SpanAttributes as _OISpanAttributes,
    )

    OI_INPUT_VALUE = _OISpanAttributes.INPUT_VALUE
    OI_OUTPUT_VALUE = _OISpanAttributes.OUTPUT_VALUE
    OI_LLM_MODEL_NAME = _OISpanAttributes.LLM_MODEL_NAME
    OI_SESSION_ID = _OISpanAttributes.SESSION_ID
    OI_SPAN_KIND = _OISpanAttributes.OPENINFERENCE_SPAN_KIND
    OI_SPAN_KIND_CHAIN = _OISpanKindValues.CHAIN.value
    OI_SPAN_KIND_TOOL = _OISpanKindValues.TOOL.value
except Exception:  # pragma: no cover - openinference optional
    OI_INPUT_VALUE = "input.value"
    OI_OUTPUT_VALUE = "output.value"
    OI_LLM_MODEL_NAME = "llm.model_name"
    OI_SESSION_ID = "session.id"
    OI_SPAN_KIND = "openinference.span.kind"
    OI_SPAN_KIND_CHAIN = "CHAIN"
    OI_SPAN_KIND_TOOL = "TOOL"

# Attribute key naming the owning agent on a span. Same key #2573/#2602 stamp on
# LLM spans, so telemetry-layer lifecycle/dispatch spans group under the right
# agent lane in Phoenix instead of "(none)" (issue #2699).
KESTREL_AGENT_NAME = "kestrel.agent_name"

# Attribute key naming the conversation session a span belongs to. The fleet
# Timeline's ``sessionKeyOf`` reads only ``kestrel.session_id`` / ``session.id``
# / ``kestrel.run_id`` — the agent runtime's long-standing ``agent.session_id``
# is in none of them, so its turns grouped by trace id instead (one band per
# turn, a staircase lane). Stamp this ALONGSIDE ``agent.session_id`` (issue
# #2916); never stamp it empty, since an absent attribute and an empty one read
# the same to the consumer but only one of them is noise.
KESTREL_SESSION_ID = "kestrel.session_id"

# Canonical cooperative-Stop address. Unlike request_id (transport-local) and
# turn_index/session display labels, this exact value resolves through the
# live turn index and is therefore safe for Timeline/Navigator Stop controls.
KESTREL_TURN_ID = "kestrel.turn_id"

# A ``session_id`` in flight doubles as a source tag: callers with no
# conversation session pass a sentinel ("orchestrator" is the dispatch
# parameter's own default, "original" comes from the re-entrant chat path)
# rather than a session UUID. Everything that RECORDS a session — the a2a
# dispatch row, ``agent.feature_dispatch`` (#2916), the ``llm.*`` and
# ``signal.dispatch.cognition`` spans (#2940) — must agree on which of those is
# a real session, so the test lives here once instead of at each consumer.
_SESSION_ID_SENTINELS = ("", "original", "orchestrator")


def real_session_id(session_id: Optional[str]) -> Optional[str]:
    """Return ``session_id`` when it names an actual session, else ``None``."""
    if session_id in _SESSION_ID_SENTINELS:
        return None
    return session_id


def session_span_attributes(session_id: Optional[str]) -> Dict[str, str]:
    """Both session keys for one span, or ``{}`` when there is no session.

    One session id, two attribute names, because two consumers read different
    ones: the fleet Timeline groups a lane on ``kestrel.session_id`` first, and
    Phoenix's own session view reads OpenInference's ``session.id``. Every span
    type that knows its session stamps BOTH (#2940) so a single band holds the
    turn, its feature dispatches, its LLM calls, and the cognition wake —
    instead of one session splitting into a band per span type.

    Returns an empty mapping for ``None``, blank, and sentinel values: an absent
    attribute and an empty one read the same to both consumers, and stamping a
    sentinel would invent a fleet-wide session shared by every sessionless call
    on every agent.
    """
    resolved = real_session_id(session_id)
    if not isinstance(resolved, str) or not resolved.strip():
        return {}
    resolved = resolved.strip()
    return {KESTREL_SESSION_ID: resolved, OI_SESSION_ID: resolved}


def current_turn_id() -> Optional[str]:
    """Return the task-local canonical Stop turn address, when live."""

    value = _CURRENT_TURN_ID.get()
    return value if isinstance(value, str) and value.strip() else None


@contextmanager
def turn_span_scope(turn_id: str):
    """Bind one lifecycle-owned turn address for all nested span builders."""

    if not isinstance(turn_id, str) or not turn_id.strip():
        raise ValueError("turn_id must be a concrete string")
    enclosing_turn = _CURRENT_TURN_ID.get()
    for opened_under, capture in _TURN_ID_CAPTURE.get():
        # A capture records only the turns minted directly beneath it. A turn
        # minted under ANOTHER turn — a background cognition task spawned
        # from a live turn inherits this context by copy, captures included —
        # belongs to that turn's subtree, not to a capture that opened before
        # the other turn existed. Without this, a child's address could land
        # in its parent's capture and be reported as the parent's own.
        if opened_under == enclosing_turn:
            capture.append(turn_id)
    token = _CURRENT_TURN_ID.set(turn_id)
    try:
        yield turn_id
    finally:
        _CURRENT_TURN_ID.reset(token)


@contextmanager
def bind_current_turn_id(turn_id: Optional[str]):
    """Re-present a captured turn id on a task whose context predates the turn.

    Unlike :func:`turn_span_scope` this does not announce a new turn to
    :func:`capture_turn_ids`: the turn already exists, a foreign task (the
    codex app-server reader) is merely running work on its behalf. The value is
    observability — span stamping, ``todo`` metadata, ``origin_turn_id`` — and
    confers no authority: every live-turn gate consults the lifecycle's
    ``_BOUND_TURN_SESSION`` pairing instead (#3114). Binding ``None`` clears a
    stale id the foreign task inherited.
    """
    if turn_id is not None and (not isinstance(turn_id, str) or not turn_id.strip()):
        raise ValueError("turn_id must be a concrete string or None")
    token = _CURRENT_TURN_ID.set(turn_id)
    try:
        yield turn_id
    finally:
        _CURRENT_TURN_ID.reset(token)


turn_scoped(
    "turn_id",
    variables=(_CURRENT_TURN_ID,),
    capture=lambda _agent: current_turn_id(),
    bind=bind_current_turn_id,
)


@contextmanager
def capture_turn_ids():
    """Capture lifecycle-created turn addresses in this task subtree.

    Captures nest: an inner capture records into every enclosing one too, so a
    dispatcher still learns the turn its wake produced when the turn entry
    point opens its own capture. Only turns minted directly beneath the
    capture are recorded — never a turn minted inside another turn, even one
    running in a task that inherited this context (see ``turn_span_scope``).
    """

    captured: list[str] = []
    token = _TURN_ID_CAPTURE.set(
        (*_TURN_ID_CAPTURE.get(), (_CURRENT_TURN_ID.get(), captured))
    )
    try:
        yield captured
    finally:
        _TURN_ID_CAPTURE.reset(token)


def current_turn_span_attributes() -> Dict[str, str]:
    """Return the canonical Stop address attribute, or an empty mapping."""

    turn_id = current_turn_id()
    return {KESTREL_TURN_ID: turn_id} if turn_id is not None else {}


def _resolved_otlp_endpoint() -> Optional[str]:
    """Return the configured OTLP endpoint (traces-specific wins), or None."""
    return (
        os.environ.get(_OTLP_TRACES_ENDPOINT_ENV)
        or os.environ.get(_OTLP_ENDPOINT_ENV)
        or None
    )


def otlp_endpoint_configured() -> bool:
    """Whether the operator configured an OTLP endpoint for this process.

    Kestrel never sets one itself (#4668), so this is the operator's choice;
    ``/health/detailed`` reports it without revealing the URL.
    """
    return _resolved_otlp_endpoint() is not None


class _NullSpan:
    """Inert span used when the SDK tracer is unavailable — accepts every call."""

    def set_attribute(self, *_a: Any, **_k: Any) -> None:
        pass

    def add_event(self, *_a: Any, **_k: Any) -> None:
        pass

    def is_recording(self) -> bool:
        return False


class _NullKestrelTracer:
    """Fallback tracer mirroring the SDK's no-op contract (never errors)."""

    enabled = False

    @contextmanager
    def llm_span(self, *_a: Any, **_k: Any):
        yield _NullSpan()


def _configure_kestrel_tracer(
    *, service_name: Optional[str] = None, set_global: bool = False
):
    """Build a ``KestrelTracer`` via the SDK, or a null tracer if unavailable.

    Never raises — instrumentation must not be able to break startup or a call.
    """
    try:
        import kestrel_sdk.tracing as kestrel_tracing
    except Exception as e:  # pragma: no cover - SDK installed without [tracing]
        logger.debug("kestrel_sdk.tracing unavailable (%s); LLM tracing disabled", e)
        return _NullKestrelTracer()
    if service_name is None:
        service_name = os.environ.get("OTEL_SERVICE_NAME", "kestrel-sovereign")
    try:
        return kestrel_tracing.configure(
            service_name=service_name, set_global=set_global
        )
    except Exception as e:  # pragma: no cover - configure() is itself guarded
        logger.debug("KestrelTracer configure failed (%s); LLM tracing disabled", e)
        return _NullKestrelTracer()


def get_kestrel_tracer():
    """Return the process ``KestrelTracer`` for LLM spans, configuring lazily.

    A no-op when no OTLP endpoint is configured (the SDK returns an inert
    tracer), so callers guard on ``.enabled`` and pay only a cheap check.
    """
    global _kestrel_tracer
    if _kestrel_tracer is None:
        _kestrel_tracer = _configure_kestrel_tracer()
    return _kestrel_tracer


def llm_tracing_enabled() -> bool:
    """Cheap guard: is an exporter-backed LLM tracer configured?

    Call sites use this to skip prompt serialization entirely when tracing is
    off, so an unset OTLP endpoint costs only this check (issue #2573: "no
    overhead beyond a cheap guard").
    """
    try:
        return bool(get_kestrel_tracer().enabled)
    except Exception:  # pragma: no cover - defensive; guard must never raise
        return False


def set_kestrel_tracer(tracer) -> None:
    """Install a ``KestrelTracer`` explicitly.

    Tests inject an in-memory-exporter-backed tracer this way; production wires
    the exporter-backed tracer through :func:`setup_tracing`.
    """
    global _kestrel_tracer
    _kestrel_tracer = tracer


def reset_kestrel_tracer() -> None:
    """Clear the cached tracer so the next call reconfigures from the env."""
    global _kestrel_tracer
    _kestrel_tracer = None


def _reset_tracer_for_tests() -> None:
    """Reset ALL cached tracer state so the next call re-evaluates the env.

    Clears both the generic lifecycle tracer (:func:`setup_tracing`) and the
    SDK-owned LLM tracer (:func:`get_kestrel_tracer`). The autouse test fixture
    calls this — with ``OTEL_EXPORTER_OTLP_*`` / ``KESTREL_OTEL_PROJECT`` stripped
    from the environment — so no test inherits a tracer built from a machine
    default endpoint and ships real spans to a live Phoenix store (issue #2704,
    the sovereign twin of talon#82).
    """
    global _tracer, _kestrel_tracer
    _tracer = None
    _kestrel_tracer = None


def otel_max_io_chars() -> int:
    """Max serialized chars kept in an LLM span's input/output value.

    Reads ``KESTREL_OTEL_MAX_IO_CHARS`` (default 20000); a non-positive or
    unparseable value falls back to the default.
    """
    raw = os.environ.get(KESTREL_OTEL_MAX_IO_CHARS_ENV)
    if not raw:
        return _DEFAULT_MAX_IO_CHARS
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_IO_CHARS
    return value if value > 0 else _DEFAULT_MAX_IO_CHARS


def truncate_for_span(text) -> Optional[str]:
    """Truncate ``text`` to the IO cap, appending ``…[truncated N chars]``.

    Same convention as talon#71. ``None`` passes through; non-strings coerce.
    """
    if text is None:
        return None
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:  # pragma: no cover - defensive
            return None
    cap = otel_max_io_chars()
    if len(text) <= cap:
        return text
    dropped = len(text) - cap
    return f"{text[:cap]}…[truncated {dropped} chars]"


def serialize_llm_input(
    *, system_prompt=None, user_prompt=None, messages=None
) -> str:
    """Serialize the prompt/messages sent to the model for an LLM span.

    Produces a JSON messages array when possible (the shape Phoenix renders),
    falling back to concatenated text on any serialization edge case.
    """
    try:
        if messages is not None:
            payload: Any = messages
        else:
            payload = []
            if system_prompt is not None:
                payload.append({"role": "system", "content": system_prompt})
            if user_prompt is not None:
                payload.append({"role": "user", "content": user_prompt})
        return json.dumps(payload, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover - defensive; never break the call
        parts = [p for p in (system_prompt, user_prompt) if p]
        if parts:
            return "\n\n".join(str(p) for p in parts)
        return str(messages) if messages is not None else ""


@contextmanager
def llm_span(
    name, *, input_value=None, model_name=None, agent_name=None, attributes=None,
    redact_errors=False,
):
    """Open an OpenInference LLM span via the process ``KestrelTracer``.

    Yields the underlying span (real or inert). Nesting is automatic: if an OTel
    span is already current, this nests under it; otherwise it is a root span.

    ``input.value`` is truncated at ``KESTREL_OTEL_MAX_IO_CHARS`` before it lands
    on the span, mirroring the output truncation in
    :func:`annotate_llm_response_span` so both prompt and response honor the same
    cap (issue #2573; talon#71 convention).
    """
    tracer = get_kestrel_tracer()
    effective_attributes = dict(attributes or {})
    effective_attributes.update(current_turn_span_attributes())
    original_error = None
    with tracer.llm_span(
        name,
        input_value=truncate_for_span(input_value),
        model_name=model_name,
        agent_name=agent_name,
        attributes=effective_attributes,
    ) as span:
        try:
            yield span
        except BaseException as error:
            if not redact_errors:
                raise
            # SDK/OTel otherwise records the entire explicit exception chain,
            # which can include a provider's echoed screenshot or prompt.
            # End this span without handing it that content, then propagate
            # the exact original error to its control/lifecycle owner.
            original_error = error
            if _OTEL_AVAILABLE and callable(getattr(span, "set_status", None)):
                span.set_status(StatusCode.ERROR, type(error).__name__)
            span.add_event("exception", {"exception.type": type(error).__name__})
    if original_error is not None:
        raise original_error


def annotate_llm_response_span(
    span, *, output_text=None, model_name=None, response=None
) -> None:
    """Stamp ``output.value`` / ``llm.model_name`` and additive token attrs.

    The served model and response text are only known once the call returns, so
    they are set here. Token attributes keep the legacy ``llm.usage.*`` keys
    additively for continuity with the retired ``agent.llm_call`` span.
    """
    if span is None:
        return
    try:
        # Inert/non-recording spans (endpoint unset) short-circuit before any
        # truncation work so annotation is free when tracing is off.
        if not span.is_recording():
            return
    except Exception:  # pragma: no cover - defensive
        return
    try:
        if model_name:
            span.set_attribute(OI_LLM_MODEL_NAME, model_name)
        if output_text is not None:
            span.set_attribute(OI_OUTPUT_VALUE, truncate_for_span(output_text))
        if response is not None:
            for attr, key in (
                ("input_tokens", "llm.usage.prompt_tokens"),
                ("output_tokens", "llm.usage.completion_tokens"),
                ("total_tokens", "llm.usage.total_tokens"),
            ):
                value = getattr(response, attr, None)
                if value is not None:
                    span.set_attribute(key, value)
    except Exception:  # pragma: no cover - annotation must never break the call
        logger.debug("Failed to annotate LLM span", exc_info=True)


def record_llm_attempt_failure(provider_name, error, *, redact_content: bool = False) -> None:
    """Record a failed provider attempt as an event on the current LLM span.

    Per-provider fallback attempts are retries of ONE logical LLM request, not
    separate calls (issue #2573, Q1), so they are span *events* on the single
    request span (the entry method's ``llm_span``, which is the current OTel
    span here) rather than their own spans. Cheap no-op when tracing is off or
    no span is recording; never raises.

    ``redact_content`` (#2674 finding 4): under an enforcing response audit the
    turn's prompt/response is withheld pending the verdict, and a provider
    exception's ``str()`` routinely embeds that prompt or the response body. The
    caller threads the per-invocation context's redaction flag here (never global
    state, so concurrent turns are isolated); when set, the event carries only the
    exception CLASS name — a safe category the operator can still triage on —
    instead of the raw error text. The provider name is always safe classification
    and is preserved in both modes.
    """
    if not _OTEL_AVAILABLE:
        return
    try:
        span = trace.get_current_span()
        if span is None or not span.is_recording():
            return
        if redact_content:
            error_attr = type(error).__name__ if error is not None else ""
        else:
            error_attr = truncate_for_span(str(error)) or ""
        span.add_event(
            "llm.attempt_failed",
            attributes={
                "llm.provider": str(provider_name) if provider_name else "",
                "error": error_attr,
            },
        )
    except Exception:  # pragma: no cover - events must never break the call
        logger.debug("Failed to record LLM attempt event", exc_info=True)


def current_trace_identity() -> tuple[Optional[str], Optional[str]]:
    """Return the current W3C trace/span identities when one is available."""

    if not _OTEL_AVAILABLE:
        return None, None
    try:
        span = trace.get_current_span()
        context = span.get_span_context() if span is not None else None
        if context is None or not context.is_valid:
            return None, None
        return f"{context.trace_id:032x}", f"{context.span_id:016x}"
    except Exception:  # pragma: no cover - correlation is best-effort
        logger.debug("Failed to read current trace identity", exc_info=True)
        return None, None


def span_trace_identity(span: Any) -> tuple[Optional[str], Optional[str]]:
    """Return one concrete span's W3C identities without requiring it current."""

    if span is None:
        return None, None
    try:
        context = span.get_span_context()
        if context is None or not context.is_valid:
            return None, None
        return f"{context.trace_id:032x}", f"{context.span_id:016x}"
    except Exception:  # pragma: no cover - correlation is best-effort
        logger.debug("Failed to read span trace identity", exc_info=True)
        return None, None
