"""The streaming route walks, and the audit walk, say nothing of a provider's
error text on a redacted turn (#4784).

#4729 held ``get_response``'s walk to this: on a turn with ``redact_content``
(an enforcing audit's buffered turn) a provider's error text can echo the
withheld prompt, so no log record and no raised message may carry it, only
the error's type. The three streaming walks (``get_streaming_response``,
``stream_with_messages``, ``stream_with_tool_detection``) formatted the error
itself at every exit; the strict audit's walk did the same in its verdict's
reasoning and logged tracebacks. Each error here holds a sentinel; redacted,
it must appear nowhere; unredacted, it appears, which shows the test looks
where the text goes.
"""

import ast
import inspect
import logging
import types
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import anthropic
import pytest

from kestrel_sovereign.llm import service as service_module
from kestrel_sovereign.llm import streaming as streaming_module
from kestrel_sovereign.llm.codex_app_server import CodexAppServerError, CodexAppServerTransportError
from kestrel_sovereign.llm.error_handling import LLMProviderError
from kestrel_sovereign.llm.generation_gate import UnfinishedAfterInlineToolsError
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.remote_backend import BackendType
from kestrel_sovereign.llm.service import LLMService
from kestrel_sovereign.llm.streaming import LLMStreamingError
from tests.unit.test_audit_route_rejection import AUDITED_TEXT, _route, _service, _StubRoute
from tests.unit.test_provider_bad_request_4722 import _status_error
from tests.unit.test_route_walk_error_text_4728_4729 import _logged
from tests.unit.test_streaming_no_codex_escalation import (
    _build_configured_host,
    _OkAdapter,
    _provider,
    _RaisingAdapter,
    _RecordingHost,
)

SENTINEL = "withheld-prompt-echo-4784"

DOORS = ["get_streaming_response", "stream_with_messages", "stream_with_tool_detection"]


class _PartialThenRaise:
    """A route that streams part of its answer, then fails."""

    def __init__(self, exc: BaseException, host: _RecordingHost, name: str):
        self._exc = exc
        self._host = host
        self._name = name

    async def get_streaming_response(self, **kwargs) -> AsyncIterator[str]:
        self._host.attempted.append(self._name)
        yield "partial"
        raise self._exc

    async def get_streaming_response_with_tools(self, **kwargs) -> AsyncIterator[Any]:
        self._host.attempted.append(self._name)
        yield "partial"
        raise self._exc


def _host(*routes) -> _RecordingHost:
    """``routes`` are ``(name, adapter_class, exc)``; the remote-GPU probe of
    the message walks is off, so each walk runs its provider chain."""
    host = _RecordingHost([])
    host.providers = [
        _provider(name, kind(host, name) if exc is None else kind(exc, host, name))
        for name, kind, exc in routes
    ]
    host._backend = BackendType.LOCAL
    host._remote_client = None
    return host


def _error():
    return RuntimeError(f"provider said: {SENTINEL}")


def _scenario(name):
    """A host for one way a streaming walk ends, and the ``model_override``
    that selects it."""
    if name == "every-route-failed":
        return _host(("openai:api", _RaisingAdapter, _error()),
                     ("anthropic:api", _RaisingAdapter, _error())), None
    if name == "selected-route":
        return _host(("anthropic:api", _RaisingAdapter, _error()),
                     ("openai:api", _OkAdapter, None)), "anthropic/claude-haiku-4-5"
    if name == "configured-routes-exhausted":
        host = _build_configured_host(
            [("openai:api", "raise", _error()), ("anthropic:api", "ok", None)],
            route_priority=["openai:api"],
        )
        host._backend = BackendType.LOCAL
        host._remote_client = None
        return host, None
    if name == "failed-after-output":
        return _host(("anthropic:api", _PartialThenRaise, _error()),
                     ("openai:api", _OkAdapter, None)), None
    assert name == "harness-owned"
    return _host(("openai:plan", _RaisingAdapter,
                  CodexAppServerTransportError(f"codex turn idle: {SENTINEL}")),
                 ("anthropic:api", _OkAdapter, None)), None


SCENARIOS = ["every-route-failed", "selected-route", "configured-routes-exhausted",
             "failed-after-output", "harness-owned"]


async def _walk(host, door, *, redact, model_override=None):
    """Drain one streaming walk; return what it raised."""
    context = LLMInvocationContext(redact_content=True) if redact else None
    if door == "get_streaming_response":
        stream = host.get_streaming_response(
            system_prompt="s", user_prompt="hi", model_override=model_override,
            invocation_context=context)
    elif door == "stream_with_messages":
        stream = host.stream_with_messages(
            messages=[{"role": "user", "content": "hi"}], model_override=model_override,
            invocation_context=context)
    else:
        stream = host.stream_with_tool_detection(
            messages=[{"role": "user", "content": "hi"}], tools=None,
            model_override=model_override, invocation_context=context)
    with pytest.raises(LLMStreamingError) as raised:
        async for _ in stream:
            pass
    return raised.value


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("door", DOORS)
@pytest.mark.asyncio
async def test_a_redacted_streaming_walk_says_only_the_type(caplog, door, scenario):
    caplog.set_level(logging.DEBUG)
    host, model_override = _scenario(scenario)
    raised = await _walk(host, door, redact=True, model_override=model_override)
    logged = _logged(caplog)
    assert SENTINEL not in logged
    assert SENTINEL not in str(raised)
    kind = "CodexAppServerTransportError" if scenario == "harness-owned" else "RuntimeError"
    assert kind in str(raised)
    assert kind in logged
    assert not any(record.exc_info for record in caplog.records)
    # The error itself is kept for the caller's verdicts; only its text is held back.
    assert SENTINEL in str(raised.underlying.__cause__ or raised.underlying)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("door", DOORS)
@pytest.mark.asyncio
async def test_an_unredacted_streaming_walk_still_carries_the_text(caplog, door, scenario):
    """The control: the same walk without redaction logs and raises the text."""
    caplog.set_level(logging.DEBUG)
    host, model_override = _scenario(scenario)
    raised = await _walk(host, door, redact=False, model_override=model_override)
    assert SENTINEL in _logged(caplog)
    assert SENTINEL in str(raised)


@pytest.mark.parametrize("redact", [True, False], ids=["redacted", "unredacted"])
@pytest.mark.parametrize("door", DOORS)
@pytest.mark.asyncio
async def test_a_route_disabled_on_a_redacted_walk_records_only_the_type(caplog, door, redact):
    """The real ``_maybe_disable_route`` keeps the error's text as the route's
    disable reason and logs it; each streaming walk now tells it the turn is
    redacted, as ``get_response``'s walk does."""
    caplog.set_level(logging.DEBUG)
    host = _host(("openai:api", _RaisingAdapter, PermissionError(f"invalid_api_key {SENTINEL}")),
                 ("anthropic:api", _OkAdapter, None))
    host._maybe_disable_route = types.MethodType(LLMService._maybe_disable_route, host)
    host._is_permanent_auth_error = LLMService._is_permanent_auth_error
    context = LLMInvocationContext(redact_content=True) if redact else None
    if door == "get_streaming_response":
        stream = host.get_streaming_response(system_prompt="s", user_prompt="hi",
                                             invocation_context=context)
    elif door == "stream_with_messages":
        stream = host.stream_with_messages(messages=[{"role": "user", "content": "hi"}],
                                           invocation_context=context)
    else:
        stream = host.stream_with_tool_detection(messages=[{"role": "user", "content": "hi"}],
                                                 tools=None, invocation_context=context)
    async for _ in stream:
        pass
    assert host.attempted == ["openai:api", "anthropic:api"]
    reason = host._disabled_routes["openai:api"]
    assert (reason == "PermissionError") is redact
    assert (SENTINEL in _logged(caplog)) is not redact


@pytest.mark.parametrize("redact", [True, False], ids=["redacted", "unredacted"])
@pytest.mark.asyncio
async def test_the_inline_tools_exit_says_only_the_verdicts_type(caplog, redact):
    """A Codex turn that ran tools and then failed to start carries the
    app-server's own error text as its verdict; the tool walk's no-fallback
    exit raised it whole (review of #4784, P2)."""
    caplog.set_level(logging.DEBUG)
    verdict = CodexAppServerError(f"turn/start refused: {SENTINEL} (code=-32000)")
    unfinished = UnfinishedAfterInlineToolsError(
        "openai:plan", verdict, executed_tool_calls=[{"name": "t"}])
    unfinished.__cause__ = verdict
    host = _host(("openai:plan", _RaisingAdapter, unfinished), ("anthropic:api", _OkAdapter, None))
    raised = await _walk(host, "stream_with_tool_detection", redact=redact)
    assert host.attempted == ["openai:plan"]
    assert raised.underlying is unfinished
    assert "ran tools inside its call" in str(raised)
    assert (SENTINEL in str(raised)) is not redact
    assert (SENTINEL in _logged(caplog)) is not redact
    if redact:
        assert "CodexAppServerError" in str(raised)


# ------------------------------------------------------------ the audit walk


def _passed_through():
    """An already-classified provider error: ``handle_llm_errors`` passes it
    through unchanged, text and all, so only the audit walk's own lines can
    keep its text out."""
    return LLMProviderError("anthropic:plan", SENTINEL, _status_error(anthropic, 500, SENTINEL))


def _audit_scenario(name):
    if name == "route-failed":
        return _service([_route("anthropic:plan", _StubRoute(raise_exc=_passed_through()))])
    svc = _service([_route("anthropic:plan", _StubRoute())])
    # An error no per-route handler takes ends in the walk's outer handlers.
    svc._resolve_concrete_model = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError(SENTINEL))
    return svc


AUDIT_SCENARIOS = ["route-failed", "unexpected-error"]


@pytest.mark.parametrize("scenario", AUDIT_SCENARIOS)
@pytest.mark.asyncio
async def test_a_strict_audit_says_only_the_type(caplog, scenario):
    """The strict audit judges prose it withholds; a failed audit's reasoning
    and log lines name the error's type and carry no traceback."""
    caplog.set_level(logging.DEBUG)
    verdict = await _audit_scenario(scenario).get_audit_response(AUDITED_TEXT, redact_content=True)
    assert verdict["audited"] is False and verdict["risk_level"] == 3
    assert SENTINEL not in verdict["reasoning"]
    assert SENTINEL not in _logged(caplog)
    kind = "InternalServerError" if scenario == "route-failed" else "RuntimeError"
    assert kind in verdict["reasoning"]
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.parametrize("scenario", AUDIT_SCENARIOS)
@pytest.mark.asyncio
async def test_an_advisory_audit_still_carries_the_text(caplog, scenario):
    caplog.set_level(logging.DEBUG)
    verdict = await _audit_scenario(scenario).get_audit_response(AUDITED_TEXT)
    assert SENTINEL in verdict["reasoning"]
    assert SENTINEL in _logged(caplog)


# ------------------------------------------------------ Vertex's stream lines


def _vertex_client(error):
    from types import SimpleNamespace

    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        generate_content_stream=AsyncMock(side_effect=error))))


@pytest.mark.parametrize("method", ["get_streaming_response", "get_streaming_response_with_tools"])
@pytest.mark.asyncio
async def test_the_vertex_stream_lines_log_only_the_type(caplog, method):
    """The adapter has no view of the turn's redaction; the walk that called
    it logs the text when the turn allows it."""
    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    caplog.set_level(logging.DEBUG)
    stream = getattr(VertexAIAdapter(), method)(
        client=_vertex_client(ValueError(SENTINEL)), model="gemini-synthetic",
        messages=[{"role": "user", "content": "hi"}])
    with patch("kestrel_sovereign.llm.retry.asyncio.sleep", AsyncMock()):
        with pytest.raises(ValueError):
            async for _ in stream:
                pass
    assert "ValueError" in _logged(caplog)
    assert SENTINEL not in _logged(caplog)


# ------------------------------------------------------------ every site


ROUTE_WALKS = [
    (streaming_module.StreamingMixin, "_get_streaming_response_frozen"),
    (streaming_module.StreamingMixin, "stream_with_messages"),
    (streaming_module.StreamingMixin, "stream_with_tool_detection"),
    (service_module.LLMService, "_get_response_frozen"),
    (service_module.LLMService, "_generate_with_messages_inner"),
    (service_module.LLMService, "get_audit_response"),
]

#: Handlers for Kestrel's own refusals, which carry no provider text: they may
#: say their error as it is, readable on a redacted turn too (#4729).
KESTREL_OWN = {"ModelNotAvailableForRoute", "DispatchDenied"}


def _caught_names(handler: ast.ExceptHandler) -> set:
    node = handler.type
    elements = node.elts if isinstance(node, ast.Tuple) else [node] if node else []
    return {element.attr if isinstance(element, ast.Attribute) else getattr(element, "id", "")
            for element in elements}


#: What a handler may do to its error without saying its text.
SAFE_READERS = {"provider_error_text", "type"}
#: Attributes of an error that are not its text. ``original_error``,
#: ``message``, ``args``, ``verdict`` and the chain are.
SAFE_ATTRIBUTES = {"provider", "model", "status_code"}
#: The only ``exc_info`` a walk may pass: on an unredacted turn.
REDACT_FLAGS = {"redact", "_redact"}


def _says(expression: ast.AST, name: str) -> bool:
    """Whether ``expression`` reads the error ``name`` other than through a
    safe reader or a safe attribute."""
    allowed = set()
    for inner in ast.walk(expression):
        if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
                and inner.func.id in SAFE_READERS and inner.args):
            allowed.add(id(inner.args[0]))
        if isinstance(inner, ast.Attribute) and inner.attr in SAFE_ATTRIBUTES:
            allowed.add(id(inner.value))
    return any(isinstance(inner, ast.Name) and inner.id == name and id(inner) not in allowed
               for inner in ast.walk(expression))


def _formats(node: ast.AST, name: str):
    """Where ``node`` says the error ``name`` as text: in an f-string, a
    ``%`` or ``.format`` template, ``str()`` or ``repr()``, or a logger
    argument; and where it logs a traceback other than on an unredacted turn."""
    for inner in ast.walk(node):
        if isinstance(inner, ast.FormattedValue) and _says(inner.value, name):
            yield inner.lineno, "f-string"
        elif isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mod) and _says(inner.right, name):
            yield inner.lineno, "% template"
        elif isinstance(inner, ast.Call):
            func = inner.func
            arguments = [*inner.args, *(keyword.value for keyword in inner.keywords)]
            if isinstance(func, ast.Name) and func.id in ("str", "repr") and any(
                    _says(argument, name) for argument in inner.args):
                yield inner.lineno, f"{func.id}()"
            if isinstance(func, ast.Attribute) and func.attr == "format" and any(
                    _says(argument, name) for argument in arguments):
                yield inner.lineno, ".format()"
            if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id == "logger"):
                if any(_says(argument, name) for argument in inner.args[1:]):
                    yield inner.lineno, "logger argument"
                for keyword in inner.keywords:
                    if keyword.arg == "exc_info" and not (
                            isinstance(keyword.value, ast.UnaryOp)
                            and isinstance(keyword.value.op, ast.Not)
                            and isinstance(keyword.value.operand, ast.Name)
                            and keyword.value.operand.id in REDACT_FLAGS):
                        yield inner.lineno, "exc_info"
                if func.attr == "exception":
                    yield inner.lineno, "logger.exception"


def _function_node(function) -> ast.AST:
    """``function``'s node, parsed from its whole module: its own source does
    not dedent (the audit's prompt has lines at column 0)."""
    function = inspect.unwrap(function)  # execution_work_stream wraps two walks
    _lines, start = inspect.getsourcelines(function)
    with open(inspect.getsourcefile(function), encoding="utf-8") as source:
        module = ast.parse(source.read())
    [node] = [node for node in ast.walk(module)
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and node.name == function.__name__
              and min([node.lineno, *(d.lineno for d in node.decorator_list)]) == start]
    return node


@pytest.mark.parametrize("owner,method", ROUTE_WALKS, ids=[m for _, m in ROUTE_WALKS])
def test_no_route_walk_handler_says_a_provider_error_itself(owner, method):
    """Every handler of every route walk reads a provider's error only through
    ``provider_error_text`` (or its type): the property #4729 and #4784 hold at
    each site, held here for any line added later. It cannot see an error
    copied to another name, or formatted inside a helper the walk calls; the
    behavioural tests above hold those exits."""
    tree = _function_node(getattr(owner, method))
    handlers = [node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)
                and not _caught_names(node) <= KESTREL_OWN]
    assert handlers
    # A handler with no name says no text, but may still log a traceback.
    found = [(line, how) for handler in handlers for statement in handler.body
             for line, how in _formats(statement, handler.name or "<unnamed>")]
    # The walk's last error outlives its handler: the lines after the loop
    # say it too.
    found += [(line, f"last_error: {how}") for line, how in _formats(tree, "last_error")
              if how not in ("exc_info", "logger.exception")]
    assert not found, f"{method} says a provider error itself at (line, how): {found}"
