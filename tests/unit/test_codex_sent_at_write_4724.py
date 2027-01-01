"""A Codex attempt's image transport is recorded when ``turn/start`` is
written to the app-server, never when its payload passes the check (#4724,
ruling rv-4724-1).

Two states, not three: a failure before the write leaves the row
``not_sent``; a failure after it leaves the row at the transport, since the
row records the format the image left in, not that it was received.

These tests drive the real ``CodexAdapter`` over the real
``CodexAppServerClient``, so ``request``, ``_request_unguarded`` and ``_send``
all run. Only the process is fake: its stdin hands each written frame to the
scripted app-server the Codex adapter tests use, and records what the
admission said at that moment.
"""

from __future__ import annotations

import asyncio
import functools
import json
import sys
from types import SimpleNamespace

import pytest

from kestrel_sovereign import execution_custody
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.llm import codex_adapter as codex_module
from kestrel_sovereign.llm.cancellation import AuthCancellationToken
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerConnectionClosed,
    CodexAppServerError,
    CodexAppServerRuntimeChanged,
    CodexAppServerTransportError,
    CodexProtocolRefusal,
)
from kestrel_sovereign.llm.image_transport import (
    CODEX_CATALOG,
    CODEX_LOCAL_IMAGE,
    NOT_SENT,
    PAYLOAD_CARRIES_IMAGE,
    ROUTE_DECLARED,
    VisionAdmission,
)
from tests.unit.test_codex_adapter import _TEXT_TURN, _FakeAppServer
from tests.unit.test_lease_stream_images_4583 import PNG
from tests.unit.test_vision_admission_3712 import _pin_plan_turn_cap
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)

PASSED = [ROUTE_DECLARED, CODEX_CATALOG, PAYLOAD_CARRIES_IMAGE]
SENT = {"image_transport": CODEX_LOCAL_IMAGE, "vision_admission": PASSED}
# Not sent, every check passed, and no refusal: an unsent failure that health
# must not count as a vision refusal (rv-4724-1 condition 6).
UNSENT = {"image_transport": NOT_SENT, "vision_admission": PASSED}
STALL = "turn idle for 120s with no completion"


class _Stdin:
    def __init__(self, server):
        self.server = server
        self.closing = False

    def is_closing(self):
        return self.closing

    def write(self, frame):
        self.server.wrote(json.loads(frame))


class _AppServer:
    """The app-server's end of the pipe.

    Each written request is answered by the scripted app-server, except
    ``turn/start``: ``turn_starts`` says what each one does once written
    (``"answered"``, ``"closed"`` for the process exiting, ``"rpc_error"``,
    ``"timeout"`` for no reply). ``before_turn_start`` lists, per turn, a
    fault set up just before the adapter's ``turn/start`` request, so that
    request fails before its frame is written. ``streams`` lists, per answered
    turn, ``"text"`` or ``"stall"`` (the idle failure the adapter retries).
    """

    def __init__(self, monkeypatch, admission, *, chatgpt, turn_starts=(), before_turn_start=(), streams=()):
        self.script = _FakeAppServer(_TEXT_TURN)
        self.admission = admission
        self.turn_starts = list(turn_starts)
        self.before_turn_start = list(before_turn_start)
        self.streams = list(streams)
        # (method, the admission's image_transport when the frame was written)
        self.writes: list[tuple[str, str]] = []
        self.turn_start_requests = 0
        self.app = app = CodexAppServerClient(binary="offline-codex-not-invoked", require_chatgpt_account=chatgpt)
        app._runtime_home = SimpleNamespace(name="first", cleanup=lambda: None)
        app._thread_cwd = "/kestrel/codex-home-first/thread-cwd"
        app._initialized = True
        app._proc = SimpleNamespace(stdin=_Stdin(self), returncode=None, pid=None)
        original_request = app.request

        async def started():
            return None

        async def request(method, params=None, **kwargs):
            if method == "turn/start":
                self.turn_start_requests += 1
                fault = self.before_turn_start.pop(0) if self.before_turn_start else None
                if fault is not None:
                    fault(app, params)
                if self.turn_starts and self.turn_starts[0] == "timeout":
                    kwargs["timeout"] = 0.05
            return await original_request(method, params, **kwargs)

        monkeypatch.setattr(app, "ensure_started", started)
        monkeypatch.setattr(app, "request", request)
        monkeypatch.setattr(app, "iter_turn_events", self.iter_turn_events)
        self.adapter = CodexAdapter()
        self.adapter._client = app

    def wrote(self, message):
        method = message.get("method")
        self.writes.append((method, self.admission.record()["image_transport"]))
        mid = message.get("id")
        if mid is None or method is None:
            return
        loop = asyncio.get_running_loop()
        if method == "turn/start":
            outcome = self.turn_starts.pop(0)
            if outcome == "timeout":
                return
            if outcome == "closed":
                loop.call_soon(self.app._fail_all, CodexAppServerConnectionClosed("codex app-server exited"))
                return
            if outcome == "rpc_error":
                loop.call_soon(self.app._dispatch, {"id": mid, "error": {"code": -32600, "message": "turn refused"}})
                return
            assert outcome == "answered", outcome
        loop.create_task(self._answer(mid, method, message.get("params")))

    async def _answer(self, mid, method, params):
        if method == "model/list":
            result = {"data": [{"model": "live-plan-model", "isDefault": True,
                                "inputModalities": ["text", "image"]}], "nextCursor": None}
        else:
            result = await self.script.request(method, params)
        if method == "thread/start" and self.app._require_chatgpt_account:
            # The OpenAI Plan client accepts only a thread the app-server
            # confirms as environment-free, on the provider and model asked.
            result["thread"]["environments"] = []
            result.update(model=params.get("model"), modelProvider="openai", cwd=params.get("cwd"))
        self.app._dispatch({"id": mid, "result": result})

    async def iter_turn_events(self, sink, **kwargs):
        if self.streams.pop(0) == "stall":
            error = CodexAppServerTransportError(STALL)
            error.exceeds_cap = False
            raise error
        async for event in self.script.iter_turn_events(sink, **kwargs):
            yield event

    async def ask(self):
        return await self.adapter.get_response(
            None, "auto", [{"role": "user", "content": "describe the image"}], session_id="sent-4724",
            eager_images=[PNG], require_images=True, image_admission=self.admission,
        )

    def turn_start_writes(self):
        return [transport for method, transport in self.writes if method == "turn/start"]


@pytest.fixture(params=[True, False], ids=["plan-client", "plain-client"])
def app_server(request, monkeypatch):
    """Builds the app-server for a case, on the client the OpenAI Plan route
    builds (which isolates ``turn/start``) and on the plain client:
    ``request`` must forward the write signal on each of its branches."""
    return functools.partial(_AppServer, monkeypatch, chatgpt=request.param)


def _admission():
    admission = VisionAdmission()
    admission.start()
    admission.passed(ROUTE_DECLARED)
    return admission


def _closed_error(app, _params):
    app._closed_error = CodexAppServerConnectionClosed("codex app-server exited")


def _stdin_closing(app, _params):
    app._proc.stdin.closing = True


def _protocol_refusal(app, params):
    app._thread_protocol_refusals[params["threadId"]] = CodexProtocolRefusal("refused item on this thread")


def _runtime_changed(app, _params):
    # ``request`` checks the runtime after ``ensure_started``: the process the
    # turn was admitted on is gone.
    app._runtime_home.name += "-replaced"


def _deny_work_in(function_name, admission):
    """``require_execution_work`` denies work when ``function_name`` asks for
    ``turn/start``, after the payload check and before the write."""
    allowed = execution_custody.require_execution_work

    def require_execution_work(owner=None):
        caller = sys._getframe(1)
        if (
            caller.f_code.co_name == function_name
            and (function_name != "_request_unguarded" or caller.f_locals.get("method") == "turn/start")
            and PAYLOAD_CARRIES_IMAGE in admission.attempt_checks
        ):
            raise ExecutionAuthorityError("synthetic: execution custody denied the turn")
        allowed(owner)

    return require_execution_work


# --- rv-4724-1 item 9: a failure before the write leaves the row not_sent ---


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [_closed_error, _stdin_closing, _protocol_refusal],
                         ids=["stored-closed-error", "stdin-closing", "stored-protocol-refusal"])
async def test_a_turn_start_that_fails_before_its_write_leaves_the_row_not_sent(app_server, fault):
    admission = _admission()
    server = app_server(admission, before_turn_start=[fault])
    with pytest.raises(CodexAppServerError):
        await server.ask()
    assert server.turn_start_writes() == []
    assert admission.record() == UNSENT


@pytest.mark.asyncio
async def test_a_runtime_change_before_the_write_leaves_the_row_not_sent(app_server):
    # The first change is retried on the replacement process; the retry's
    # runtime changes again, so neither turn writes.
    admission = _admission()
    server = app_server(admission, before_turn_start=[_runtime_changed, _runtime_changed])
    with pytest.raises(CodexAppServerRuntimeChanged):
        await server.ask()
    assert server.turn_start_writes() == []
    assert admission.record() == UNSENT


@pytest.mark.asyncio
@pytest.mark.parametrize("function_name", ["_run_turn", "_request_unguarded"])
async def test_execution_custody_denying_the_turn_before_its_write_leaves_the_row_not_sent(
    app_server, monkeypatch, function_name,
):
    admission = _admission()
    server = app_server(admission)
    monkeypatch.setattr(execution_custody, "require_execution_work", _deny_work_in(function_name, admission))
    with pytest.raises(ExecutionAuthorityError, match="synthetic"):
        await server.ask()
    assert server.turn_start_writes() == []
    assert admission.record() == UNSENT


@pytest.mark.asyncio
async def test_a_cancelled_auth_token_before_the_write_fires_nothing(app_server):
    # Only the handshake passes a token, so this is the client alone: the
    # token is checked before the frame is built.
    admission = _admission()
    admission.begin_attempt()
    admission.attempt_passed(CODEX_CATALOG)
    admission.attempt_passed(PAYLOAD_CARRIES_IMAGE)
    server = app_server(admission)
    token = AuthCancellationToken()
    token.cancel()
    with pytest.raises(CodexAppServerError):
        await server.app._request_unguarded(
            "turn/start", {"threadId": "thr-1", "input": []}, timeout=1, cancellation_token=token,
            on_write=functools.partial(admission.sent, CODEX_LOCAL_IMAGE),
        )
    assert server.writes == []
    assert admission.record() == UNSENT


# --- item 10: once written, the row keeps the transport, however it ends ---


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, raised", [
    ("closed", CodexAppServerConnectionClosed),
    ("timeout", CodexAppServerTransportError),
    ("rpc_error", CodexAppServerError),
], ids=["process-exited", "timed-out", "rpc-error"])
async def test_a_turn_start_that_fails_after_its_write_keeps_the_transport(app_server, outcome, raised):
    admission = _admission()
    server = app_server(admission, turn_starts=[outcome])
    with pytest.raises(raised):
        await server.ask()
    assert server.turn_start_writes() == [CODEX_LOCAL_IMAGE]
    assert admission.record() == SENT


@pytest.mark.asyncio
async def test_an_answered_turn_keeps_the_transport(app_server):
    admission = _admission()
    server = app_server(admission, turn_starts=["answered"], streams=["text"])
    response = await server.ask()
    assert response.content == "Hello"
    assert admission.record() == SENT


# --- item 11 and condition 5: recorded first, and only by the image's request ---


@pytest.mark.asyncio
async def test_the_transport_is_recorded_before_the_frame_is_written_and_by_that_frame_only(app_server):
    admission = _admission()
    server = app_server(admission, turn_starts=["answered"], streams=["text"])
    await server.ask()
    methods = [method for method, _ in server.writes]
    first_turn = methods.index("turn/start")
    assert first_turn > 0, "the turn's thread and catalog requests are written first"
    # Every request before the turn wrote nothing that fired the record...
    assert all(transport != CODEX_LOCAL_IMAGE for _, transport in server.writes[:first_turn])
    # ...and the turn's own frame met the record already set.
    assert server.writes[first_turn] == ("turn/start", CODEX_LOCAL_IMAGE)


# --- item 12: a retry that fails before its write keeps the first turn's send ---


@pytest.mark.asyncio
async def test_a_retry_that_fails_before_its_write_keeps_what_the_first_turn_wrote(app_server, monkeypatch):
    monkeypatch.setattr(codex_module, "_codex_retry_wait_seconds", lambda: 0.0)
    _pin_plan_turn_cap(monkeypatch)
    admission = _admission()
    server = app_server(
        admission,
        turn_starts=["answered"], streams=["stall"], before_turn_start=[None, _stdin_closing],
    )
    with pytest.raises(CodexAppServerTransportError, match="retried once"):
        await server.ask()
    assert server.turn_start_requests == 2, "the stalled turn was not retried"
    assert server.turn_start_writes() == [CODEX_LOCAL_IMAGE]
    assert admission.record() == SENT
