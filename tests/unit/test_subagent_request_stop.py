"""Stop cancels a feature subagent's model request while it is in flight (#4842).

A feature subagent's whole run is ONE call in its turn's tool batch, and Stop
joins a batch rather than cancelling it (``_execute_tool_batch_at_stop_boundary``;
on Codex, the parent turn's teardown joins its inline tool handlers the same
way). #4821 made the subagent check Stop between its calls and requests, but
the request it was waiting on still ran to its end: the subagent's model calls
passed no ``cancel_token``. A provider request that stalls -- a Codex turn that
goes silent, a stream that sends nothing -- then held the turn open after Stop,
so the UI could not show the turn as stopped and the next message could not run.

These tests block a subagent's model request the way a stalled provider does
(it answers only when its cancel token fires) and Stop the turn with the
agent's own ``cancel_current_request``. The turn must end promptly, and the
dispatch must return a Stopped failure that lists what the subagent ran.
"""

from __future__ import annotations

import asyncio
import contextvars

import pytest
import pytest_asyncio
from kestrel_sdk.llm.adapter import LLMResponse
from kestrel_sdk.resources import ResourceOutcomeUnknown
from kestrel_sdk.tools.base import ToolCategory, ToolSchema

from kestrel_sovereign._async_ownership import raise_owned_outcome
from kestrel_sovereign.agent.invocation import InvocationCancelledError
from kestrel_sovereign.agent.orchestrator_engine import is_failure_envelope
from kestrel_sovereign.features.base import Feature
from kestrel_sovereign.llm.cancellation import await_or_cancelled
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient
from kestrel_sovereign.tools.effect_journal import requires_tool_effect_reconciliation
from tests.utils.native_tool_effects import drive_native


class _Tool:
    """A tool with a real schema, so the subagent's budget gate can measure it."""

    def __init__(self, name: str):
        self.name = name
        self.schema = ToolSchema(
            name=name, description=f"tool {name}", category=ToolCategory.UTILITY,
        )
        self.ran = 0

    async def execute(self, **_kwargs):
        self.ran += 1
        return {"success": True}


class _Feature(Feature):
    @property
    def tool_description(self) -> str:
        return "files"

    async def initialize(self):
        return None

    def get_tools(self):
        return list(self._tools)


class _Call:
    def __init__(self, name, id="c1"):
        self.name = name
        self.id = id
        self.arguments = {}


class _StalledProvider:
    """A provider whose requests answer only what ``answers`` scripts.

    A request with no scripted answer stalls, as a silent Codex turn or an
    idle stream does, until its cancel token fires. ``release`` ends every
    stalled request, so a test that fails still cleans up.
    """

    def __init__(self, *answers):
        self._answers = list(answers)
        self.tokens = []
        self.stalled = asyncio.Event()
        self.release = asyncio.Event()

    async def _request(self, kwargs):
        self.tokens.append(kwargs.get("cancel_token"))
        if self._answers:
            return self._answers.pop(0)
        self.stalled.set()
        await await_or_cancelled(self.release.wait(), kwargs.get("cancel_token"))
        return LLMResponse(content="released after the test ended")

    async def generate(self, **kwargs):
        return await self._request(kwargs)

    async def generate_with_messages(self, **kwargs):
        return await self._request(kwargs)


@pytest_asyncio.fixture
async def subagent(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:4842-subagent-request-stop")
    feature = _Feature(agent)
    feature._tools = [_Tool("list_files"), _Tool("read_file")]
    agent.features[feature.name] = feature
    return agent, feature


def _dispatch_in_tool_batch(agent, feature, results):
    """A turn whose one tool call dispatches ``feature`` as a subagent."""

    async def dispatch():
        results["envelope"] = await feature.execute_as_subagent(task="list the files")

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            dispatch, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    return turn


async def _until_or_ended(run, condition):
    """Wait up to 10 s for ``condition``; give up early if ``run`` ends."""
    async with asyncio.timeout(10):
        while not condition() and not run.done():
            await asyncio.sleep(0.01)
    assert condition(), "the turn ended before its subagent's request stalled"


async def _ends_after_stop(run, release, expected=InvocationCancelledError):
    """Assert ``run``, a stopped turn, ends within 5 s, raising ``expected``.

    Waited on with ``asyncio.wait``, which does not cancel ``run``: a turn
    that stays stalled is reported as such, and ``release()`` then ends the
    stalled request so the test still cleans up. Returns what ``run`` raised.
    """
    try:
        await asyncio.wait({run}, timeout=5)
        assert run.done(), "the turn was still running 5 s after Stop"
        with pytest.raises(expected) as raised:
            run.result()
        return raised.value
    finally:
        release()
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)


async def _stop_while_stalled(agent, provider, run, invocation_id):
    """Stop the turn once its subagent's request stalls; it must end in 5 s."""
    try:
        await _until_or_ended(run, provider.stalled.is_set)
        assert agent.cancel_current_request(request_id=invocation_id)
    finally:
        await _ends_after_stop(run, provider.release.set)


def _assert_stopped(envelope, ending):
    assert is_failure_envelope(envelope), envelope
    assert envelope["success"] is False
    assert envelope["error"].startswith("Stopped: the turn was stopped before"), envelope
    assert envelope["error"].endswith(ending), envelope
    # The envelope carries plain text, not the loop's marker type.
    assert type(envelope["error"]) is str


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_stop_cancels_the_first_model_request_of_a_subagent(subagent):
    agent, feature = subagent
    provider = _StalledProvider()
    agent.llm_service = provider
    invocation_id, results = "turn-4842-first-request", {}

    run = asyncio.create_task(drive_native(
        agent, _dispatch_in_tool_batch(agent, feature, results), invocation_id=invocation_id,
    ))
    await _stop_while_stalled(agent, provider, run, invocation_id)

    assert provider.tokens[0] is not None, "the request carried no cancel token"
    _assert_stopped(results["envelope"], "It had made no tool call.")
    assert [tool.ran for tool in feature._tools] == [0, 0]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_stop_cancels_a_continuation_request_and_lists_the_calls_made(subagent):
    agent, feature = subagent
    provider = _StalledProvider(LLMResponse(content="", tool_calls=[_Call("list_files")]))
    agent.llm_service = provider
    invocation_id, results = "turn-4842-continuation", {}

    run = asyncio.create_task(drive_native(
        agent, _dispatch_in_tool_batch(agent, feature, results), invocation_id=invocation_id,
    ))
    await _stop_while_stalled(agent, provider, run, invocation_id)

    assert len(provider.tokens) == 2
    assert provider.tokens[1] is not None, "the continuation carried no cancel token"
    _assert_stopped(
        results["envelope"],
        "The 1 tool call(s) it made, each with what it returned: list_files: returned success.",
    )
    assert [tool.ran for tool in feature._tools] == [1, 0]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_stop_cancels_a_repair_request_and_keeps_the_last_message(subagent):
    """The first answer narrates a step and calls nothing, so the subagent
    sends a repair request; that request stalls."""
    agent, feature = subagent
    provider = _StalledProvider(LLMResponse(content="Let me check the file.", tool_calls=[]))
    agent.llm_service = provider
    invocation_id, results = "turn-4842-repair", {}

    run = asyncio.create_task(drive_native(
        agent, _dispatch_in_tool_batch(agent, feature, results), invocation_id=invocation_id,
    ))
    await _stop_while_stalled(agent, provider, run, invocation_id)

    assert len(provider.tokens) == 2
    assert provider.tokens[1] is not None, "the repair carried no cancel token"
    _assert_stopped(
        results["envelope"],
        "It had made no tool call. Its last message, which may be unfinished: "
        "Let me check the file.",
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_the_loop_sees_between_requests_is_a_failure_too(subagent):
    """#4842 (review rounds 8-9 of #4840): a Stop the loop observed was
    returned as ``success: True``, so the dispatch was recorded as a success
    and its tools were mounted, while a dispatch stopped before it started
    was a failure. Every Stopped dispatch is a failure."""
    agent, feature = subagent
    invocation_id, results = "turn-4842-between-requests", {}

    class _Provider:
        async def generate(self, **_kwargs):
            return LLMResponse(content="", tool_calls=[_Call("list_files")])

    agent.llm_service = _Provider()
    tool = feature._tools[0]
    original = tool.execute

    async def execute_then_stop(**kwargs):
        result = await original(**kwargs)
        assert agent.cancel_current_request(request_id=invocation_id)
        return result

    tool.execute = execute_then_stop

    with pytest.raises(InvocationCancelledError):
        async with asyncio.timeout(10):
            await drive_native(
                agent, _dispatch_in_tool_batch(agent, feature, results),
                invocation_id=invocation_id,
            )

    _assert_stopped(
        results["envelope"],
        "The 1 tool call(s) it made, each with what it returned: list_files: returned success.",
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_task_cancelled_during_a_subagent_request_is_not_turned_into_a_result(subagent):
    """Outside a tool batch, Stop also cancels the task the subagent runs
    in. That cancellation is not the request's own: it must propagate, not
    become a Stopped result the cancelled task goes on to return."""
    agent, feature = subagent
    provider = _StalledProvider()
    agent.llm_service = provider
    invocation_id, results = "turn-4842-task-cancelled", {}

    async def dispatch():
        results["envelope"] = await feature.execute_as_subagent(task="list the files")

    run = asyncio.create_task(drive_native(agent, dispatch, invocation_id=invocation_id))
    await _stop_while_stalled(agent, provider, run, invocation_id)

    assert "envelope" not in results, results


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_request_cancelled_without_a_stop_is_not_turned_into_a_result(subagent):
    """Only the turn's Stop makes a cancelled request a Stopped result. A
    cancellation the route raises on its own, with no Stop, propagates."""
    agent, feature = subagent
    results = {}

    class _Provider:
        async def generate(self, **_kwargs):
            raise asyncio.CancelledError

    agent.llm_service = _Provider()

    with pytest.raises((asyncio.CancelledError, InvocationCancelledError)):
        async with asyncio.timeout(10):
            await drive_native(
                agent, _dispatch_in_tool_batch(agent, feature, results),
                invocation_id="turn-4842-no-stop",
            )

    assert "envelope" not in results, results


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stopped_request_lists_each_call_it_ran_once_with_what_it_returned(subagent):
    """A route that runs tools inside its request (Codex) reports them on the
    response, and a request Stop cancels has none. Its calls come from the
    inline executor that answered them: each once, whatever it returned,
    with no call an earlier request already reported."""
    agent, feature = subagent
    invocation_id, results = "turn-4842-inline-record", {}
    stalled, release = asyncio.Event(), asyncio.Event()

    async def execute(*, tool_name, args, return_with_effective_args=False, **_kwargs):
        if tool_name == "read_file":
            raise ValueError("disk unreadable\nTraceback ...")
        return args, {"success": True}

    feature._execute_subagent_tool = execute

    class _InlineRoute:
        """Runs its tools through ``tool_executor``, as Codex does."""

        async def generate(self, **kwargs):
            await kwargs["tool_executor"]("list_files", {})
            first = LLMResponse(content="Let me check the file.", tool_calls=[])
            first.executed_tool_calls = [{"name": "list_files", "result": {"success": True}}]
            return first

        async def generate_with_messages(self, **kwargs):
            executor = kwargs["tool_executor"]
            try:
                await executor("read_file", {})
            except ValueError:
                pass  # The Codex handler returns it to the model as a failure.
            assert agent.cancel_current_request(request_id=invocation_id)
            await executor("list_files", {})
            stalled.set()
            await await_or_cancelled(release.wait(), kwargs.get("cancel_token"))
            return LLMResponse(content="released after the test ended")

    agent.llm_service = _InlineRoute()
    run = asyncio.create_task(drive_native(
        agent, _dispatch_in_tool_batch(agent, feature, results), invocation_id=invocation_id,
    ))
    try:
        await _until_or_ended(run, stalled.is_set)
    finally:
        await _ends_after_stop(run, release.set)

    _assert_stopped(
        results["envelope"],
        "The 3 tool call(s) it made, each with what it returned: "
        "list_files: returned success; "
        "read_file: returned a failure (disk unreadable); "
        "list_files: returned a failure (stopped: the turn was stopped, so this call was not run). "
        "Its last message, which may be unfinished: Let me check the file.",
    )


class _StalledCodexApp:
    """A Codex app-server whose turn runs one inline tool call, then goes silent.

    The call runs as the real reader dispatches it: through the turn's
    callback scope, from a task with a fresh context. Events are read by the
    real ``iter_turn_events``, which polls the request's cancel token while
    no event arrives.
    """

    iter_turn_events = CodexAppServerClient.iter_turn_events

    def __init__(self, tool_name: str):
        self._tool_name = tool_name
        self.registered = {}
        self.inline_reply = None
        self.sink = asyncio.Queue()

    def complete_turn(self):
        """End the silent turn, so a test that fails still cleans up."""
        self.sink.put_nowait({"method": "turn/completed", "params": {}})

    async def ensure_started(self):
        pass

    async def request(self, method, params=None, *, timeout=120):
        if method == "model/list":
            return {"data": [{"model": "gpt-5.5"}], "nextCursor": None}
        if method == "config/read":
            return {"config": {}, "origins": {}, "layers": []}
        if method == "thread/start":
            return {
                "thread": {"id": "thr-4842"}, "approvalPolicy": "never",
                "sandbox": {"type": "readOnly", "networkAccess": False},
            }
        if method == "turn/start":
            handler = self.registered[("item/tool/call", "thr-4842")]
            params = {
                "threadId": "thr-4842", "callId": "call-4842",
                "tool": self._tool_name, "arguments": {},
            }
            callback = handler._codex_native_callback_scope.start(
                lambda: handler(params), name="codex-inline-tool-callback",
                context=contextvars.Context(),
            )
            try:
                self.inline_reply = await callback
            except Exception as error:  # noqa: BLE001 - mirrors the reader's own catch
                # The real reader answers with a protocol error and returns;
                # the turn's owner keeps the error as evidence.
                self.inline_reply = {"protocol_error": repr(error)}
            return {"turn": {"id": "turn-4842"}}
        return {}

    def register_server_request_handler(self, method, handler, *, thread_id=None):
        key = (method, thread_id)
        self.registered[key] = handler
        return lambda: self.registered.pop(key, None)

    def open_turn_sink(self, key):
        return self.sink

    def close_turn_sink(self, key):
        pass


async def _stop_a_codex_subagent(agent, feature, invocation_id, results, expected=InvocationCancelledError):
    """Dispatch ``feature`` on the real Codex adapter, and Stop the turn once
    its request has run its inline call and gone silent. Returns the app and
    what the turn raised."""
    adapter = CodexAdapter()
    app = _StalledCodexApp("list_files")
    adapter._client = app
    tokens = []

    class _CodexRoute:
        async def generate(self, **kwargs):
            tokens.append(kwargs.get("cancel_token"))
            return await adapter.get_response(
                client="x", model="auto",
                messages=[{"role": "user", "content": kwargs["user_prompt"]}],
                tools=kwargs["tools"], tool_executor=kwargs["tool_executor"],
                cancel_token=kwargs.get("cancel_token"),
            )

    agent.llm_service = _CodexRoute()
    run = asyncio.create_task(drive_native(
        agent, _dispatch_in_tool_batch(agent, feature, results), invocation_id=invocation_id,
    ))
    try:
        await _until_or_ended(run, lambda: app.inline_reply is not None)
        assert agent.cancel_current_request(request_id=invocation_id)
    finally:
        raised = await _ends_after_stop(run, app.complete_turn, expected)
    assert tokens[0] is not None, "the request carried no cancel token"
    return app, raised


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stopped_codex_request_lists_the_calls_it_ran_inline(subagent):
    """On Codex the subagent's tools run inside its model request. When Stop
    cancels that request, no response reports the calls it already ran; the
    inline executor that answered them kept them, and the Stopped result
    lists them."""
    agent, feature = subagent
    results = {}

    app, _ = await _stop_a_codex_subagent(agent, feature, "turn-4842-codex-inline", results)

    assert app.inline_reply["success"] is True, app.inline_reply
    assert feature._tools[0].ran == 1
    _assert_stopped(
        results["envelope"],
        "The 1 tool call(s) it made, each with what it returned: list_files: returned success.",
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_an_unknown_outcome_in_a_stopped_codex_request_is_not_reported_as_a_result(subagent):
    """Review of #4842: the Codex adapter folds an inline call's unknown
    outcome into the cancellation it raises when Stop cancels its turn. That
    cancellation carries reconciliation debt and must propagate; a Stopped
    result would report the call as an ordinary failure and drop the debt."""
    agent, feature = subagent
    results = {}

    async def may_have_committed(**_kwargs):
        raise ResourceOutcomeUnknown("the listing may have been written")

    feature._tools[0].execute = may_have_committed

    app, raised = await _stop_a_codex_subagent(
        agent, feature, "turn-4842-codex-unknown", results, expected=BaseException,
    )

    assert "ResourceOutcomeUnknown" in app.inline_reply.get("protocol_error", ""), app.inline_reply
    assert "envelope" not in results, results
    assert requires_tool_effect_reconciliation(raised), repr(raised)
