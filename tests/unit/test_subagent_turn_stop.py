"""Stop reaches a feature subagent that runs inside the turn's tool batch (#4821).

A model tool batch is joined to completion before Stop unwinds the turn
(``_execute_tool_batch_at_stop_boundary``): its task is never cancelled. A
feature subagent's whole loop is ONE call in that batch. On 2026-12-29 such a
loop sat in an approval wait when Vigil was stopped; the wait ran its 300 s,
the loop asked again, and the turn held its conversation lock for over two
hours while Stop returned 503.

These tests drive a real Agent turn through that boundary and Stop it with
the agent's own ``cancel_current_request``. The turn must end promptly with
the approval withdrawn, and the subagent must make no call after the Stop.
"""

from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio
from kestrel_sdk.tools import ToolResult

from kestrel_sovereign._async_ownership import raise_owned_outcome
from kestrel_sovereign.agent.invocation import InvocationCancelledError
from kestrel_sovereign.agent.orchestrator_engine import is_failure_envelope
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ProcessRuntimeExecutionFence,
    bind_execution_cleanup,
    bind_execution_custody,
)
from kestrel_sovereign.features.base import stopped_before_dispatch
from kestrel_sovereign.features.security.approval_queue import (
    ApprovalQueue,
    ApprovalStatus,
)
from tests.features.security.test_approval_turn_stop_and_unanswered import (
    _Store,
    _until,
)
from tests.unit.test_subagent_runtime_toolset import _Call, _Resp, _StubFeature, _tool
from tests.utils.native_tool_effects import drive_native


@pytest_asyncio.fixture
async def subagent(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:4821-subagent-stop")
    feature = _StubFeature([_tool("gated"), _tool("after")], agent=agent)
    agent.features[feature.name] = feature
    return agent, feature


#: The schemas a real subagent offers its model. A repair is attempted only
#: when the subagent has tools, so tests of the repair path must offer some.
_SCHEMAS = [
    {"type": "function", "function": {
        "name": name, "description": name, "parameters": {"type": "object", "properties": {}},
    }}
    for name in ("gated", "after")
]


def _run_in_tool_batch(agent, feature, *, first_calls, results):
    """A turn whose one tool call is ``feature``'s subagent loop."""

    async def loop():
        results["text"] = await feature._handle_feature_tool_calls(
            _Resp(tool_calls=first_calls),
            tools=_SCHEMAS, system_prompt="sp", max_iterations=50,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            loop, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    return turn


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_stop_ends_a_subagent_waiting_on_an_approval_inside_a_tool_batch(subagent):
    agent, feature = subagent
    store = _Store()
    queue = ApprovalQueue(permission_store=store, agent=agent)
    executed, sends, results = [], [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        executed.append(tool_name)
        if tool_name == "gated":
            approved, scope = await queue.request_approval(
                feature_name="computer_use", tool_name="fs-list",
                tool_args={"path": "/srv/data"}, timeout=300.0,
            )
            return {"success": approved, "error": f"approval:{scope}"}
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(tool_calls=[_Call("gated", id="asked-again")])

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    invocation_id = "turn-4821-subagent-stop"
    run = asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(
            agent, feature, results=results,
            first_calls=[_Call("gated", id="c1"), _Call("after", id="c2")],
        ),
        invocation_id=invocation_id,
    ))
    try:
        await _until(lambda: queue.pending_requests, timeout=10)
        (request,) = queue.pending_requests

        assert agent.cancel_current_request(request_id=invocation_id)
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert request.status is ApprovalStatus.STOPPED
    assert queue.pending_requests == []
    assert [row["decision"] for row in store.rows] == ["stopped"]
    assert executed == ["gated"], "a call ran after the Stop"
    assert sends == [], "the subagent asked its model again after the Stop"
    # Review round 3, P1: the withdrawn call is reported with what it
    # returned, never counted as completed.
    assert results["text"].startswith("Stopped: the turn was stopped before")
    assert results["text"].endswith(
        "The 1 tool call(s) it made, each with what it returned: "
        "gated: returned a failure (approval:stopped)."
    )
    assert "completed" not in results["text"]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_between_calls_ends_the_subagent_before_its_next_model_request(subagent):
    """No approval involved: Stop lands while an ordinary call runs.

    The batch still finishes that call -- its effect must reach history --
    and the loop then stops instead of asking its model for the next step.
    """
    agent, feature = subagent
    executed, sends, results = [], [], {}
    running, finish = asyncio.Event(), asyncio.Event()

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        executed.append(tool_name)
        running.set()
        await finish.wait()
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(tool_calls=[_Call("after", id="next")])

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    invocation_id = "turn-4821-between-calls"
    run = asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    ))
    try:
        async with asyncio.timeout(10):
            await running.wait()
        assert agent.cancel_current_request(request_id=invocation_id)
        await asyncio.sleep(0.2)
        assert not run.done(), "Stop must not abandon a call that is running"
        finish.set()
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        finish.set()
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert executed == ["gated"]
    assert sends == []
    assert results["text"].startswith("Stopped:")


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_during_a_model_request_sends_no_repair_request(subagent):
    """Stop lands while the subagent's model request is in flight, and the
    model answers with narration and no tool call. The premature-yield repair
    would ask the model again; after a Stop it must not."""
    agent, feature = subagent
    invocation_id = "turn-4821-during-send"
    sends, results = [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        assert agent.cancel_current_request(request_id=invocation_id)
        return _Resp(content="Let me check the next file.")

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    run = asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    ))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert sends == [1], "the subagent asked its model again after the Stop"
    assert results["text"].startswith("Stopped:")


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_before_the_first_response_is_handled_sends_no_repair_request(subagent):
    """Stop lands during the subagent's first model request, which answers
    with narration and no tool call. The repair of that first answer must
    not ask the model again either."""
    agent, feature = subagent
    invocation_id = "turn-4821-first-response"
    sends, results = [], {}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(content="Let me check the next file.")

    agent.llm_service.generate_with_messages = send

    async def loop():
        assert agent.cancel_current_request(request_id=invocation_id)
        results["text"] = await feature._handle_feature_tool_calls(
            _Resp(content="Let me check the file."),
            tools=_SCHEMAS, system_prompt="sp", max_iterations=50,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            loop, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    run = asyncio.create_task(drive_native(agent, turn, invocation_id=invocation_id))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert sends == [], "the subagent asked its model again after the Stop"
    assert results["text"].startswith("Stopped:")
    assert results["text"].endswith(
        "It had made no tool call. Its last message, which may be unfinished: "
        "Let me check the file."
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_finished_answer_stands_when_stop_lands_during_its_request(subagent):
    """Review round 2, P1: Stop guards only a NEW model request. An answer
    that needs no repair is the subagent's result, not "Stopped"."""
    agent, feature = subagent
    invocation_id = "turn-4821-finished-answer"
    sends, results = [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        assert agent.cancel_current_request(request_id=invocation_id)
        return _Resp(content="Listed three files: a, b and c.")

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    run = asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    ))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert sends == [1]
    assert results["text"] == "Listed three files: a, b and c."


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stopped_subagent_counts_the_calls_its_provider_ran_inline(subagent):
    """Review round 2, P1: on the Codex route tools run inside the model
    call and come back as ``executed_tool_calls``. The Stopped result must
    list them with what each returned, or a resumed turn is told nothing
    ran. Only the first line of a reason is quoted."""
    agent, feature = subagent
    invocation_id = "turn-4821-inline-count"
    sends, results = [], {}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(content="Let me check the next file.")

    agent.llm_service.generate_with_messages = send
    first = _Resp(content="Let me check the next file.")
    first.executed_tool_calls = [
        {"name": "gated", "result": {"success": True}},
        {"name": "after", "result": {"success": False, "error": "approval:stopped\nsecond line"}},
    ]

    async def loop():
        assert agent.cancel_current_request(request_id=invocation_id)
        results["text"] = await feature._handle_feature_tool_calls(
            first, tools=_SCHEMAS, system_prompt="sp", max_iterations=50,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            loop, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    run = asyncio.create_task(drive_native(agent, turn, invocation_id=invocation_id))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert sends == []
    assert results["text"].startswith("Stopped:")
    assert results["text"].endswith(
        "The 2 tool call(s) it made, each with what it returned: "
        "gated: returned success; after: returned a failure (approval:stopped). "
        "Its last message, which may be unfinished: Let me check the next file."
    )


async def _stopped_after_repair(agent, feature, invocation_id, first, *, first_calls=None):
    """Run the loop; the repair request stops the turn and returns a call the
    loop then refuses to run, plus one call its provider ran inline."""
    sends, results = [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        return {"success": True}

    async def send(**kwargs):
        sends.append(1)
        if first_calls is not None and len(sends) == 1:
            return _Resp(content="Let me check the next file.")
        assert agent.cancel_current_request(request_id=invocation_id)
        repaired = _Resp(tool_calls=[_Call("after", id="after-repair")])
        repaired.executed_tool_calls = [{"name": "inline_write", "result": {"success": True}}]
        return repaired

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    async def loop():
        results["text"] = await feature._handle_feature_tool_calls(
            first, tools=_SCHEMAS, system_prompt="sp", max_iterations=50,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            loop, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    run = asyncio.create_task(drive_native(agent, turn, invocation_id=invocation_id))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
    return sends, results["text"]


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_calls_a_repair_of_the_first_response_ran_inline_are_counted(subagent):
    agent, feature = subagent
    sends, text = await _stopped_after_repair(
        agent, feature, "turn-4821-first-repair", _Resp(content="Let me check the file."),
    )
    assert sends == [1]
    assert text.endswith(
        "The 1 tool call(s) it made, each with what it returned: "
        "inline_write: returned success."
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_calls_a_later_repair_ran_inline_are_counted(subagent):
    agent, feature = subagent
    sends, text = await _stopped_after_repair(
        agent, feature, "turn-4821-later-repair",
        _Resp(tool_calls=[_Call("gated", id="c1")]), first_calls=[],
    )
    assert sends == [1, 1]
    assert text.endswith(
        "The 2 tool call(s) it made, each with what it returned: "
        "gated: returned success; inline_write: returned success."
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_calls_a_continuation_ran_inline_are_counted(subagent):
    """The continuation runs one call inline and returns another; Stop lands
    during it. The Stopped result counts the loop's call and the inline one."""
    agent, feature = subagent
    invocation_id = "turn-4821-continuation-inline"
    executed, sends, results = [], [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        executed.append(tool_name)
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        assert agent.cancel_current_request(request_id=invocation_id)
        nxt = _Resp(tool_calls=[_Call("after", id="next")])
        nxt.executed_tool_calls = [{"name": "inline_write", "result": {"success": True}}]
        return nxt

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    run = asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    ))
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)

    assert executed == ["gated"], "a call ran after the Stop"
    assert sends == [1]
    assert results["text"].endswith(
        "The 2 tool call(s) it made, each with what it returned: "
        "gated: returned success; inline_write: returned success."
    )


@pytest.mark.parametrize(
    ("result", "line"),
    [
        ({"success": True, "output": "x"}, "fs_write: returned success"),
        ({"success": False, "error": "approval:stopped"}, "fs_write: returned a failure (approval:stopped)"),
        ({"success": False}, "fs_write: returned a failure (no reason given)"),
        ({"success": False, "error": "  disk full\nTraceback ..."}, "fs_write: returned a failure (disk full)"),
        ({"success": False, "error": "e" * 400}, f"fs_write: returned a failure ({'e' * 160})"),
        ({"output": "no success flag"}, "fs_write: returned success"),
        ("plain text", "fs_write: returned success"),
        (None, "fs_write: returned no result"),
        ({"status": "error"}, "fs_write: returned a failure (no reason given)"),
        # Review round 5, P2: the tool wrapper's PARTIAL envelope says
        # success beside its error; the dispatch record calls it an error.
        (
            {"status": "partial", "confirmation": "ran", "error": "exit code 1", "success": True},
            "fs_write: returned a partial result (exit code 1)",
        ),
        (ToolResult.partial("ran", "killed at its timeout"), "fs_write: returned a partial result (killed at its timeout)"),
        (ToolResult.failed("no such file"), "fs_write: returned a failure (no such file)"),
        (ToolResult.ok("written"), "fs_write: returned success"),
        ({"success": False, "error": "Permission denied: fs_write"}, "fs_write: returned a failure (Permission denied: fs_write)"),
    ],
)
def test_a_stopped_result_gives_each_call_what_it_returned_and_no_verdict(result, line):
    """Review round 3, P1: a failure may have acted first, and a refusal can
    come after the tool's body began, so a call is described only by what it
    returned."""
    from kestrel_sovereign.features.base import _call_outcome

    assert _call_outcome("fs_write", result) == line


def test_an_inline_call_without_a_record_is_still_listed():
    from kestrel_sovereign.features.base import _inline_call_outcomes

    response = _Resp(content="")
    response.executed_tool_calls = [
        {"name": "fs_list", "result": {"success": True}},
        {"result": {"success": True}},
        "not a record",
    ]
    assert _inline_call_outcomes(response) == [
        "fs_list: returned success",
        "an inline call: returned success",
        "an inline call: returned no result",
    ]
    assert _inline_call_outcomes(_Resp(content="")) == []


def _stopped_turn(agent, invocation_id, operation):
    """A turn whose tool batch is ``operation``, which Stop is expected to end."""

    async def turn():
        outcome = await agent._execute_tool_operation_at_stop_boundary(
            operation, name="orchestrator-tool-batch",
        )
        return raise_owned_outcome(outcome, operation="test tool batch")

    return drive_native(agent, turn, invocation_id=invocation_id)


async def _expect_stopped(run):
    try:
        async with asyncio.timeout(5):
            with pytest.raises(InvocationCancelledError):
                await run
    finally:
        if not run.done():
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_dispatch_that_starts_after_stop_sends_nothing(subagent):
    """Review round 4, P2: the batch runs its remaining calls after a Stop, so
    a feature dispatch can begin after its turn was stopped. Its first model
    request must not go out."""
    agent, feature = subagent
    invocation_id = "turn-4821-late-dispatch"
    sends, results = [], {}

    async def send(*_args, **_kwargs):
        sends.append(1)
        return _Resp(tool_calls=[_Call("gated", id="c1")])

    agent.llm_service.generate = send
    agent.llm_service.generate_with_messages = send

    async def dispatch():
        assert agent.cancel_current_request(request_id=invocation_id)
        results["envelope"] = await feature.execute_as_subagent(task="list the files")

    await _expect_stopped(asyncio.create_task(_stopped_turn(agent, invocation_id, dispatch)))

    assert sends == [], "a dispatch started after the Stop asked its model"
    # Review round 7, P2: nothing ran, so the dispatch is a failure; its
    # tools are mounted only after a success.
    assert is_failure_envelope(results["envelope"])
    assert results["envelope"]["success"] is False
    assert results["envelope"]["error"].startswith("Stopped:")
    assert results["envelope"]["error"].endswith("It had made no tool call.")


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stopped_dispatch_on_a_turn_only_closing_its_work_reports_no_stop(subagent):
    """``stopped_before_dispatch`` answers for a stopped turn with a Stopped
    failure, which the dispatch then records as its outcome, at the canonical
    loop's start and before a custom dispatcher (#4821). Producing it is work:
    on a turn whose execution custody allows only cleanup, the helper raises
    the custody refusal and reports nothing."""
    agent, feature = subagent
    invocation_id = "turn-4821-stopped-cleanup-only"
    seen = {}

    async def dispatch():
        assert agent.cancel_current_request(request_id=invocation_id)
        seen["working"] = stopped_before_dispatch(feature, agent)
        with (
            bind_execution_custody(ProcessRuntimeExecutionFence("4821-stopped-cleanup-only")),
            bind_execution_cleanup(None),
        ):
            try:
                seen["closing"] = stopped_before_dispatch(feature, agent)
            except ExecutionAuthorityError as refusal:
                seen["closing"] = refusal

    await _expect_stopped(asyncio.create_task(_stopped_turn(agent, invocation_id, dispatch)))

    assert seen["working"]["success"] is False
    assert seen["working"]["error"].startswith("Stopped:")
    assert isinstance(seen["closing"], ExecutionAuthorityError), seen["closing"]
    assert "cleanup-only" in str(seen["closing"])


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_the_inline_executor_refuses_a_call_asked_for_after_stop(subagent):
    """Review rounds 2 and 4, P2: on Codex the provider turn runs on after a
    Stop, calling tools through the inline executor. Each call it asks for
    after the Stop is refused unrun, and says so."""
    agent, feature = subagent
    invocation_id = "turn-4821-inline-after-stop"
    ran, results = [], {}

    async def execute(*, tool_name, args, return_with_effective_args=False, **_kwargs):
        ran.append(tool_name)
        return args, {"success": True}

    feature._execute_subagent_tool = execute

    async def dispatch():
        executor = feature._make_feature_inline_tool_executor(
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )
        results["before"] = await executor("gated", {"path": "/a"})
        assert agent.cancel_current_request(request_id=invocation_id)
        results["after"] = await executor("after", {"path": "/b"})

    await _expect_stopped(asyncio.create_task(_stopped_turn(agent, invocation_id, dispatch)))

    assert ran == ["gated"], "a call asked for after the Stop ran"
    assert results["before"] == ({"path": "/a"}, {"success": True})
    assert results["after"] == (
        {"path": "/b"},
        {"success": False, "error": "stopped: the turn was stopped, so this call was not run"},
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_during_the_continuation_decision_sends_no_repair(subagent, monkeypatch):
    """Review round 4, P3: with the decision check on, deciding whether to
    repair is a model request of its own. A Stop that lands while it runs
    must stop the repair request too."""
    from kestrel_sdk.llm.decisions import DecisionError

    from kestrel_sovereign import turn_completion as tc

    monkeypatch.setenv(tc.CONTINUATION_CHECK_ENV, "decision")
    monkeypatch.delenv(tc.CONTINUATION_CHECK_MODEL_ENV, raising=False)
    agent, feature = subagent
    invocation_id = "turn-4821-during-decision"
    sends, decided, results = [], [], {}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(content="Let me check the next file.")

    async def decide(*_args, **_kwargs):
        decided.append(1)
        assert agent.cancel_current_request(request_id=invocation_id)
        raise DecisionError("unavailable")

    agent.llm_service.generate_with_messages = send
    agent.llm_service.decide = decide

    async def loop():
        results["text"] = await feature._handle_feature_tool_calls(
            _Resp(content="Let me check the file."),
            tools=_SCHEMAS, system_prompt="sp", max_iterations=50,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    await _expect_stopped(asyncio.create_task(_stopped_turn(agent, invocation_id, loop)))

    assert decided == [1]
    assert sends == [], "the repair request went out after the Stop"
    assert results["text"].endswith(
        "It had made no tool call. Its last message, which may be unfinished: "
        "Let me check the file."
    )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_before_the_continuation_decision_skips_the_decision(subagent, monkeypatch):
    """With the decision check on, deciding whether to repair is itself a
    model request. A Stop that lands during the continuation request must
    stop that decision too, not only the repair after it."""
    from kestrel_sovereign import turn_completion as tc

    monkeypatch.setenv(tc.CONTINUATION_CHECK_ENV, "decision")
    monkeypatch.delenv(tc.CONTINUATION_CHECK_MODEL_ENV, raising=False)
    agent, feature = subagent
    invocation_id = "turn-4821-before-decision"
    sends, decided, results = [], [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        assert agent.cancel_current_request(request_id=invocation_id)
        return _Resp(content="Let me check the next file.")

    async def decide(*_args, **_kwargs):
        decided.append(1)
        raise AssertionError("the decision ran after the Stop")

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send
    agent.llm_service.decide = decide

    await _expect_stopped(asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    )))

    assert sends == [1]
    assert decided == [], "the continuation decision was asked after the Stop"
    assert results["text"].endswith(
        "gated: returned success. Its last message, which may be unfinished: "
        "Let me check the next file."
    )



@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_is_seen_before_the_context_budget_gate(subagent):
    """Review round 7, P3: the continuation's budget gate can refuse. After a
    Stop that refusal must not replace the result listing what ran."""
    agent, feature = subagent
    invocation_id = "turn-4821-before-gate"
    sends, results = [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        assert agent.cancel_current_request(request_id=invocation_id)
        return {"success": True}

    async def send(**_kwargs):
        sends.append(1)
        return _Resp(content="done")

    def gate(*_args, **_kwargs):
        raise AssertionError("the budget gate ran after the Stop")

    feature._execute_subagent_tool = execute
    feature._subagent_gate_send = gate
    agent.llm_service.generate_with_messages = send

    await _expect_stopped(asyncio.create_task(drive_native(
        agent,
        _run_in_tool_batch(agent, feature, results=results, first_calls=[_Call("gated", id="c1")]),
        invocation_id=invocation_id,
    )))

    assert sends == []
    assert results["text"].endswith("gated: returned success.")


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_stop_during_the_last_iteration_is_reported_as_a_stop(subagent):
    """Review round 7, P3: the last iteration's response asks for calls the
    loop never runs. After a Stop the result says what ran, not "Maximum
    tool call iterations exceeded"."""
    agent, feature = subagent
    invocation_id = "turn-4821-last-iteration"
    executed, results = [], {}

    async def execute(*, tool_name, args, tools_by_name, **_kwargs):
        executed.append(tool_name)
        return {"success": True}

    async def send(**_kwargs):
        assert agent.cancel_current_request(request_id=invocation_id)
        return _Resp(tool_calls=[_Call("after", id="next")])

    feature._execute_subagent_tool = execute
    agent.llm_service.generate_with_messages = send

    async def loop():
        results["text"] = await feature._handle_feature_tool_calls(
            _Resp(tool_calls=[_Call("gated", id="c1")]),
            tools=_SCHEMAS, system_prompt="sp", max_iterations=1,
            runtime_tools=feature._compose_subagent_runtime_tools(),
        )

    await _expect_stopped(asyncio.create_task(_stopped_turn(agent, invocation_id, loop)))

    assert executed == ["gated"]
    assert results["text"].startswith("Stopped:")
    assert results["text"].endswith("gated: returned success.")
