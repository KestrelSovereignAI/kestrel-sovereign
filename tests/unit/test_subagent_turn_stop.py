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

from kestrel_sovereign._async_ownership import raise_owned_outcome
from kestrel_sovereign.agent.invocation import InvocationCancelledError
from kestrel_sovereign.features.security.approval_queue import ApprovalQueue, ApprovalStatus
from tests.features.security.test_approval_turn_stop_and_unanswered import _Store, _until
from tests.unit.test_subagent_runtime_toolset import _Call, _Resp, _StubFeature, _tool
from tests.utils.native_tool_effects import drive_native


@pytest_asyncio.fixture
async def subagent(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:4821-subagent-stop")
    feature = _StubFeature([_tool("gated"), _tool("after")], agent=agent)
    agent.features[feature.name] = feature
    return agent, feature


def _run_in_tool_batch(agent, feature, *, first_calls, results):
    """A turn whose one tool call is ``feature``'s subagent loop."""

    async def loop():
        results["text"] = await feature._handle_feature_tool_calls(
            _Resp(tool_calls=first_calls),
            tools=[], system_prompt="sp", max_iterations=50,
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
    assert results["text"].startswith("Stopped: the turn was stopped before")
    assert "1 of its tool call(s) had completed" in results["text"]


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
            tools=[], system_prompt="sp", max_iterations=50,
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
