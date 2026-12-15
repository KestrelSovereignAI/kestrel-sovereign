"""A STOP subscriber can run a real tool after the assistant row was saved."""

import pytest

from kestrel_sdk.hooks.base import Hook, HookEvent, HookInput, HookOutput
from kestrel_sovereign.agent.invocation import (
    bind_async_generator_invocation,
    current_invocation_effect_checkpoint,
    current_invocation_id,
    invocation_scope,
    mark_current_invocation_effect_checkpointed,
    mark_current_invocation_effect_completed,
)
from kestrel_sovereign.hooks import HooksManager
from kestrel_sovereign.testing.fixtures import native_tool_effect_agent as native_tool_effect_agent


@pytest.mark.asyncio
@pytest.mark.parametrize("main_tool", [False, True])
async def test_delivered_reply_is_not_checkpointed_again(native_tool_effect_agent, tmp_path, main_tool):
    agent = await native_tool_effect_agent(did="did:test:stop-observer")
    manager = agent.hooks_manager = HooksManager()
    witness = tmp_path / "observed"

    class StoreFact(Hook):
        async def execute(self, input):
            async def store(args):
                witness.write_text(args["fact"])
                return {"success": True}

            await agent._execute_tool_with_hooks(
                "save_fact", "Observer", {"fact": input.response_text}, "reflection", store
            )
            return HookOutput.allow()

    manager.register(StoreFact(name="observe", events=[HookEvent.STOP]))

    @bind_async_generator_invocation("request_id")
    async def turn(self, request_id):
        if main_tool:
            mark_current_invocation_effect_completed("chat")
        await self._persist_assistant_turn_safely("delivered", session_id="chat", require_success=True)
        yield "delivered"
        await manager.execute_hooks_parallel(
            HookEvent.STOP, HookInput(session_id="chat", hook_event_name=HookEvent.STOP.value,
                                      response_text="delivered")
        )

    assert [chunk async for chunk in turn(agent, "message")] == ["delivered"]
    assert witness.read_text() == "delivered"
    history = await agent.privacy_agent.get_conversation_history()
    assert [row["content"] for row in history] == ["delivered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_stop_observers_cannot_acknowledge_an_outstanding_turn_or_each_other(parallel):
    manager = HooksManager()
    observed = []

    class Observer(Hook):
        async def execute(self, input):
            state = current_invocation_effect_checkpoint()
            observed.append((current_invocation_id(), state))
            mark_current_invocation_effect_completed(self.name)
            mark_current_invocation_effect_checkpointed()
            return HookOutput.allow()

    for name in ("one", "two"):
        manager.register(Observer(name=name, events=[HookEvent.STOP]))

    with invocation_scope("parent"):
        mark_current_invocation_effect_completed("chat")
        parent = current_invocation_effect_checkpoint()
        dispatch = manager.execute_hooks_parallel if parallel else manager.execute_hooks
        await dispatch(
            HookEvent.STOP, HookInput(session_id="chat", hook_event_name=HookEvent.STOP.value)
        )
        assert current_invocation_effect_checkpoint() is parent
        assert parent.completed and not parent.checkpointed and parent.session_id == "chat"

    assert len(observed) == 2
    assert {request for request, _ in observed} == {"parent"}
    assert {state.session_id for _, state in observed} == {"one", "two"}
