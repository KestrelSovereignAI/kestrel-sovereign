"""A feature's tools are mounted as direct tools only after a dispatch succeeds.

Mounted tools stay in every later request for the life of the process. On
2026-12-17 an MCPAgent dispatch failed because the provider refused requests
carrying its tool definitions. The failure path still mounted those tools, so
every later request from that agent was refused until a restart. Both
subagent dispatch paths are covered: the chat path (``_dispatch_feature_tool``)
and the named path (``_execute_named_subagent``).
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from kestrel_sdk.hooks.base import HookOutput
from kestrel_sovereign.agent.orchestrator_engine import is_failure_envelope
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.tools.execution_outcome import _UnconfirmedToolResult
from tests.utils.native_tool_effects import drive_native

_FAILED = {"success": False, "error": "LLMAllProvidersFailedError: refused"}
_SUCCEEDED = {"success": True, "result": "listed"}


class _AllowAllHooks:
    async def execute_hooks(self, event, hook_input):
        return HookOutput.allow()

    async def execute_hooks_parallel(self, event, hook_input):
        return None


class _ProbeFeature(Feature):
    @property
    def tool_description(self):
        return "Probe feature whose tools must mount only after success"

    async def initialize(self):
        pass

    @tool(name="probe_list", description="List things")
    async def probe_list(self) -> dict:
        return {"success": True}


async def _agent_with_feature(native_tool_effect_agent, did, subagent_result):
    agent = await native_tool_effect_agent(did=did)
    agent.hooks_manager = _AllowAllHooks()
    agent._get_denied_tools = AsyncMock(return_value=set())
    feature = _ProbeFeature(agent)
    feature.name = "ProbeFeature"
    feature.execute_as_subagent = AsyncMock(return_value=dict(subagent_result))
    agent.features[feature.name] = feature
    return agent, feature


async def _dispatch_chat_path(agent, feature):
    event = await agent.observability_store.log_tool_call(agent.did, feature.tool_name)
    return await drive_native(agent, lambda: agent._dispatch_feature_tool(
        tool_call=SimpleNamespace(name=feature.tool_name), feature=feature,
        args={"task": "list"}, dispatch_start=0.0, dispatch_event_id=event,
        user_message="list things", session_id="session-mount",
    ))


async def _dispatch_named_path(agent, feature):
    return await agent.execute_named_tool(
        feature.tool_name, {"task": "list"}, session_id="session-mount",
        source="test", operation_id=uuid4().hex,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch", [_dispatch_chat_path, _dispatch_named_path],
                         ids=["chat_path", "named_path"])
async def test_failed_dispatch_mounts_no_tools(native_tool_effect_agent, dispatch):
    agent, feature = await _agent_with_feature(
        native_tool_effect_agent, f"did:test:mount-fail-{dispatch.__name__}", _FAILED)

    await dispatch(agent, feature)

    feature.execute_as_subagent.assert_awaited_once()
    assert "probe_list" not in agent._direct_tools
    assert feature.tool_name not in agent._explored_features


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch", [_dispatch_chat_path, _dispatch_named_path],
                         ids=["chat_path", "named_path"])
async def test_successful_dispatch_mounts_tools(native_tool_effect_agent, dispatch):
    agent, feature = await _agent_with_feature(
        native_tool_effect_agent, f"did:test:mount-ok-{dispatch.__name__}", _SUCCEEDED)

    await dispatch(agent, feature)

    assert "probe_list" in agent._direct_tools
    assert feature.tool_name in agent._explored_features


@pytest.mark.asyncio
async def test_failure_then_success_mounts_on_the_success(native_tool_effect_agent):
    """A failure leaves the feature unexplored, so a later success still mounts it."""
    agent, feature = await _agent_with_feature(
        native_tool_effect_agent, "did:test:mount-retry", _FAILED)

    await _dispatch_chat_path(agent, feature)
    assert "probe_list" not in agent._direct_tools

    feature.execute_as_subagent = AsyncMock(return_value=dict(_SUCCEEDED))
    await _dispatch_chat_path(agent, feature)
    assert "probe_list" in agent._direct_tools


def test_register_after_dispatch_skips_every_failure_shape():
    host = SimpleNamespace(_register_explored_feature_tools=MagicMock())
    from kestrel_sovereign.agent.orchestrator_engine import OrchestratorEngineMixin

    register = OrchestratorEngineMixin._register_explored_feature_tools_after_dispatch
    feature = SimpleNamespace(tool_name="probe_feature")
    for failed in (
        {"success": False},
        {"success": False, "error": "boom"},
        {"status": "error", "error": "boom"},
        _UnconfirmedToolResult(),
    ):
        register(host, feature, failed)
    host._register_explored_feature_tools.assert_not_called()

    register(host, feature, {"success": True})
    host._register_explored_feature_tools.assert_called_once_with(feature)


@pytest.mark.parametrize("result, failed", [
    ({"success": False}, True),
    ({"success": False, "error": "boom"}, True),
    ({"status": "error", "error": "boom"}, True),
    (_UnconfirmedToolResult(), True),
    ({"success": True}, False),
    ({"status": "ok", "items": []}, False),
    ({"status": "error"}, False),
    ("plain text", False),
    (None, False),
])
def test_is_failure_envelope(result, failed):
    assert is_failure_envelope(result) is failed


def test_a_reply_cut_at_the_output_cap_still_mounts_the_tools():
    """Its refs name a tool the turn reads itself (#4582)."""
    host = SimpleNamespace(_register_explored_feature_tools=MagicMock())
    from kestrel_sovereign.agent.orchestrator_engine import OrchestratorEngineMixin

    register = OrchestratorEngineMixin._register_explored_feature_tools_after_dispatch
    feature = SimpleNamespace(tool_name="probe_feature")
    register(host, feature, {"success": False, "incomplete": True, "reason": "other"})
    host._register_explored_feature_tools.assert_not_called()

    register(host, feature, {"success": False, "incomplete": True, "reason": "output_cap",
                             "error": "cut", "refs": []})
    host._register_explored_feature_tools.assert_called_once_with(feature)


@pytest.mark.asyncio
async def test_an_output_cap_dispatch_mounts_on_the_chat_path(native_tool_effect_agent):
    agent, feature = await _agent_with_feature(
        native_tool_effect_agent, "did:test:mount-output-cap",
        {"success": False, "incomplete": True, "reason": "output_cap", "error": "cut"})

    await _dispatch_chat_path(agent, feature)

    assert "probe_list" in agent._direct_tools
