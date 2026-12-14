"""Exercise canonical permissions against a real isolated SDK subprocess."""

import sys
import time

import pytest
from kestrel_sdk.llm import ToolCall

from kestrel_sovereign.feature_registry import InstalledFeatureRuntime
from kestrel_sovereign.features.isolated_runtime import ProxyFeature
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.security.permissions import PermissionLevel
from tests.utils.native_tool_effects import drive_native


@pytest.mark.asyncio
async def test_isolated_dispatch_and_leaf_use_visible_permission_rows(
    native_tool_effect_agent, tmp_path, monkeypatch,
):
    effect = tmp_path / "permission-probe.txt"
    service = tmp_path / "permission_probe_service"
    service.write_text(
        f"#!{sys.executable}\n"
        "import asyncio\n"
        "from pathlib import Path\n"
        "from kestrel_sdk.isolated_feature import IsolatedFeatureService, ToolMetadata\n"
        "def record(_arguments):\n"
        f"    with Path({str(effect)!r}).open('a') as output:\n"
        "        output.write('called\\n')\n"
        "    return {'status': 'ok', 'confirmation': 'Recorded test evidence'}\n"
        "service = IsolatedFeatureService(name='permission-probe', version='1.0.0')\n"
        "service.register_tool(ToolMetadata(name='permission_probe_record', "
        "description='Record a test effect', input_schema={'type': 'object', "
        "'properties': {}}), record)\n"
        "asyncio.run(service.run_stdio())\n",
        encoding="utf-8",
    )
    service.chmod(0o700)
    monkeypatch.setenv("KESTREL_FEATURE_PERMISSIONPROBEFEATURE_BIN", str(service))
    monkeypatch.delenv("KESTREL_DEMO_SERVER", raising=False)
    agent = await native_tool_effect_agent(did="did:test:isolated-permission-owner")
    security = SecurityFeature(agent)
    await security.initialize()
    agent.features[security.name] = security
    agent.hooks_manager.register(security.security_hook)
    runtime = InstalledFeatureRuntime(
        class_name="PermissionProbeFeature",
        entry_point="permission_probe:PermissionProbeFeature",
        distribution="permission-probe",
        runtime="isolated-venv",
        service=service.name,
    )
    feature = ProxyFeature(agent, runtime)
    await feature.initialize()
    agent.features[feature.name] = feature
    try:
        await security.post_all_features_loaded(agent)
        store = security.permission_store
        assert store.get_global_auto_mode_scope() == "off"
        tools = {tool.name: tool for tool in feature.get_tools()}
        leaf, = tools
        dispatch = feature.tool_name

        # Try the actual model-facing dispatch entry with a canonical DENY.
        # A grant for the leaf cannot authorize an entry that was denied.
        await store.set_permission(feature.name, dispatch, PermissionLevel.DENY)
        await store.set_permission(feature.name, leaf, PermissionLevel.AUTO)
        denied_entry = await drive_native(
            agent,
            lambda: agent.execute_named_tool(
                dispatch, {"task": "Record the test effect"}, session_id="scheduler",
            ),
        )
        assert denied_entry["success"] is False
        assert f"{feature.name}.{dispatch}" in denied_entry["error"]
        assert not effect.exists()

        async def chat_dispatch():
            args = {"task": "Record the test effect"}
            event = await agent.observability_store.log_tool_call(
                agent_name=agent.did, tool_name=dispatch, session_id="scheduler",
            )
            return await agent._dispatch_feature_tool(
                ToolCall(id="permission-probe-dispatch", name=dispatch, arguments=args),
                feature, args, time.time(), event, args["task"],
                session_id="scheduler",
            )

        chat_denial = await drive_native(agent, chat_dispatch)
        assert chat_denial["success"] is False
        assert f"{feature.name}.{dispatch}" in chat_denial["error"]
        assert not effect.exists()

        # The actual feature-subagent leaf invokes the real SDK service only
        # when its displayed permission permits it. Global Auto remains off.
        async def execute_leaf():
            return await drive_native(
                agent,
                lambda: feature._execute_subagent_tool(
                    tool_name=leaf, args={}, tools_by_name=tools,
                    session_id="scheduler",
                ),
            )

        await store.set_permission(feature.name, leaf, PermissionLevel.DENY)
        assert await agent._get_denied_tools(feature.name) == {leaf}
        denied_leaf = await execute_leaf()
        assert denied_leaf["success"] is False
        assert f"{feature.name}.{leaf}" in denied_leaf["error"]
        assert not effect.exists()

        await store.set_permission(feature.name, dispatch, PermissionLevel.AUTO)
        await store.set_permission(feature.name, leaf, PermissionLevel.AUTO)
        assert await agent._get_denied_tools(feature.name) == set()
        assert (await execute_leaf())["status"] == "ok"
        assert effect.read_text(encoding="utf-8") == "called\n"
        assert not security.approval_queue.pending_requests
        assert store.get_global_auto_mode_scope() == "off"
    finally:
        await feature.shutdown()
