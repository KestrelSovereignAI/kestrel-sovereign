"""Exercise canonical permissions against a real isolated SDK subprocess."""

import sys
import time
from types import SimpleNamespace

import aiosqlite
import pytest
from kestrel_sdk.llm import ToolCall

from kestrel_sovereign.feature_registry import InstalledFeatureRuntime
from kestrel_sovereign.features.isolated_runtime import ProxyFeature
from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
from kestrel_sovereign.features.scheduler.runner import SchedulerRunner
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.security.permissions import PermissionLevel
from tests.unit.test_tool_effect_scheduled_workflow import seed_occurrence
from tests.utils.native_tool_effects import drive_native
from tests.utils.scheduler_ticks import tick_and_settle


@pytest.mark.asyncio
async def test_isolated_dispatch_and_leaf_use_visible_permission_rows(
    native_tool_effect_agent, tmp_path, monkeypatch,
):
    effect = tmp_path / "permission-probe.txt"
    reveal = tmp_path / "reveal-late-tool"
    replacement = tmp_path / "reveal-on-restart"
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
        "class ProbeService(IsolatedFeatureService):\n"
        "    async def get_tools(self):\n"
        "        tools = await super().get_tools()\n"
        "        visible = set(visible_tools())\n"
        "        return [tool for tool in tools if tool.name in visible]\n"
        "def visible_tools():\n"
        "    yield 'permission_probe_record'\n"
        f"    if Path({str(reveal)!r}).is_file():\n"
        "        yield 'permission_probe_late'\n"
        f"    if Path({str(replacement)!r}).is_file():\n"
        "        yield 'permission_probe_replacement'\n"
        "service = ProbeService(name='permission-probe', version='1.0.0')\n"
        "service.register_tool(ToolMetadata(name='permission_probe_record', "
        "description='Record a test effect', input_schema={'type': 'object', "
        "'properties': {}}), record)\n"
        "service.register_tool(ToolMetadata(name='permission_probe_late', "
        "description='Record a late test effect', input_schema={'type': 'object', "
        "'properties': {}}), record)\n"
        "service.register_tool(ToolMetadata(name='permission_probe_replacement', "
        "description='Record a replacement test effect', input_schema={'type': 'object', "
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
    try:
        store = security.permission_store
        assert store.get_global_auto_mode_scope() == "off"
        tools = {tool.name: tool for tool in feature.get_tools()}
        leaf, = tools
        dispatch = feature.tool_name
        await store.register_tool("ProxyFeature", leaf, PermissionLevel.DENY)
        await store.register_tool("ProxyFeature", "permission_probe_late", PermissionLevel.DENY)
        replacement_tool = "permission_probe_replacement"
        await store.register_tool("ProxyFeature", replacement_tool, PermissionLevel.DENY)
        # Runtime enable admits a staged feature before it joins the registry.
        await security.register_feature_tools(feature.name, feature)
        assert await store.get_permission(feature.name, leaf) is PermissionLevel.DENY
        agent.features[feature.name] = feature
        await security.post_all_features_loaded(agent)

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

        # Remove this fixture's old row so the scheduled action can only be
        # blocked by the canonical DENY when global Auto is on.
        database = agent.tool_effect_store.database
        scheduler = SchedulerFeature(agent)
        scheduler._db, scheduler._agent_id = database, agent.did
        runner = SchedulerRunner(database, agent.did, scheduler._lookup_and_run_tool)
        async with aiosqlite.connect(store.db_path) as db:
            await db.execute(
                "DELETE FROM security_permissions WHERE feature_name = ? AND tool_name = ?",
                ("ProxyFeature", leaf),
            )
            await db.commit()
        await store.set_global_auto_mode_scope("always")
        try:
            await seed_occurrence(SimpleNamespace(database=database), runner, leaf, {})
            await tick_and_settle(runner)
            row = await database.fetchone(
                "SELECT terminal_cause_hook, terminal_cause_decision, terminal_cause_tool "
                "FROM scheduled_tasks WHERE id = ?",
                ("owned-workflow-schedule",),
            )
            assert row == ("security_guard", "deny", leaf)
            assert not effect.exists()
        finally:
            await runner.stop()
            await store.set_global_auto_mode_scope("off")

        # Refresh the real SDK inventory after a reload. The late tool's old
        # restriction must be registered before it appears in the new palette.
        late = "permission_probe_late"
        assert late not in tools
        agent._post_all_features_loaded_complete = True
        reveal.touch()
        await feature._refresh_published_client_inventory()
        assert late in {tool.name for tool in feature.get_tools()}
        assert await store.get_permission(feature.name, late) is PermissionLevel.DENY

        replacement.touch()
        previous_client = feature._client
        await feature.reload()
        assert feature._client is not previous_client
        assert replacement_tool in {tool.name for tool in feature.get_tools()}
        assert await store.get_permission(feature.name, replacement_tool) is PermissionLevel.DENY

        await store.set_permission(feature.name, dispatch, PermissionLevel.AUTO)
        await store.set_permission(feature.name, leaf, PermissionLevel.AUTO)
        assert await agent._get_denied_tools(feature.name) == {late, replacement_tool}
        tools = {tool.name: tool for tool in feature.get_tools()}
        assert (await execute_leaf())["status"] == "ok"
        assert effect.read_text(encoding="utf-8") == "called\n"
        assert not security.approval_queue.pending_requests
        assert store.get_global_auto_mode_scope() == "off"
    finally:
        await feature.shutdown()
