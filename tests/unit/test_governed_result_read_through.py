"""A governed continuation must reach the actual tool message in either loop."""
import hashlib
import json

import pytest

from kestrel_sovereign.features.security.permissions import PermissionLevel
from kestrel_sovereign.kestrel_agent import MAX_TOOL_RESULT_CHARS
from kestrel_sovereign.llm.adapter import ToolCall
from tests.shared.booted_agent import booted_agent
from tests.utils.native_tool_effects import drive_native


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_todo_read_through(tmp_path, streaming, monkeypatch):
    monkeypatch.setenv("KESTREL_TEST_AUTO_APPROVE", "1")
    async with booted_agent(
        tmp_path / "agent", name="ReadThrough", provenance="test:governed_read_through",
        features={"TodoFeature"},
    ) as agent:
        todo = next(f for f in agent.features.values() if type(f).__name__ == "TodoFeature")
        agent._register_explored_feature_tools(todo)
        marker = "DECISION-WITHDRAWN"
        body = "x" * 9500 + marker + '🌍"\\\n' * 540 + "y" * 6000
        item = await todo.todo_add(title="Before", description=body, scope="global")
        assert item.data
        schema = next(
            t["function"] for t in agent._build_all_tools()
            if t["function"]["name"] == "todo_list"
        )
        properties = schema["parameters"]["properties"]
        assert "next_offset" in properties["offset"]["description"]
        assert "first page" in properties["content_sha256"]["description"]

        async def exercise():
            async with agent._turn_lifecycle():
                msgs = []

                async def read(**continuation):
                    call = ToolCall(
                        id=f"item-{len(msgs)}", name="todo_list",
                        arguments={"scope": "global", **continuation},
                    )
                    await agent._dispatch_tool_call(
                        call, agent._visible_features_by_tool_name(), agent._known_tool_names(),
                        msgs, len(msgs), "Read the whole todo", session_id="item",
                        streaming=streaming,
                    )
                    assert msgs[-1]["tool_call_id"] == call.id
                    visible = msgs[-1]["content"]
                    assert 0 < len(visible) <= MAX_TOOL_RESULT_CHARS
                    return json.loads(visible)

                # A write can return a large receipt. It must never be
                # offered for replay or silently disappear on this path.
                await agent._dispatch_tool_call(
                    ToolCall(id="write", name="todo_add", arguments={
                        "title": "A receipt", "description": "a" * 4300 + marker + "b" * 4300,
                        "scope": "agent",
                    }),
                    agent._visible_features_by_tool_name(), agent._known_tool_names(),
                    msgs, 0, "Save once", session_id="item", streaming=streaming,
                )
                receipt = msgs[-1]["content"]
                assert "No continuation" in receipt and "chars omitted" in receipt
                assert "todo_add" in receipt and "success" in receipt
                assert marker not in receipt
                first = await read()
                page = first["data"]
                assert "todo_list" in first["confirmation"]
                assert "content_sha256" in first["confirmation"]
                digest = page["content_sha256"]
                total = page["total_chars"]
                assert total > MAX_TOOL_RESULT_CHARS
                assert marker not in page["content"]
                text = ""
                while True:
                    assert page["content_sha256"] == digest
                    assert page["offset"] == len(text)
                    assert page["total_chars"] == total
                    assert page["returned_chars"] == len(page["content"]) > 0
                    text += page["content"]
                    if page["next_offset"] is None:
                        break
                    assert page["next_offset"] == len(text) < total
                    page = (await read(offset=len(text), content_sha256=digest))["data"]
                assert len(text) == total
                assert hashlib.sha256(text.encode()).hexdigest() == digest
                original = json.loads(text)
                assert original["tool"] == "todo_list"
                assert original["data"]["todos"][0]["description"] == body
                assert json.dumps(original) == text

                offset = first["data"]["next_offset"]
                security = next(
                    f for f in agent.features.values() if type(f).__name__ == "SecurityFeature"
                )
                permissions = security.permission_store
                await permissions.set_permission("TodoFeature", "todo_list", PermissionLevel.DENY)
                denied = await read(offset=offset, content_sha256=digest)
                assert not denied["success"] and "denied" in denied["error"].lower()
                assert "content" not in (denied.get("data") or {})
                await permissions.set_permission("TodoFeature", "todo_list", PermissionLevel.ALLOW)
                missing = await read(offset=offset)
                assert not missing["success"] and "content_sha256" in missing["error"]
                malformed = await read(offset=offset, content_sha256="Z" * 64)
                assert not malformed["success"] and "content_sha256" in malformed["error"]
                assert "changed" not in malformed["error"]
                for bad in (-1, total, total + 1):
                    invalid = await read(offset=bad, content_sha256=digest)
                    assert not invalid["success"] and "offset" in invalid["error"]
                assert (await todo.todo_add(title="Changed", scope="global")).data
                stale = await read(offset=offset, content_sha256=digest)
                assert not stale["success"] and "changed" in stale["error"]
                assert marker not in json.dumps(stale)

        await drive_native(agent, exercise)
