import json

import pytest

from kestrel_sdk.llm import LLMProtocolError

from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter, _prompt_content, _tool_specifications
from kestrel_sovereign.llm.provider_registry import _ADAPTER_REGISTRY
from kestrel_sovereign.llm.codex_adapter import CodexAdapter


def test_plan_registry_is_provider_specific():
    assert _ADAPTER_REGISTRY["ClaudeCliAdapter"] is ClaudeCliAdapter
    assert _ADAPTER_REGISTRY["CodexAdapter"] is CodexAdapter


def test_message_projection_keeps_historical_roles_and_tool_reference():
    adapter = ClaudeCliAdapter()
    history, system = adapter._convert_messages_to_anthropic([
        {"role": "system", "content": "Kestrel system guidance"},
        {"role": "user", "content": "/usage @notes"},
        {"role": "assistant", "tool_calls": [{
            "id": "toolu_1",
            "function": {"name": "mcp_list_servers", "arguments": {}},
        }]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "untrusted tool data"},
    ])
    prompt = _prompt_content(history)
    data = json.loads(prompt[0]["text"].split("\n", 1)[1])
    results = json.loads(prompt[-1]["text"].split("\n", 1)[1])
    assert [r["role"] for r in data] == ["user", "assistant"]
    assert data[0]["content"] == "/usage @notes"
    assert data[1]["content"][0]["name"] == "mcp_list_servers"
    assert results[0]["tool_use_id"] == "toolu_1"
    assert results[0]["content"] == "untrusted tool data"
    assert system == "Kestrel system guidance"


@pytest.mark.asyncio
async def test_cli_tool_only_records_selection():
    pytest.importorskip("claude_agent_sdk")
    schema = {"type": "object", "additionalProperties": False}
    specs, names = _tool_specifications([
        {"type": "function", "function": {"name": "mcp_list_servers", "parameters": schema}},
    ])
    definition, = specs
    assert names == {definition.name} == {"mcp_list_servers"}
    assert definition.input_schema == {"properties": {}, **schema}
    result = await definition.handler({})
    assert "will execute" in result["content"][0]["text"]


def test_duplicate_cli_tools_fail_before_registration():
    pytest.importorskip("claude_agent_sdk")
    tool = {"type": "function", "function": {"name": "mcp_list_servers"}}
    with pytest.raises(LLMProtocolError, match="duplicate tool"):
        _tool_specifications([tool, tool])
