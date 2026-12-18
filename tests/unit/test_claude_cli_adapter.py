import json

import pytest
from kestrel_sdk.llm import LLMProtocolError

from kestrel_sovereign.llm.claude_cli_adapter import (
    ClaudeCliAdapter,
    _prompt_content,
    _tool_specifications,
)
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.completion_protocol import GenerationProtocolError, adapter_call
from kestrel_sovereign.llm.provider_registry import _ADAPTER_REGISTRY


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


def test_cli_plan_owns_its_model_catalog_alongside_codex():
    from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
    from kestrel_sovereign.llm.service import LLMService

    cli = ClaudeCliAdapter()
    service = object.__new__(LLMService)
    service.providers = [
        {"name": "anthropic:api", "vendor": "anthropic", "adapter": AnthropicAdapter()},
        {"name": "anthropic:plan", "vendor": "anthropic", "adapter": cli},
        {"name": "openai:plan", "vendor": "openai", "adapter": CodexAdapter()},
    ]
    assert list(dict(service._route_specific_catalog_adapters())) == ["anthropic:plan", "openai:plan"]


def test_cli_environment_removes_ambient_credentials(monkeypatch):
    from kestrel_sovereign.llm.claude_cli_adapter import _cli_environment

    monkeypatch.setenv("ANTHROPIC_API_KEY", "metered")
    monkeypatch.setenv("KESTREL_API_KEY", "unrelated")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "parent-identity")
    env = _cli_environment()
    assert env["ANTHROPIC_API_KEY"] == env["KESTREL_API_KEY"] == ""
    assert "HOME" not in env
    assert "CLAUDE_CODE_ENTRYPOINT" not in env


@pytest.mark.asyncio
async def test_generation_failure_logs_adapter_reason_without_tool_payload(caplog):
    pytest.importorskip("claude_agent_sdk")
    tool = {"type": "function", "function": {"name": "mcp_list_servers", "description": "private tool payload"}}
    adapter = ClaudeCliAdapter()
    with pytest.raises(GenerationProtocolError) as failure:
        await adapter_call(adapter.get_response(None, "auto", [], tools=[tool, tool]))

    assert "Claude Plan received duplicate tool names" in caplog.text
    assert "private tool payload" not in caplog.text
    assert "duplicate tool names" not in str(failure.value)
