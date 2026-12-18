"""An opt-in Plan turn through Claude Code and the released MCP Feature."""
import json
import os
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from kestrel_sovereign.llm.adapter import tool_call_history_entry
from kestrel_sovereign.llm.claude_cli_adapter import (
    ClaudeCliAdapter,
    resolve_claude_cli,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("KESTREL_RUN_LIVE_CLAUDE_PLAN") != "1",
        reason="requires an operator's existing Claude Code Plan sign-in",
    ),
]


async def test_plan_selects_original_mcp_tool_and_reads_host_result():
    from kestrel_feature_mcp import MCPAgent

    adapter = ClaudeCliAdapter(route="anthropic:plan")
    cli = resolve_claude_cli()
    models = await adapter.list_models(cli)
    assert models and all(m.id.startswith("claude-") for m in models)
    feature = MCPAgent(SimpleNamespace())
    tools = feature.get_tools()
    palette = [candidate.schema.to_openai_format() for candidate in tools]
    messages = [
        {"role": "system", "content": "Use the requested tool, then report its actual result."},
        {"role": "user", "content": "Call mcp_list_servers without arguments, then quote the confirmation."},
    ]
    selection = await adapter.get_response(cli, "anthropic/claude-sonnet-5-5", messages, tools=palette)
    call, = selection.tool_calls
    assert call.name == "mcp_list_servers"
    handler = next(candidate for candidate in tools if candidate.name == call.name)
    payload = await handler.execute(**call.arguments)
    assert payload["status"] == "ok"
    messages.append({"role": "assistant", "tool_calls": [tool_call_history_entry(call)]})
    response = await adapter.continue_with_tool_results(
        cli, "sonnet", messages,
        [{"tool_call_id": call.id, "content": json.dumps(payload)}],
        tools=palette,
    )
    assert not response.tool_calls
    assert payload["confirmation"].strip() in response.content


async def test_plan_uses_validated_structured_output():
    class Receipt(BaseModel):
        marker: str

    response = await ClaudeCliAdapter().get_response(
        resolve_claude_cli(), "sonnet",
        [{"role": "user", "content": "Return a marker containing PLAN-PROBE."}],
        response_format=Receipt,
    )
    assert Receipt.model_validate_json(response.content).marker == "PLAN-PROBE"
    assert not response.tool_calls
