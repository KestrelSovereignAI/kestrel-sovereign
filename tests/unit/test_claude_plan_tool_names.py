"""Tool names on Claude Plan's Messages API and Kestrel's dispatch boundary."""

import asyncio
import json
from copy import deepcopy

import anthropic
import pytest
from aiohttp import web

from kestrel_sdk.llm import LLMProtocolError, ToolCallStarted
from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
from kestrel_sovereign.llm.claude_max_adapter import ClaudeMaxAdapter


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("plan", [False, True])
async def test_anthropic_sdk_round_trips_mcp_management_tool_names(streaming, plan):
    management = "mcp_list_servers"
    connector = "mcp__time__get_current_time"
    collision = "MCP_list_servers"
    expected_wire_name = "Mcp_list_servers" if plan else management
    model = "claude-loopback"
    requests = []

    async def messages(request):
        body = await request.json()
        requests.append(body)
        expected = [expected_wire_name, connector, collision]
        if [tool["name"] for tool in body["tools"]] != expected:
            return web.json_response({
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "Unexpected tool names"},
            }, status=400)
        name = expected_wire_name if len(requests) == 1 else connector
        events = [
            {"type": "message_start", "message": {
                "id": "msg_loopback", "type": "message", "role": "assistant",
                "model": model, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 0},
            }},
            {"type": "content_block_start", "index": 0, "content_block": {
                "type": "tool_use", "id": "toolu_loopback", "name": name, "input": {},
            }},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {
                "stop_reason": "tool_use", "stop_sequence": None,
            }, "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
        return web.Response(
            content_type="text/event-stream",
            text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
        )

    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, host="127.0.0.1", port=0)
        await site.start()
        (_, port), = runner.addresses
        adapter = ClaudeMaxAdapter() if plan else AnthropicAdapter()
        tools = [
            {"type": "function", "function": {
                "name": name, "description": "Loopback protocol input",
                "parameters": {"type": "object", "properties": {}},
            }}
            for name in (management, connector, collision)
        ]
        saved_tools = deepcopy(tools)
        conversation = [{"role": "user", "content": "List servers."}]
        async with anthropic.AsyncAnthropic(
            api_key="inert-loopback-key",
            base_url=f"http://127.0.0.1:{port}",
            max_retries=0,
            http_client=anthropic.DefaultAsyncHttpxClient(trust_env=False),
        ) as client, asyncio.timeout(10):
            if streaming:
                items = [item async for item in adapter.get_streaming_response_with_tools(
                    client, model, conversation, tools=tools, max_tokens=32,
                )]
                (marker,) = [item for item in items if isinstance(item, ToolCallStarted)]
                assert (marker.name, marker.id) == (management, "toolu_loopback")
                reply = items[-1]
            else:
                reply = await adapter.get_response(
                    client, model, conversation, tools=tools, max_tokens=32,
                )
            (call,) = reply.tool_calls
            assert (call.name, call.id, call.arguments) == (management, "toolu_loopback", {})
            conversation.append({"role": "assistant", "tool_calls": [{
                "id": call.id, "function": {"name": call.name, "arguments": call.arguments},
            }]})
            saved_conversation = deepcopy(conversation)
            next_reply = await adapter.continue_with_tool_results(
                client, model, conversation, [{"tool_call_id": call.id, "content": "Time"}],
                tools=tools, max_tokens=32,
            )
            assert [call.name for call in next_reply.tool_calls] == [connector]
            assert conversation == saved_conversation
            assert tools == saved_tools
            if streaming:
                replay = [*conversation, {
                    "role": "tool", "tool_call_id": call.id, "content": "Time",
                }]
                items = [item async for item in adapter.get_streaming_response_with_tools(
                    client, model, replay, tools=tools, max_tokens=32,
                )]
                assert [call.name for call in items[-1].tool_calls] == [connector]
    finally:
        await runner.cleanup()

    assert len(requests) == (3 if streaming else 2)
    for body in requests:
        assert [tool["name"] for tool in body["tools"]] == [
            expected_wire_name, connector, collision,
        ]
    for body in requests[1:]:
        tool_use = body["messages"][1]["content"][0]
        tool_result = body["messages"][2]["content"][0]
        assert tool_use["name"] == expected_wire_name
        assert tool_use["id"] == tool_result["tool_use_id"] == "toolu_loopback"


def test_plan_replays_retired_management_tool_without_offering_it():
    params = {
        "messages": [{"role": "assistant", "content": [
            {"type": "tool_use", "name": "mcp_search", "id": "historical", "input": {}},
        ]}],
        "tools": [{
            "name": "mcp_list_servers", "input_schema": {"type": "object"},
        }],
        "tool_choice": {"type": "tool", "name": "mcp_list_servers"},
    }
    projection, reverse_names = ClaudeMaxAdapter()._project_tool_names(params)
    assert projection["messages"][0]["content"][0]["name"] == "MCP_search"
    assert projection["tool_choice"]["name"] == "MCP_list_servers"
    assert reverse_names == {"MCP_list_servers": "mcp_list_servers"}
    assert params["messages"][0]["content"][0]["name"] == "mcp_search"


def test_plan_rejects_ambiguous_tool_names_when_all_aliases_are_occupied():
    names = ("mcp_", "MCP_", "Mcp_", "MCp_", "McP_", "mCP_", "mCp_", "mcP_")
    params = {
        "messages": [],
        "tools": [{"name": prefix + "list_servers", "input_schema": {}} for prefix in names],
    }
    with pytest.raises(LLMProtocolError, match="No unambiguous Claude Plan tool name"):
        ClaudeMaxAdapter()._project_tool_names(params)


def test_plan_keeps_native_server_tools_and_automatic_tool_choice():
    server_tool = {"name": "mcp_server", "type": "example_native_tool"}
    params = {
        "messages": [],
        "tools": [server_tool, {"name": "mcp_list_servers", "input_schema": {}}],
        "tool_choice": {"type": "auto"},
    }
    projected, names = ClaudeMaxAdapter()._project_tool_names(params)
    assert projected["tools"][0] == server_tool
    assert projected["tool_choice"] == {"type": "auto"}
    assert names == {"MCP_list_servers": "mcp_list_servers"}
