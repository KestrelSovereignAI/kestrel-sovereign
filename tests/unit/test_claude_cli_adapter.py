import json
import sys

import pytest
from kestrel_sdk.llm import LLMProtocolError

from kestrel_sovereign.llm.adapter import LLMResponse, ThinkingDelta, ToolCallStarted
from kestrel_sovereign.llm.claude_cli_adapter import (
    _HISTORY_GUIDANCE,
    _TOOL_SELECTION_CORRECTION,
    ClaudeCliAdapter,
    _describe_unadvertised_selection,
    _prompt_content,
    _tool_specifications,
)
from kestrel_sovereign.llm.codex_adapter import CodexAdapter
from kestrel_sovereign.llm.completion_protocol import (
    GenerationProtocolError,
    adapter_call,
    adapter_stream,
)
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


# The real Claude SDK connects to this stream-json wire replay over stdio. It
# exercises parsing, attempt shutdown and the recovery prompt without a login.
_WIRE_REPLAY = r"""
import json
from pathlib import Path
import sys
import time

if "--version" in sys.argv:
    print("2.1.352 (Claude Code)")
    sys.exit(0)

def emit(**message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    incoming = json.loads(line)
    if incoming["type"] == "control_request":
        emit(type="control_response", response={
            "subtype": "success", "request_id": incoming["request_id"],
            "response": {"claude_code_version": "2.1.352",
                         "account": {"apiProvider": "firstParty", "subscriptionType": "max"}},
        })
    elif incoming["type"] == "user":
        repair = any("Your last response selected an unavailable tool" in arg for arg in sys.argv)
        tools = [arg for arg in sys.argv if arg.startswith("--allowedTools=")]
        with Path(__file__).with_suffix(".attempts").open("a") as attempts:
            attempts.write(json.dumps({
                "repair": repair,
                "content": incoming["message"]["content"],
                "tools": tools,
                "model": [arg for arg in sys.argv if arg.startswith("--model=")],
                "system": next(arg.removeprefix("--system-prompt=") for arg in sys.argv
                               if arg.startswith("--system-prompt=")),
            }) + "\n")
        approved = {"type": "tool_use", "id": "repair-id" if repair else "discarded-id",
                    "name": "mcp__kestrel__mcp_list_servers", "input": {}}
        unapproved = {"type": "tool_use", "id": "unavailable-id", "name": "Bash", "input": {}}
        if tools:
            text = "Replacement" if repair else "Speculative"
            emit(type="stream_event", uuid="stream-id", session_id="fixture", event={
                "type": "content_block_delta", "delta": {"type": "text_delta", "text": text},
            })
        if not repair and Path(__file__).with_suffix(".progress").exists():
            emit(type="stream_event", uuid="thinking-id", session_id="fixture", event={
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": "Picking an allowed tool"},
            })
            deadline = time.monotonic() + 5
            acknowledgement = Path(__file__).with_suffix(".progress-ack")
            while not acknowledgement.exists():
                if time.monotonic() >= deadline:
                    sys.exit("Thinking event did not arrive while the attempt was in progress")
                time.sleep(0.01)
        strict_boundary = Path(__file__).with_suffix(".bad-stop").exists()
        blocks = [approved] if tools else []
        if not strict_boundary and (not repair or Path(__file__).with_suffix(".reject").exists()):
            blocks.append(unapproved)
        emit(type="assistant", message={"model": "claude-opus-5-5", "content": blocks})
        emit(type="result", subtype="success" if strict_boundary else "error_max_turns",
             duration_ms=1, duration_api_ms=1, is_error=not strict_boundary, num_turns=1,
             session_id="fixture", stop_reason="end_turn" if strict_boundary else "tool_use")
"""


@pytest.mark.parametrize(("selected", "expected"), [
    ("Bash", "Claude Code built-in or unknown tool: Bash; 2 advertised"),
    ("mcp__kestrel__talon_claim", "Kestrel tool not advertised on this attempt: mcp__kestrel__talon_claim; 2 advertised"),
    ("feature_status", "advertised tool without the mcp__kestrel__ prefix: feature_status; 2 advertised"),
    ("mcp__github__create_issue", "tool from another MCP server: mcp__github__create_issue; 2 advertised"),
    ("say hello to Jason", "Claude Code built-in or unknown tool: <18-character name>; 2 advertised"),
    ("x" * 97, "Claude Code built-in or unknown tool: <97-character name>; 2 advertised"),
    ("evil.com:443", "Claude Code built-in or unknown tool: <12-character name>; 2 advertised"),
    ("Jasonさん", "Claude Code built-in or unknown tool: <7-character name>; 2 advertised"),
])
def test_unadvertised_selection_is_described_for_diagnostics(selected, expected):
    assert _describe_unadvertised_selection(selected, {"feature_status", "mcp_list_servers"}) == expected


def test_an_unprefixed_mcp_feature_tool_is_named_as_an_advertised_tool():
    # kestrel-feature-mcp mounts tools as mcp__<server>__<tool>; dropping the
    # Kestrel prefix from one of those is the realistic production mistake.
    advertised = {"mcp__github__create_issue", "feature_status"}
    assert _describe_unadvertised_selection("mcp__github__create_issue", advertised) == (
        "advertised tool without the mcp__kestrel__ prefix: mcp__github__create_issue; 2 advertised"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["recover", "reject", "bad-stop", "no-tools"])
async def test_cli_recovers_one_unadvertised_selection(tmp_path, case, caplog):
    pytest.importorskip("claude_agent_sdk")
    cli = tmp_path / "claude-fixture"
    cli.write_text(f"#!{sys.executable}\n" + _WIRE_REPLAY)
    cli.chmod(0o700)
    if case in ("reject", "bad-stop"):
        cli.with_suffix(f".{case}").touch()
    if case == "recover":
        cli.with_suffix(".progress").touch()

    adapter = ClaudeCliAdapter()
    events = []

    async def collect():
        async for event in adapter_stream(adapter.get_streaming_response_with_tools(
            str(cli), "claude-opus-5-5", [
                {"role": "system", "content": "Use the agent's original instructions."},
                {"role": "user", "content": "Check the feature status and list MCP servers."},
                {"role": "assistant", "tool_calls": [{
                    "type": "function", "id": "previous-id",
                    "function": {"name": "feature_status", "arguments": "{}"},
                }]},
                {"role": "tool", "tool_call_id": "previous-id", "content": "Previous tool receipt"},
            ],
            tools=(
                None if case == "no-tools"
                else [{"type": "function", "function": {"name": "mcp_list_servers"}}]
            ),
        )):
            if isinstance(event, ThinkingDelta):
                cli.with_suffix(".progress-ack").touch()
            else:
                events.append(event)

    if case != "recover":
        with pytest.raises(GenerationProtocolError, match="invalid generation protocol"):
            await collect()
        assert events == []
    else:
        await collect()
        text, started, response = events
        assert text == "Replacement"
        assert isinstance(started, ToolCallStarted)
        assert (started.id, started.name) == ("repair-id", "mcp_list_servers")
        assert isinstance(response, LLMResponse)
        call, = response.tool_calls
        assert (call.id, call.name) == ("repair-id", "mcp_list_servers")

    if case in ("recover", "reject"):
        assert (
            "Claude Code selected a tool outside the approved palette "
            "(Claude Code built-in or unknown tool: Bash; 1 advertised)"
        ) in caplog.text

    attempts = [json.loads(line) for line in cli.with_suffix(".attempts").read_text().splitlines()]
    expected = [False, True] if case in ("recover", "reject") else [False]
    assert [attempt.pop("repair") for attempt in attempts] == expected
    prompts = [attempt.pop("system") for attempt in attempts]
    assert prompts[0] == f"Use the agent's original instructions.\n\n{_HISTORY_GUIDANCE}"
    if expected[-1]:
        assert prompts[1] == f"{prompts[0]}\n\n{_TOOL_SELECTION_CORRECTION}"
    original = attempts[0]
    assert original["tools"] == (
        [] if case == "no-tools" else ["--allowedTools=mcp__kestrel__mcp_list_servers"]
    )
    assert original["model"] == ["--model=claude-opus-5-5"]
    transcript = json.dumps(original["content"])
    assert "previous-id" in transcript and "Previous tool receipt" in transcript
    assert all(attempt == original for attempt in attempts)


@pytest.mark.asyncio
async def test_budget_covers_native_transcript_and_tool_selection_correction(monkeypatch):
    from types import SimpleNamespace

    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
    from kestrel_sovereign.agent.context_manager import ContextResult
    from kestrel_sovereign.agent.streaming import TurnPrompt, append_security_addendum
    from kestrel_sovereign.agent.system_prompt_assembler import PromptPreamble
    from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
    from kestrel_sovereign.llm.streaming import PromptAttempt

    adapter = ClaudeCliAdapter()
    system = "Operator instructions"
    quoted = '"path\\file"\n' * 500
    rows = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Read the quoted evidence"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "toolu_1", "function": {"name": "read", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "toolu_1", "content": quoted},
    ]
    tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    attempt = PromptAttempt("anthropic:plan", "anthropic", "claude-test")
    counter = token_counter.get_token_counter(attempt.budget_model)
    schemas = _count_tool_schema_tokens(counter, tools)

    def corrected_wire(messages):
        history, native_system = adapter._convert_messages_to_anthropic(messages)
        return [
            {"role": "system", "content": "\n\n".join(
                (native_system, _HISTORY_GUIDANCE, _TOOL_SELECTION_CORRECTION),
            )},
            {"role": "user", "content": _prompt_content(history)},
        ]

    full = [{"role": "system", "content": append_security_addendum(system)}, *rows[1:]]
    raw_tokens = counter.count_messages(full) + schemas
    native_tokens = counter.count_messages(corrected_wire(full)) + schemas
    assert native_tokens > raw_tokens + 100
    limit = (raw_tokens + native_tokens) // 2
    monkeypatch.setitem(token_counter._discovered_context_limits, attempt.budget_model, RESPONSE_RESERVE + limit)
    context = ContextResult(system, [], 0, {}, budget_model=attempt.budget_model)
    boundary = PromptPreamble.from_sections(system, [("constitution", system)])
    agent = SimpleNamespace(_assemble_post_build_system_prompt=lambda text, _, **kwargs: append_security_addendum(text))
    prepared = await TurnPrompt(agent, context, boundary, "", None, frozenset()).prepare(
        attempt, {"name": attempt.route, "adapter": adapter}, rows, tools,
    )
    projected = adapter.prompt_budget_messages(
        attempt.model, prepared.messages, keep_trailing_system=False, tools=tools,
    )
    assert projected == corrected_wire(prepared.messages)
    assert counter.count_messages(projected) + schemas <= limit
    assert prepared.messages[-1]["content"] != quoted
    assert rows[-1]["content"] == quoted
