"""A feature subagent never re-types a large tool result to the orchestrator (#4582).

On 2026-12-19 a GitHubFeature subagent read a 98,932-character file in 0.4 s
and then spent 256 s and 34,655 output tokens typing it back as its "brief
summary". Architect ruling rv-4582-1 bounds that with an output cap on every
model call the subagent makes: a reply cut at the cap returns
``incomplete``/``output_cap`` with none of its text, and is not retried.

These tests drive the real ``LLMService`` route walk and generation gate. The
route's adapter echoes the last tool result it was sent, up to the
``max_tokens`` it was given (four characters a token), so a call that carries
no cap returns the whole file and a capped call is cut. No test makes a live
call or starts a host.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from kestrel_sdk.llm.response import LLMResponse, ToolCall
from kestrel_sdk.tools.result import ToolResult

import kestrel_sovereign.features.base as feature_base
from kestrel_sovereign.features.base import (
    Feature,
    orchestrator_result_cap,
    subagent_output_cap_cut,
    tool,
)
from kestrel_sovereign.llm.output_ceiling import OutputCapReachedError
from tests.utils.native_tool_effects import drive_native

MODEL = "claude-fable-5-2"
PLAN = f"anthropic:plan/{MODEL}"
#: Characters the echoing adapter emits per token of its budget.
CHARS_PER_TOKEN = 4
#: The measured tool result's size, and a marker in its middle.
FILE_CHARS = 98_932
SENTINEL = "SENTINEL-4582-MIDDLE-OF-FILE"


def _big_file() -> str:
    half = (FILE_CHARS - len(SENTINEL)) // 2
    rest = FILE_CHARS - len(SENTINEL) - half
    text = "a" * half + SENTINEL + "b" * rest
    assert len(text) == FILE_CHARS
    return text


BIG_FILE = _big_file()


@pytest.fixture(autouse=True)
def regex_continuation_check(monkeypatch):
    """The continuation check runs by regex, so no decision model is called."""
    monkeypatch.setenv("KESTREL_CONTINUATION_CHECK", "regex")
    monkeypatch.delenv("KESTREL_CONTINUATION_CHECK_DECISION_MODEL", raising=False)


class _Reader(Feature):
    """A feature whose one tool returns a whole 98,932-character file."""

    tool_description = "Reads files."

    async def initialize(self) -> bool:
        return True

    @tool(name="read_big", description="Read the big file.")
    async def read_big(self, path: str = "big.txt") -> ToolResult:
        return ToolResult.ok(
            confirmation=f"Read {path}.",
            data={"path": path, "content": BIG_FILE},
        )


class _EchoAdapter:
    """A route's adapter: asks for the tool once, then echoes its result.

    Every call's ``max_tokens`` is recorded. The echo is the last tool
    message's content, cut at ``max_tokens`` tokens with the provider's
    ``max_tokens`` stop reason, or whole when the call carried no cap.
    """

    def __init__(self, *, first: Optional[LLMResponse] = None):
        self.max_tokens: List[Optional[int]] = []
        self.first = first

    def create_messages(self, user_prompt=None, system_prompt=None, **_):
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]

    async def get_response(self, *, messages, **kwargs) -> LLMResponse:
        cap = kwargs.get("max_tokens")
        self.max_tokens.append(cap)
        tool_results = [m["content"] for m in messages if m.get("role") == "tool"]
        if not tool_results:
            if self.first is not None:
                return self.first
            return LLMResponse(
                content="", tool_calls=[ToolCall(id="c1", name="read_big", arguments={})],
                input_tokens=1, output_tokens=1, stop_reason="tool_use",
            )
        return _echo(tool_results[-1], cap)


def _echo(text: str, cap: Optional[int]) -> LLMResponse:
    if cap is None or len(text) <= cap * CHARS_PER_TOKEN:
        return LLMResponse(content=text, input_tokens=1, output_tokens=len(text),
                           stop_reason="end_turn")
    return LLMResponse(content=text[: cap * CHARS_PER_TOKEN], input_tokens=1,
                       output_tokens=cap, stop_reason="max_tokens")


def _service(adapter):
    """A real ``LLMService`` with one Anthropic plan route served by ``adapter``."""
    from kestrel_sovereign.llm.service import LLMService

    service = LLMService()
    service.providers = [{
        "name": "anthropic:plan", "vendor": "anthropic", "route": "plan",
        "adapter": adapter, "client": object(), "model": MODEL,
        "is_cloud": True, "is_local": False,
    }]
    service._ensure_models_discovered = AsyncMock(return_value=None)
    return service


@pytest_asyncio.fixture
async def reader(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:subagent-output-cap-4582")
    feature = _Reader(agent=agent)
    agent.features[feature.name] = feature
    return feature


async def _run(feature, adapter, task="What does big.txt say? Answer in two sentences."):
    service = _service(adapter)
    feature.agent.llm_service = service
    try:
        return await drive_native(feature.agent, lambda: feature.execute_as_subagent(
            task=task, model_override=PLAN,
        ))
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_a_reply_that_re_types_a_large_result_is_cut_at_the_cap(reader):
    adapter = _EchoAdapter()

    envelope = await _run(reader, adapter)

    cap = feature_base.SUBAGENT_MAX_OUTPUT_TOKENS
    assert cap == 2_000
    # The first call asked for the tool; the second re-typed its result.
    assert adapter.max_tokens == [cap, cap], "a subagent model call carried no output cap"
    assert envelope["success"] is False
    assert envelope["incomplete"] is True
    assert envelope["reason"] == "output_cap"
    assert "result" not in envelope, "a cut reply must not be returned as a result"
    wire = json.dumps(envelope)
    assert SENTINEL not in wire, "the tool result was re-emitted to the orchestrator"
    assert len(wire) <= orchestrator_result_cap()


@pytest.mark.asyncio
async def test_the_cap_is_configured_and_never_raised_for_a_retry(reader, monkeypatch):
    monkeypatch.setattr(feature_base, "SUBAGENT_MAX_OUTPUT_TOKENS", 777)
    adapter = _EchoAdapter()

    envelope = await _run(reader, adapter)

    assert adapter.max_tokens == [777, 777], "the configured cap was not sent, or a call was retried"
    assert envelope["reason"] == "output_cap"
    assert "777" in envelope["error"]


@pytest.mark.asyncio
async def test_a_first_reply_cut_at_the_cap_is_incomplete_not_an_answer(reader):
    """The first call does not pass the generation gate; its cut is caught here."""
    cut = LLMResponse(content="The file says " + "x" * 200, input_tokens=1,
                      output_tokens=2_000, stop_reason="max_tokens")
    adapter = _EchoAdapter(first=cut)

    envelope = await _run(reader, adapter)

    assert adapter.max_tokens == [feature_base.SUBAGENT_MAX_OUTPUT_TOKENS]
    assert envelope["success"] is False
    assert envelope["incomplete"] is True
    assert envelope["reason"] == "output_cap"
    assert "x" * 200 not in json.dumps(envelope)


@pytest.mark.asyncio
async def test_an_answer_under_the_cap_is_returned(reader):
    class Answers(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            if any(m.get("role") == "tool" for m in messages):
                self.max_tokens.append(kwargs.get("max_tokens"))
                return LLMResponse(content="It is a's and b's around a marker.",
                                   input_tokens=1, output_tokens=9, stop_reason="end_turn")
            return await super().get_response(messages=messages, **kwargs)

    adapter = Answers()

    envelope = await _run(reader, adapter)

    assert envelope == {"success": True, "result": "It is a's and b's around a marker."}
    assert adapter.max_tokens == [2_000, 2_000]


@pytest.mark.asyncio
async def test_a_repair_call_carries_the_cap(reader):
    """A narrated step gets one repair call; it is capped like every other."""
    narration = LLMResponse(content="Let me check the file with the tool.",
                            input_tokens=1, output_tokens=8, stop_reason="end_turn")
    calls: List[Dict[str, Any]] = []

    class Recording(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            calls.append({"max_tokens": kwargs.get("max_tokens"), "n": len(messages)})
            if len(calls) == 1:
                return narration
            return LLMResponse(content="Done.", input_tokens=1, output_tokens=1,
                               stop_reason="end_turn")

    adapter = Recording()

    envelope = await _run(reader, adapter)

    assert envelope["success"] is True
    assert len(calls) == 2, "the narration was not repaired, so the repair call went untested"
    assert [c["max_tokens"] for c in calls] == [2_000, 2_000]


def test_a_cut_at_the_context_window_is_not_the_output_cap():
    window = OutputCapReachedError(provider="anthropic", model=MODEL, cap=None,
                                   stop_reason="model_context_window_exceeded")
    budget = OutputCapReachedError(provider="anthropic", model=MODEL, cap=None,
                                   stop_reason="max_tokens")
    wrapped = RuntimeError("Selected route anthropic:plan failed")
    wrapped.__cause__ = budget

    assert subagent_output_cap_cut(window) is False
    assert subagent_output_cap_cut(wrapped) is True
    assert subagent_output_cap_cut(RuntimeError("HTTP 500")) is False


@pytest.mark.parametrize("value, expected", [(None, 2_000), ("500", 500)])
def test_the_cap_reads_its_environment_variable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS", value)
    assert feature_base._subagent_output_cap_from_environment() == expected


@pytest.mark.parametrize("value", ["0", "-5", "lots", ""])
def test_a_cap_that_is_not_a_positive_integer_fails_naming_the_variable(monkeypatch, value):
    monkeypatch.setenv("KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS", value)
    with pytest.raises(ValueError, match="KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS"):
        feature_base._subagent_output_cap_from_environment()


@pytest.mark.parametrize("value", [0, -1, True, 2.5, "2000"])
def test_the_service_refuses_a_cap_that_is_not_a_positive_integer(value):
    from kestrel_sovereign.llm.service import _caller_output_cap

    with pytest.raises(ValueError, match="max_tokens"):
        _caller_output_cap(value)
    assert _caller_output_cap(None) == {}
    assert _caller_output_cap(5) == {"max_tokens": 5}
