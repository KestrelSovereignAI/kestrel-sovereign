"""A feature subagent never re-types a large tool result to the orchestrator (#4582).

On 2026-12-19 a GitHubFeature subagent read a 98,932-character file in 0.4 s
and then spent 256 s and 34,655 output tokens typing it back as its "brief
summary". Architect ruling rv-4582-1 bounds that with an output cap on every
model call the subagent makes: a reply cut at the cap returns
``incomplete``/``output_cap`` with none of its text, and is not retried.

A tool result over the orchestrator's cap whose tool declares a paged,
revision-pinned read comes back as a ref beside the result, which the
orchestrator reads itself, in pages, by calling the same tool.

These tests drive the real ``LLMService`` route walk and generation gate. The
route's adapter echoes the last tool result it was sent, up to the
``max_tokens`` it was given (four characters a token), so a call that carries
no cap returns the whole file and a capped call is cut. No test makes a live
call or starts a host.
"""
from __future__ import annotations

import hashlib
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
    subagent_output_cap_message,
    tool,
)
from kestrel_sovereign.features.paged_text import page_request, paged_text_result
from kestrel_sovereign.features.result_refs import (
    PagedRead,
    paged_read,
    result_ref,
    text_sha256,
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
#: Computed here, not by the module under test, so a wrong digest cannot
#: agree with itself.
BIG_FILE_SHA256 = hashlib.sha256(BIG_FILE.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def regex_continuation_check(monkeypatch):
    """The continuation check runs by regex, so no decision model is called."""
    monkeypatch.setenv("KESTREL_CONTINUATION_CHECK", "regex")
    monkeypatch.delenv("KESTREL_CONTINUATION_CHECK_DECISION_MODEL", raising=False)


class _Reader(Feature):
    """A feature whose one tool returns a whole 98,932-character file.

    Its result names a revision like a declared read's, but the tool declares
    no paged read (it takes no ``offset`` or ``limit``), so nothing can page
    it back: only the declaration decides.
    """

    tool_description = "Reads files."

    async def initialize(self) -> bool:
        return True

    @tool(name="read_big", description="Read the big file.")
    async def read_big(self, path: str = "big.txt") -> ToolResult:
        return ToolResult.ok(
            confirmation=f"Read {path}.",
            data={"path": path, "revision": "rev-1", "content": BIG_FILE},
        )


class _PinnedReader(Feature):
    """The same tool, declaring a paged read pinned by ``revision``.

    Called without ``offset`` or ``limit`` it returns the whole text, as the
    measured ``read_github_file`` did; with either it returns one page within
    the tool-result cap. ``main`` names a revision that can move.
    """

    tool_description = "Reads files at a revision."

    def __init__(self, agent, text: str = BIG_FILE):
        super().__init__(agent)
        self.revisions = {"rev-1": text}
        self.heads = {"main": "rev-1"}

    async def initialize(self) -> bool:
        return True

    @paged_read(revision_arg="revision")
    @tool(name="read_big", description="Read the big file at a revision, in pages.")
    async def read_big(
        self, path: str = "big.txt", revision: str = "main",
        offset: int = 0, limit: Optional[int] = None,
    ) -> ToolResult:
        pinned = self.heads.get(revision, revision)
        text = self.revisions[pinned]
        if offset == 0 and limit is None:
            return ToolResult.ok(
                confirmation=f"Read {path} at {pinned}.",
                data={"path": path, "revision": pinned, "content": text},
            )
        return paged_text_result(
            text, page_request(offset, limit), tool_name="read_big",
            subject=f"{path} at {pinned}", data={"path": path, "revision": pinned},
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


@pytest_asyncio.fixture
async def pinned_reader(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:subagent-refs-4582")
    feature = _PinnedReader(agent=agent)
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
async def test_a_reply_that_re_types_a_large_result_is_cut_at_the_cap(pinned_reader):
    adapter = _EchoAdapter()

    envelope = await _run(pinned_reader, adapter)

    cap = feature_base.SUBAGENT_MAX_OUTPUT_TOKENS
    assert cap == 2_000
    # The first call asked for the tool; the second re-typed its result.
    assert adapter.max_tokens == [cap, cap], "a subagent model call carried no output cap"
    assert envelope["success"] is False
    assert envelope["incomplete"] is True
    assert envelope["reason"] == "output_cap"
    assert "2,000 tokens (KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS)" in envelope["error"]
    assert "result" not in envelope, "a cut reply must not be returned as a result"
    assert envelope["refs"] == [{
        "tool": "read_big",
        "args": {"revision": "rev-1"},
        "revision": "rev-1",
        "total_chars": FILE_CHARS,
        "sha256": BIG_FILE_SHA256,
    }]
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

    assert subagent_output_cap_cut(window) is None
    assert subagent_output_cap_cut(wrapped) is budget
    assert subagent_output_cap_cut(RuntimeError("HTTP 500")) is None


@pytest.mark.asyncio
async def test_a_route_cap_below_the_subagent_cap_is_the_one_named(reader):
    """A route whose ``max_output_tokens`` is below the subagent's cap sends
    its own and reports it, as the Ollama adapter does. The envelope names
    that cap, not ``KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS``, whose change would
    lift nothing."""

    class RouteCapped(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            if any(m.get("role") == "tool" for m in messages):
                self.max_tokens.append(kwargs.get("max_tokens"))
                raise OutputCapReachedError(
                    provider="ollama", model=MODEL, cap=500, route_cap=500,
                    stop_reason="length", input_tokens=1, output_tokens=500,
                )
            return await super().get_response(messages=messages, **kwargs)

    adapter = RouteCapped()

    envelope = await _run(reader, adapter)

    assert adapter.max_tokens == [2_000, 2_000]
    assert envelope["incomplete"] is True
    assert envelope["reason"] == "output_cap"
    assert "route's output cap of 500 tokens" in envelope["error"]
    assert "max_output_tokens" in envelope["error"]
    assert "KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS" not in envelope["error"]


@pytest.mark.parametrize("cut, named, not_named", [
    # The provider reported no size: the cap the call carried.
    (OutputCapReachedError(provider="p", model=MODEL, cap=None, stop_reason="max_tokens"),
     "output cap of 2,000 tokens (KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS)", "route"),
    # The subagent's own cap, on a route whose cap is larger.
    (OutputCapReachedError(provider="p", model=MODEL, cap=2_000, route_cap=8_192),
     "output cap of 2,000 tokens (KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS)", "route"),
    # A budget that is neither the subagent's nor the route's.
    (OutputCapReachedError(provider="p", model=MODEL, cap=300, route_cap=8_192),
     "an output cap of 300 tokens, not the 2,000 it asked for",
     "KESTREL_SUBAGENT_MAX_OUTPUT_TOKENS"),
])
def test_the_cap_named_is_the_one_that_cut(cut, named, not_named):
    message = subagent_output_cap_message("reader", cut, output_cap=2_000)
    assert named in message
    assert not_named not in message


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


async def _tool(feature, name):
    return next(t for t in feature.get_tools() if t.name == name)


@pytest.mark.asyncio
async def test_the_orchestrator_pages_a_ref_back_to_the_same_text(pinned_reader):
    adapter = _EchoAdapter()
    envelope = await _run(pinned_reader, adapter)
    (ref,) = envelope["refs"]
    # The branch moves after the subagent read it; the ref still names rev-1.
    pinned_reader.revisions["rev-2"] = "c" * 50
    pinned_reader.heads["main"] = "rev-2"
    read_big = await _tool(pinned_reader, ref["tool"])

    pages, offset = [], 0
    while offset is not None:
        page = await read_big.execute(**ref["args"], offset=offset, limit=orchestrator_result_cap())
        assert len(json.dumps(page)) <= orchestrator_result_cap(), "a page is over the cap"
        assert page["data"]["revision"] == ref["revision"]
        assert page["data"]["content_sha256"] == ref["sha256"]
        pages.append(page["data"]["content"])
        offset = page["data"]["next_offset"]

    text = "".join(pages)
    assert len(pages) > 1
    assert len(text) == ref["total_chars"]
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == ref["sha256"] == BIG_FILE_SHA256
    unpinned = await read_big.execute(offset=0, limit=10)
    assert unpinned["data"]["revision"] == "rev-2", "main did not move, so pinning went untested"


@pytest.mark.asyncio
async def test_a_finished_answer_carries_its_refs(pinned_reader):
    class Answers(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            if any(m.get("role") == "tool" for m in messages):
                self.max_tokens.append(kwargs.get("max_tokens"))
                return LLMResponse(content="It is a's and b's.", input_tokens=1,
                                   output_tokens=6, stop_reason="end_turn")
            return await super().get_response(messages=messages, **kwargs)

    envelope = await _run(pinned_reader, Answers())

    assert envelope["success"] is True
    assert envelope["result"] == "It is a's and b's."
    assert [ref["sha256"] for ref in envelope["refs"]] == [BIG_FILE_SHA256]


@pytest.mark.asyncio
async def test_an_inline_tool_call_gets_a_ref_too(pinned_reader):
    """A route that runs tools inside its call (Codex) uses the other door."""

    class Inline(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            cap = kwargs.get("max_tokens")
            self.max_tokens.append(cap)
            args, result = await kwargs["tool_executor"]("read_big", {})
            response = _echo(json.dumps(result), cap)
            response.executed_tool_calls = [{"name": "read_big", "arguments": args, "result": result}]
            return response

    adapter = Inline()
    envelope = await _run(pinned_reader, adapter)

    assert adapter.max_tokens == [2_000]
    assert envelope["reason"] == "output_cap"
    assert [ref["total_chars"] for ref in envelope["refs"]] == [FILE_CHARS]
    assert SENTINEL not in json.dumps(envelope)


@pytest.mark.asyncio
async def test_a_tool_without_a_paged_read_gets_no_ref(reader):
    envelope = await _run(reader, _EchoAdapter())

    assert envelope["reason"] == "output_cap"
    assert "refs" not in envelope


@pytest.mark.asyncio
async def test_a_result_within_the_cap_gets_no_ref(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:subagent-small-4582")
    feature = _PinnedReader(agent=agent, text="short file")
    agent.features[feature.name] = feature

    envelope = await _run(feature, _EchoAdapter())

    assert envelope["success"] is True
    assert "short file" in envelope["result"]
    assert "refs" not in envelope


def test_a_declared_read_must_take_its_revision_offset_and_limit():
    with pytest.raises(TypeError, match="limit"):
        @paged_read(revision_arg="revision")
        async def read(self, revision: str = "main", offset: int = 0):
            return None
    with pytest.raises(TypeError, match="ref"):
        @paged_read(revision_arg="ref")
        async def read_without_ref(self, offset: int = 0, limit: Optional[int] = None):
            return None


def test_a_ref_needs_the_whole_text_and_its_revision():
    declaration = PagedRead(revision_arg="revision")
    text = "z" * (orchestrator_result_cap() + 10)
    whole = {"success": True, "data": {"revision": "r1", "content": text}}

    ref = result_ref("read", {"revision": "main", "offset": 0, "limit": None}, whole,
                     declaration, cap=orchestrator_result_cap())
    assert ref == {"tool": "read", "args": {"revision": "r1"}, "revision": "r1",
                   "total_chars": len(text), "sha256": text_sha256(text)}

    no_revision = {"success": True, "data": {"content": text}}
    page = {"success": True, "data": {"revision": "r1", "content": text, "offset": 5,
                                      "total_chars": len(text) + 5}}
    small = {"success": True, "data": {"revision": "r1", "content": "z"}}
    for result in (no_revision, page, small):
        assert result_ref("read", {}, result, declaration, cap=orchestrator_result_cap()) is None


ANSWER_LINE = "answer the task; never\n   reproduce tool output; cite refs"


@pytest.mark.asyncio
async def test_the_subagent_is_told_to_answer_not_to_reproduce(pinned_reader):
    """The prompt line that read "provide a brief summary" (rv-4582-1 step 1)."""
    seen: List[List[Dict[str, Any]]] = []

    class Recording(_EchoAdapter):
        async def get_response(self, *, messages, **kwargs):
            seen.append(messages)
            return await super().get_response(messages=messages, **kwargs)

    question = "Which marker sits in the middle of big.txt?"
    await _run(pinned_reader, Recording(), task=question)

    system, user = seen[0][0]["content"], seen[0][1]["content"]
    assert ANSWER_LINE in system
    assert "brief summary" not in system
    assert question in user, "the orchestrator's question did not reach the subagent"


def _task_description(feature) -> str:
    return feature.to_orchestrator_tool()["function"]["parameters"]["properties"][
        "task"]["description"]


def test_the_orchestrator_is_asked_for_its_question(pinned_reader):
    description = _task_description(pinned_reader)
    assert description.startswith("The question you need answered")
    assert "raw output" in description


def test_an_external_feature_borrows_the_same_prompt():
    """External features subclass the SDK base and borrow Core's prompt, and
    the orchestrator is asked for its question about them too.

    The SDK base defines its own ``to_orchestrator_tool``, which asks only
    "what you want this agent to do"; GitHub's feature, the one #4582 was
    measured on, inherits it.
    """
    from kestrel_sdk.features.base import Feature as SdkFeature
    from kestrel_sovereign.features.subagent_dispatch import ensure_subagent_dispatch

    class External(SdkFeature):
        tool_name = "external_reads"
        tool_description = "External reads."

        async def initialize(self) -> bool:
            return True

    feature = ensure_subagent_dispatch(External)(agent=None)
    assert ANSWER_LINE in feature._get_subagent_prompt([])
    assert _task_description(feature).startswith("The question you need answered")
    schema = feature.to_orchestrator_tool()["function"]
    assert (schema["name"], schema["description"]) == ("external_reads", "External reads.")


def test_an_external_feature_keeps_its_own_orchestrator_tool():
    """Only the SDK base's own definition is superseded, never an override."""
    from kestrel_sdk.features.base import Feature as SdkFeature
    from kestrel_sovereign.features.subagent_dispatch import ensure_subagent_dispatch

    own = {"type": "function", "function": {"name": "own"}}

    class Overriding(SdkFeature):
        tool_description = "Its own schema."

        async def initialize(self) -> bool:
            return True

        def to_orchestrator_tool(self):
            return own

    class Inheriting(Overriding):
        pass

    for cls in (Overriding, Inheriting):
        assert ensure_subagent_dispatch(cls)(agent=None).to_orchestrator_tool() is own


@pytest.mark.asyncio
async def test_a_ref_that_cannot_be_made_never_costs_the_call_its_row(pinned_reader, monkeypatch):
    """The ref is made after the call is recorded and confirmed: a ref that
    cannot be made fails the subagent as a known failure, not an unknown
    outcome, and the call keeps its dispatch row."""

    def unmeasurable(*args, **kwargs):
        raise TypeError("not JSON serializable")

    monkeypatch.setattr(feature_base, "result_ref", unmeasurable)

    envelope = await _run(pinned_reader, _EchoAdapter())

    assert envelope["success"] is False
    assert "not JSON serializable" in envelope["error"]
    backend = pinned_reader.agent._raw_storage.db.backend
    row = await backend.fetch_one(
        "SELECT COUNT(*) FROM a2a_tool_dispatches WHERE tool_name = ?", ("read_big",),
    )
    assert row[0] == 1, "the call's dispatch row was not written"
