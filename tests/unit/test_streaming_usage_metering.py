"""Streamed turns must be metered (token usage + billing).

The streaming path never reached the non-streaming usage chokepoint
(_track_model_usage / _log_llm_call), so every streamed turn silently
bypassed metering. Two halves of the fix are pinned here:

1. The anthropic adapter emits a terminal LLMResponse carrying token usage
   even for a text-only stream (previously only when tool calls were present),
   so the service layer has usage to record.
2. StreamingMixin._record_streamed_usage records that usage via the same
   _track_model_usage / _log_llm_call calls the non-streaming path uses.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock

import pytest

from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
from kestrel_sovereign.llm.streaming import RoutingResolution, StreamingMixin
from tests.utils.anthropic_client import models_api


# --------------------------------------------------------------------------
# 1. Adapter: a text-only stream emits a terminal LLMResponse with usage
# --------------------------------------------------------------------------


class _FakeAnthropicStream:
    def __init__(self, events: List[Any]):
        self._events = events

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for ev in self._events:
            yield ev


def _ev(event_type: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **fields)


def _drive(adapter, events) -> List[Any]:
    fake_messages = MagicMock()
    fake_messages.stream = MagicMock(return_value=_FakeAnthropicStream(events))
    fake_client = SimpleNamespace(messages=fake_messages, models=models_api())
    items: List[Any] = []

    async def _run():
        async for item in adapter.get_streaming_response_with_tools(
            client=fake_client,
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            tools=None,
        ):
            items.append(item)

    asyncio.run(_run())
    return items


def test_text_only_stream_emits_terminal_llmresponse_with_usage():
    from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter

    events = [
        _ev(
            "message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=12,
                    cache_creation_input_tokens=101,
                    cache_read_input_tokens=202,
                )
            ),
        ),
        _ev("content_block_start", index=0, content_block=SimpleNamespace(type="text")),
        _ev("content_block_delta", index=0,
            delta=SimpleNamespace(type="text_delta", text="hello world")),
        _ev("content_block_stop", index=0),
        _ev("message_delta", usage=SimpleNamespace(output_tokens=7)),
    ]

    items = _drive(AnthropicAdapter(), events)

    # The visible text streamed as str chunks.
    assert "".join(i for i in items if isinstance(i, str)) == "hello world"

    # And a terminal LLMResponse carries the token usage — even with no tools.
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1, items
    resp = terminals[0]
    assert resp.input_tokens == 12
    assert resp.output_tokens == 7
    assert resp.cache_creation_input_tokens == 101
    assert resp.cache_read_input_tokens == 202
    assert not resp.tool_calls  # text-only: no tool calls


# --------------------------------------------------------------------------
# 2. Service: _record_streamed_usage meters from the terminal response
# --------------------------------------------------------------------------


class _FakeService(StreamingMixin):
    """Minimal StreamingMixin host with the recording sinks stubbed."""

    def __init__(self):
        self._track_model_usage = AsyncMock()
        self._log_llm_call = AsyncMock()
        self._disabled_routes = {}

    def _stamp_response_identity(self, response, *, model, provider, locality=None):
        """Stub for #1370 model/provider stamping."""
        pass

    def _maybe_disable_route(self, provider, exc, *, redact_content=False):
        """Stub for route disabling logic."""
        pass


def test_record_streamed_usage_meters_terminal_response():
    svc = _FakeService()
    resp = LLMResponse(
        content="hi",
        tool_calls=None,
        raw=None,
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
        cache_creation_input_tokens=40,
        cache_read_input_tokens=50,
    )

    asyncio.run(svc._record_streamed_usage(resp, "claude-x", "anthropic", duration_ms=42))

    svc._track_model_usage.assert_awaited_once()
    args, kwargs = svc._track_model_usage.await_args
    assert args[0] == "claude-x" and args[1] == "anthropic"
    assert kwargs.get("tokens") == 30  # input + output
    assert kwargs["cache_creation_input_tokens"] == 40
    assert kwargs["cache_read_input_tokens"] == 50

    svc._log_llm_call.assert_awaited_once()
    _, lk = svc._log_llm_call.await_args
    assert lk["provider"] == "anthropic" and lk["model"] == "claude-x"
    assert lk["input_tokens"] == 10 and lk["output_tokens"] == 20
    assert lk["success"] is True
    assert lk["metadata"] == {
        "streamed": True,
        "path": "stream_with_tool_detection",
    }
    assert lk["tools_used"] is False


def test_record_streamed_usage_ignores_non_llmresponse():
    svc = _FakeService()
    asyncio.run(svc._record_streamed_usage("just a string", "m", "p", duration_ms=1))
    svc._track_model_usage.assert_not_awaited()
    svc._log_llm_call.assert_not_awaited()


def test_record_streamed_usage_swallows_recording_errors():
    """A metering failure must never break the stream the user is consuming."""
    svc = _FakeService()
    svc._track_model_usage = AsyncMock(side_effect=RuntimeError("usage db down"))
    resp = LLMResponse(content="hi", tool_calls=None, raw=None,
                       input_tokens=1, output_tokens=2, total_tokens=3)
    # Must not raise.
    asyncio.run(svc._record_streamed_usage(resp, "m", "p", duration_ms=1))


# --------------------------------------------------------------------------
# 3. End-to-end: stream_with_tool_detection meters the terminal response once
# --------------------------------------------------------------------------


class _FakeStreamAdapter:
    async def get_streaming_response_with_tools(
        self, *, client, model, messages, tools, **kwargs
    ):
        yield "hello "
        yield "world"
        # A finished stream ends with its stop reason (#3552).
        yield attach_stop_reason(LLMResponse(
            content="hello world", tool_calls=None, raw=None,
            input_tokens=11, output_tokens=22, total_tokens=33,
        ), "end_turn")


class _RoutingService(StreamingMixin):
    """Minimal service that routes stream_with_tool_detection to a fake adapter."""

    def __init__(self, adapter):
        self._track_model_usage = AsyncMock()
        self._log_llm_call = AsyncMock()
        self._backend = None          # not REMOTE_GPU -> skip remote branch
        self._remote_client = None
        self._adapter = adapter
        self._disabled_routes = {}

    def _check_policy(self):
        pass

    @asynccontextmanager
    async def _remote_route_attempt(self, **_kwargs):
        yield None

    def resolve_provider_routing(self, **kwargs):
        providers = [{"name": "anthropic", "client": object(),
                      "adapter": self._adapter, "is_local": False}]
        meta = self._compute_route_authorization(**kwargs)
        return RoutingResolution(providers, "claude-x", meta)

    def _available_providers(self, providers=None):
        # Concrete model => the #2069 lazy-discovery warm-up is a no-op here.
        return [{"name": "anthropic", "model": "claude-x"}]

    discover_all_models = AsyncMock(return_value=[])

    def _check_model_tool_support(self, providers, tools, model_override):
        return tools

    def _resolve_concrete_model(self, target_model, provider, *, budgeted_plan_model=None):
        assert budgeted_plan_model is None
        return target_model

    def _stamp_response_identity(self, response, *, model, provider, locality=None):
        """Stub for #1370 model/provider stamping."""
        pass

    def _maybe_disable_route(self, provider, exc, *, redact_content=False):
        """Stub for route disabling logic."""
        pass


def test_stream_with_tool_detection_records_usage_exactly_once(monkeypatch):
    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _RoutingService(_FakeStreamAdapter())

    async def _run():
        items = []
        async for item in svc.stream_with_tool_detection(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "x"}}],
        ):
            items.append(item)
        return items

    items = asyncio.run(_run())

    # Visible text streamed; usage metered once from the terminal response.
    assert "".join(i for i in items if isinstance(i, str)) == "hello world"
    svc._track_model_usage.assert_awaited_once()
    svc._log_llm_call.assert_awaited_once()
    _, lk = svc._log_llm_call.await_args
    assert lk["input_tokens"] == 11 and lk["output_tokens"] == 22
    assert lk["metadata"] == {
        "streamed": True,
        "path": "stream_with_tool_detection",
    }


class _FakeStreamingAdapter:
    """Adapter exposing ``get_streaming_response`` (no-tools streaming path)."""

    def __init__(self, *, terminal=True):
        self.terminal = terminal

    async def get_streaming_response(self, *, client, model, messages, **kwargs):
        yield "ok"
        if self.terminal:
            yield LLMResponse()


class _AutoRoutingService(_RoutingService):
    """A ``_RoutingService`` whose route is seeded ``model="auto"`` until
    discovery resolves it, with a per-instance ``discover_all_models`` spy.

    Used to pin the #2069 WIRING: the streaming entry points must run the
    lazy discovery warm-up BEFORE routing. If an entry point is reverted to
    call ``resolve_provider_routing`` directly, ``discover_all_models`` is
    never awaited and the asserts below fail.
    """

    def __init__(self, adapter):
        super().__init__(adapter)
        self._auto_state = {"model": "auto"}

        async def _discover(use_cache: bool = True):
            self._auto_state["model"] = "claude-x"
            return []

        self.discover_all_models = AsyncMock(side_effect=_discover)

    def _available_providers(self, providers=None):
        return [{"name": "anthropic:api", "model": self._auto_state["model"]}]


def test_stream_with_tool_detection_warms_discovery_on_auto(monkeypatch):
    """#2069 wiring guard for the tool-detection path (what companion chat
    uses): a cold-cache ``auto`` route must trigger discovery before routing."""
    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _AutoRoutingService(_FakeStreamAdapter())

    async def _run():
        async for _ in svc.stream_with_tool_detection(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "x"}}],
        ):
            pass

    asyncio.run(_run())
    svc.discover_all_models.assert_awaited_once()


def test_get_streaming_response_warms_discovery_on_auto(monkeypatch):
    """#2069 wiring guard for the plain streaming path."""
    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _AutoRoutingService(_FakeStreamingAdapter())

    async def _run():
        async for _ in svc.get_streaming_response(
            system_prompt="s", user_prompt="hi",
        ):
            pass

    asyncio.run(_run())
    svc.discover_all_models.assert_awaited_once()


@pytest.mark.parametrize(
    ("entrypoint", "expected_path"),
    [
        ("get_streaming_response", "get_streaming_response"),
        ("generate_stream", "generate_stream"),
        ("stream_with_messages", "stream_with_messages"),
    ],
)
def test_plain_streaming_entrypoints_share_usage_bearing_leaf(
    monkeypatch, entrypoint, expected_path
):
    """Plain APIs hide the terminal response but finalize its usage once."""

    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _RoutingService(_FakeStreamAdapter())

    async def _run():
        if entrypoint == "get_streaming_response":
            stream = svc.get_streaming_response(
                system_prompt="system", user_prompt="hello"
            )
        elif entrypoint == "generate_stream":
            stream = svc.generate_stream(
                system_prompt="system", user_prompt="hello"
            )
        else:
            stream = svc.stream_with_messages(
                messages=[{"role": "user", "content": "hello"}]
            )
        return [item async for item in stream]

    items = asyncio.run(_run())

    assert items == ["hello ", "world"]
    svc._track_model_usage.assert_awaited_once_with(
        "claude-x", "anthropic", tokens=33
    )
    svc._log_llm_call.assert_awaited_once()
    logged = svc._log_llm_call.await_args.kwargs
    assert (logged["input_tokens"], logged["output_tokens"]) == (11, 22)
    assert logged["usage_available"] is True
    assert logged["metadata"] == {"streamed": True, "path": expected_path}


def test_basic_stream_records_unknown_usage_without_zero_token_tracking(monkeypatch):
    """Third-party basic streams are observable but never fake billable usage."""

    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _RoutingService(_FakeStreamingAdapter(terminal=False))

    async def _run():
        return [
            item
            async for item in svc.get_streaming_response(
                system_prompt="system", user_prompt="hello"
            )
        ]

    from kestrel_sovereign.llm.streaming import LLMStreamingError
    from kestrel_sovereign.llm.completion_protocol import GenerationProtocolError
    from kestrel_sovereign.llm.output_ceiling import incomplete_generation

    with pytest.raises(LLMStreamingError) as raised:
        asyncio.run(_run())
    assert isinstance(incomplete_generation(raised.value), GenerationProtocolError)
    svc._track_model_usage.assert_not_awaited()
    svc._log_llm_call.assert_awaited_once()
    logged = svc._log_llm_call.await_args.kwargs
    assert logged["success"] is False
    assert logged["input_tokens"] is None
    assert logged["output_tokens"] is None
    assert logged["usage_available"] is False
    assert logged["metadata"] == {
        "streamed": True,
        "path": "get_streaming_response",
        "usage_available": False,
    }


# --------------------------------------------------------------------------
# 4. Other adapters emit a terminal LLMResponse with usage too (#1684)
# --------------------------------------------------------------------------


class _FakeAsyncIter:
    """Wrap a list of chunks as an async iterator (what ``with_retry`` returns)."""

    def __init__(self, chunks: List[Any]):
        self._chunks = chunks

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for c in self._chunks:
            yield c


def _collect(agen) -> List[Any]:
    items: List[Any] = []

    async def _run():
        async for item in agen:
            items.append(item)

    asyncio.run(_run())
    return items


def test_openai_text_only_stream_emits_terminal_llmresponse_with_usage(monkeypatch):
    """The hoist out of `if tool_calls_accumulator` — OpenRouter inherits it
    via super() delegation, so this one test pins both."""
    from kestrel_sovereign.llm import openai_adapter as oa_mod
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter

    content_chunk = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            index=0,
            delta=SimpleNamespace(content="hello world", tool_calls=None),
            finish_reason=None,
        )],
    )
    usage_chunk = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=7,
            total_tokens=19,
            prompt_tokens_details=SimpleNamespace(
                cached_tokens=8,
                cache_write_tokens=2,
            ),
        ),
        choices=[],
    )

    async def fake_with_retry(fn, **kwargs):
        return _FakeAsyncIter([content_chunk, usage_chunk])

    monkeypatch.setattr(oa_mod, "with_retry", fake_with_retry)

    # `client.chat.completions.create` is evaluated to pass into with_retry
    # before the monkeypatched with_retry runs, so the attribute must exist.
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: None))
    )
    items = _collect(OpenAIAdapter().get_streaming_response_with_tools(
        client=fake_client,
        model="gpt-x",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
    ))

    assert "".join(i for i in items if isinstance(i, str)) == "hello world"
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1, items
    assert terminals[0].input_tokens == 2
    assert terminals[0].output_tokens == 7
    assert terminals[0].total_tokens == 9
    assert terminals[0].cache_creation_input_tokens == 2
    assert terminals[0].cache_read_input_tokens == 8
    assert not terminals[0].tool_calls


def test_vertex_text_stream_emits_terminal_llmresponse_with_usage(monkeypatch):
    from kestrel_sovereign.llm import vertex_adapter as vx_mod
    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    chunks = [
        SimpleNamespace(text="hello ", usage_metadata=None),
        SimpleNamespace(text="world", usage_metadata=None),
        SimpleNamespace(text="", usage_metadata=SimpleNamespace(
            prompt_token_count=5,
            candidates_token_count=3,
            total_token_count=8,
            cached_content_token_count=3,
        )),
    ]

    async def fake_with_retry(fn, **kwargs):
        return _FakeAsyncIter(chunks)

    monkeypatch.setattr(vx_mod, "with_retry", fake_with_retry)

    # `genai_client.aio.models.generate_content_stream` is evaluated to pass
    # into with_retry before the monkeypatch runs, so the chain must exist.
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **k: None))
    )

    # No-tools branch routes through _stream_with_usage and must forward the
    # terminal LLMResponse.
    items = _collect(VertexAIAdapter().get_streaming_response_with_tools(
        client=fake_client,
        model="gemini-x",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
    ))

    assert "".join(i for i in items if isinstance(i, str)) == "hello world"
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1, items
    assert terminals[0].input_tokens == 2
    assert terminals[0].output_tokens == 3
    assert terminals[0].total_tokens == 5
    assert terminals[0].cache_read_input_tokens == 3

    # Plain streaming retains the same terminal metadata as the tool-aware facade.
    text_items = _collect(VertexAIAdapter().get_streaming_response(
        client=fake_client,
        model="gemini-x",
        messages=[{"role": "user", "content": "hi"}],
    ))
    assert isinstance(text_items[-1], LLMResponse)
    assert (text_items[-1].input_tokens, text_items[-1].output_tokens) == (2, 3)
    assert "".join(i for i in text_items if isinstance(i, str)) == "hello world"


def test_vertex_nonstream_normalizes_cached_prompt_usage(monkeypatch):
    from kestrel_sovereign.llm import vertex_adapter as vx_mod
    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    raw_response = SimpleNamespace(
        candidates=[],
        text="hello",
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=4,
            total_token_count=15,
            cached_content_token_count=7,
        ),
    )

    async def fake_with_retry(fn, **kwargs):
        return raw_response

    monkeypatch.setattr(vx_mod, "with_retry", fake_with_retry)
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: None))
    )

    response = asyncio.run(VertexAIAdapter().get_response(
        client=fake_client,
        model="gemini-x",
        messages=[{"role": "user", "parts": [{"text": "hi"}]}],
    ))

    assert response.input_tokens == 4
    assert response.output_tokens == 4
    assert response.total_tokens == 8
    assert response.cache_read_input_tokens == 7


def test_vertex_usage_without_cache_telemetry_stays_inclusive():
    from kestrel_sovereign.llm.google_adapter import _normalized_google_genai_usage

    assert _normalized_google_genai_usage(SimpleNamespace(
        prompt_token_count=5,
        candidates_token_count=3,
        total_token_count=8,
    )) == (5, 3, 8, None)


def test_google_text_stream_emits_terminal_cache_usage():
    from kestrel_sovereign.llm.google_adapter import GoogleAdapter

    chunks = [
        SimpleNamespace(text="hello ", usage_metadata=None),
        SimpleNamespace(text="world", usage_metadata=None),
        SimpleNamespace(
            text="",
            usage_metadata=SimpleNamespace(
                prompt_token_count=11,
                candidates_token_count=4,
                total_token_count=15,
                cached_content_token_count=7,
            ),
        ),
    ]

    async def generate_content_stream(**kwargs):
        return _FakeAsyncIter(chunks)

    async def get(*, model):
        return SimpleNamespace(output_token_limit=65_536)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=generate_content_stream,
                get=get,
            )
        )
    )
    adapter = GoogleAdapter()

    items = _collect(adapter.get_streaming_response_with_tools(
        client=fake_client,
        model="gemini-x",
        messages=[{"role": "user", "parts": [{"text": "hi"}]}],
        tools=None,
    ))

    assert "".join(i for i in items if isinstance(i, str)) == "hello world"
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1
    assert terminals[0].input_tokens == 4
    assert terminals[0].output_tokens == 4
    assert terminals[0].total_tokens == 8
    assert terminals[0].cache_read_input_tokens == 7

    text_items = _collect(adapter.get_streaming_response(
        client=fake_client,
        model="gemini-x",
        messages=[{"role": "user", "parts": [{"text": "hi"}]}],
    ))
    assert isinstance(text_items[-1], LLMResponse)
    assert text_items[-1].cache_read_input_tokens == 7
    assert "".join(i for i in text_items if isinstance(i, str)) == "hello world"


def test_google_tool_fallback_forwards_probe_cache_usage():
    from kestrel_sovereign.llm.google_adapter import GoogleAdapter

    adapter = GoogleAdapter()
    adapter.get_response = AsyncMock(return_value=LLMResponse(
        content="text after probe",
        input_tokens=4,
        output_tokens=4,
        total_tokens=8,
        cache_read_input_tokens=7,
    ))

    items = _collect(adapter.get_streaming_response_with_tools(
        client=SimpleNamespace(),
        model="gemini-x",
        messages=[{"role": "user", "parts": [{"text": "hi"}]}],
        tools=[{"type": "function", "function": {"name": "x"}}],
    ))

    assert "text after probe" in [item for item in items if isinstance(item, str)]
    terminals = [item for item in items if isinstance(item, LLMResponse)]
    assert len(terminals) == 1
    assert terminals[0].cache_read_input_tokens == 7


def test_vertex_text_with_tools_path_emits_terminal_response(monkeypatch):
    """The common agent path: tools provided, model answers in text (no tool
    call). The non-streaming probe's usage must still reach the meter (#1684)."""
    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    adapter = VertexAIAdapter()
    probe = LLMResponse(content="just text", tool_calls=None, raw=None,
                        input_tokens=9, output_tokens=4, total_tokens=13)
    adapter.get_response = AsyncMock(return_value=probe)

    items = _collect(adapter.get_streaming_response_with_tools(
        client=SimpleNamespace(),
        model="gemini-x",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "x"}}],
    ))

    assert "just text" in [i for i in items if isinstance(i, str)]
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1
    assert terminals[0].input_tokens == 9 and terminals[0].output_tokens == 4


def test_ollama_text_stream_emits_terminal_llmresponse_with_usage(monkeypatch):
    pytest.importorskip("ollama")
    from kestrel_sovereign.llm import ollama_adapter as ol_mod
    from kestrel_sovereign.llm.ollama_adapter import OllamaAdapter

    # Ollama reports usage on the final (done) chunk.
    chunks = [
        {"message": {"content": "hello "}},
        {"message": {"content": "world"}},
        {"message": {"content": ""}, "prompt_eval_count": 14, "eval_count": 6},
    ]

    async def fake_with_retry(fn, **kwargs):
        return _FakeAsyncIter(chunks)

    monkeypatch.setattr(ol_mod, "with_retry", fake_with_retry)
    monkeypatch.setattr(ol_mod, "OLLAMA_AVAILABLE", True)

    # `client.chat` is evaluated to pass into with_retry before the
    # monkeypatch runs, so the attribute must exist.
    fake_client = SimpleNamespace(chat=lambda **k: None)
    items = _collect(OllamaAdapter().get_streaming_response_with_tools(
        client=fake_client,
        model="llama-x",
        messages=[{"role": "user", "content": "hi"}],
        tools=None,
    ))

    assert "".join(i for i in items if isinstance(i, str)) == "hello world"
    terminals = [i for i in items if isinstance(i, LLMResponse)]
    assert len(terminals) == 1, items
    assert terminals[0].input_tokens == 14
    assert terminals[0].output_tokens == 6


# --------------------------------------------------------------------------
# 5. Partial-abort flush: usage_sink meters an aborted stream (#1684)
# --------------------------------------------------------------------------


def test_record_streamed_usage_tags_partial_abort():
    svc = _FakeService()
    resp = LLMResponse(content=None, tool_calls=None, raw=None,
                       input_tokens=100, output_tokens=5, total_tokens=105)
    asyncio.run(svc._record_streamed_usage(
        resp, "claude-x", "anthropic", duration_ms=9, partial=True))
    _, lk = svc._log_llm_call.await_args
    assert lk["metadata"] == {
        "streamed": True,
        "path": "stream_with_tool_detection",
        "partial_abort": True,
    }
    assert lk["input_tokens"] == 100 and lk["output_tokens"] == 5


def test_anthropic_populates_usage_sink_as_events_arrive():
    """The sink lets the service flush partial usage if the stream aborts
    before the terminal response."""
    from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter

    assert AnthropicAdapter.supports_partial_usage_flush is True

    events = [
        _ev(
            "message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=42,
                    cache_creation_input_tokens=88,
                    cache_read_input_tokens=99,
                )
            ),
        ),
        _ev("message_delta", usage=SimpleNamespace(output_tokens=8)),
    ]
    sink: dict = {}
    fake_messages = MagicMock()
    fake_messages.stream = MagicMock(return_value=_FakeAnthropicStream(events))
    fake_client = SimpleNamespace(messages=fake_messages, models=models_api())

    async def _run():
        async for _ in AnthropicAdapter().get_streaming_response_with_tools(
            client=fake_client,
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "hi"}],
            tools=None,
            usage_sink=sink,
        ):
            pass

    asyncio.run(_run())
    assert sink == {
        "input_tokens": 42,
        "output_tokens": 8,
        "cache_creation_input_tokens": 88,
        "cache_read_input_tokens": 99,
    }


class _AbortingAdapter:
    """Populates usage_sink mid-stream, then aborts before the terminal."""

    supports_partial_usage_flush = True

    async def get_streaming_response_with_tools(
        self, *, client, model, messages, tools, **kwargs
    ):
        sink = kwargs.get("usage_sink")
        yield "partial "
        if sink is not None:
            sink["input_tokens"] = 100
            sink["output_tokens"] = 3
            sink["cache_creation_input_tokens"] = 17
            sink["cache_read_input_tokens"] = 83
        raise asyncio.CancelledError()


def test_stream_with_tool_detection_flushes_partial_on_abort(monkeypatch):
    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )
    svc = _RoutingService(_AbortingAdapter())

    async def _run():
        with pytest.raises(asyncio.CancelledError):
            async for _ in svc.stream_with_tool_detection(
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "x"}}],
            ):
                pass

    asyncio.run(_run())

    # The aborted stream still recorded the partial usage the provider billed.
    svc._track_model_usage.assert_awaited_once_with(
        "claude-x",
        "anthropic",
        tokens=103,
        cache_creation_input_tokens=17,
        cache_read_input_tokens=83,
    )
    svc._log_llm_call.assert_awaited_once()
    _, lk = svc._log_llm_call.await_args
    assert lk["input_tokens"] == 100 and lk["output_tokens"] == 3
    assert lk["cache_creation_input_tokens"] == 17
    assert lk["cache_read_input_tokens"] == 83
    assert lk["metadata"] == {
        "streamed": True,
        "path": "stream_with_tool_detection",
        "partial_abort": True,
    }


def test_non_flushing_adapter_records_nothing_on_abort(monkeypatch):
    """Adapters without incremental usage leave the sink empty, so an abort
    records nothing (there is nothing to record) — no spurious zero rows."""
    monkeypatch.setattr(
        "kestrel_sovereign.llm.streaming.provider_cache_body", lambda provider: None
    )

    class _NoSinkAbort:
        # no supports_partial_usage_flush -> service won't pass a sink
        async def get_streaming_response_with_tools(
            self, *, client, model, messages, tools, **kwargs
        ):
            assert "usage_sink" not in kwargs
            yield "partial "
            raise asyncio.CancelledError()

    svc = _RoutingService(_NoSinkAbort())

    async def _run():
        with pytest.raises(asyncio.CancelledError):
            async for _ in svc.stream_with_tool_detection(
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "x"}}],
            ):
                pass

    asyncio.run(_run())
    svc._track_model_usage.assert_not_awaited()
    svc._log_llm_call.assert_not_awaited()
