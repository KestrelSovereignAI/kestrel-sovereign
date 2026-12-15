"""Eager vision (#1662 PR B) — pasted/dropped images folded into the model turn.

Covers the three layers the dispatch crosses:
  * base-adapter ``attach_images_to_last_user_message`` / ``_extract_user_text``
    (provider-native injection, delegated to each adapter's ``create_messages``);
  * the LLM service ``_apply_eager_vision`` capability gate (inject for a
    vision model, warn-and-pass-through for a blind one — no silent drop);
  * the agent ``_resolve_eager_images`` (only *inline* images resolve to bytes).
"""
import base64
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

# Smallest valid image: a 1x1 transparent PNG (so process_images/PIL accept it).
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4"
    "2mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


# --- base adapter text extraction -------------------------------------------

def test_extract_user_text_handles_all_shapes():
    from kestrel_sovereign.llm.adapter import LLMAdapter
    f = LLMAdapter._extract_user_text
    assert f({"role": "user", "content": "hi"}) == "hi"
    assert f({"role": "user", "content": ""}) is None
    assert f({"role": "user", "content": [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {}},
        {"type": "text", "text": "b"},
    ]}) == "a\nb"
    # Gemini "parts" shape
    assert f({"role": "user", "parts": [{"text": "x"}, {"inline_data": {}}]}) == "x"
    assert f({"role": "user", "content": []}) is None


# --- provider-native injection shapes ---------------------------------------

def test_openai_adapter_injects_image_url_block():
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    a = OpenAIAdapter()
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "what is this?"}]
    out = a.attach_images_to_last_user_message(msgs, [_PNG])
    # system untouched; last user becomes a multimodal content list.
    assert out[0] == {"role": "system", "content": "sys"}
    content = out[1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # Input not mutated (a fresh list is returned).
    assert msgs[1]["content"] == "what is this?"


def test_anthropic_adapter_injects_content_block():
    from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
    a = AnthropicAdapter()
    out = a.attach_images_to_last_user_message(
        [{"role": "user", "content": "look"}], [_PNG])
    content = out[0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["type"] == "image"
    assert content[1]["source"]["type"] == "base64"
    assert content[1]["source"]["media_type"] == "image/png"
    assert content[1]["source"]["data"]


def test_ollama_adapter_injects_images_key():
    from kestrel_sovereign.llm.ollama_adapter import OllamaAdapter
    a = OllamaAdapter()
    out = a.attach_images_to_last_user_message(
        [{"role": "user", "content": "see"}], [_PNG])
    # Ollama keeps content a string; images ride a separate key.
    assert out[0]["content"] == "see"
    assert isinstance(out[0].get("images"), list) and out[0]["images"]
    # No stale OpenAI-style content list left behind.
    assert not isinstance(out[0]["content"], list)


def test_attach_targets_last_user_turn_only():
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    a = OpenAIAdapter()
    msgs = [{"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"}]
    out = a.attach_images_to_last_user_message(msgs, [_PNG])
    assert out[0]["content"] == "first"            # earlier user untouched
    assert isinstance(out[2]["content"], list)      # only the last user folded
    assert any(p.get("type") == "image_url" for p in out[2]["content"])


def test_attach_noop_without_images():
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    a = OpenAIAdapter()
    msgs = [{"role": "user", "content": "hi"}]
    assert a.attach_images_to_last_user_message(msgs, None) is msgs
    assert a.attach_images_to_last_user_message(msgs, []) is msgs


def test_google_adapter_injects_inline_data_parts():
    # The only adapter whose native shape is Gemini "parts"/"inline_data".
    from kestrel_sovereign.llm.google_adapter import GoogleAdapter
    a = GoogleAdapter()
    out = a.attach_images_to_last_user_message(
        [{"role": "user", "content": "see"}], [_PNG])
    parts = out[0]["parts"]
    assert parts[0] == {"text": "see"}
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert parts[1]["inline_data"]["data"]
    # The original string `content` key must not linger beside the new parts.
    assert "content" not in out[0]


def test_attach_skips_tool_result_turn_and_welds_to_prompt():
    # In a post-tool continuation the last user turn is a tool_result; the
    # image must weld to the genuine prompt above it, not the tool plumbing.
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    a = OpenAIAdapter()
    msgs = [
        {"role": "user", "content": "what is in this image?"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "t1", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "42"}]},
    ]
    out = a.attach_images_to_last_user_message(msgs, [_PNG])
    # tool_result turn untouched
    assert out[2]["content"][0]["type"] == "tool_result"
    # image welded to the genuine prompt turn
    assert out[0]["content"][0] == {"type": "text", "text": "what is in this image?"}
    assert any(p.get("type") == "image_url" for p in out[0]["content"])


class _VisionNoHelperAdapter:
    """Vision-capable but missing the fold helper (a third-party SDK-base
    adapter that subclasses kestrel_sdk directly)."""
    def provider_capabilities(self):
        return MagicMock(supports_vision=True)


def test_apply_eager_vision_errors_when_vision_adapter_lacks_helper(caplog):
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    msgs = [{"role": "user", "content": "x"}]
    with caplog.at_level(logging.ERROR):
        out = svc._apply_eager_vision(
            _VisionNoHelperAdapter(), msgs, [b"i"], "thirdparty", "m")
    # Not mislabelled as blind: distinct "cannot fold images" error, unchanged.
    assert out is msgs
    assert "cannot fold images" in caplog.text


# --- agent eager-image resolution bounds ------------------------------------

@pytest.mark.asyncio
async def test_resolve_eager_images_caps_count():
    from kestrel_sovereign.agent.streaming import _MAX_EAGER_IMAGES, StreamingMixin
    agent = MagicMock()
    agent.storage.retrieve_file = AsyncMock(return_value=_PNG)
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    atts = [{"hash": f"{i:064x}", "kind": "image", "inline": True}
            for i in range(_MAX_EAGER_IMAGES + 3)]
    out = await resolve(atts)
    assert len(out) == _MAX_EAGER_IMAGES


@pytest.mark.asyncio
async def test_resolve_eager_images_skips_oversized():
    from kestrel_sovereign.agent.streaming import _MAX_EAGER_IMAGE_BYTES, StreamingMixin
    agent = MagicMock()
    agent.storage.retrieve_file = AsyncMock(
        return_value=b"x" * (_MAX_EAGER_IMAGE_BYTES + 1))
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    out = await resolve([{"hash": "a" * 64, "kind": "image", "inline": True}])
    assert out == []


# --- service-layer capability gate ------------------------------------------

class _VisionAdapter:
    def provider_capabilities(self):
        return MagicMock(supports_vision=True)

    def attach_images_to_last_user_message(self, messages, images):
        return messages + [{"injected": len(images)}]


class _BlindAdapter:
    def provider_capabilities(self):
        return MagicMock(supports_vision=False)

    def attach_images_to_last_user_message(self, messages, images):
        raise AssertionError("must not inject into a non-vision adapter")


def test_apply_eager_vision_injects_for_vision_adapter():
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    msgs = [{"role": "user", "content": "x"}]
    out = svc._apply_eager_vision(_VisionAdapter(), msgs, [b"img"], "openai", "gpt-4o")
    assert out[-1] == {"injected": 1}


def test_apply_eager_vision_warns_and_passes_through_for_blind_adapter(caplog):
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    msgs = [{"role": "user", "content": "x"}]
    with caplog.at_level(logging.WARNING):
        out = svc._apply_eager_vision(_BlindAdapter(), msgs, [b"img"], "codex", "gpt-5")
    # The image is NOT silently mangled into a request the model rejects;
    # the messages pass through untouched and the log says why.
    assert out is msgs
    assert "not vision-capable" in caplog.text


def test_apply_eager_vision_noop_without_images():
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    msgs = [{"role": "user", "content": "x"}]
    assert svc._apply_eager_vision(_BlindAdapter(), msgs, None, "codex", "gpt-5") is msgs


def test_apply_eager_vision_respects_model_level_capability(monkeypatch, caplog):
    """A vision-capable adapter family (OpenAI/Ollama/...) running a concrete
    model discovery knows is text-only must NOT get images — warn, pass through."""
    from types import SimpleNamespace

    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    adapter = OpenAIAdapter()  # adapter-family supports_vision is True
    # Realistic shapes: route key is "vendor:route"; ModelInfo.provider is bare.
    cache = SimpleNamespace(get_any=lambda: [
        SimpleNamespace(id="text-only-x", provider="openai", supports_vision=False)])
    monkeypatch.setattr(
        "kestrel_sovereign.llm.model_cache.get_shared_model_cache", lambda: cache)
    msgs = [{"role": "user", "content": "hi"}]
    with caplog.at_level(logging.WARNING):
        out = svc._apply_eager_vision(adapter, msgs, [b"img"], "openai:api", "text-only-x")
    assert out is msgs
    assert "not vision-capable" in caplog.text


def test_apply_eager_vision_model_known_vision_folds(monkeypatch):
    """When discovery confirms the concrete model is vision-capable, fold it."""
    from types import SimpleNamespace

    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    from kestrel_sovereign.llm.streaming import StreamingMixin
    svc = StreamingMixin.__new__(StreamingMixin)
    adapter = OpenAIAdapter()
    cache = SimpleNamespace(get_any=lambda: [
        SimpleNamespace(id="gpt-4o", provider="openai", supports_vision=True)])
    monkeypatch.setattr(
        "kestrel_sovereign.llm.model_cache.get_shared_model_cache", lambda: cache)
    out = svc._apply_eager_vision(
        adapter, [{"role": "user", "content": "x"}], [_PNG], "openai", "gpt-4o")
    assert isinstance(out[0]["content"], list)
    assert any(p.get("type") == "image_url" for p in out[0]["content"])


@pytest.mark.asyncio
async def test_unvalidated_remote_client_is_never_used_for_image_turn(monkeypatch):
    """A stale client without an SDK lease cannot bypass normal routing."""
    from kestrel_sovereign.llm.adapter import LLMResponse
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
    from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
    from kestrel_sovereign.llm.remote_backend import BackendType
    from kestrel_sovereign.llm.service import LLMService

    svc = LLMService()
    # Constructing a real LLMService loads the on-disk discovery cache into the
    # process-wide singleton. This test relies on gpt-4o being treated as
    # vision-capable (empty cache → permissive); a disk cache written by an
    # earlier test (real discovery) could mark it text-only. Clear post-
    # construction so vision capability is deterministic regardless of order.
    from kestrel_sovereign.llm.model_cache import get_shared_model_cache
    get_shared_model_cache().clear()
    svc._backend = BackendType.REMOTE_GPU
    svc._remote_client = object()
    monkeypatch.setattr(svc, "_remote_first_allowed", lambda *a, **k: True)
    monkeypatch.setattr(svc, "_check_policy", lambda *a, **k: None)
    # Neutralize the #2069 lazy-discovery warm-up: this test drives a real
    # LLMService whose seeded routes are model="auto", so the streaming path
    # would otherwise run REAL discovery — pointless here (the test mocks
    # routing) and it pollutes the process-wide shared model cache, flipping
    # gpt-4o's vision capability for this test AND leaking to sibling tests.
    monkeypatch.setattr(svc, "_ensure_models_discovered", AsyncMock())
    monkeypatch.setattr(svc, "_record_streamed_usage", AsyncMock())
    monkeypatch.setattr(svc, "_check_model_tool_support", lambda providers, tools, mo: tools)
    def resolve_model(target_model, provider, *, budgeted_plan_model=None):
        assert budgeted_plan_model is None
        return "gpt-4o"

    monkeypatch.setattr(svc, "_resolve_concrete_model", resolve_model)
    monkeypatch.setattr("kestrel_sovereign.llm.streaming.provider_cache_body", lambda p: None)

    remote_called = {"n": 0}

    class _Remote:
        async def get_streaming_response_with_tools(self, **kw):
            remote_called["n"] += 1
            if False:  # pragma: no cover - never yields
                yield

    svc._remote_adapter = _Remote()

    normal = {"n": 0, "messages": None}
    adapter = OpenAIAdapter()

    async def _fake_stream(**kw):
        normal["n"] += 1
        normal["messages"] = kw["messages"]
        # A finished response: the generation gate needs its stop reason.
        yield attach_stop_reason(LLMResponse(content="ok", tool_calls=[]), "stop")

    adapter.get_streaming_response_with_tools = _fake_stream
    provider = {"name": "openai:api", "vendor": "openai", "adapter": adapter,
                "client": MagicMock()}
    from kestrel_sovereign.llm.streaming import RoutingResolution
    monkeypatch.setattr(
        svc, "resolve_provider_routing",
        lambda **k: RoutingResolution(
            [provider], "gpt-4o", svc._compute_route_authorization(**k)
        ),
    )

    _ = [x async for x in svc.stream_with_tool_detection(
        messages=[{"role": "user", "content": "what is this?"}], images=[_PNG])]

    assert remote_called["n"] == 0     # remote-GPU shortcut skipped
    assert normal["n"] == 1            # normal routing handled the turn
    folded_user = normal["messages"][-1]
    assert isinstance(folded_user["content"], list)
    assert any(p.get("type") == "image_url" for p in folded_user["content"])


# --- agent eager-image resolution -------------------------------------------

@pytest.mark.asyncio
async def test_resolve_eager_images_resolves_inline_images_only():
    from kestrel_sovereign.agent.streaming import StreamingMixin
    agent = MagicMock()
    agent.storage.retrieve_file = AsyncMock(return_value=_PNG)
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    h1, h2, h3 = "a" * 64, "b" * 64, "c" * 64
    out = await resolve([
        {"hash": h1, "kind": "image", "inline": True},      # eager → resolved
        {"hash": h2, "kind": "image", "inline": False},     # lazy image → skipped
        {"hash": h3, "kind": "document", "inline": True},   # document → skipped
    ])
    assert out == [_PNG]
    agent.storage.retrieve_file.assert_awaited_once_with(h1)


@pytest.mark.asyncio
async def test_resolve_eager_images_skips_non_image_bytes():
    """Even if a ref is marked inline image, bytes that aren't a real image
    (e.g. a tampered ref pointing at a PDF) must be skipped, not shipped."""
    from kestrel_sovereign.agent.streaming import StreamingMixin
    agent = MagicMock()
    agent.storage.retrieve_file = AsyncMock(return_value=b"%PDF-1.4 not an image")
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    out = await resolve([{"hash": "a" * 64, "kind": "image", "inline": True}])
    assert out == []


@pytest.mark.asyncio
async def test_resolve_eager_images_skips_missing_bytes():
    from kestrel_sovereign.agent.streaming import StreamingMixin
    agent = MagicMock()
    agent.storage.retrieve_file = AsyncMock(return_value=None)  # bytes gone
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    out = await resolve([{"hash": "a" * 64, "kind": "image", "inline": True}])
    assert out == []


@pytest.mark.asyncio
async def test_resolve_eager_images_empty_and_no_storage():
    from kestrel_sovereign.agent.streaming import StreamingMixin
    agent = MagicMock()
    resolve = StreamingMixin._resolve_eager_images.__get__(agent)
    assert await resolve(None) == []
    assert await resolve([]) == []
    # An agent with no storage facade resolves to nothing (no crash).
    agent2 = MagicMock(spec=[])
    resolve2 = StreamingMixin._resolve_eager_images.__get__(agent2)
    assert await resolve2(
        [{"hash": "a" * 64, "kind": "image", "inline": True}]) == []


# --- sanitizer inline flag --------------------------------------------------

def test_sanitize_attachments_inline_flag():
    from kestrel_sovereign.endpoints.agent import _sanitize_attachments
    h = "d" * 64
    out = _sanitize_attachments([
        {"hash": h, "kind": "image", "mime": "image/png", "inline": True},
        {"hash": h, "kind": "image", "inline": False},
        {"hash": h, "kind": "document", "inline": True},   # docs can't ride inline
        {"hash": h, "kind": "image", "inline": True},      # image but NO mime
        {"hash": h, "kind": "image", "mime": "application/pdf", "inline": True},  # non-image mime
    ])
    assert out[0]["inline"] is True
    assert out[1]["inline"] is False
    assert out[2]["inline"] is False
    assert out[3]["inline"] is False    # missing mime → not inline
    assert out[4]["inline"] is False    # non-image mime → not inline
