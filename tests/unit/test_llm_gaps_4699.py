"""#4699 items 2 and 4: two gaps under the visual inference attribution trail.

Item 2: under ``redact_content`` every content column of the durable
``llm_calls`` row is blanked to a length-tagged marker. The system prompt was
the one column left raw, and the store keeps its first characters as
``system_prompt_preview``. No caller found today sends a private system prompt
with the flag set (the audit call's is fixed text; channel and agent turns go
through messages, which write no previews), but the flag's promise does not
depend on what the caller sends.

Item 4: discovery's per-model vision flag is evidence only from the route's
own vendor. A catalog entry that names no provider used to match every route,
so a model ID shared across vendors could be admitted for images on metadata
no vendor of this route gave.

Each wiring case drives the real ``LLMService`` entry into a real SQLite
observability store, or the real image gate, rather than the helper alone.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.a2a.stores import ObservabilityStore
from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
from kestrel_sovereign.llm.service import (
    LLMService,
    LLMServiceError,
    _redacted_content_marker,
)
from kestrel_sovereign.llm.streaming import StreamingMixin
from kestrel_sovereign.storage.db import SQLiteBackend

ROUTE = "ollama:local"
MODEL = "kestrel-gaps-4699:1b"
SYSTEM = "PRIVATE SYSTEM CONTEXT: the user's employer is Example Corp"
USER = "where do I work?"
REFUSAL = "selected route cannot transport this visual observation"


class _Route:
    async def get_response(self, **kwargs: Any) -> LLMResponse:
        return attach_stop_reason(
            LLMResponse(content="ok", input_tokens=3, output_tokens=1, total_tokens=4),
            "stop",
        )


@pytest.fixture
async def store(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "observability.db"))
    await backend.connect()
    observability = ObservabilityStore(backend)
    await observability.initialize()
    try:
        yield observability
    finally:
        await observability.close()


@pytest.fixture
def service(monkeypatch, store):
    llm = LLMService()
    monkeypatch.setattr(llm, "_ensure_models_discovered", AsyncMock())
    monkeypatch.setattr(llm, "_mandate_preference", {})
    monkeypatch.setattr(llm, "config", {"route_priority": [ROUTE]})
    monkeypatch.setattr(llm, "_record_model_usage", AsyncMock())
    monkeypatch.setattr(llm, "providers", [{
        "name": ROUTE, "vendor": "ollama", "route": "local",
        "client": AsyncMock(), "adapter": _Route(), "model": MODEL,
        "is_cloud": False, "is_local": True, "base_url": None,
        "selection_hints": [],
    }])
    llm._observability_store = store
    return llm


async def _only_row(store):
    calls = await store.query_llm_calls()
    assert len(calls) == 1, [(call.provider, call.success) for call in calls]
    return calls[0]


# ---------------------------------------------------------------- item 2


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["get_response", "generate"])
async def test_redacted_call_writes_no_system_prompt_text(service, store, entry):
    context = LLMInvocationContext(session_id="s", redact_content=True)
    await getattr(service, entry)(
        system_prompt=SYSTEM, user_prompt=USER, invocation_context=context,
    )

    row = await _only_row(store)
    assert row.metadata.get("content_redacted") is True
    for column in (row.system_prompt_preview, row.user_prompt_preview):
        assert "Example Corp" not in (column or "")
        assert "PRIVATE" not in (column or "")
    # The same length-tagged marker every other content column carries.
    assert row.system_prompt_preview == _redacted_content_marker(SYSTEM)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["get_response", "generate"])
async def test_unredacted_call_keeps_the_system_prompt_preview(service, store, entry):
    await getattr(service, entry)(
        system_prompt=SYSTEM, user_prompt=USER,
        invocation_context=LLMInvocationContext(session_id="s"),
    )

    row = await _only_row(store)
    assert row.system_prompt_preview == SYSTEM[: len(row.system_prompt_preview)]
    assert "Example Corp" in row.system_prompt_preview
    assert row.metadata.get("content_redacted") is None


# ---------------------------------------------------------------- item 4


def _catalog(monkeypatch, *entries: dict) -> None:
    cache = SimpleNamespace(get_any=lambda: [SimpleNamespace(**e) for e in entries])
    monkeypatch.setattr(
        "kestrel_sovereign.llm.model_cache.get_shared_model_cache", lambda: cache)


def _vision(route: str, model: str) -> Optional[bool]:
    return StreamingMixin._discovered_model_supports_vision(route, model)


def test_provider_less_entry_is_no_evidence_for_any_vendor(monkeypatch):
    _catalog(monkeypatch, {"id": "shared-7b", "provider": None, "supports_vision": True})
    assert _vision("openai:api", "shared-7b") is None
    assert _vision("ollama:local", "shared-7b") is None


def test_two_vendors_sharing_an_id_each_answer_for_their_own_routes(monkeypatch):
    # The provider-less entry comes first, so a first-match lookup that still
    # accepted it would answer for both vendors from it.
    _catalog(
        monkeypatch,
        # Another model of the same vendor says nothing about this one.
        {"id": "other-7b", "provider": "openai", "supports_vision": True},
        {"id": "shared-7b", "provider": None, "supports_vision": True},
        {"id": "shared-7b", "provider": "anthropic", "supports_vision": True},
        {"id": "shared-7b", "provider": "openai", "supports_vision": False},
    )
    assert _vision("openai:api", "shared-7b") is False
    assert _vision("anthropic:api", "shared-7b") is True
    # A route named exactly like the entry's provider still matches.
    assert _vision("openai", "shared-7b") is False
    assert _vision("ollama:local", "shared-7b") is None


def test_strict_image_gate_refuses_on_a_provider_less_vision_claim(monkeypatch):
    """The strict gate needs discovered vision for this route's vendor; a
    provider-less entry that claims vision does not supply it."""
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter

    _catalog(monkeypatch, {"id": "shared-7b", "provider": None, "supports_vision": True})
    svc = LLMService.__new__(LLMService)
    messages = [{"role": "user", "content": "what is on screen?"}]
    with pytest.raises(LLMServiceError, match=REFUSAL):
        svc._required_image_messages(
            OpenAIAdapter(), messages, [b"\x89PNG\r\n\x1a\n"], "openai:api", "shared-7b",
        )


def test_eager_vision_ignores_a_provider_less_text_only_entry(monkeypatch):
    """Without the vendor's own entry the model is uncatalogued for this route,
    so the adapter family decides, as for any model discovery has not seen."""
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter

    _catalog(monkeypatch, {"id": "shared-7b", "provider": None, "supports_vision": False})
    svc = StreamingMixin.__new__(StreamingMixin)
    assert svc._turn_can_see_images(OpenAIAdapter(), "openai:api", "shared-7b") is True


def test_route_qualified_entry_answers_only_for_its_own_route(monkeypatch):
    """An external adapter's catalog may name the full route it registered
    (``ModelInfo.provider`` is "the name as registered in the framework").
    That entry speaks for its route, not for the vendor's other routes."""
    _catalog(monkeypatch, {"id": "plan-model", "provider": "openai:plan", "supports_vision": True})
    assert _vision("openai:plan", "plan-model") is True
    assert _vision("openai:api", "plan-model") is None
