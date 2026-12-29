"""A managed inference lease sees a turn's images on the streaming path (#4583).

``stream_with_tool_detection`` admits an image turn onto an active lease only
when the lease advertises ``vision``. Once admitted, the image has to reach the
lease the way it reaches every other route: through the turn's own attempt
formatter and per-attempt budget when the turn has one, otherwise folded into
the human request. Before #4583 the lease branch dropped it silently, while
the non-streaming lease branch already carried it.

These tests drive the real ``LLMService`` lease route, the real
OpenAI-compatible image formatter (the lease route's adapter) and, where a
turn formatter is used, the real ``TurnPrompt.prepare``. Only the wire call
is replaced, by a recorder. No network, provider, credentials or host
configuration are involved.
"""

from __future__ import annotations

import copy
import io
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from kestrel_sdk.llm import (
    InferenceLease,
    InferenceLeaseState,
    InferencePrivacy,
    InferenceRoute,
)
from PIL import Image
from pydantic import SecretStr

from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.error_handling import LLMError
from kestrel_sovereign.llm.image_utils import (
    IMAGE_CONTEXT_RESERVE,
    project_image_budget,
)
from kestrel_sovereign.llm.model_cache import get_shared_model_cache
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.output_ceiling import attach_stop_reason
from kestrel_sovereign.llm.remote_backend import REMOTE_ROUTE_NAME
from kestrel_sovereign.llm.service import LLMService, LLMServiceError
from kestrel_sovereign.llm.streaming import PromptAttempt

LEASE_MODEL = "lease-vision-model"
WITH_VISION = ("chat", "streaming", "tools", "vision")
WITHOUT_VISION = ("chat", "streaming", "tools")
QUESTION = "What does the attached screenshot show?"


def _noise_png(side: int = 256) -> bytes:
    """A valid, incompressible PNG: its base64 is far larger than any window here."""
    image = Image.frombytes("RGB", (side, side), os.urandom(side * side * 3))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


PNG = _noise_png()


class _RecordingLeaseAdapter(OpenAIAdapter):
    """The lease route's real adapter, with only the wire call replaced."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[list[dict[str, Any]]] = []

    async def get_streaming_response_with_tools(self, *, messages, **_kwargs):
        self.sent.append(copy.deepcopy(list(messages)))
        yield "seen"
        yield attach_stop_reason(
            LLMResponse(content="seen", input_tokens=1, output_tokens=1), "stop",
        )


class _CloudRoute:
    """An unrelated configured route. A lease-bound turn must never reach it."""

    def __init__(self) -> None:
        self.calls = 0
        adapter = Mock()
        adapter.get_response = self._called
        adapter.get_streaming_response_with_tools = self._called
        self.provider = {
            "name": "openai:api", "vendor": "openai", "route": "api",
            "client": AsyncMock(), "adapter": adapter, "model": "cloud-model",
            "is_cloud": True, "is_local": False, "base_url": None, "capabilities": {},
        }

    def _called(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("a lease-bound turn reached an unrelated route")


class _LeaseClient:
    async def close(self) -> None:
        pass


def _lease() -> InferenceLease:
    now = datetime.now(UTC)
    return InferenceLease(
        lease_id="lease-4583",
        quote_id="quote-4583",
        request_id="request-4583",
        owner_id="agent-4583",
        provider_name="synthetic",
        state=InferenceLeaseState.READY,
        model=LEASE_MODEL,
        runtime="ollama",
        privacy=InferencePrivacy.AUTHENTICATED_ENDPOINT,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(minutes=10),
        hourly_cost_usd=Decimal("0.50"),
        estimated_total_cost_usd=Decimal("0.10"),
        route=InferenceRoute(
            endpoint=SecretStr("https://lease.invalid/v1"),
            model=LEASE_MODEL,
            api_key=SecretStr("synthetic-route-key"),
        ),
    )


@pytest.fixture(autouse=True)
def _cold_model_cache():
    """Discovery knows nothing: the lease's own advertisement decides vision."""
    cache = get_shared_model_cache()
    cache.clear()
    yield
    cache.clear()


@pytest.fixture
async def lease_service(monkeypatch):
    """A real ``LLMService`` with one unrelated cloud route and an activatable lease."""
    registry = Mock()
    registry.initialize_providers = Mock(return_value=[])
    registry.get_providers_with_pattern = Mock(return_value=[])
    registry.get_local_providers = Mock(return_value=[])
    with patch(
        "kestrel_sovereign.llm.service.load_section",
        return_value={"route_priority": ["openai:api"]},
    ), patch(
        "kestrel_sovereign.llm.service.load_config",
        return_value={"defaults": {}, "mandates": {}},
    ), patch("kestrel_sovereign.llm.service.ProviderRegistry", return_value=registry):
        service = LLMService()
    service._usage_db = None
    service._db_initialized = False
    service._usage_database_url = None
    service._db_backend = "sqlite"
    cloud = _CloudRoute()
    service.providers = [cloud.provider]
    monkeypatch.setattr(
        "kestrel_sovereign.llm.remote_backend.openai.AsyncOpenAI",
        lambda **_kwargs: _LeaseClient(),
    )
    touched: list[str] = []

    async def activate(capabilities, lease=None):
        async def touch(lease_id):
            touched.append(lease_id)
            return service._remote_lease

        await service.activate_inference_lease(
            lease or _lease(), capabilities=capabilities, touch_lease=touch,
        )
        adapter = _RecordingLeaseAdapter()
        service._remote_adapter = adapter
        return adapter

    try:
        yield SimpleNamespace(service=service, cloud=cloud, touched=touched, activate=activate)
    finally:
        if service._remote_lease is not None:
            await service.deactivate_inference_lease(service._remote_lease.lease_id)
        await service.close()


def _turn(continuation: bool) -> list[dict[str, Any]]:
    """The initial turn, or a streamed continuation after one tool round."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Governing instructions"},
        {"role": "user", "content": QUESTION},
    ]
    if continuation:
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "call-1", "content": "tool output"},
        ]
    return messages


def _image_parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [part for part in content if isinstance(part, dict) and part.get("type") == "image_url"]


def _assert_image_once_on_the_human_request(sent: list[dict[str, Any]], human_index: int) -> None:
    carriers = [index for index, message in enumerate(sent) if _image_parts(message)]
    assert carriers == [human_index], f"image carried by messages {carriers}"
    human = sent[human_index]
    assert human["role"] == "user"
    [part] = _image_parts(human)
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    texts = [p.get("text") for p in human["content"] if isinstance(p, dict) and p.get("type") == "text"]
    assert texts == [QUESTION]


async def _drain(stream) -> list[Any]:
    return [item async for item in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("continuation", [False, True], ids=["initial", "continuation"])
async def test_lease_stream_folds_the_image_into_the_human_request(lease_service, continuation):
    adapter = await lease_service.activate(WITH_VISION)
    messages = _turn(continuation)
    original = copy.deepcopy(messages)

    items = await _drain(lease_service.service.stream_with_tool_detection(
        messages=messages, images=[PNG],
    ))

    assert "".join(item for item in items if isinstance(item, str)) == "seen"
    [sent] = adapter.sent
    assert len(sent) == len(messages)
    _assert_image_once_on_the_human_request(sent, human_index=1)
    assert sent[2:] == original[2:]
    assert messages == original, "the caller's message list was mutated"
    assert lease_service.touched == ["lease-4583"]
    assert lease_service.cloud.calls == 0


@pytest.mark.asyncio
async def test_lease_stream_text_turn_is_sent_unchanged(lease_service):
    adapter = await lease_service.activate(WITH_VISION)
    messages = _turn(continuation=False)

    await _drain(lease_service.service.stream_with_tool_detection(messages=copy.deepcopy(messages)))

    assert adapter.sent == [messages]


@pytest.mark.asyncio
@pytest.mark.parametrize("images", [None, [PNG]], ids=["text", "image"])
async def test_lease_without_vision_refuses_images_before_any_dispatch(lease_service, images):
    adapter = await lease_service.activate(WITHOUT_VISION)
    call = lease_service.service.stream_with_tool_detection(
        messages=_turn(continuation=False),
        **({"images": images} if images else {}),
    )

    if images is None:
        await _drain(call)
        assert len(adapter.sent) == 1
        return
    with pytest.raises(LLMServiceError, match="lacks required capabilities: vision"):
        await _drain(call)
    assert adapter.sent == []
    assert lease_service.touched == []
    assert lease_service.cloud.calls == 0


OPERATOR_NOTICE = {"role": "user", "content": "Operator notice: synthetic."}


def _turn_formatter(monkeypatch, window: int, *, notice: bool = False):
    """The real per-turn attempt formatter, as the orchestrator builds it.

    ``notice`` adds a user-role operator notice right after the human request,
    where ``TurnPrompt.prepare`` places a fallback notice: a later image fold
    would land on it, so the attempt must be sent exactly as prepared.
    """
    from kestrel_sovereign.agent.context_manager import ContextResult
    from kestrel_sovereign.agent.streaming import TurnPrompt
    from kestrel_sovereign.agent.system_prompt_assembler import PromptPreamble
    from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
    from kestrel_sovereign.agent.token_counter import _discovered_context_limits
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    budget_model = PromptAttempt(REMOTE_ROUTE_NAME, REMOTE_ROUTE_NAME, LEASE_MODEL).budget_model
    monkeypatch.setitem(_discovered_context_limits, budget_model, window + RESPONSE_RESERVE)
    agent = SimpleNamespace(_cached_features_prompt="")
    agent._assemble_post_build_system_prompt = KestrelAgent._assemble_post_build_system_prompt.__get__(agent)
    instructions = "Governing instructions"
    preamble = PromptPreamble.from_sections(instructions, [("constitution", instructions)])
    context = ContextResult(instructions, [], 0, {}, budget_model=budget_model)
    turn = TurnPrompt(agent, context, preamble, "", "session-4583", frozenset())
    seen: list[dict[str, Any]] = []

    async def prepare_attempt(attempt, provider, messages, tools, **options):
        seen.append({"attempt": attempt, **options})
        prepared = await turn.prepare(attempt, provider, messages, tools, **options)
        if notice:
            prepared.messages.insert(prepared.eager_image_message_end, dict(OPERATOR_NOTICE))
        seen[-1]["prepared"] = copy.deepcopy(prepared.messages)
        return prepared

    return prepare_attempt, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("notice", [False, True], ids=["plain", "operator_notice"])
@pytest.mark.parametrize("continuation", [False, True], ids=["initial", "continuation"])
async def test_lease_stream_formats_the_image_through_the_turn_attempt(
    lease_service, monkeypatch, continuation, notice,
):
    # Room for the text and one image's fixed allowance, but nowhere near the
    # image's encoded bytes: admitted only if the bytes are not counted.
    window = IMAGE_CONTEXT_RESERVE + 2_000
    prepare_attempt, seen = _turn_formatter(monkeypatch, window, notice=notice)
    adapter = await lease_service.activate(WITH_VISION)
    messages = _turn(continuation)

    await _drain(lease_service.service.stream_with_tool_detection(
        messages=messages, images=[PNG], prepare_attempt=prepare_attempt,
    ))

    [options] = seen
    assert options["attempt"].route == REMOTE_ROUTE_NAME
    assert callable(options.get("format_images"))
    assert options.get("project_images_only") is False
    [sent] = adapter.sent
    # The lease sends the attempt exactly as the turn prepared and budgeted it.
    assert sent == options["prepared"]
    assert (OPERATOR_NOTICE in sent) is notice
    _assert_image_once_on_the_human_request(sent, human_index=1)
    projected, image_tokens = project_image_budget(sent)
    assert image_tokens == IMAGE_CONTEXT_RESERVE
    encoded = _image_parts(sent[1])[0]["image_url"]["url"]
    assert len(encoded) // 4 > 4 * window, "the image must dwarf the window"
    assert encoded not in repr(projected)
    assert lease_service.cloud.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("images", [None, [PNG]], ids=["text", "image"])
async def test_lease_turn_budget_charges_the_image(lease_service, monkeypatch, images):
    # Room for the text alone, not for the text plus one image's allowance.
    prepare_attempt, _ = _turn_formatter(monkeypatch, window=IMAGE_CONTEXT_RESERVE - 1_000)
    adapter = await lease_service.activate(WITH_VISION)
    call = lease_service.service.stream_with_tool_detection(
        messages=_turn(continuation=False), prepare_attempt=prepare_attempt,
        **({"images": images} if images else {}),
    )

    if images is None:
        await _drain(call)
        assert len(adapter.sent) == 1
        return
    with pytest.raises(LLMServiceError) as raised:
        await _drain(call)
    assert isinstance(raised.value.__cause__, LLMError)
    assert "exceeds its payload budget" in str(raised.value.__cause__)
    assert adapter.sent == []
    assert lease_service.cloud.calls == 0
