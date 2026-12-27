"""An Anthropic route's 400 ends a visual step ``failed`` /
``request_rejected``, as an OpenAI route's does (#4722, rulings rv-4722-1
and rv-4722-2).

The route is the real ``AnthropicAdapter`` on the real ``anthropic`` client,
over a mock transport, so the 400 is the library's own exception and passes
through the adapter's own retry. A plan-limit window keeps today's
behaviour: the pinned step ends ``provider_failed``.
"""

import json
from unittest.mock import AsyncMock, patch

import anthropic
import httpx2
import pytest
import pytest_asyncio
from kestrel_sdk.resources import ResourceUnsupported

from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
from kestrel_sovereign.llm.image_transport import NOT_SENT
from kestrel_sovereign.llm.model_cache import ModelInfo, get_shared_model_cache
from kestrel_sovereign.llm.retry import PLAN_LIMIT_MAX_RETRIES, request_rejected, routes_spent
from kestrel_sovereign.visual_computer.step import PlanFailure
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_inference_attribution import _store
from tests.unit.visual_computer.test_step_failed_4709 import (
    _record,
    _replays,
    _spy_walk,
    _step,
    _transports,
)

ROUTE = "anthropic:first"
MODEL = "claude-synthetic-vision"
MALFORMED = "messages.0.content.1.image.source: invalid media type"
PLAN_LIMIT = "You're out of extra usage. Add more at claude.ai/settings/usage"


@pytest_asyncio.fixture
async def anthropic_first(inference, monkeypatch):
    """Put a real Anthropic route first. ``answer`` sets the status and
    message its Messages endpoint returns; ``posts`` lists what it received."""
    x = inference
    state = {"status": 400, "message": MALFORMED}
    posts = []

    async def respond(request):
        if request.method == "GET" and request.url.path == f"/v1/models/{MODEL}":
            return httpx2.Response(200, json={
                "type": "model", "id": MODEL, "display_name": "Synthetic vision",
                "created_at": "2026-01-01T00:00:00Z", "max_tokens": 1024, "max_input_tokens": 200000})
        posts.append(json.loads(request.content))
        return httpx2.Response(state["status"], json={
            "type": "error", "error": {"type": "invalid_request_error", "message": state["message"]}})

    client = anthropic.AsyncAnthropic(
        api_key="synthetic", base_url="http://anthropic.test", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    x.service.providers[0] = {
        "name": ROUTE, "vendor": "anthropic", "route": "first", "model": MODEL, "is_local": True,
        "adapter": AnthropicAdapter(), "client": client, "capabilities": {"supports_vision": True}}
    priority = {"route_priority": [ROUTE, "openai:second"]}
    monkeypatch.setattr("kestrel_sovereign.llm.service.load_section",
                        lambda section: priority if section == "llm" else {})
    x.service.config = {**(x.service.config or {}), **priority}
    get_shared_model_cache().set([
        ModelInfo(id="gpt-4o", display_name="Synthetic vision", provider="openai", supports_vision=True),
        ModelInfo(id=MODEL, display_name="Synthetic vision", provider="anthropic", supports_vision=True),
    ])

    def answer(status, message):
        state.update(status=status, message=message)

    try:
        yield answer, posts
    finally:
        await client.close()


def _pinned(x):
    async def plan(owner):
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", model_override=ROUTE,
                                    _step_owner=owner)
    return plan


def _sent_image(posts):
    """Whether the Messages request carried the screenshot."""
    return any(part.get("type") == "image"
               for message in posts[-1]["messages"] if isinstance(message.get("content"), list)
               for part in message["content"])


@pytest.mark.asyncio
async def test_an_anthropic_routes_400_ends_the_step_request_rejected(inference, anthropic_first, monkeypatch):
    """rv-4722-1 (a): the walked Anthropic route's 400 ends the walk, so the
    OpenAI route never receives the screenshot; the route's row says it went
    (condition 8). Before #4722 the walk fell through."""
    x = inference
    _, posts = anthropic_first
    store = _store(x)
    raised = _spy_walk(x, monkeypatch)
    with pytest.raises(ResourceUnsupported):
        await _step(x)
    assert len(posts) == 1 and _sent_image(posts) and x.posts == []
    assert str(raised[0]).startswith(f"Request rejected by {ROUTE}")
    assert request_rejected(raised[0]) and type(raised[0].__cause__) is anthropic.BadRequestError
    assert len(_transports(store)) == 1 and _transports(store)[0] != NOT_SENT
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "request_rejected", "some")
    await _replays(x, PlanFailure("request_rejected", "some"))


@pytest.mark.asyncio
async def test_a_pinned_anthropic_routes_400_ends_the_step_request_rejected(inference, anthropic_first, monkeypatch):
    """rv-4722-1 (b): ``request_rejected``, not ``provider_failed``."""
    x = inference
    _, posts = anthropic_first
    raised = _spy_walk(x, monkeypatch)
    with pytest.raises(ResourceUnsupported):
        await _step(x, planner=_pinned(x))
    assert len(posts) == 1 and x.posts == []
    assert request_rejected(raised[0]) and not routes_spent(raised[0])
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "request_rejected", "some")


@pytest.mark.asyncio
async def test_a_pinned_anthropic_routes_plan_limit_400_ends_the_step_provider_failed(
        inference, anthropic_first, monkeypatch):
    """rv-4722-2 (f): the plan's window keeps its retry budget, then ends the
    pinned step as the route's failure, never ``request_rejected``."""
    x = inference
    answer, posts = anthropic_first
    answer(400, PLAN_LIMIT)
    raised = _spy_walk(x, monkeypatch)
    with patch("kestrel_sovereign.llm.retry.asyncio.sleep", AsyncMock()):
        with pytest.raises(ResourceUnsupported):
            await _step(x, planner=_pinned(x))
    assert len(posts) == PLAN_LIMIT_MAX_RETRIES and x.posts == []
    assert routes_spent(raised[0]) and not request_rejected(raised[0])
    record = await _record(x)
    assert (record.state, record.reason) == ("failed", "provider_failed")


@pytest.mark.asyncio
async def test_a_walked_anthropic_routes_plan_limit_400_falls_through(inference, anthropic_first):
    """rv-4722-2 (e): the next route receives the request and the step
    completes."""
    x = inference
    answer, posts = anthropic_first
    answer(400, PLAN_LIMIT)
    with patch("kestrel_sovereign.llm.retry.asyncio.sleep", AsyncMock()):
        result = await _step(x)
    assert len(posts) == PLAN_LIMIT_MAX_RETRIES
    assert [host for host, _ in x.posts] == ["second.test"]
    assert result["receipt"]["outcome"] == "completed"


@pytest.mark.asyncio
async def test_an_anthropic_routes_500_falls_through(inference, anthropic_first):
    """rv-4722-1 (c): a server error is still the route's failure."""
    x = inference
    answer, posts = anthropic_first
    answer(500, "overloaded")
    with patch("kestrel_sovereign.llm.retry.asyncio.sleep", AsyncMock()):
        result = await _step(x)
    assert len(posts) > 1
    assert [host for host, _ in x.posts] == ["second.test"]
    assert result["receipt"]["outcome"] == "completed"
