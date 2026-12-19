"""Health endpoints leave cached state alone and bound their reads.

- ``/health/detailed`` builds its response on a copy of HealthFeature's
  cached result instead of writing ``tracing`` into it (#4526).
- The public ``/health`` reads the required A2A cards' verdict from a cache
  with a TTL, under a fixed deadline, instead of reading every card and
  profile on every request (#4527).
"""

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from kestrel_sovereign import server

_READINESS_STATE_BASELINE = {
    "startup_error": None,
    "mandatory_feature_failures": [],
    "identity_readiness_failures": [],
    "scheduler_cold_agent_failures": [],
    "scheduler_readiness_failures": [],
    "scheduler_reconciling_failures": [],
    "host_scheduler_runner": None,
    "host_context": None,
    "required_a2a_card_keys": frozenset(),
    "a2a_card_verdict": None,
    "a2a_card_verdict_lock": None,
    "agent": None,
    "agent_manager": None,
}
_MISSING = object()


@pytest.fixture
def app():
    """The module app with a healthy baseline, restored afterwards."""
    app = server.app

    @asynccontextmanager
    async def noop_lifespan(_app):
        yield

    saved = {
        name: getattr(app.state, "_state", {}).get(name, _MISSING)
        for name in _READINESS_STATE_BASELINE
    }
    original_lifespan = app.router.lifespan_context
    for name, value in _READINESS_STATE_BASELINE.items():
        setattr(app.state, name, list(value) if isinstance(value, list) else value)
    app.router.lifespan_context = noop_lifespan
    try:
        yield app
    finally:
        app.router.lifespan_context = original_lifespan
        for name, value in saved.items():
            if value is _MISSING:
                if name in getattr(app.state, "_state", {}):
                    delattr(app.state, name)
            else:
                setattr(app.state, name, value)


def _health_feature(result):
    feature = type("HealthFeature", (), {})()
    feature.get_latest = AsyncMock(return_value=result)
    return feature


def test_detailed_health_does_not_write_tracing_into_the_cached_result(app):
    cached = {"status": "healthy", "overall_healthy": True, "checks": []}
    snapshot = dict(cached)
    app.state.agent = SimpleNamespace(
        features={"HealthFeature": _health_feature(cached)}
    )

    with (
        patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}),
        TestClient(app, client=("203.0.113.10", 55000)) as client,
    ):
        response = client.get("/health/detailed", headers={"X-API-Key": "test-key"})

    assert response.status_code == 200
    assert "tracing" in response.json()
    assert cached == snapshot


def _card_host(*keys, get_card=None):
    """A manager whose agents each publish one required card."""
    agents = {}
    for key in keys:
        publication = SimpleNamespace(
            routing_key=key,
            get_card=get_card if get_card is not None else AsyncMock(),
        )
        agents[key] = SimpleNamespace(_native_a2a_publication=publication)
    manager = MagicMock()
    manager.list_agents.return_value = agents
    return manager, agents


def _card_app(*keys):
    return SimpleNamespace(
        state=SimpleNamespace(required_a2a_card_keys=frozenset(keys))
    )


@pytest.mark.asyncio
async def test_card_verdict_is_read_once_per_ttl():
    app = _card_app("seeded")
    manager, agents = _card_host("seeded")
    get_card = agents["seeded"]._native_a2a_publication.get_card

    for _ in range(5):
        assert await server._cached_missing_required_a2a_cards(app, manager) == []

    assert get_card.await_count == 1


@pytest.mark.asyncio
async def test_card_verdict_is_read_again_after_the_ttl():
    app = _card_app("seeded")
    manager, agents = _card_host("seeded")
    get_card = agents["seeded"]._native_a2a_publication.get_card

    await server._cached_missing_required_a2a_cards(app, manager)
    verdict = app.state.a2a_card_verdict
    app.state.a2a_card_verdict = type(verdict)(
        verdict.key,
        verdict.missing,
        time.monotonic() - server._A2A_CARD_VERDICT_TTL_S - 1,
    )
    await server._cached_missing_required_a2a_cards(app, manager)

    assert get_card.await_count == 2


@pytest.mark.asyncio
async def test_replacing_a_publication_is_seen_at_once():
    app = _card_app("seeded")
    manager, _agents = _card_host("seeded")
    assert await server._cached_missing_required_a2a_cards(app, manager) == []

    manager.list_agents.return_value = {}

    assert await server._cached_missing_required_a2a_cards(app, manager) == ["seeded"]


@pytest.mark.asyncio
async def test_hung_card_read_answers_within_the_deadline_and_fails_closed(
    monkeypatch,
):
    monkeypatch.setattr(server, "_A2A_CARD_VERDICT_DEADLINE_S", 0.1)
    release = asyncio.Event()
    calls = 0

    async def hung_get_card():
        nonlocal calls
        calls += 1
        await release.wait()

    app = _card_app("seeded", "peer")
    manager, _agents = _card_host("seeded", "peer", get_card=hung_get_card)
    try:
        started = time.monotonic()
        missing = await asyncio.wait_for(
            server._cached_missing_required_a2a_cards(app, manager), timeout=2
        )
        elapsed = time.monotonic() - started
        # The fail-closed verdict holds for the TTL; no new read is started.
        again = await server._cached_missing_required_a2a_cards(app, manager)
    finally:
        release.set()

    assert missing == ["peer", "seeded"]
    assert again == ["peer", "seeded"]
    assert elapsed < 1.0
    assert calls == 1


@pytest.mark.asyncio
async def test_concurrent_probes_share_one_read():
    release = asyncio.Event()

    async def slow_get_card():
        await release.wait()

    get_card = AsyncMock(side_effect=slow_get_card)
    app = _card_app("seeded")
    manager, _agents = _card_host("seeded", get_card=get_card)

    probes = [
        asyncio.get_running_loop().create_task(
            server._cached_missing_required_a2a_cards(app, manager)
        )
        for _ in range(4)
    ]
    await asyncio.sleep(0.01)
    release.set()

    assert await asyncio.gather(*probes) == [[], [], [], []]
    assert get_card.await_count == 1


def test_public_health_does_not_read_cards_per_request(app):
    manager, agents = _card_host("seeded")
    get_card = agents["seeded"]._native_a2a_publication.get_card
    app.state.agent_manager = manager
    app.state.required_a2a_card_keys = frozenset({"seeded"})

    with TestClient(app, client=("203.0.113.10", 55000)) as client:
        statuses = [client.get("/health").status_code for _ in range(5)]

    assert statuses == [200] * 5
    assert get_card.await_count == 1


def test_public_health_answers_503_within_the_deadline_when_a_card_hangs(
    app, monkeypatch
):
    monkeypatch.setattr(server, "_A2A_CARD_VERDICT_DEADLINE_S", 0.1)

    async def hung_get_card():
        await asyncio.Event().wait()

    manager, _agents = _card_host("seeded", get_card=hung_get_card)
    app.state.agent_manager = manager
    app.state.required_a2a_card_keys = frozenset({"seeded"})

    with TestClient(app, client=("203.0.113.10", 55000)) as client:
        started = time.monotonic()
        response = client.get("/health")
        elapsed = time.monotonic() - started

    assert response.status_code == 503
    assert response.json() == {"status": "unhealthy", "agent_initialized": True}
    assert elapsed < 2.0
