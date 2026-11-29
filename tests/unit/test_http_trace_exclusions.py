"""Which HTTP requests the host traces (#4278).

FastAPI's native telemetry is the host's only HTTP span emitter. Before
#4278 it ran with no request filter: console status polling made up ~94% of
exported spans, and viewing Phoenix through the host proxy created more
traces. These tests drive real FastAPI apps built with the host's telemetry
config against a local in-memory exporter; nothing is published.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kestrel_sovereign import telemetry

POLLED_GETS = (
    "/api/agents",
    "/api/host/stop/status",
    "/api/host/stop/circuit",
    "/api/host/hold",
    "/health",
    "/api/agents/Emma/health",
    "/api/security/pending",
    "/api/agents/Emma/api/security/pending",
)


@pytest.fixture
def traced_app(monkeypatch):
    monkeypatch.delenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", raising=False)
    monkeypatch.delenv("OTEL_PYTHON_EXCLUDED_URLS", raising=False)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = FastAPI(telemetry={**telemetry.fastapi_telemetry_config(), "tracer_provider": provider})

    @app.api_route("/{path:path}", methods=["GET", "HEAD", "POST"])
    async def endpoint(path: str):
        return {"ok": True}

    yield app, exporter
    provider.shutdown()


async def _traced_paths(app, exporter, method: str, path: str, **kwargs) -> list[str]:
    exporter.clear()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://synthetic.test"
    ) as client:
        response = await client.request(method, path, **kwargs)
    assert response.status_code == 200
    return [
        span.attributes.get("url.path")
        for span in exporter.get_finished_spans()
        if span.kind.name == "SERVER"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", POLLED_GETS)
@pytest.mark.parametrize("method", ["GET", "HEAD"])
async def test_console_status_polling_is_untraced(traced_app, method, path):
    app, exporter = traced_app
    assert await _traced_paths(app, exporter, method, path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        # POST /api/host/hold engages a Hold: an operator action, not a poll.
        "/api/host/hold",
        "/api/agents/Emma/api/agent/invoke",
        "/api/agent-routes/RW1tYQ/a2a/v1/message:send",
    ],
)
async def test_actions_on_polled_and_agent_paths_stay_traced(traced_app, path):
    app, exporter = traced_app
    assert await _traced_paths(app, exporter, "POST", path) == [path]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/api/agents/Emma",  # one agent, not the polled list
        "/api/host/hold/receipts",
        "/api/agents/Emma/api/security/pending/extra",
        "/api/agentsX",
        "/phoenixish",
    ],
)
async def test_neighbours_of_excluded_paths_stay_traced(traced_app, path):
    app, exporter = traced_app
    assert await _traced_paths(app, exporter, "GET", path) == [path]


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path", [("POST", "/phoenix/graphql"), ("GET", "/phoenix/"), ("GET", "/phoenix")])
async def test_the_phoenix_proxy_does_not_trace_itself(traced_app, method, path):
    app, exporter = traced_app
    assert await _traced_paths(app, exporter, method, path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"api_key": "x"},
        {"API-Key": "x"},
        {"access_token": "t"},
        {"client_secret": "s", "limit": "200"},
        {"password": "p"},
    ],
)
async def test_a_credential_in_the_query_is_never_traced(traced_app, params):
    # FastAPI records url.query and redacts only its own short list of names,
    # so a request carrying a credential-named parameter gets no span at all.
    app, exporter = traced_app
    assert await _traced_paths(app, exporter, "GET", "/api/agent/notifications/sse", params=params) == []
    assert exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_an_ordinary_query_is_still_traced(traced_app):
    app, exporter = traced_app
    path = "/api/conversations/messages/m1"
    assert await _traced_paths(app, exporter, "GET", path, params={"limit": "200", "session": "s1"}) == [path]


def test_an_invalid_operator_pattern_fails_at_app_construction(monkeypatch):
    monkeypatch.setenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", "/ok,(unclosed")
    with pytest.raises(ValueError, match="OTEL_PYTHON_FASTAPI_EXCLUDED_URLS"):
        telemetry.fastapi_telemetry_config()


def test_the_host_app_is_built_with_the_request_filter():
    """Wiring: the real host app carries the hook. Without it FastAPI traces
    every request the moment a global tracer provider exists. ``_telemetry``
    is FastAPI's private config, read here only to pin the wiring."""
    from kestrel_sovereign import server

    assert server.app._telemetry["exclude"] is telemetry.untraced_request


def test_every_polled_path_is_a_real_host_get_route():
    """Drift guard: a renamed status route would silently fall out of the
    exclusion and start flooding the trace store again."""
    from fastapi.routing import APIRoute

    from kestrel_sovereign import server
    from kestrel_sovereign.endpoints import hold, host_stop, models, security

    # The endpoint routers are included at startup, not at import, so read
    # their declared routes directly; /health is declared on the app itself.
    routes = [*server.app.routes, *hold.router.routes, *host_stop.router.routes,
              *models.router.routes, *security.router.routes]
    gets = {
        route.path
        for route in routes
        if isinstance(route, APIRoute) and "GET" in route.methods
    }
    unprefixed = {path for path in POLLED_GETS if not path.startswith("/api/agents/")}
    assert unprefixed <= gets, sorted(unprefixed - gets)
