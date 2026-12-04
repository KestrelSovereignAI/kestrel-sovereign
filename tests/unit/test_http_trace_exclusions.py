"""Which HTTP requests the host traces (#4278).

FastAPI's native telemetry is the host's only HTTP span emitter. Before
#4278 it ran with no request filter: console status polling made up ~94% of
exported spans, and viewing Phoenix through the host proxy created more
traces. These tests drive real FastAPI apps built with the host's telemetry
config against a local in-memory exporter; nothing is published.
"""

from __future__ import annotations

import tomllib

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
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
async def test_unhandled_http_error_is_traced_without_a_second_exception_logger():
    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    logs = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
    app = FastAPI(telemetry={
        **telemetry.fastapi_telemetry_config(),
        "tracer_provider": tracer_provider,
        "logger_provider": logger_provider,
    })

    @app.get("/owned-error")
    async def fail():
        raise RuntimeError("owned test failure")

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://synthetic.test",
        ) as client:
            response = await client.get("/owned-error")
        assert response.status_code == 500
        [span] = [item for item in spans.get_finished_spans() if item.kind.name == "SERVER"]
        assert span.attributes["http.response.status_code"] == 500
        assert span.status.status_code.name == "ERROR"
        assert not logs.get_finished_logs()
    finally:
        tracer_provider.shutdown()
        logger_provider.shutdown()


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


@pytest.mark.asyncio
@pytest.mark.parametrize("path", POLLED_GETS)
async def test_status_polling_is_collected_when_configured(traced_app, path):
    app, exporter = traced_app
    app.state.http_trace_settings = telemetry.HttpTraceSettings(status_polling=True)
    assert await _traced_paths(app, exporter, "GET", path) == [path]
    # Each setting governs only its own requests.
    assert await _traced_paths(app, exporter, "POST", "/phoenix/graphql") == []


@pytest.mark.asyncio
async def test_the_phoenix_proxy_is_collected_when_configured(traced_app):
    app, exporter = traced_app
    app.state.http_trace_settings = telemetry.HttpTraceSettings(phoenix_proxy=True)
    assert await _traced_paths(app, exporter, "POST", "/phoenix/graphql") == ["/phoenix/graphql"]
    assert await _traced_paths(app, exporter, "GET", "/api/agents") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/artifacts/some-id", "/phoenix/api/artifacts/some-id"])
async def test_no_setting_collects_a_private_route(traced_app, path):
    app, exporter = traced_app
    app.state.http_trace_settings = telemetry.HttpTraceSettings(status_polling=True, phoenix_proxy=True)
    assert await _traced_paths(app, exporter, "GET", path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/agents", "/phoenix/graphql"])
async def test_no_setting_collects_a_credential_query(traced_app, path):
    app, exporter = traced_app
    app.state.http_trace_settings = telemetry.HttpTraceSettings(status_polling=True, phoenix_proxy=True)
    assert await _traced_paths(app, exporter, "GET", path, params={"access_token": "x"}) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/agents", "/phoenix/graphql"])
async def test_no_setting_overrides_an_operator_exclusion(traced_app, monkeypatch, path):
    app, exporter = traced_app
    app.state.http_trace_settings = telemetry.HttpTraceSettings(status_polling=True, phoenix_proxy=True)
    monkeypatch.setenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", path)
    assert await _traced_paths(app, exporter, "GET", path) == []


@pytest.fixture
def tracing_toml(tmp_path, monkeypatch):
    """Write the kestrel.toml that the real section loader reads."""
    from kestrel_sovereign import config

    monkeypatch.setattr(config, "_project_root_for_config", lambda: tmp_path)
    return lambda text: (tmp_path / "kestrel.toml").write_text(text, encoding="utf-8")


def test_settings_default_to_off_without_a_section(tracing_toml):
    tracing_toml("[llm]\n")
    assert telemetry.load_http_trace_settings() == telemetry.HttpTraceSettings(False, False)


def test_settings_are_read_from_kestrel_toml(tracing_toml):
    tracing_toml("[tracing]\nstatus_polling = true\n")
    assert telemetry.load_http_trace_settings() == telemetry.HttpTraceSettings(True, False)


@pytest.mark.parametrize(
    "body,message",
    [("status_poling = true", "status_poling"), ('phoenix_proxy = "yes"', "phoenix_proxy must be true or false")],
)
def test_a_bad_tracing_section_is_refused(tracing_toml, body, message):
    tracing_toml(f"[tracing]\n{body}\n")
    with pytest.raises(ValueError, match=message):
        telemetry.load_http_trace_settings()


def test_the_example_config_is_valid_and_shows_the_defaults(tracing_toml):
    from pathlib import Path

    example = Path(telemetry.__file__).resolve().parents[1] / "kestrel.toml.example"
    text = example.read_text(encoding="utf-8")
    tracing_toml(text)
    assert tomllib.loads(text)["tracing"] == {"status_polling": False, "phoenix_proxy": False}
    assert telemetry.load_http_trace_settings() == telemetry.HttpTraceSettings()


@pytest.mark.asyncio
async def test_host_startup_refuses_a_bad_tracing_section(tracing_toml, monkeypatch):
    """Wiring: the host's own lifespan reads the section, before it opens the
    stop-receipt store (the first resource), and does not start on a bad one."""
    from kestrel_sovereign import server

    opened = []

    async def open_store(app):
        opened.append(app)

    monkeypatch.setattr(server, "_initialize_stop_receipts", open_store)
    tracing_toml("[tracing]\nstatus_poling = true\n")
    app = FastAPI()
    with pytest.raises(ValueError, match="status_poling"):
        async with server.lifespan(app):
            pass
    assert opened == []


@pytest.mark.asyncio
async def test_host_startup_applies_the_configured_settings(tracing_toml, monkeypatch):
    """Wiring: what startup loads is what the request filter reads."""
    from kestrel_sovereign import server

    class SettingsApplied(Exception):
        pass

    async def stop_before_resources(app):
        raise SettingsApplied

    monkeypatch.setattr(server, "_initialize_stop_receipts", stop_before_resources)
    tracing_toml("[tracing]\nstatus_polling = true\n")
    app = FastAPI()
    with pytest.raises(SettingsApplied):
        async with server.lifespan(app):
            pass
    poll = {"type": "http", "method": "GET", "path": "/api/agents", "query_string": b"", "app": app}
    assert telemetry.untraced_request(poll) is False
    assert telemetry.untraced_request({**poll, "path": "/phoenix/graphql"}) is True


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
