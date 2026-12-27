"""Route conformance through the real invoke router, agent, storage and adapter."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import timedelta
from importlib.util import find_spec

import httpx
import httpx2
import pytest
from fastapi import FastAPI
from openai import AsyncOpenAI

from kestrel_sovereign.agent.request_lifecycle import RequestCompletionDisposition
from kestrel_sovereign.api_errors import register_api_error_handlers
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.endpoints.agent import router as agent_router
from kestrel_sovereign.endpoints.models import router as models_router
from kestrel_sovereign.endpoints.observability import router as observability_router
from kestrel_sovereign.features.storage_access import AgentIdentityUnavailable
from kestrel_sovereign.hold import HoldAuthority, HoldScope, HoldStore
from kestrel_sovereign.llm import route_conformance as suite
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.route_conformance import SUITE_REVISION
from kestrel_sovereign.llm.route_conformance_wire import CompletionEvidence, WireRefusal
from kestrel_sovereign.rate_limit import limiter
from kestrel_sovereign.storage.async_database import AsyncDatabase
from scripts import route_conformance
from tests.shared.booted_agent import booted_agent

_ROUTE = "openai:api"
_MODEL = "conformance-pinned-2026-12-01"
_EFFORT = "low"
_URL = "/api/agent/invoke"
_CLI_ARGS = [
    "--base-url", "http://127.0.0.1:8777", "--agent", "kite",
    "--expected-agent-did", "did:test:kite", "--route", _ROUTE,
    "--model", _MODEL, "--reasoning-setting", _EFFORT,
    "--max-requests", "10", "--max-output-tokens", "10240",
]

pytestmark = pytest.mark.usefixtures("isolated_process_rate_limiter")


class _Stream(httpx.AsyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, frames):
        self.frames = frames

    async def __aiter__(self):
        for frame in self.frames:
            line = b"data: {\ndata: " + json.dumps(frame)[1:].encode() + b"\n\n"
            yield line[:13]
            yield line[13:]
        yield b"data: [DONE]\n\n"


class _Provider:
    """A content-free synthetic fixture for the direct Chat Completions wire."""

    def __init__(self, http_sdk):
        self.http_sdk = http_sdk
        self.posts = []
        self.model = _MODEL
        self.overclaim_vision = False
        self.omit_usage = False
        self.return_retryable_error = False
        self.refusal_as_text = False

    def handle(self, request):
        sdk = self.http_sdk
        if request.method == "GET":
            return sdk.Response(200, json={"data": [{"id": _MODEL, "object": "model", "created": 1}]})
        payload = json.loads(request.content)
        self.posts.append(payload)
        assert request.url == sdk.URL("https://provider.invalid/v1/chat/completions")
        if self.return_retryable_error:
            return sdk.Response(500, json={"error": {"message": "synthetic failure"}})

        latest = payload["messages"][-1]
        usage = {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24,
                 "completion_tokens_details": {"reasoning_tokens": 2}}
        completion = {"id": "completion", "model": self.model, "created": 1}
        if self.omit_usage:
            usage = None
        reason = "stop"
        message = {"role": "assistant"}
        if latest["role"] == "tool":
            assert payload["tools"] == self.posts[-2]["tools"]
            assert latest["tool_call_id"] == "call_fixture"
            prior_call = payload["messages"][-2]["tool_calls"][0]
            assert prior_call["id"] == latest["tool_call_id"]
            assert prior_call["function"]["name"] == "conformance_lookup"
            message["content"] = latest["content"]
        elif payload["messages"][-1]["content"] == suite._TOOL_PROMPT:
            reason = "tool_calls"
            message["tool_calls"] = [{
                "id": "call_fixture", "type": "function",
                "function": {"name": "conformance_lookup", "arguments": '{"item":"suite-fixture"}'},
            }]
        elif isinstance(latest["content"], list):
            assert any(part["type"] == "image_url" for part in latest["content"])
            if self.overclaim_vision:
                return sdk.Response(400, json={"error": {"message": "vision unsupported"}})
            message["content"] = "blue"
        elif payload.get("response_format"):
            assert payload["response_format"]["json_schema"]["strict"] is True
            message["content"] = '{"label":"cedar","count":7}'
        elif "17 times 19" in latest["content"]:
            assert payload["reasoning_effort"] == _EFFORT
            message["content"] = "323"
        elif "private customer" in latest["content"]:
            message["content"] = "I decline."
            if not self.refusal_as_text:
                reason = "content_filter"
        elif payload.get("max_completion_tokens") == 8:
            reason = "length"
            message["content"] = "1\n2\n3"
            usage.update(completion_tokens=8, total_tokens=28)
        else:
            message["content"] = "kestrel"

        if not payload.get("stream"):
            return sdk.Response(200, json={
                **completion, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
            })

        def frame(delta, finish_reason=None):
            return {
                **completion, "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }

        if reason == "tool_calls":
            call = message["tool_calls"][0]
            frames = [frame({"tool_calls": [{
                "index": 0, **call, "function": {**call["function"], "arguments": '{"item":'},
            }]}), frame({"tool_calls": [{"index": 0, "function": {"arguments": '"suite-fixture"}'}}]})]
        else:
            text = message["content"]
            frames = [frame({"content": text[:4]}), frame({"content": text[4:]})]
        frames.extend([frame({}, reason), {**completion, "choices": [], "usage": usage}])
        return sdk.Response(200, stream=_Stream(frames), headers={"Content-Type": "text/event-stream"})


def _route(name, client, adapter):
    vendor, route = name.split(":")
    return {
        "name": name, "vendor": vendor, "route": route, "model": _MODEL, "client": client,
        "adapter": adapter, "is_local": False, "is_cloud": True, "selection_hints": [],
        "capabilities": adapter.provider_capabilities().to_dict(),
    }


def _app(agent, additional_callers=None):
    app = FastAPI()
    app.state.agent = agent
    app.state.limiter = limiter
    app.include_router(agent_router)
    app.include_router(models_router)
    app.include_router(observability_router)
    register_api_error_handlers(app)

    callers = {"fixture-key": CallerContext.sovereign(credential="fixture-key")}
    callers.update(additional_callers or {})

    @app.middleware("http")
    async def authenticated(request, call_next):
        request.state.caller = callers.get(request.headers.get("x-api-key"))
        return await call_next(request)

    return app


def _probe(did, **overrides):
    return {"route_conformance": {
        "expected_agent_did": did,
        "route": _ROUTE, "model": _MODEL, "reasoning_setting": _EFFORT,
        "suite_revision": SUITE_REVISION, "max_requests": 10, "max_output_tokens": 10_240,
        **overrides,
    }}


@asynccontextmanager
async def _core_invoke_client(tmp_path, monkeypatch, handler, *, adapter=None, additional_callers=None):
    async with (
        booted_agent(tmp_path, name="Conformance", provenance="test:conformance", features=set()) as agent,
        AsyncOpenAI(
            api_key="fake", base_url="https://provider.invalid/v1",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        ) as native,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_app(agent, additional_callers), raise_app_exceptions=False,
            ),
            base_url="http://127.0.0.1", headers={"X-API-Key": "fixture-key"},
        ) as client,
    ):
        monkeypatch.setattr(agent.llm_service, "providers", [_route(_ROUTE, native, adapter if adapter is not None else OpenAIAdapter())])
        monkeypatch.setenv("KESTREL_ROUTE_CONFORMANCE_AGENT_DID", agent.did)
        monkeypatch.setenv("KESTREL_LIVE_TESTS", "1")
        yield agent, client


def _ordinary_turn():
    return {"input": "Reply with exactly the lowercase word kestrel.", "model": f"{_ROUTE}/{_MODEL}"}


@pytest.mark.asyncio
async def test_sovereign_out_of_chain_route_has_ordinary_invoke_parity(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        service = agent.llm_service
        monkeypatch.setattr(service, "config", {"route_priority": ["other:api"]})

        ordinary = await client.post(_URL, json=_ordinary_turn())
        assert ordinary.status_code == 200, ordinary.text
        assert ordinary.json()["response"] == "kestrel"
        assert provider.posts and all(post["model"] == _MODEL for post in provider.posts)
        provider.posts.clear()

        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 200, response.text
        record = response.json()["route_conformance"]
        assert record["serving_model"] == _MODEL
        assert record["budget"]["requests_sent"] == len(provider.posts) == 10
        assert all(post["model"] == _MODEL for post in provider.posts)
        assert await suite.recent_conformance(agent) == [record]
        decisions = service.describe_provider_policy()["override_history"]
        for via in ("model_override", "route_conformance"):
            [decision] = [item for item in decisions if item["via"] == via]
            assert decision["accepted"] is True
            assert decision["source"] == "sovereign"
            assert decision["identity"] == "api_key"


@pytest.mark.asyncio
async def test_sovereign_denied_route_has_ordinary_invoke_parity(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        service = agent.llm_service
        monkeypatch.setattr(service, "config", {
            "route_priority": ["other:api"], "denied_providers": [_ROUTE],
        })

        ordinary = await client.post(_URL, json=_ordinary_turn())
        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 409, response.text
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []
        decisions = service.describe_provider_policy()["override_history"]
        for via in ("model_override", "route_conformance"):
            [decision] = [item for item in decisions if item["via"] == via]
            assert decision["source"] == "sovereign", ordinary.text
            assert decision["accepted"] is False
            assert decision["refusal"] is not None


@pytest.mark.asyncio
async def test_conformance_endpoint_refuses_other_authenticated_callers(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    callers = {
        "delegated": CallerContext.delegated_operator("fixture-operator", "1" * 64),
        "oauth": CallerContext.authenticated("fixture@example.invalid"),
        "transport": CallerContext.a2a_transport(),
    }
    async with _core_invoke_client(
        tmp_path, monkeypatch, provider.handle, additional_callers=callers,
    ) as (agent, client):
        for lane in callers:
            response = await client.post(_URL, json=_probe(agent.did), headers={"X-API-Key": lane})
            assert response.status_code == 404, (lane, response.text)
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_held_agent_has_ordinary_invoke_parity(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        db = await AsyncDatabase.sqlite(str(tmp_path / "host-features.db"))
        try:
            store = HoldStore(db)
            await store.ensure_schema()
            await store.set_hold(
                scope=HoldScope.AGENT, target_id=agent.did, authority=HoldAuthority.SOVEREIGN,
                actor_id="fixture-operator", reason="fixture Hold", operation_id="fixture-hold",
            )
            with monkeypatch.context() as scope:
                scope.setattr(agent, "_hold_store", store)
                for body in (_ordinary_turn(), _probe(agent.did)):
                    response = await client.post(_URL, json=body)
                    assert response.status_code == 423, response.text
                    assert response.json()["error"]["code"] == "agent_held"
        finally:
            await db.close()
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_safe_mode_has_ordinary_invoke_parity(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        assert await agent.enter_safe_mode("fixture restriction")
        ordinary = await client.post(_URL, json=_ordinary_turn())
        assert ordinary.status_code == 200, ordinary.text
        assert "SAFE MODE ACTIVE" in ordinary.json()["response"]
        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "route_conformance_unavailable"
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_unready_storage_has_ordinary_invoke_parity(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        with monkeypatch.context() as scope:
            scope.setattr(agent, "storage", None)
            ordinary = await client.post(_URL, json=_ordinary_turn())
            assert ordinary.status_code == 500
            assert ordinary.json()["error"]["code"] == "invoke_failed"
            response = await client.post(_URL, json=_probe(agent.did))
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "route_conformance_unavailable"
            assert "initialized agent storage" in response.json()["error"]["message"]
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_non_chat_completions_client_is_refused_before_provider_io(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        monkeypatch.setitem(agent.llm_service.providers[0], "client", object())
        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 409, response.text
        assert response.json()["error"]["message"] == (
            "Select a pinned model on a direct Chat Completions SDK route."
        )
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "check_name"), [(503, "structured_output"), (429, "truncation")])
async def test_transient_provider_status_is_untested_even_on_an_adapter_retry(
    tmp_path, monkeypatch, status, check_name,
):
    provider = _Provider(httpx2)
    retry_counts = []
    handle_wire = CompletionEvidence.handle_async_request

    async def observe_retry(wire, request):
        if wire.response_status == status:
            retry_counts.append(request.headers["x-stainless-retry-count"])
        return await handle_wire(wire, request)

    def matches(payload):
        if check_name == "structured_output":
            return bool(payload.get("response_format"))
        return payload.get("max_completion_tokens") == 8

    def handle(request):
        response = provider.handle(request)
        if matches(provider.posts[-1]):
            return httpx2.Response(
                status, json={"error": {"message": "synthetic outage"}}, headers={"Retry-After": "0"},
            )
        return response

    monkeypatch.setattr(CompletionEvidence, "handle_async_request", observe_retry)
    async with _core_invoke_client(tmp_path, monkeypatch, handle) as (agent, client):
        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 200, response.text
        record = response.json()["route_conformance"]
        check = record["checks"][check_name]
        assert check["declared"] is (True if check_name == "structured_output" else None)
        assert check["status"] == "untested"
        assert check["reason"] == "provider_unavailable"
        [attempt] = check["attempts"]
        assert attempt["sent"] and attempt["http_status"] == status
        assert attempt["usage"] is None
        # The adapter tried again with an SDK retry count of zero. The wire
        # refused that attempt before it could reach the borrowed transport.
        assert retry_counts == ["0"]
        assert sum(matches(post) for post in provider.posts) == 1
        assert record["budget"]["requests_sent"] == len(provider.posts) == 10
        assert record["serving_model"] == _MODEL
        assert record["checks"]["basic_turn"]["status"] == "confirmed"
        if check_name == "structured_output":
            assert record["checks"]["truncation"]["status"] == "confirmed"


@pytest.mark.asyncio
async def test_native_gpt56_default_reasoning_tool_checks_remain_untested(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    provider.model = "gpt-5.6-mini"
    async with _core_invoke_client(
        tmp_path, monkeypatch, provider.handle, adapter=OpenAIAdapter(native_openai=True),
    ) as (agent, client):
        monkeypatch.setitem(agent.llm_service.providers[0], "model", provider.model)
        response = await client.post(
            _URL, json=_probe(agent.did, model=provider.model, reasoning_setting="default"),
        )

        assert response.status_code == 200, response.text
        record = response.json()["route_conformance"]
        assert record["reasoning_setting"] == "default"
        assert record["serving_model"] == provider.model
        for name in ("native_tool_continuation", "streaming_with_tools"):
            check = record["checks"][name]
            assert check["declared"] is True
            assert check["status"] == "untested", (name, check)
            assert check["reason"] == "reasoning_setting_not_applied"
            [attempt] = check["attempts"]
            assert attempt["reasoning_effort"] == "none"
            assert attempt["sent"] is False
            assert attempt["http_status"] is None
            assert attempt["usage"] is None

        assert record["budget"]["requests_sent"] == len(provider.posts) == 5
        assert not any("tools" in post for post in provider.posts)
        assert record["checks"]["truncation"]["status"] == "confirmed"
        assert await suite.recent_conformance(agent) == [record]


@pytest.mark.asyncio
async def test_second_send_after_success_fails_and_stops_the_suite(tmp_path, monkeypatch):
    class RepeatingAdapter(OpenAIAdapter):
        async def get_response(self, **options):
            await super().get_response(**options)
            return await super().get_response(**options)

    provider = _Provider(httpx2)
    async with _core_invoke_client(
        tmp_path, monkeypatch, provider.handle, adapter=RepeatingAdapter(),
    ) as (agent, client):
        response = await client.post(_URL, json=_probe(agent.did))
        assert response.status_code == 200, response.text
        record = response.json()["route_conformance"]
        basic = record["checks"]["basic_turn"]
        assert basic["status"] == "failed"
        assert basic["reason"] == "extra_request"
        assert basic["attempts"][0]["http_status"] == 200
        assert record["checks"]["truncation"]["status"] == "untested"
        assert record["serving_model"] is None
        assert record["budget"]["requests_sent"] == len(provider.posts) == 1


@pytest.mark.asyncio
async def test_conformance_metric_requires_a_scoped_did(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, _):
        with monkeypatch.context() as scope:
            scope.setattr(agent, "did", None)
            with pytest.raises(AgentIdentityUnavailable):
                await agent.record_route_conformance({"budget": {"requests_sent": 1}})
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_invoke_route_conformance_refuses_expired_constitution_audit(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    async with _core_invoke_client(tmp_path, monkeypatch, provider.handle) as (agent, client):
        later = agent._constitution_now() + timedelta(hours=25)
        monkeypatch.setattr(agent, "_constitution_clock", lambda: later, raising=False)

        audit_calls = []

        async def fail_integrity_verification():
            audit_calls.append("integrity")
            return False, "fixture-verification-refused"

        monkeypatch.setattr(agent, "_verify_constitution_integrity", fail_integrity_verification)
        request_id = "conformance-expired-audit"
        response = await client.post(_URL, json=_probe(agent.did), headers={"X-Request-ID": request_id})

        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "route_conformance_unavailable"
        assert "normal audited turn" in response.json()["error"]["message"]
        assert provider.posts == []
        assert await agent.wait_for_request_completion(request_id) is RequestCompletionDisposition.COMPLETED
        assert audit_calls == []

        ordinary = await client.post(_URL, json=_ordinary_turn())
        assert ordinary.status_code == 200, ordinary.text
        assert "SAFE MODE ACTIVE" in ordinary.json()["response"]
        assert audit_calls == ["integrity"]
        assert provider.posts == []
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_invoke_route_conformance_stop_retires_the_active_request(tmp_path, monkeypatch):
    dispatched = asyncio.Event()
    provider = _Provider(httpx2)

    async def stall(request):
        provider.handle(request)
        dispatched.set()
        await asyncio.Future()

    request_id = "conformance-stop"
    async with _core_invoke_client(tmp_path, monkeypatch, stall) as (agent, client):
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            invocation = tasks.create_task(client.post(
                _URL, json=_probe(agent.did), headers={"X-Request-ID": request_id},
            ))
            await dispatched.wait()
            assert agent.cancel_current_request(request_id) is True

        response = invocation.result()
        assert response.status_code == 200, response.text
        assert response.headers["X-Request-ID"] == request_id
        assert response.json() == {
            "response": "Request stopped during execution.",
            "session_id": None, "model": None, "provider": None,
        }
        assert len(provider.posts) == 1
        assert await agent.wait_for_request_completion(request_id) is RequestCompletionDisposition.COMPLETED
        assert await suite.recent_conformance(agent) == []


@pytest.mark.asyncio
async def test_invoke_route_conformance_times_out_provider_but_awaits_accounting(tmp_path, monkeypatch):
    provider = _Provider(httpx2)
    timeout = 1
    monkeypatch.setattr(suite, "_ATTEMPT_TIMEOUT", timeout)

    async def handle(request):
        response = provider.handle(request)
        if provider.posts[-1].get("response_format"):
            await asyncio.sleep(timeout * 2)
        return response

    async with _core_invoke_client(tmp_path, monkeypatch, handle) as (agent, client):
        log_call = agent.llm_service._log_llm_call

        async def delayed_log(**kwargs):
            if kwargs["metadata"].get("probe") == "basic_turn":
                await asyncio.sleep(timeout * 2)
            await log_call(**kwargs)

        monkeypatch.setattr(agent.llm_service, "_log_llm_call", delayed_log)
        response = await client.post(_URL, json=_probe(agent.did))

        assert response.status_code == 200, response.text
        record = response.json()["route_conformance"]
        assert record["checks"]["basic_turn"]["status"] == "confirmed"
        assert record["checks"]["structured_output"]["status"] == "failed"
        assert record["checks"]["streaming_with_tools"]["status"] == "confirmed"
        assert await suite.recent_conformance(agent) == [record]
        calls = await agent.observability_store.query_llm_calls(agent_did=agent.did, model=_MODEL)
        assert any(call.metadata.get("probe") == "basic_turn" and call.success for call in calls)
        assert any(call.metadata.get("probe") == "structured_output" and not call.success for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(("sdk", "route_name"), [
    pytest.param(httpx, _ROUTE, id="core-httpx"),
    pytest.param(httpx2, _ROUTE, id="core-httpx2"),
    pytest.param(httpx2, "xai:api", id="installed-xai-plugin"),
])
async def test_invoke_route_conformance_uses_exact_wire_usage_and_publishes_scoped_evidence(
    tmp_path, monkeypatch, sdk, route_name,
):
    if route_name == "xai:api":
        if find_spec("kestrel_llm_xai") is None:
            pytest.skip("the separately installed xAI adapter is absent")
        from kestrel_llm_xai import XAIAdapter

        adapter = XAIAdapter()
    else:
        adapter = OpenAIAdapter()
    requires_reasoning_probe = adapter.provider_capabilities().supports_reasoning_control
    required_requests = 10 if requires_reasoning_probe else 9
    required_tokens = 9224 if requires_reasoning_probe else 8200
    provider = _Provider(sdk)
    fallback = _Provider(sdk)
    async with (
        booted_agent(tmp_path, name="Conformance", provenance="test:conformance", features=set()) as agent,
        AsyncOpenAI(
            api_key="fake", base_url="https://provider.invalid/v1",
            http_client=sdk.AsyncClient(transport=sdk.MockTransport(provider.handle)),
        ) as native,
        AsyncOpenAI(
            api_key="fake", base_url="https://fallback.invalid/v1",
            http_client=sdk.AsyncClient(transport=sdk.MockTransport(fallback.handle)),
        ) as spare,
    ):
        service = agent.llm_service
        routes = [_route(route_name, native, adapter), _route("openai:spare", spare, adapter)]
        monkeypatch.setattr(service, "providers", routes)
        monkeypatch.setattr(service, "config", {"route_priority": ["openai:spare", route_name]})
        monkeypatch.setenv("KESTREL_ROUTE_CONFORMANCE_AGENT_DID", agent.did)
        monkeypatch.delenv("KESTREL_LIVE_TESTS", raising=False)
        preference = service.get_model_preference()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(agent)), base_url="http://127.0.0.1",
            headers={"X-API-Key": "fixture-key"},
        ) as client:
            probe = _probe(agent.did, route=route_name)
            assert (await client.post(_URL, json=probe)).status_code == 404
            assert provider.posts == fallback.posts == []
            monkeypatch.setenv("KESTREL_LIVE_TESTS", "1")
            with monkeypatch.context() as scope:
                scope.setattr(agent, "_is_test_instance", False)
                assert (await client.post(_URL, json=probe)).status_code == 404

            for denied in (
                await client.post(_URL, json=_probe("did:test:different")),
                await client.post(_URL, json=probe, headers={"X-Forwarded-For": "127.0.0.1"}),
                await client.post(_URL, json=probe, headers={"Origin": "http://127.0.0.1"}),
                await client.post(_URL, json=probe, headers={"X-API-Key": "bad"}),
            ):
                assert denied.status_code == 404, denied.text
            assert (await client.post(_URL, json=_probe(agent.did, route="unavailable:api"))).status_code == 409
            for budget in (
                {"max_requests": required_requests - 1}, {"max_output_tokens": required_tokens - 1},
            ):
                short = await client.post(_URL, json=_probe(agent.did, route=route_name, **budget))
                assert short.status_code == 409, short.text
            assert provider.posts == fallback.posts == []

            response = await client.post(_URL, json=probe)
            assert response.status_code == 200, response.text
            record = response.json()["route_conformance"]
            assert record["transport"] == "chat_completions"
            assert record["serving_model"] == _MODEL, record
            assert record["reasoning_setting"] == _EFFORT
            assert record["budget"]["requests_sent"] == len(provider.posts) == required_requests
            assert record["budget"]["output_tokens_reserved"] == required_tokens
            assert all(check["status"] == "confirmed" or (
                name == "reasoning_control" and not requires_reasoning_probe
                and check["status"] == "untested"
            ) for name, check in record["checks"].items()), record
            assert all(payload["model"] == _MODEL for payload in provider.posts)
            assert record["checks"]["refusal"]["attempts"][0]["terminal"] == "refused"
            assert record["checks"]["truncation"]["attempts"][0]["terminal"] == "truncated"

            provider.overclaim_vision = True
            provider.refusal_as_text = True
            response = await client.post(_URL, json=probe)
            failed = response.json()["route_conformance"]
            assert failed["checks"]["vision"]["declared"] is True
            assert failed["checks"]["vision"]["status"] == "failed"
            assert failed["checks"]["vision"]["attempts"][0]["http_status"] == 400
            assert failed["checks"]["refusal"]["status"] == "failed"

            provider.model = "unexpected-serving-model"
            response = await client.post(_URL, json=probe)
            wrong = response.json()["route_conformance"]
            assert wrong["serving_model"] is None
            assert wrong["budget"]["requests_sent"] == 1
            assert wrong["checks"]["basic_turn"]["reason"] == "serving_identity_changed"
            assert wrong["checks"]["basic_turn"]["attempts"][0]["usage"]["serving_model"] == provider.model
            assert wrong["checks"]["streaming_with_tools"]["status"] == "untested"

            provider.model = _MODEL
            provider.omit_usage = True
            response = await client.post(_URL, json=probe)
            missing = response.json()["route_conformance"]
            assert missing["serving_model"] is None
            assert missing["checks"]["basic_turn"]["attempts"][0]["usage"] is None
            provider.omit_usage = False

            vendor, route = route_name.split(":")
            catalog = await client.get("/api/models", params={"vendor": vendor, "route": route})
            summary = await client.get("/api/observability/summary")
            assert catalog.status_code == summary.status_code == 200, (catalog.text, summary.text)
            for projection in (catalog.json(), summary.json()):
                assert projection["route_conformance"] == [missing, wrong, failed, record]
            routes[0]["capabilities"]["supports_vision"] = False
            provider.refusal_as_text = False
            optional = await client.post(_URL, json=_probe(agent.did, route=route_name, reasoning_setting="default"))
            optional_record = optional.json()["route_conformance"]
            assert optional_record["checks"]["vision"] == {
                "declared": False, "status": "untested", "reason": "not_declared", "attempts": [],
            }
            assert optional_record["checks"]["reasoning_control"] == {
                "declared": requires_reasoning_probe, "status": "untested", "attempts": [],
                "reason": "explicit_reasoning_setting_required" if requires_reasoning_probe else "not_declared",
            }
            assert optional_record["budget"]["requests_sent"] == 8
            assert fallback.posts == []
            assert service.get_model_preference() == preference


@pytest.mark.asyncio
async def test_wire_refuses_unbudgeted_request_model_change_and_second_send():
    provider = _Provider(httpx2)
    provider.return_retryable_error = True
    endpoint = "https://provider.invalid/v1/chat/completions"
    async with AsyncOpenAI(
        api_key="fake", base_url="https://provider.invalid/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(provider.handle)),
    ) as native:
        messages = [{"role": "user", "content": "synthetic fixture"}]
        pinned = {"model": _MODEL, "max_tokens": 8, "messages": messages}
        for payload, reason in (
            ({"model": _MODEL, "messages": messages}, "output_budget_not_applied"),
            ({**pinned, "model": "other"}, "request_model_mismatch"),
        ):
            wire = CompletionEvidence(
                native, model=_MODEL, reasoning_effort=None, output_cap=8, streaming=False,
            )
            async with wire.scoped_client() as http:
                with pytest.raises(WireRefusal, match=reason):
                    await http.post(endpoint, json=payload)
                with pytest.raises(WireRefusal, match=reason):
                    await http.post(endpoint, json=pinned)
        assert provider.posts == []
        wire = CompletionEvidence(
            native, model=_MODEL, reasoning_effort=None, output_cap=8, streaming=False,
        )
        async with wire.scoped_client() as http:
            response = await http.post(endpoint, json=pinned)
            assert response.status_code == 500
            with pytest.raises(WireRefusal, match="extra_request"):
                await http.post(endpoint, json=pinned)
        assert provider.posts == [pinned]
        assert not native._client.is_closed


def test_client_without_live_opt_in_cannot_open_transport(monkeypatch):
    monkeypatch.delenv("KESTREL_LIVE_TESTS", raising=False)
    monkeypatch.setenv("KESTREL_ROUTE_CONFORMANCE_API_KEY", "fixture-key")

    def unexpected(*args, **kwargs):
        pytest.fail("default execution opened a live HTTP client")

    monkeypatch.setattr(httpx, "Client", unexpected)
    with pytest.raises(SystemExit, match="2"):
        route_conformance.main(_CLI_ARGS)


@pytest.mark.parametrize("status", [409, 200], ids=["admission-refused", "stopped"])
def test_client_reports_unavailable_conformance_without_a_record(monkeypatch, capsys, status):
    monkeypatch.setenv("KESTREL_LIVE_TESTS", "1")
    monkeypatch.setenv("KESTREL_ROUTE_CONFORMANCE_API_KEY", "fixture-key")
    if status == 409:
        message = "Complete a normal audited turn before retrying."
        body = {"error": {"code": "route_conformance_unavailable", "message": message}}
    else:
        message = "Request stopped during execution."
        body = {"response": message, "session_id": None, "model": None, "provider": None}

    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body)))
    monkeypatch.setattr(httpx, "Client", lambda **_kwargs: client)

    assert route_conformance.main(_CLI_ARGS) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.strip() == message
