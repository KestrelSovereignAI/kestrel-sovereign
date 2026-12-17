import asyncio
import hmac
import logging

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from kestrel_sdk.channels.webhook import CHANNEL_WEBHOOK, ChannelCallback
from kestrel_sdk.isolated_feature import MAX_HOST_INGRESS_PAYLOAD_BYTES

from kestrel_sovereign.security.signed_channel import signed_channel_router


def signed(body):
    return {
        "content-type": "application/json",
        "x-hub-signature-256": "sha256=" + hmac.digest(b"key", body, "sha256").hex(),
    }


@pytest_asyncio.fixture
async def endpoint():
    app = FastAPI()
    received = []
    committed = []

    @app.middleware("http")
    async def verify_public_scope(request: Request, call_next):
        response = await call_next(request)
        if request.method == "GET":
            assert request.scope["query_string"] == b""
        return response

    async def normalize(name, payload):
        assert name == CHANNEL_WEBHOOK
        received.append(payload)
        return payload.get("batch")

    async def commit(callback):
        if callback.events[0].message_id == "unavailable":
            raise ConnectionError
        if callback.events[0].message_id == "slow":
            await asyncio.sleep(1)
        committed.append(callback)

    app.include_router(
        signed_channel_router(
            "/events",
            account="123",
            verify_token="confirm",
            signing_secret="key",
            normalize=normalize,
            admit=commit,
            timeout_seconds=0.1,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://example.org"
    ) as client:
        yield client, received, committed


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_requires_finite_timeout(timeout):
    async def reject(*_):
        pytest.fail("unconfigured router should never dispatch")

    with pytest.raises(ValueError, match="positive timeout"):
        signed_channel_router(
            "/events",
            account="123",
            verify_token="confirm",
            signing_secret="key",
            normalize=reject,
            admit=reject,
            timeout_seconds=timeout,
        )


@pytest.mark.asyncio
async def test_challenge_is_plaintext_and_does_not_dispatch(endpoint):
    client, received, committed = endpoint
    url = "/events?hub.mode=subscribe&hub.challenge=0042&hub.verify_token=confirm"
    result = await client.get(url)
    assert result.status_code == 200 and result.content == b"0042"
    assert result.headers["cache-control"] == "no-store"
    assert (await client.get(url + "x")).status_code == 403
    assert (await client.get(url + "&hub.mode=subscribe")).status_code == 400
    assert (await client.get("/events")).status_code == 400
    assert not received and not committed


@pytest.mark.asyncio
async def test_verifies_original_bytes_before_normalizing(endpoint):
    client, received, committed = endpoint
    raw = b'{"x": 1}'
    headers = signed(raw)
    assert (await client.post("/events", content=b'{"x":1}', headers=headers)).status_code == 403
    assert (await client.post("/events", content=raw)).status_code == 403
    repeated = [*headers.items(), ("x-hub-signature-256", headers["x-hub-signature-256"])]
    assert (await client.post("/events", content=raw, headers=repeated)).status_code == 403
    headers["content-type"] = "text/plain"
    assert (await client.post("/events", content=raw, headers=headers)).status_code == 415
    for body, status in [
        (b"[]", 400),
        (b"{", 400),
        (b'{"x":1,"x":2}', 400),
        (b"x" * (MAX_HOST_INGRESS_PAYLOAD_BYTES + 1), 413),
    ]:
        assert (await client.post("/events", content=body, headers=signed(body))).status_code == status
    assert not received and not committed


@pytest.mark.asyncio
async def test_authenticated_rejection_signal_contains_no_payload(endpoint, caplog):
    client, _, committed = endpoint
    caplog.set_level(logging.WARNING)
    body = b'{"private":"must-not-appear"}'
    assert (await client.post("/events", content=body, headers=signed(b"{}"))).status_code == 403
    assert not caplog.records
    assert (await client.post("/events", content=body, headers=signed(body))).status_code == 400
    assert [r.message for r in caplog.records] == ["Authenticated channel callback rejected by normalizer"]
    assert not committed


@pytest.mark.asyncio
@pytest.mark.parametrize("message_id,status", [("ok", 200), ("unavailable", 503), ("slow", 503)])
async def test_success_requires_durable_handoff(endpoint, message_id, status):
    client, received, committed = endpoint
    body = (
        '{"batch":{"account":"123", "events":[{"kind":"text","timestamp":12,'
        '"message_id":"' + message_id + '","text":"Olá","peer":"peer"}]}}'
    ).encode()
    result = await client.post("/events", content=body, headers=signed(body))
    assert result.status_code == status and not result.content
    assert len(received) == 1
    assert committed == ([ChannelCallback.from_payload(received[0]["batch"])] if status == 200 else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body,status",
    [
        (b"{}", 400),
        (b'{"batch":{"account":"123","events":[]}}', 200),
        (b'{"batch":{"account":"456","events":[]}}', 403),
        (b'{"batch":{"account":"123","events":[],"tenant_id":"other"}}', 503),
    ],
)
async def test_rejected_ignored_and_wrong_account_batches_never_commit(endpoint, body, status):
    client, received, committed = endpoint
    result = await client.post("/events", content=body, headers=signed(body))
    assert result.status_code == status
    assert len(received) == 1 and not committed


@pytest.mark.asyncio
async def test_revalidate_normalizer_on_first_callback_after_child_exit():
    import sys
    from contextlib import asynccontextmanager

    from kestrel_sovereign.security.signed_channel import isolated_channel_router

    service = """
import asyncio
from kestrel_sdk.channels.webhook import CHANNEL_WEBHOOK
from kestrel_sdk.isolated_feature import IsolatedFeatureService

service = IsolatedFeatureService(name="channel", version="1")

async def events(payload):
    return payload

service.register_host_ingress(CHANNEL_WEBHOOK, events)
asyncio.run(service.run_stdio())
"""
    workers = []

    @asynccontextmanager
    async def ready(worker):
        workers.append(worker)
        yield

    async def admit(batch):
        pytest.fail("Empty callbacks have no work")

    app = FastAPI()
    app.include_router(isolated_channel_router(
        "/msg", command=[sys.executable, "-I", "-c", service], config={}, account="test",
        verify_token="token", signing_secret="key", admit=admit, on_ready=ready,
    ))
    body = b'{"account":"test","events":[]}'
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test.local"
    ) as client:
        assert (await client.post("/msg", content=body, headers=signed(body))).status_code == 200
        original = workers[0].process
        original.terminate()
        await asyncio.wait_for(original.wait(), 5)
        assert (await client.post("/msg", content=body, headers=signed(body))).status_code == 200
        assert workers[0].process is not original
