"""Boundary checks for protected ASGI delivery; not a deployed stream proof."""

from types import SimpleNamespace

import pytest

from kestrel_sovereign.endpoints.core_mobile import CoreMobileDeliveryMiddleware, _DELIVERY
from kestrel_sovereign.security.mobile_session_store import MobileSessionUnavailable


class RevocableOwner:
    def __init__(self):
        self.current = True

    async def check(self, _binding):
        if not self.current:
            raise MobileSessionUnavailable("Fixture permission withdrawn")


def scope_for(kind, owner):
    return {"type": kind, "path": "/api/mobile/agents/fixture", "state": {},
            "app": SimpleNamespace(state=SimpleNamespace(core_mobile=owner))}


@pytest.mark.asyncio
@pytest.mark.parametrize("withdraw_at", ["before_headers", "after_headers", "after_first_body"])
async def test_late_protected_bytes_are_not_admitted_after_withdrawal(withdraw_at):
    owner = RevocableOwner()
    admitted = []

    async def downstream(scope, _, send):
        scope["state"][_DELIVERY] = object()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        if withdraw_at == "before_headers":
            owner.current = False
        await send({"type": "http.response.body", "body": b"first", "more_body": True})
        await send({"type": "http.response.body", "body": b"late", "more_body": False})

    async def transport(message):
        admitted.append(message)
        if ((withdraw_at == "after_headers" and message["type"] == "http.response.start")
                or (withdraw_at == "after_first_body" and message.get("body") == b"first")):
            owner.current = False

    async def unused_receive():
        pytest.fail("Delivery should not need a request frame")

    app = CoreMobileDeliveryMiddleware(downstream)
    if withdraw_at == "before_headers":
        await app(scope_for("http", owner), unused_receive, transport)
        assert admitted[0]["status"] == 404
    else:
        with pytest.raises(MobileSessionUnavailable):
            await app(scope_for("http", owner), unused_receive, transport)
        assert admitted[0]["status"] == 200
    assert b"late" not in [m.get("body") for m in admitted]
    assert (b"first" in [m.get("body") for m in admitted]) == (withdraw_at == "after_first_body")


@pytest.mark.asyncio
async def test_websocket_refused_only_in_first_proof_lane():
    calls = []

    async def downstream(*_):
        calls.append("regular websocket")

    async def transport(message):
        assert message == {"type": "websocket.close", "code": 1008}
        calls.append("closed")

    app = CoreMobileDeliveryMiddleware(downstream)
    await app(scope_for("websocket", RevocableOwner()), None, transport)
    await app(scope_for("websocket", None), None, transport)
    assert calls == ["closed", "regular websocket"]


@pytest.mark.asyncio
async def test_device_success_without_delivery_binding_fails_closed():
    admitted = []

    async def downstream(_scope, _, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"unbound", "more_body": False})

    async def transport(message):
        admitted.append(message)

    app = CoreMobileDeliveryMiddleware(downstream)
    await app(scope_for("http", RevocableOwner()), None, transport)
    assert admitted[0]["status"] == 503
    assert admitted[-1]["body"] != b"unbound"
