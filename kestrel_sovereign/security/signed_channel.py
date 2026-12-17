"""Host-owned WebSub challenge and signed channel ingress, before tenant selection."""

import asyncio
import hmac
import json
import logging
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field

from fastapi import APIRouter, FastAPI, Request, Response
from kestrel_sdk.channels.webhook import CHANNEL_WEBHOOK, ChannelCallback
from kestrel_sdk.isolated_feature import (
    MAX_HOST_INGRESS_PAYLOAD_BYTES,
    IsolatedFeatureClient,
    ProtocolError,
    SubprocessIsolatedFeatureClient,
)
from kestrel_sdk.isolated_feature.protocol import validate_host_ingress_payload
from pydantic import ValidationError

from kestrel_sovereign.security.request_body import (
    InvalidJSONRequest,
    JSONRequestTooLarge,
    read_json_bytes,
)

from .webhook_auth import HMACSignatureAuth


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate callback field")
    return values


def signed_channel_router(
    path: str,
    *,
    account: str,
    verify_token: str,
    signing_secret: str,
    normalize: Callable[[str, object], Awaitable[object]],
    admit: Callable[[ChannelCallback], Awaitable[None]],
    timeout_seconds: float = 10,
) -> APIRouter:
    """Acknowledge only after the embedding host commits its account-scoped batch.

    Use an isolated, account-scoped normalizer, never an arbitrary agent proxy.
    A null response rejects the entire callback. A failed handoff must raise.
    """
    if not (
        account and verify_token and signing_secret and math.isfinite(timeout_seconds) and timeout_seconds > 0
    ):
        raise ValueError("Signed channel requires account, credentials and a positive timeout")
    auth = HMACSignatureAuth({"secret": signing_secret})
    log = logging.getLogger(__name__)
    router = APIRouter(include_in_schema=False)

    @router.get(path)
    async def challenge(request: Request) -> Response:
        query = request.query_params
        # ASGI servers can build their access log from this scope at response
        # time. Do not leave the challenge token there, even on rejection.
        request.scope["query_string"] = b""
        if any(len(query.getlist(key)) != 1 for key in ("hub.mode", "hub.verify_token", "hub.challenge")):
            return Response(status_code=400)
        if query["hub.mode"] != "subscribe" or not hmac.compare_digest(
            query["hub.verify_token"].encode(), verify_token.encode()
        ):
            return Response(status_code=403)
        value = query["hub.challenge"]
        if not value or len(value) > 512:
            return Response(status_code=400)
        return Response(value, media_type="text/plain", headers={"Cache-Control": "no-store"})

    @router.post(path)
    async def receive(request: Request) -> Response:
        signatures = request.headers.getlist(auth.header_name)
        if len(signatures) != 1 or not signatures[0].isascii() or not signatures[0].startswith(auth.prefix):
            return Response(status_code=403)
        try:
            body = await read_json_bytes(request, max_bytes=MAX_HOST_INGRESS_PAYLOAD_BYTES)
        except JSONRequestTooLarge:
            return Response(status_code=413)
        except InvalidJSONRequest:
            return Response(status_code=415)
        if not auth.validate(headers={auth.header_name: signatures[0]}, body=body, source_ip=""):
            return Response(status_code=403)
        try:
            payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
            if not isinstance(payload, dict):
                return Response(status_code=400)
            validate_host_ingress_payload(payload)
        except (ValueError, RecursionError):
            return Response(status_code=400)
        try:
            async with asyncio.timeout(timeout_seconds):
                result = await normalize(CHANNEL_WEBHOOK, payload)
                if result is None:
                    # An authenticated delivery can still address a different account.
                    # Distinguish this from a bad signature without logging provider data.
                    log.warning("Authenticated channel callback rejected by normalizer")
                    return Response(status_code=400)
                try:
                    callback = ChannelCallback.from_payload(result)
                except (ValidationError, ProtocolError):
                    return Response(status_code=503)
                if callback.account != account:
                    return Response(status_code=403)
                if callback.events:
                    await admit(callback)
        except (ProtocolError, TimeoutError, ConnectionError):
            return Response(status_code=503)
        return Response(status_code=200)

    return router


@dataclass
class _ChannelWorker(SubprocessIsolatedFeatureClient):
    """Use SDK generation recovery for both inbound normalization and outbound formatting."""

    _ready_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _validated: IsolatedFeatureClient | None = field(default=None, init=False, repr=False)

    async def ready(self) -> IsolatedFeatureClient:
        async with self._ready_lock:
            # SDK start is idempotent and retires a child whose stream ended.
            await self.start()
            client = self.client
            if client is None or not client.supports_host_ingress_name(CHANNEL_WEBHOOK):
                raise ProtocolError("Isolated service lacks the channel webhook capability")
            if client is not self._validated:
                if self._validated and client.host_ingress_capabilities != self._validated.host_ingress_capabilities:
                    raise ProtocolError("Channel capabilities changed during recovery")
                if await self.list_tools():
                    raise ProtocolError("A channel webhook normalizer cannot expose tools")
                self._validated = client
            return client

    async def call_host_ingress(self, name: str, payload=None):
        try:
            client = await self.ready()
        except (OSError, RuntimeError) as exc:
            raise ConnectionError("Channel worker unavailable") from exc
        return await client.call_host_ingress(name, payload)

    invoke_host_ingress = call_host_ingress


def isolated_channel_router(
    path: str,
    *,
    command: list[str],
    config: dict,
    account: str,
    verify_token: str,
    signing_secret: str,
    admit: Callable[[ChannelCallback], Awaitable[None]],
    on_ready: Callable[[SubprocessIsolatedFeatureClient], AbstractAsyncContextManager] | None = None,
) -> APIRouter:
    """Own one private, tool-free normalizer per worker, without inheriting host credentials."""
    worker = _ChannelWorker(command, env={}, config=config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            await worker.ready()
            async with on_ready(worker) if on_ready else nullcontext():
                yield
        finally:
            await worker.stop()

    router = APIRouter(lifespan=lifespan, include_in_schema=False)
    router.include_router(
        signed_channel_router(
            path,
            account=account,
            verify_token=verify_token,
            signing_secret=signing_secret,
            normalize=worker.call_host_ingress,
            admit=admit,
        )
    )
    return router
