"""A single mutually authenticated, bound and bounded TLS connection.

Peer pins and the operation commitment come from an independently trusted
composition root. This is transport, not authorization to do an operation.
Disconnect is irrevocable for this object and says nothing about remote cleanup.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import secrets
import ssl
import struct
from collections.abc import Awaitable, Callable
from enum import IntEnum
from typing import TypeVar

from kestrel_sovereign._async_ownership import (
    OwnedOperation,
    cancel_owned_task,
    is_owned_task_cancellation,
    raise_owned_outcome,
)
from kestrel_sovereign.execution_custody import require_native_execution_admission

CHANNEL_ALPN = "kestrel-peer/1"
MAX_CHANNEL_PAYLOAD = 128 * 1024
MAX_CHANNEL_LIFETIME_SECONDS = 24 * 60 * 60

_T = TypeVar("_T")
_HEADER = struct.Struct("!BI")
_DIGEST_BYTES = 32
_HELLO, _MESSAGE, _CREDIT = 1, 2, 3
_HELLO_BYTES = 1 + 2 * _DIGEST_BYTES


class AuthenticatedChannelError(ConnectionError):
    """The original connection cannot provide further transport."""


class ChannelRole(IntEnum):
    LISTENER = 1
    CONNECTOR = 2


def _digest(value: str) -> bytes:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("channel pins require an exact lowercase SHA-256")
    return bytes.fromhex(value)


class AuthenticatedChannel(asyncio.Protocol):
    """A one-shot asyncio protocol. The composition root owns connect/listen.

    Both peers demand fresh TLS 1.3, CERT_REQUIRED, the dedicated ALPN and a
    configured SHA-256 of the peer's DER leaf. The peers mutually confirm the
    same opaque operation commitment and contribute a nonce. Every subsequent
    frame binds that unique exchange. Each direction has one frame of credit.
    Credit means received by the peer transport consumer, not job permission,
    processing, artifact acceptance or cleanup.
    """

    def __init__(
        self, *, role: ChannelRole, binding_sha256: str, peer_certificate_sha256: str,
        timeout_seconds: float, max_payload_bytes: int = MAX_CHANNEL_PAYLOAD,
    ) -> None:
        if type(role) is not ChannelRole:
            raise ValueError("channel role must be explicit")
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= MAX_CHANNEL_LIFETIME_SECONDS:
            raise ValueError("channel requires a finite positive original lifetime")
        if type(max_payload_bytes) is not int or not 0 < max_payload_bytes <= MAX_CHANNEL_PAYLOAD:
            raise ValueError("channel payload budget is outside the supported bound")
        self._binding = _digest(binding_sha256)
        self._peer_pin = _digest(peer_certificate_sha256)
        self._role = role
        self._max_payload = max_payload_bytes
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()
        self._lost = asyncio.Event()
        self._closed = asyncio.Event()
        self._transport: asyncio.Transport | None = None
        self._failure: str | None = None
        self._local_nonce = secrets.token_bytes(_DIGEST_BYTES)
        self._session: bytes | None = None
        self._incoming = bytearray()
        self._header: tuple[int, int] | None = None
        self._mailbox: bytes | None = None
        self._awaiting_credit = False
        self._paused = False
        self._write_pressure_generation = 0
        self._sending = False
        self._receiving = False
        self._operating = False
        self._operation: asyncio.Task | None = None
        self._deadline = self._loop.time() + timeout_seconds
        self._timer = self._loop.call_at(self._deadline, self._retire, "original channel lifetime expired")

    def __reduce_ex__(self, protocol: int):
        raise TypeError("the original authenticated channel cannot be copied or serialized")

    @property
    def role(self) -> ChannelRole:
        return self._role

    @property
    def is_listener(self) -> bool:
        return self._role is ChannelRole.LISTENER

    @property
    def binding_sha256(self) -> str:
        return self._binding.hex()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        if not isinstance(transport, asyncio.Transport):
            self._retire("channel requires an original asyncio stream transport")
            transport.close()
            return
        if self._failure is not None or self._transport is not None:
            transport.abort()
            return
        self._transport = transport
        tls = transport.get_extra_info("ssl_object")
        peer = tls.getpeercert(binary_form=True) if isinstance(tls, ssl.SSLObject) else None
        if (
            not peer or tls.version() != "TLSv1.3" or tls.session_reused
            or tls.server_side is not (self._role is ChannelRole.LISTENER)
            or tls.context.verify_mode != ssl.CERT_REQUIRED
            or tls.selected_alpn_protocol() != CHANNEL_ALPN
            or not secrets.compare_digest(hashlib.sha256(peer).digest(), self._peer_pin)
        ):
            self._retire("channel TLS peer or protocol was not authenticated")
            return
        self._write(_HELLO, bytes((self._role,)) + self._binding + self._local_nonce)

    def connection_lost(self, exc: Exception | None) -> None:
        self._retire("original TLS transport disconnected", abort=False)
        self._closed.set()

    def eof_received(self) -> bool:
        self._retire("original TLS transport reached EOF")
        return False

    def pause_writing(self) -> None:
        if not self._paused:
            self._paused = True
            self._write_pressure_generation += 1

    def resume_writing(self) -> None:
        if self._paused:
            self._paused = False
            self._write_pressure_generation += 1
        self._changed.set()

    def _retire(self, reason: str, *, abort: bool = True) -> None:
        if self._failure is not None:
            return
        self._failure = reason
        self._incoming.clear()
        self._header = None
        self._mailbox = None
        self._timer.cancel()
        self._lost.set()
        self._changed.set()
        if self._transport is None:
            self._closed.set()
        elif abort:
            self._transport.abort()
        if self._operation is not None and self._operation is not asyncio.current_task(loop=self._loop):
            cancel_owned_task(self._operation)

    def _require_transport(self) -> asyncio.Transport:
        if asyncio.get_running_loop() is not self._loop:
            raise AuthenticatedChannelError("channel is outside its original event loop")
        if self._loop.time() >= self._deadline:
            self._retire("original channel lifetime expired")
        if self._failure is not None:
            raise AuthenticatedChannelError(self._failure)
        transport = self._transport
        if transport is None or transport.is_closing():
            self._retire("original TLS transport is unavailable")
            raise AuthenticatedChannelError(self._failure)
        return transport

    def require_live(self) -> None:
        self._require_transport()
        if self._session is None:
            raise AuthenticatedChannelError("channel operation commitment is not confirmed")

    def withdraw(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise AuthenticatedChannelError("channel is outside its original event loop")
        self._retire("original channel withdrawn")

    async def wait_ready(self) -> str:
        try:
            while self._session is None and self._failure is None:
                self._changed.clear()
                await self._changed.wait()
            self.require_live()
            assert self._session is not None
            return self._session.hex()
        except asyncio.CancelledError:
            self.withdraw()
            raise

    async def wait_lost(self) -> None:
        """Observe permanent local withdrawal or observed loss (no close ACK)."""
        if asyncio.get_running_loop() is not self._loop:
            raise AuthenticatedChannelError("channel is outside its original event loop")
        await self._lost.wait()

    async def wait_closed(self) -> None:
        """Join an attached transport; the connector still owns handshake I/O."""
        if asyncio.get_running_loop() is not self._loop:
            raise AuthenticatedChannelError("channel is outside its original event loop")
        await self._closed.wait()

    def _write(self, kind: int, body: bytes) -> None:
        try:
            self._require_transport().write(_HEADER.pack(kind, len(body)) + body)
        except OSError:
            self._retire("original TLS transport write failed")

    def _length_allowed(self, kind: int, size: int) -> bool:
        if self._session is None:
            return kind == _HELLO and size == _HELLO_BYTES
        return (kind == _CREDIT and size == _DIGEST_BYTES) or (
            kind == _MESSAGE and _DIGEST_BYTES < size <= _DIGEST_BYTES + self._max_payload
        )

    def data_received(self, data: bytes) -> None:
        if self._loop.time() >= self._deadline:
            self._retire("original channel lifetime expired")
            return
        remaining = memoryview(data)
        while remaining and self._failure is None:
            target = _HEADER.size if self._header is None else self._header[1]
            take = min(target - len(self._incoming), len(remaining))
            self._incoming.extend(remaining[:take])
            remaining = remaining[take:]
            if len(self._incoming) < target:
                break
            if self._header is None:
                kind, size = _HEADER.unpack(self._incoming)
                self._incoming.clear()
                if not self._length_allowed(kind, size):
                    self._retire("invalid bounded channel frame")
                    return
                self._header = kind, size
            else:
                kind, _ = self._header
                body = bytes(self._incoming)
                self._header = None
                self._incoming.clear()
                self._accept(kind, body)

    def _accept(self, kind: int, body: bytes) -> None:
        if kind == _HELLO:
            listener = self._role is ChannelRole.LISTENER
            expected_peer = ChannelRole.CONNECTOR if listener else ChannelRole.LISTENER
            if body[0] != expected_peer or not secrets.compare_digest(body[1:33], self._binding):
                self._retire("channel operation commitment or peer role differs")
                return
            peer_nonce = body[33:]
            nonces = self._local_nonce + peer_nonce if listener else peer_nonce + self._local_nonce
            self._session = hashlib.sha256(b"kestrel-peer/1\0" + self._binding + nonces).digest()
        elif self._session is None or not secrets.compare_digest(body[:_DIGEST_BYTES], self._session):
            self._retire("frame does not bind the original authenticated channel")
            return
        elif kind == _MESSAGE and self._mailbox is None:
            self._mailbox = body[_DIGEST_BYTES:]
        elif kind == _CREDIT and self._awaiting_credit:
            self._awaiting_credit = False
        else:
            self._retire("channel frame exceeds its original credit")
            return
        self._changed.set()

    async def send(
        self, payload: bytes, *, before_write: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Send one frame; revalidate a protected write after any backpressure.

        The original owner's optional guard must be safe to recheck. A
        refusal retires the channel; neither a queued frame nor a prior
        successful check is permission to emit when pressure clears.
        """
        self.require_live()
        if type(payload) is not bytes or not 0 < len(payload) <= self._max_payload:
            raise ValueError("channel payload is outside the configured bound")
        if self._sending:
            raise AuthenticatedChannelError("channel already has an original sender")
        self._sending = True
        try:
            while True:
                while self._paused or self._awaiting_credit:
                    self.require_live()
                    self._changed.clear()
                    await self._changed.wait()
                self.require_live()
                if before_write is not None:
                    pressure = self._write_pressure_generation
                    try:
                        await before_write()
                    except BaseException:
                        self.withdraw()
                        raise
                    self.require_live()
                    # Even a complete pause/resume pulse during that await
                    # invalidates the earlier check, though currently writable.
                    if (
                        self._paused
                        or self._awaiting_credit
                        or self._write_pressure_generation != pressure
                    ):
                        continue
                # No scheduling boundary between the final check and
                # synchronous handoff to the original TLS transport.
                self._awaiting_credit = True
                assert self._session is not None
                self._write(_MESSAGE, self._session + payload)
                self.require_live()
                return
        except asyncio.CancelledError:
            self.withdraw()
            raise
        finally:
            self._sending = False

    async def receive(self) -> bytes:
        self.require_live()
        if self._receiving:
            raise AuthenticatedChannelError("channel already has an original receiver")
        self._receiving = True
        try:
            # CREDIT and data share the same write budget. Do not release the
            # mailbox (or advertise another inbound credit) while the original
            # output is paused. At most one consumed frame can trigger a write.
            while self._mailbox is None or self._paused:
                self.require_live()
                self._changed.clear()
                await self._changed.wait()
            self.require_live()
            result, self._mailbox = self._mailbox, None
            assert result is not None and self._session is not None
            self._write(_CREDIT, self._session)
            self.require_live()
            return result
        except asyncio.CancelledError:
            self.withdraw()
            raise
        finally:
            self._receiving = False

    async def run_while_live(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        """Withdraw on loss, then physically join the one original local task.

        The operation must in turn own/join any subordinate resource. This is
        ordinary Work under the caller's trusted gates, not a cleanup-only
        admission, acknowledgement from the remote peer or capacity release.
        """
        self.require_live()
        if self._operating:
            raise AuthenticatedChannelError("channel already has an original operation")
        self._operating = True
        completed = False

        async def owned():
            self.require_live()
            await require_native_execution_admission()
            self.require_live()
            return await operation()

        try:
            original = OwnedOperation(owned(), retain_originals=True, retirement_resource=self)
            self._operation = original.task
            if self._failure is not None and self._operation is not None:
                cancel_owned_task(self._operation)
            outcome = await original.observe(cancel_on_caller_cancellation=lambda _: self.withdraw())
            if self._failure is not None and outcome.cancellation is None and is_owned_task_cancellation(self._operation, outcome.error):
                raise AuthenticatedChannelError(self._failure) from outcome.error
            value = raise_owned_outcome(outcome, operation="authenticated channel operation", retain_originals=True)
            self.require_live()
            completed = True
            return value
        finally:
            self._operation = None
            self._operating = False
            if not completed:
                self.withdraw()
