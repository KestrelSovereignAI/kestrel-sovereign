"""Real mutually authenticated loopback sockets, no deployed credentials."""

import asyncio
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from kestrel_sovereign.authenticated_channel import (
    CHANNEL_ALPN,
    AuthenticatedChannel,
    AuthenticatedChannelError,
    ChannelRole,
)
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ProcessRuntimeExecutionFence,
    bind_execution_cleanup,
    bind_execution_custody,
    bind_native_execution_admission_snapshot,
)
from tests.utils.tls import make_mutual_tls_contexts


@asynccontextmanager
async def _original_peers(
    directory, *, listener_binding="a" * 64, connector_binding="a" * 64, override_pin=None,
    alpn=CHANNEL_ALPN, timeout=10, tls=None,
):
    listener_tls, connector_tls, listener_pin, connector_pin = (
        make_mutual_tls_contexts(directory, alpn=alpn) if tls is None else tls
    )
    loop = asyncio.get_running_loop()
    listeners = []

    def listen():
        listener = AuthenticatedChannel(
            role=ChannelRole.LISTENER, binding_sha256=listener_binding,
            peer_certificate_sha256=override_pin or listener_pin, timeout_seconds=timeout,
        )
        listeners.append(listener)
        return listener

    connector = AuthenticatedChannel(
        role=ChannelRole.CONNECTOR, binding_sha256=connector_binding,
        peer_certificate_sha256=connector_pin, timeout_seconds=timeout,
    )
    server = await loop.create_server(listen, "127.0.0.1", 0, ssl=listener_tls, ssl_handshake_timeout=3)
    async with server, asyncio.timeout(10):
        try:
            await loop.create_connection(
                lambda: connector, "127.0.0.1", server.sockets[0].getsockname()[1],
                ssl=connector_tls, server_hostname="localhost", ssl_handshake_timeout=3,
            )
            assert len(listeners) == 1
            yield listeners[0], connector
        finally:
            for channel in (*listeners, connector):
                channel.withdraw()
            for channel in (*listeners, connector):
                await channel.wait_closed()


async def test_one_pinned_connection_moves_bounded_bidirectional_frames(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        identity = await listener.wait_ready()
        assert len(identity) == 64 and identity == await connector.wait_ready()
        assert listener.role is ChannelRole.LISTENER and listener.binding_sha256 == "a" * 64
        await listener.send(b"first")
        entered = asyncio.Event()

        async def send_second():
            entered.set()
            await listener.send(b"second" * 13000)  # crosses real TLS-record boundaries

        async with asyncio.TaskGroup() as group:
            second = group.create_task(send_second())
            await entered.wait()
            assert not second.done()
            assert await connector.receive() == b"first"
            await second
        assert await connector.receive() == b"second" * 13000
        await connector.send(b"confirmed")
        assert await listener.receive() == b"confirmed"
        with pytest.raises(ValueError, match="budget|bound"):
            await listener.send(b"")


@pytest.mark.parametrize("mismatch", ["peer-pin", "binding", "alpn"])
async def test_transport_never_admits_wrong_peer_protocol_or_original_commitment(tmp_path, mismatch):
    options = {
        "peer-pin": {"override_pin": "b" * 64},
        "binding": {"connector_binding": "c" * 64},
        "alpn": {"alpn": "other-protocol/1"},
    }
    async with _original_peers(tmp_path, timeout=0.5, **options[mismatch]) as peers:
        for channel in peers:
            with pytest.raises(AuthenticatedChannelError):
                await channel.wait_ready()
            with pytest.raises(AuthenticatedChannelError):
                await channel.send(b"refused")


async def test_receive_does_not_emit_credit_while_original_output_is_paused(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        await connector.send(b"bounded mailbox")
        listener.pause_writing()  # drive the protocol's actual flow-control boundary
        entered = asyncio.Event()

        async def receive_first():
            entered.set()
            return await listener.receive()

        async with asyncio.TaskGroup() as group:
            first = group.create_task(receive_first())
            second = group.create_task(connector.send(b"requires new credit"))
            try:
                await entered.wait()
                # Join a same-transport notification to establish actual
                # delivery of the pending TLS message, not a scheduler guess.
                while listener._mailbox is None and not first.done():
                    await asyncio.sleep(0)
                await asyncio.sleep(0)  # let the notified receiver reach the paused boundary
                assert not first.done() and not second.done(), "paused TLS output emitted a premature credit"
            finally:
                listener.resume_writing()
            assert await first == b"bounded mailbox"
            await second
        assert await listener.receive() == b"requires new credit"


@pytest.mark.parametrize("pressure", ["pause", "credit"])
async def test_original_egress_refuses_revocation_while_write_is_waiting(tmp_path, pressure):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        if pressure == "credit":
            await listener.send(b"preceding allowed frame")
        else:
            listener.pause_writing()
        entered = asyncio.Event()
        revoked = asyncio.Event()
        checks = []

        async def require_original_work():
            checks.append(revoked.is_set())
            if revoked.is_set():
                raise ExecutionAuthorityError("original egress was revoked")

        async def send_protected():
            entered.set()
            with pytest.raises(ExecutionAuthorityError, match="original egress was revoked"):
                await listener.send(b"protected fixture", before_write=require_original_work)

        async with asyncio.TaskGroup() as group:
            sending = group.create_task(send_protected())
            await entered.wait()
            assert not sending.done()
            assert checks == []
            revoked.set()
            if pressure == "credit":
                assert await connector.receive() == b"preceding allowed frame"
            else:
                listener.resume_writing()
        assert checks == [True]
        assert not listener._awaiting_credit
        with pytest.raises(AuthenticatedChannelError):
            await connector.receive()
        with pytest.raises(AuthenticatedChannelError):
            await listener.send(b"replacement", before_write=require_original_work)


async def test_original_egress_checks_again_after_pressure_inside_guard(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        checked = asyncio.Event()
        continue_check = asyncio.Event()
        calls = []

        async def require_original_work():
            calls.append(True)
            if len(calls) == 1:
                checked.set()
                await continue_check.wait()

        async with asyncio.TaskGroup() as group:
            sending = group.create_task(
                listener.send(b"protected once", before_write=require_original_work)
            )
            await checked.wait()
            listener.pause_writing()
            continue_check.set()
            await asyncio.sleep(0)
            assert not sending.done()
            listener.resume_writing()
        assert calls == [True, True]
        assert await connector.receive() == b"protected once"


async def test_original_egress_rechecks_after_pause_and_resume_during_guard(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        observed, proceed = asyncio.Event(), asyncio.Event()
        calls = []

        async def require_original_work():
            calls.append(True)
            if len(calls) == 1:
                observed.set()
                await proceed.wait()
            else:
                raise ExecutionAuthorityError("earlier output check was withdrawn")

        async def send_protected():
            with pytest.raises(ExecutionAuthorityError, match="output check was withdrawn"):
                await listener.send(b"protected fixture", before_write=require_original_work)

        async with asyncio.TaskGroup() as group:
            group.create_task(send_protected())
            await observed.wait()
            listener.pause_writing()
            listener.resume_writing()
            proceed.set()
        assert calls == [True, True]
        assert not listener._awaiting_credit
        with pytest.raises(AuthenticatedChannelError):
            await connector.receive()


async def test_disconnect_withdraws_input_and_does_not_return_before_original_local_cleanup(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        entered, finalizing, confirm = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def original_source():
            entered.set()
            try:
                await listener.receive()
                pytest.fail("disconnected source accepted more input")
            finally:
                finalizing.set()
                await confirm.wait()

        async def source_scope():
            with pytest.raises(AuthenticatedChannelError):
                await listener.run_while_live(original_source)

        async with asyncio.TaskGroup() as group:
            original = group.create_task(source_scope())
            try:
                await entered.wait()
                connector.withdraw()
                await listener.wait_lost()
                await finalizing.wait()
                await listener.wait_closed()
                assert not original.done()
                with pytest.raises(AuthenticatedChannelError):
                    listener.require_live()
                with pytest.raises(AuthenticatedChannelError):
                    await listener.receive()
            finally:
                confirm.set()


def test_original_disconnect_does_not_load_the_agent_tool_or_storage_stack(tmp_path):
    checkout = Path(__file__).resolve().parents[2]
    script = """
import asyncio
import importlib.abc
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
unavailable = (
    'kestrel_sovereign.tools.effect_journal', 'kestrel_sovereign.tool_effect_store',
    'kestrel_sovereign.storage', 'kestrel_sovereign.llm', 'openai',
)

class StandaloneWorkerImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in unavailable):
            raise ModuleNotFoundError('standalone worker cannot import ' + fullname, name=fullname)

assert not any(name in sys.modules for name in unavailable)
sys.meta_path.insert(0, StandaloneWorkerImports())
from tests.unit.test_authenticated_channel import (
    test_disconnect_withdraws_input_and_does_not_return_before_original_local_cleanup,
)
asyncio.run(test_disconnect_withdraws_input_and_does_not_return_before_original_local_cleanup(Path.cwd()))
assert not any(name in sys.modules for name in unavailable)
"""
    outcome = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(checkout)],
        cwd=tmp_path, capture_output=True, text=True, timeout=20, check=False,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr


async def test_original_operation_refusal_retires_channel_without_another_attempt(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        original = ValueError("original source refused input")

        async def refuse():
            raise original

        with pytest.raises(ValueError, match="source refused") as failure:
            await listener.run_while_live(refuse)
        assert failure.value is original
        await connector.wait_lost()
        with pytest.raises(AuthenticatedChannelError):
            await listener.run_while_live(refuse)


@pytest.mark.parametrize("phase", ["cleanup-only", "native-gate"])
async def test_authenticated_peer_does_not_grant_local_native_work(tmp_path, phase):
    async with _original_peers(tmp_path) as (listener, connector):
        assert await listener.wait_ready() == await connector.wait_ready()

        async def deny():
            raise ExecutionAuthorityError("original native gate denied")

        async def work():
            pytest.fail("peer authentication opened a locally denied Work operation")

        scope = bind_execution_cleanup(None) if phase == "cleanup-only" else bind_native_execution_admission_snapshot((deny,))
        with (
            bind_execution_custody(ProcessRuntimeExecutionFence("original-channel-work-test")),
            scope,
            pytest.raises(ExecutionAuthorityError, match="cleanup-only|native gate denied"),
        ):
            await listener.run_while_live(work)
        await connector.wait_lost()


async def test_caller_cancellation_withdraws_and_repeated_cancel_cannot_skip_join(tmp_path):
    async with _original_peers(tmp_path) as (listener, connector):
        await listener.wait_ready()
        await connector.wait_ready()
        entered, cleanup, confirm = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def source():
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cleanup.set()
                await confirm.wait()

        async with asyncio.TaskGroup() as group:
            original = group.create_task(listener.run_while_live(source))
            try:
                await entered.wait()
                original.cancel()
                await cleanup.wait()
                await connector.wait_lost()
                original.cancel()
                await asyncio.sleep(0)
                assert not original.done()
            finally:
                confirm.set()
            with pytest.raises(asyncio.CancelledError):
                await original


async def test_absolute_deadline_retires_both_ways_and_fresh_connection_is_distinct(tmp_path):
    tls = make_mutual_tls_contexts(tmp_path, alpn=CHANNEL_ALPN)
    async with _original_peers(tmp_path, timeout=0.15, tls=tls) as (listener, connector):
        first = await listener.wait_ready()
        assert first == await connector.wait_ready()
        await listener.wait_lost()
        with pytest.raises(AuthenticatedChannelError):
            await listener.send(b"late")
    async with _original_peers(tmp_path, tls=tls) as (listener, connector):
        second = await listener.wait_ready()
        assert second == await connector.wait_ready() and first != second
