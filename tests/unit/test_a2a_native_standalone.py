"""Single runtime authority drives the same official SDK bindings and primary DB."""

import asyncio
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from kestrel_sdk.native_a2a.client import ClientConfig, ClientFactory
from kestrel_sdk.native_a2a.types import AgentCard, AgentSkill, GetTaskRequest
from google.protobuf.json_format import ParseDict
from starlette.applications import Starlette
from starlette.exceptions import HTTPException

from kestrel_sovereign.a2a.inbound_authorization import RecipientA2ASenderAuthorizer
from kestrel_sovereign.a2a.native_card import verify_native_agent_card
from kestrel_sovereign.a2a.native_client import NativeSenderInterceptor
from kestrel_sovereign.a2a.native_publication import (
    NativeA2APublication,
    NativeHostingConfiguration,
)
from kestrel_sovereign.a2a.native_routes import NativeA2AHTTPRegistry
from kestrel_sovereign.a2a.native_standalone import (
    SingleAgentNativeAuthority,
    prepare_single_agent_native_publication,
)
from kestrel_sovereign.features.peers.directory import PeerRequester
from kestrel_sovereign.identity.runtime_identity import AgentIdentity
from tests.shared.task_wait import task_outcome, unless_task_ends, until_tasks_end
from tests.utils.native_a2a import signing_identity
from tests.utils.native_a2a_security import (
    EXTENSIONS,
    NOW,
    PRINCIPAL,
    SENDER,
    send,
    signed_context,
)


@pytest.fixture(scope="module")
def single_identity():
    pair, document = signing_identity("did:web:single.native.test:agent")
    return AgentIdentity(
        hybrid_keypair=pair,
        new_did=document["id"],
        new_verification_methods=document["verificationMethod"],
    ), document


@pytest_asyncio.fixture
async def single_candidate(native_request_admission, single_identity):
    a = native_request_admission
    ready = asyncio.Event()
    ready.set()
    recipient = SimpleNamespace(
        did=a.scope.recipient_id,
        agent_id=a.scope.recipient_id,
        task_manager=a.manager,
        identity=replace(
            single_identity[0],
            new_verification_methods=deepcopy(
                single_identity[0].new_verification_methods
            ),
        ),
        _runtime_publication_ready=ready,
        _execution_custody=None,
    )

    class DirectoryPolicy:
        async def authorize_inbound_sender(self, requester, sender_id):
            assert requester is recipient.peer_requester
            row = await a.backend.fetch_one(
                "SELECT principal FROM native_test_principals WHERE principal = ?",
                (sender_id,),
            )
            return row is not None

    recipient.peer_directory_router = DirectoryPolicy()
    recipient.peer_requester = PeerRequester(a.scope.recipient_id, object())
    recipient.a2a_did_resolver = lambda did: a.signing[1] if did == SENDER else None
    recipient.a2a_inbound_sender_authorizer = RecipientA2ASenderAuthorizer(
        None,
        recipient=recipient,
        sender_id_resolver=lambda did: PRINCIPAL if did == SENDER else None,
    )

    async def profile():
        return {"name": "Single Native", "description": "One explicit runtime"}

    recipient.get_public_profile = profile
    recipient.resolve_effective_name = lambda *, default: default
    a.manager.register_provider(
        "single-test",
        [
            AgentSkill(
                id="message", name="Message", description="Receive work", tags=["test"]
            )
        ],
        object(),
    )
    return SimpleNamespace(
        admission=a, recipient=recipient, app=Starlette(), document=single_identity[1]
    )


@pytest_asyncio.fixture
async def single(single_candidate, request):
    p = single_candidate
    owner = SingleAgentNativeAuthority(
        p.recipient,
        "stable-single",
        proof_policy=p.admission.guard.proof_policy,
        clock=lambda: NOW,
    )
    publication = await NativeA2APublication.prepare(
        NativeA2AHTTPRegistry(p.app),
        p.recipient,
        "stable-single",
        NativeHostingConfiguration("http://single.native.test" + getattr(request, "param", ""), "stable-single"),
        guard_factory=owner.create_guard,
    )
    await owner.publish(publication)
    try:
        yield SimpleNamespace(**vars(p), owner=owner, publication=publication)
    finally:
        await owner.close()


async def signed_sdk_client(p, http, protocol, *, streaming=False, clock=lambda: NOW):
    """Use the official codec, original proof interceptor and live signed card."""
    card = await p.publication.get_card()
    interceptor = NativeSenderInterceptor(
        keypair=p.admission.signing[0],
        sender=SENDER,
        recipient=p.admission.scope,
        extensions=EXTENSIONS,
        policy=p.owner.proof_policy,
        classical_kid="key-1",
        pq_kid="key-2",
        clock=clock,
        nonce=lambda: uuid4().hex,
    )
    return ClientFactory(
        ClientConfig(
            httpx_client=http, streaming=streaming, polling=not streaming,
            supported_protocol_bindings=[protocol],
        )
    ).create(card, interceptors=[interceptor])


def install_passthrough_middleware(app):
    from starlette.middleware.base import BaseHTTPMiddleware

    async def dispatch(request, call_next):
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=dispatch)


async def settle_inprocess_exchanges(transport):
    """Close the in-process transport once its original sources have retired.

    An exchange's close waits for its original ASGI sources only until the
    client's read deadline. Past it, close reports those exact owner Tasks as
    pending retirement debt and keeps the exchange: a slow host, not a leak.
    Wait for the owners the debt names, then close again (#4330). Returns the
    settling close's error, which re-reports original failure evidence, or None.
    """
    from kestrel_sovereign.execution_custody import execution_cleanup_debts

    while True:
        try:
            await transport.aclose()
        except BaseException as error:
            pending = [owner for _, owner in execution_cleanup_debts(error)
                       if isinstance(owner, asyncio.Future) and not owner.done()]
            if not pending:
                return error
            await until_tasks_end(pending, step="the original ASGI owners its close reported pending to retire")
        else:
            return None


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("inprocess", [False, True])
async def test_one_runtime_serves_signed_card_and_sdk_tasks_without_an_agent_manager(
    single, protocol, inprocess,
):
    p = single
    card = await p.publication.get_card()
    verify_native_agent_card(
        card, signing_did=p.document["id"], trusted_document=p.document
    )
    transport = p.publication.inprocess_http_transport(p.app) if inprocess else httpx.ASGITransport(p.app)
    async with httpx.AsyncClient(transport=transport) as http:
        client = await signed_sdk_client(p, http, protocol)
        events = [event async for event in client.send_message(send(p.admission))]
        task = events[0].task
        fetched = await client.get_task(
            GetTaskRequest(id=task.id, tenant=p.admission.scope.tenant)
        )
        assert fetched.id == task.id
    snapshot = await p.admission.manager.get_task_snapshot(
        task.id, recipient_agent_id=p.admission.scope.recipient_id
    )
    assert snapshot.ownership.creator_agent_id == PRINCIPAL
    assert p.publication.is_published and len(p.app.routes) == 3
    await p.owner.close()
    assert not p.publication.is_published and p.app.routes == []
    with pytest.raises(HTTPException):
        await p.publication.get_card()


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("single", ["", "/proxy"], indirect=True)
@pytest.mark.parametrize("middleware", [False, True])
async def test_inprocess_signed_sdk_observes_initial_and_progress_before_completion(single, protocol, middleware):
    from kestrel_sdk.native_a2a.types import TaskState

    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task

    p = single
    if middleware:
        install_passthrough_middleware(p.app)
    transport = p.publication.inprocess_http_transport(p.app, buffer_bytes=64)
    async with httpx.AsyncClient(transport=transport, timeout=2) as http:
        client = await signed_sdk_client(p, http, protocol, streaming=True)
        events = asyncio.Queue(maxsize=4)

        async def collect():
            async for event in client.send_message(send(p.admission)):
                await events.put(event)

        consuming = create_owned_task(collect())

        async def next_event(expected):
            # The next streamed event itself, or the SDK stream ending first.
            delivered, event = await unless_task_ends(events.get(), consuming, step=f"the {expected} event")
            if not delivered and not events.empty():
                delivered, event = True, events.get_nowait()
            assert delivered, f"The signed SDK stream ended before its {expected} event: " + task_outcome(consuming)
            return event

        try:
            initial = await next_event("initial")
            assert initial.HasField("task")
            task_id = initial.task.id
            assert initial.task.status.state == TaskState.TASK_STATE_SUBMITTED
            assert not consuming.done()
            await p.admission.manager.update_status(
                task_id, TaskState.TASK_STATE_WORKING,
                recipient_agent_id=p.admission.scope.recipient_id,
            )
            progress = await next_event("progress")
            assert progress.HasField("status_update")
            assert progress.status_update.status.state == TaskState.TASK_STATE_WORKING
            assert not consuming.done()
            await p.admission.manager.complete_task(
                task_id, response="Actual completion after observed progress",
                agent_name=p.recipient.did, recipient_agent_id=p.admission.scope.recipient_id,
            )
            # Completion is the stream's own end: the event under assertion.
            await until_tasks_end((consuming,), step="the signed SDK stream to end after completion")
            outcome = await await_owned_task(consuming)
            assert outcome.error is None, "The signed SDK stream failed after completion: " + task_outcome(consuming)
            assert not p.admission.manager._subscribers
            assert not transport.exchanges
        finally:
            if not consuming.done():
                consuming.cancel("fixture retires its original signed subscription")
            await await_owned_task(consuming)


async def test_inprocess_publication_is_not_permission_to_skip_original_sender_proof(single):
    p = single
    transport = p.publication.inprocess_http_transport(p.app)
    prefix = p.publication._binding.prefix
    async with httpx.AsyncClient(transport=transport, base_url="http://single.native.test") as http:
        denied = await http.post(prefix + "/rpc", headers={
            "A2A-Version": "1.0", "A2A-Extensions": ",".join(sorted(EXTENSIONS)),
        }, json={
            "jsonrpc": "2.0", "id": "unsigned", "method": "GetTask",
            "params": {"id": "unknown", "tenant": p.admission.scope.tenant},
        })
        assert denied.status_code == 401
        assert denied.headers["www-authenticate"].startswith("Kestrel-A2A-Sender-Proof")
    assert await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks") == []
    assert not transport.exchanges


async def test_inprocess_publication_refuses_wrong_application_and_retired_binding(single):
    from kestrel_sovereign.execution_custody import ExecutionAuthorityError

    p = single
    with pytest.raises(ValueError, match="different application"):
        p.publication.inprocess_http_transport(Starlette())
    transport = p.publication.inprocess_http_transport(p.app)
    url = (await p.publication.get_card()).supported_interfaces[0].url
    await p.owner.close()
    with pytest.raises(ExecutionAuthorityError, match="not published"):
        p.publication.inprocess_http_transport(p.app)
    async with httpx.AsyncClient(transport=transport) as http:
        with pytest.raises(ExecutionAuthorityError, match="recipient changed"):
            await http.post(url)
    assert not transport.exchanges


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("middleware", [False, True])
async def test_inprocess_post_commit_physical_failure_retains_actual_outcome(single, protocol, streaming, middleware, monkeypatch):
    from kestrel_sovereign.execution_custody import (
        ExecutionAuthorityError,
        execution_commit_outcome,
        execution_error_with_cause,
        execution_evidence_carriers,
    )
    from tests.utils.original_failure import fail_original_file_read

    p = single
    if middleware:
        install_passthrough_middleware(p.app)
    actual = []
    projection = p.admission.manager.observability_store.log_tool_call

    async def fail_after_original_projection(*args, **kwargs):
        await projection(*args, **kwargs)
        try:
            fail_original_file_read(actual)
        except OSError as error:
            raise execution_error_with_cause(
                ExecutionAuthorityError("Actual post-commit projection I/O failed"), error,
            )

    monkeypatch.setattr(p.admission.manager.observability_store, "log_tool_call", fail_after_original_projection)
    transport = p.publication.inprocess_http_transport(p.app)
    with pytest.raises(BaseException) as failed:
        async with httpx.AsyncClient(transport=transport) as http:
            client = await signed_sdk_client(p, http, protocol, streaming=streaming)
            async for _ in client.send_message(send(p.admission)):
                pytest.fail("Actual failed post-commit operation delivered a normal reply")
    assert len(actual) == 1
    assert execution_commit_outcome(failed.value) == "committed"
    assert any(error is actual[0] for error in execution_evidence_carriers(failed.value))
    assert len(await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks")) == 1
    assert not p.admission.manager._subscribers and not transport.exchanges


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("middleware", [False, True])
@pytest.mark.parametrize("slow_start", [False, True])
async def test_inprocess_signed_concurrent_close_preserves_read_deadline(single, protocol, middleware, slow_start):
    import threading

    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task
    from kestrel_sovereign.execution_custody import execution_cleanup_debts, execution_evidence_carriers
    from tests.utils.original_failure import fail_original_file_read
    from tests.utils.virtual_clock import await_within_hang_guard, pinned_loop_clock

    p = single
    initial, entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    actual, originals = [], []
    read_timeout = 0.2
    if middleware:
        install_passthrough_middleware(p.app)

    class OriginalFinalizer:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            exchange, = transport.exchanges
            originals.append(exchange)
            try:
                if slow_start:
                    # Real startup may outlast the policy budget on a loaded
                    # CI worker; it must not select the read-under-close phase.
                    await asyncio.to_thread(threading.Event().wait, read_timeout * 2)
                await self.app(scope, receive, send)
            finally:
                entered.set()
                await release.wait()
                fail_original_file_read(actual)

    p.app.add_middleware(OriginalFinalizer)
    transport = p.publication.inprocess_http_transport(p.app)

    async def consume():
        async with httpx.AsyncClient(transport=transport, timeout=read_timeout) as http:
            client = await signed_sdk_client(p, http, protocol, streaming=True)
            async for _ in client.send_message(send(p.admission)):
                initial.set()

    reading, closing, exchange = None, None, None
    try:
        with pinned_loop_clock() as clock:
            reading = create_owned_task(consume())
            reading.add_done_callback(lambda _: initial.set())
            await await_within_hang_guard(initial.wait(), step="original signed initial event")
            assert not reading.done(), "Signed native request ended before its original initial event"
            await asyncio.sleep(0)
            exchange, = transport.exchanges
            closing = create_owned_task(transport.aclose())
            await await_within_hang_guard(entered.wait(), step="original signed finalizer entry")
            assert not reading.done() and not closing.done()
            # Startup and real storage I/O do not spend this test's policy
            # clock. Expire the original read/close budgets only in the phase
            # under test, without releasing or cancelling the physical owner.
            clock.advance(read_timeout)
            await await_within_hang_guard(
                asyncio.wait((reading, closing)), step="original read and close deadlines",
            )
            closed = await await_owned_task(closing)
            assert execution_cleanup_debts(closed.error)
            observed = await await_owned_task(reading)
            assert any(isinstance(error, httpx.ReadTimeout) for error in execution_evidence_carriers(observed.error))
            assert execution_cleanup_debts(observed.error)
            assert len(await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks")) == 1
            assert not exchange.source.producer_task.done() and not exchange.source.producer_task.cancelling()
    finally:
        release.set()
        result = (await await_within_hang_guard(await_owned_task(reading), step="original signed reader retirement")
                  if reading is not None else None)
        if closing is not None:
            await await_within_hang_guard(await_owned_task(closing), step="original concurrent close retirement")
        if exchange is None and originals:
            exchange, = originals
        if exchange is not None:
            await await_within_hang_guard(
                exchange.source.join_source_owners(closing=True), step="original signed source retirement",
            )
            retirement = None
            try:
                await transport.aclose()
            except BaseException as error:
                retirement = error
            assert len(actual) == 1
            assert any(error is actual[0] for failure in (result.error if result is not None else None, retirement)
                       for error in execution_evidence_carriers(failure))
            assert exchange.source.producer_task.done() and exchange.source.owner_task.done()


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("middleware", [False, True])
@pytest.mark.parametrize("phase", ["iterator-finally", "stream-close"])
async def test_inprocess_signed_upload_keeps_original_failure_after_protocol_conversion(
    single, protocol, middleware, phase,
):
    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task
    from kestrel_sovereign.execution_custody import execution_evidence_carriers
    from tests.utils.original_failure import fail_original_file_read

    p, actual, originals, closed = single, [], [], []
    if middleware:
        install_passthrough_middleware(p.app)

    class OriginalBody(httpx.AsyncByteStream):
        def __init__(self, original):
            self.original = original

        async def __aiter__(self):
            originals.append(asyncio.current_task())
            try:
                async for chunk in self.original:
                    yield chunk
            finally:
                if phase == "iterator-finally":
                    fail_original_file_read(actual)

        async def aclose(self):
            closed.append(asyncio.current_task())
            await self.original.aclose()
            if phase == "stream-close":
                fail_original_file_read(actual)

    async def stream_request(request):
        request.stream = OriginalBody(request.stream)

    transport = p.publication.inprocess_http_transport(p.app)

    async def consume():
        async with httpx.AsyncClient(transport=transport, timeout=1, event_hooks={"request": [stream_request]}) as http:
            client = await signed_sdk_client(p, http, protocol)
            return [event async for event in client.send_message(send(p.admission))]

    result = await await_owned_task(create_owned_task(consume()))
    retirement = None
    try:
        await transport.aclose()
    except BaseException as error:
        retirement = error
    assert len(actual) == 1
    assert any(error is actual[0] for failure in (result.error, retirement)
               for error in execution_evidence_carriers(failure)), "Protocol conversion erased the physical upload failure"
    assert len(originals) == 1 and closed == originals
    assert originals[0].done() and not originals[0].cancelling()
    assert not transport.exchanges


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("middleware", [False, True])
async def test_inprocess_signed_write_deadline_does_not_cancel_held_upload_finally(single, protocol, middleware):
    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task
    from kestrel_sovereign.execution_custody import execution_cleanup_debts, execution_evidence_carriers
    from tests.utils.original_failure import fail_original_file_read

    p = single
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    actual, originals, closed = [], [], []
    if middleware:
        install_passthrough_middleware(p.app)

    class HeldBody(httpx.AsyncByteStream):
        def __init__(self, original):
            self.original = original

        async def __aiter__(self):
            originals.append(asyncio.current_task())
            try:
                async for chunk in self.original:
                    yield chunk
            finally:
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    # The red implementation cancels the physical task here.
                    # Preserve the real finally so the test can join it too.
                    await release.wait()
                    raise
                finally:
                    finished.set()
                fail_original_file_read(actual)

        async def aclose(self):
            closed.append(asyncio.current_task())
            await self.original.aclose()

    async def stream_request(request):
        request.stream = HeldBody(request.stream)

    transport = p.publication.inprocess_http_transport(p.app)

    async def consume():
        async with httpx.AsyncClient(
            transport=transport, timeout=httpx.Timeout(0.5, write=0.02),
            event_hooks={"request": [stream_request]},
        ) as http:
            client = await signed_sdk_client(p, http, protocol)
            return [event async for event in client.send_message(send(p.admission))]

    reading, result, exchange = create_owned_task(consume()), None, None
    reading.add_done_callback(lambda _: entered.set())
    try:
        await entered.wait()
        assert originals, (await await_owned_task(reading)).error
        exchange, = transport.exchanges
        done, _ = await asyncio.wait((reading,), timeout=0.1)
        assert reading in done, "Write observation waited on the original opaque upload finalizer"
        result = await await_owned_task(reading)
        assert any(isinstance(error, httpx.WriteTimeout) for error in execution_evidence_carriers(result.error))
        assert execution_cleanup_debts(result.error)
        assert not originals[0].done() and not originals[0].cancelling()
        assert not finished.is_set() and not closed
        assert await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks") == []
    finally:
        release.set()
        result = await await_owned_task(reading)
        if exchange is not None:
            async with asyncio.timeout(1):
                await exchange.source.join_source_owners(closing=True)
        retirement = None
        try:
            await transport.aclose()
        except BaseException as error:
            retirement = error
        if exchange is not None and result.error is not None and actual:
            assert any(error is actual[0] for failure in (result.error, retirement)
                       for error in execution_evidence_carriers(failure))
        assert all(task.done() for task in originals)
    assert len(actual) == 1 and closed == originals
    assert not transport.exchanges


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("mode", ["refuse", "publish-before", "publish-after"])
@pytest.mark.parametrize("target", ["receive", "upload-owner", "upload-watcher", "application-owner", "application-watcher"])
@pytest.mark.parametrize("eager", [False, True] if hasattr(asyncio, "eager_task_factory") else [False])
async def test_inprocess_signed_upload_admission_failure_is_not_only_a_protocol_error(single, protocol, mode, target, eager):
    from kestrel_sovereign.execution_custody import execution_evidence_carriers
    from tests.utils.native_admission_fault import NativeAdmissionFault
    from tests.utils.original_failure import fail_original_file_read

    p, actual = single, []
    try:
        fail_original_file_read(actual)
    except OSError:
        pass
    failure, = actual

    def original_operation(operation):
        name = getattr(getattr(operation, "cr_code", None), "co_qualname", None)
        if target == "receive":
            return name == "_Exchange.pull_request"
        names = {
            "upload-owner": "OwnedAsyncIterator.__init__.<locals>.run_owned",
            "upload-watcher": "OwnedAsyncIterator._watch_owner_cancellation",
            "application-owner": "OwnedAsyncIterator.__init__.<locals>.run_owned",
            "application-watcher": "OwnedAsyncIterator._watch_owner_cancellation",
        }
        frame = getattr(operation, "cr_frame", None)
        return (name == names[target] and frame is not None
                and getattr(frame.f_locals.get("self"), "_operation", None)
                == ("native-inprocess-http-upload" if target.startswith("upload-") else "native-inprocess-http"))

    transport = p.publication.inprocess_http_transport(p.app)
    fault = NativeAdmissionFault(original_operation, failure, mode, eager=eager)
    async with httpx.AsyncClient(transport=transport, timeout=1) as http:
        client = await signed_sdk_client(p, http, protocol)
        with fault, pytest.raises(BaseException) as observed:
            async for _ in client.send_message(send(p.admission)):
                pytest.fail("An upload admission failure delivered a normal signed reply")
        late = await settle_inprocess_exchanges(transport)
    assert any(error is failure for error in execution_evidence_carriers(observed.value))
    # A close that reported pending retirement kept its exchange; settling it
    # re-reports that same original failure, never new retirement debt.
    assert late is None or any(error is failure for error in execution_evidence_carriers(late)), late
    fault.assert_terminal_unstarted()
    assert await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks") == []
    assert not transport.exchanges


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
async def test_inprocess_signed_upload_descriptor_streams_and_retires_on_original_input_owner(single, protocol):
    from tests.utils.original_failure import OriginalUploadDescriptor

    p, bodies, exchanges = single, [], []
    transport = p.publication.inprocess_http_transport(p.app)

    async def original_upload(request):
        body = OriginalUploadDescriptor(request.stream)
        bodies.append(body)
        request.stream = body

    async def original_headers(response):
        exchanges.extend(transport.exchanges)

    try:
        async with httpx.AsyncClient(transport=transport, timeout=1, event_hooks={
            "request": [original_upload], "response": [original_headers],
        }) as http:
            client = await signed_sdk_client(p, http, protocol)
            events = [event async for event in client.send_message(send(p.admission))]
        assert events and len(bodies) == len(exchanges) == 1
        body, = bodies
        exchange, = exchanges
        assert body.entered and body.closed
        assert body.closers == [exchange.request_source.producer_task]
        assert exchange.request_source.producer_task.done() and exchange.request_source.owner_task.done()
        assert len(await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks")) == 1
        assert not transport.exchanges
    finally:
        for body in bodies:
            if not body.closed:
                await body.aclose()


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("stop_at", ["native-inprocess-http", "native-inprocess-http-upload"])
@pytest.mark.parametrize("eager", [False, True] if hasattr(asyncio, "eager_task_factory") else [False])
async def test_inprocess_signed_preentry_withdrawal_retires_original_upload_descriptor(single, protocol, stop_at, eager):
    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task
    from tests.utils.native_admission_fault import before_native_source_entry
    from tests.utils.original_failure import OriginalUploadDescriptor

    p, bodies, exchanges = single, [], []
    transport = p.publication.inprocess_http_transport(p.app)
    reading, closing = None, None

    async def original_upload(request):
        body = OriginalUploadDescriptor(request.stream)
        bodies.append(body)
        request.stream = body

    def withdraw():
        nonlocal closing
        exchanges.extend(transport.exchanges)
        if stop_at == "native-inprocess-http":
            closing = create_owned_task(transport.aclose())
        else:
            reading.cancel("original signed caller withdrew before upload entry")

    async def consume():
        async with httpx.AsyncClient(transport=transport, timeout=1, event_hooks={"request": [original_upload]}) as http:
            client = await signed_sdk_client(p, http, protocol)
            return [event async for event in client.send_message(send(p.admission))]

    try:
        with before_native_source_entry(stop_at, withdraw, eager=eager) as sources:
            reading = create_owned_task(consume())
            result = await await_owned_task(reading)
            await transport.aclose()
        assert len(sources) == len(bodies) == len(exchanges) == 1
        body, = bodies
        exchange, = exchanges
        assert result.error is not None
        assert not body.entered and body.closed
        assert body.closers == [exchange.close_task if stop_at == "native-inprocess-http"
                                else exchange.source.producer_task]
        assert all(source.producer_task.done() and source.owner_task.done() for source in sources)
        assert await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks") == []
        assert not transport.exchanges
    finally:
        if reading is not None:
            await await_owned_task(reading)
        if closing is not None:
            await await_owned_task(closing)
        for body in bodies:
            if not body.closed:
                await body.aclose()


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
@pytest.mark.parametrize("mode", ["refuse", "publish-before", "publish-after"])
@pytest.mark.parametrize("eager", [False, True] if hasattr(asyncio, "eager_task_factory") else [False])
async def test_inprocess_signed_failed_close_admission_retains_late_physical_error(single, protocol, mode, eager):
    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task
    from kestrel_sovereign.execution_custody import execution_evidence_carriers
    from tests.utils.native_admission_fault import NativeAdmissionFault
    from tests.utils.original_failure import fail_original_file_read
    from tests.utils.virtual_clock import await_within_hang_guard, pinned_loop_clock

    p = single
    entered, release = asyncio.Event(), asyncio.Event()
    actual = []

    class OriginalFinalizer:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            try:
                await self.app(scope, receive, send)
            finally:
                entered.set()
                await release.wait()
                fail_original_file_read(actual)

    p.app.add_middleware(OriginalFinalizer)
    transport = p.publication.inprocess_http_transport(p.app)
    headers_seen = []

    async def close_at_original_headers(response):
        headers_seen.append(response)
        await response.aclose()

    http = httpx.AsyncClient(transport=transport, timeout=0.2, event_hooks={
        "response": [close_at_original_headers],
    })
    await http.__aenter__()
    exchange, advancing = None, None
    admission_error = OSError("original signed source-close admission failed")
    fault = NativeAdmissionFault(
        lambda operation: getattr(getattr(operation, "cr_code", None), "co_qualname", None)
        == "_Exchange.retire", admission_error, mode, eager=eager,
    )
    try:
        with pinned_loop_clock() as clock:
            async def expire_original_close():
                await entered.wait()
                clock.advance(0.2)

            async def dispatch():
                async for _ in client.send_message(send(p.admission)):
                    pytest.fail("A failed original close admission delivered a normal signed reply")

            advancing = create_owned_task(expire_original_close())
            client = await signed_sdk_client(p, http, protocol)
            with fault, pytest.raises(BaseException) as first:
                await await_within_hang_guard(dispatch(), step="original signed header-close admission")
            advanced = await await_within_hang_guard(
                await_owned_task(advancing), step="original signed close deadline advance",
            )
            assert advanced.error is None and advanced.cancellation is None
        assert len(headers_seen) == 1, "Signed request failed before the intended header-close boundary"
        assert any(error is admission_error for error in execution_evidence_carriers(first.value))
        await entered.wait()
        exchange, = transport.exchanges
        assert len(await p.admission.backend.fetch_all("SELECT id FROM a2a_tasks")) == 1
        closer = exchange.close_task
        release.set()
        async with asyncio.timeout(1):
            source = await exchange.source.join_source_owners(closing=True)
        assert len(actual) == 1
        assert any(error is actual[0] for error in execution_evidence_carriers(source.error))
        with pytest.raises(BaseException) as later:
            await http.aclose()
        assert any(error is admission_error for error in execution_evidence_carriers(later.value))
        assert any(error is actual[0] for error in execution_evidence_carriers(later.value))
        assert exchange.close_task is closer
        assert exchange.source.producer_task.done() and exchange.source.owner_task.done()
        assert not exchange.source.producer_task.cancelling()
    finally:
        release.set()
        if advancing is not None:
            if not advancing.done():
                advancing.cancel("original signed close test ended before finalizer entry")
            await await_owned_task(advancing)
        if exchange is None and transport.exchanges:
            exchange, = transport.exchanges
        if exchange is not None:
            async with asyncio.timeout(1):
                await exchange.source.join_source_owners(closing=True)
                if exchange.close_task is not None:
                    await await_owned_task(exchange.close_task)
        if not http.is_closed:
            await http.aclose()


@pytest.mark.parametrize(
    "fault",
    [
        "task-manager",
        "identity",
        "keys",
        "ready",
        "ready-object",
        "runtime",
        "resolver",
        "policy",
        "router",
        "requester",
        "authority",
        "publication",
    ],
)
async def test_retained_guard_refuses_replaced_runtime_authority(single, fault):
    p = single
    guard = p.publication._guard
    agent = p.recipient
    if fault == "task-manager":
        agent.task_manager = object()
    elif fault == "identity":
        agent.identity = replace(agent.identity)
    elif fault == "keys":
        agent.identity.new_verification_methods[0]["id"] += "-changed"
    elif fault == "ready":
        agent._runtime_publication_ready.clear()
    elif fault == "ready-object":
        agent._runtime_publication_ready = asyncio.Event()
        agent._runtime_publication_ready.set()
    elif fault == "runtime":
        agent._execution_custody = object()
    elif fault == "resolver":
        agent.a2a_did_resolver = lambda did: p.admission.signing[1]
    elif fault == "policy":
        agent.a2a_inbound_sender_authorizer = object()
    elif fault == "router":
        agent.peer_directory_router = object()
    elif fault == "requester":
        agent.peer_requester = PeerRequester(agent.did, object())
    elif fault == "authority":
        agent._native_a2a_runtime_authority = object()
    else:
        agent._native_a2a_publication = object()
    params = GetTaskRequest(id="missing", tenant=p.admission.scope.tenant)
    selected = SimpleNamespace(**(vars(p.admission) | {"guard": guard}))
    context = signed_context(selected, params, operation="GetTask")
    with pytest.raises(HTTPException) as caught:
        async with guard.admit(params, "GetTask", context):
            pytest.fail("replaced runtime reached task access")
    assert caught.value.status_code == 403


async def test_close_joins_original_readers_and_closes_admission_before_withdrawal(
    single,
):
    p = single
    entered, release = asyncio.Event(), asyncio.Event()

    async def original_reader():
        async with p.publication._guard.lifecycle_lease():
            entered.set()
            await release.wait()

    reading = asyncio.create_task(original_reader())
    await entered.wait()
    closing = asyncio.create_task(p.owner.close())
    try:
        await asyncio.sleep(0)
        assert not closing.done() and p.publication.is_published
        with pytest.raises(HTTPException):
            p.owner.require_current()
        release.set()
        await asyncio.gather(reading, closing)
        assert not p.publication.is_published
    finally:
        release.set()
        await asyncio.gather(reading, closing, return_exceptions=True)


async def test_another_runtime_owner_cannot_replace_the_original_generation(single):
    p = single
    with pytest.raises(RuntimeError, match="fresh agent generation"):
        SingleAgentNativeAuthority(
            p.recipient,
            "replacement",
            proof_policy=p.owner.proof_policy,
            clock=lambda: NOW,
        )


async def test_agent_task_manager_close_joins_publication_before_any_primary_store_close(
    single,
    native_a2a_backend_factory,
):
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    p = single
    entered, release = asyncio.Event(), asyncio.Event()

    async def reader():
        async with p.publication._guard.lifecycle_lease():
            entered.set()
            await release.wait()

    independent = native_a2a_backend_factory()
    await independent.connect()
    reading = asyncio.create_task(reader())
    await entered.wait()
    closing = asyncio.create_task(
        KestrelAgent._close_native_task_manager(p.recipient, p.admission.manager)
    )
    try:
        await asyncio.sleep(0)
        assert not closing.done() and p.admission.backend.is_connected
        assert await independent.fetch_one("SELECT 1") == (1,)
        release.set()
        await asyncio.gather(reading, closing)
        assert not p.publication.is_published
        assert not p.admission.backend.is_connected
    finally:
        release.set()
        await asyncio.gather(reading, closing, return_exceptions=True)
        await independent.close()


async def test_unrecognized_publication_owner_cannot_discharge_storage(single):
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    p = single
    original = p.recipient._native_a2a_runtime_authority
    p.recipient._native_a2a_runtime_authority = object()
    try:
        with pytest.raises(TypeError, match="original authority owner"):
            await KestrelAgent._close_native_task_manager(
                p.recipient, p.admission.manager
            )
        assert p.admission.backend.is_connected
    finally:
        p.recipient._native_a2a_runtime_authority = original


async def test_cancelled_close_cannot_release_primary_storage_or_reopen_admission(
    single,
):
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    p = single
    entered, release = asyncio.Event(), asyncio.Event()

    async def reader():
        async with p.publication._guard.lifecycle_lease():
            entered.set()
            await release.wait()

    reading = asyncio.create_task(reader())
    await entered.wait()
    closing = asyncio.create_task(
        KestrelAgent._close_native_task_manager(p.recipient, p.admission.manager)
    )
    try:
        await asyncio.sleep(0)
        closing.cancel("original shutdown caller withdrew")
        with pytest.raises(asyncio.CancelledError) as caught:
            await closing
        assert caught.value.args == ("original shutdown caller withdrew",)
        assert p.admission.backend.is_connected and p.publication.is_published
        with pytest.raises(HTTPException):
            p.owner.require_current()
        release.set()
        await reading
        await KestrelAgent._close_native_task_manager(p.recipient, p.admission.manager)
        assert not p.admission.backend.is_connected and not p.publication.is_published
    finally:
        release.set()
        await asyncio.gather(reading, closing, return_exceptions=True)


@pytest.mark.parametrize("fault", ["policy", "clock"])
def test_invalid_proof_configuration_is_refused_before_binding_an_owner(fault):
    from kestrel_sovereign.a2a.native_sender import NativeProofPolicy

    recipient = SimpleNamespace()
    with pytest.raises(TypeError, match="proof policy and clock"):
        SingleAgentNativeAuthority(
            recipient,
            "single",
            proof_policy=None if fault == "policy" else NativeProofPolicy(),
            clock=None if fault == "clock" else lambda: NOW,
        )
    assert not hasattr(recipient, "_native_a2a_runtime_authority")


async def test_fresh_runtime_pointer_cannot_erase_original_native_revocation(single):
    from kestrel_sovereign.execution_custody import (
        ExecutionAuthorityError,
        ExecutionCustody,
        ProcessRuntimeExecutionFence,
    )

    p = single
    original = ExecutionCustody(
        ProcessRuntimeExecutionFence(agent_id=p.admission.scope.recipient_id)
    )
    clone = SimpleNamespace(
        **{
            key: value
            for key, value in vars(p.recipient).items()
            if not key.startswith("_native_a2a_")
        }
    )
    clone._execution_custody = original
    owner = SingleAgentNativeAuthority(
        clone, "original-runtime", proof_policy=p.owner.proof_policy, clock=lambda: NOW
    )
    original.revoke("original standalone runtime retired")
    clone._execution_custody = ExecutionCustody(
        ProcessRuntimeExecutionFence(agent_id=p.admission.scope.recipient_id)
    )
    with pytest.raises(
        ExecutionAuthorityError, match="original standalone runtime retired"
    ):
        owner.create_guard()
    await owner.close()


@pytest.mark.parametrize(
    "fault",
    [
        "manager",
        "recipient",
        "ready",
        "hybrid",
        "resolver",
        "authorizer",
        "router",
        "requester",
        "runtime",
    ],
)
async def test_invalid_runtime_contract_is_refused_before_owner_binding(single, fault):
    p = single
    clone = SimpleNamespace(
        **{
            key: value
            for key, value in vars(p.recipient).items()
            if not key.startswith("_native_a2a_")
        }
    )
    if fault == "manager":
        clone.task_manager = object()
    elif fault == "recipient":
        clone.did = "did:another-recipient"
    elif fault == "ready":
        clone._runtime_publication_ready = asyncio.Event()
    elif fault == "hybrid":
        clone.identity = SimpleNamespace(is_hybrid=False)
    elif fault == "resolver":
        clone.a2a_did_resolver = None
    elif fault == "authorizer":
        clone.a2a_inbound_sender_authorizer = None
    elif fault == "router":
        clone.peer_directory_router = None
    elif fault == "requester":
        clone.peer_requester = None
    else:
        clone._execution_custody = object()
    with pytest.raises(TypeError if fault in {"manager", "runtime"} else ValueError):
        SingleAgentNativeAuthority(
            clone, "refused", proof_policy=p.owner.proof_policy, clock=lambda: NOW
        )
    assert not hasattr(clone, "_native_a2a_runtime_authority")


async def test_foreign_typed_authority_cannot_discharge_another_runtime_storage(single):
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    p = single
    clone = SimpleNamespace(
        **{
            key: value
            for key, value in vars(p.recipient).items()
            if not key.startswith("_native_a2a_")
        }
    )
    foreign = SingleAgentNativeAuthority(
        clone, "another-runtime", proof_policy=p.owner.proof_policy, clock=lambda: NOW
    )
    p.recipient._native_a2a_runtime_authority = foreign
    try:
        with pytest.raises(ValueError, match="another runtime or task manager"):
            await KestrelAgent._close_native_task_manager(
                p.recipient, p.admission.manager
            )
        assert p.admission.backend.is_connected and p.publication.is_published
    finally:
        p.recipient._native_a2a_runtime_authority = p.owner
        await foreign.close()


async def test_foreign_task_manager_cannot_spend_the_publication_close_receipt(
    single, native_a2a_backend_factory
):
    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from tests.utils.native_a2a import manager_for

    p = single
    backend = native_a2a_backend_factory()
    await backend.connect()
    foreign = manager_for(backend, p.admission.scope)
    await foreign.initialize()
    try:
        with pytest.raises(ValueError, match="another runtime or task manager"):
            await KestrelAgent._close_native_task_manager(p.recipient, foreign)
        assert backend.is_connected and p.admission.backend.is_connected
    finally:
        await foreign.close()


@pytest.mark.parametrize("fault", ["type", "routing", "replacement"])
async def test_runtime_publish_cannot_adopt_a_foreign_or_replacement_contract(
    single, fault
):
    p = single
    if fault == "type":
        with pytest.raises(TypeError, match="shared publication"):
            await p.owner.publish(object())
    else:
        candidate = await NativeA2APublication.prepare(
            p.publication.registry,
            p.recipient,
            "foreign-route" if fault == "routing" else p.owner.routing_key,
            p.publication.configuration,
            guard_factory=p.owner.create_guard,
        )
        with pytest.raises(ValueError if fault == "routing" else RuntimeError):
            await p.owner.publish(candidate)
    assert p.publication.is_published and len(p.app.routes) == 3


@pytest.mark.parametrize("selected_key", [None, "Explicit Stable Key"])
async def test_single_bootstrap_publishes_its_signed_discovery_and_exact_lifetime(
    single_candidate, selected_key
):
    p = single_candidate
    environment = {
        "KESTREL_BASE_URL": "http://single.native.test",
        "KESTREL_A2A_PUSH_ENABLED": "false",
    }
    if selected_key is not None:
        environment["KESTREL_A2A_DISCOVERY_AGENT"] = selected_key
    publication = await prepare_single_agent_native_publication(
        p.app, p.recipient, environment, clock=lambda: NOW
    )
    owner = p.recipient._native_a2a_runtime_authority
    try:
        assert publication is p.recipient._native_a2a_publication
        assert publication.routing_key == (
            selected_key or p.admission.scope.recipient_id
        )
        assert publication.is_published
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(p.app), base_url="http://single.native.test"
        ) as http:
            response = await http.get("/.well-known/agent-card.json")
        assert response.status_code == 200
        verify_native_agent_card(
            ParseDict(response.json(), AgentCard()),
            signing_did=p.document["id"],
            trusted_document=p.document,
        )
    finally:
        await owner.close()
    assert p.app.routes == [] and p.admission.backend.is_connected


async def test_operator_only_single_boot_does_not_invent_a_peer_policy(
    single_candidate,
):
    p = single_candidate
    assert await prepare_single_agent_native_publication(p.app, object(), {}) is None
    assert p.app.routes == [] and not hasattr(
        p.recipient, "_native_a2a_runtime_authority"
    )


async def test_single_private_card_refusal_retires_authority_without_closing_callers_store(
    single_candidate,
):
    p = single_candidate
    p.recipient.identity = replace(p.recipient.identity, new_verification_methods=[])
    with pytest.raises(ValueError):
        await prepare_single_agent_native_publication(
            p.app,
            p.recipient,
            {
                "KESTREL_BASE_URL": "https://single.native.test",
                "KESTREL_A2A_PUSH_ENABLED": "false",
            },
            clock=lambda: NOW,
        )
    owner = p.recipient._native_a2a_runtime_authority
    with pytest.raises(HTTPException):
        owner.require_current()
    assert p.app.routes == [] and p.admission.backend.is_connected
    await owner.close()


async def test_single_bootstrap_cancellation_preserves_original_caller_and_retires_authority(
    single_candidate,
):
    p = single_candidate
    entered = asyncio.Event()

    async def pending_profile():
        entered.set()
        await asyncio.Event().wait()

    p.recipient.get_public_profile = pending_profile
    starting = asyncio.create_task(
        prepare_single_agent_native_publication(
            p.app,
            p.recipient,
            {
                "KESTREL_BASE_URL": "https://single.native.test",
                "KESTREL_A2A_PUSH_ENABLED": "false",
            },
            clock=lambda: NOW,
        )
    )
    try:
        await entered.wait()
        starting.cancel("original standalone bootstrap caller withdrew")
        with pytest.raises(asyncio.CancelledError) as caught:
            await starting
        assert caught.value.args == ("original standalone bootstrap caller withdrew",)
        with pytest.raises(HTTPException):
            p.recipient._native_a2a_runtime_authority.require_current()
        assert p.app.routes == [] and p.admission.backend.is_connected
    finally:
        if not starting.done():
            starting.cancel()
        await asyncio.gather(starting, return_exceptions=True)
        await p.recipient._native_a2a_runtime_authority.close()
