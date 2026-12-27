"""Tests for the AWAITER_GONE terminal state in the approval queue (#2558).

When the original tool-call awaiter is cancelled (Cloud Run request
timeout, SSE disconnect, client abort), the request is deliberately kept
in ``_pending`` so a late decision still persists the scope rule for
future calls. But the in-flight call is orphaned, so ``submit_decision``
now reports ``awaiter_gone=True`` and pops the request itself.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from kestrel_sovereign.auth import CallerContext, caller_context_scope

from kestrel_sovereign.features.security.approval_queue import (
    ApprovalQueue,
    ApprovalRequest,
    ApprovalStatus,
    ChannelListener,
)
from tests.shared.approval_deciders import SOVEREIGN_DECIDER
from tests.shared.caller_turn import in_turn


async def test_sovereign_approval_is_bound_to_the_waiter_and_an_operator_decision(monkeypatch):
    credential = "test-sovereign-approval-credential"
    monkeypatch.setenv("KESTREL_API_KEY", credential)
    operator = CallerContext.sovereign(credential=credential)
    queue = ApprovalQueue()
    details = {"agent": "Nellie", "settings": {"limit": 5}}
    # A Sovereign request is raised in a turn its caller wrote.
    waiter = asyncio.create_task(in_turn(operator, queue.request_approval(
        feature_name="AdminFeature",
        tool_name="configure",
        tool_args=details,
        timeout=10,
        sovereign_once=True,
    )))
    async with asyncio.timeout(2):
        while not queue.pending_requests:
            await asyncio.sleep(0)
    (pending,) = queue.pending_requests
    details["settings"]["limit"] = 9
    assert pending.tool_args["settings"] == {"limit": 5}
    with caller_context_scope(operator):
        assert not (await queue.submit_decision(pending.id, True, operator_caller=SOVEREIGN_DECIDER)).in_memory
    assert not (await queue.submit_decision(
        pending.id, True, operator_caller=CallerContext.authenticated("chat-user"),
    )).in_memory
    assert not (await queue.submit_decision(
        pending.id, True, "always", operator_caller=operator,
    )).in_memory
    assert (await queue.submit_decision(
        pending.id, True, operator_caller=operator,
    )).in_memory
    assert await waiter == (True, "once")
    assert not (await queue.submit_decision(
        pending.id, True, operator_caller=operator,
    )).in_memory


async def _start_and_cancel() -> tuple[ApprovalQueue, str]:
    """Start a ``request_approval`` awaiter and cancel it.

    Returns the queue and the request id, with the request left in
    ``_pending`` marked AWAITER_GONE.
    """
    queue = ApprovalQueue()

    task = asyncio.create_task(
        queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"},
        )
    )

    # Let the awaiter reach the resume_event.wait() point.
    while not queue.pending_requests:
        await asyncio.sleep(0)

    request_id = queue.pending_requests[0].id

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    return queue, request_id


async def test_awaiter_cancelled_marks_request_awaiter_gone():
    queue, request_id = await _start_and_cancel()

    request = queue.get_request(request_id)
    assert request is not None
    assert request.status == ApprovalStatus.AWAITER_GONE
    # Kept alive for a late decision.
    assert request_id in queue._pending


class _RecordingPermissionStore:
    """Minimal store that records ``set_permission`` calls for assertion.

    ``ApprovalQueue`` requires ``get_permission`` + ``set_permission``
    (and optionally ``log_decision``). Real stores talk to Postgres; for
    testing the persistence side-effect it's enough to capture the write.
    """

    def __init__(self):
        self.writes: list[tuple] = []

    async def get_permission(self, *args, **kwargs):
        return None

    async def set_permission(self, feature_name, tool_name, level, **kwargs):
        self.writes.append((feature_name, tool_name, level, kwargs))

    async def log_decision(self, *args, **kwargs):
        pass


async def test_submit_decision_on_awaiter_gone_persists_and_reports():
    store = _RecordingPermissionStore()
    queue = ApprovalQueue(permission_store=store)

    task = asyncio.create_task(
        queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"},
        )
    )
    while not queue.pending_requests:
        await asyncio.sleep(0)
    request_id = queue.pending_requests[0].id
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    result = await queue.submit_decision(request_id, approved=True, scope="session", operator_caller=SOVEREIGN_DECIDER)

    assert result.awaiter_gone is True
    assert result.in_memory is True
    assert result.persisted is True
    # Verify the session-scope rule ACTUALLY reached the store — codex
    # round-1 P2: earlier version used a bare queue with no store, so
    # this test passed even if the AWAITER_GONE path skipped persistence.
    assert len(store.writes) == 1
    assert store.writes[0][0] == "WalletAgent"
    assert store.writes[0][1] == "send_payment"
    # The awaiter's finally-block is gone, so submit_decision pops it.
    assert request_id not in queue._pending


async def test_submit_decision_on_awaiter_gone_once_scope_still_reports():
    queue, request_id = await _start_and_cancel()

    result = await queue.submit_decision(request_id, approved=True, scope="once", operator_caller=SOVEREIGN_DECIDER)

    assert result.awaiter_gone is True
    assert result.in_memory is True
    # "once" writes no persistence rule, so persistence is a no-op success.
    assert result.persisted is True
    assert request_id not in queue._pending


async def test_normal_approval_still_awaiter_gone_false():
    queue = ApprovalQueue()

    task = asyncio.create_task(
        queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"},
        )
    )

    while not queue.pending_requests:
        await asyncio.sleep(0)

    request_id = queue.pending_requests[0].id

    result = await queue.submit_decision(request_id, approved=True, scope="once", operator_caller=SOVEREIGN_DECIDER)

    assert result.awaiter_gone is False
    assert result.in_memory is True

    approved, scope = await task
    assert approved is True
    assert scope == "once"


@pytest.mark.parametrize("decide", [True, False])
async def test_tagged_kite_exact_once_approval_does_not_grant_future_calls(tmp_path, decide):
    from kestrel_sovereign.agent.invocation import invocation_scope, request_provenance
    from kestrel_sovereign.features.inference_lease.offer_evidence import allow_prepared_approval_queue
    from kestrel_sovereign.features.security.permissions import PermissionLevel, PermissionStore

    feature, tool = "InferenceLeaseFeature", "inference_lease_acquire_prepared"
    args = {"request_id": "exact-prepared", "offer_digest": "sha256:" + "1" * 64}
    agent = SimpleNamespace(is_test_instance=True)
    store = PermissionStore(str(tmp_path / "permissions.db"))
    await store.initialize()
    await store.set_permission(feature, tool, PermissionLevel.ALWAYS_ASK)
    added = asyncio.Event()

    async def notify(_):
        added.set()

    queue = ApprovalQueue(agent=agent, permission_store=store, on_request_added=notify)
    provenance = request_provenance(source_kind="http_request", source_locator="/agent/invoke")
    with allow_prepared_approval_queue(agent, "owned-turn", provenance, **args):
        with invocation_scope("wrong-turn", provenance=provenance):
            assert await queue.request_approval(feature, tool, args) == (False, "no_approver")
        with invocation_scope("owned-turn", provenance=provenance):
            assert await queue.request_approval(
                feature, tool, args, allow_blocking=False,
            ) == (False, "no_approver")
            assert await queue.request_approval(
                feature, "inference_lease_acquire", args,
            ) == (False, "no_approver")
            waiter = asyncio.create_task(queue.request_approval(feature, tool, args))
            try:
                await asyncio.wait_for(added.wait(), 2)
                approval, = queue.pending_requests
                assert approval.once_only and approval.timeout_seconds == 60
                assert approval.tool_args == args
                assert await queue.request_approval(feature, tool, args) == (False, "no_approver")
                refused = await queue.submit_decision(approval.id, True, "always", operator_caller=SOVEREIGN_DECIDER)
                assert not refused.in_memory
                if decide:
                    accepted = await queue.submit_decision(approval.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
                    assert accepted.in_memory and not accepted.awaiter_gone
                    assert await waiter == (True, "once")
                else:
                    waiter.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await waiter
                    assert not (await queue.submit_decision(approval.id, True, "once", operator_caller=SOVEREIGN_DECIDER)).in_memory
            finally:
                if not waiter.done():
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
    assert queue.pending_count == 0
    assert await store.get_permission(feature, tool) is PermissionLevel.ALWAYS_ASK


async def test_tagged_kite_deadline_includes_unresponsive_notification(tmp_path):
    from kestrel_sovereign.agent.invocation import invocation_scope, request_provenance
    from kestrel_sovereign.features.inference_lease.offer_evidence import allow_prepared_approval_queue
    from kestrel_sovereign.features.security.permissions import PermissionLevel, PermissionStore

    feature, tool = "InferenceLeaseFeature", "inference_lease_acquire_prepared"
    args = {"request_id": "exact-prepared", "offer_digest": "sha256:" + "1" * 64}
    agent = SimpleNamespace(is_test_instance=True)
    store = PermissionStore(str(tmp_path / "permissions.db"))
    await store.initialize()
    await store.set_permission(feature, tool, PermissionLevel.ALWAYS_ASK)
    notices = []

    async def hung_notification(request):
        notices.append(request.id)
        await asyncio.Event().wait()

    queue = ApprovalQueue(agent=agent, permission_store=store, on_request_added=hung_notification)
    provenance = request_provenance(source_kind="http_request", source_locator="/agent/invoke")
    with allow_prepared_approval_queue(agent, "bounded-turn", provenance, **args):
        with invocation_scope("bounded-turn", provenance=provenance):
            assert await asyncio.wait_for(
                queue.request_approval(feature, tool, args, timeout=0.05), 2,
            ) == (False, "timeout")
    expired, = notices
    assert queue.pending_count == 0
    assert not (await queue.submit_decision(expired, True, operator_caller=SOVEREIGN_DECIDER)).in_memory


class _BlockingPermissionStore:
    """Store that blocks ``set_permission`` on an ``asyncio.Event``.

    Used to reproduce the race where an awaiter is cancelled while
    ``submit_decision`` is inside ``_persist_decision`` (codex round-1
    P0). Test releases the block after cancelling the awaiter.
    """

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def get_permission(self, *args, **kwargs):
        return None

    async def set_permission(self, *args, **kwargs):
        self.entered.set()
        await self.release.wait()

    async def log_decision(self, *args, **kwargs):
        pass


async def test_late_approve_cancelled_during_persist_reports_awaiter_gone():
    """Regression: cancellation during ``_persist_decision`` must surface as
    ``awaiter_gone=True`` and NOT leak the request in ``_pending``.

    Codex round-1 P0: earlier version snapshotted ``awaiter_gone`` before
    the persist await, so a cancel racing the persist left the frontend
    with a stale ``awaiter_gone=False`` and the request stranded.
    """
    store = _BlockingPermissionStore()
    queue = ApprovalQueue(permission_store=store)

    waiter = asyncio.create_task(
        queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"},
        )
    )
    while not queue.pending_requests:
        await asyncio.sleep(0)
    request_id = queue.pending_requests[0].id

    # Start submit_decision — it will set APPROVED then block inside
    # _persist_decision on store.set_permission.
    submit = asyncio.create_task(
        queue.submit_decision(request_id, approved=True, scope="session", operator_caller=SOVEREIGN_DECIDER)
    )
    await store.entered.wait()

    # Now cancel the awaiter while submit is mid-persist.
    waiter.cancel()
    try:
        await waiter
    except asyncio.CancelledError:
        pass

    # Release persist so submit_decision can resume.
    store.release.set()
    result = await submit

    assert result.awaiter_gone is True, (
        "The in-flight tool call was cancelled mid-persist; frontend must be told"
    )
    assert result.persisted is True
    assert request_id not in queue._pending, (
        "Request must not leak in _pending after both branches complete"
    )


async def test_sweep_stale_reaps_awaiter_gone():
    queue = ApprovalQueue()

    request = ApprovalRequest(
        id="stale-awaiter-gone",
        feature_name="WalletAgent",
        tool_name="send_payment",
        tool_args={"amount": 100, "recipient": "alice"},
        created_at=datetime.now(timezone.utc) - timedelta(hours=48),
        status=ApprovalStatus.AWAITER_GONE,
    )
    queue._pending[request.id] = request

    reaped = await queue.sweep_stale(older_than_seconds=3600)

    assert reaped == 1
    assert request.id not in queue._pending


async def test_cancel_request_pops_awaiter_gone():
    # An AWAITER_GONE request has no live waiter — cancel_request must pop it
    # itself, or it lingers forever (sweep_stale skips set events). (#2558)
    queue, request_id = await _start_and_cancel()

    assert queue.cancel_request(request_id) is True
    assert request_id not in queue._pending

    # And a subsequent sweep has nothing left to reap.
    reaped = await queue.sweep_stale(older_than_seconds=0)
    assert reaped == 0


async def test_cancel_all_pops_awaiter_gone():
    queue, request_id = await _start_and_cancel()

    count = queue.cancel_all()

    assert count == 1
    assert request_id not in queue._pending
    assert queue.pending_count == 0


async def test_cancel_request_still_unblocks_live_pending():
    # Regression: a normal PENDING request must still be unblocked (not just
    # popped) so the live awaiter returns denied. (#2558)
    queue = ApprovalQueue()

    task = asyncio.create_task(
        queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"},
        )
    )
    while not queue.pending_requests:
        await asyncio.sleep(0)
    request_id = queue.pending_requests[0].id

    assert queue.cancel_request(request_id) is True

    approved, scope = await task
    assert approved is False
    assert scope == "cancelled"


async def test_private_channel_scope_crosses_reader_task_and_withdraws_ui():
    from contextvars import Context

    from kestrel_sovereign.turn_scope import capture_turn_scope

    retired = []

    async def withdraw(request, reason):
        retired.append((request.id, reason))

    queue = ApprovalQueue(on_request_withdrawn=withdraw)

    async def notify(request):
        assert not await queue.submit_decision(request.id, True, "always", operator_caller=SOVEREIGN_DECIDER)
        assert await queue.submit_channel_decision(request, True)

    async def execute(snapshot):
        with snapshot.bind():
            return await queue.request_approval("TaskFeature", "list_my_tasks", {}, timeout=0.5)

    with queue.channel_approvals(ChannelListener(notify, 5)):
        snapshot = capture_turn_scope(SimpleNamespace())
        outcome = await asyncio.create_task(execute(snapshot), context=Context())
        assert outcome == (True, "once")
    assert len(retired) == 1 and retired[0][1] == "resolved"
    assert await execute(snapshot) == (False, "timeout")


async def test_app_decision_cannot_be_overwritten_by_expired_channel_listener(tmp_path):
    import sqlite3

    from kestrel_sovereign.features.security.permissions import PermissionStore
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    path = str(tmp_path / "permissions.db")
    store = PermissionStore(path)
    await store.initialize()
    added = asyncio.get_running_loop().create_future()

    async def published(req):
        added.set_result(req)

    queue = ApprovalQueue(permission_store=store, on_request_added=published)
    policy = ApprovalPolicy(lambda _: None, "Once", "Deny", timedelta(seconds=0.15), 0.05)

    async def run():
        with queue.channel_approvals(approval_listener(queue, None, None, policy)):
            return await queue.request_approval("TaskFeature", "list_my_tasks", {}, timeout=3)

    waiter = asyncio.create_task(run())
    request = await asyncio.wait_for(added, 2)
    with sqlite3.connect(path) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        decision = asyncio.create_task(queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER))
        await asyncio.sleep(0.27)
        assert not decision.done()
    assert (await decision).persisted
    assert await waiter == (True, "once")


async def test_ui_only_request_keeps_its_own_deadline():
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    queue = ApprovalQueue()
    policy = ApprovalPolicy(lambda _: None, "Once", "Deny", timedelta(seconds=0.1), 0.01)

    async def run():
        with queue.channel_approvals(approval_listener(queue, None, None, policy)):
            return await queue.request_approval("FilesFeature", "write", {}, timeout=3)

    waiter = asyncio.create_task(run())
    async with asyncio.timeout(2):
        while not queue.pending_requests:
            await asyncio.sleep(0)
        request, = queue.pending_requests
        await asyncio.sleep(0.2)
        assert queue.pending_count == 1
        assert await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
        assert await waiter == (True, "once")


async def test_ui_only_request_without_owner_deadline_cannot_block_private_worker():
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    queue = ApprovalQueue()
    policy = ApprovalPolicy(lambda _: None, "Once", "Deny", timedelta(seconds=0.1), 0.01)
    with queue.channel_approvals(approval_listener(queue, None, None, policy)):
        async with asyncio.timeout(1):
            assert await queue.request_approval("FilesFeature", "write", {}) == (False, "timeout")
    assert not queue.pending_count


@pytest.mark.parametrize("quiet", [False, True])
async def test_private_dispatch_obeys_shutdown_and_allows_only_its_own_ask(tmp_path, quiet):
    from datetime import time

    from kestrel_sdk.channels import ChannelMessage, MessageDirection
    from kestrel_sdk.signals import AttentionPolicy, Status
    from kestrel_sovereign.agent.turn_lifecycle import TurnLifecycleMixin, current_turn_is_signal_driven
    from kestrel_sovereign.features.security.hooks import HookInput, SecurityHook
    from kestrel_sovereign.features.security.permissions import PermissionLevel, PermissionStore
    from kestrel_sovereign.signals import OrderedLockManager, SignalDispatcher, SignalLogStore, SourceRegistry
    from kestrel_sovereign.signals.context import bind_current_signal
    from kestrel_sovereign.signals.sources.channels import (
        build_channel_message_registration, build_signal_for_channel_message,
    )
    from kestrel_sovereign.storage.db import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "signals.db"))
    await backend.connect()
    store = SignalLogStore(backend)
    await store.initialize()
    agent = TurnLifecycleMixin()
    agent.did = "did:test:channel"
    registry = SourceRegistry()
    if quiet:
        source = build_channel_message_registration()
        source.attention_policy = AttentionPolicy(quiet_hours=(time(11), time(13)))
        registry.register(source)
    dispatcher = SignalDispatcher(
        agent=agent, registry=registry, lock_manager=OrderedLockManager(), store=store,
        clock=lambda: datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
    )
    permissions = PermissionStore(str(tmp_path / "permissions.db"))
    await permissions.initialize()
    await permissions.register_tool("TaskFeature", "list_my_tasks", PermissionLevel.ASK)
    queue = ApprovalQueue(permission_store=permissions)
    hook = SecurityHook(permissions, queue)
    decisions = []

    def incoming():
        return build_signal_for_channel_message(
            ChannelMessage(channel_type="whatsapp", direction=MessageDirection.INBOUND,
                           sender="participant", recipient="companion", content="private direct message"),
            target_agent=agent.did, session_id="owner-thread",
        )

    async def notify(request):
        decisions.append(request.id)
        assert await queue.submit_channel_decision(request, True)

    async def ask(session):
        return await hook.execute(HookInput(
            session_id=session, hook_event_name="PreToolUse", feature_name="TaskFeature",
            tool_name="list_my_tasks", tool_input={},
        ))

    entered, release = asyncio.Event(), asyncio.Event()

    async def execute(prompt, *, session_id, **kwargs):
        assert current_turn_is_signal_driven()
        with queue.channel_approvals(ChannelListener(notify, 5)):
            await ask("wrong-thread")
            with bind_current_signal(incoming()):
                await ask(session_id)
            assert not decisions
            await ask(session_id)
        entered.set()
        await release.wait()

    try:
        await dispatcher.initialize_durable_delivery()
        async with asyncio.timeout(5):
            if quiet:
                release.set()
                result = await dispatcher.dispatch_private_message(incoming(), execute)
                assert result.status == Status.DROPPED_QUIET_HOURS
                assert not entered.is_set() and not decisions
                return
            task = asyncio.create_task(dispatcher.dispatch_private_message(incoming(), execute))
            await entered.wait()
            closing = asyncio.create_task(dispatcher.shutdown_durable_delivery())
            await asyncio.sleep(0)
            assert not closing.done()
            release.set()
            assert (await task).status == Status.OK
            await closing
            assert len(decisions) == 1
            assert (await dispatcher.dispatch_private_message(incoming(), execute)).status != Status.OK
            assert len(decisions) == 1 and not queue.pending_requests
    finally:
        release.set()
        await dispatcher.shutdown_durable_delivery()
        await backend.close()


async def test_stalled_ui_consumes_private_channel_deadline():
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    async def stalled(request):
        await request.resume_event.wait()

    queue = ApprovalQueue(on_request_added=stalled)
    policy = ApprovalPolicy(lambda _: None, "Once", "Deny", timedelta(seconds=0.1), 0.01)
    with queue.channel_approvals(approval_listener(queue, None, None, policy)):
        async with asyncio.timeout(1):
            assert await queue.request_approval("FilesFeature", "write", {}) == (False, "timeout")
    assert not queue.pending_requests


def test_private_callback_requires_a_finite_lifetime():
    queue = ApprovalQueue()

    async def publish(request):
        await request.resume_event.wait()

    with pytest.raises(TypeError, match="ChannelListener"):
        with queue.channel_approvals(publish):
            pytest.fail("Unbounded approval channel admitted")


async def test_stalled_withdrawal_cannot_extend_private_turn():
    from kestrel_sovereign.services.channel_approval import ApprovalPolicy, approval_listener

    entered = asyncio.Event()

    async def withdraw(request, reason):
        entered.set()
        await asyncio.Event().wait()

    queue = ApprovalQueue(on_request_withdrawn=withdraw)
    policy = ApprovalPolicy(lambda _: None, "Once", "Deny", timedelta(seconds=0.08), 0.01)
    with queue.channel_approvals(approval_listener(queue, None, None, policy)):
        async with asyncio.timeout(1):
            approved, _ = await queue.request_approval("FilesFeature", "write", {})
            assert not approved
    assert entered.is_set() and not queue.pending_requests


@pytest.mark.parametrize("lifetime", [-1, 0, float("nan"), float("inf")])
def test_private_listener_rejects_invalid_lifetime(lifetime):
    with pytest.raises(ValueError):
        ChannelListener(asyncio.sleep, lifetime)


async def test_returning_channel_listener_cannot_leave_unbounded_waiter():
    published = asyncio.Event()

    async def announce(request):
        published.set()

    queue = ApprovalQueue()
    with queue.channel_approvals(ChannelListener(announce, 0.08)):
        async with asyncio.timeout(1):
            assert await queue.request_approval("TaskFeature", "list_my_tasks", {}) == (False, "timeout")
    assert published.is_set() and not queue.pending_requests
