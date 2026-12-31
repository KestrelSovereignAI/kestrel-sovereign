"""A pending approval ends with its turn, and an unanswered one is not re-asked (#4821).

On 2026-12-29 a subagent's ``fs_list`` call waited 300 s on an approval nobody
answered, then asked again, seven times. A Stop sent meanwhile never reached
the wait: the request was raised inside a tool batch, which Stop joins rather
than cancels. These tests hold the queue to two rules:

* a request whose turn is stopped is withdrawn as ``stopped`` at once, whether
  Stop reaches it as the turn's flag or as a cancellation of its own task;
* once a request in a turn has timed out, the turn raises no further request:
  each later one is refused as ``unanswered`` without being queued.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from kestrel_sovereign.agent.invocation import (
    current_unanswered_approval,
    invocation_scope,
)
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.features.security.approval_queue import (
    ApprovalQueue,
    ApprovalStatus,
    ChannelListener,
    classify_denial,
)
from kestrel_sovereign.features.security.permissions import PermissionLevel
from tests.shared.approval_deciders import SOVEREIGN_DECIDER
from tests.shared.caller_turn import caller_turn


class _Store:
    """The permission store calls a plain ASK request makes, recorded.

    ``hold`` names a decision whose audit write waits on ``release``, so a
    test can hold a submitted decision mid-persist.
    """

    def __init__(self, hold: str | None = None):
        self.rows: list[dict] = []
        self.hold = hold
        self.holding = asyncio.Event()
        self.release = asyncio.Event()

    async def get_permission(self, feature_name, tool_name):
        return PermissionLevel.ASK

    def get_global_auto_mode(self) -> bool:
        return False

    async def log_decision(self, **row):
        if row["decision"] == self.hold:
            self.holding.set()
            await self.release.wait()
        self.rows.append(row)
        return len(self.rows)


class _Turns:
    """An agent's request lifecycle, reduced to the Stop flag."""

    def __init__(self):
        self.stopped: set[str] = set()

    def is_request_cancelled(self, request_id=None):
        return request_id in self.stopped


async def _until(predicate, *, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


def _queue(store, agent, withdrawn=None, added=None):
    async def on_added(request):
        if added is not None:
            added.append(request.id)

    async def on_withdrawn(request, reason):
        if withdrawn is not None:
            withdrawn.append((request.id, reason))

    return ApprovalQueue(
        on_request_added=on_added,
        on_request_withdrawn=on_withdrawn,
        permission_store=store,
        agent=agent,
    )


async def _ask(queue, turn_id, *, timeout=300.0, tool="fs-list"):
    with invocation_scope(turn_id):
        return await queue.request_approval(
            feature_name="computer_use",
            tool_name=tool,
            tool_args={"path": "/srv/data"},
            timeout=timeout,
        )


@pytest.mark.asyncio
async def test_a_stopped_turn_withdraws_its_pending_approval_at_once():
    """The #4821 wait: Stop sets the turn's flag, and no task is cancelled.

    The request asks for 300 s. It must settle as ``stopped`` within the
    test's two seconds, leave the queue, close the modal, and be audited.
    """
    store, turns, withdrawn = _Store(), _Turns(), []
    queue = _queue(store, turns, withdrawn)
    waiter = asyncio.create_task(_ask(queue, "turn-stopped"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    turns.stopped.add("turn-stopped")
    async with asyncio.timeout(2):
        result = await waiter

    assert result == (False, "stopped")
    assert request.status is ApprovalStatus.STOPPED
    assert queue.pending_requests == []
    assert withdrawn == [(request.id, "stopped")]
    assert [row["decision"] for row in store.rows] == ["stopped"]
    assert classify_denial("stopped").is_user_denial is False


@pytest.mark.asyncio
async def test_stopping_another_turn_leaves_the_request_waiting():
    store, turns = _Store(), _Turns()
    queue = _queue(store, turns)
    waiter = asyncio.create_task(_ask(queue, "turn-live"))
    try:
        await _until(lambda: queue.pending_requests)
        turns.stopped.add("some-other-turn")
        await asyncio.sleep(0.3)
        assert not waiter.done()
        assert len(queue.pending_requests) == 1
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_stop_that_cancels_the_waiting_task_also_withdraws_the_request():
    """Stop reaching the wait as its own task's cancellation.

    A disconnect leaves the request open for a late answer (#2558). A Stop
    does not: the turn is over, so the request is withdrawn and audited, and
    the cancellation still propagates.
    """
    store, turns, withdrawn = _Store(), _Turns(), []
    queue = _queue(store, turns, withdrawn)
    waiter = asyncio.create_task(_ask(queue, "turn-cancelled"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    turns.stopped.add("turn-cancelled")
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert request.status is ApprovalStatus.STOPPED
    assert queue.pending_requests == []
    assert withdrawn == [(request.id, "stopped")]
    assert [row["decision"] for row in store.rows] == ["stopped"]


@pytest.mark.asyncio
async def test_a_cancellation_without_a_stop_still_leaves_the_request_open():
    """Control for the test above: only Stop withdraws a cancelled wait."""
    store, turns, withdrawn = _Store(), _Turns(), []
    queue = _queue(store, turns, withdrawn)
    waiter = asyncio.create_task(_ask(queue, "turn-disconnected"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert request.status is ApprovalStatus.AWAITER_GONE
    assert queue.pending_requests == [request]
    assert withdrawn == []


@pytest.mark.asyncio
async def test_a_decision_that_landed_before_stop_cancelled_the_wait_stands():
    """Stop cancels the waiter after the person's decision was recorded.

    The decision is the record: the request is not re-audited as
    ``stopped``, and no withdrawal is sent for a modal the decision closed.
    """
    store, turns, withdrawn = _Store(), _Turns(), []
    queue = _queue(store, turns, withdrawn)
    waiter = asyncio.create_task(_ask(queue, "turn-decided"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    decision = await queue.submit_decision(
        request.id, True, "once", operator_caller=SOVEREIGN_DECIDER,
    )
    assert request.resume_event.is_set() and not waiter.done()
    turns.stopped.add("turn-decided")
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert decision.awaiter_gone is False
    assert request.status is ApprovalStatus.AWAITER_GONE
    assert [row["decision"] for row in store.rows] == ["user_approved"]
    assert withdrawn == []


@pytest.mark.asyncio
async def test_a_decision_submitted_as_the_turn_stops_is_reported_orphaned():
    """An approval whose audit write is still in flight when Stop lands.

    The waiter withdraws the request; the submitter must then be told its
    click released nothing (``awaiter_gone``), as for a timeout.
    """
    store, turns = _Store(hold="user_approved"), _Turns()
    queue = _queue(store, turns)
    waiter = asyncio.create_task(_ask(queue, "turn-race"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    submit = asyncio.create_task(
        queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
    )
    async with asyncio.timeout(2):
        await store.holding.wait()
    turns.stopped.add("turn-race")
    await _until(lambda: request.status is ApprovalStatus.STOPPED)
    store.release.set()

    async with asyncio.timeout(2):
        result, decision = await asyncio.gather(waiter, submit)
    assert result == (False, "stopped")
    assert decision.in_memory is True
    assert decision.awaiter_gone is True


@pytest.mark.asyncio
async def test_after_a_timeout_the_turn_raises_no_further_request():
    """The #4821 loop: the same call, asked again, waited the window again.

    After one request in a turn times out, the next -- the same call or a
    different one -- is refused as ``unanswered`` without being queued, and
    audited as such. Another turn is unaffected.
    """
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    with invocation_scope("turn-unanswered"):
        first = await queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": "/srv/data"}, timeout=0.05,
        )
        async with asyncio.timeout(1):
            same = await queue.request_approval(
                feature_name="computer_use", tool_name="fs-list",
                tool_args={"path": "/srv/data"}, timeout=300.0,
            )
            other = await queue.request_approval(
                feature_name="ComputerUseFeature", tool_name="computer_use",
                tool_args={"task": "list it"}, timeout=300.0,
            )

    assert first == (False, "timeout")
    assert same == (False, "unanswered")
    assert other == (False, "unanswered")
    assert len(added) == 1, "a refused request must not be raised"
    assert queue.pending_requests == []
    assert [row["decision"] for row in store.rows] == ["timeout", "unanswered", "unanswered"]

    fresh = asyncio.create_task(_ask(queue, "turn-next"))
    try:
        await _until(lambda: queue.pending_requests)
        assert len(added) == 2
    finally:
        fresh.cancel()
        await asyncio.gather(fresh, return_exceptions=True)


@pytest.mark.asyncio
async def test_when_two_requests_time_out_together_the_first_is_remembered():
    """Two of one turn's requests wait at once and both time out. Later
    refusals name the first, which is where an operator should look."""
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    def ask(path, timeout):
        return asyncio.create_task(queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": path}, timeout=timeout,
        ))

    with invocation_scope("turn-two-waits"):
        first = ask("/srv/a", 0.1)
        await _until(lambda: len(added) == 1)
        second = ask("/srv/b", 0.2)
        await _until(lambda: len(added) == 2)
        assert await asyncio.gather(first, second) == [(False, "timeout")] * 2
        assert current_unanswered_approval("console") == added[0]


@pytest.mark.asyncio
async def test_an_unanswered_sovereign_request_refuses_only_sovereign_requests(monkeypatch):
    """A Sovereign-only request is hidden from every other operator's pending
    list, so its timeout says nothing about whether the turn's operator is
    answering. Their next ordinary request is still raised (#4821 review)."""
    credential = "test-4821-sovereign-credential"
    monkeypatch.setenv("KESTREL_API_KEY", credential)
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    def ask(**kwargs):
        return queue.request_approval(
            feature_name="SecurityFeature", tool_name="set_permission",
            tool_args={"level": "allow"}, **kwargs,
        )

    with invocation_scope("turn-sovereign"), caller_turn(CallerContext.sovereign(credential=credential)):
        assert await ask(timeout=0.05, sovereign_once=True) == (False, "timeout")
        assert await ask(timeout=0.05, sovereign_once=True) == (False, "unanswered")
        ordinary = asyncio.create_task(ask(timeout=300.0))
        try:
            await _until(lambda: len(added) == 2)
            assert not ordinary.done()
        finally:
            ordinary.cancel()
            await asyncio.gather(ordinary, return_exceptions=True)


@pytest.mark.asyncio
async def test_an_unanswered_channel_offer_refuses_only_channel_offers():
    """A request offered on a private channel waits that channel's shorter
    window. Its timeout does not refuse a request only the console can
    answer (#4821 review)."""
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    async def offer(_request):
        return None

    listener = ChannelListener(offer, 0.05, lambda request: request.tool_name == "offered")

    def ask(tool):
        return queue.request_approval(
            feature_name="FilesFeature", tool_name=tool, tool_args={}, timeout=300.0,
        )

    with invocation_scope("turn-channel"), queue.channel_approvals(listener):
        assert await ask("offered") == (False, "timeout")
        assert await ask("offered") == (False, "unanswered")
        console = asyncio.create_task(ask("console_only"))
        try:
            await _until(lambda: len(added) == 2)
            assert not console.done()
        finally:
            console.cancel()
            await asyncio.gather(console, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_request_raised_after_its_turn_stopped_is_never_shown():
    store, turns, added, withdrawn = _Store(), _Turns(), [], []
    queue = _queue(store, turns, withdrawn=withdrawn, added=added)
    turns.stopped.add("turn-already-stopped")

    assert await _ask(queue, "turn-already-stopped") == (False, "stopped")
    assert added == []
    assert queue.pending_requests == []
    assert withdrawn == []
    assert [row["decision"] for row in store.rows] == ["stopped"]


@pytest.mark.asyncio
async def test_an_approval_that_lands_after_stop_does_not_release_the_call():
    """Review round 2, P2: a decision can land between Stop and the wait's
    next poll (or while a channel prompt holds the wait). Stop wins: the
    call is not released after its turn was stopped."""
    store, turns, withdrawn = _Store(), _Turns(), []
    queue = _queue(store, turns, withdrawn)
    waiter = asyncio.create_task(_ask(queue, "turn-late-approve"))
    await _until(lambda: queue.pending_requests)
    (request,) = queue.pending_requests

    turns.stopped.add("turn-late-approve")
    await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
    async with asyncio.timeout(2):
        result = await waiter

    assert result == (False, "stopped")
    assert request.status is ApprovalStatus.STOPPED


@pytest.mark.asyncio
async def test_an_approver_who_answered_in_this_turn_is_not_silenced_by_a_timeout():
    """Review round 2, P3: two requests wait at once; the operator answers
    one and the other times out. The operator is answering, so the turn's
    next request is still raised."""
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    def ask(path, timeout):
        return asyncio.create_task(queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": path}, timeout=timeout,
        ))

    with invocation_scope("turn-answering"):
        answered = ask("/srv/a", 300.0)
        await _until(lambda: len(added) == 1)
        lapsed = ask("/srv/b", 0.2)
        await _until(lambda: len(added) == 2)
        await queue.submit_decision(added[0], True, "once", operator_caller=SOVEREIGN_DECIDER)
        assert await answered == (True, "once")
        assert await lapsed == (False, "timeout")
        assert current_unanswered_approval("console") is None
        nxt = ask("/srv/c", 300.0)
        try:
            await _until(lambda: len(added) == 3)
        finally:
            nxt.cancel()
            await asyncio.gather(nxt, return_exceptions=True)


@pytest.mark.asyncio
async def test_an_answer_after_a_timeout_lifts_the_mark():
    """One of two waiting requests times out before anyone answers, then the
    operator answers the other. They are answering after all, so the turn's
    next request is raised."""
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    def ask(path, timeout):
        return asyncio.create_task(queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": path}, timeout=timeout,
        ))

    with invocation_scope("turn-late-answer"):
        waiting = ask("/srv/a", 300.0)
        await _until(lambda: len(added) == 1)
        assert await ask("/srv/b", 0.05) == (False, "timeout")
        assert current_unanswered_approval("console") == added[1]
        await queue.submit_decision(added[0], True, "once", operator_caller=SOVEREIGN_DECIDER)
        assert await waiting == (True, "once")
        assert current_unanswered_approval("console") is None
        nxt = ask("/srv/c", 300.0)
        try:
            await _until(lambda: len(added) == 3)
        finally:
            nxt.cancel()
            await asyncio.gather(nxt, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_cancelled_request_does_not_lift_the_mark():
    """Review round 3, P3: a cancellation is not an answer. A channel prompt
    that fails to send or expires cancels its request; that must not tell
    the turn its approver is answering again."""
    store, turns, added = _Store(), _Turns(), []
    queue = _queue(store, turns, added=added)

    def ask(path, timeout):
        return asyncio.create_task(queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": path}, timeout=timeout,
        ))

    with invocation_scope("turn-cancelled"):
        waiting = ask("/srv/a", 300.0)
        await _until(lambda: len(added) == 1)
        assert await ask("/srv/b", 0.05) == (False, "timeout")
        assert queue.cancel_request(added[0])
        assert await waiting == (False, "cancelled")
        assert current_unanswered_approval("console") == added[1]
        assert await ask("/srv/c", 300.0) == (False, "unanswered")
        assert len(added) == 2


@pytest.mark.asyncio
async def test_a_decision_in_flight_at_the_deadline_is_not_unanswered():
    """Review round 2, P3: the operator clicked before the deadline and the
    decision was still being written when it passed. That is an answer."""
    store, turns = _Store(hold="user_approved"), _Turns()
    queue = _queue(store, turns)
    with invocation_scope("turn-late-click"):
        waiter = asyncio.create_task(queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": "/srv/a"}, timeout=0.3,
        ))
        await _until(lambda: queue.pending_requests)
        (request,) = queue.pending_requests
        submit = asyncio.create_task(
            queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
        )
        async with asyncio.timeout(2):
            await store.holding.wait()
        # The deadline passes while the decision is still being written.
        await _until(lambda: request.status is ApprovalStatus.TIMEOUT)
        store.release.set()
        async with asyncio.timeout(2):
            assert await waiter == (False, "timeout")
            await submit
        assert current_unanswered_approval("console") is None


@pytest.mark.asyncio
async def test_a_request_outside_any_turn_keeps_its_old_behaviour():
    """No turn, no memory: two timeouts in a row each wait their window."""
    store, added = _Store(), []
    queue = _queue(store, _Turns(), added=added)
    for _ in range(2):
        assert await queue.request_approval(
            feature_name="computer_use", tool_name="fs-list",
            tool_args={"path": "/srv/data"}, timeout=0.05,
        ) == (False, "timeout")
    assert len(added) == 2


@pytest.mark.parametrize(
    "scope, unanswered",
    [
        ("timeout", True),
        ("unanswered", True),
        ("stopped", False),
        ("no_approver", False),
        ("denied", False),
        ("user_denied", False),
    ],
)
def test_only_an_unanswered_refusal_tells_the_model_not_to_ask_again(scope, unanswered):
    denial = classify_denial(scope)
    assert denial.unanswered is unanswered
    text = denial.refusal("computer_use.fs-list")
    assert text.startswith("computer_use.fs-list not approved — ")
    assert ("Do not request it again in this turn" in text) is unanswered
    assert ("It was not run." in text) is unanswered
    if scope in ("timeout", "unanswered", "stopped"):
        assert denial.is_user_denial is False


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["timeout", "unanswered"])
async def test_the_security_hook_tells_the_model_an_unanswered_call_is_final(scope):
    """The hook's refusal is the text the model reads (#4821).

    ``not approved — the approval request timed out.`` read as a transient
    failure, and the model asked again. The refusal must say the call did not
    run and must not be requested again in the turn.
    """
    from kestrel_sdk.hooks.base import HookEvent, HookInput, PermissionDecision

    from kestrel_sovereign.features.security.hooks import SecurityHook

    class _Queue:
        async def request_approval(self, **_kwargs):
            return (False, scope)

    hook = SecurityHook(_Store(), _Queue())
    output = await hook.execute(HookInput(
        session_id="chat-session",
        hook_event_name=HookEvent.PRE_TOOL_USE.value,
        tool_name="list_things",
        tool_input={},
        feature_name="SomeFeature",
    ))

    assert output.permission_decision == PermissionDecision.DENY
    assert output.permission_reason == classify_denial(scope).refusal("SomeFeature.list_things")
    assert "Do not request it again in this turn" in output.permission_reason


class _ChannelWork:
    """The parts of a private-channel turn an approval prompt touches.

    The database is replaced by a choice that stays undecided, so the prompt
    waits as it does while the owner has not tapped.
    """

    def __init__(self):
        self.deleted = 0
        self.inbox = SimpleNamespace(sponsor_policy=None)
        self.conn = SimpleNamespace(fetchrow=self._fetchrow, execute=self._execute)

    @asynccontextmanager
    async def dispatch_transaction(self):
        yield

    async def _fetchrow(self, *_args):
        return {"approved": None}

    async def _execute(self, query, *_args):
        if query.startswith("DELETE FROM kestrel_private_choices"):
            self.deleted += 1


@pytest.mark.asyncio
async def test_stop_ends_an_approval_held_by_a_private_channel_prompt(monkeypatch):
    """Review rounds 2-4, P2: the queue awaits a channel prompt before its own
    Stop-aware wait, and the prompt waits until a tap or its lifetime ends.
    It must see Stop itself, retire its choice, and let the request be
    withdrawn as stopped."""
    from kestrel_sovereign.services.channel_approval import (
        ApprovalPolicy,
        ApprovalPrompt,
        approval_listener,
    )

    async def active(_prompt):
        return None

    monkeypatch.setattr(ApprovalPrompt, "_check", active)
    store, turns, added, withdrawn, sent = _Store(), _Turns(), [], [], []
    queue = _queue(store, turns, withdrawn=withdrawn, added=added)
    work = _ChannelWork()
    policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=300), 0.05)

    async def send(prompt):
        sent.append(prompt)

    with invocation_scope("turn-channel-stop"), queue.channel_approvals(
        approval_listener(queue, work, send, policy)
    ):
        waiter = asyncio.create_task(queue.request_approval(
            feature_name="FilesFeature", tool_name="write_file", tool_args={}, timeout=300.0,
        ))
        await _until(lambda: sent)
        await asyncio.sleep(0.1)
        assert not waiter.done(), "the prompt must hold the wait until Stop"
        turns.stopped.add("turn-channel-stop")
        async with asyncio.timeout(2):
            assert await waiter == (False, "stopped")

    (request,) = [prompt.request for prompt in sent]
    assert request.status is ApprovalStatus.STOPPED
    assert work.deleted == 1, "the prompt's choice must be retired so a later tap finds nothing"
    assert queue.pending_requests == []
    assert [reason for _, reason in withdrawn] == ["stopped"]


@pytest.mark.asyncio
async def test_a_prompt_queued_behind_another_is_not_sent_after_stop(monkeypatch):
    """Review round 5, P2: prompts in one turn are sent one at a time. When
    Stop releases the first, the next must not be sent: its buttons would do
    nothing, and the owner is billed for it after pressing Stop."""
    from kestrel_sovereign.services.channel_approval import (
        ApprovalPolicy,
        ApprovalPrompt,
        approval_listener,
    )

    async def active(_prompt):
        return None

    monkeypatch.setattr(ApprovalPrompt, "_check", active)
    store, turns, added, sent = _Store(), _Turns(), [], []
    queue = _queue(store, turns, added=added)
    work = _ChannelWork()
    policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=300), 0.05)

    async def send(prompt):
        sent.append(prompt.request.tool_name)

    def ask(tool):
        return asyncio.create_task(queue.request_approval(
            feature_name="FilesFeature", tool_name=tool, tool_args={}, timeout=300.0,
        ))

    with invocation_scope("turn-channel-two"), queue.channel_approvals(
        approval_listener(queue, work, send, policy)
    ):
        first = ask("write_a")
        await _until(lambda: sent)
        second = ask("write_b")
        await _until(lambda: len(added) == 2)
        await asyncio.sleep(0.1)
        assert sent == ["write_a"], "the second prompt must wait for the first"
        turns.stopped.add("turn-channel-two")
        async with asyncio.timeout(2):
            assert await asyncio.gather(first, second) == [(False, "stopped"), (False, "stopped")]

    assert sent == ["write_a"], "a prompt was sent after the Stop"
    assert queue.pending_requests == []


@pytest.mark.asyncio
async def test_a_channel_prompt_for_a_stopped_turn_reads_no_decision():
    from kestrel_sovereign.features.security.approval_queue import ApprovalRequest
    from kestrel_sovereign.services.channel_approval import (
        ApprovalPolicy,
        ApprovalPrompt,
    )

    class _NoDatabase:
        def dispatch_transaction(self):
            raise AssertionError("a stopped prompt must not read its choice")

    request = ApprovalRequest(
        id="req-stopped", feature_name="FilesFeature", tool_name="write_file", tool_args={},
        created_at=datetime.now(UTC), stop_requested=lambda: True,
    )
    policy = ApprovalPolicy(lambda req: req.tool_name, "Once", "Deny", timedelta(seconds=300), 0.05)
    work = _NoDatabase()
    work.conn = None
    prompt = ApprovalPrompt(work, policy, request, "write_file")
    async with asyncio.timeout(1):
        await prompt.wait(ApprovalQueue())
    assert request.status is ApprovalStatus.PENDING
