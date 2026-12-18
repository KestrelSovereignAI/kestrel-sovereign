"""#4462: an audit that falls due during the CONVERSATION wait runs at admission.

Locked turn admission used to raise when the 24 h deadline (or the
interaction interval) had passed since the turn's pre-lock check, and the
generic ``except`` latched durable Safe Mode as ``state_unavailable``. That
took two production agents out of the fleet until a Sovereign exit. Admission now
runs the same full audit the periodic path runs, under the state guard it
already holds, and admits or refuses on that audit's actual result. Every
other fail-closed check still runs first, unchanged, and never calls the
verifier.

The clock is driven through ``_constitution_clock`` (``_constitution_now``),
never by sleeping.
"""

import asyncio
import contextvars
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.agent.constitution import (
    _CONSTITUTION_ADMISSION,
    ConstitutionMixin,
    SafeModeCause,
    _DueAuditOutcome,
)
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.storage.async_storage import AsyncStorage
from tests.integration.test_constitution_refusal_races import _agent
from tests.integration.test_constitution_turn_admission import _ready_turn

DAY = timedelta(hours=24)
EPSILON = timedelta(seconds=1)
FINDING = "INTEGRITY FAILURE: probe finding at admission"
_TURN_INPUT = contextvars.ContextVar("admission_audit_turn_input", default=None)


class _Verifier:
    """Counts audits; delegates to the agent's real verifier by default.

    Recording a success verifies a second time inside its own commit (the
    final native attestation). ``calls`` counts audits, the verifications
    made outside a transaction; ``attestations`` counts the in-commit ones,
    which always use the real verifier.
    """

    def __init__(self, agent, *, result=None, before=None, raises=None):
        self.agent = agent
        self.native = agent._verify_constitution_integrity
        self.result = result
        self.before = before
        self.raises = raises
        self.calls = 0
        self.attestations = 0
        agent._verify_constitution_integrity = self

    async def __call__(self):
        if self.agent._raw_storage.owns_open_transaction is True:
            self.attestations += 1
            return await self.native()
        self.calls += 1
        if self.before is not None:
            await self.before()
        if self.raises is not None:
            raise self.raises
        if self.result is not None:
            return self.result
        return await self.native()


async def _setup(storage, native_tool_effect_agent):
    """A real agent on real storage whose last audit was at ``audited``.

    The clock starts one second before the 24 h deadline: a pre-lock check
    at that time does not audit.
    """
    execution_agent = await native_tool_effect_agent(
        did=storage.agent_id, borrowed_storage=storage,
    )
    agent, _ = await _ready_turn(storage, execution_agent=execution_agent)
    state = await agent._constitution_state_store.load(storage.agent_id)
    audited = state.last_successful_audit_at
    assert audited is not None and not state.safe_mode
    clock = [audited + DAY - EPSILON]
    agent._constitution_clock = lambda: clock[0]
    return agent, audited, clock


async def _state(agent):
    return await agent._constitution_state_store.load(agent.agent_id)


async def _events(agent):
    return await agent._constitution_state_store.list_events(agent.agent_id)


def _event_types(events):
    return [event["event_type"] for event in events]


async def _admit(agent, user_input="hello"):
    """Run locked admission inside a real turn; return (block, token, turn id)."""
    async with agent._turn_lifecycle():
        from kestrel_sovereign.agent.turn_lifecycle import _live_turn_binding

        binding = _live_turn_binding(agent)
        assert binding is not None
        block = await agent._genesis_audit_cognition_block(user_input)
        return block, _CONSTITUTION_ADMISSION.get(), binding.turn_id


def _anchor_observer(agent):
    observer = type("AuditAnchorFeature", (), {})()
    observer.on_audit_complete = AsyncMock()
    agent.features["audit-anchor-observer"] = observer
    return observer


def _admitted(token, agent, turn_id):
    return token is not None and token[0] is agent and token[1] == turn_id


async def _concurrent_refusal(agent, storage):
    """A transaction-owning task refuses without waiting for the state guard.

    It bumps the refusal generation and latches the restriction in memory
    only, as a refusal from inside a caller's transaction does in production.
    """
    async def refuse():
        async with storage.transaction():
            return await agent.enter_safe_mode(
                "concurrent refusal", cause=SafeModeCause.MEMORY_UNREADABLE.value,
            )

    assert await asyncio.create_task(refuse()) is False


async def _storage(db_backend, label):
    storage = AsyncStorage(backend=db_backend, agent_id=f"did:test:{label}:" + uuid4().hex)
    await storage.initialize()
    return storage


# ---------------------------------------------------------------------------
# The regression: the deadline passes while the turn waits for CONVERSATION
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("streaming", [False, True])
async def test_deadline_passing_during_the_lock_wait_audits_and_admits(
    db_backend, native_tool_effect_agent, monkeypatch, streaming,
):
    storage = await _storage(db_backend, "admission-deadline")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        verifier = _Verifier(agent)
        events_before = len(await _events(agent))
        governance_reads = []
        native_governance = ConstitutionMixin._locked_turn_governance

        async def recorded_governance(self, store):
            result = await native_governance(self, store)
            governance_reads.append(result)
            return result

        monkeypatch.setattr(ConstitutionMixin, "_locked_turn_governance", recorded_governance)
        tokens, cognition = [], []

        async def body(user_input, *args, **kwargs):
            from kestrel_sovereign.agent.turn_lifecycle import _live_turn_binding

            cognition.append(user_input)
            tokens.append((_CONSTITUTION_ADMISSION.get(), _live_turn_binding(agent).turn_id))
            return "admitted"

        async def streamed(*args, **kwargs):
            yield await body(*args, **kwargs)

        agent._process_input_traced_locked = body
        agent._process_input_streaming_traced_locked = streamed
        lifecycle = agent._turn_lifecycle

        @asynccontextmanager
        async def waits_past_the_deadline():
            # The pre-lock check ran at T-1s and did not audit. The deadline
            # passes while this turn waits for CONVERSATION.
            assert verifier.calls == 0
            clock[0] = audited + DAY + EPSILON
            async with lifecycle() as turn:
                yield turn

        agent._turn_lifecycle = waits_past_the_deadline
        if streaming:
            result = "".join([part async for part in agent.process_input_streaming("hello")])
        else:
            result = await agent.process_input("hello")

        assert result == "admitted", result
        # One audit; recording it attests once more inside its own commit.
        assert verifier.calls == 1 and verifier.attestations == 1
        assert cognition == ["hello"]
        assert agent._safe_mode is False
        assert agent._constitution_state_load_error is None
        state = await _state(agent)
        assert state.safe_mode is False
        assert state.last_successful_audit_at == audited + DAY + EPSILON
        assert state.interaction_count == 0
        new_events = (await _events(agent))[events_before:]
        succeeded = [event for event in new_events if event["event_type"] == "audit_succeeded"]
        assert len(succeeded) == 1, new_events
        # The audit's source tells admission apart from the periodic path.
        assert succeeded[0]["reason"] == "turn_admission"
        assert "safe_mode_entered" not in _event_types(new_events)
        # The token comes from the post-audit governance read.
        assert len(governance_reads) == 2
        [(token, turn_id)] = tokens
        _, digest, receipt = governance_reads[1]
        assert token[0] is agent and token[1] == turn_id
        assert token[2] == digest and token[3] == receipt
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_two_turns_queued_across_the_deadline_audit_once(db_backend, native_tool_effect_agent):
    """The Dec 16 shape: two turns wait behind a third while the deadline passes."""
    storage = await _storage(db_backend, "admission-queued-pair")
    tasks = []
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        verifier = _Verifier(agent)
        events_before = len(await _events(agent))
        hold, release = asyncio.Event(), asyncio.Event()
        admitted = []

        async def body(user_input, *args, **kwargs):
            if user_input == "holder":
                hold.set()
                await release.wait()
            admitted.append((user_input, _CONSTITUTION_ADMISSION.get() is not None))
            return user_input

        agent._process_input_traced_locked = body
        lifecycle = agent._turn_lifecycle
        queued = {"first": asyncio.Event(), "second": asyncio.Event()}

        @asynccontextmanager
        async def observed():
            # Pre-lock checks are done; this turn now waits for CONVERSATION.
            event = queued.get(_TURN_INPUT.get())
            if event is not None:
                event.set()
            async with lifecycle() as turn:
                yield turn

        async def turn(text):
            _TURN_INPUT.set(text)
            return await agent.process_input(text)

        agent._turn_lifecycle = observed
        tasks.append(asyncio.create_task(turn("holder")))
        await asyncio.wait_for(hold.wait(), 10)
        tasks.append(asyncio.create_task(turn("first")))
        await asyncio.wait_for(queued["first"].wait(), 10)
        tasks.append(asyncio.create_task(turn("second")))
        await asyncio.wait_for(queued["second"].wait(), 10)
        assert verifier.calls == 0
        clock[0] = audited + DAY + EPSILON
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 20)

        assert results == ["holder", "first", "second"], results
        assert verifier.calls == 1
        assert sorted(admitted) == [("first", True), ("holder", True), ("second", True)]
        state = await _state(agent)
        assert state.safe_mode is False and agent._safe_mode is False
        assert state.last_successful_audit_at == audited + DAY + EPSILON
        assert _event_types((await _events(agent))[events_before:]).count("audit_succeeded") == 1
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_interaction_interval_crossed_while_queued_audits_at_admission(
    db_backend, native_tool_effect_agent,
):
    """A later turn's pre-lock audit counts to the interval, then its verifier raises.

    The row is left at the interval with a recent audit time. The turn that
    was already queued meets it at admission. This is the production
    sequence that reaches the count branch.
    """
    storage = await _storage(db_backend, "admission-count-crossing")
    tasks = []
    try:
        agent, _audited, _clock = await _setup(storage, native_tool_effect_agent)
        agent._interaction_count = agent.AUDIT_INTERVAL - 3
        assert await agent._persist_constitution_runtime_state()
        verifier = _Verifier(agent)
        hold, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def body(user_input, *args, **kwargs):
            if user_input == "holder":
                hold.set()
                await release.wait()
            return user_input

        agent._process_input_traced_locked = body
        lifecycle = agent._turn_lifecycle

        @asynccontextmanager
        async def observed():
            if hold.is_set():
                waiting.set()
            async with lifecycle() as turn:
                yield turn

        agent._turn_lifecycle = observed
        tasks.append(asyncio.create_task(agent.process_input("holder")))
        await asyncio.wait_for(hold.wait(), 10)
        tasks.append(asyncio.create_task(agent.process_input("queued")))
        await asyncio.wait_for(waiting.wait(), 10)
        assert (await _state(agent)).interaction_count == agent.AUDIT_INTERVAL - 1

        verifier.raises = OSError("transient read failure during the later turn's audit")
        with pytest.raises(OSError):
            await agent._maybe_audit()
        assert verifier.calls == 1
        assert (await _state(agent)).interaction_count == agent.AUDIT_INTERVAL
        assert agent._safe_mode is False

        verifier.raises = None
        release.set()
        assert await asyncio.wait_for(asyncio.gather(*tasks), 20) == ["holder", "queued"]
        assert verifier.calls == 2
        state = await _state(agent)
        assert state.safe_mode is False and state.interaction_count == 0
        assert agent._safe_mode is False and agent._constitution_state_load_error is None
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_failed_audit_at_admission_records_integrity_not_state_unavailable(
    db_backend, native_tool_effect_agent, streaming,
):
    storage = await _storage(db_backend, "admission-failed-audit")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        verifier = _Verifier(agent, result=(False, FINDING))
        entries = []

        async def recorded_entry(reason, *, cause=SafeModeCause.INTEGRITY.value):
            entered = await ConstitutionMixin.enter_safe_mode(agent, reason, cause=cause)
            entries.append(entered)
            return entered

        agent.enter_safe_mode = recorded_entry
        cognition = AsyncMock(side_effect=AssertionError("a failed audit admitted cognition"))

        async def streamed(*args, **kwargs):
            await cognition(*args, **kwargs)
            yield "unreachable"

        agent._process_input_traced_locked = cognition
        agent._process_input_streaming_traced_locked = streamed
        lifecycle = agent._turn_lifecycle

        @asynccontextmanager
        async def waits_past_the_deadline():
            clock[0] = audited + DAY + EPSILON
            # Precondition: the audit's writes will own their commit.
            assert storage.owns_open_transaction is False
            async with lifecycle() as turn:
                yield turn

        agent._turn_lifecycle = waits_past_the_deadline
        if streaming:
            result = "".join([part async for part in agent.process_input_streaming("hello")])
        else:
            result = await agent.process_input("hello")

        assert "SAFE MODE ACTIVE" in result, result
        assert verifier.calls == 1 and entries == [True]
        cognition.assert_not_awaited()
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.INTEGRITY.value
        assert FINDING in agent._safe_mode_reason
        assert agent._constitution_state_load_error is None
        state = await _state(agent)
        assert state.safe_mode is True
        assert state.safe_mode_cause == SafeModeCause.INTEGRITY.value
        assert FINDING in state.safe_mode_reason
        assert state.last_successful_audit_at == audited
        assert _event_types(await _events(agent))[-1] == "safe_mode_entered"
        # The restriction survives a reload.
        reloaded = await _agent(storage, is_new_identity=False)
        assert reloaded._safe_mode is True
        assert reloaded._safe_mode_cause == SafeModeCause.INTEGRITY.value
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Admission's audit, driven inside a real turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_count_branch_audits_from_the_durable_row(db_backend, native_tool_effect_agent):
    storage = await _storage(db_backend, "admission-count-row")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + timedelta(hours=1)
        agent._interaction_count = agent.AUDIT_INTERVAL
        assert await agent._persist_constitution_runtime_state()
        row = await _state(agent)
        assert row.interaction_count == agent.AUDIT_INTERVAL
        assert (row.revision, row.generation) == (
            agent._constitution_state_revision, agent._constitution_state_generation,
        )
        verifier = _Verifier(agent)
        block, token, turn_id = await _admit(agent)
        assert block is None and _admitted(token, agent, turn_id)
        assert verifier.calls == 1
        state = await _state(agent)
        assert state.interaction_count == 0 and state.safe_mode is False
        assert state.last_successful_audit_at == audited + timedelta(hours=1)
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("row", ["due", "future", "recent"])
async def test_admission_decides_due_from_the_row_not_memory(
    db_backend, native_tool_effect_agent, row,
):
    storage = await _storage(db_backend, "admission-row-not-memory")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        now = audited + timedelta(hours=1)
        clock[0] = now
        if row == "due":
            assert await agent._persist_constitution_runtime_state(
                last_successful_audit_at=now - DAY - EPSILON,
            )
            agent._last_audit_time = now  # memory says "not due"
        elif row == "future":
            assert await agent._persist_constitution_runtime_state(
                last_successful_audit_at=now + timedelta(hours=3),
            )
            agent._last_audit_time = now  # memory says "not future-dated"
        else:
            agent._last_audit_time = now + timedelta(hours=3)  # memory says "future-dated"
        events_before = len(await _events(agent))
        verifier = _Verifier(agent)
        block, token, turn_id = await _admit(agent)
        assert block is None and _admitted(token, agent, turn_id)
        new_events = _event_types((await _events(agent))[events_before:])
        if row == "recent":
            assert verifier.calls == 0 and new_events == []
        else:
            assert verifier.calls == 1
            expected = ["audit_succeeded"] if row == "due" else ["audit_started", "audit_succeeded"]
            assert new_events == expected
            assert (await _state(agent)).last_successful_audit_at == now
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_future_dated_row_persists_the_due_marker_before_verifying(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-future-marker")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        now = audited + timedelta(hours=1)
        clock[0] = now
        assert await agent._persist_constitution_runtime_state(
            last_successful_audit_at=now + timedelta(hours=3),
        )
        seen = []

        async def marker_is_durable():
            events = await _events(agent)
            seen.append((events[-1]["event_type"], events[-1]["reason"],
                         (await _state(agent)).interaction_count))

        verifier = _Verifier(agent, before=marker_is_durable)
        block, token, turn_id = await _admit(agent)
        assert block is None and _admitted(token, agent, turn_id)
        assert verifier.calls == 1
        assert seen == [("audit_started", "future_deadline_verification", agent.AUDIT_INTERVAL)]
        assert (await _state(agent)).last_successful_audit_at == now
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_failed_marker_write_runs_no_verifier_and_admits_nothing(
    db_backend, native_tool_effect_agent, monkeypatch,
):
    storage = await _storage(db_backend, "admission-marker-fails")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        now = audited + timedelta(hours=1)
        clock[0] = now
        assert await agent._persist_constitution_runtime_state(
            last_successful_audit_at=now + timedelta(hours=3),
        )
        store = agent._constitution_state_store
        native_write = store.write

        async def failing_marker(snapshot, *, event_type=None, **kwargs):
            if event_type == "audit_started":
                raise OSError("disk full while writing the due marker")
            return await native_write(snapshot, event_type=event_type, **kwargs)

        monkeypatch.setattr(store, "write", failing_marker)
        verifier = _Verifier(agent)
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 0
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.STATE_NOT_PERSISTED.value
        assert agent._constitution_state_load_error is None
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_not_due_admission_neither_audits_nor_counts(db_backend, native_tool_effect_agent):
    storage = await _storage(db_backend, "admission-not-due")
    try:
        agent, _audited, _clock = await _setup(storage, native_tool_effect_agent)
        agent._interaction_count = 7
        assert await agent._persist_constitution_runtime_state()
        before = await _state(agent)
        verifier = _Verifier(agent)
        block, token, turn_id = await _admit(agent)
        assert block is None and _admitted(token, agent, turn_id)
        assert verifier.calls == 0
        after = await _state(agent)
        assert after.interaction_count == 7 and after.revision == before.revision
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("persist_failure", ["write_error", "attestation"])
async def test_a_pass_that_was_not_recorded_is_not_admitted(
    db_backend, native_tool_effect_agent, monkeypatch, persist_failure,
):
    storage = await _storage(db_backend, "admission-not-recorded")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        observer = _anchor_observer(agent)
        if persist_failure == "write_error":
            store = agent._constitution_state_store
            native_write = store.write

            async def failing_success(snapshot, *, event_type=None, **kwargs):
                if event_type == "audit_succeeded":
                    raise OSError("disk full while recording the audit")
                return await native_write(snapshot, event_type=event_type, **kwargs)

            monkeypatch.setattr(store, "write", failing_success)
            verifier = _Verifier(agent)
        else:
            digest = (await storage.get_node(agent.agent_id)).properties["constitution_hash"]
            verifier = _Verifier(agent)
            native = verifier.native

            async def verify_then_damage():
                result = await native()
                await storage.db.execute_commit(
                    "DELETE FROM graph_node_owners WHERE node_id=? AND agent_id=?",
                    (digest, agent.agent_id),
                )
                return result

            verifier.native = verify_then_damage
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 1
        # The hook still hears about the audit, as a failure.
        observer.on_audit_complete.assert_awaited_once()
        assert observer.on_audit_complete.call_args.args[0]["is_valid"] is False
        state = await _state(agent)
        assert state.last_successful_audit_at == audited
        if persist_failure == "write_error":
            # The cause stays as the persist layer recorded it.
            assert agent._safe_mode_cause == SafeModeCause.STATE_NOT_PERSISTED.value
            assert agent._constitution_state_persistence_pending is True
            assert agent._constitution_state_load_error is None
        else:
            assert agent._safe_mode_cause == SafeModeCause.INTEGRITY.value
            assert state.safe_mode is True
            assert state.safe_mode_cause == SafeModeCause.INTEGRITY.value
            assert agent._constitution_state_load_error is None
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_still_due_after_a_recorded_pass_fails_closed_after_one_audit(
    db_backend, native_tool_effect_agent, monkeypatch,
):
    storage = await _storage(db_backend, "admission-still-due")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        native_governance = ConstitutionMixin._locked_turn_governance
        reads = []

        async def second_read_is_still_due(self, store):
            result = await native_governance(self, store)
            reads.append(result)
            if len(reads) == 2:
                clock[0] = clock[0] + DAY + EPSILON
            return result

        monkeypatch.setattr(ConstitutionMixin, "_locked_turn_governance", second_read_is_still_due)
        verifier = _Verifier(agent)
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 1 and len(reads) == 2
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.STATE_UNAVAILABLE.value
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_an_execution_control_error_from_the_verifier_propagates_unchanged(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-control")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        error = ExecutionAuthorityError("original execution authority")
        _Verifier(agent, raises=error)
        with pytest.raises(ExecutionAuthorityError) as caught:
            await _admit(agent)
        assert caught.value is error
        assert agent._constitution_state_load_error is None
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# The audit anchor hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("outcome", ["passed", "invalid", "transition_lost"])
async def test_the_anchor_hook_fires_once_per_completed_audit(
    db_backend, native_tool_effect_agent, outcome,
):
    storage = await _storage(db_backend, "admission-hook")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        observer = _anchor_observer(agent)
        if outcome == "passed":
            verifier = _Verifier(agent)
        elif outcome == "invalid":
            verifier = _Verifier(agent, result=(False, FINDING))
        else:
            verifier = _Verifier(agent, before=lambda: _concurrent_refusal(agent, storage))
        block, token, turn_id = await _admit(agent)
        assert verifier.calls == 1
        if outcome == "transition_lost":
            observer.on_audit_complete.assert_not_awaited()
            assert token is None and "SAFE MODE ACTIVE" in block
            return
        observer.on_audit_complete.assert_awaited_once()
        payload = observer.on_audit_complete.call_args.args[0]
        assert payload["is_valid"] is (outcome == "passed")
        if outcome == "passed":
            assert block is None and _admitted(token, agent, turn_id)
        else:
            assert FINDING in payload["message"]
            assert token is None and "SAFE MODE ACTIVE" in block
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_slow_hook_delays_the_queue_but_changes_no_outcome(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-slow-hook")
    tasks = []
    release_hook = asyncio.Event()
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        observer = _anchor_observer(agent)
        in_hook = asyncio.Event()

        async def slow_hook(result):
            in_hook.set()
            await release_hook.wait()

        observer.on_audit_complete.side_effect = slow_hook
        bodies = []

        async def body(user_input, *args, **kwargs):
            bodies.append(user_input)
            return user_input

        agent._process_input_traced_locked = body
        lifecycle = agent._turn_lifecycle

        @asynccontextmanager
        async def waits_past_the_deadline():
            if not in_hook.is_set():
                clock[0] = audited + DAY + EPSILON
            async with lifecycle() as turn:
                yield turn

        agent._turn_lifecycle = waits_past_the_deadline
        tasks.append(asyncio.create_task(agent.process_input("first")))
        await asyncio.wait_for(in_hook.wait(), 10)
        tasks.append(asyncio.create_task(agent.process_input("second")))
        for _ in range(50):
            await asyncio.sleep(0)
        # The auditing turn holds the state guard through the hook. A turn
        # behind it waits too: in its own pre-lock audit check, which takes
        # the same guard, exactly as it waits behind a periodic audit.
        assert not any(task.done() for task in tasks)
        assert bodies == []
        release_hook.set()
        assert await asyncio.wait_for(asyncio.gather(*tasks), 20) == ["first", "second"]
        assert bodies == ["first", "second"]
        observer.on_audit_complete.assert_awaited_once()
        assert observer.on_audit_complete.call_args.args[0]["is_valid"] is True
        assert agent._safe_mode is False
        assert (await _state(agent)).last_successful_audit_at == audited + DAY + EPSILON
    finally:
        release_hook.set()
        for task in tasks:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("failure", ["ordinary", "control"])
async def test_a_raising_hook(db_backend, native_tool_effect_agent, caplog, failure):
    storage = await _storage(db_backend, "admission-raising-hook")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        observer = _anchor_observer(agent)
        error = (
            RuntimeError("anchor store unavailable") if failure == "ordinary"
            else ExecutionAuthorityError("hook control")
        )
        observer.on_audit_complete.side_effect = error
        verifier = _Verifier(agent)
        if failure == "control":
            with pytest.raises(ExecutionAuthorityError) as caught:
                await _admit(agent)
            assert caught.value is error
            return
        with caplog.at_level("WARNING"):
            block, token, turn_id = await _admit(agent)
        assert "Audit anchor notification failed: anchor store unavailable" in caplog.text
        assert block is None and _admitted(token, agent, turn_id)
        assert verifier.calls == 1 and agent._safe_mode is False
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Concurrent refusals and restrictions held only in memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("bump", ["during_verifier", "during_hook", "during_second_read"])
async def test_a_concurrent_refusal_wins_over_the_admission_audit(
    db_backend, native_tool_effect_agent, monkeypatch, bump,
):
    storage = await _storage(db_backend, "admission-refusal-race")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        events_before = len(await _events(agent))
        generation = vars(agent).get("_constitution_refusal_generation", 0)

        async def concurrent_refusal():
            await _concurrent_refusal(agent, storage)

        native_governance = ConstitutionMixin._locked_turn_governance
        reads = []

        async def counted_governance(self, store):
            result = await native_governance(self, store)
            reads.append(result)
            if bump == "during_second_read" and len(reads) == 2:
                await concurrent_refusal()
            return result

        monkeypatch.setattr(ConstitutionMixin, "_locked_turn_governance", counted_governance)
        if bump == "during_verifier":
            verifier = _Verifier(agent, before=concurrent_refusal)
        else:
            verifier = _Verifier(agent)
        if bump == "during_hook":
            observer = _anchor_observer(agent)

            async def refusal_during_hook(_result):
                await concurrent_refusal()

            observer.on_audit_complete.side_effect = refusal_during_hook
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 1
        # A lost transition is returned at once: no second governance read
        # unless the refusal landed during it.
        assert len(reads) == (2 if bump == "during_second_read" else 1)
        assert vars(agent)["_constitution_refusal_generation"] == generation + 1
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.MEMORY_UNREADABLE.value
        assert agent._safe_mode_reason == "concurrent refusal"
        assert agent._constitution_state_load_error is None
        new_events = _event_types((await _events(agent))[events_before:])
        assert "safe_mode_entered" not in new_events
        if bump == "during_verifier":
            # Nothing was recorded for the lost audit.
            assert new_events == []
            assert (await _state(agent)).last_successful_audit_at == audited
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_an_invalid_finding_lost_to_a_concurrent_refusal_is_logged_critical(
    db_backend, native_tool_effect_agent, caplog,
):
    storage = await _storage(db_backend, "admission-lost-finding")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        verifier = _Verifier(
            agent, result=(False, FINDING), before=lambda: _concurrent_refusal(agent, storage),
        )
        with caplog.at_level("CRITICAL"):
            block, token, _turn_id = await _admit(agent)
        assert verifier.calls == 1
        assert "SAFE MODE ACTIVE" in block and token is None
        # The refusal owns the cause; the finding is not latched but is logged.
        assert agent._safe_mode_cause == SafeModeCause.MEMORY_UNREADABLE.value
        assert any(
            record.levelname == "CRITICAL" and FINDING in record.getMessage()
            for record in caplog.records
        ), caplog.text
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_an_invalid_result_whose_restriction_cannot_be_persisted(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-invalid-unowned")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        events_before = len(await _events(agent))
        _Verifier(agent, result=(False, FINDING))
        entries = []

        async def entry_without_an_owned_commit(reason, *, cause=SafeModeCause.INTEGRITY.value):
            # Storage reports the commit as not owned when the restriction is
            # entered, so it is latched in memory only.
            async with storage.transaction():
                assert storage.owns_open_transaction is True
                entered = await ConstitutionMixin.enter_safe_mode(agent, reason, cause=cause)
            entries.append(entered)
            return entered

        agent.enter_safe_mode = entry_without_an_owned_commit
        observer = _anchor_observer(agent)
        block, token, _turn_id = await _admit(agent)
        assert entries == [False]
        # The failed entry invalidated the transition, so the routine stops
        # before the hook.
        observer.on_audit_complete.assert_not_awaited()
        assert "SAFE MODE ACTIVE" in block and token is None
        new_events = _event_types((await _events(agent))[events_before:])
        assert "safe_mode_entered" not in new_events
        assert (await _state(agent)).safe_mode is False
        assert agent._constitution_state_persistence_pending is True
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.INTEGRITY.value
        assert agent._constitution_state_load_error is None
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("step", ["marker", "record"])
async def test_a_refused_step_with_nothing_latched_fails_closed(
    db_backend, native_tool_effect_agent, monkeypatch, step,
):
    storage = await _storage(db_backend, "admission-unlatched")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        now = audited + DAY + EPSILON
        clock[0] = now
        if step == "marker":
            assert await agent._persist_constitution_runtime_state(
                last_successful_audit_at=now + timedelta(hours=3),
            )
            monkeypatch.setattr(
                ConstitutionMixin, "_begin_explicit_constitution_audit",
                AsyncMock(return_value=False),
            )
        else:
            monkeypatch.setattr(
                ConstitutionMixin, "_record_successful_constitution_audit_locked",
                AsyncMock(return_value=False),
            )
        verifier = _Verifier(agent)
        block, token, _turn_id = await _admit(agent)
        assert verifier.calls == (0 if step == "marker" else 1)
        assert "SAFE MODE ACTIVE" in block and token is None
        # The existing except branch latched the restriction.
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.STATE_UNAVAILABLE.value
        assert agent._constitution_state_load_error == "RuntimeError"
    finally:
        await storage.close()


_REFUSED_OUTCOMES = {
    _DueAuditOutcome.MARKER_FAILED: "Durable audit marker was not written at turn admission",
    _DueAuditOutcome.FAILED: "Integrity audit failed at turn admission",
    _DueAuditOutcome.NOT_RECORDED: "Integrity audit success was not recorded at turn admission",
    _DueAuditOutcome.TRANSITION_LOST: "Turn admission audit lost its transition to a concurrent refusal",
}


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("outcome", list(_REFUSED_OUTCOMES), ids=lambda outcome: outcome.value)
async def test_every_refused_outcome_fails_closed_at_its_own_site(
    db_backend, native_tool_effect_agent, monkeypatch, outcome,
):
    """Each audit outcome other than RECORDED refuses at its own site.

    With nothing latched, the site raises its own error into the existing
    ``except`` branch (the label #4455 will name), and admission never
    reads governance a second time.
    """
    storage = await _storage(db_backend, "admission-refused-outcome")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        monkeypatch.setattr(
            ConstitutionMixin, "_run_due_constitution_audit_locked", AsyncMock(return_value=outcome),
        )
        native_governance = ConstitutionMixin._locked_turn_governance
        reads = []

        async def counted_governance(self, store):
            reads.append(await native_governance(self, store))
            return reads[-1]

        monkeypatch.setattr(ConstitutionMixin, "_locked_turn_governance", counted_governance)
        unavailable = []

        def recorded_unavailable(exc, **kwargs):
            unavailable.append(exc)
            return ConstitutionMixin._mark_constitution_state_unavailable(agent, exc, **kwargs)

        agent._mark_constitution_state_unavailable = recorded_unavailable
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert len(reads) == 1
        [error] = unavailable
        assert type(error) is RuntimeError and str(error) == _REFUSED_OUTCOMES[outcome]
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_memory_only_restriction_is_returned_without_auditing(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-memory-latch")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        agent._interaction_count = 5
        assert await agent._persist_constitution_runtime_state()
        before = await _state(agent)
        clock[0] = audited + DAY + EPSILON
        async with storage.transaction():
            assert await agent.enter_safe_mode("memory-only latch") is False
        assert agent._safe_mode is True
        verifier = _Verifier(agent)
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 0
        after = await _state(agent)
        assert after.safe_mode is False
        assert after.last_successful_audit_at == before.last_successful_audit_at
        assert after.interaction_count == before.interaction_count == 5
        assert agent._constitution_state_load_error is None
    finally:
        await storage.close()


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_pending_startup_audit_is_returned_without_auditing(
    db_backend, native_tool_effect_agent,
):
    storage = await _storage(db_backend, "admission-audit-pending")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        clock[0] = audited + DAY + EPSILON
        events_before = len(await _events(agent))
        agent._constitution_audit_pending = True
        verifier = _Verifier(agent)
        block, token, _turn_id = await _admit(agent)
        assert "required startup integrity audit" in block and token is None
        assert verifier.calls == 0
        assert agent._safe_mode is False
        assert agent._constitution_state_load_error is None
        assert (await _state(agent)).safe_mode is False
        assert "safe_mode_entered" not in _event_types((await _events(agent))[events_before:])
    finally:
        await storage.close()


# ---------------------------------------------------------------------------
# Unchanged: the other fail-closed admission checks never run the verifier
# ---------------------------------------------------------------------------

_FAIL_CLOSED = [
    ("read_failure", True),
    ("missing_store", True),
    ("missing_row", True),
    ("changed_revision", True),
    ("changed_generation", False),
    ("changed_generation", True),
    ("bootstrap_pending", True),
    ("null_audit_time", True),
    ("invalid_receipt", False),
    ("invalid_receipt", True),
]


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize(("case", "due"), _FAIL_CLOSED)
async def test_other_admission_failures_still_fail_closed_without_auditing(
    db_backend, native_tool_effect_agent, monkeypatch, case, due,
):
    from kestrel_sovereign.constitution.genesis_audit import pending_genesis_audit

    storage = await _storage(db_backend, "admission-fail-closed")
    try:
        agent, audited, clock = await _setup(storage, native_tool_effect_agent)
        if due:
            clock[0] = audited + DAY + EPSILON
        store = agent._constitution_state_store
        if case == "read_failure":
            async def unreadable(_agent_id):
                raise OSError("runtime state read failed")

            monkeypatch.setattr(store, "load", unreadable)
        elif case == "missing_store":
            agent._constitution_state_store = None
        elif case == "missing_row":
            await storage.db.execute_commit(
                "DELETE FROM constitution_runtime_state WHERE agent_id = ?", (agent.agent_id,),
            )
        elif case == "changed_revision":
            replica = await _agent(storage, is_new_identity=False)
            replica._interaction_count += 1
            assert await replica._persist_constitution_runtime_state()
        elif case == "changed_generation":
            agent._constitution_state_generation = "another-runtime-lifetime"
        elif case == "bootstrap_pending":
            current = await store.load(agent.agent_id)
            native_load = store.load

            async def bootstrap_pending(agent_id):
                from dataclasses import replace

                return replace(await native_load(agent_id), bootstrap_pending=True)

            assert current.bootstrap_pending is False
            monkeypatch.setattr(store, "load", bootstrap_pending)
        elif case == "null_audit_time":
            assert await agent._persist_constitution_runtime_state(
                last_successful_audit_at=agent._constitution_epoch(),
            )
            assert (await store.load(agent.agent_id)).last_successful_audit_at is None
        else:
            native_ready = agent._ensure_genesis_audit_ready

            async def ready_then_receipt_changes():
                # The receipt changes after the unlocked readiness check, as
                # one committed while the turn waits for CONVERSATION would.
                ready = await native_ready()
                node = await storage.get_node(agent.agent_id)
                node.properties["genesis_audit"] = pending_genesis_audit(
                    node.properties["constitution_hash"],
                    provenance="test:admission-invalid-receipt",
                )
                await storage.add_node(node)
                return ready

            agent._ensure_genesis_audit_ready = ready_then_receipt_changes
        verifier = _Verifier(agent)
        observer = _anchor_observer(agent)
        block, token, _turn_id = await _admit(agent)
        assert "SAFE MODE ACTIVE" in block and token is None
        assert verifier.calls == 0
        observer.on_audit_complete.assert_not_awaited()
        assert agent._safe_mode is True
        assert agent._safe_mode_cause == SafeModeCause.STATE_UNAVAILABLE.value
        assert agent._constitution_state_load_error is not None
    finally:
        await storage.close()
