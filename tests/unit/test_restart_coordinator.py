"""Tests for the durable restart coordinator (#1512).

Covers the store layer (table init, request lifecycle, status
transitions, race-protection on cancel) and the feature surface
(request/list/cancel @tools, the executor cron task's safety gate,
and the post-restart sweep that wakes the requesting agent).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from kestrel_sdk.hooks.base import HookEvent, HookInput, HookOutput
from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.agent.orchestrator_engine import OrchestratorEngineMixin
from kestrel_sovereign.agent.turn_lifecycle import TurnLifecycleMixin
from kestrel_sovereign.auth import (
    CallerContext,
    caller_context_binding_scope,
    caller_context_scope,
    capture_caller_context_binding,
)
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCustody,
    ProcessRuntimeExecutionFence,
)
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.restart_coordinator import (
    RestartCoordinatorFeature,
)
from kestrel_sovereign.features.restart_coordinator.authority import (
    issue_restart_delegation_revocation,
    verify_restart_authority,
)
from kestrel_sovereign.features.restart_coordinator.event_store import (
    list_events_for_request,
)
from kestrel_sovereign.features.restart_coordinator.feature import (
    _MAX_NAMED_BUSY_KINDS,
    IDLE_SETTLE_POLL_SECONDS,
    IDLE_SETTLE_SECONDS,
    MAX_IDLE_ONLY_DEFERRAL_SECONDS,
    RESTART_LIST_DEFAULT_LIMIT,
    RESTART_LIST_MAX_LIMIT,
    _describe_background_tasks,
    _is_infra_background_task,
)
from kestrel_sovereign.features.restart_coordinator.store import (
    SUMMARY_TEXT_CHARS,
    claim_request_for_execution,
    clear_deferral_started,
    ensure_restart_requests_table,
    get_request,
    insert_request,
    list_requests,
    mark_deferral_started,
    record_constitution_checks,
    record_update_log,
    resolve_restart_delegation,
    update_status,
    verify_restart_authority_at_use,
)
from kestrel_sovereign.features.restart_coordinator.update_profiles import (
    get_update_profile,
    is_valid_target_ref,
)
from kestrel_sovereign.features.scheduler.runner import (
    SchedulerRunner,
    scheduler_occurrence_awaiting_slot,
)
from kestrel_sovereign.security.sovereign_key import _EPHEMERAL_KEY_FINGERPRINT_ENV
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.db import SQLiteBackend
from kestrel_sovereign.storage.session_id_column import is_stampable_session_id
from tests.shared.environment_guard import unset_environment
from tests.utils.virtual_clock import await_within_hang_guard, pinned_loop_clock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _CapturingDispatcher:
    def __init__(self):
        self.signals = []

    def enqueue_signal(self, signal):
        self.signals.append(signal)
        return None


class _StubRegistry:
    def __init__(self):
        self.registered = []
        self.by_name = {}

    def register(self, reg):
        if reg.name in self.by_name:
            raise RuntimeError(f"duplicate source {reg.name!r}")
        self.registered.append(reg)
        self.by_name[reg.name] = reg

    def register_with_policy(self, reg, policy=None):
        """Model the real ``SourceRegistry.register_with_policy`` (#2522).

        The feature now registers under an explicit
        :class:`RegistrationPolicy`, so the stub must return the same
        structured :class:`RegistrationOutcome` envelope. Contract equivalence
        is decided by the *real* ``SourceRegistry.contract_signature``, so an
        identical re-registration on a second ``initialize()`` is a no-op
        ``ALREADY_EQUIVALENT`` rather than a duplicate.
        """
        from kestrel_sovereign.signals import (
            RegistrationOutcome,
            RegistrationState,
            SourceRegistry,
        )

        existing = self.by_name.get(reg.name)
        if existing is None:
            self.registered.append(reg)
            self.by_name[reg.name] = reg
            return RegistrationOutcome(reg.name, RegistrationState.REGISTERED)
        if SourceRegistry.contract_equivalent(existing, reg):
            return RegistrationOutcome(
                reg.name, RegistrationState.ALREADY_EQUIVALENT
            )
        return RegistrationOutcome(
            reg.name, RegistrationState.MISMATCH, "stub contract mismatch"
        )

    def get(self, name):
        return self.by_name.get(name)


_test_databases: list[tuple[AsyncDatabase, object]] = []
_real_dispatch_lifecycles: list[tuple[object, object]] = []


def _sqlite_worker_is_alive(connection: object) -> bool:
    """Support both aiosqlite worker-thread ownership models.

    aiosqlite 0.22 stores its worker on ``Connection._thread``; older releases
    subclassed ``Thread`` directly.  The lifecycle contract is identical.
    """
    worker = getattr(connection, "_thread", connection)
    return bool(worker.is_alive())


def _track_test_database(db: AsyncDatabase) -> AsyncDatabase:
    """Register a test-owned database for closure before its test loop ends."""
    connection = db._backend._connection
    assert connection is not None
    _test_databases.append((db, connection))
    return db


@pytest_asyncio.fixture(autouse=True)
async def _close_test_owned_resources(monkeypatch):
    """Model production ownership: stop wakes before closing their database.

    ``SignalDispatcher`` owns the dispatch task through the agent and the
    restart feature owns its acknowledgement task.  Closing SQLite first lets
    either task submit work to an event loop that pytest has already torn down,
    which is the same lifecycle inversion that made these tests flaky under
    xdist.
    """
    _test_databases.clear()
    _real_dispatch_lifecycles.clear()
    monkeypatch.setenv("KESTREL_API_KEY", "restart-authority-test-key")
    with caller_context_scope(
        CallerContext.sovereign(
            identity="test-sovereign",
            credential="restart-authority-test-key",
        )
    ):
        try:
            yield
        finally:
            for feature, agent in reversed(_real_dispatch_lifecycles):
                await feature.shutdown()
                await agent.shutdown()

            for database, connection in reversed(_test_databases):
                await database.close()
                assert not _sqlite_worker_is_alive(connection), (
                    "test-owned aiosqlite worker survived database shutdown"
                )

            _test_databases.clear()
            _real_dispatch_lifecycles.clear()


async def _backend(tmp_path):
    """Wrap SQLiteBackend in AsyncDatabase to match the production
    surface ``resolve_feature_database`` returns. ``AsyncDatabase``
    exposes ``fetchall`` (no underscore) while the bare backend uses
    ``fetch_all`` — store code must work against the wrapper.
    """
    raw = SQLiteBackend(str(tmp_path / "restart.db"))
    await raw.connect()
    db = _track_test_database(AsyncDatabase(raw))
    await ensure_restart_requests_table(db)
    return db


def _make_agent(backend, did="did:test:agent", name="Test Agent",
                dispatcher=None, registry=None):
    raw_storage = SimpleNamespace(db=backend)
    return SimpleNamespace(
        did=did,
        name=name,
        agent_id=did,
        _raw_storage=raw_storage,
        storage=None,
        dispatcher=dispatcher,
        signal_registry=registry,
        # An idle agent — empty active-request set and no background
        # tasks. Tests that need to model "busy" override these.
        _active_request_ids=set(),
        _background_tasks=set(),
        features={"RestartCoordinatorFeature": True},
    )


class _TurnAgent(TurnLifecycleMixin):
    """Restart feature carrier with the production turn-session contract."""

    def __init__(self, backend):
        self.__dict__.update(vars(_make_agent(backend)))


class _AllowingHooksManager:
    """Minimal governed-dispatch hook surface for the inline-path regression."""

    def __init__(self):
        self.pre_calls: list[HookInput] = []

    async def execute_hooks(
        self, event: HookEvent, hook_input: HookInput,
    ) -> HookOutput:
        self.pre_calls.append(hook_input)
        return HookOutput.allow()

    async def execute_hooks_parallel(
        self, event: HookEvent, hook_input: HookInput,
    ) -> None:
        return None


async def _InlineRestartAgent(backend, *, native_tool_effect_agent):
    """A native component host owning storage on the test primary backend."""
    agent = await native_tool_effect_agent(did="did:test:agent", connected_backend=backend.backend)
    agent._agent_name = "Test Agent"
    agent.hooks_manager = _AllowingHooksManager()
    return agent


from tests.utils.codex_inline import OwnedCallbackReader
from tests.utils.native_tool_effects import drive_native


class _FrozenReaderHarness(OwnedCallbackReader):
    """One actual owned callback reader, with a pre-executor turn probe."""

    def __init__(self, agent):
        super().__init__()
        self._agent = agent
        self.handler_turn_ids = []

    async def _execute(self, executor, name, args):
        self.handler_turn_ids.append(self._agent._get_current_turn_id())
        return await executor(name, args)


class _NestedRestartLLMService:
    """Drive a feature's own inline executor on a second frozen reader."""

    def __init__(self, reader):
        self._reader = reader
        self.effective_args = None
        self.result = None
        self.session_id = None

    async def generate(self, **kwargs):
        from kestrel_sdk.llm.adapter import LLMResponse

        self.session_id = kwargs.get("session_id")
        self.effective_args, self.result = await self._reader.dispatch(
            kwargs["tool_executor"],
            "request_restart",
            {"reason": "nested inline tool filed"},
        )
        return LLMResponse(content="Complete.", tool_calls=None)


class _EnqueueCognitionFeature(Feature):
    """Test tool that crosses the real inline-tool → signal-task boundary."""

    def __init__(self, agent, signal):
        super().__init__(agent)
        self.signal = signal
        self.dispatch_handle = None

    @property
    def tool_description(self) -> str:
        return "Enqueue a cognition signal"

    async def initialize(self) -> None:
        return None

    @tool(
        "enqueue_test_cognition",
        "Enqueue the configured cognition signal",
        category=ToolCategory.SYSTEM,
    )
    async def enqueue_test_cognition(self):
        self.dispatch_handle = await self.agent.dispatcher.enqueue_signal(
            self.signal
        )
        return {"queued": True}


async def _make_feature(tmp_path, **kwargs):
    backend = await _backend(tmp_path)
    agent = _make_agent(backend, **kwargs)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    return feat, backend


# ---------------------------------------------------------------------------
# Fleet idleness (#F235): a whole-host restart must defer while ANY co-hosted
# agent is busy, not just the requester.
# ---------------------------------------------------------------------------


def _idle_sibling(did: str, busy: bool = False):
    return SimpleNamespace(
        did=did,
        name=did,
        dispatcher=SimpleNamespace(),
        _active_request_ids={"r-active"} if busy else set(),
        _background_tasks=set(),
    )


@pytest.mark.asyncio
async def test_fleet_idle_defers_when_a_sibling_is_busy(tmp_path):
    """The requester is idle, but a co-hosted sibling is mid-turn. A whole-host
    restart would kill the sibling's turn, so idle_agents_only must defer."""
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent  # idle (empty active-request set)
    busy_sibling = _idle_sibling("did:test:sibling", busy=True)
    requester._cohosted_agents_provider = lambda: [requester, busy_sibling]

    state = feat._fleet_idle(ignore_request_id="")
    assert state["idle"] is False
    assert "did:test:sibling" in state["reason"]
    assert state["blocker"]["count"] is None
    assert state["blocker"]["oldest_age_seconds"] is None
    assert "1 active request" not in state["reason"]


@pytest.mark.asyncio
async def test_fleet_idle_true_when_all_agents_idle(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent
    idle_sibling = _idle_sibling("did:test:sibling", busy=False)
    requester._cohosted_agents_provider = lambda: [requester, idle_sibling]

    assert feat._fleet_idle(ignore_request_id="")["idle"] is True


@pytest.mark.asyncio
async def test_fleet_idle_falls_back_to_self_without_provider(tmp_path):
    """Single-agent host (no provider, no manager): behaviour-preserving — the
    requester-only check is used."""
    feat, _ = await _make_feature(tmp_path)
    assert not hasattr(feat.agent, "_cohosted_agents_provider")
    assert not hasattr(feat.agent, "_agent_manager")
    # Requester idle → idle; requester busy → not idle (self check).
    assert feat._fleet_idle(ignore_request_id="")["idle"] is True
    feat.agent._active_request_ids = {"r-active"}
    assert feat._fleet_idle(ignore_request_id="")["idle"] is False


@pytest.mark.asyncio
async def test_fleet_idle_resolves_via_manager_backref_when_no_provider(tmp_path):
    """SpawnFeature registers the parent in a lightweight AgentManager outside
    _load_one, so the parent lacks _cohosted_agents_provider but carries an
    _agent_manager backref. The fleet gate must still see a busy spawned child
    (codex round 2)."""
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent  # idle, no provider
    busy_child = _idle_sibling("did:test:child", busy=True)
    requester._agent_manager = SimpleNamespace(
        list_agents=lambda: {"parent": requester, "child": busy_child}
    )
    assert not hasattr(requester, "_cohosted_agents_provider")

    state = feat._fleet_idle(ignore_request_id="")
    assert state["idle"] is False
    assert "did:test:child" in state["reason"]


@pytest.mark.asyncio
async def test_fleet_idle_excludes_only_requesters_own_marker(tmp_path):
    """The requester's own turn (the one that filed the restart) is excluded on
    the REQUESTING agent — but the same id on a sibling still defers."""
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent
    requester._active_request_ids = {"req-turn"}
    sibling = _idle_sibling("did:test:sibling", busy=False)
    sibling._active_request_ids = {"req-turn"}  # same id, different agent
    requester._cohosted_agents_provider = lambda: [requester, sibling]

    state = feat._fleet_idle(ignore_request_id="req-turn")
    # Requester's own marker excluded, but the sibling's identical id still
    # counts (it is NOT the requester's turn).
    assert state["idle"] is False
    assert "did:test:sibling" in state["reason"]


@pytest.mark.asyncio
async def test_fleet_blocker_names_sibling_task_kind_and_age_not_its_tail(tmp_path):
    """#3347: a sibling's blocking tasks are named by KIND with their age.

    "busy (background task(s) in flight)" alone let one agent's permanent
    task hold every host restart off for two months with nobody able to see
    what it was. The per-instance tail — where a name carries a peer
    counterparty, a signal id or a DID — is still withheld from a different
    tenant's event stream.
    """
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent
    sibling = _idle_sibling("did:test:sibling", busy=False)
    blocked = asyncio.Event()

    async def private_counterparty_sync():
        await blocked.wait()

    task = asyncio.create_task(
        private_counterparty_sync(),
        name="a2a_question_answered_retry:PrivateCounterparty:task-secret",
    )
    task._kestrel_started_at = time.monotonic() - 2 * 3600
    sibling._background_tasks = {task}
    requester._cohosted_agents_provider = lambda: [requester, sibling]
    try:
        state = feat._fleet_idle(ignore_request_id="")
        assert state["idle"] is False
        assert state["blocker"]["scope"] == "cohosted_agent"
        assert state["blocker"]["count"] == 1
        assert state["blocker"]["summary"] == "a2a_question_answered_retry (2h)"
        assert state["blocker"]["oldest_age_seconds"] >= 2 * 3600
        assert state["reason"] == (
            "co-hosted agent did:test:sibling busy (1 background task(s) in "
            "flight: a2a_question_answered_retry (2h))"
        )
        assert "PrivateCounterparty" not in state["reason"]
        assert "task-secret" not in state["reason"]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_fleet_blocker_labels_a_sibling_by_display_name_and_did(tmp_path):
    """A real ``KestrelAgent`` has no ``name`` attribute — its display name is
    ``agent_name`` — so the live reason rendered a bare DID (#3347)."""
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent
    sibling = SimpleNamespace(
        did="did:test:meridian",
        agent_name="Meridian",
        dispatcher=SimpleNamespace(),
        _active_request_ids={"r-active"},
        _background_tasks=set(),
    )
    requester._cohosted_agents_provider = lambda: [requester, sibling]

    state = feat._fleet_idle(ignore_request_id="")

    assert state["reason"].startswith(
        "co-hosted agent Meridian (did:test:meridian) busy ("
    )


@pytest.mark.asyncio
async def test_fleet_blocker_does_not_disclose_sibling_dispatcher_load(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    requester = feat.agent
    sibling = _idle_sibling("did:test:sibling", busy=False)
    sibling.dispatcher = SimpleNamespace(in_flight_signals=7)
    requester._cohosted_agents_provider = lambda: [requester, sibling]

    state = feat._fleet_idle(ignore_request_id="")

    assert state["idle"] is False
    assert state["blocker"]["kind"] == "dispatcher"
    assert state["blocker"]["surface"] is None
    assert state["blocker"]["count"] is None
    assert "in_flight_signals" not in state["reason"]
    assert "7" not in state["reason"]


# ---------------------------------------------------------------------------
# #3928 — a young scheduler occurrence is waited out once before deferring
# ---------------------------------------------------------------------------


def _occurrence(work, *, name="scheduler-occurrence:x", age_seconds=0.0):
    """A running background task named and stamped like an admitted occurrence."""
    task = asyncio.create_task(work, name=name)
    if age_seconds is not None:
        task._kestrel_started_at = time.monotonic() - age_seconds
    return task


async def _cancel_all(*tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _hold_blockers(feat, topology, *tasks):
    """Put ``tasks`` on the agent ``topology`` names, as the live host does."""
    requester = feat.agent
    if topology == "single_agent":
        requester._background_tasks = set(tasks)
        return
    sibling = _idle_sibling("did:test:sibling")
    if topology == "requester_in_fleet":
        requester._background_tasks = set(tasks)
    else:
        sibling._background_tasks = set(tasks)
    requester._cohosted_agents_provider = lambda: [requester, sibling]


@contextlib.contextmanager
def _settle_on_virtual_time(monkeypatch, *, on_sleep=None):
    """Run the coordinator's settle polls on a pinned loop clock.

    Every ``asyncio.sleep`` the feature module awaits advances the pinned
    clock by its delay instead of waiting, so a full settle finishes at once
    and its length reads off the clock. Nothing else is patched: a task the
    test starts still sleeps on the loop clock, so one sleeping 30 s is still
    running after a 10 s settle.
    """
    from kestrel_sovereign.features.restart_coordinator import (
        feature as feature_module,
    )

    real_sleep = asyncio.sleep
    sleeps: list[float] = []
    with pinned_loop_clock() as clock:

        async def virtual_sleep(delay, result=None):
            sleeps.append(delay)
            clock.advance(delay)
            if on_sleep is not None:
                on_sleep()
            await real_sleep(0)
            return result

        monkeypatch.setattr(
            feature_module,
            "asyncio",
            SimpleNamespace(**{**vars(asyncio), "sleep": virtual_sleep}),
        )
        try:
            yield clock, sleeps
        finally:
            monkeypatch.setattr(feature_module, "asyncio", asyncio)


def test_idle_settle_is_ten_seconds_polled_every_half_second():
    assert IDLE_SETTLE_SECONDS == 10
    assert IDLE_SETTLE_POLL_SECONDS == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "topology", ["single_agent", "requester_in_fleet", "cohosted_sibling"],
)
async def test_young_occurrence_that_finishes_restarts_in_the_same_tick(
    tmp_path, topology,
):
    """#3928: the requester's every-minute ``wait_reconcile`` occurrence was
    admitted in the coordinator's scheduler tick and in flight at 0 s on every
    check, so every ``idle_agents_only`` restart waited out the 30-minute
    escalation. One that finishes inside the settle wait no longer defers it.
    """
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="deploy")
    request_id = created.data["request"]["id"]
    blocker = _occurrence(asyncio.sleep(0.3))
    _hold_blockers(feat, topology, blocker)
    try:
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn:
            result = await await_within_hang_guard(
                feat.restart_coordinator(), step="coordinator tick",
            )
        assert blocker.done() and not blocker.cancelled()
    finally:
        await _cancel_all(blocker)

    spawn.assert_called_once()
    assert result.data["executed"] == [{"request_id": request_id}]
    assert result.data["deferred"] == []
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.first_blocked_at == ""
    events = await list_events_for_request(backend, request_id)
    assert not [
        event for event in events
        if event.to_public_dict()["payload"].get("deferral_reason")
    ]
    assert events[-1].state == "executing"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("topology", "expected_reason"),
    [
        (
            "single_agent",
            r"host busy \(1 background task\(s\) in flight: "
            r"scheduler-occurrence:x \(\d+s\)\)",
        ),
        (
            "requester_in_fleet",
            r"host busy \(co-hosted agent Test Agent \(did:test:agent\) busy "
            r"\(1 background task\(s\) in flight: scheduler-occurrence:x "
            r"\(\d+s\)\)\)",
        ),
        (
            "cohosted_sibling",
            r"host busy \(co-hosted agent did:test:sibling busy \(1 background "
            r"task\(s\) in flight: scheduler-occurrence \(\d+s\)\)\)",
        ),
    ],
)
async def test_occurrence_still_running_after_the_settle_defers_as_before(
    tmp_path, monkeypatch, topology, expected_reason,
):
    """An occurrence is never exempt: one running 30 s defers the restart with
    the reason a deferral gave before #3928, after one bounded wait."""
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="deploy")
    request_id = created.data["request"]["id"]
    with _settle_on_virtual_time(monkeypatch) as (clock, sleeps):
        blocker = _occurrence(asyncio.sleep(30))
        _hold_blockers(feat, topology, blocker)
        started = clock.time()
        try:
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                result = await await_within_hang_guard(
                    feat.restart_coordinator(), step="coordinator tick",
                )
            elapsed = clock.time() - started
            assert not blocker.done()
        finally:
            await _cancel_all(blocker)

    spawn.assert_not_called()
    assert elapsed == pytest.approx(IDLE_SETTLE_SECONDS)
    assert sleeps and max(sleeps) <= IDLE_SETTLE_POLL_SECONDS
    [deferred] = result.data["deferred"]
    assert re.fullmatch(expected_reason, deferred["reason"]), deferred["reason"]
    assert deferred["blocker"]["kind"] == "background_tasks"
    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert row.first_blocked_at
    events = await list_events_for_request(backend, request_id)
    assert events[-1].state == "pending"
    assert (
        events[-1].to_public_dict()["payload"]["deferral_reason"]
        == deferred["reason"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blockers",
    [
        pytest.param([("signal_dispatch:talon:sig_1", 0.0)], id="signal-dispatch"),
        pytest.param(
            [("scheduler-occurrence:x", 0.0), ("signal_dispatch:talon:sig_1", 0.0)],
            id="occurrence-and-signal-dispatch",
        ),
        pytest.param(
            [("scheduler-occurrence:x", IDLE_SETTLE_SECONDS + 1)],
            id="occurrence-older-than-the-settle",
        ),
        pytest.param([("scheduler-occurrence:x", None)], id="unstamped-occurrence"),
    ],
)
async def test_any_other_blocker_defers_without_a_settle_wait(
    tmp_path, monkeypatch, blockers,
):
    feat, _ = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="deploy")
    request_id = created.data["request"]["id"]
    with _settle_on_virtual_time(monkeypatch) as (_clock, sleeps):
        tasks = [
            _occurrence(asyncio.Event().wait(), name=name, age_seconds=age)
            for name, age in blockers
        ]
        _hold_blockers(feat, "requester_in_fleet", *tasks)
        try:
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                result = await await_within_hang_guard(
                    feat.restart_coordinator(), step="coordinator tick",
                )
        finally:
            await _cancel_all(*tasks)

    assert sleeps == []
    spawn.assert_not_called()
    [deferred] = result.data["deferred"]
    assert deferred["request_id"] == request_id
    assert deferred["reason"].startswith("host busy (")


@pytest.mark.asyncio
async def test_a_busy_sibling_means_no_settle_wait_for_the_requesters_occurrence(
    tmp_path, monkeypatch,
):
    """Every blocker on every agent must be a young occurrence, not just the
    first busy agent's: a sibling mid-turn defers the restart at once."""
    feat, _ = await _make_feature(tmp_path)
    await feat.request_restart(reason="deploy")
    requester = feat.agent
    with _settle_on_virtual_time(monkeypatch) as (_clock, sleeps):
        blocker = _occurrence(asyncio.Event().wait())
        requester._background_tasks = {blocker}
        sibling = _idle_sibling("did:test:sibling", busy=True)
        requester._cohosted_agents_provider = lambda: [requester, sibling]
        try:
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                result = await await_within_hang_guard(
                    feat.restart_coordinator(), step="coordinator tick",
                )
        finally:
            await _cancel_all(blocker)

    assert sleeps == []
    spawn.assert_not_called()
    assert len(result.data["deferred"]) == 1


@pytest.mark.asyncio
async def test_settle_wait_is_bounded_once_per_tick(tmp_path, monkeypatch):
    """An occurrence that never finishes costs a tick at most
    ``IDLE_SETTLE_SECONDS``, however many requests the tick evaluates."""
    feat, _ = await _make_feature(tmp_path)
    first = await feat.request_restart(reason="first")
    second = await feat.request_restart(reason="second")
    with _settle_on_virtual_time(monkeypatch) as (clock, sleeps):
        blocker = _occurrence(asyncio.Event().wait())
        _hold_blockers(feat, "requester_in_fleet", blocker)
        started = clock.time()
        try:
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                result = await await_within_hang_guard(
                    feat.restart_coordinator(), step="coordinator tick",
                )
            finished = clock.time()
            assert not blocker.done()
        finally:
            await _cancel_all(blocker)

    spawn.assert_not_called()
    # Compare absolute loop times, as the settle compares its deadline.
    # ``finished - started`` rounds at the loop clock's magnitude and can
    # read 9.999999999999886 after a full 10 s settle.
    assert (
        started + IDLE_SETTLE_SECONDS
        <= finished
        <= started + IDLE_SETTLE_SECONDS + IDLE_SETTLE_POLL_SECONDS
    )
    assert max(sleeps) <= IDLE_SETTLE_POLL_SECONDS
    assert {entry["request_id"] for entry in result.data["deferred"]} == {
        first.data["request"]["id"], second.data["request"]["id"],
    }


@pytest.mark.asyncio
async def test_occurrence_queued_for_a_scheduler_slot_is_not_waited_on(
    tmp_path, monkeypatch,
):
    """The coordinator's own occurrence holds a scheduler slot while it waits.
    An occurrence still queued for one may need exactly that slot, so the
    check defers at once; once it holds a slot it is waited on."""
    feat, _ = await _make_feature(tmp_path)
    await feat.request_restart(reason="deploy")
    runner = SchedulerRunner.__new__(SchedulerRunner)
    runner._occurrence_task_factory = asyncio.create_task
    runner._occurrences = {}
    runner._tick_started_at = None
    runner._refresh_unclaimed_admission_snapshot = MagicMock()
    runner._occurrence_finished = (
        lambda task_id, _done: runner._occurrences.pop(task_id, None)
    )
    release = asyncio.Event()

    async def occurrence(_task):
        await release.wait()

    runner._run_occurrence = occurrence
    runner._admit_occurrence(SimpleNamespace(id="queued", agent_id=feat.agent.did))
    queued = runner._occurrences["queued"].task
    queued._kestrel_started_at = time.monotonic()
    feat.agent._background_tasks = {queued}
    try:
        assert scheduler_occurrence_awaiting_slot(queued) is True
        with _settle_on_virtual_time(monkeypatch) as (_clock, sleeps):
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                result = await await_within_hang_guard(
                    feat.restart_coordinator(), step="queued tick",
                )
        assert sleeps == []
        spawn.assert_not_called()
        assert len(result.data["deferred"]) == 1

        runner._slot_acquired("queued")
        assert scheduler_occurrence_awaiting_slot(queued) is False
        with _settle_on_virtual_time(monkeypatch) as (_clock, sleeps):
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                await await_within_hang_guard(
                    feat.restart_coordinator(), step="running tick",
                )
        assert sum(sleeps) == pytest.approx(IDLE_SETTLE_SECONDS)
        spawn.assert_not_called()
    finally:
        release.set()
        await queued


@pytest.mark.asyncio
async def test_settle_wait_observes_execution_custody_on_waking(
    tmp_path, monkeypatch,
):
    """Authority revoked while the coordinator waits ends the wait at the next
    wake; the tick neither restarts nor records a deferral."""
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="deploy")
    request_id = created.data["request"]["id"]
    fence = ProcessRuntimeExecutionFence(agent_id=feat.agent.did)
    feat.agent._execution_custody = ExecutionCustody(fence)
    with _settle_on_virtual_time(monkeypatch, on_sleep=fence.retire) as (
        _clock, sleeps,
    ):
        blocker = _occurrence(asyncio.Event().wait())
        _hold_blockers(feat, "requester_in_fleet", blocker)
        try:
            with patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
                with pytest.raises(ExecutionAuthorityError):
                    await await_within_hang_guard(
                        feat.restart_coordinator(), step="coordinator tick",
                    )
        finally:
            await _cancel_all(blocker)

    assert sleeps == [IDLE_SETTLE_POLL_SECONDS]
    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert row.first_blocked_at == ""


# ---------------------------------------------------------------------------
# Store layer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_table_is_idempotent(tmp_path):
    backend = await _backend(tmp_path)
    # Second call must NOT error or wipe data.
    await ensure_restart_requests_table(backend)
    await insert_request(
        backend, requested_by_agent="a", reason="r",
    )
    await ensure_restart_requests_table(backend)
    rows = await list_requests(backend)
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_insert_then_list_then_get(tmp_path):
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:t:a", reason="config landed",
        urgency="high", policy="idle_agents_only",
    )
    rows = await list_requests(backend)
    assert len(rows) == 1
    assert rows[0].id == req.id
    assert rows[0].status == "pending"
    assert rows[0].urgency == "high"
    # get_request returns the same row.
    fetched = await get_request(backend, req.id)
    assert fetched is not None
    assert fetched.reason == "config landed"


@pytest.mark.asyncio
async def test_update_status_gated_on_expected_current(tmp_path):
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="a", reason="r",
    )
    # Transition gated on the wrong expected status must NOT update.
    ok = await update_status(
        backend, req.id, status="executing",
        expected_current_status="executing",  # wrong — row is pending
    )
    assert ok is False
    fetched = await get_request(backend, req.id)
    assert fetched.status == "pending"
    # Correct expected status: transition lands.
    ok = await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    assert ok is True


@pytest.mark.asyncio
async def test_update_status_gated_on_exact_authority_signature(tmp_path):
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="a", reason="signed transition",
    )

    stale = await update_status(
        backend,
        req.id,
        status="executing",
        expected_current_status="pending",
        expected_authority_signature="0" * 64,
    )
    assert stale is False
    assert (await get_request(backend, req.id)).status == "pending"

    current = await update_status(
        backend,
        req.id,
        status="executing",
        expected_current_status="pending",
        expected_authority_signature=req.authority_signature,
    )
    assert current is True


@pytest.mark.asyncio
async def test_list_requests_filters_by_status_and_agent(tmp_path):
    backend = await _backend(tmp_path)
    await insert_request(backend, requested_by_agent="a", reason="r1")
    await insert_request(backend, requested_by_agent="a", reason="r2")
    await insert_request(backend, requested_by_agent="b", reason="r3")
    # Filter by agent.
    a_rows = await list_requests(backend, agent_id="a")
    assert len(a_rows) == 2
    # Filter by status (all pending).
    pending = await list_requests(backend, status="pending")
    assert len(pending) == 3


# ---------------------------------------------------------------------------
# Feature surface — @tool methods
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_restart_creates_pending_row(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    result = await feat.request_restart(
        reason="kestrel.toml change landed",
    )
    assert result.status is ToolResultStatus.OK
    req = result.data["request"]
    assert req["status"] == "pending"
    assert req["requested_by_agent"] == "did:test:agent"
    assert req["first_blocked_at"] == ""
    assert req["escalation_acknowledged"] is True
    # Persisted to the table.
    rows = await list_requests(backend)
    assert any(r.id == req["id"] for r in rows)


@pytest.mark.asyncio
async def test_request_beyond_agent_bounds_requires_sovereign_caller(tmp_path):
    """#3339: with no sovereign caller only the agent-requestable bounds file.

    Before #3339 this asserted that a plain ``restart_only`` with no sovereign
    caller was refused; that is now the agent's own in-bounds request (see the
    agent-request tests below). What still needs a sovereign caller or a
    delegation is anything wider, here another repository.
    """
    feat, backend = await _make_feature(tmp_path)
    elsewhere = str(tmp_path / "some-other-checkout")
    wider = {
        "operation": "update_then_restart",
        "update_profile": "sovereign_local_uv_sync",
        "target_ref": "main",
        "repo_path": elsewhere,
    }

    with caller_context_scope(None):
        absent = await feat.request_restart(
            reason="agent decided autonomously", **wider,
        )
    with caller_context_scope(CallerContext.authenticated("oauth@example.test")):
        oauth = await feat.request_restart(
            reason="generic authenticated user", **wider,
        )

    for refused in (absent, oauth):
        assert refused.status is ToolResultStatus.ERROR
        assert refused.data["created"] is False
        assert refused.data["authority"] == "required"
        assert refused.data["exceeded_bound"] == "repo_path"
        assert "sovereign-key caller" in refused.error
        assert "delegation" in refused.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_request_restart_persists_exact_nonpublic_sovereign_evidence(tmp_path):
    feat, backend = await _make_feature(tmp_path)

    result = await feat.request_restart(reason="authorized host restart")
    row = await get_request(backend, result.data["request"]["id"])

    assert verify_restart_authority(row) == (
        True,
        "verified sovereign-key authority",
    )
    assert row.authority_evidence
    assert row.authority_signature
    assert "authority_signature" not in row.to_public_dict()


@pytest.mark.asyncio
async def test_request_restart_fails_without_stable_sovereign_key(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    monkeypatch.delenv("KESTREL_API_KEY", raising=False)

    result = await feat.request_restart(reason="cannot seal this")

    assert result.status is ToolResultStatus.ERROR
    assert "no stable sovereign key" in result.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_request_restart_rejects_server_generated_temporary_key(
    tmp_path, monkeypatch,
):
    """Local bootstrap access is not durable whole-host authority."""

    from kestrel_sovereign.server import get_api_key

    feat, backend = await _make_feature(tmp_path)
    unset_environment(monkeypatch, "KESTREL_API_KEY", _EPHEMERAL_KEY_FINGERPRINT_ENV)
    with patch("kestrel_sovereign.server.secrets.token_urlsafe") as generate:
        generate.return_value = "process-only-bootstrap-key"
        assert get_api_key() == "process-only-bootstrap-key"

    result = await feat.request_restart(reason="cannot survive restart")

    assert result.status is ToolResultStatus.ERROR
    assert "temporary sovereign key" in result.error
    assert "stable KESTREL_API_KEY" in result.error
    assert await list_requests(backend) == []


# ---------------------------------------------------------------------------
# Narrow sovereign-signed restart delegations (#3148)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sovereign_grants_did_bound_delegation_for_autonomous_restart(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path, did="did:test:delegate")

    granted = await feat.grant_restart_delegation(
        subject_agent_did="did:test:delegate",
        operation="restart_only",
        expires_in_seconds=600,
    )
    assert granted.status is ToolResultStatus.OK
    delegation = granted.data["delegation"]
    assert delegation["subject_agent_did"] == "did:test:delegate"
    assert delegation["operation"] == "restart_only"
    assert "authority_signature" not in delegation

    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="delegated unattended recovery",
            delegation_id=delegation["delegation_id"],
        )

    assert requested.status is ToolResultStatus.OK
    row = await get_request(backend, requested.data["request"]["id"])
    assert row.reason == "delegated unattended recovery"
    assert json.loads(row.authority_evidence)["request"]["reason"] == (
        "delegated unattended recovery"
    )
    assert await verify_restart_authority_at_use(backend, row) == (
        True,
        "restart request is within delegated bounds",
    )
    listed = await feat.list_restart_delegations()
    assert listed.data["delegations"][0]["active"] is True


@pytest.mark.asyncio
async def test_nonsovereign_cannot_grant_or_revoke_restart_delegation(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]

    with caller_context_scope(CallerContext.authenticated("auto-mode")):
        denied_grant = await feat.grant_restart_delegation(
            subject_agent_did=feat.agent.did,
        )
        denied_revoke = await feat.revoke_restart_delegation(delegation_id)

    assert denied_grant.status is ToolResultStatus.ERROR
    assert denied_revoke.status is ToolResultStatus.ERROR
    listed = await feat.list_restart_delegations()
    assert listed.data["delegations"][0]["active"] is True


@pytest.mark.asyncio
async def test_restart_delegation_cannot_cross_agent_boundary(tmp_path):
    owner, backend = await _make_feature(tmp_path, did="did:test:owner")
    peer = RestartCoordinatorFeature(_make_agent(backend, did="did:test:peer"))
    await peer.initialize()
    granted = await owner.grant_restart_delegation(
        subject_agent_did="did:test:owner",
    )

    with caller_context_scope(None):
        result = await peer.request_restart(
            reason="peer tries owner mandate",
            delegation_id=granted.data["delegation"]["delegation_id"],
        )

    assert result.status is ToolResultStatus.ERROR
    assert "subject" in result.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_grant_rejects_subject_outside_agent_local_authority_store(tmp_path):
    """Default SQLite grants must be usable from the database that stores them."""

    owner, backend = await _make_feature(tmp_path, did="did:test:owner")

    granted = await owner.grant_restart_delegation(
        subject_agent_did="did:test:other-agent",
    )

    assert granted.status is ToolResultStatus.ERROR
    assert "this agent" in granted.error
    assert await backend.fetchval(
        "SELECT COUNT(*) FROM restart_authority_delegations"
    ) == 0


@pytest.mark.asyncio
async def test_update_delegation_enforces_exact_operation_profile_repo_and_ref(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=repo,
        expires_in_seconds=600,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]

    with caller_context_scope(None):
        wrong_operation = await feat.request_restart(
            reason="widen to restart",
            delegation_id=delegation_id,
        )
        wrong_ref = await feat.request_restart(
            reason="widen ref",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="release",
            repo_path=repo,
            delegation_id=delegation_id,
        )
        exact = await feat.request_restart(
            reason="exact delegated update",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path=repo,
            delegation_id=delegation_id,
        )

    assert wrong_operation.status is ToolResultStatus.ERROR
    assert wrong_ref.status is ToolResultStatus.ERROR
    assert "delegated operation bounds" in wrong_operation.error
    assert "delegated operation bounds" in wrong_ref.error
    assert exact.status is ToolResultStatus.OK
    assert len(await list_requests(backend)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["grant", "request"])
async def test_update_repository_embedded_nul_returns_failed_tool_result(
    tmp_path,
    surface,
):
    """Malformed filesystem input is a validation error, not a tool crash."""

    feat, backend = await _make_feature(tmp_path)
    if surface == "grant":
        result = await feat.grant_restart_delegation(
            subject_agent_did=feat.agent.did,
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path="bad\0checkout",
        )
        stored = await backend.fetchval(
            "SELECT COUNT(*) FROM restart_authority_delegations"
        )
    else:
        result = await feat.request_restart(
            reason="reject malformed repository",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path="bad\0checkout",
        )
        stored = len(await list_requests(backend))

    assert result.status is ToolResultStatus.ERROR
    assert "repo_path" in result.error
    assert stored == 0


@pytest.mark.asyncio
async def test_delegated_update_rejects_repository_retarget_before_mutation(
    tmp_path,
):
    """A signed canonical path cannot be replaced by a symlink before use."""

    feat, backend = await _make_feature(tmp_path)
    authorized = tmp_path / "authorized"
    attacker = tmp_path / "attacker"
    authorized.mkdir()
    attacker.mkdir()
    _git_checkout(authorized)
    _git_checkout(attacker)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(authorized),
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="bound repository must remain bound",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path=str(authorized),
            delegation_id=delegation_id,
        )

    shutil.rmtree(authorized)
    authorized.symlink_to(attacker, target_is_directory=True)
    feat._run_update = AsyncMock(
        side_effect=AssertionError("retargeted repository reached update runner")
    )
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as restart:
        result = await feat.restart_coordinator()

    row = await get_request(backend, requested.data["request"]["id"])
    assert row.status == "rejected"
    assert "repo_path" in row.status_reason
    assert result.data["executed"] == []
    feat._run_update.assert_not_awaited()
    restart.assert_not_called()


@pytest.mark.asyncio
async def test_expired_or_forged_delegation_fails_closed_before_filing(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
        expires_in_seconds=1,
    )
    delegation = granted.data["delegation"]
    delegation_id = delegation["delegation_id"]
    after_expiry = datetime.fromisoformat(delegation["expires_at"]) + timedelta(
        seconds=1
    )

    with (
        caller_context_scope(None),
        patch(
            "kestrel_sovereign.features.restart_coordinator.store.database_clock",
            AsyncMock(return_value=after_expiry),
        ),
    ):
        expired = await feat.request_restart(
            reason="expired", delegation_id=delegation_id,
        )
    assert expired.status is ToolResultStatus.ERROR
    assert "expired" in expired.error

    await backend.execute(
        "UPDATE restart_authority_delegations SET authority_signature = ? "
        "WHERE delegation_id = ?",
        ("0" * 64, delegation_id),
    )
    with caller_context_scope(None):
        forged = await feat.request_restart(
            reason="forged", delegation_id=delegation_id,
        )
    assert forged.status is ToolResultStatus.ERROR
    assert "signature verification failed" in forged.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_revocation_is_durable_signed_and_blocks_new_requests(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]

    revoked = await feat.revoke_restart_delegation(delegation_id)
    assert revoked.status is ToolResultStatus.OK
    assert revoked.data["revoked_by"] == "test-sovereign"
    receipt = await backend.fetchone(
        "SELECT revoked_by, revocation_evidence, revocation_signature FROM "
        "restart_authority_delegation_revocations WHERE delegation_id = ?",
        (delegation_id,),
    )
    assert receipt[0] == "test-sovereign"
    assert json.loads(receipt[1])["delegation_id"] == delegation_id
    assert len(receipt[2]) == 64

    with caller_context_scope(None):
        denied = await feat.request_restart(
            reason="revoked", delegation_id=delegation_id,
        )
    assert denied.status is ToolResultStatus.ERROR
    assert "revoked" in denied.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_delegation_revoked_during_clock_read_blocks_final_use(tmp_path):
    """A revocation committed during resolution must precede host mutation."""

    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    revoked_at = datetime.now(timezone.utc).isoformat()
    evidence, signature = issue_restart_delegation_revocation(
        delegation_id=delegation_id,
        revoked_at=revoked_at,
    )

    async def commit_revocation_during_clock_read(db):
        await db.execute(
            "INSERT INTO restart_authority_delegation_revocations "
            "(delegation_id, revoked_at, revoked_by, revocation_evidence, "
            "revocation_signature) VALUES (?, ?, ?, ?, ?)",
            (
                delegation_id,
                revoked_at,
                "test-sovereign",
                evidence,
                signature,
            ),
        )
        return datetime.now(timezone.utc)

    with patch(
        "kestrel_sovereign.features.restart_coordinator.store.database_clock",
        side_effect=commit_revocation_during_clock_read,
    ):
        delegation, reason = await resolve_restart_delegation(
            backend,
            delegation_id,
            subject_agent_did=feat.agent.did,
            operation="restart_only",
            update_repo_path="",
            update_target_ref="",
            update_profile="",
            update_allow_migrations=False,
        )

    assert delegation is None
    assert reason == "restart delegation was revoked"


@pytest.mark.asyncio
async def test_malformed_durable_revocation_fails_closed(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    await feat.revoke_restart_delegation(delegation_id)
    await backend.execute(
        "UPDATE restart_authority_delegation_revocations "
        "SET revocation_signature = ? WHERE delegation_id = ?",
        ("0" * 64, delegation_id),
    )

    with caller_context_scope(None):
        denied = await feat.request_restart(
            reason="tampered revocation", delegation_id=delegation_id,
        )

    assert denied.status is ToolResultStatus.ERROR
    assert "invalid revocation receipt" in denied.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_delegation_survives_database_reconnect(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="durable delegated recovery", delegation_id=delegation_id,
        )
    request_id = requested.data["request"]["id"]
    assert (await verify_restart_authority_at_use(
        backend, await get_request(backend, request_id)
    ))[0] is True

    raw = SQLiteBackend(str(tmp_path / "restart.db"))
    await raw.connect()
    restarted_db = _track_test_database(AsyncDatabase(raw))
    await ensure_restart_requests_table(restarted_db)
    restarted = RestartCoordinatorFeature(
        _make_agent(restarted_db, did=feat.agent.did)
    )
    await restarted.initialize()

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        result = await restarted.restart_coordinator()

    assert spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == request_id
    assert (await get_request(restarted_db, request_id)).status == "executing"


@pytest.mark.asyncio
async def test_executor_rechecks_delegation_revocation_after_request_filing(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="revoke before executor",
            delegation_id=delegation_id,
        )
    request_id = requested.data["request"]["id"]
    await feat.revoke_restart_delegation(delegation_id)

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "delegation was revoked" in row.status_reason
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_request_insert_rechecks_delegation_after_initial_authorization(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]

    async def revoke_at_insert(db, **kwargs):
        with caller_context_scope(CallerContext.sovereign(
            identity="test-sovereign",
            credential="restart-authority-test-key",
        )):
            revoked = await feat.revoke_restart_delegation(delegation_id)
        assert revoked.status is ToolResultStatus.OK
        return await insert_request(db, **kwargs)

    with (
        caller_context_scope(None),
        patch(
            "kestrel_sovereign.features.restart_coordinator.feature.insert_request",
            side_effect=revoke_at_insert,
        ),
    ):
        requested = await feat.request_restart(
            reason="revoked between check and insert",
            delegation_id=delegation_id,
        )

    assert requested.status is ToolResultStatus.ERROR
    assert "delegation was revoked" in requested.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_execution_claim_rechecks_live_delegation_state(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="claim seam", delegation_id=delegation_id,
        )
    row = await get_request(backend, requested.data["request"]["id"])
    await feat.revoke_restart_delegation(delegation_id)

    claimed = await claim_request_for_execution(
        backend,
        row,
        status="executing",
        status_reason="must not land",
    )

    assert claimed == "invalid"
    assert (await get_request(backend, row.id)).status == "pending"


@pytest.mark.asyncio
async def test_executor_rechecks_delegation_at_final_restart_boundary(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="revoke at boundary",
            delegation_id=delegation_id,
        )
    request_id = requested.data["request"]["id"]
    original_emit = feat._emit_status_event

    async def revoke_after_execution_transition(req, *, state, **kwargs):
        await original_emit(req, state=state, **kwargs)
        if state == "executing":
            with caller_context_scope(CallerContext.sovereign(
                identity="test-sovereign",
                credential="restart-authority-test-key",
            )):
                revoked = await feat.revoke_restart_delegation(delegation_id)
            assert revoked.status is ToolResultStatus.OK

    feat._emit_status_event = revoke_after_execution_transition
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "delegation was revoked" in row.status_reason
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_rechecks_delegation_at_update_mutation_boundary(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    granted = await feat.grant_restart_delegation(
        subject_agent_did=feat.agent.did,
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=repo,
    )
    delegation_id = granted.data["delegation"]["delegation_id"]
    with caller_context_scope(None):
        requested = await feat.request_restart(
            reason="revoke before update mutation",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path=repo,
            delegation_id=delegation_id,
        )
    request_id = requested.data["request"]["id"]
    original_emit = feat._emit_status_event

    async def revoke_after_updating_transition(req, *, state, **kwargs):
        await original_emit(req, state=state, **kwargs)
        if state == "updating":
            with caller_context_scope(CallerContext.sovereign(
                identity="test-sovereign",
                credential="restart-authority-test-key",
            )):
                revoked = await feat.revoke_restart_delegation(delegation_id)
            assert revoked.status is ToolResultStatus.OK

    feat._emit_status_event = revoke_after_updating_transition
    with (
        patch.object(RestartCoordinatorFeature, "_run_update") as run_update,
        patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn,
    ):
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "delegation was revoked" in row.status_reason
    run_update.assert_not_called()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_request_restart_rejects_unknown_urgency(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="r", urgency="bogus")
    assert result.error is not None
    assert "urgency" in result.error


@pytest.mark.asyncio
async def test_request_restart_rejects_unknown_policy(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="r", policy="anything")
    assert result.error is not None
    assert "policy" in result.error


@pytest.mark.asyncio
async def test_request_restart_rejects_empty_reason(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="   ")
    assert result.error is not None
    assert "reason" in result.error


# ---------------------------------------------------------------------------
# Self-documentation: advertised + normalized constrained enums (#1923/#1925)
# ---------------------------------------------------------------------------


def _tool_desc(method):
    """The @tool decorator stashes its description on the function."""
    return method._tool_schema["description"]


def test_request_restart_description_advertises_allowed_values():
    desc = _tool_desc(RestartCoordinatorFeature.request_restart)
    # urgency set + default + a synonym hint.
    for token in ("low", "normal", "high", "critical", "medium", "urgent"):
        assert token in desc
    # policy set + per-value meaning.
    for token in (
        "idle_agents_only",
        "allow_busy_after_timeout",
        "manual_only",
    ):
        assert token in desc
    # Returns shape so the agent can chain on data.request.id.
    assert "data.request.id" in desc
    assert "created" in desc


def test_list_restart_requests_description_includes_updating_and_returns():
    desc = _tool_desc(RestartCoordinatorFeature.list_restart_requests)
    for token in (
        "pending",
        "approved",
        "updating",
        "executing",
        "completed",
        "rejected",
        "canceled",
    ):
        assert token in desc
    assert "count" in desc and "requests" in desc
    assert "this agent" in desc
    assert "Other agents' requests are never visible" in desc


def test_list_restart_requests_description_states_its_bounds():
    """The description is a literal (the inventory reads it from source), so
    it spells the bounds out; this holds them to the constants that apply."""
    desc = _tool_desc(RestartCoordinatorFeature.list_restart_requests)
    assert f"the newest {RESTART_LIST_DEFAULT_LIMIT} by default" in desc
    assert f"at most {RESTART_LIST_MAX_LIMIT} per call" in desc
    assert f"outside 1-{RESTART_LIST_MAX_LIMIT}" in desc
    assert "offset" in desc
    assert f"cut at {SUMMARY_TEXT_CHARS} characters" in desc
    assert "get_restart_request" in desc
    assert "total" in desc


def test_cancel_restart_request_description_documents_returns():
    desc = _tool_desc(RestartCoordinatorFeature.cancel_restart_request)
    assert "canceled" in desc
    assert "request_id" in desc
    assert "Another agent's request cannot be canceled" in desc


def test_acknowledge_restart_escalation_description_is_principal_scoped():
    desc = _tool_desc(RestartCoordinatorFeature.acknowledge_restart_escalation)
    assert "filed by this agent" in desc
    assert "another agent" in desc


@pytest.mark.asyncio
async def test_request_restart_normalizes_urgency_synonyms(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    # 'medium' is the universal taxonomy LLMs reach for → normal.
    result = await feat.request_restart(reason="r", urgency="medium")
    assert result.status is ToolResultStatus.OK
    assert result.data["request"]["urgency"] == "normal"
    # 'urgent' → high, 'emergency' → critical (case-insensitive).
    r2 = await feat.request_restart(reason="r", urgency="Urgent")
    assert r2.data["request"]["urgency"] == "high"
    r3 = await feat.request_restart(reason="r", urgency="EMERGENCY")
    assert r3.data["request"]["urgency"] == "critical"


@pytest.mark.asyncio
async def test_request_restart_normalizes_policy_synonyms(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="r", policy="manual")
    assert result.status is ToolResultStatus.OK
    assert result.data["request"]["policy"] == "manual_only"


@pytest.mark.asyncio
async def test_list_restart_requests_accepts_updating_status(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]
    await update_status(
        backend, req_id, status="updating",
        expected_current_status="pending",
    )
    r = await feat.list_restart_requests(status="updating")
    assert r.status is ToolResultStatus.OK
    assert r.data["count"] == 1


@pytest.mark.asyncio
async def test_list_restart_requests_rejects_unknown_status(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    r = await feat.list_restart_requests(status="bogus")
    assert r.error is not None
    assert "status" in r.error
    # The error names the valid values so the agent can recover.
    for token in ("pending", "updating", "completed", "canceled"):
        assert token in r.error


@pytest.mark.asyncio
async def test_list_restart_requests_returns_all_then_filtered(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await feat.request_restart(reason="r1")
    await feat.request_restart(reason="r2", urgency="high")
    # No filter.
    r = await feat.list_restart_requests()
    assert r.data["count"] == 2
    # Filter to pending — still both.
    r = await feat.list_restart_requests(status="pending")
    assert r.data["count"] == 2
    # Filter to completed — none yet.
    r = await feat.list_restart_requests(status="completed")
    assert r.data["count"] == 0


@pytest.mark.asyncio
async def test_cancel_pending_request(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]
    cancel = await feat.cancel_restart_request(req_id, reason="never mind")
    assert cancel.status is ToolResultStatus.OK
    # Row reflects terminal canceled state.
    row = await get_request(backend, req_id)
    assert row.status == "canceled"
    assert "never mind" in row.status_reason


@pytest.mark.asyncio
async def test_cannot_cancel_executing_request(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]
    # Move it to executing manually.
    await update_status(
        backend, req_id, status="executing",
        expected_current_status="pending",
    )
    cancel = await feat.cancel_restart_request(req_id)
    assert cancel.error is not None
    assert "executing" in cancel.error.lower()


@pytest.mark.asyncio
async def test_cancel_unknown_id_errors(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    cancel = await feat.cancel_restart_request("does-not-exist")
    assert cancel.error is not None


@pytest.mark.asyncio
async def test_agent_cannot_cancel_another_agents_restart_request(tmp_path):
    owner, backend = await _make_feature(tmp_path, did="did:test:owner")
    attacker = RestartCoordinatorFeature(
        _make_agent(backend, did="did:test:attacker")
    )
    await attacker.initialize()
    created = await owner.request_restart(reason="owner-only restart")
    request_id = created.data["request"]["id"]

    unauthorized = await attacker.cancel_restart_request(request_id)
    missing = await attacker.cancel_restart_request("missing-request")

    assert unauthorized.error == missing.error
    assert (await get_request(backend, request_id)).status == "pending"
    assert (await owner.cancel_restart_request(request_id)).status is ToolResultStatus.OK


@pytest.mark.asyncio
async def test_shared_store_cancel_race_has_one_authorized_winner(tmp_path):
    first, backend = await _make_feature(tmp_path, did="did:test:owner")
    second = RestartCoordinatorFeature(
        _make_agent(backend, did="did:test:owner")
    )
    await second.initialize()
    created = await first.request_restart(reason="race")
    request_id = created.data["request"]["id"]

    results = await asyncio.gather(
        first.cancel_restart_request(request_id),
        second.cancel_restart_request(request_id),
    )

    assert sum(result.status is ToolResultStatus.OK for result in results) == 1
    assert sum(result.status is ToolResultStatus.ERROR for result in results) == 1
    assert (await get_request(backend, request_id)).status == "canceled"


@pytest.mark.asyncio
async def test_agent_cannot_acknowledge_another_agents_escalation(tmp_path):
    owner, backend = await _make_feature(tmp_path, did="did:test:owner")
    attacker = RestartCoordinatorFeature(
        _make_agent(backend, did="did:test:attacker")
    )
    await attacker.initialize()
    created = await owner.request_restart(reason="legacy owner request")
    request_id = created.data["request"]["id"]
    await backend.execute(
        "UPDATE restart_requests SET escalation_acknowledged = 0 WHERE id = ?",
        (request_id,),
    )

    unauthorized = await attacker.acknowledge_restart_escalation(request_id)
    missing = await attacker.acknowledge_restart_escalation("missing-request")

    assert unauthorized.error == missing.error
    assert (await get_request(backend, request_id)).escalation_acknowledged is False
    acknowledged = await owner.acknowledge_restart_escalation(request_id)
    assert acknowledged.status is ToolResultStatus.OK
    assert (await get_request(backend, request_id)).escalation_acknowledged is True


@pytest.mark.asyncio
async def test_sovereign_acknowledgement_seals_legacy_row_for_execution(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await backend.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status, "
        "escalation_acknowledged) VALUES (?, ?, ?, ?, 'pending', 0)",
        (
            "legacy-to-authorize",
            feat.agent.did,
            "operator adopts legacy request",
            datetime.now(timezone.utc).isoformat(),
        ),
    )

    acknowledged = await feat.acknowledge_restart_escalation(
        "legacy-to-authorize"
    )
    sealed = await get_request(backend, "legacy-to-authorize")

    assert acknowledged.status is ToolResultStatus.OK
    assert sealed.escalation_acknowledged is True
    assert verify_restart_authority(sealed) == (
        True,
        "verified sovereign-key authority",
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()
    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == "legacy-to-authorize"


@pytest.mark.asyncio
async def test_acknowledgement_rolls_back_when_issuance_conflicts(tmp_path):
    """The signed row and its independent issuance are one atomic fact."""

    feat, backend = await _make_feature(tmp_path)
    request_id = "legacy-issuance-conflict"
    await backend.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status, "
        "escalation_acknowledged) VALUES (?, ?, ?, ?, 'pending', 0)",
        (
            request_id,
            feat.agent.did,
            "conflicting issuance",
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    await backend.execute(
        "INSERT INTO restart_authority_issuances "
        "(request_id, lifecycle_generation, issued_at) VALUES (?, ?, ?)",
        (request_id, "f" * 32, datetime.now(timezone.utc).isoformat()),
    )

    result = await feat.acknowledge_restart_escalation(request_id)
    row = await get_request(backend, request_id)

    assert result.status is ToolResultStatus.ERROR
    assert row.escalation_acknowledged is False
    assert row.authority_evidence == ""
    assert row.authority_signature == ""


@pytest.mark.asyncio
async def test_nonsovereign_cannot_authorize_legacy_escalation(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await backend.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status, "
        "escalation_acknowledged) VALUES (?, ?, ?, ?, 'pending', 0)",
        (
            "legacy-stays-unsigned",
            feat.agent.did,
            "legacy request",
            datetime.now(timezone.utc).isoformat(),
        ),
    )

    with caller_context_scope(CallerContext.authenticated("oauth@example.test")):
        result = await feat.acknowledge_restart_escalation(
            "legacy-stays-unsigned"
        )
    unchanged = await get_request(backend, "legacy-stays-unsigned")

    assert result.status is ToolResultStatus.ERROR
    assert result.data["authority"] == "required"
    assert unchanged.escalation_acknowledged is False
    assert unchanged.authority_evidence == ""
    assert unchanged.authority_signature == ""


@pytest.mark.asyncio
async def test_restart_request_list_is_scoped_to_requesting_agent(tmp_path):
    owner, backend = await _make_feature(tmp_path, did="did:test:owner")
    other = RestartCoordinatorFeature(_make_agent(backend, did="did:test:other"))
    await other.initialize()
    own = await owner.request_restart(reason="owner detail")
    await other.request_restart(reason="other private detail")

    listed = await owner.list_restart_requests()

    assert listed.data["count"] == 1
    assert listed.data["requests"][0]["id"] == own.data["request"]["id"]
    assert "other private detail" not in str(listed.data)


# ---------------------------------------------------------------------------
# Bounded listing (#4607). The list returned every row an agent ever filed:
# 222 rows on a long-lived agent came back as 1.7M characters, and the
# post-restart wake turn's subagent was refused by the context-budget guard.
# ---------------------------------------------------------------------------

# The fields a listed row carries. Everything else (the update log, the
# constitution checks with every agent's hashes) is what made a row large,
# and is one get_restart_request away.
_SUMMARY_FIELDS = {
    "id", "status", "operation", "reason", "urgency", "policy",
    "requested_at", "completed_at", "status_reason",
}

# A full row as heavy as a real update_then_restart row: the update log keeps
# each step's output tail, and the checks carry every agent's hashes.
_HEAVY_UPDATE_LOG = json.dumps(
    {"steps": [{"name": "uv_sync", "output": "x" * 4000}]}
)
_HEAVY_CHECKS = json.dumps(
    [{"check": "installed_code", "agents": [{"hash": "h" * 64}] * 20}]
)


async def _seed_restart_rows(
    backend, *, agent, count, tag="row", status_for=lambda i: "completed",
):
    """Store ``count`` rows for ``agent``, one second apart; return their ids.

    Seeded directly rather than through ``request_restart``, which seals each
    row: 500 seals would make the test slow without exercising anything the
    listing reads. Each row is heavy, carries a delivered wake (so a
    post-restart sweep leaves it alone), and is ordered by its index: the
    last id returned is the newest row.
    """
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ids = [f"{tag}-{i:04d}" for i in range(count)]
    params = []
    for i, request_id in enumerate(ids):
        status = status_for(i)
        params.append((
            request_id,
            agent,
            f"reason for {request_id}",
            (base + timedelta(seconds=i)).isoformat(),
            status,
            (base + timedelta(seconds=i, minutes=5)).isoformat()
            if status == "completed" else None,
            _HEAVY_UPDATE_LOG,
            _HEAVY_CHECKS,
        ))
    await backend.execute_many(
        "INSERT INTO restart_requests (id, requested_by_agent, reason, "
        "requested_at, status, completed_at, update_log, constitution_checks, "
        "wake_delivered) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
        params,
    )
    return ids


@pytest.mark.asyncio
async def test_list_restart_requests_default_is_a_bounded_newest_first_page(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    ids = await _seed_restart_rows(backend, agent="did:test:agent", count=500)
    # Another agent's rows count toward nothing here.
    await _seed_restart_rows(
        backend, agent="did:test:other", count=30, tag="other",
    )

    result = await feat.list_restart_requests()

    assert result.status is ToolResultStatus.OK
    # The default bound, pinned as a literal: an unbounded or widened default
    # fails here, whatever the constant behind it says.
    assert result.data["count"] == 20
    assert len(result.data["requests"]) == 20
    assert result.data["limit"] == 20
    assert result.data["total"] == 500
    assert [r["id"] for r in result.data["requests"]] == ids[::-1][:20]
    assert all(set(r) == _SUMMARY_FIELDS for r in result.data["requests"])


@pytest.mark.asyncio
async def test_list_restart_requests_status_filter_returns_only_that_status(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    ids = await _seed_restart_rows(
        backend, agent="did:test:agent", count=500,
        status_for=lambda i: "pending" if i % 10 == 0 else "completed",
    )
    pending_ids = [rid for i, rid in enumerate(ids) if i % 10 == 0]

    result = await feat.list_restart_requests(status="pending")

    assert result.status is ToolResultStatus.OK
    assert {r["status"] for r in result.data["requests"]} == {"pending"}
    assert result.data["total"] == 50
    assert [r["id"] for r in result.data["requests"]] == pending_ids[::-1][:20]

    # An alias normalizes before it filters, and the count is of that status.
    done = await feat.list_restart_requests(status="done", limit=5)
    assert {r["status"] for r in done.data["requests"]} == {"completed"}
    assert done.data["total"] == 450
    assert done.data["count"] == 5


@pytest.mark.asyncio
async def test_list_restart_requests_takes_an_explicit_limit_up_to_the_max(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)
    ids = await _seed_restart_rows(backend, agent="did:test:agent", count=150)

    widest = await feat.list_restart_requests(limit=100)

    assert widest.data["count"] == 100
    assert widest.data["total"] == 150
    assert [r["id"] for r in widest.data["requests"]] == ids[::-1][:100]


@pytest.mark.asyncio
async def test_list_restart_requests_offset_reaches_every_row(tmp_path):
    """Bounding a page must not strand the rows behind it: every row the
    unbounded listing returned is still reachable, a page at a time."""
    feat, backend = await _make_feature(tmp_path)
    ids = await _seed_restart_rows(backend, agent="did:test:agent", count=150)

    first = await feat.list_restart_requests(limit=100)
    second = await feat.list_restart_requests(limit=100, offset=100)
    past_the_end = await feat.list_restart_requests(offset=150)

    assert second.data["offset"] == 100
    assert second.data["count"] == 50
    assert second.data["total"] == 150
    paged = first.data["requests"] + second.data["requests"]
    assert [r["id"] for r in paged] == ids[::-1]
    assert past_the_end.status is ToolResultStatus.OK
    assert past_the_end.data["requests"] == []
    assert past_the_end.data["total"] == 150


@pytest.mark.asyncio
async def test_list_restart_requests_offset_past_every_row_is_an_empty_page(
    tmp_path,
):
    """An offset beyond the last row is an empty page, however large: it never
    reaches the query, where 10**20 overflows the database integer and the
    tool used to hand back the raw SQL error."""
    feat, backend = await _make_feature(tmp_path)
    await _seed_restart_rows(backend, agent="did:test:agent", count=3)
    tool = _restart_tool(feat, "list_restart_requests")

    direct = await feat.list_restart_requests(offset=10**20)
    chat = await tool.execute(
        **tool.parse_command_args("!restart list all 5 100000000000000000000")
    )

    assert direct.status is ToolResultStatus.OK, direct.error
    assert direct.data["requests"] == []
    assert direct.data["total"] == 3
    assert chat["success"] is True, chat
    assert chat["data"]["requests"] == []
    assert "SELECT" not in json.dumps(chat)


@pytest.mark.asyncio
async def test_list_restart_requests_cuts_long_free_text_and_get_keeps_it(tmp_path):
    """A row count bounds a page only if each row is bounded too: ``reason``
    has no length limit when filed, and ``status_reason`` can name many
    agents. A listed row cuts both and says where the rest is."""
    feat, backend = await _make_feature(tmp_path)
    reason = "r" * 5_000
    created = await feat.request_restart(reason=reason)
    request_id = created.data["request"]["id"]
    why = "s" * 5_000
    await backend.execute(
        "UPDATE restart_requests SET status_reason = ? WHERE id = ?",
        (why, request_id),
    )

    (row,) = (await feat.list_restart_requests()).data["requests"]
    full = (await feat.get_restart_request(request_id=request_id)).data["request"]

    for field, text in (("reason", reason), ("status_reason", why)):
        assert row[field].startswith(text[:SUMMARY_TEXT_CHARS])
        assert len(row[field]) < 700
        assert "get_restart_request" in row[field]
        assert full[field] == text


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1, 101, 10_000, "lots"])
async def test_list_restart_requests_refuses_a_limit_outside_the_bound(
    tmp_path, limit,
):
    feat, backend = await _make_feature(tmp_path)
    await _seed_restart_rows(backend, agent="did:test:agent", count=3)

    result = await feat.list_restart_requests(limit=limit)

    assert result.status is not ToolResultStatus.OK
    assert "limit" in result.error and "100" in result.error
    assert result.data["requests"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-1, "later", True])
async def test_list_restart_requests_refuses_an_offset_that_is_not_a_count(
    tmp_path, offset,
):
    feat, backend = await _make_feature(tmp_path)
    await _seed_restart_rows(backend, agent="did:test:agent", count=3)

    result = await feat.list_restart_requests(offset=offset)

    assert result.status is not ToolResultStatus.OK
    assert "offset" in result.error
    assert result.data["requests"] == []


@pytest.mark.asyncio
async def test_list_restart_requests_rows_are_compact(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="landed config")
    request_id = created.data["request"]["id"]
    await record_update_log(backend, request_id, _HEAVY_UPDATE_LOG)
    await record_constitution_checks(backend, request_id, _HEAVY_CHECKS)

    listed = await feat.list_restart_requests()

    (row,) = listed.data["requests"]
    assert set(row) == _SUMMARY_FIELDS
    assert row["id"] == request_id
    assert row["reason"] == "landed config"
    assert "x" * 100 not in json.dumps(listed.data)


@pytest.mark.asyncio
async def test_get_restart_request_returns_the_full_row(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="landed config")
    request_id = created.data["request"]["id"]
    await record_update_log(backend, request_id, _HEAVY_UPDATE_LOG)
    await record_constitution_checks(backend, request_id, _HEAVY_CHECKS)

    result = await feat.get_restart_request(request_id=f"  {request_id} ")

    assert result.status is ToolResultStatus.OK
    stored = await get_request(backend, request_id)
    assert result.data["request"] == stored.to_public_dict()
    assert result.data["request"]["update"] == json.loads(_HEAVY_UPDATE_LOG)
    assert "authority_signature" not in result.data["request"]


@pytest.mark.asyncio
async def test_get_restart_request_is_scoped_to_the_requesting_agent(tmp_path):
    owner, backend = await _make_feature(tmp_path, did="did:test:owner")
    other = RestartCoordinatorFeature(_make_agent(backend, did="did:test:other"))
    await other.initialize()
    theirs = await other.request_restart(reason="other private detail")

    refused = await owner.get_restart_request(
        request_id=theirs.data["request"]["id"],
    )
    unknown = await owner.get_restart_request(request_id="no-such-request")
    empty = await owner.get_restart_request(request_id="   ")

    assert refused.status is not ToolResultStatus.OK
    assert "other private detail" not in f"{refused.error} {refused.data}"
    # Another agent's row reads exactly like a missing one: no existence oracle.
    assert refused.error == unknown.error
    assert refused.data == {"request": None}
    assert empty.status is not ToolResultStatus.OK
    assert "request_id is required" in empty.error


def _restart_tool(feat, name):
    return next(t for t in feat.get_tools() if t.name == name)


@pytest.mark.asyncio
async def test_restart_list_chat_command_binds_status_then_limit(tmp_path):
    """``parse_command_args`` binds strictly by position, in signature order.

    So the chat form is ``!restart list [status] [limit] [offset]``: status
    stays first, keeping the documented ``!restart list pending``, and
    ``all`` stands in for "no filter" so a count alone is reachable.
    """
    feat, backend = await _make_feature(tmp_path)
    ids = await _seed_restart_rows(
        backend, agent="did:test:agent", count=30,
        status_for=lambda i: "pending" if i % 3 == 0 else "completed",
    )
    tool = _restart_tool(feat, "list_restart_requests")

    assert tool.parse_command_args("!restart list") == {
        "status": "", "limit": 20, "offset": 0,
    }
    assert tool.parse_command_args("!restart list pending 5") == {
        "status": "pending", "limit": 5, "offset": 0,
    }
    assert tool.parse_command_args("!restart list all 5 10") == {
        "status": "all", "limit": 5, "offset": 10,
    }

    paged = await tool.execute(**tool.parse_command_args("!restart list all 5 10"))
    assert [r["id"] for r in paged["data"]["requests"]] == ids[::-1][10:15]

    bare = await tool.execute(**tool.parse_command_args("!restart list"))
    assert bare["data"]["count"] == 20
    assert bare["data"]["total"] == 30

    pending = await tool.execute(**tool.parse_command_args("!restart list pending"))
    assert pending["data"]["total"] == 10
    assert {r["status"] for r in pending["data"]["requests"]} == {"pending"}

    counted = await tool.execute(**tool.parse_command_args("!restart list all 5"))
    assert counted["data"]["count"] == 5
    assert counted["data"]["total"] == 30


@pytest.mark.asyncio
async def test_restart_get_chat_command_reads_one_row(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="landed config")
    request_id = created.data["request"]["id"]
    tool = _restart_tool(feat, "get_restart_request")

    result = await tool.execute(
        **tool.parse_command_args(f"!restart get {request_id}")
    )

    assert result["data"]["request"]["id"] == request_id
    assert result["data"]["request"]["reason"] == "landed config"


# ---------------------------------------------------------------------------
# Executor cron task — restart_coordinator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_executor_no_pending_returns_no_op(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()
    assert result.data["executed"] == [] if isinstance(
        result.data["executed"], list
    ) else result.data["executed"] is False
    assert mock_spawn.call_count == 0


@pytest.mark.asyncio
async def test_executor_spawns_subprocess_for_idle_agent(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == req_id
    # Row moved to executing.
    row = await get_request(backend, req_id)
    assert row.status == "executing"


@pytest.mark.asyncio
async def test_executor_defers_when_agent_reports_active_request(tmp_path):
    # Agent has at least one active request — executor must defer.
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    agent._active_request_ids.add("req-1")
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    created = await feat.request_restart(reason="r")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    assert "busy" in result.data["deferred"][0]["reason"]
    row = await get_request(backend, request_id)
    assert row.first_blocked_at
    assert verify_restart_authority(row)[0] is True


@pytest.mark.asyncio
async def test_executor_uses_resealed_row_after_idle_deferral_clears(tmp_path):
    """An idle observation must dispatch the exact row resealed by the clear."""

    feat, backend = await _make_feature(tmp_path)
    feat.agent._active_request_ids.add("busy-turn")
    created = await feat.request_restart(reason="wait for idle")
    request_id = created.data["request"]["id"]

    await feat.restart_coordinator()
    blocked = await get_request(backend, request_id)
    assert blocked.first_blocked_at

    feat.agent._active_request_ids.clear()
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    mock_spawn.assert_called_once()
    assert result.data["executed"][0]["request_id"] == request_id
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.first_blocked_at == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("racing_status", ["canceled", "executing"])
async def test_deferral_status_race_cannot_dispatch_or_resurrect_request(
    tmp_path, racing_status,
):
    """A cancellation or competing claim after selection wins permanently."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="race")
    request_id = created.data["request"]["id"]
    feat.agent._active_request_ids.add("unrelated-request")

    async def lose_race(db, selected_id, *, expected_current_status):
        assert selected_id == request_id
        assert expected_current_status == "pending"
        assert await update_status(
            db,
            selected_id,
            status=racing_status,
            status_reason="concurrent transition",
            expected_current_status="pending",
        )
        return await get_request(db, selected_id)

    with patch(
        "kestrel_sovereign.features.restart_coordinator.feature."
        "mark_deferral_started",
        side_effect=lose_race,
    ), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    mock_spawn.assert_not_called()
    assert result.data["executed"] == []
    assert result.data["deferred"][0]["request_id"] == request_id
    assert "lost race" in result.data["deferred"][0]["reason"]
    row = await get_request(backend, request_id)
    assert row.status == racing_status
    assert row.first_blocked_at == ""


@pytest.mark.asyncio
async def test_escalation_event_is_not_emitted_before_lifecycle_cas(tmp_path):
    """A cancellation winning the dispatch CAS cannot leave a false event."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="escalation CAS race")
    request_id = created.data["request"]["id"]
    feat.agent._active_request_ids.add("other-active-request")
    blocked_at = (
        datetime.now(timezone.utc)
        - timedelta(seconds=MAX_IDLE_ONLY_DEFERRAL_SECONDS + 1)
    ).isoformat()
    assert await mark_deferral_started(
        backend,
        request_id,
        expected_current_status="pending",
        blocked_at=blocked_at,
    )
    captured = _attach_emit_capture(feat)

    async def lose_transition(*args, **kwargs):
        return "lost_race"

    with patch(
        "kestrel_sovereign.features.restart_coordinator.feature."
        "claim_request_for_execution",
        side_effect=lose_transition,
    ), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        result = await feat.restart_coordinator()

    spawn.assert_not_called()
    assert result.data["executed"] == []
    assert not any(
        event["status"] == "escalated"
        for event in _restart_status_events(captured)
    )


@pytest.mark.asyncio
async def test_deferral_clear_cannot_reset_competing_execution_interval(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="clear race")
    request_id = created.data["request"]["id"]
    blocked_at = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    assert await mark_deferral_started(
        backend,
        request_id,
        expected_current_status="pending",
        blocked_at=blocked_at,
    )
    assert await update_status(
        backend,
        request_id,
        status="executing",
        expected_current_status="pending",
    )

    cleared = await clear_deferral_started(
        backend,
        request_id,
        expected_current_status="pending",
    )

    assert cleared is None
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.first_blocked_at == blocked_at


@pytest.mark.asyncio
async def test_deferral_clock_transitions_reseal_exact_safety_state(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="signed deferral transitions")
    request_id = created.data["request"]["id"]
    blocked_at = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()

    marked = await mark_deferral_started(
        backend,
        request_id,
        expected_current_status="pending",
        blocked_at=blocked_at,
    )
    assert marked is not None
    assert marked.first_blocked_at == blocked_at
    assert verify_restart_authority(marked)[0] is True

    cleared = await clear_deferral_started(
        backend,
        request_id,
        expected_current_status="pending",
    )
    assert cleared is not None
    assert cleared.first_blocked_at == ""
    assert verify_restart_authority(cleared)[0] is True


def _attach_lifecycle(agent):
    """Bind the real RequestLifecycleMixin surface onto a mock agent so
    the coordinator's stale-request sweep (#1558) can run against it.
    """
    from kestrel_sovereign.agent.request_lifecycle import (
        RequestLifecycleMixin,
    )

    agent._current_request_id = None
    agent._active_request_started_at = {}
    agent._cancelled_requests = set()
    agent._pending_request_cancellations = {}
    for name in (
        "register_active_request",
        "_prune_pending_request_cancellations",
        "_consume_pending_request_cancellation",
        "prune_stale_active_requests",
        "active_request_ages",
        "_cleanup_cancelled_request",
        "_request_generation_for_cleanup",
        "_remember_pruned_cleanup_generation",
        "_forget_pruned_cleanup_generation",
    ):
        setattr(
            agent, name,
            getattr(RequestLifecycleMixin, name).__get__(agent),
        )
    return agent


@pytest.mark.asyncio
async def test_executor_sweeps_stale_active_request_and_executes(tmp_path):
    """A stale active request id (endpoint cleanup never ran) must NOT
    deadlock idle_agents_only — the coordinator sweeps it and executes
    (#1558).
    """
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    _attach_lifecycle(agent)
    agent.register_active_request("stale-req")
    # Back-date past the staleness window so the sweep treats it as
    # abandoned rather than in-flight.
    agent._active_request_started_at["stale-req"] -= 1000

    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == req_id
    # The stale marker was swept out.
    assert "stale-req" not in agent._active_request_ids
    row = await get_request(backend, req_id)
    assert row.status == "executing"


@pytest.mark.asyncio
async def test_executor_still_defers_for_fresh_active_request(tmp_path):
    """A genuinely fresh active request still defers idle_agents_only,
    and the deferral reason exposes the request age (#1558).
    """
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    _attach_lifecycle(agent)

    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    # File while idle, then an unrelated fresh request goes in flight —
    # one that is NOT the requester's own turn, so it still blocks (#1561).
    await feat.request_restart(reason="r")
    agent.register_active_request("fresh-req")

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    reason = result.data["deferred"][0]["reason"]
    assert "busy" in reason
    # Observability: oldest active-request age + stale window surfaced.
    assert "stale window" in reason
    # The fresh id was NOT swept.
    assert "fresh-req" in agent._active_request_ids


@pytest.mark.asyncio
async def test_executor_executes_when_only_requester_turn_active(tmp_path):
    """The chat/agent turn that filed the restart is itself an active
    request marker. When it is the ONLY thing in flight the restart must
    proceed — the requester's own marker must not deadlock the restart it
    asked for (#1561).
    """
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    _attach_lifecycle(agent)
    # The in-flight chat turn that will file the restart.
    agent.register_active_request("chat-turn-1")

    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    created = await feat.request_restart(reason="config landed")
    req_id = created.data["request"]["id"]
    # The row records the requester's turn.
    row = await get_request(backend, req_id)
    assert row.requester_request_id == "chat-turn-1"

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == req_id
    # The requester marker was NOT swept (it's fresh, in flight) — it was
    # merely ignored for this restart's blocker count.
    assert "chat-turn-1" in agent._active_request_ids


@pytest.mark.asyncio
async def test_executor_defers_when_requester_plus_other_active(tmp_path):
    """Requester turn plus a second, unrelated active request → the
    second request still blocks an idle_agents_only restart (#1561).
    """
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    _attach_lifecycle(agent)
    # A pre-existing unrelated request, then the chat turn that files the
    # restart (so _current_request_id points at the requester's turn).
    agent.register_active_request("other-req")
    agent.register_active_request("chat-turn-1")

    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    created = await feat.request_restart(reason="config landed")
    req_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    reason = result.data["deferred"][0]["reason"]
    assert "busy" in reason
    # Only the unrelated request counts as a blocker.
    assert "1 active request id(s)" in reason


@pytest.mark.asyncio
async def test_executor_defers_for_unrelated_active_request(tmp_path):
    """A restart filed with no requester turn must still defer when an
    unrelated request is active — the ignore only applies to the
    requester's own marker (#1561).
    """
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    _attach_lifecycle(agent)

    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    # File while idle so requester_request_id is empty, then an unrelated
    # request goes in flight.
    created = await feat.request_restart(reason="config landed")
    req_id = created.data["request"]["id"]
    row = await get_request(backend, req_id)
    assert row.requester_request_id == ""
    agent.register_active_request("unrelated-req")

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    assert "busy" in result.data["deferred"][0]["reason"]


# ---------------------------------------------------------------------------
# The coordinator tick's own active-request marker (#4598). A cron tick runs
# the ``restart_coordinator`` tool through ``run_scheduled_tool_operation``,
# which registers the scheduled operation as an active request on the agent
# for the length of the tick. Every tick therefore saw its own marker,
# milliseconds old, and every idle_agents_only restart waited out
# MAX_IDLE_ONLY_DEFERRAL_SECONDS.
# ---------------------------------------------------------------------------


async def _scheduled_restart_host(tmp_path, native_tool_effect_agent):
    """A native agent carrying the restart feature, idle, with a pending row."""
    backend = await _backend(tmp_path)
    agent = await _InlineRestartAgent(
        backend, native_tool_effect_agent=native_tool_effect_agent,
    )
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    # The mock child never exits, so the dispatch watchdog would follow it
    # for its whole window before the agent's tasks drain.
    feat._restart_dispatch_grace = 0
    agent.features = {feat.name: feat}
    # Filed outside any turn: the requester's original marker is long gone,
    # as on the host in #4598.
    created = await feat.request_restart(reason="deploy")
    request_id = created.data["request"]["id"]
    assert (await get_request(backend, request_id)).requester_request_id == ""
    return agent, backend, request_id


async def _start_live_turn(agent, request_id):
    """Register an in-flight turn the way an endpoint does: on its own task,
    so its task-local request binding does not leak into the scheduler's."""

    async def register():
        agent.register_active_request(request_id)

    await asyncio.create_task(register())


async def _restart_coordinator_cron_tick(agent, *, observe_spawn):
    """Run one real scheduler occurrence of the ``restart_coordinator`` task.

    The production chain below the dispatcher: SchedulerRunner admits the
    occurrence onto a task the agent tracks, and SchedulerFeature resolves the
    tool and runs it through ``_run_tool_hook_gated`` and
    ``run_scheduled_tool_operation``. The dispatcher's ACTION handler reaches
    the same ``_lookup_raw_tool_result``.
    """
    from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
    from tests.unit.test_scheduler_durability import _seed_due
    from tests.utils.scheduler_ticks import tick_and_settle

    database = agent.tool_effect_store.database
    scheduler = SchedulerFeature(agent)
    scheduler._db, scheduler._agent_id = database, agent.did
    results = []

    async def executor(task_name, args):
        result = await scheduler._lookup_and_run_tool(task_name, args)
        results.append(json.loads(result))
        return result

    runner = SchedulerRunner(
        database, agent.did, executor, owner_id="restart-tick-4598",
        occurrence_task_factory=agent._track_background_task,
    )
    try:
        await runner._ensure_tables()
        await _seed_due(
            database, task_id="restart-tick", agent_id=agent.did,
            task_name="restart_coordinator",
        )
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
            side_effect=observe_spawn,
        ) as spawn:
            await tick_and_settle(runner)
        status = await database.fetchone(
            "SELECT status FROM task_execution_log WHERE task_id='restart-tick'"
        )
        assert status == ("success",), (status, results)
        [result] = results
        return result, spawn
    finally:
        await runner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", ["single_agent", "requester_in_fleet"])
async def test_cron_tick_own_active_request_does_not_defer_its_restart(
    tmp_path, native_tool_effect_agent, topology,
):
    """#4598: an idle host restarts on the first tick, not after the cap."""
    agent, backend, request_id = await _scheduled_restart_host(
        tmp_path, native_tool_effect_agent,
    )
    if topology == "requester_in_fleet":
        agent._cohosted_agents_provider = lambda: [
            agent, _idle_sibling("did:test:sibling"),
        ]
    markers_at_spawn = []

    def observe_spawn():
        markers_at_spawn.append(set(agent._active_request_ids))
        return MagicMock(pid=4598)

    result, spawn = await _restart_coordinator_cron_tick(
        agent, observe_spawn=observe_spawn,
    )

    assert result["data"]["deferred"] == [], result["data"]["deferred"]
    spawn.assert_called_once()
    assert result["data"]["executed"] == [{"request_id": request_id}]
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.first_blocked_at == ""
    # Not vacuous: the tick's own operation marker was registered on the
    # requesting agent while the gate passed, and it was the only one.
    [markers] = markers_at_spawn
    assert len(markers) == 1, markers
    assert not agent._active_request_ids, "the tick's marker outlived the tick"


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", ["single_agent", "requester_in_fleet"])
async def test_cron_tick_still_defers_for_a_live_turn_on_the_requester(
    tmp_path, native_tool_effect_agent, topology,
):
    """Only the tick's own marker is excluded: a genuine in-flight turn on the
    requesting agent (not its original filing turn) still defers, and it is
    the only request the deferral counts."""
    agent, backend, request_id = await _scheduled_restart_host(
        tmp_path, native_tool_effect_agent,
    )
    if topology == "requester_in_fleet":
        agent._cohosted_agents_provider = lambda: [
            agent, _idle_sibling("did:test:sibling"),
        ]
    await _start_live_turn(agent, "live-turn")

    result, spawn = await _restart_coordinator_cron_tick(
        agent, observe_spawn=lambda: MagicMock(pid=4598),
    )

    spawn.assert_not_called()
    assert result["data"]["executed"] == []
    [deferred] = result["data"]["deferred"]
    assert deferred["request_id"] == request_id
    assert deferred["blocker"]["scope"] == "requesting_agent"
    assert deferred["blocker"]["kind"] == "active_requests"
    assert deferred["blocker"]["count"] == 1, deferred
    assert "1 active request id(s)" in deferred["reason"]
    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert row.first_blocked_at
    assert agent._active_request_ids == {"live-turn"}


@pytest.mark.asyncio
async def test_cron_tick_own_marker_on_a_sibling_still_defers(
    tmp_path, native_tool_effect_agent,
):
    """The tick's marker is excluded on the requesting agent only. A sibling
    holding the identical id is a different agent's work and still defers."""
    agent, backend, request_id = await _scheduled_restart_host(
        tmp_path, native_tool_effect_agent,
    )
    sibling = _idle_sibling("did:test:sibling")
    # The very set the requester registers into, so the sibling carries the
    # tick's exact operation id while the tick runs.
    sibling._active_request_ids = agent._active_request_ids
    agent._cohosted_agents_provider = lambda: [agent, sibling]

    result, spawn = await _restart_coordinator_cron_tick(
        agent, observe_spawn=lambda: MagicMock(pid=4598),
    )

    spawn.assert_not_called()
    [deferred] = result["data"]["deferred"]
    assert deferred["request_id"] == request_id
    assert deferred["blocker"]["scope"] == "cohosted_agent"
    assert "did:test:sibling" in deferred["reason"]
    assert (await get_request(backend, request_id)).status == "pending"


@pytest.mark.asyncio
async def test_cron_tick_settles_a_young_occurrence_beside_its_own_marker(
    tmp_path, native_tool_effect_agent, monkeypatch,
):
    """The #3928 settle wait judges blockers with the same exclusions: the
    tick's own marker must not turn a young occurrence, which the tick may
    wait out, into an active request it cannot."""
    from kestrel_sovereign.features.restart_coordinator import (
        feature as feature_module,
    )

    agent, backend, request_id = await _scheduled_restart_host(
        tmp_path, native_tool_effect_agent,
    )
    release = asyncio.Event()
    blocker = agent._track_background_task(
        release.wait(), name="scheduler-occurrence:young",
    )
    settle_polls = []
    real_sleep = asyncio.sleep

    async def settle_poll(delay, result=None):
        # The occurrence finishes while the coordinator waits for it.
        settle_polls.append(delay)
        release.set()
        return await real_sleep(delay, result)

    monkeypatch.setattr(
        feature_module,
        "asyncio",
        SimpleNamespace(**{**vars(asyncio), "sleep": settle_poll}),
    )
    try:
        result, spawn = await _restart_coordinator_cron_tick(
            agent, observe_spawn=lambda: MagicMock(pid=4598),
        )
    finally:
        monkeypatch.setattr(feature_module, "asyncio", asyncio)
        release.set()
        await blocker

    assert settle_polls, "the tick never waited for the young occurrence"
    assert result["data"]["deferred"] == [], result["data"]["deferred"]
    spawn.assert_called_once()
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.first_blocked_at == ""


@pytest.mark.asyncio
async def test_executor_executes_on_busy_with_timeout_policy(
    tmp_path,
    monkeypatch,
):
    from kestrel_sovereign.features.restart_coordinator import (
        store as restart_store_module,
    )

    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    agent._active_request_ids.add("req-busy")
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    # File a request, then back-date requested_at past the 5-min
    # timeout so the policy allows execution despite a busy agent.
    aged = datetime.now(timezone.utc) - timedelta(seconds=600)
    monkeypatch.setattr(
        restart_store_module,
        "database_clock",
        AsyncMock(return_value=aged),
    )
    req = await insert_request(
        backend,
        requested_by_agent=agent.did,
        reason="r",
        policy="allow_busy_after_timeout",
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == req.id
    events = await feat.list_restart_status_events()
    request_events = [
        event for event in events.data["events"]
        if event["request_id"] == req.id
    ]
    assert all(event["state"] != "escalated" for event in request_events)


@pytest.mark.asyncio
async def test_executor_rejects_unsigned_legacy_request(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await backend.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at) VALUES (?, ?, ?, ?)",
        ("legacy-unsigned", feat.agent.did, "old row", datetime.now(timezone.utc).isoformat()),
    )

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, "legacy-unsigned")
    assert row.status == "rejected"
    assert "unsigned legacy" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_rejects_unsigned_manual_row_instead_of_deferring(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await backend.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, policy) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            "legacy-manual-unsigned",
            feat.agent.did,
            "old manual row",
            datetime.now(timezone.utc).isoformat(),
            "manual_only",
        ),
    )

    await feat.restart_coordinator()

    row = await get_request(backend, "legacy-manual-unsigned")
    assert row.status == "rejected"
    assert "unsigned legacy" in row.status_reason


@pytest.mark.asyncio
async def test_executor_rejects_tampered_signed_request_bounds(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="signed restart")
    request_id = created.data["request"]["id"]
    await backend.execute(
        "UPDATE restart_requests SET policy = ? WHERE id = ?",
        ("allow_busy_after_timeout", request_id),
    )

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "do not match signed authority bounds" in row.status_reason
    mock_spawn.assert_not_called()

    # A terminal authority rejection consumes the signed lifecycle generation.
    # Rewriting only the request row back to its sealed public fields must not
    # make that rejected whole-host mutation executable again.
    await backend.execute(
        "UPDATE restart_requests SET policy = 'idle_agents_only', "
        "status = 'pending', completed_at = NULL WHERE id = ?",
        (request_id,),
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as replay_spawn:
        await feat.restart_coordinator()

    replayed = await get_request(backend, request_id)
    assert replayed.status == "rejected"
    assert "already consumed" in replayed.status_reason
    replay_spawn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["completed", "rejected"])
async def test_consumed_restart_generation_cannot_be_replayed_from_terminal_status(
    tmp_path,
    terminal_status,
):
    """Editing restart_requests cannot reactivate a consumed host mutation."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="single-use restart authority")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        return_value=MagicMock(),
    ):
        first = await feat.restart_coordinator()
    assert first.data["executed"] == [{"request_id": request_id}]
    assert await update_status(
        backend,
        request_id,
        status=terminal_status,
        status_reason="terminal for replay test",
        completed_at=datetime.now(timezone.utc).isoformat(),
        expected_current_status="executing",
    )

    # This is the review's raw-store attack: only the request row is writable;
    # the separate lifecycle-consumption ledger remains authoritative.
    await backend.execute(
        "UPDATE restart_requests SET status = 'pending', completed_at = NULL "
        "WHERE id = ?",
        (request_id,),
    )

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as replay_spawn:
        await feat.restart_coordinator()

    replayed = await get_request(backend, request_id)
    assert replayed.status == "rejected"
    assert "already consumed" in replayed.status_reason
    replay_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_interrupted_update_reset_cannot_reseal_consumed_terminal_authority(
    tmp_path,
):
    """Bootstrap recovery trusts its retry ledger, never a rewritten row."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="terminal reset replay")
    request_id = created.data["request"]["id"]
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        return_value=MagicMock(),
    ):
        first = await feat.restart_coordinator()
    assert first.data["executed"] == [{"request_id": request_id}]
    assert await update_status(
        backend,
        request_id,
        status="completed",
        status_reason="completed before forged interrupted update",
        completed_at=datetime.now(timezone.utc).isoformat(),
        expected_current_status="executing",
    )

    await backend.execute(
        "UPDATE restart_requests SET status = 'updating', completed_at = NULL "
        "WHERE id = ?",
        (request_id,),
    )
    await feat._reset_interrupted_updates()

    replayed = await get_request(backend, request_id)
    assert replayed is not None
    assert replayed.status == "rejected"
    assert "no durable retry authority" in replayed.status_reason
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as replay_spawn:
        await feat.restart_coordinator()
    replay_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_canceled_restart_generation_cannot_be_replayed(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="cancel consumes authority")
    request_id = created.data["request"]["id"]
    canceled = await feat.cancel_restart_request(request_id=request_id)
    assert canceled.data["canceled"] is True

    await backend.execute(
        "UPDATE restart_requests SET status = 'pending', completed_at = NULL "
        "WHERE id = ?",
        (request_id,),
    )
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as replay_spawn:
        await feat.restart_coordinator()

    replayed = await get_request(backend, request_id)
    assert replayed.status == "rejected"
    assert "already consumed" in replayed.status_reason
    replay_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_terminalization_revokes_issued_generation_after_evidence_swap(tmp_path):
    """Terminal state consumes the issued generation, never mutable evidence."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="swap generation before cancel")
    request_id = created.data["request"]["id"]
    original = await get_request(backend, request_id)
    assert original is not None

    tampered = json.loads(original.authority_evidence)
    tampered["lifecycle_generation"] = "f" * 32
    await backend.execute(
        "UPDATE restart_requests SET authority_evidence = ? WHERE id = ?",
        (json.dumps(tampered), request_id),
    )
    canceled = await feat.cancel_restart_request(request_id=request_id)
    assert canceled.data["canceled"] is True

    await backend.execute(
        "UPDATE restart_requests SET status = 'pending', completed_at = NULL, "
        "authority_evidence = ?, authority_signature = ? WHERE id = ?",
        (original.authority_evidence, original.authority_signature, request_id),
    )
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as replay_spawn:
        await feat.restart_coordinator()

    replayed = await get_request(backend, request_id)
    assert replayed is not None
    assert replayed.status == "rejected"
    assert "already consumed" in replayed.status_reason
    replay_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_cancel_revokes_claimed_update_retry_permission(tmp_path):
    """A canceled claimed row cannot borrow its former recovery grant."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="cancel claimed update")
    request_id = created.data["request"]["id"]
    current = await get_request(backend, request_id)
    assert (
        await claim_request_for_execution(
            backend,
            current,
            status="updating",
            status_reason="claimed before cancellation",
        )
        == "claimed"
    )
    permissions = await backend.fetchall(
        "SELECT request_id FROM restart_authority_retry_permissions "
        "WHERE request_id = ?",
        (request_id,),
    )
    assert permissions == [(request_id,)]

    # Reproduce the raw-row rollback from the review: cancellation must still
    # revoke the independent grant even though the generation was consumed.
    await backend.execute(
        "UPDATE restart_requests SET status = 'pending' WHERE id = ?",
        (request_id,),
    )
    canceled = await feat.cancel_restart_request(request_id=request_id)
    assert canceled.data["canceled"] is True
    assert await backend.fetchall(
        "SELECT request_id FROM restart_authority_retry_permissions "
        "WHERE request_id = ?",
        (request_id,),
    ) == []

    await backend.execute(
        "UPDATE restart_requests SET status = 'updating', completed_at = NULL "
        "WHERE id = ?",
        (request_id,),
    )
    await feat._reset_interrupted_updates()
    replayed = await get_request(backend, request_id)
    assert replayed.status == "rejected"
    assert "no durable retry authority" in replayed.status_reason


@pytest.mark.asyncio
async def test_malformed_signature_rejects_row_and_continues_scan(tmp_path):
    """Hostile signature bytes cannot wedge later coordinator candidates."""

    feat, backend = await _make_feature(tmp_path)
    malformed = await feat.request_restart(
        reason="malformed first candidate",
        urgency="critical",
    )
    later = await feat.request_restart(
        reason="later candidate must still be inspected",
        urgency="low",
        policy="manual_only",
    )
    malformed_id = malformed.data["request"]["id"]
    later_id = later.data["request"]["id"]
    await backend.execute(
        "UPDATE restart_requests SET authority_signature = ? WHERE id = ?",
        ("é" * 64, malformed_id),
    )

    result = await feat.restart_coordinator()

    rejected = await get_request(backend, malformed_id)
    untouched = await get_request(backend, later_id)
    assert rejected.status == "rejected"
    assert "signature is malformed" in rejected.status_reason
    assert untouched.status == "pending"
    assert result.status is ToolResultStatus.OK
    assert [item["request_id"] for item in result.data["deferred"]] == [later_id]


@pytest.mark.asyncio
async def test_malformed_unicode_evidence_rejects_row_and_continues_scan(tmp_path):
    """An unpaired surrogate cannot wedge later coordinator candidates."""

    feat, backend = await _make_feature(tmp_path)
    malformed = await feat.request_restart(
        reason="malformed Unicode candidate",
        urgency="critical",
    )
    later = await feat.request_restart(
        reason="later candidate must still be inspected",
        urgency="low",
        policy="manual_only",
    )
    malformed_id = malformed.data["request"]["id"]
    later_id = later.data["request"]["id"]
    row = await get_request(backend, malformed_id)
    document = json.loads(row.authority_evidence)
    document["unused"] = "\ud800"
    await backend.execute(
        "UPDATE restart_requests SET authority_evidence = ?, "
        "authority_signature = ? WHERE id = ?",
        (json.dumps(document), "0" * 64, malformed_id),
    )

    result = await feat.restart_coordinator()

    rejected = await get_request(backend, malformed_id)
    untouched = await get_request(backend, later_id)
    assert rejected.status == "rejected"
    assert "not valid UTF-8" in rejected.status_reason
    assert untouched.status == "pending"
    assert result.status is ToolResultStatus.OK
    assert [item["request_id"] for item in result.data["deferred"]] == [later_id]


@pytest.mark.asyncio
async def test_non_object_authority_evidence_rejects_row_and_continues_scan(tmp_path):
    """Valid JSON of the wrong shape cannot wedge coordinator polling."""

    feat, backend = await _make_feature(tmp_path)
    malformed = await feat.request_restart(
        reason="non-object first candidate",
        urgency="critical",
    )
    later = await feat.request_restart(
        reason="later candidate must still be inspected",
        urgency="low",
        policy="manual_only",
    )
    malformed_id = malformed.data["request"]["id"]
    later_id = later.data["request"]["id"]
    await backend.execute(
        "UPDATE restart_requests SET authority_evidence = ?, "
        "authority_signature = ? WHERE id = ?",
        ("[]", "0" * 64, malformed_id),
    )

    result = await feat.restart_coordinator()

    rejected = await get_request(backend, malformed_id)
    untouched = await get_request(backend, later_id)
    assert rejected.status == "rejected"
    assert "evidence is not an object" in rejected.status_reason
    assert untouched.status == "pending"
    assert result.status is ToolResultStatus.OK
    assert [item["request_id"] for item in result.data["deferred"]] == [later_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamp_field", ["requested_at", "first_blocked_at"])
async def test_executor_rejects_tampered_safety_clock(
    tmp_path,
    timestamp_field,
):
    """Row aging cannot release a busy-host gate outside the signed seam."""

    feat, backend = await _make_feature(tmp_path)
    feat.agent._active_request_ids.add("busy-turn")
    created = await feat.request_restart(
        reason="signed safety clock",
        policy=(
            "allow_busy_after_timeout"
            if timestamp_field == "requested_at"
            else "idle_agents_only"
        ),
    )
    request_id = created.data["request"]["id"]
    aged = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    await backend.execute(
        f"UPDATE restart_requests SET {timestamp_field} = ? WHERE id = ?",
        (aged, request_id),
    )

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "do not match signed authority bounds" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_rejects_authority_revoked_by_sovereign_key_rotation(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="revoke before poll")
    request_id = created.data["request"]["id"]
    monkeypatch.setenv("KESTREL_API_KEY", "rotated-sovereign-key")

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_terminalizes_a_missing_authority_issuance(tmp_path):
    """A valid seal without its independent issuance must not retry forever."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="lose issuance before poll")
    request_id = created.data["request"]["id"]
    await backend.execute(
        "DELETE FROM restart_authority_issuances WHERE request_id = ?",
        (request_id,),
    )

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "issuance" in row.status_reason
    assert result.data["deferred"] == []
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_rejects_whitespace_only_sovereign_key_rotation(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="revoke with significant whitespace")
    request_id = created.data["request"]["id"]
    monkeypatch.setenv("KESTREL_API_KEY", "restart-authority-test-key ")

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_reverifies_after_awaited_safety_check(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="rotate during safety")
    request_id = created.data["request"]["id"]

    async def rotate_key_during_safety(req, *, settle=None):
        monkeypatch.setenv("KESTREL_API_KEY", "rotated-during-safety")
        return req, {"safe": True, "reason": "fleet idle"}

    feat._evaluate_and_track_safety = rotate_key_during_safety
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    mock_spawn.assert_not_called()
    events = await feat.list_restart_status_events()
    assert all(
        event["state"] != "executing"
        for event in events.data["events"]
        if event["request_id"] == request_id
    )


@pytest.mark.asyncio
async def test_executor_defers_when_safety_state_is_resealed_during_check(
    tmp_path,
):
    """A valid newer seal invalidates the stale safety observation."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="reseal during safety")
    request_id = created.data["request"]["id"]

    async def reseal_during_safety(req, *, settle=None):
        refreshed = await mark_deferral_started(
            backend,
            req.id,
            expected_current_status=req.status,
            blocked_at="2026-08-30T00:00:00+00:00",
        )
        assert refreshed is not None
        assert refreshed.authority_signature != req.authority_signature
        return req, {"safe": True, "reason": "stale fleet-idle observation"}

    feat._evaluate_and_track_safety = reseal_during_safety
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert row.first_blocked_at == "2026-08-30T00:00:00+00:00"
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_authority_recheck_rejects_a_valid_but_stale_seal(tmp_path):
    """The verifier compares the caller snapshot with the durable version."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="direct stale-seal check")
    stale = await get_request(backend, created.data["request"]["id"])
    refreshed = await mark_deferral_started(
        backend,
        stale.id,
        expected_current_status="pending",
        blocked_at="2026-08-30T00:00:00+00:00",
    )
    assert refreshed.authority_signature != stale.authority_signature

    stop = await feat._reject_invalid_authority(
        stale,
        expected_current_status="pending",
    )

    assert stop is True
    assert (await get_request(backend, stale.id)).status == "pending"


@pytest.mark.asyncio
async def test_execution_transition_is_bound_to_reverified_safety_seal(
    tmp_path,
):
    """A reseal after re-verification still loses the execution CAS."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="reseal after verification")
    request_id = created.data["request"]["id"]
    original_reject = feat._reject_invalid_authority
    successful_checks = 0

    async def reseal_after_second_check(req, *, expected_current_status):
        nonlocal successful_checks
        stop = await original_reject(
            req,
            expected_current_status=expected_current_status,
        )
        if not stop:
            successful_checks += 1
            if successful_checks == 2:
                refreshed = await mark_deferral_started(
                    backend,
                    req.id,
                    expected_current_status=expected_current_status,
                    blocked_at="2026-08-30T00:00:01+00:00",
                )
                assert refreshed is not None
                assert refreshed.authority_signature != req.authority_signature
        return stop

    feat._reject_invalid_authority = reseal_after_second_check
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert row.first_blocked_at == "2026-08-30T00:00:01+00:00"
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_reverifies_at_restart_boundary(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="rotate at execution boundary")
    request_id = created.data["request"]["id"]
    original_emit = feat._emit_status_event

    async def rotate_after_execution_transition(req, *, state, **kwargs):
        await original_emit(req, state=state, **kwargs)
        if state == "executing":
            monkeypatch.setenv("KESTREL_API_KEY", "rotated-before-spawn")

    feat._emit_status_event = rotate_after_execution_transition
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_reverifies_at_update_mutation_boundary(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="rotate before update",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=_git_checkout(tmp_path),
    )
    request_id = created.data["request"]["id"]
    original_emit = feat._emit_status_event

    async def rotate_after_updating_transition(req, *, state, **kwargs):
        await original_emit(req, state=state, **kwargs)
        if state == "updating":
            monkeypatch.setenv("KESTREL_API_KEY", "rotated-before-update")

    feat._emit_status_event = rotate_after_updating_transition
    with patch.object(
        RestartCoordinatorFeature, "_run_update",
    ) as run_update, patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    run_update.assert_not_called()
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_rejects_rotated_authority_before_post_update_safety_write(
    tmp_path,
    monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="rotate after update",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=_git_checkout(tmp_path),
    )
    request_id = created.data["request"]["id"]

    async def rotate_during_update(_req, _profile):
        monkeypatch.setenv("KESTREL_API_KEY", "rotated-after-update")
        feat.agent._active_request_ids.add("became-busy")
        return {
            "ok": True,
            "failed_step": None,
            "steps": [],
            "resolved_ref": "",
            "migration": {"ran": False},
        }

    feat._run_update = rotate_during_update
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "signature verification failed" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_post_update_deferral_recovers_when_authority_rotates_during_safety(
    tmp_path,
    monkeypatch,
):
    """A failed deferral CAS must not strand an update request as active."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="rotate during post-update safety",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=_git_checkout(tmp_path),
    )
    request_id = created.data["request"]["id"]

    async def successful_update(_req, _profile):
        return {
            "ok": True,
            "failed_step": None,
            "steps": [],
            "resolved_ref": "deadbeef",
            "migration": {"ran": False},
        }

    safety_checks = 0

    async def rotate_during_post_update_safety(req, *, settle=None):
        nonlocal safety_checks
        safety_checks += 1
        if safety_checks == 1:
            return req, {"safe": True, "reason": "fleet initially idle"}
        monkeypatch.setenv("KESTREL_API_KEY", "rotated-during-post-update-safety")
        return req, {
            "safe": False,
            "reason": "agent became busy",
            "deferable": True,
        }

    feat._run_update = successful_update
    feat._evaluate_and_track_safety = rotate_during_post_update_safety
    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "authority revoked" in row.status_reason
    assert "post-update safety deferral" in row.status_reason
    mock_spawn.assert_not_called()


@pytest.mark.asyncio
async def test_executor_never_runs_manual_only_policy(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    await feat.request_restart(reason="r", policy="manual_only")
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()
    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    assert "manual_only" in result.data["deferred"][0]["reason"]


@pytest.mark.asyncio
async def test_executor_processes_higher_urgency_first(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    low = await feat.request_restart(reason="lo", urgency="low")
    high = await feat.request_restart(reason="hi", urgency="critical")
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()
    # Only the highest-urgency one is dispatched per poll.
    assert len(result.data["executed"]) == 1
    assert (
        result.data["executed"][0]["request_id"]
        == high.data["request"]["id"]
    )
    # Low-urgency one is still pending for the next poll.
    rows = await list_requests(backend, status="pending")
    assert len(rows) == 1
    assert rows[0].id == low.data["request"]["id"]


@pytest.mark.asyncio
async def test_executor_recovers_on_spawn_failure(tmp_path):
    """If the detached subprocess spawn raises, the row must move
    back from executing to pending so the next poll retries —
    not be left stuck in executing forever.
    """
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]
    original = await get_request(backend, req_id)
    original_generation = json.loads(original.authority_evidence)[
        "lifecycle_generation"
    ]

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        side_effect=OSError("kestrel binary missing"),
    ):
        await feat.restart_coordinator()

    row = await get_request(backend, req_id)
    assert row.status == "pending"
    assert "spawn failed" in row.status_reason
    assert (
        json.loads(row.authority_evidence)["lifecycle_generation"]
        != original_generation
    )

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        return_value=MagicMock(),
    ):
        retried = await feat.restart_coordinator()
    assert retried.data["executed"] == [{"request_id": req_id}]


@pytest.mark.asyncio
async def test_spawn_failure_terminally_rejects_authority_revoked_in_flight(
    tmp_path,
    monkeypatch,
):
    """A revoked claimed request cannot remain permanently ``executing``."""

    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="revoke during spawn")
    req_id = created.data["request"]["id"]

    def revoke_then_fail():
        monkeypatch.setenv("KESTREL_API_KEY", "rotated-during-spawn")
        raise OSError("kestrel binary missing")

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        side_effect=revoke_then_fail,
    ):
        await feat.restart_coordinator()

    row = await get_request(backend, req_id)
    assert row.status == "rejected"
    assert "authority revoked" in row.status_reason
    assert "spawn failed" in row.status_reason


# ---------------------------------------------------------------------------
# Post-restart wakeup sweep
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_restart_sweep_marks_completed_and_emits_signal(tmp_path):
    """A fresh feature constructed after restart must mark any
    ``executing`` row owned by this agent as ``completed`` and emit
    one ``restart.completed`` COGNITION signal so the requesting
    agent wakes.
    """
    backend = await _backend(tmp_path)
    # Pre-seed an executing row as if a prior poll spawned the
    # subprocess that took us down and brought us back up.
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    dispatcher = _CapturingDispatcher()
    registry = _StubRegistry()
    agent = _make_agent(backend, dispatcher=dispatcher, registry=registry)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    await feat.on_agent_ready()  # post-restart wake fires once the agent is ready

    row = await get_request(backend, req.id)
    assert row.status == "completed"
    assert len(dispatcher.signals) == 1
    sig = dispatcher.signals[0]
    assert sig.payload["request_id"] == req.id
    assert sig.payload["reason"] == "pre-restart"
    assert sig.source == "restart.completed"


@pytest.mark.asyncio
async def test_post_restart_sweep_only_touches_this_agents_rows(tmp_path):
    """Multi-agent: the sweep must NOT mark another agent's
    in-flight executing row as completed.
    """
    backend = await _backend(tmp_path)
    other = await insert_request(
        backend, requested_by_agent="did:test:other", reason="other",
    )
    await update_status(
        backend, other.id, status="executing",
        expected_current_status="pending",
    )

    agent = _make_agent(backend, did="did:test:agent")
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    await feat.on_agent_ready()  # sweep runs but must not touch another agent's row

    row = await get_request(backend, other.id)
    assert row.status == "executing"


@pytest.mark.asyncio
async def test_update_status_race_only_winner_returns_true(tmp_path):
    """Two coordinators both call UPDATE ... WHERE status='pending';
    only the row whose pre-image actually matched updated, so only
    that caller must observe True. The pre-codex-P1 fix returned
    True for both because the int rowcount was misinterpreted as
    "no cursor" and a fallback SELECT was used.
    """
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="a", reason="r",
    )
    # First update wins.
    a_ok = await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    # Second update sees status already executing — must NOT update.
    b_ok = await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    assert a_ok is True
    assert b_ok is False


@pytest.mark.asyncio
async def test_executor_defers_when_no_introspection_surface(tmp_path):
    """If the agent doesn't expose ANY in-flight surface, the
    safety check must conservatively report busy. Pre-codex-P1-fix
    the absence of introspection was treated as "idle", which
    defeated the idle_agents_only policy on production agents.
    """
    backend = await _backend(tmp_path)
    raw_storage = SimpleNamespace(db=backend)
    bare_agent = SimpleNamespace(
        did="did:test:agent",
        agent_id="did:test:agent",
        _raw_storage=raw_storage,
        storage=None,
        dispatcher=None,
        signal_registry=None,
        features={"RestartCoordinatorFeature": True},
    )
    feat = RestartCoordinatorFeature(bare_agent)
    await feat.initialize()
    await feat.request_restart(reason="r")
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()
    assert mock_spawn.call_count == 0
    assert len(result.data["deferred"]) == 1
    assert "no idleness" in result.data["deferred"][0]["reason"]


@pytest.mark.asyncio
async def test_post_restart_sweep_retries_when_dispatcher_raises(tmp_path):
    """If the dispatcher is present but ``enqueue_signal`` raises, the restart
    is still terminalized (it provably happened) but the wake stays UNDELIVERED
    (wake_delivered=0) so a future sweep retries it (#1819; pre-#1819 the row
    stayed executing).
    """
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="r",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    class _BrokenDispatcher:
        def enqueue_signal(self, signal):
            raise RuntimeError("dispatcher down")

    agent = _make_agent(backend, dispatcher=_BrokenDispatcher())
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    await feat.on_agent_ready()  # terminalizes, then the broken dispatcher fails the wake

    row = await get_request(backend, req.id)
    assert row.status == "completed"        # restart finished
    assert row.wake_delivered is False      # wake undelivered → retried later


@pytest.mark.asyncio
async def test_wake_not_delivered_when_terminalize_write_does_not_land(tmp_path):
    """A completion wake must NEVER be delivered against a row still
    ``executing`` in the DB (#1801).

    The #1819 sweep terminalizes the row to ``completed`` BEFORE dispatching
    the wake, but the ``expected_current_status="executing"`` guard can fail
    to land that write (a concurrent ``on_agent_ready`` / cron-tick sweep
    already terminalized it). When the durable write does not land and the
    row is not genuinely ``completed``, the sweep must NOT fire a
    ``restart.completed`` wake — otherwise chat sees a completion while
    ``list_restart_requests`` still reports ``executing`` with no
    ``completed`` status event (the exact inconsistency in #1801).
    """
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    dispatcher = _CapturingDispatcher()
    registry = _StubRegistry()
    agent = _make_agent(backend, dispatcher=dispatcher, registry=registry)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()

    # Model the lost race: the durable executing → completed write does not
    # land and leaves the row untouched (still executing).
    async def _write_does_not_land(*args, **kwargs):
        return False

    with patch(
        "kestrel_sovereign.features.restart_coordinator.feature.update_status",
        _write_does_not_land,
    ):
        await feat.on_agent_ready()

    # No phantom completion wake while the durable row stays executing.
    assert dispatcher.signals == []
    row = await get_request(backend, req.id)
    assert row.status == "executing"
    assert row.completed_at is None


# ---------------------------------------------------------------------------
# Post-restart wake reaches the REAL durable/resumption path (#1796)
# ---------------------------------------------------------------------------


class _RealDispatchAgent(TurnLifecycleMixin, OrchestratorEngineMixin):
    """Minimal agent wired to a REAL SignalDispatcher so a swept
    ``restart.completed`` signal travels the same pipeline every other
    COGNITION signal uses — registry validation → dispatch → the agent's
    ``process_input`` (the resuming turn) — instead of being captured by
    a stub (#1796).
    """

    def __init__(self, backend, did="did:test:agent"):
        self.did = did
        self.agent_id = did
        self._raw_storage = SimpleNamespace(db=backend)
        self.storage = None
        self.signal_registry = None  # set after the feature registers
        self.dispatcher = None       # set by the test wiring
        self._active_request_ids = set()
        self._background_tasks = set()
        self.features = {"RestartCoordinatorFeature": True}
        self.background_tasks: list[asyncio.Task] = []
        self.process_input_calls: list[str] = []
        # Session ids the wake turns were dispatched into (#1809) — parallel
        # to process_input_calls. A wake with no origin session gets a fresh
        # one minted by the dispatcher (#3429), never None.
        self.process_input_sessions: list = []
        # When set, process_input raises to model a wake that failed
        # inside the resuming turn (dispatcher records Status.FAILED).
        self.process_input_should_raise = False
        # Optional one-shot continuation used by the #2928 regression: a
        # restart.completed cognition turn can file the next restart request.
        self.restart_request_reason = None
        self.restart_feature = None
        self.hooks_manager = _AllowingHooksManager()

    async def process_input(self, prompt: str, session_id=None):
        async with self._turn_lifecycle():
            self._active_session_id = session_id
            if self.process_input_should_raise:
                raise RuntimeError("simulated cognition failure")
            self.process_input_calls.append(prompt)
            self.process_input_sessions.append(session_id)
            reason = self.restart_request_reason
            self.restart_request_reason = None
            if reason is not None:
                assert self.restart_feature is not None
                await self.restart_feature.request_restart(reason=reason)
            return "resumed"

    def _track_background_task(self, coro, *, name: str, admission=None):
        from kestrel_sovereign._async_ownership import create_owned_task
        task = create_owned_task(coro, name=name, admission=admission)
        self.background_tasks.append(task)
        return task

    async def drain_background_tasks(self):
        """Await every supervised task (dispatch, ack supervisor, and the
        signal_log writes they spawn) until the queue is quiescent."""
        while True:
            pending = [t for t in self.background_tasks if not t.done()]
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    async def shutdown(self):
        """Mirror the production ordering: tasks first, storage second."""
        tasks = set(self.background_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._raw_storage.db.close()


async def _real_dispatch_feature(tmp_path, **kwargs):
    """Build a RestartCoordinatorFeature wired to a real SignalDispatcher.

    Returns ``(feature, backend, agent)``. The feature's ``initialize``
    registers the ``restart.completed`` source into the same registry the
    dispatcher routes against, so the post-restart sweep's wake is
    delivered for real.
    """
    backend = await _backend(tmp_path)
    agent = _RealDispatchAgent(backend, **kwargs)
    result = await _wire_real_dispatch_feature(agent, backend)
    _real_dispatch_lifecycles.append((result[0], agent))
    return result


async def _wire_real_dispatch_feature(agent, backend):
    from kestrel_sovereign.signals import (
        OrderedLockManager,
        SignalDispatcher,
        SignalLogStore,
        SourceRegistry,
    )

    store = SignalLogStore(backend)
    await store.initialize()
    registry = SourceRegistry()
    locks = OrderedLockManager()
    agent._lock_manager = locks
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=registry,
        lock_manager=locks,
        store=store,
    )
    agent.signal_registry = registry
    agent.dispatcher = dispatcher
    await dispatcher.initialize_durable_delivery()

    feat = RestartCoordinatorFeature(agent)
    agent.restart_feature = feat
    return feat, backend, agent


@pytest.mark.asyncio
async def test_post_restart_wake_reaches_process_input_and_then_completes(
    tmp_path,
):
    """The swept ``restart.completed`` wake must reach the agent's
    ``process_input`` (the real resumption path). The row is terminalized to
    ``completed`` up front (#1819), and ``wake_delivered`` flips only once that
    dispatch lands Status.OK — not merely because ``enqueue_signal`` returned.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    await feat.initialize()
    wake_tasks = await feat.on_agent_ready()
    # The restart is terminalized immediately (it provably happened); the wake
    # runs as a supervised background task, so wake_delivered is still 0.
    row_mid = await get_request(backend, req.id)
    assert row_mid.status == "completed"
    assert row_mid.wake_delivered is False

    assert len(wake_tasks) == 1
    await asyncio.gather(*wake_tasks)

    # The wake reached the agent's resuming turn...
    assert len(agent.process_input_calls) == 1
    assert req.id in agent.process_input_calls[0]
    # ...and ONLY THEN was the wake flagged delivered.
    row = await get_request(backend, req.id)
    assert row.status == "completed"
    assert row.wake_delivered is True


@pytest.mark.asyncio
async def test_post_restart_wake_failure_leaves_row_retryable(tmp_path):
    """If the wake's resuming turn fails (dispatch returns FAILED), the restart
    is still terminalized (it provably happened) but ``wake_delivered`` stays 0
    so a later sweep retries the wake (#1819; pre-#1819 the row stayed
    executing).
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    agent.process_input_should_raise = True
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    await feat.initialize()
    wake_tasks = await feat.on_agent_ready()
    assert len(wake_tasks) == 1
    await asyncio.gather(*wake_tasks)

    row = await get_request(backend, req.id)
    assert row.status == "completed"        # restart finished
    assert row.wake_delivered is False      # wake failed → retried later


@pytest.mark.asyncio
async def test_post_restart_wake_renders_only_its_own_request(tmp_path):
    """The wake turn is about one restart (#4607).

    Its prompt carries that request and names the by-id lookup for the full
    row. It never carries the agent's history, which on a long-lived agent is
    hundreds of heavy rows: listing them is what blew the context budget.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    history = await _seed_restart_rows(
        backend, agent="did:test:agent", count=200, tag="history",
    )
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    await feat.initialize()
    wake_tasks = await feat.on_agent_ready()
    assert len(wake_tasks) == 1
    await asyncio.gather(*wake_tasks)

    (prompt,) = agent.process_input_calls
    assert req.id in prompt
    assert "pre-restart" in prompt
    assert f"get_restart_request` with request_id `{req.id}`" in prompt
    assert [rid for rid in history if rid in prompt] == []
    assert "x" * 100 not in prompt


@pytest.mark.asyncio
async def test_real_dispatch_shutdown_closes_database_worker_before_loop_teardown(
    tmp_path,
):
    """Wake tasks finish before the agent releases its SQLite connection."""
    feat, backend, _agent = await _real_dispatch_feature(tmp_path)
    connection = backend._backend._connection
    assert connection is not None and _sqlite_worker_is_alive(connection)

    await feat.initialize()
    await feat.shutdown()
    await _agent.shutdown()

    assert backend._backend.is_connected is False
    assert not _sqlite_worker_is_alive(connection)


@pytest.mark.asyncio
async def test_restart_coordinator_cron_retries_undelivered_wake(tmp_path):
    """The ``restart_coordinator`` cron tick is the retry backstop: a
    ``completed`` row whose wake failed (wake_delivered=0) on the ready sweep
    must be re-woken on a later tick (without waiting for a full reboot), and
    once the resuming turn succeeds wake_delivered flips to 1 (#1796/#1819).
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    agent.process_input_should_raise = True
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    # Ready sweep: restart terminalizes, but the wake fails → undelivered.
    await feat.initialize()
    await feat.on_agent_ready()
    await agent.drain_background_tasks()
    row_after_first = await get_request(backend, req.id)
    assert row_after_first.status == "completed"
    assert row_after_first.wake_delivered is False
    assert agent.process_input_calls == []

    # The resuming turn now succeeds; a cron tick must re-wake and deliver.
    # Re-anchor the dispatcher's coalescing window to model the >30s gap
    # between the ready sweep and a production 1/min cron tick (a fast
    # in-test retry would otherwise coalesce against the failed wake).
    agent.dispatcher.notify_resume(60.0)
    agent.process_input_should_raise = False
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()

    assert len(agent.process_input_calls) == 1
    row_final = await get_request(backend, req.id)
    assert row_final.status == "completed"
    assert row_final.wake_delivered is True


@pytest.mark.asyncio
async def test_cron_does_not_complete_same_process_executing_row(tmp_path):
    """A row this SAME process just crossed to ``executing`` (the detached
    restart is still in flight, or failed to kill the parent) must NOT be
    falsely terminalized as ``completed`` by a later cron tick — the reap
    backstop only wakes rows left ``executing`` by a PRIOR process (#1796).

    Without the per-process boot stamp, the live-process cron reap would
    fire a ``restart.completed`` wake and complete a restart that never
    happened, masking a failed restart as success.
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _PROCESS_BOOT_ID,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    # The mock child never exits, so the dispatch watchdog would follow it
    # for its whole window before ``drain_background_tasks`` returns.
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    # First tick: cross the row to executing and (mock-)spawn the restart.
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()

    row = await get_request(backend, req_id)
    assert row.status == "executing"
    # The row carries THIS process's boot stamp — the restart is in flight.
    assert row.executing_boot_id == _PROCESS_BOOT_ID
    assert agent.process_input_calls == []

    # A later cron tick in the SAME process must NOT wake/complete it (the
    # detached restart has not replaced this process).
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()

    assert agent.process_input_calls == []
    row = await get_request(backend, req_id)
    assert row.status == "executing", (
        "a same-process in-flight restart must stay visibly executing, "
        f"not be falsely completed; got {row.status!r}"
    )


# ---------------------------------------------------------------------------
# update_then_restart — audited update-and-restart (#1539)
# ---------------------------------------------------------------------------


def _git_checkout(tmp_path):
    """Make ``tmp_path`` look like a git checkout for repo validation."""
    (tmp_path / ".git").mkdir(exist_ok=True)
    return str(tmp_path)


@pytest.mark.asyncio
async def test_request_update_then_restart_creates_row(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    result = await feat.request_restart(
        reason="ship merged fix",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=repo,
    )
    assert result.status is ToolResultStatus.OK
    req = result.data["request"]
    assert req["operation"] == "update_then_restart"
    assert req["update_profile"] == "sovereign_local_uv_sync"
    assert req["update_target_ref"] == "main"
    assert req["update_repo_path"] == repo
    # Persisted with the new fields intact.
    row = await get_request(backend, req["id"])
    assert row.operation == "update_then_restart"
    assert row.update_target_ref == "main"


@pytest.mark.asyncio
async def test_denied_update_request_never_inspects_checkout_paths(tmp_path):
    """An out-of-bounds path is refused before anything inspects it.

    Before #3339 the denied request omitted repo_path, because every
    non-sovereign request was denied; an omitted repo_path now means the
    default checkout, which is inside the agent bounds. The filesystem-oracle
    property is about a caller-chosen path, so the request names one.
    """
    feat, backend = await _make_feature(tmp_path)
    probe = str(tmp_path / "probe" / "does-this-exist")
    with (
        caller_context_scope(CallerContext.authenticated("oauth@example.test")),
        patch(
            "kestrel_sovereign.features.restart_coordinator.feature."
            "default_sovereign_repo_path"
        ) as default_path,
        patch(
            "kestrel_sovereign.features.restart_coordinator.feature."
            "repo_is_git_checkout"
        ) as inspect_checkout,
        patch(
            "kestrel_sovereign.features.restart_coordinator.feature."
            "_canonical_update_repo_path"
        ) as resolve_path,
    ):
        result = await feat.request_restart(
            reason="denied update",
            operation="update_then_restart",
            update_profile="sovereign_local_uv_sync",
            target_ref="main",
            repo_path=probe,
        )

    assert result.status is ToolResultStatus.ERROR
    assert result.data["authority"] == "required"
    assert result.data["exceeded_bound"] == "repo_path"
    assert probe not in result.error
    default_path.assert_not_called()
    inspect_checkout.assert_not_called()
    resolve_path.assert_not_called()
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_request_update_then_restart_rejects_unknown_profile(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    result = await feat.request_restart(
        reason="r",
        operation="update_then_restart",
        update_profile="rm_rf_everything",
        target_ref="main",
        repo_path=repo,
    )
    assert result.error is not None
    assert "update_profile" in result.error


@pytest.mark.asyncio
async def test_request_update_then_restart_rejects_bad_target_ref(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    # Missing ref.
    missing = await feat.request_restart(
        reason="r",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="",
        repo_path=repo,
    )
    assert missing.error is not None
    assert "target_ref" in missing.error
    # Option-injection-style ref must be rejected.
    crafted = await feat.request_restart(
        reason="r",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="--upload-pack=evil",
        repo_path=repo,
    )
    assert crafted.error is not None
    assert "target_ref" in crafted.error


@pytest.mark.asyncio
async def test_request_update_then_restart_rejects_non_git_repo(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(
        reason="r",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(tmp_path / "not-a-checkout"),
    )
    assert result.error is not None
    assert "repo_path" in result.error


@pytest.mark.asyncio
async def test_request_restart_rejects_unknown_operation(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="r", operation="nuke")
    assert result.error is not None
    assert "operation" in result.error


@pytest.mark.asyncio
async def test_list_and_cancel_update_then_restart(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    created = await feat.request_restart(
        reason="r",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="v1.2.3",
        repo_path=repo,
    )
    req_id = created.data["request"]["id"]
    listed = await feat.list_restart_requests()
    assert listed.data["count"] == 1
    assert listed.data["requests"][0]["operation"] == "update_then_restart"
    cancel = await feat.cancel_restart_request(req_id, reason="stand down")
    assert cancel.status is ToolResultStatus.OK
    row = await get_request(backend, req_id)
    assert row.status == "canceled"


@pytest.mark.asyncio
async def test_coordinator_rejects_unknown_profile_terminal(tmp_path):
    """A row carrying an unknown profile (inserted outside the tool's
    validation) must be terminally rejected by the coordinator, not
    retried forever or executed.
    """
    feat, backend = await _make_feature(tmp_path)
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="r",
        operation="update_then_restart",
        update_profile="bogus_profile",
        update_target_ref="main",
        update_repo_path=_git_checkout(tmp_path),
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()
    assert mock_spawn.call_count == 0
    row = await get_request(backend, req.id)
    assert row.status == "rejected"
    assert "unknown update profile" in row.status_reason


@pytest.mark.asyncio
async def test_coordinator_runs_update_then_spawns_restart(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    created = await feat.request_restart(
        reason="ship",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=repo,
    )
    req_id = created.data["request"]["id"]

    fake_update = {
        "ok": True,
        "profile": "sovereign_local_uv_sync",
        "repo_path": repo,
        "target_ref": "main",
        "resolved_ref": "abc1234",
        "steps": [],
        "migration": {"ran": False, "reason": "additive"},
        "failed_step": None,
    }

    async def _fake_run_update(self, req, profile):
        return fake_update

    with patch.object(
        RestartCoordinatorFeature, "_run_update", _fake_run_update,
    ), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 1
    assert result.data["executed"][0]["request_id"] == req_id
    row = await get_request(backend, req_id)
    assert row.status == "executing"
    # Update audit log persisted on the row.
    assert row.update_log_dict()["resolved_ref"] == "abc1234"


@pytest.mark.asyncio
async def test_coordinator_update_failure_leaves_retryable(tmp_path):
    """If the update fails before restart, the row must NOT restart and
    must be left retryable (back to pending) with a clear reason.
    """
    feat, backend = await _make_feature(tmp_path)
    repo = _git_checkout(tmp_path)
    created = await feat.request_restart(
        reason="ship",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=repo,
    )
    req_id = created.data["request"]["id"]

    async def _fake_run_update(self, req, profile):
        return {
            "ok": False,
            "profile": "sovereign_local_uv_sync",
            "repo_path": repo,
            "target_ref": "main",
            "resolved_ref": "",
            "steps": [{"step": "install", "ok": False}],
            "migration": {"ran": False, "reason": "additive"},
            "failed_step": "install",
        }

    with patch.object(
        RestartCoordinatorFeature, "_run_update", _fake_run_update,
    ), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        result = await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    row = await get_request(backend, req_id)
    assert row.status == "pending"
    assert "install" in row.status_reason
    assert row.update_log_dict()["failed_step"] == "install"
    assert len(result.data["deferred"]) == 1


@pytest.mark.asyncio
async def test_failed_update_with_rotated_authority_never_stays_updating(
    tmp_path, monkeypatch,
):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="failed update while key rotates",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=_git_checkout(tmp_path),
    )
    request_id = created.data["request"]["id"]

    async def failed_after_rotation(_req, _profile):
        monkeypatch.setenv("KESTREL_API_KEY", "rotated-during-failed-update")
        return {
            "ok": False,
            "failed_step": "install",
            "steps": [],
            "resolved_ref": "",
            "migration": {"ran": False},
        }

    feat._run_update = failed_after_rotation
    await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "authority revoked during failed update" in row.status_reason


@pytest.mark.asyncio
async def test_failed_update_emits_each_lifecycle_transition_once(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    await feat.request_restart(
        reason="failed update has one recovery event",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=_git_checkout(tmp_path),
    )

    async def failed_update(_req, _profile):
        return {
            "ok": False,
            "failed_step": "install",
            "steps": [],
            "resolved_ref": "",
            "migration": {"ran": False},
        }

    feat._run_update = failed_update
    await feat.restart_coordinator()

    assert [
        event["status"] for event in _restart_status_events(captured)
    ] == ["pending", "updating", "pending"]


#: The commit a faked fetch "lands", for tests that fake every step.
_FAKE_FETCHED = "c" * 40


async def _fake_pin(self, repo_path):
    return {
        "step": "pin_fetched_commit",
        "argv": ["git", "-C", repo_path, "rev-parse", "--verify", "FETCH_HEAD^{commit}"],
        "returncode": 0,
        "ok": True,
        "stdout_tail": _FAKE_FETCHED,
        "stderr_tail": "",
    }


@pytest.mark.asyncio
async def test_run_update_records_steps_and_resolved_ref(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    profile = get_update_profile("sovereign_local_uv_sync")
    # A real row: the adoption checks are recorded on it before the update
    # may proceed (#3522).
    row = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="update",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(tmp_path),
        update_target_ref="main",
        update_allow_migrations=False,
    )

    async def _fake_step(self, step):
        out = "deadbeef" if step.name == "resolve_ref" else ""
        return {
            "step": step.name,
            "argv": list(step.argv),
            "returncode": 0,
            "ok": True,
            "stdout_tail": out,
            "stderr_tail": "",
        }

    with patch.object(
        RestartCoordinatorFeature, "_run_update_step", _fake_step,
    ), patch.object(RestartCoordinatorFeature, "_pin_fetched_commit", _fake_pin):
        update = await feat._run_update(req, profile)

    assert update["ok"] is True
    assert update["resolved_ref"] == "deadbeef"
    assert {s["step"] for s in update["steps"]} >= {
        "fetch", "pin_fetched_commit", "checkout", "install", "resolve_ref",
    }
    # Every step after the fetch lands the pinned commit, never FETCH_HEAD.
    checkout = next(s for s in update["steps"] if s["step"] == "checkout")
    assert checkout["argv"][-2:] == ["--detach", _FAKE_FETCHED]
    assert update["migration"]["ran"] is False


@pytest.mark.asyncio
async def test_run_update_stops_at_first_failing_step(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    profile = get_update_profile("sovereign_local_uv_sync")
    # A real row: the adoption checks are recorded on it before the update
    # may proceed (#3522).
    row = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="update",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(tmp_path),
        update_target_ref="main",
        update_allow_migrations=False,
    )

    async def _fake_step(self, step):
        # The manifest preflight (present: the unit tier seeds a host
        # manifest) passes; checkout fails.
        ok = step.name in ("fetch", "feature_preflight")
        return {
            "step": step.name,
            "argv": list(step.argv),
            "returncode": 0 if ok else 1,
            "ok": ok,
            "stdout_tail": "",
            "stderr_tail": "boom" if not ok else "",
        }

    with patch.object(
        RestartCoordinatorFeature, "_run_update_step", _fake_step,
    ), patch.object(RestartCoordinatorFeature, "_pin_fetched_commit", _fake_pin):
        update = await feat._run_update(req, profile)

    assert update["ok"] is False
    assert update["failed_step"] == "checkout"
    # Stopped before install/resolve_ref ran.
    assert [s["step"] for s in update["steps"]] == [
        "fetch", "pin_fetched_commit", "feature_preflight", "checkout",
    ]


@pytest.mark.asyncio
async def test_a_refused_manifest_preflight_stops_the_update_before_the_checkout(
    tmp_path,
):
    """#3702: the preflight runs before anything lands, so a manifest window the
    fetched lock contradicts leaves the checkout and the venv as they were."""
    feat, backend = await _make_feature(tmp_path)
    profile = get_update_profile("sovereign_local_uv_sync")
    row = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="update",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(tmp_path),
        update_target_ref="main",
        update_allow_migrations=False,
    )

    async def _fake_step(self, step):
        ok = step.name != "feature_preflight"
        return {
            "step": step.name,
            "argv": list(step.argv),
            "returncode": 0 if ok else 1,
            "ok": ok,
            "stdout_tail": "",
            "stderr_tail": "" if ok else "contradicts core's uv.lock",
        }

    with patch.object(
        RestartCoordinatorFeature, "_run_update_step", _fake_step,
    ), patch.object(RestartCoordinatorFeature, "_pin_fetched_commit", _fake_pin):
        update = await feat._run_update(req, profile)

    assert update["ok"] is False
    assert update["failed_step"] == "feature_preflight"
    assert [s["step"] for s in update["steps"]] == [
        "fetch", "pin_fetched_commit", "feature_preflight",
    ]


@pytest.mark.asyncio
async def test_post_restart_sweep_signal_includes_update_metadata(tmp_path):
    """The completion signal for an update_then_restart row must carry
    operation + target ref + the resolved commit so the agent can verify
    it booted into the requested ref.
    """
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="merged fix",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        update_target_ref="main",
        update_repo_path=str(tmp_path),
    )
    await record_update_log(
        backend, req.id, json.dumps({"resolved_ref": "cafef00d"}),
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )

    dispatcher = _CapturingDispatcher()
    agent = _make_agent(backend, dispatcher=dispatcher)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    await feat.on_agent_ready()

    assert len(dispatcher.signals) == 1
    payload = dispatcher.signals[0].payload
    assert payload["operation"] == "update_then_restart"
    assert payload["target_ref"] == "main"
    assert payload["resolved_ref"] == "cafef00d"
    assert payload["update_profile"] == "sovereign_local_uv_sync"


def test_is_valid_target_ref_guards():
    assert is_valid_target_ref("main")
    assert is_valid_target_ref("v1.2.3")
    assert is_valid_target_ref("feature/foo-bar")
    assert is_valid_target_ref("a1b2c3d4")
    assert not is_valid_target_ref("")
    assert not is_valid_target_ref("--upload-pack=x")
    assert not is_valid_target_ref("a..b")
    assert not is_valid_target_ref("foo; rm -rf /")


# ---------------------------------------------------------------------------
# Real-git profile behaviour (#1539) — the update profile must actually
# advance a branch checkout, not silently no-op. This exercises the real
# fetch/checkout/resolve_ref steps (install is skipped — no `uv sync` in a
# unit test) against a local bare-remote + clone, the kestrel-talon
# test_git_worktree.py pattern.
# ---------------------------------------------------------------------------


def _git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=str(cwd), check=True, capture_output=True,
    )


def _head(repo):
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.mark.asyncio
async def test_profile_checkout_lands_on_fetched_branch_commit(tmp_path):
    """A named ``git checkout main`` after a fetch stays on the STALE
    local commit (fetch updates origin/main, not local main); the profile
    must instead land the working checkout on the freshly-fetched commit.
    This is the headline use case — update local checkout to a branch ref
    then restart — and is invisible to the fully-mocked unit tests.
    """
    if shutil.which("git") is None:
        pytest.skip("git not available")

    remote = tmp_path / "remote.git"
    remote.mkdir()
    _git(tmp_path, "init", "--bare", "-b", "main", str(remote))

    # Seed main with commit v1 and push.
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", str(remote), str(seed))
    (seed / "file.txt").write_text("v1")
    _git(seed, "add", "file.txt")
    _git(seed, "commit", "-m", "v1")
    _git(seed, "push", "origin", "main")

    # The local checkout the coordinator will update — currently at v1.
    work = tmp_path / "work"
    _git(tmp_path, "clone", str(remote), str(work))
    head_before = _head(work)

    # A new commit v2 lands on remote main AFTER the local checkout exists.
    (seed / "file.txt").write_text("v2")
    _git(seed, "add", "file.txt")
    _git(seed, "commit", "-m", "v2")
    _git(seed, "push", "origin", "main")
    remote_head = _head(seed)
    assert remote_head != head_before

    feat, _ = await _make_feature(tmp_path)
    profile = get_update_profile("sovereign_local_uv_sync")
    steps = profile.build_steps(
        repo_path=str(work), target_ref="main", allow_migrations=False,
    )
    # Not `uv sync` or a real `kestrel feature sync` in a unit test. The
    # suite's project directory carries a host manifest, so the profile
    # includes the preflight and sync steps; the helper skips both.
    outcomes = await _run_profile_git_steps(feat, steps, work)
    for name, outcome in outcomes.items():
        assert outcome["ok"], f"step {name!r} failed: {outcome}"

    head_after = _head(work)
    assert head_after == remote_head, (
        "checkout must land on the fetched commit; a named branch "
        "checkout would have left it at the stale local commit"
    )
    assert head_after != head_before


@pytest.mark.asyncio
async def test_boot_resets_interrupted_updating_row(tmp_path):
    """A row left in ``updating`` by a host that went down mid-update must
    be reset to ``pending`` for retry on the next boot — NOT reported as a
    completed restart (no restart.completed signal), since the update
    never finished and we never restarted into the new code.
    """
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="merged fix",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        update_target_ref="main",
        update_repo_path=str(tmp_path),
    )
    assert await claim_request_for_execution(
        backend,
        req,
        status="updating",
        status_reason="running update profile before restart",
    ) == "claimed"

    dispatcher = _CapturingDispatcher()
    agent = _make_agent(backend, dispatcher=dispatcher)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()

    row = await get_request(backend, req.id)
    assert row.status == "pending", (
        f"interrupted update must be retryable; got {row.status!r}"
    )
    assert "mid-update" in row.status_reason
    # No completion signal — nothing actually restarted.
    assert dispatcher.signals == []


@pytest.mark.asyncio
async def test_signal_source_registered_idempotent(tmp_path):
    """A second feature init must not double-register the signal
    source. The registry uses ``get`` to short-circuit.
    """
    backend = await _backend(tmp_path)
    registry = _StubRegistry()
    agent = _make_agent(backend, registry=registry)
    feat1 = RestartCoordinatorFeature(agent)
    await feat1.initialize()
    assert "restart.completed" in registry.by_name
    # Second init in the same process — no duplicate, no warning.
    feat2 = RestartCoordinatorFeature(agent)
    await feat2.initialize()
    # Still exactly one registration.
    assert len(registry.registered) == 1


# ---------------------------------------------------------------------------
# Chat-visible restart_status events (#1551)
# ---------------------------------------------------------------------------


def _attach_emit_capture(feat) -> list:
    """Give the feature's agent a capturing ``emit_event`` and return the
    list it records ``(event_type, payload)`` tuples into.
    """
    captured: list = []

    async def _emit(event_type, data):
        captured.append((event_type, data))

    feat.agent.emit_event = _emit
    return captured


def _restart_status_events(captured) -> list:
    return [d for (t, d) in captured if t == "restart_status"]


@pytest.mark.asyncio
async def test_request_restart_emits_pending_status_event(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    result = await feat.request_restart(reason="kestrel.toml change landed")
    req_id = result.data["request"]["id"]

    events = _restart_status_events(captured)
    assert len(events) == 1
    ev = events[0]
    assert ev["request_id"] == req_id
    assert ev["status"] == "pending"
    assert ev["operation"] == "restart_only"
    assert ev["requested_by_agent"] == "did:test:agent"
    assert ev["requested_by_agent_name"] == "Test Agent"
    assert ev["reason"] == "kestrel.toml change landed"
    assert ev["deferral_reason"] == ""


@pytest.mark.asyncio
async def test_status_event_resolves_cohosted_requester_name(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    feat.agent._cohosted_agents_provider = lambda: [
        feat.agent,
        SimpleNamespace(did="did:test:emma", name="Emma"),
    ]
    req = await insert_request(
        backend, requested_by_agent="did:test:emma", reason="from sibling",
    )
    await feat._emit_status_event(req, state="pending")

    events = _restart_status_events(captured)
    assert len(events) == 1
    assert events[0]["requested_by_agent"] == "did:test:emma"
    assert events[0]["requested_by_agent_name"] == "Emma"


@pytest.mark.asyncio
async def test_status_event_resolves_real_agent_private_name(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    delattr(feat.agent, "name")
    feat.agent._agent_name = "Production Agent"
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="self request",
    )
    await feat._emit_status_event(req, state="pending")

    events = _restart_status_events(captured)
    assert len(events) == 1
    assert events[0]["requested_by_agent"] == "did:test:agent"
    assert events[0]["requested_by_agent_name"] == "Production Agent"


@pytest.mark.asyncio
async def test_status_event_resolves_requester_name_from_agent_manager(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    feat.agent._agent_manager = SimpleNamespace(
        get_agent_name=lambda did: {
            "did:test:emma": "Emma",
        }.get(did)
    )
    req = await insert_request(
        backend, requested_by_agent="did:test:emma", reason="manager lookup",
    )
    await feat._emit_status_event(req, state="pending")

    events = _restart_status_events(captured)
    assert len(events) == 1
    assert events[0]["requested_by_agent"] == "did:test:emma"
    assert events[0]["requested_by_agent_name"] == "Emma"


@pytest.mark.asyncio
async def test_status_event_leaves_unknown_requester_name_empty(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    feat.agent._cohosted_agents_provider = lambda: [feat.agent]
    req = await insert_request(
        backend, requested_by_agent="did:test:remote", reason="remote",
    )
    await feat._emit_status_event(req, state="pending")

    events = _restart_status_events(captured)
    assert len(events) == 1
    assert events[0]["requested_by_agent"] == "did:test:remote"
    assert events[0]["requested_by_agent_name"] == ""


@pytest.mark.asyncio
async def test_request_restart_without_emit_event_is_safe(tmp_path):
    """Headless/test agents without ``emit_event`` must not break the
    request lifecycle — the status event is best-effort only.
    """
    feat, backend = await _make_feature(tmp_path)
    # Ensure no emit_event surface exists on the agent.
    assert not hasattr(feat.agent, "emit_event")
    result = await feat.request_restart(reason="no emitter present")
    assert result.status is ToolResultStatus.OK
    rows = await list_requests(backend)
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_coordinator_executing_emits_status_event(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]
    captured = _attach_emit_capture(feat)

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ):
        await feat.restart_coordinator()

    states = [e["status"] for e in _restart_status_events(captured)
              if e["request_id"] == req_id]
    assert "executing" in states


@pytest.mark.asyncio
async def test_coordinator_defer_emits_status_with_reason(tmp_path):
    # Busy agent → idle_agents_only policy defers; the deferral and its
    # reason must surface as a status event (#1551).
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    agent._active_request_ids = {"req-1"}
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]
    captured = _attach_emit_capture(feat)

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as mock_spawn:
        await feat.restart_coordinator()

    assert mock_spawn.call_count == 0
    deferred_events = [
        e for e in _restart_status_events(captured)
        if e["request_id"] == req_id and e["deferral_reason"]
    ]
    assert len(deferred_events) == 1
    ev = deferred_events[0]
    assert ev["status"] == "pending"
    assert "active request" in ev["deferral_reason"]


@pytest.mark.asyncio
async def test_cancel_emits_canceled_status_event(tmp_path):
    feat, _ = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="r")
    req_id = created.data["request"]["id"]
    captured = _attach_emit_capture(feat)

    await feat.cancel_restart_request(req_id, reason="never mind")

    events = [e for e in _restart_status_events(captured)
              if e["request_id"] == req_id]
    assert len(events) == 1
    assert events[0]["status"] == "canceled"
    assert "never mind" in events[0]["status_reason"]


@pytest.mark.asyncio
async def test_post_restart_sweep_emits_completed_status_event(tmp_path):
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    dispatcher = _CapturingDispatcher()
    agent = _make_agent(backend, dispatcher=dispatcher)
    captured: list = []

    async def _emit(event_type, data):
        captured.append((event_type, data))

    agent.emit_event = _emit
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    await feat.on_agent_ready()

    events = [e for e in _restart_status_events(captured)
              if e["request_id"] == req.id]
    assert len(events) == 1
    assert events[0]["status"] == "completed"
    assert events[0]["completed_at"]


@pytest.mark.asyncio
async def test_idle_ignores_signal_log_infra_tasks(tmp_path):
    """#1626: signal_log:* bookkeeping tasks are minted continuously by
    heartbeats/scheduler ticks; counting them as 'busy' wedged
    idle_agents_only restarts forever. They must be excluded from the idle
    check, while real work (signal_dispatch:*) still defers a restart."""
    feat, _ = await _make_feature(tmp_path)

    async def _never():
        await asyncio.Event().wait()

    log_task = asyncio.create_task(_never(), name="durable_signal_log:heartbeat:abc123")
    sweep_task = asyncio.create_task(_never(), name="a2a_question_expiry_sweep")
    work_task = asyncio.create_task(_never(), name="signal_dispatch:heartbeat:abc123")
    try:
        # Only infra bookkeeping + the permanent peers sweep in flight ->
        # the agent is idle (neither must wedge an idle restart).
        feat.agent._background_tasks = {log_task, sweep_task}
        idle = feat._agent_appears_idle()
        assert idle["idle"] is True, idle

        # A real signal_dispatch task still defers, and infra tasks don't
        # inflate the reported count.
        feat.agent._background_tasks = {log_task, sweep_task, work_task}
        busy = feat._agent_appears_idle()
        assert busy["idle"] is False
        # The reason names the ONE genuine blocker (#2665) and no infra task,
        # so an operator can tell what is actually holding the restart.
        # Raw asyncio tasks carry no age stamp — only _track_background_task
        # stamps them — so the age reads as unknown rather than fabricated.
        assert busy["reason"] == (
            "1 background task(s) in flight: "
            "signal_dispatch:heartbeat:abc123 (age unknown)"
        )
        assert "durable_signal_log" not in busy["reason"]
        assert "a2a_question_expiry_sweep" not in busy["reason"]
    finally:
        log_task.cancel()
        sweep_task.cancel()
        work_task.cancel()


@pytest.mark.asyncio
async def test_idle_ignores_a2a_question_supervisor_tasks(tmp_path):
    """#2666: the sender-side ``a2a_question_supervisor:*`` tasks are passive,
    deadline-bounded waits for a peer's answer whose correlation lives durably
    in ``pending_a2a_questions`` (the startup replay re-arms them). Counting
    them as 'busy' pinned a phantom "N background tasks in flight" that
    survived restarts while ``list_my_tasks`` read empty, wedging
    idle_agents_only forever when a peer/model outage left questions
    unanswered. They must be excluded from the idle check — including the
    ``:replay:`` startup-replay variant — while real work still defers."""
    feat, _ = await _make_feature(tmp_path)

    async def _never():
        await asyncio.Event().wait()

    sup_task = asyncio.create_task(
        _never(), name="a2a_question_supervisor:Claw:task-abc",
    )
    replay_task = asyncio.create_task(
        _never(), name="a2a_question_supervisor:replay:Claw:task-def",
    )
    work_task = asyncio.create_task(
        _never(), name="signal_dispatch:heartbeat:abc123",
    )
    try:
        # Two unanswered questions in flight (the exact live repro: count
        # pinned at 2) -> the agent is still idle; neither supervisor may
        # wedge an idle restart.
        feat.agent._background_tasks = {sup_task, replay_task}
        idle = feat._agent_appears_idle()
        assert idle["idle"] is True, idle

        # A real signal_dispatch task still defers, and the supervisors don't
        # inflate the reported count past the one genuine blocker.
        feat.agent._background_tasks = {sup_task, replay_task, work_task}
        busy = feat._agent_appears_idle()
        assert busy["idle"] is False
        # Naming the blocker is what makes a phantom entry diagnosable: the
        # live report of "2 background tasks" against an empty task store was
        # unfalsifiable while the reason was a bare count (#2665).
        # Raw asyncio tasks carry no age stamp — only _track_background_task
        # stamps them — so the age reads as unknown rather than fabricated.
        assert busy["reason"] == (
            "1 background task(s) in flight: "
            "signal_dispatch:heartbeat:abc123 (age unknown)"
        )
        assert "a2a_question_supervisor" not in busy["reason"]
    finally:
        sup_task.cancel()
        replay_task.cancel()
        work_task.cancel()


@pytest.mark.asyncio
async def test_idle_ignores_isolated_runtime_lifecycle_daemons(tmp_path):
    feat, _ = await _make_feature(tmp_path)

    async def _never():
        await asyncio.Event().wait()

    supervisor = asyncio.create_task(_never(), name="isolated-feature:Search")
    idle_monitor = asyncio.create_task(
        _never(), name="isolated-feature-idle:Search"
    )
    telemetry = asyncio.create_task(
        _never(), name="isolated-runtime-telemetry:Search"
    )
    work_task = asyncio.create_task(_never(), name="isolated-call:Search")
    try:
        feat.agent._background_tasks = {supervisor, idle_monitor, telemetry}
        assert feat._agent_appears_idle()["idle"] is True

        feat.agent._background_tasks = {
            supervisor,
            idle_monitor,
            telemetry,
            work_task,
        }
        busy = feat._agent_appears_idle()
        assert busy["idle"] is False
        assert "isolated-call:Search" in busy["reason"]
        assert "isolated-feature" not in busy["reason"]
    finally:
        supervisor.cancel()
        idle_monitor.cancel()
        telemetry.cancel()
        work_task.cancel()


# ---------------------------------------------------------------------------
# #1809: prompt wake (on_agent_ready) + same-session routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_origin_session_id_roundtrips_in_store(tmp_path):
    """insert_request persists origin_session_id and from_row reads it back."""
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:t:a", reason="r",
        origin_session_id="sess-abc",
    )
    assert req.origin_session_id == "sess-abc"
    fetched = await get_request(backend, req.id)
    assert fetched.origin_session_id == "sess-abc"


@pytest.mark.asyncio
async def test_request_restart_captures_turn_session_through_lifecycle(tmp_path):
    """A normal chat turn captures its effective session at the producer."""
    backend = await _backend(tmp_path)
    agent = _TurnAgent(backend)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    async with agent._turn_lifecycle():
        agent._active_session_id = "chat-session-42"
        result = await feat.request_restart(reason="ship it")

    req_id = result.data["request"]["id"]
    row = await get_request(backend, req_id)
    assert row.origin_session_id == "chat-session-42"


@pytest.mark.asyncio
async def test_inline_enqueued_wake_owns_session_for_followup_restart(tmp_path, native_tool_effect_agent):
    """An inline tool's child signal task owns the cognition turn it opens."""
    from kestrel_sovereign.signals.sources.restart import (
        build_signal_for_restart_completed,
    )

    agent = await native_tool_effect_agent(did="did:test:restart-inline")
    backend = agent._raw_storage.db
    agent.process_input_calls = []
    agent.process_input_sessions = []
    agent.process_input_should_raise = False
    agent.restart_request_reason = None
    agent.restart_feature = None
    wake_turn = _RealDispatchAgent.process_input.__get__(agent)
    # A wake carries its own caller, never the one of the invocation that
    # enqueued it: the real process_input binds the dispatcher's, and the
    # enqueuing invocation's binding is revoked when it ends, which the wake
    # now outlives (#4023). This stub binds the test's sovereign caller in its
    # place.
    sovereign = capture_caller_context_binding()

    async def process_input(prompt, session_id=None):
        with caller_context_binding_scope(sovereign):
            return await wake_turn(prompt, session_id=session_id)

    agent.process_input = process_input
    agent.background_tasks = agent._background_tasks
    agent.drain_background_tasks = _RealDispatchAgent.drain_background_tasks.__get__(agent)
    feat, backend, agent = await _wire_real_dispatch_feature(agent, backend)
    try:
        await feat.initialize()
        wake_source = await insert_request(
            backend,
            requested_by_agent=agent.did,
            reason="wake source",
            origin_session_id="wake-session-B",
        )
        signal = build_signal_for_restart_completed(
            wake_source,
            target_agent=agent.did,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        enqueuer = _EnqueueCognitionFeature(agent, signal)
        agent.features = {feat.name: feat, enqueuer.name: enqueuer}
        agent.restart_request_reason = "restart filed from wake turn"
        reader = _FrozenReaderHarness(agent)

        # The app-server reader predates chat turn A. Its inline callback binds A,
        # and the tool creates SignalDispatcher's background task while that
        # binding is active. The task waits for A's conversation lock, then opens
        # wake turn B and must use B's routed session as its own authority.
        await reader.start()
        try:
            async def chat_input():
                async with agent._turn_lifecycle():
                    agent._active_session_id = "chat-session-A"
                    executor = agent._make_inline_tool_executor("chat-session-A")
                    await reader.dispatch(executor, "enqueue_test_cognition", {})
            await drive_native(agent, chat_input)
        finally:
            await reader.stop()

        await agent.drain_background_tasks()

        pending = await list_requests(backend, status="pending")
        followup = next(
            row for row in pending if row.reason == "restart filed from wake turn"
        )
        assert reader.handler_turn_ids == [None]
        assert agent.process_input_sessions == ["wake-session-B"]
        assert followup.origin_session_id == "wake-session-B"
    finally:
        await feat.shutdown()
        await agent._shutdown_background_tasks()


@pytest.mark.asyncio
async def test_inline_restart_preserves_session_across_frozen_reader_task(tmp_path, *, native_tool_effect_agent):
    """The live Codex path carries its owning turn into the pre-turn reader."""
    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    effective_args = None
    executor = None
    reader = None
    result = None
    async def native_restart_operation():
        nonlocal effective_args, executor, reader, result
        reader = _FrozenReaderHarness(agent)

        # Production starts one long-lived reader before later turns. Its child
        # handlers therefore inherit this pre-turn context, not the active turn's.
        await reader.start()
        try:
            async with agent._turn_lifecycle():
                agent._active_session_id = "chat-inline-42"
                executor = agent._make_inline_tool_executor("transport-session-99")
                effective_args, result = await reader.dispatch(
                    executor,
                    "request_restart",
                    {"reason": "inline tool filed"},
                )
        finally:
            await reader.stop()

    await drive_native(agent, native_restart_operation)

    assert reader.handler_turn_ids == [None]
    assert effective_args == {"reason": "inline tool filed"}
    row = await get_request(backend, result["data"]["request"]["id"])
    assert row.origin_session_id == "chat-inline-42"
    assert agent.hooks_manager.pre_calls[0].tool_name == "request_restart"


@pytest.mark.asyncio
async def test_inline_restart_carries_owning_caller_across_frozen_reader_task(
    tmp_path,*, native_tool_effect_agent
):
    """The persistent Codex reader must receive this turn's exact caller."""

    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    executor = None
    reader = None
    result = None
    async def native_restart_operation():
        nonlocal _effective_args, executor, reader, result
        reader = _FrozenReaderHarness(agent)

        # The app-server reader is born outside authenticated request handling and
        # therefore carries no caller.  The later endpoint turn authenticates with
        # the sovereign key and builds its per-turn executor on a different task.
        with caller_context_scope(None):
            await reader.start()
        try:
            with caller_context_scope(
                CallerContext.sovereign(
                    identity="endpoint-sovereign",
                    credential="restart-authority-test-key",
                )
            ):
                async with agent._turn_lifecycle():
                    agent._active_session_id = "chat-authorized"
                    executor = agent._make_inline_tool_executor("chat-authorized")
                    _effective_args, result = await reader.dispatch(
                        executor,
                        "request_restart",
                        {"reason": "authorized inline callback"},
                    )
        finally:
            await reader.stop()

    await drive_native(agent, native_restart_operation)

    assert reader.handler_turn_ids == [None]
    assert result["success"] is True
    row = await get_request(backend, result["data"]["request"]["id"])
    assert row.reason == "authorized inline callback"


@pytest.mark.asyncio
async def test_inline_restart_cannot_borrow_readers_overlapping_sovereign_caller(
    tmp_path,*, native_tool_effect_agent
):
    """A callback is authorized by its owning turn, never the reader's turn.

    Before #3339 turn B's plain restart was refused outright. B may now file
    its own in-bounds request, so the borrowing question is asked two ways: a
    request wider than the agent bounds is still refused, and B's in-bounds
    request is sealed as B's own agent request, never as turn A's sovereign.
    """

    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    executor = None
    own = None
    reader = None
    wider = None
    async def native_restart_operation():
        nonlocal _effective_args, executor, own, reader, wider
        reader = _FrozenReaderHarness(agent)

        # Model overlap with turn A: the persistent reader and its handler task
        # inherited A's still-live sovereign scope, while turn B explicitly has no
        # caller.  B's executor must clear A instead of borrowing its authority.
        with caller_context_scope(
            CallerContext.sovereign(
                identity="other-turn-sovereign",
                credential="restart-authority-test-key",
            )
        ):
            await reader.start()
            try:
                with caller_context_scope(None):
                    executor = agent._make_inline_tool_executor("unowned-turn")
                    _effective_args, wider = await reader.dispatch(
                        executor,
                        "request_restart",
                        {
                            "reason": "must not borrow reader authority",
                            "operation": "update_then_restart",
                            "update_profile": "sovereign_local_uv_sync",
                            "target_ref": "main",
                            "repo_path": str(tmp_path / "not-the-default"),
                        },
                    )
                    _effective_args, own = await reader.dispatch(
                        executor,
                        "request_restart",
                        {"reason": "the agent's own plain restart"},
                    )
            finally:
                await reader.stop()

    await drive_native(agent, native_restart_operation)

    assert wider["success"] is False
    assert "authenticated sovereign-key caller" in wider["error"]
    assert own["success"] is True
    rows = await list_requests(backend)
    assert [row.reason for row in rows] == ["the agent's own plain restart"]
    evidence = json.loads(rows[0].authority_evidence)
    assert evidence["basis"] == "agent_request"
    assert evidence["actor"] == agent.did
    assert evidence["actor"] != "other-turn-sovereign"


@pytest.mark.asyncio
async def test_inline_restart_without_turn_stays_unbound_across_reader_task(
    tmp_path,*, native_tool_effect_agent
):
    """An origin-less inline invocation cannot borrow ambient session hints."""
    from kestrel_sovereign.logging_config import session_id_var

    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    executor = None
    reader = None
    result = None
    token = None
    async def native_restart_operation():
        nonlocal _effective_args, executor, reader, result, token
        agent._active_session_id = "unrelated-agent-global"
        reader = _FrozenReaderHarness(agent)
        executor = agent._make_inline_tool_executor("unowned-transport-session")

        token = session_id_var.set("unrelated-logging-session")
        await reader.start()
        try:
            _effective_args, result = await reader.dispatch(
                executor,
                "request_restart",
                {"reason": "origin-less inline tool"},
            )
        finally:
            await reader.stop()
            session_id_var.reset(token)

    await drive_native(agent, native_restart_operation)

    assert reader.handler_turn_ids == [None]
    row = await get_request(backend, result["data"]["request"]["id"])
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_off_turn_inline_restart_does_not_borrow_readers_live_turn(
    tmp_path,*, native_tool_effect_agent
):
    """An off-turn executor stays unbound on a reader born in a live chat."""
    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    executor = None
    reader = None
    result = None
    turn_id = None
    async def native_restart_operation():
        nonlocal _effective_args, executor, reader, result, turn_id
        reader = _FrozenReaderHarness(agent)
        executor = agent._make_inline_tool_executor("unowned-transport-session")

        async with agent._turn_lifecycle() as turn_id:
            agent._active_session_id = "unrelated-live-chat"
            await reader.start()
            try:
                _effective_args, result = await reader.dispatch(
                    executor,
                    "request_restart",
                    {"reason": "origin-less inline tool"},
                )
            finally:
                await reader.stop()

    await drive_native(agent, native_restart_operation)

    assert reader.handler_turn_ids == [turn_id]
    row = await get_request(backend, result["data"]["request"]["id"])
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_nested_inline_restart_preserves_session_across_two_readers(
    tmp_path,*, native_tool_effect_agent
):
    """The feature-subagent executor carries the turn across its own reader."""
    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    effective_args = None
    feature_reader = None
    llm_service = None
    parent_executor = None
    parent_reader = None
    result = None
    async def native_restart_operation():
        nonlocal effective_args, feature_reader, llm_service, parent_executor, parent_reader, result
        parent_reader = _FrozenReaderHarness(agent)
        feature_reader = _FrozenReaderHarness(agent)
        llm_service = _NestedRestartLLMService(feature_reader)
        agent.llm_service = llm_service

        # Both long-lived readers predate the turn. The parent executor restores
        # the binding once, then execute_as_subagent builds another executor that
        # must explicitly carry it through the feature reader's separate task.
        await parent_reader.start()
        await feature_reader.start()
        try:
            async with agent._turn_lifecycle():
                agent._active_session_id = "chat-nested-42"
                parent_executor = agent._make_inline_tool_executor(
                    "parent-transport-session"
                )
                effective_args, result = await parent_reader.dispatch(
                    parent_executor,
                    feat.tool_name,
                    {"task": "file a restart request"},
                )
        finally:
            await parent_reader.stop()
            await feature_reader.stop()

    await drive_native(agent, native_restart_operation)

    assert parent_reader.handler_turn_ids == [None]
    assert feature_reader.handler_turn_ids == [None]
    assert effective_args == {"task": "file a restart request"}
    assert result["success"] is True
    assert llm_service.session_id == "chat-nested-42"
    assert llm_service.effective_args == {
        "reason": "nested inline tool filed"
    }
    row = await get_request(
        backend, llm_service.result["data"]["request"]["id"]
    )
    assert row.origin_session_id == "chat-nested-42"


@pytest.mark.asyncio
async def test_nested_inline_restart_carries_caller_across_both_reader_tasks(
    tmp_path,*, native_tool_effect_agent
):
    """A feature subagent re-presents the endpoint caller at its own callback."""

    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    feature_reader = None
    llm_service = None
    parent_executor = None
    parent_reader = None
    result = None
    async def native_restart_operation():
        nonlocal _effective_args, feature_reader, llm_service, parent_executor, parent_reader, result
        parent_reader = _FrozenReaderHarness(agent)
        feature_reader = _FrozenReaderHarness(agent)
        llm_service = _NestedRestartLLMService(feature_reader)
        agent.llm_service = llm_service

        with caller_context_scope(None):
            await parent_reader.start()
            await feature_reader.start()
        try:
            with caller_context_scope(
                CallerContext.sovereign(
                    identity="endpoint-sovereign",
                    credential="restart-authority-test-key",
                )
            ):
                async with agent._turn_lifecycle():
                    agent._active_session_id = "chat-nested-authorized"
                    parent_executor = agent._make_inline_tool_executor(
                        "chat-nested-authorized"
                    )
                    _effective_args, result = await parent_reader.dispatch(
                        parent_executor,
                        feat.tool_name,
                        {"task": "file an authorized nested restart request"},
                    )
        finally:
            await parent_reader.stop()
            await feature_reader.stop()

    await drive_native(agent, native_restart_operation)

    assert result["success"] is True
    assert llm_service.result["success"] is True
    row = await get_request(
        backend, llm_service.result["data"]["request"]["id"]
    )
    assert row.reason == "nested inline tool filed"


@pytest.mark.asyncio
async def test_nested_inline_restart_built_off_turn_stays_unbound(tmp_path, *, native_tool_effect_agent):
    """Two inline boundaries cannot turn ambient session hints into authority."""
    from kestrel_sovereign.logging_config import session_id_var

    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    feature_reader = None
    llm_service = None
    parent_executor = None
    parent_reader = None
    result = None
    token = None
    async def native_restart_operation():
        nonlocal _effective_args, feature_reader, llm_service, parent_executor, parent_reader, result, token
        agent._active_session_id = "unrelated-agent-global"
        parent_reader = _FrozenReaderHarness(agent)
        feature_reader = _FrozenReaderHarness(agent)
        llm_service = _NestedRestartLLMService(feature_reader)
        agent.llm_service = llm_service
        parent_executor = agent._make_inline_tool_executor(
            "unowned-parent-transport-session"
        )

        token = session_id_var.set("unrelated-logging-session")
        await parent_reader.start()
        await feature_reader.start()
        try:
            _effective_args, result = await parent_reader.dispatch(
                parent_executor,
                feat.tool_name,
                {"task": "file a system restart request"},
            )
        finally:
            await parent_reader.stop()
            await feature_reader.stop()
            session_id_var.reset(token)

    await drive_native(agent, native_restart_operation)

    assert parent_reader.handler_turn_ids == [None]
    assert feature_reader.handler_turn_ids == [None]
    assert result["success"] is True
    assert llm_service.session_id is None
    row = await get_request(
        backend, llm_service.result["data"]["request"]["id"]
    )
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_off_turn_nested_restart_does_not_borrow_readers_live_turn(
    tmp_path,*, native_tool_effect_agent
):
    """Explicit unbound authority propagates through the nested executor."""
    backend = await _backend(tmp_path)
    agent = (await _InlineRestartAgent(backend, native_tool_effect_agent=native_tool_effect_agent))
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent.features = {feat.name: feat}
    _effective_args = None
    feature_reader = None
    llm_service = None
    parent_executor = None
    parent_reader = None
    result = None
    turn_id = None
    async def native_restart_operation():
        nonlocal _effective_args, feature_reader, llm_service, parent_executor, parent_reader, result, turn_id
        parent_reader = _FrozenReaderHarness(agent)
        feature_reader = _FrozenReaderHarness(agent)
        llm_service = _NestedRestartLLMService(feature_reader)
        agent.llm_service = llm_service
        parent_executor = agent._make_inline_tool_executor(
            "unowned-parent-transport-session"
        )

        async with agent._turn_lifecycle() as turn_id:
            agent._active_session_id = "unrelated-live-chat"
            await parent_reader.start()
            await feature_reader.start()
            try:
                _effective_args, result = await parent_reader.dispatch(
                    parent_executor,
                    feat.tool_name,
                    {"task": "file a system restart request"},
                )
            finally:
                await parent_reader.stop()
                await feature_reader.stop()

    await drive_native(agent, native_restart_operation)

    assert parent_reader.handler_turn_ids == [turn_id]
    assert feature_reader.handler_turn_ids == [turn_id]
    assert result["success"] is True
    assert llm_service.session_id is None
    row = await get_request(
        backend, llm_service.result["data"]["request"]["id"]
    )
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_request_restart_ignores_agent_global_session_outside_a_turn(
    tmp_path,
):
    """An agent-global session is not routing authority outside its turn."""
    backend = await _backend(tmp_path)
    agent = _TurnAgent(backend)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    agent._active_session_id = "concurrent-chat-3"

    result = await feat.request_restart(reason="cron-filed")

    row = await get_request(backend, result.data["request"]["id"])
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_request_restart_does_not_infer_origin_from_logging_context(
    tmp_path,
):
    """A logging header outside a live turn is not routing authority."""
    from kestrel_sovereign.logging_config import session_id_var

    feat, backend = await _make_feature(tmp_path)
    token = session_id_var.set("header-session-1")
    try:
        result = await feat.request_restart(reason="ship it")
    finally:
        session_id_var.reset(token)

    row = await get_request(backend, result.data["request"]["id"])
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_request_restart_no_session_is_blank(tmp_path):
    """With no chat session in context (CLI/system), origin_session_id is blank."""
    feat, backend = await _make_feature(tmp_path)
    result = await feat.request_restart(reason="system filed")
    row = await get_request(backend, result.data["request"]["id"])
    assert row.origin_session_id == ""


@pytest.mark.asyncio
async def test_origin_session_survives_lifecycle_events_and_completion_wake(
    tmp_path,
):
    """The producer binding is immutable from pending through the wake."""
    backend = await _backend(tmp_path)
    agent = _TurnAgent(backend)
    feat = RestartCoordinatorFeature(agent)
    await feat.initialize()
    async with agent._turn_lifecycle():
        agent._active_session_id = "chat-lifecycle-7"
        result = await feat.request_restart(reason="ship it")

    request_id = result.data["request"]["id"]
    row = await get_request(backend, request_id)
    assert await update_status(
        backend,
        request_id,
        status="executing",
        expected_current_status="pending",
    )
    row.status = "executing"
    await feat._emit_status_event(row, state="executing")
    assert await feat._terminalize_completed(
        row, datetime.now(timezone.utc).isoformat()
    )

    stored = await get_request(backend, request_id)
    assert stored.origin_session_id == "chat-lifecycle-7"
    events = await list_events_for_request(backend, request_id)
    assert [event.state for event in events] == [
        "pending",
        "executing",
        "completed",
    ]
    assert {
        event.to_public_dict()["payload"]["origin_session_id"]
        for event in events
    } == {"chat-lifecycle-7"}

    from kestrel_sovereign.signals.sources.restart import (
        build_signal_for_restart_completed,
    )

    wake = build_signal_for_restart_completed(
        stored,
        target_agent=agent.did,
        completed_at=stored.completed_at,
    )
    assert wake.session_id == "chat-lifecycle-7"


def test_build_signal_carries_origin_session():
    """The restart.completed Signal routes to the request's origin session;
    empty origin → session_id None (system-initiated)."""
    from kestrel_sovereign.features.restart_coordinator.store import RestartRequest
    from kestrel_sovereign.signals.sources.restart import (
        build_signal_for_restart_completed,
    )

    base = dict(
        id="req-1", requested_by_agent="did:a", reason="r", requested_at="t",
        desired_window="", urgency="normal", policy="idle_agents_only",
        status="executing", status_reason="", completed_at=None,
    )
    with_sess = RestartRequest(origin_session_id="sess-xyz", **base)
    sig = build_signal_for_restart_completed(
        with_sess, target_agent="did:a", completed_at="now",
    )
    assert sig.session_id == "sess-xyz"

    without = RestartRequest(origin_session_id="", **base)
    sig2 = build_signal_for_restart_completed(
        without, target_agent="did:a", completed_at="now",
    )
    assert sig2.session_id is None


@pytest.mark.asyncio
async def test_wake_routes_into_origin_session(tmp_path):
    """End-to-end: a row filed from a session wakes the agent IN that session
    (process_input receives the origin session_id), not a fresh one (#1809)."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="r",
        origin_session_id="chat-7",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    await feat.initialize()
    await feat.on_agent_ready()
    await agent.drain_background_tasks()

    assert agent.process_input_calls and req.id in agent.process_input_calls[0]
    assert agent.process_input_sessions == ["chat-7"]


@pytest.mark.asyncio
async def test_wake_without_origin_session_runs_in_a_fresh_session(tmp_path):
    """A row with no origin session wakes into a fresh session of its own.

    #3429: passing ``session_id=None`` left the turn with no session, so the
    store filed its rows through the time-gap heuristic at write time. The
    session is now fixed when the turn starts.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="r",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    await feat.initialize()
    await feat.on_agent_ready()
    await agent.drain_background_tasks()

    assert agent.process_input_calls
    [turn_session] = agent.process_input_sessions
    assert is_stampable_session_id(turn_session)


@pytest.mark.asyncio
async def test_restart_wake_followup_preserves_explicit_origin_binding(tmp_path):
    """A wake chain resumes its bound origin, and work it files records it."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="first restart",
        origin_session_id="chat-chain-9",
    )
    await update_status(
        backend,
        req.id,
        status="executing",
        expected_current_status="pending",
    )
    agent.restart_request_reason = "follow-up restart"

    await feat.initialize()
    await feat.on_agent_ready()
    await agent.drain_background_tasks()

    pending = await list_requests(backend, status="pending")
    followup = next(row for row in pending if row.reason == "follow-up restart")
    assert agent.process_input_sessions == ["chat-chain-9"]
    assert followup.origin_session_id == "chat-chain-9"


@pytest.mark.asyncio
async def test_unbound_restart_wake_followup_records_the_turn_session(tmp_path):
    """#3429: an unbound wake's turn session becomes the chain's origin.

    Before, the wake ran with no session, so a restart it filed captured an
    empty origin and that restart's own wake was unbound again — the chain
    fed itself, one time-gap session per hop. The turn now runs in a fresh
    session and the follow-up records exactly that session, so its wake
    returns there.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="first restart",
        origin_session_id="",
    )
    await update_status(
        backend,
        req.id,
        status="executing",
        expected_current_status="pending",
    )
    agent.restart_request_reason = "follow-up restart"

    await feat.initialize()
    await feat.on_agent_ready()
    await agent.drain_background_tasks()

    pending = await list_requests(backend, status="pending")
    followup = next(row for row in pending if row.reason == "follow-up restart")
    [turn_session] = agent.process_input_sessions
    assert is_stampable_session_id(turn_session)
    assert followup.origin_session_id == turn_session


@pytest.mark.asyncio
async def test_initialize_alone_does_not_wake_only_on_agent_ready(tmp_path):
    """The post-restart wake must NOT fire during initialize() (the context
    manager doesn't exist yet); it fires from on_agent_ready, which the agent
    calls once fully initialized. This is the #1809 promptness fix — the wake
    happens at end-of-init, not on a later cron tick."""
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    dispatcher = _CapturingDispatcher()
    registry = _StubRegistry()
    agent = _make_agent(backend, dispatcher=dispatcher, registry=registry)
    feat = RestartCoordinatorFeature(agent)

    await feat.initialize()
    # initialize() must NOT have dispatched a wake (too early — pre-context).
    assert dispatcher.signals == []
    assert (await get_request(backend, req.id)).status == "executing"

    await feat.on_agent_ready()
    # now the wake fires and the row terminalizes.
    assert len(dispatcher.signals) == 1
    assert (await get_request(backend, req.id)).status == "completed"


# ---------------------------------------------------------------------------
# #1809 follow-up: restart visible in chat (live wake + persisted bubble)
# ---------------------------------------------------------------------------


def test_restart_completed_signal_is_user_visible_with_summary():
    """The wake signal must be USER_VISIBLE with a result_summary so the
    dispatcher emits signal_completed and the frontend renders it live."""
    from kestrel_sdk.signals import Visibility
    from kestrel_sovereign.features.restart_coordinator.store import RestartRequest
    from kestrel_sovereign.signals.sources.restart import (
        build_restart_completed_registration,
        build_signal_for_restart_completed,
    )

    reg = build_restart_completed_registration()
    assert reg.result_summary is not None
    assert reg.result_summary("I'm back, booted d4e86bf.") == "I'm back, booted d4e86bf."
    assert reg.result_summary(None) == ""

    req = RestartRequest(
        id="r1", requested_by_agent="did:a", reason="x", requested_at="t",
        desired_window="", urgency="normal", policy="idle_agents_only",
        status="executing", status_reason="", completed_at=None,
        origin_session_id="1114",
    )
    sig = build_signal_for_restart_completed(req, target_agent="did:a", completed_at="now")
    assert sig.visibility == Visibility.USER_VISIBLE
    assert sig.session_id == "1114"


@pytest.mark.asyncio
async def test_migration_backfills_wake_delivered_for_old_completed_rows(tmp_path):
    """#1819 migration safety: a pre-existing 'completed' row (terminalized
    under the old delivery-gated scheme) must be backfilled wake_delivered=1 so
    the new sweep doesn't re-wake all restart history on first boot."""
    raw = SQLiteBackend(str(tmp_path / "old.db"))
    await raw.connect()
    db = _track_test_database(AsyncDatabase(raw))
    # Pre-#1819 schema: every column EXCEPT wake_delivered.
    await db.execute(
        """
        CREATE TABLE restart_requests (
            id TEXT PRIMARY KEY, requested_by_agent TEXT NOT NULL,
            reason TEXT NOT NULL, requested_at TEXT NOT NULL,
            desired_window TEXT DEFAULT '', urgency TEXT DEFAULT 'normal',
            policy TEXT DEFAULT 'idle_agents_only', status TEXT DEFAULT 'pending',
            status_reason TEXT DEFAULT '', completed_at TEXT,
            operation TEXT DEFAULT 'restart_only', update_repo_path TEXT DEFAULT '',
            update_target_ref TEXT DEFAULT '', update_profile TEXT DEFAULT '',
            update_allow_migrations INTEGER DEFAULT 0, update_log TEXT DEFAULT '',
            requester_request_id TEXT DEFAULT '', executing_boot_id TEXT DEFAULT '',
            origin_session_id TEXT DEFAULT ''
        )
        """
    )
    await db.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status, completed_at) "
        "VALUES ('old-done','did:a','r','t','completed','t')"
    )
    await db.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status) "
        "VALUES ('old-exec','did:a','r','t','executing')"
    )

    # Migrate (adds wake_delivered + one-time backfill).
    await ensure_restart_requests_table(db)

    done = await get_request(db, "old-done")
    assert done.wake_delivered is True  # old completed row → won't be re-woken
    execu = await get_request(db, "old-exec")
    assert execu.wake_delivered is False  # still-executing row is untouched

    # Idempotent: a second ensure (column already exists) must NOT reset a
    # legitimately-undelivered new-flow wake (completed + wake_delivered=0).
    await db.execute(
        "INSERT INTO restart_requests "
        "(id, requested_by_agent, reason, requested_at, status, wake_delivered) "
        "VALUES ('new-undelivered','did:a','r','t','completed',0)"
    )
    await ensure_restart_requests_table(db)
    nu = await get_request(db, "new-undelivered")
    assert nu.wake_delivered is False  # not clobbered by a re-run backfill


# ---------------------------------------------------------------------------
# Best-effort update steps: the reattach_branch step legitimately fails for
# tag/sha targets (refs/remotes/origin/<ref> doesn't resolve), so a failing
# allow_failure step must not abort the update — while mutating steps stay
# fatal-on-failure.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_update_continues_past_failing_allow_failure_step(tmp_path):
    import sys

    from kestrel_sovereign.features.restart_coordinator.update_profiles import (
        UpdateProfile,
        UpdateStep,
    )

    feat, _db = await _make_feature(tmp_path)

    def _build(repo_path, target_ref, allow_migrations):
        return [
            UpdateStep(
                "reattach_branch",
                [sys.executable, "-c", "import sys; sys.exit(1)"],
                allow_failure=True,
            ),
            UpdateStep(
                "resolve_ref",
                [sys.executable, "-c", "print('deadbeef')"],
                read_only=True,
            ),
        ]

    profile = UpdateProfile(
        name="probe", description="", supports_migrations=False, _build=_build,
    )
    # A real row: the adoption checks are recorded on it before the update
    # may proceed (#3522).
    row = await insert_request(
        _db, requested_by_agent="did:test:agent", reason="probe",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(tmp_path),
        update_target_ref="v0.31.1",
        update_allow_migrations=False,
    )

    update = await feat._run_update(req, profile)
    assert update["ok"] is True
    assert update["failed_step"] is None
    # Later steps still ran after the best-effort failure.
    assert update["resolved_ref"] == "deadbeef"
    reattach = next(s for s in update["steps"] if s["step"] == "reattach_branch")
    assert reattach["ok"] is False


@pytest.mark.asyncio
async def test_run_update_still_fails_on_mutating_step(tmp_path):
    import sys

    from kestrel_sovereign.features.restart_coordinator.update_profiles import (
        UpdateProfile,
        UpdateStep,
    )

    feat, _db = await _make_feature(tmp_path)

    def _build(repo_path, target_ref, allow_migrations):
        return [
            UpdateStep(
                "install",
                [sys.executable, "-c", "import sys; sys.exit(1)"],
            ),
            UpdateStep(
                "resolve_ref",
                [sys.executable, "-c", "print('deadbeef')"],
                read_only=True,
            ),
        ]

    profile = UpdateProfile(
        name="probe", description="", supports_migrations=False, _build=_build,
    )
    # A real row: the adoption checks are recorded on it before the update
    # may proceed (#3522).
    row = await insert_request(
        _db, requested_by_agent="did:test:agent", reason="probe",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(tmp_path),
        update_target_ref="main",
        update_allow_migrations=False,
    )

    update = await feat._run_update(req, profile)
    assert update["ok"] is False
    assert update["failed_step"] == "install"
    # Stopped at the failure: resolve_ref never ran.
    assert update["resolved_ref"] == ""


# ---------------------------------------------------------------------------
# Native reattach_branch routine: attach for branch targets, stay detached
# for tags, and never follow a same-named branch when the fetch landed on a
# tag (codex P2 on the reattach change — a name can be both).
# ---------------------------------------------------------------------------


def _real_origin_and_clone(tmp_path):
    """A real origin with branch `main`, plus a local clone."""
    origin = tmp_path / "origin"
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(origin)], check=True
    )
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(origin), "config", k, v], check=True)
    (origin / "f.txt").write_text("one\n")
    subprocess.run(["git", "-C", str(origin), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-q", "-m", "one"], check=True
    )
    subprocess.run(
        ["git", "clone", "-q", str(origin), str(clone)], check=True
    )
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(clone), "config", k, v], check=True)
    return origin, clone


def _git_out(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


#: The profile's steps that run ``uv sync`` or a real ``kestrel`` child, which
#: a unit test must not: the preflight is ``kestrel feature sync --preflight``
#: (#3702), and the live-host guard refuses an unmarked kestrel child (#4605).
_STEPS_NOT_RUN_IN_A_UNIT_TEST = ("install", "feature_preflight", "feature_sync")


async def _run_profile_git_steps(feat, steps, repo):
    """Run *steps* as the coordinator does, skipping install and the feature steps.

    The commit the fetch landed is pinned right after it, and every later
    step that names it runs against that commit (#3832).
    """
    outcomes = {}
    fetched = ""
    for step in steps:
        if step.name in _STEPS_NOT_RUN_IN_A_UNIT_TEST:
            continue
        if step.names_fetched_commit:
            step = step.bound(fetched)
        outcomes[step.name] = await feat._run_update_step(step)
        if step.name == "fetch":
            pinned = await feat._pin_fetched_commit(str(repo))
            assert pinned["ok"], pinned
            fetched = pinned["stdout_tail"]
    return outcomes


async def _run_git_steps(feat, repo, target_ref):
    """Run the profile's git steps (fetch/checkout/reattach) for real,
    skipping install and the feature steps, which need a real project."""
    profile = get_update_profile("sovereign_local_uv_sync")
    steps = profile.build_steps(
        repo_path=str(repo), target_ref=target_ref, allow_migrations=False
    )
    return await _run_profile_git_steps(feat, steps, repo)


@pytest.mark.asyncio
async def test_reattach_attaches_branch_target_on_fetched_commit(tmp_path):
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    # Advance origin/main past the clone.
    (origin / "f.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(origin), "commit", "-qam", "two"], check=True)
    origin_tip = _git_out(origin, "rev-parse", "HEAD")

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "main")

    assert outcomes["reattach_branch"]["ok"] is True
    # Attached to main, exactly at the fetched origin tip.
    assert _git_out(clone, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert _git_out(clone, "rev-parse", "HEAD") == origin_tip


@pytest.mark.asyncio
async def test_reattach_stays_detached_for_tag_target(tmp_path):
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    subprocess.run(["git", "-C", str(origin), "tag", "v9.9.9"], check=True)
    tag_sha = _git_out(origin, "rev-parse", "v9.9.9^{commit}")

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "v9.9.9")

    out = outcomes["reattach_branch"]
    assert out["ok"] is True
    assert "skip" in out["stdout_tail"]
    assert _git_out(clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git_out(clone, "rev-parse", "HEAD") == tag_sha


@pytest.mark.asyncio
async def test_reattach_ignores_branch_shadowing_a_tag(tmp_path):
    """Name exists as BOTH tag and branch: the fetch lands on the TAG
    commit, so the reattach must NOT move to the same-named branch."""
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    # Tag the first commit as 'v1', then grow a *branch* also named 'v1'.
    subprocess.run(["git", "-C", str(origin), "tag", "v1"], check=True)
    tag_sha = _git_out(origin, "rev-parse", "v1^{commit}")
    subprocess.run(
        ["git", "-C", str(origin), "checkout", "-q", "-b", "v1-branch-tmp"],
        check=True,
    )
    (origin / "f.txt").write_text("branch-two\n")
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-qam", "branch two"], check=True
    )
    subprocess.run(
        ["git", "-C", str(origin), "branch", "-m", "v1-branch-tmp", "v1"],
        check=True,
    )

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "v1")

    out = outcomes["reattach_branch"]
    assert out["ok"] is True
    assert "skip" in out["stdout_tail"]
    # Still detached on the TAG commit — never the shadowing branch tip.
    assert _git_out(clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git_out(clone, "rev-parse", "HEAD") == tag_sha


@pytest.mark.asyncio
async def test_reattach_ignores_stale_local_tag_named_like_branch(tmp_path):
    """A stale LOCAL tag named like the branch must not force tag intent:
    the fetch selected the branch, so the reattach must attach (codex
    round-2)."""
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    # Stale local-only tag in the CLONE shadowing the branch name.
    subprocess.run(["git", "-C", str(clone), "tag", "main"], check=True)
    (origin / "f.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(origin), "commit", "-qam", "two"], check=True)
    origin_tip = _git_out(origin, "rev-parse", "HEAD")

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "main")

    assert outcomes["reattach_branch"]["ok"] is True
    # Full symbolic-ref: --short would report 'heads/main' here because
    # the stale tag makes the bare name ambiguous.
    assert _git_out(clone, "symbolic-ref", "HEAD") == "refs/heads/main"
    assert _git_out(clone, "rev-parse", "refs/heads/main") == origin_tip


@pytest.mark.asyncio
async def test_reattach_sets_upstream_for_new_local_branch(tmp_path):
    """Attaching to a branch the clone never had locally must configure
    @{u}, or the next `kestrel update` bare pull fails (codex round-2)."""
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    subprocess.run(
        ["git", "-C", str(origin), "checkout", "-q", "-b", "deploy"],
        check=True,
    )
    (origin / "f.txt").write_text("deploy\n")
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-qam", "deploy"], check=True
    )

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "deploy")

    assert outcomes["reattach_branch"]["ok"] is True
    assert _git_out(clone, "symbolic-ref", "--short", "HEAD") == "deploy"
    assert (
        _git_out(clone, "rev-parse", "--abbrev-ref", "deploy@{upstream}")
        == "origin/deploy"
    )


@pytest.mark.asyncio
async def test_reattach_handles_fully_qualified_branch_ref(tmp_path):
    """refs/heads/<name> is a valid target ref; FETCH_HEAD records the
    short name, so the routine must normalize before matching (codex
    round-3)."""
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    (origin / "f.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(origin), "commit", "-qam", "two"], check=True)
    origin_tip = _git_out(origin, "rev-parse", "HEAD")

    feat, _db = await _make_feature(tmp_path)
    outcomes = await _run_git_steps(feat, clone, "refs/heads/main")

    assert outcomes["reattach_branch"]["ok"] is True
    assert _git_out(clone, "symbolic-ref", "HEAD") == "refs/heads/main"
    assert _git_out(clone, "rev-parse", "HEAD") == origin_tip
    assert (
        _git_out(clone, "rev-parse", "--abbrev-ref", "main@{upstream}")
        == "origin/main"
    )


@pytest.mark.asyncio
async def test_reattach_ignores_incidental_not_for_merge_tag_line(tmp_path):
    """An origin tag sharing the branch's short name arrives as a
    not-for-merge FETCH_HEAD line when the branch was explicitly
    requested; intent must come from the for-merge line only (codex
    round-4)."""
    origin, clone = _real_origin_and_clone(tmp_path / "repos")
    # Origin-side tag named exactly like the branch, on the old commit.
    subprocess.run(["git", "-C", str(origin), "tag", "main"], check=True)
    (origin / "f.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(origin), "commit", "-qam", "two"], check=True)
    origin_tip = _git_out(origin, "rev-parse", "refs/heads/main")

    feat, _db = await _make_feature(tmp_path)
    # Fully qualified: the fetch selects the BRANCH; --tags still writes
    # a not-for-merge line for the colliding tag.
    outcomes = await _run_git_steps(feat, clone, "refs/heads/main")

    out = outcomes["reattach_branch"]
    assert out["ok"] is True
    assert "skip" not in out["stdout_tail"]
    assert _git_out(clone, "symbolic-ref", "HEAD") == "refs/heads/main"
    assert _git_out(clone, "rev-parse", "refs/heads/main") == origin_tip


# ---------------------------------------------------------------------------
# The in-flight restart-completed ack supervisor is FEATURE-owned, so runtime
# disable / boot rollback cancel it — a delayed acknowledgement must never
# survive a disabled feature and flag wake_delivered against torn-down state
# (kestrel-sovereign#2522 P2).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_disable_cancels_inflight_ack_supervisor(tmp_path):
    """``_spawn_ack_supervisor`` awaits ``handle.wait()`` and only then flags
    ``wake_delivered``. It must be a FEATURE-owned background task so
    ``Feature.shutdown()`` (what runtime disable / boot rollback call) cancels
    the in-flight wait — before the fix it lived only in the agent-global set,
    which is reaped ONLY at full agent shutdown, so a disabled feature's ack
    survived and could later mark a wake delivered against torn-down state."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()

    row = SimpleNamespace(id="req-inflight")
    feat._inflight_restart_acks.add(row.id)

    # A dispatch handle whose wake never lands on its own, so the ack supervisor
    # is a genuinely PENDING task at disable time.
    started = asyncio.Event()

    class _BlockingHandle:
        async def wait(self):
            started.set()
            await asyncio.Event().wait()  # blocks until cancelled

    marked: list = []

    async def _spy_mark_wake_delivered(r):
        marked.append(r)

    feat._mark_wake_delivered = _spy_mark_wake_delivered

    feat._spawn_ack_supervisor(row, _BlockingHandle())

    # The ack supervisor is FEATURE-owned AND still agent-tracked underneath.
    owned = list(feat._owned_background_tasks)
    assert len(owned) == 1
    ack_task = owned[0]
    assert ack_task in agent.background_tasks
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert not ack_task.done()

    # Canonical feature disable (runtime disable / boot rollback both call
    # Feature.shutdown()).
    await feat.shutdown()

    # The in-flight ack is cancelled — no delayed acknowledgement survives.
    assert ack_task.done()
    assert ack_task.cancelled()
    assert feat._owned_background_tasks == []
    assert marked == [], "a cancelled ack must NOT flag wake_delivered"
    # The in-flight marker is released on cancellation (the ack's finally).
    assert row.id not in feat._inflight_restart_acks


@pytest.mark.asyncio
async def test_delivered_ack_supervisor_self_removes_from_owned(tmp_path):
    """A completed ack must not linger in the feature's owned-task list — the
    owned tracker self-cleans on completion (mirroring the agent's global set),
    so repeated per-restart acks can't accumulate finished-task refs. Proves the
    ownership change stays leak-free on the happy path too (#2522 P2)."""
    from kestrel_sdk.signals import Status

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()

    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing", expected_current_status="pending",
    )
    row = await get_request(backend, req.id)

    class _OkHandle:
        async def wait(self):
            return SimpleNamespace(status=Status.OK)

    feat._inflight_restart_acks.add(row.id)
    feat._spawn_ack_supervisor(row, _OkHandle())

    ack_task = list(feat._owned_background_tasks)[-1]
    await agent.drain_background_tasks()

    # The delivered ack landed...
    assert ack_task.done() and not ack_task.cancelled()
    updated = await get_request(backend, req.id)
    assert updated.wake_delivered is True
    # ...and self-removed from the owned list (no accumulation).
    assert ack_task not in feat._owned_background_tasks


# ---------------------------------------------------------------------------
# #2665 — deferral reasons must name the blocking handles, not just count them
# ---------------------------------------------------------------------------


class _FakeTask:
    """A background task with a name and a known age."""

    def __init__(self, name, age_seconds=0.0, now=1000000.0):
        self._name = name
        self._kestrel_started_at = now - age_seconds

    def get_name(self):
        return self._name


def test_busy_deferral_names_the_blocking_tasks():
    """A bare count is not reconcilable against the task store. The live report
    of "2 background tasks in flight" alongside `list_my_tasks` returning zero
    rows was undiagnosable precisely because the coordinator never said WHICH
    handles it meant (#2665).
    """
    described = _describe_background_tasks(
        [
            _FakeTask("signal_dispatch:talon:sig_1", age_seconds=5),
            _FakeTask("a2a_send:claw", age_seconds=1),
        ],
        now=1000.0,
    )
    assert "signal_dispatch:talon:sig_1" in described
    assert "a2a_send:claw" in described


def test_busy_deferral_reports_age_not_just_identity():
    """Age is what separates "busy" from "wedged", and #2665's symptom was a
    duration symptom. The adjacent active-request path already reports age;
    this one used to report none, so a task stuck for hours rendered
    identically to one that appeared a moment ago.
    """
    described = _describe_background_tasks(
        [_FakeTask("signal_dispatch:stuck", age_seconds=7200)],
        now=1000000.0,
    )
    assert "2h" in described


def test_oldest_task_is_reported_first():
    """Oldest first puts the likely culprit at the front of a truncated list."""
    described = _describe_background_tasks(
        [
            _FakeTask("young:a", age_seconds=1),
            _FakeTask("ancient:b", age_seconds=9999),
            _FakeTask("middle:c", age_seconds=100),
        ],
        now=100000.0,
    )
    assert described.index("ancient") < described.index("middle")
    assert described.index("middle") < described.index("young")


def test_a_flood_of_one_kind_cannot_hide_the_wedged_task():
    """The regression this ordering exists for. Sorted alphabetically and
    truncated to five, six `a2a_*` tasks pushed a wedged `signal_dispatch:*`
    out of the string entirely — the bound doing the OPPOSITE of its job at
    exactly the moment it engaged. Grouping by kind means no kind can be
    truncated away by the volume of another.
    """
    tasks = [
        _FakeTask(f"a2a_complete:{i:08d}", age_seconds=1) for i in range(6)
    ]
    tasks.append(_FakeTask("signal_dispatch:channels:sig_WEDGED", age_seconds=900))

    described = _describe_background_tasks(tasks, now=100000.0)

    assert "sig_WEDGED" in described, (
        f"the wedged task must not be truncated away; got: {described}"
    )
    # And the flood is summarised rather than spending the whole budget.
    assert "x6" in described


def test_duplicate_kinds_are_collapsed_with_a_count():
    """Five identically-named tasks used to render five times, spending the
    entire budget on one bit of information."""
    described = _describe_background_tasks(
        [_FakeTask("post_response_memory_enrichment", age_seconds=i)
         for i in range(5)],
        now=1000.0,
    )
    assert "x5" in described
    assert described.count("post_response_memory_enrichment") == 1


def test_busy_deferral_bounds_the_named_kinds():
    """Deferral reasons are persisted as a status-event row on every cron tick
    with no dedupe, so the string must stay bounded for a wedged restart."""
    described = _describe_background_tasks(
        [_FakeTask(f"kind{i}:x", age_seconds=i)
         for i in range(_MAX_NAMED_BUSY_KINDS + 3)],
        now=1000.0,
    )
    assert "+3 more kind(s)" in described


def test_a_single_pathological_name_cannot_dominate():
    described = _describe_background_tasks(
        [_FakeTask("x" * 500, age_seconds=1)], now=1000.0,
    )
    assert len(described) < 200


def test_busy_deferral_survives_a_task_without_a_readable_name():
    """An unnamed or introspection-hostile handle must not break the idle gate
    — reporting it as unnamed is still more useful than a bare count.
    """
    class _Hostile:
        def get_name(self):
            raise RuntimeError("no name for you")

    assert "<unnamed>" in _describe_background_tasks([_Hostile()], now=1000.0)


def test_unstamped_task_reports_unknown_age_rather_than_guessing():
    """A task predating the age stamp must not be reported with a fabricated
    age."""
    class _Unstamped:
        def get_name(self):
            return "legacy:task"

    described = _describe_background_tasks([_Unstamped()], now=1000.0)
    assert "age unknown" in described


def test_kinds_only_description_withholds_every_per_instance_tail():
    """#3347: the co-hosted form names each blocking KIND and its oldest age,
    oldest first, and never an example name's tail."""
    described = _describe_background_tasks(
        [
            _FakeTask("signal_dispatch:channel.telegram:sig_a", age_seconds=30),
            _FakeTask("signal_dispatch:peer.Claw:sig_b", age_seconds=7200),
            _FakeTask("wait_fallback_reconcile", age_seconds=90000),
        ],
        now=1000000.0,
        kinds_only=True,
    )
    assert described == "wait_fallback_reconcile (25h), signal_dispatch x2 (2h)"


@pytest.mark.parametrize(
    "name",
    [
        # WaitFeature (mandatory): permanent ``while True`` driver, #2729.
        "wait_fallback_reconcile",
        # Durable dispatcher owner-liveness tick, a fresh task every ~40s.
        "durable_signal_owner_heartbeat:did:pkh:eip155:1:0xabc",
        "workflows:lease-recovery",
        "native_a2a_question_recovery",
    ],
)
def test_permanent_bookkeeping_daemons_are_infrastructure(name):
    """#3347: these are in every agent's task set whether or not it has done
    anything, so counting them made no agent ever idle."""
    assert _is_infra_background_task(_FakeTask(name)) is True


@pytest.mark.parametrize(
    "name",
    [
        "signal_dispatch:channel.telegram:sig_1",
        "durable_cognition:a2a.task_submitted:sig_1",
        "durable_terminal:workflow:sig_1",
        "a2a_submitted:12345678",
        "post_response_memory_enrichment",
        # A lookalike must not ride on the heartbeat's exclusion.
        "durable_signal_owner:did:x",
        "workflows:stage:real-user-effect",
    ],
)
def test_real_work_is_not_infrastructure(name):
    assert _is_infra_background_task(_FakeTask(name)) is False


@pytest.mark.asyncio
async def test_idle_gate_reason_carries_task_names_end_to_end(tmp_path):
    """The names must reach the reason string the coordinator actually emits,
    not just the helper.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()

    async def _never():
        await asyncio.sleep(3600)

    blocker = asyncio.create_task(_never(), name="signal_dispatch:blocking")
    agent._background_tasks = {blocker}
    try:
        state = feat._agent_appears_idle()
        assert state["idle"] is False
        assert "signal_dispatch:blocking" in state["reason"]
    finally:
        blocker.cancel()
        await asyncio.gather(blocker, return_exceptions=True)


# ---------------------------------------------------------------------------
# #2738 — a lost wake_delivered write must never pass for a successful one
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mark_wake_delivered_reports_whether_the_write_landed(tmp_path):
    """It previously returned ``None`` and discarded the rowcount, so callers
    could not tell a persisted flag from a lost one."""
    from kestrel_sovereign.features.restart_coordinator.store import (
        mark_wake_delivered,
    )

    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="r",
    )

    assert await mark_wake_delivered(backend, req.id) is True
    assert await mark_wake_delivered(backend, "no-such-request") is False


@pytest.mark.asyncio
async def test_lost_wake_delivered_write_is_reported_not_swallowed(
    tmp_path, caplog,
):
    """The failure used to be swallowed at DEBUG while the in-memory row was
    marked delivered anyway — so the row claimed a delivery the database never
    recorded, and the sweep re-emitted forever with nothing saying why."""
    feat, _agent = await _make_feature(tmp_path)
    ghost = SimpleNamespace(id="does-not-exist", wake_delivered=False)

    with caplog.at_level(logging.WARNING):
        await feat._mark_wake_delivered(ghost)

    assert ghost.wake_delivered is False, (
        "a write that matched no row must not report success"
    )
    assert any(
        "matched no row" in r.getMessage() for r in caplog.records
    ), "a lost wake_delivered write must be reported at WARNING"


@pytest.mark.asyncio
async def test_a_lost_write_never_claims_delivery_across_repeated_sweeps(
    tmp_path, caplog,
):
    """When the write is LOST the sweep keeps re-emitting — that is the retry
    guarantee working. What must not happen is the pre-fix behaviour, where the
    row was marked delivered in memory anyway.

    The happy path alone would NOT catch this: the pre-fix code's write also
    landed when nothing went wrong, and #2738 only manifests when it does not.
    """
    from kestrel_sovereign.features.restart_coordinator import feature as fm

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    await feat.initialize()

    async def _lost_write(db, request_id):
        return False

    original = fm.mark_wake_delivered
    fm.mark_wake_delivered = _lost_write
    try:
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                tasks = await feat._reap_post_restart_rows()
                if tasks:
                    await asyncio.gather(*tasks)
                await agent.drain_background_tasks()
    finally:
        fm.mark_wake_delivered = original

    row = await get_request(backend, req.id)
    assert row.wake_delivered is False, (
        "the row must never claim a delivery the database did not record"
    )
    assert any("matched no row" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_repeated_sweeps_emit_exactly_one_completion_wake(tmp_path):
    """With the write landing, repeated sweeps produce exactly ONE wake."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
    )
    await feat.initialize()

    for _ in range(5):
        tasks = await feat._reap_post_restart_rows()
        if tasks:
            await asyncio.gather(*tasks)
        await agent.drain_background_tasks()

    assert len(agent.process_input_calls) == 1
    assert (await get_request(backend, req.id)).wake_delivered is True


# ---------------------------------------------------------------------------
# #2667 — a dispatched restart that never happens must not vanish silently
# ---------------------------------------------------------------------------


def _dead_child(tmp_path, returncode=1, stderr="kestrel: no such command\n"):
    """A restart subprocess that exited instead of restarting the host.

    Carries a real stderr FILE, matching production: the child must outlive
    this process, so its stderr cannot be a pipe whose read end dies with us.
    """
    err_path = tmp_path / "restart.err"
    err_path.write_text(stderr)

    class _Dead:
        pid = 4242

        def __init__(self):
            self.returncode = returncode
            self._kestrel_stderr_path = str(err_path)

        def poll(self):
            return returncode

    return _Dead()


class _LiveChild:
    """A restart subprocess still running — the healthy case."""

    pid = 4243
    returncode = None

    def poll(self):
        return None


@pytest.mark.asyncio
async def test_dead_restart_child_returns_the_row_for_retry(tmp_path):
    """``Popen`` returning is not evidence the restart happened. A child that
    exits without restarting the host left the row ``executing`` forever with
    no error event and no notice to anyone (#2667).
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
        return_value=_dead_child(tmp_path),
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()

    row = await get_request(backend, req_id)
    assert row.status == "pending", "a failed dispatch must not stay executing"
    # The reason names the exit status AND the child's own complaint, which
    # used to go to DEVNULL.
    assert "exited 1" in row.status_reason
    assert "no such command" in row.status_reason


@pytest.mark.asyncio
async def test_dead_restart_child_rejects_authority_revoked_in_flight(
    tmp_path,
    monkeypatch,
):
    """The watchdog terminalizes a dead dispatch whose seal was revoked."""

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="revoke before child dies")
    req_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature,
        "_spawn_restart_subprocess",
        return_value=_dead_child(tmp_path),
    ):
        await feat.restart_coordinator()
    monkeypatch.setenv("KESTREL_API_KEY", "rotated-before-watchdog")
    await agent.drain_background_tasks()

    row = await get_request(backend, req_id)
    assert row.status == "rejected"
    assert "authority revoked" in row.status_reason
    assert "exited 1" in row.status_reason


@pytest.mark.asyncio
async def test_live_restart_child_leaves_the_row_executing(tmp_path):
    """The watchdog must RUN and decline to act on a restart still in flight.

    Asserting only "the row is still executing" would be toothless: with no
    watchdog at all the row stays executing for exactly that reason, so the
    test passes with and without the fix. It must show the watchdog was
    consulted and returned no failure.
    """
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    consulted = []
    real_check = feat._restart_dispatch_failure

    def _spy(proc):
        verdict = real_check(proc)
        consulted.append(verdict)
        return verdict

    feat._restart_dispatch_failure = _spy
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
        return_value=_LiveChild(),
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()

    assert consulted, "the watchdog never ran"
    assert all(v is None for v in consulted), (
        f"a live child must not be judged a failure; got {consulted}"
    )
    row = await get_request(backend, req_id)
    assert row.status == "executing"
    # Still tracked as in flight, so the reconciler leaves it alone too.
    assert req_id in feat._executing_since


class _SlowFailingChild:
    """A restart child that fails only as the host's whole stop ends.

    The case it stands for: ``kestrel terminate`` signals the host, waits out
    the stop deadline, sends a SIGKILL that does not take, waits the kill
    grace, and exits 1 with the host still running. Each ``poll`` is one
    watchdog interval later on ``clock``, so the child's lifetime is measured
    in the watchdog's own time.
    """

    pid = 4244

    def __init__(self, clock, *, lifetime, interval, stderr_path):
        self._clock = clock
        self._exits_at = clock.time() + lifetime
        self._interval = interval
        self._kestrel_stderr_path = str(stderr_path)
        self.returncode = None
        self.polls = 0

    def poll(self):
        self.polls += 1
        self._clock.advance(self._interval)
        if self._clock.time() >= self._exits_at:
            self.returncode = 1
        return self.returncode


async def _watch_a_slow_child(tmp_path, monkeypatch, *, lifetime):
    """Dispatch a restart whose child exits 1 after ``lifetime`` virtual seconds.

    Runs the production watch window, on a virtual clock, so a minute of the
    child's life costs nothing. Returns the child, the row once the watch has
    ended, and the window the watch ran under.
    """
    from types import SimpleNamespace as _Namespace

    from kestrel_sovereign.features.restart_coordinator import feature as feature_mod
    from tests.utils.virtual_clock import VirtualClock

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    clock = VirtualClock(time.monotonic())
    interval = feature_mod._DISPATCH_POLL_SECONDS
    virtual_time = _Namespace(
        **{name: getattr(time, name) for name in dir(time) if not name.startswith("_")}
    )
    virtual_time.monotonic = clock.time
    monkeypatch.setattr(feature_mod, "time", virtual_time)
    monkeypatch.setattr(feature_mod, "_DISPATCH_POLL_SECONDS", 0)

    err_path = tmp_path / "restart.err"
    err_path.write_text("host: PID 4100 is still running after SIGKILL\n")
    child = _SlowFailingChild(
        clock, lifetime=lifetime, interval=interval, stderr_path=err_path,
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
        return_value=child,
    ):
        await feat.restart_coordinator()
    await agent.drain_background_tasks()
    return child, await get_request(backend, req_id), feat._restart_dispatch_grace


@pytest.mark.asyncio
async def test_child_that_fails_at_the_end_of_the_host_stop_is_caught(
    tmp_path, monkeypatch,
):
    """The watch lasts as long as ``kestrel terminate``'s stop of the host.

    A restart that cannot stop this host exits only after giving it
    ``SERVER_TERMINATE_TIMEOUT_SECONDS``, a SIGKILL and
    ``SERVER_KILL_GRACE_SECONDS``. A watch that ends sooner misses the failure,
    and the row sits ``executing`` until the 600s stranded-row sweep (#3781).
    """
    from kestrel_sovereign.multi_agent.process_manager import (
        SERVER_KILL_GRACE_SECONDS,
        SERVER_TERMINATE_TIMEOUT_SECONDS,
    )

    child, row, _ = await _watch_a_slow_child(
        tmp_path, monkeypatch,
        lifetime=SERVER_TERMINATE_TIMEOUT_SECONDS + SERVER_KILL_GRACE_SECONDS,
    )

    assert child.returncode == 1, "the watch ended before the child exited"
    assert row.status == "pending", "the late failure was not recovered"
    assert "exited 1" in row.status_reason
    assert "still running after SIGKILL" in row.status_reason


@pytest.mark.asyncio
async def test_a_child_running_past_the_host_stop_is_left_to_the_sweep(
    tmp_path, monkeypatch,
):
    """The window is a bound, and the host's stop is all it covers.

    A child still running once that stop is over is not following
    ``kestrel terminate``'s timeline. The watch ends without acting and the
    row falls to the stranded-row sweep, which owns it from then on.
    """
    from kestrel_sovereign.features.restart_coordinator import feature as feature_mod

    child, row, window = await _watch_a_slow_child(
        tmp_path, monkeypatch,
        lifetime=feature_mod.RESTART_DISPATCH_GRACE_SECONDS
        + 2 * feature_mod._DISPATCH_POLL_SECONDS,
    )

    assert window == feature_mod.RESTART_DISPATCH_GRACE_SECONDS
    assert child.returncode is None, "the watch outlived its window"
    assert row.status == "executing"


def test_dispatch_watch_window_is_the_host_stop_budget():
    """One source of truth: the watch window is the stop ``kestrel terminate``
    gives the host, its deadline and then the kill grace, and it ends before
    the stranded-row sweep begins.

    A watch still running when the sweep returns the row to ``pending`` could
    see its old child exit after the next tick re-dispatched the row, and
    fail the new dispatch for it.
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        RESTART_DISPATCH_GRACE_SECONDS,
        STALE_EXECUTING_SECONDS,
    )
    from kestrel_sovereign.multi_agent.process_manager import (
        SERVER_KILL_GRACE_SECONDS,
        SERVER_TERMINATE_TIMEOUT_SECONDS,
    )

    assert RESTART_DISPATCH_GRACE_SECONDS == (
        SERVER_TERMINATE_TIMEOUT_SECONDS + SERVER_KILL_GRACE_SECONDS
    )
    assert RESTART_DISPATCH_GRACE_SECONDS < STALE_EXECUTING_SECONDS


@pytest.mark.asyncio
async def test_unverifiable_child_is_not_claimed_as_a_failure(tmp_path):
    """A handle that cannot report an integer exit status is not evidence of
    anything. Concluding failure from it would bounce live restarts."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    assert feat._restart_dispatch_failure(MagicMock()) is None


@pytest.mark.asyncio
async def test_stranded_executing_row_is_recovered_by_the_sweep(tmp_path):
    """The durable backstop. Before this, the coordinator scanned only
    pending/approved and ``cancel_restart_request`` refused executing rows, so
    a row whose restart never happened had NO path back — and the next
    unrelated restart would terminalize it as 'completed', reporting success
    for a restart that never ran (#2667).
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _PROCESS_BOOT_ID,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="stranded",
    )
    assert await claim_request_for_execution(
        backend,
        req,
        status="executing",
        status_reason="dispatching restart",
        executing_boot_id=_PROCESS_BOOT_ID,
    ) == "claimed"
    # Stamped by this process but with no dispatch in flight — nothing is
    # waiting on it and nothing else will ever move it.
    assert req.id not in feat._executing_since
    # This instance has been up past the grace window, so an untracked row is
    # genuinely orphaned rather than one a previous instance just started.
    from kestrel_sovereign.features.restart_coordinator.feature import (
        STALE_EXECUTING_SECONDS,
    )

    feat._instance_started_at -= STALE_EXECUTING_SECONDS + 1

    reset = await feat._reconcile_stranded_executing_rows()
    assert reset == [req.id]
    row = await get_request(backend, req.id)
    assert row.status == "pending"
    assert "did not happen" in row.status_reason


@pytest.mark.asyncio
async def test_stranded_row_rejects_authority_revoked_in_flight(
    tmp_path,
    monkeypatch,
):
    """The durable backstop terminalizes revoked in-flight authority."""

    from kestrel_sovereign.features.restart_coordinator.feature import (
        STALE_EXECUTING_SECONDS,
        _PROCESS_BOOT_ID,
    )

    feat, backend, _agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    req = await insert_request(
        backend,
        requested_by_agent="did:test:agent",
        reason="revoked stranded dispatch",
    )
    assert await claim_request_for_execution(
        backend,
        req,
        status="executing",
        status_reason="dispatching restart",
        executing_boot_id=_PROCESS_BOOT_ID,
    ) == "claimed"
    feat._instance_started_at -= STALE_EXECUTING_SECONDS + 1
    monkeypatch.setenv("KESTREL_API_KEY", "rotated-before-recovery")

    assert await feat._reconcile_stranded_executing_rows() == []
    row = await get_request(backend, req.id)
    assert row.status == "rejected"
    assert "authority revoked" in row.status_reason
    assert "did not happen" in row.status_reason


@pytest.mark.asyncio
async def test_reconciler_leaves_a_prior_boot_row_for_the_wake_sweep(tmp_path):
    """A row stamped by a PRIOR boot means the restart provably happened — it
    belongs to the post-restart wake sweep, not to stranded-row recovery."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="prior boot",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
        executing_boot_id="a-different-boot",
    )

    assert await feat._reconcile_stranded_executing_rows() == []
    row = await get_request(backend, req.id)
    assert row.status == "executing"


@pytest.mark.asyncio
async def test_reconciler_leaves_an_in_flight_dispatch_alone(tmp_path):
    """A dispatch this process started moments ago is in flight, not stuck."""
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _PROCESS_BOOT_ID,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="in flight",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
        executing_boot_id=_PROCESS_BOOT_ID,
    )
    feat._executing_since[req.id] = time.monotonic()

    assert await feat._reconcile_stranded_executing_rows() == []
    assert (await get_request(backend, req.id)).status == "executing"


@pytest.mark.asyncio
async def test_restart_child_stderr_is_a_file_not_a_pipe(tmp_path):
    """The restart child must OUTLIVE this process, so its stderr cannot be a
    pipe: the read end dies with us, and the child would take EPIPE on its next
    write — breaking the very restart we are performing. A chatty child would
    also block forever on a full pipe buffer nobody is reading.

    Exercises the real spawn path, not a double.
    """
    feat, _agent = await _make_feature(tmp_path)
    with patch(
        "kestrel_sovereign.features.restart_coordinator.feature.shutil.which",
        return_value="/bin/echo",
    ):
        proc = feat._spawn_restart_subprocess()
    try:
        assert proc.stderr is None, (
            "stderr must not be a pipe — it dies with this process"
        )
        # The assertion above is equally true of the old DEVNULL, so it alone
        # proves nothing. THIS is the discriminator: a real file on disk that
        # survives us and that the child can write to without blocking.
        path = proc._kestrel_stderr_path
        assert os.path.exists(path), "stderr must go to a real file"
    finally:
        proc.wait(timeout=10)
        feat._read_restart_stderr_tail(proc)

    # The tail read cleans the file up rather than leaking one per restart.
    assert not os.path.exists(path)


@pytest.mark.asyncio
async def test_dead_child_stderr_tail_is_read_and_cleaned_up(tmp_path):
    """The child's last line is the only evidence of why a dispatch failed,
    and reading it must not leave a file behind on every failure."""
    feat, _agent = await _make_feature(tmp_path)
    err = tmp_path / "boom.err"
    err.write_text("first line\nkestrel: boom\n")

    class _Dead:
        pid = 99
        _kestrel_stderr_path = str(err)

        def poll(self):
            return 7

    proc = _Dead()
    reason = feat._restart_dispatch_failure(proc)
    assert "exited 7" in reason
    assert "kestrel: boom" in reason
    assert not err.exists(), "the stderr file must not be left behind"


@pytest.mark.asyncio
async def test_boot_sweeps_stderr_files_orphaned_by_successful_restarts(
    tmp_path, monkeypatch,
):
    """A SUCCESSFUL restart kills this process before it can clean up its
    child's stderr file, so those are orphaned by definition. Boot is the only
    place that can collect them; without this it is one file per restart,
    forever. A recent file must survive — it may belong to a live dispatch.
    """
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    old = tmp_path / "kestrel-restart-old.err"
    new = tmp_path / "kestrel-restart-new.err"
    unrelated = tmp_path / "something-else.err"
    for p in (old, new, unrelated):
        p.write_text("x")
    os.utime(old, (0, 0))
    os.utime(unrelated, (0, 0))

    removed = RestartCoordinatorFeature._sweep_orphaned_restart_stderr()

    assert removed == 1
    assert not old.exists()
    assert new.exists(), "a recent file may belong to a dispatch in flight"
    assert unrelated.exists(), "the sweep must not touch unrelated files"


@pytest.mark.asyncio
async def test_reconciler_cannot_reset_a_dispatch_mid_transition(tmp_path):
    """TOCTOU guard, probing the actual window.

    The durable execution claim awaits. If the in-flight record is written AFTER it
    returns, there is a window where the row is durably ``executing`` under
    this boot id with NO entry in ``_executing_since`` — and the reconciler
    treats exactly that as an orphan. A cron tick landing there resets a
    dispatch that is very much alive.

    This runs the reconciler INSIDE that window (from within the execution claim,
    immediately after the executing row commits) rather than after the fact,
    which is the only placement that can tell the two orderings apart.
    """
    from kestrel_sovereign.features.restart_coordinator import feature as fm

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    real_claim = fm.claim_request_for_execution
    fired = {"count": 0}

    async def _reconcile_inside_the_window(db, request, **kwargs):
        result = await real_claim(db, request, **kwargs)
        if kwargs.get("status") == "executing" and result == "claimed":
            # A concurrent cron tick, arriving at the worst possible moment.
            fired["count"] += 1
            await feat._reconcile_stranded_executing_rows()
        return result

    fm.claim_request_for_execution = _reconcile_inside_the_window
    try:
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
            return_value=_LiveChild(),
        ):
            await feat.restart_coordinator()
        await agent.drain_background_tasks()
    finally:
        fm.claim_request_for_execution = real_claim

    assert fired["count"] == 1, "the window was never exercised"
    row = await get_request(backend, req_id)
    assert row.status == "executing", (
        "a concurrent reconciler reset a dispatch that was still in flight"
    )


@pytest.mark.asyncio
async def test_a_fresh_instance_does_not_orphan_a_previous_ones_dispatch(
    tmp_path,
):
    """The boot id is module-scoped but ``_executing_since`` is per-INSTANCE.
    A feature reload inside the same process therefore starts with an empty
    map, and the untracked-row branch does no age check of its own — so
    without a guard it would reset a dispatch the previous instance started
    moments ago, on the first tick.
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _PROCESS_BOOT_ID,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="in flight",
    )
    await update_status(
        backend, req.id, status="executing",
        expected_current_status="pending",
        executing_boot_id=_PROCESS_BOOT_ID,
    )

    # Simulate the reload: same process, brand-new feature instance.
    reloaded = RestartCoordinatorFeature(agent)
    await reloaded.initialize()
    assert req.id not in reloaded._executing_since

    assert await reloaded._reconcile_stranded_executing_rows() == [], (
        "a just-reloaded instance must not orphan a live dispatch"
    )
    assert (await get_request(backend, req.id)).status == "executing"


@pytest.mark.asyncio
async def test_repeated_dispatch_failures_stop_rather_than_flap(tmp_path):
    """Returning the row to `pending` means the next tick re-dispatches. For a
    permanently broken restart that turns "stuck forever" into "flaps forever"
    — a doomed subprocess every minute, each with its own status event. After
    a few identical failures the request is rejected terminally instead.
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        MAX_RESTART_DISPATCH_ATTEMPTS,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    created = await feat.request_restart(reason="ship")
    req_id = created.data["request"]["id"]

    for _ in range(MAX_RESTART_DISPATCH_ATTEMPTS):
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
            return_value=_dead_child(tmp_path),
        ):
            await feat.restart_coordinator()
        await agent.drain_background_tasks()

    row = await get_request(backend, req_id)
    assert row.status == "rejected", (
        f"expected a terminal reject after "
        f"{MAX_RESTART_DISPATCH_ATTEMPTS} failures, got {row.status}"
    )
    assert "giving up" in row.status_reason
    assert row.completed_at is not None


# ---------------------------------------------------------------------------
# #2774 — schema migration is one atomic step, and a wake's DISPATCH is
# recorded separately from its DELIVERY.
#
# ``wake_delivered`` only flips once the woken cognition turn returns
# Status.OK, i.e. strictly after that turn ends. So the turn a wake wakes can
# never observe the flag as true, and a row mid-delivery is indistinguishable
# from one whose wake never fired at all. That made the field unusable as
# negative evidence — the report that opened #2774 was a row recording
# ``wake_delivered: false`` for a wake whose own consumer was reading it.
# ---------------------------------------------------------------------------


# The #1512 schema, before anything in ``_ADDED_COLUMNS`` existed.
_ORIGINAL_1512_COLUMNS = (
    "id TEXT PRIMARY KEY, requested_by_agent TEXT NOT NULL, "
    "reason TEXT NOT NULL, requested_at TEXT NOT NULL, "
    "desired_window TEXT DEFAULT '', urgency TEXT DEFAULT 'normal', "
    "policy TEXT DEFAULT 'idle_agents_only', status TEXT DEFAULT 'pending', "
    "status_reason TEXT DEFAULT '', completed_at TEXT"
)


async def _db_at_schema(tmp_path, filename, *, through_column=None):
    """A ``restart_requests`` table frozen at a historical schema point.

    ``through_column`` names the newest ``_ADDED_COLUMNS`` entry the table
    has; everything after it is absent, exactly as on a database last touched
    by that release. ``None`` gives the original #1512 table.

    Derived from ``_ADDED_COLUMNS`` rather than hand-copied so a test cannot
    quietly describe a schema that never shipped.
    """
    from kestrel_sovereign.features.restart_coordinator.store import (
        _ADDED_COLUMNS,
    )

    cols = [_ORIGINAL_1512_COLUMNS]
    if through_column is not None:
        names = [c for c, _ in _ADDED_COLUMNS]
        assert through_column in names, (
            f"{through_column} is not an _ADDED_COLUMNS entry"
        )
        for col, col_def in _ADDED_COLUMNS:
            cols.append(f"{col} {col_def}")
            if col == through_column:
                break

    raw = SQLiteBackend(str(tmp_path / filename))
    await raw.connect()
    db = _track_test_database(AsyncDatabase(raw))
    await db.execute(f"CREATE TABLE restart_requests ({', '.join(cols)})")
    return db


async def _insert_raw(db, request_id, **cols):
    """Insert a row through raw SQL, bypassing the store's column contract.

    Migration tests must be able to write rows a *pre-migration* build could
    have written, which ``insert_request`` cannot express.
    """
    fields = {
        "id": request_id,
        "requested_by_agent": "did:test:agent",
        "reason": "r",
        "requested_at": "t",
        **cols,
    }
    names = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    await db.execute(
        f"INSERT INTO restart_requests ({names}) VALUES ({marks})",
        tuple(fields.values()),
    )


@pytest.mark.asyncio
async def test_migrated_pending_request_requires_escalation_acknowledgement(
    tmp_path,
):
    db = await _db_at_schema(
        tmp_path, "legacy-escalation.db", through_column="wake_dispatch_count",
    )
    await _insert_raw(db, "legacy-pending", status="pending")

    await ensure_restart_requests_table(db)

    row = await get_request(db, "legacy-pending")
    assert row.first_blocked_at == ""
    assert row.escalation_acknowledged is False


@pytest.mark.asyncio
async def test_an_interrupted_backfill_rolls_back_its_column_too(
    tmp_path, monkeypatch,
):
    """A column and its legacy backfill land together or not at all.

    The previous implementation ran each ALTER as its own statement and
    inferred "already migrated" from the column merely existing. A process
    that died between the ALTER committing and the backfill running left a
    state no later boot could detect: the column was present, so every
    subsequent boot skipped the backfill forever. For ``wake_delivered`` that
    means every historical completed restart stays eligible for the sweep and
    gets re-woken, every tick, permanently.

    One transaction removes that state from the state space rather than adding
    a ledger to detect it.
    """
    from kestrel_sovereign.features.restart_coordinator import store as rc_store

    db = await _db_at_schema(
        tmp_path, "interrupted.db", through_column="origin_session_id",
    )
    await _insert_raw(db, "old-done", status="completed", completed_at="t")

    broken = dict(rc_store._COLUMN_BACKFILLS)
    broken["wake_delivered"] = (
        "UPDATE restart_requests SET no_such_column = 1", (),
    )
    monkeypatch.setattr(rc_store, "_COLUMN_BACKFILLS", broken)

    with pytest.raises(Exception):
        await ensure_restart_requests_table(db)

    assert not await db._column_exists("restart_requests", "wake_delivered"), (
        "the column must roll back with its own failed backfill — committing "
        "it strands the backfill permanently, because every later boot sees "
        "the column and skips"
    )

    # The next boot, with the backfill working, completes the whole migration.
    monkeypatch.undo()
    await ensure_restart_requests_table(db)
    assert await db._column_exists("restart_requests", "wake_delivered")
    assert (await get_request(db, "old-done")).wake_delivered is True, (
        "the retry must run the backfill it previously rolled back"
    )


@pytest.mark.asyncio
async def test_a_failed_alter_is_never_mistaken_for_an_existing_column(
    tmp_path, monkeypatch,
):
    """An ALTER that fails for a real reason must fail the migration.

    The previous code wrapped every ALTER in ``except Exception: continue``
    with the comment "column already exists — expected on every non-first
    run". A lock timeout, disk pressure, or a Postgres permission error is
    indistinguishable there, and because every SELECT projects the full column
    list, one silently-skipped ALTER makes each subsequent read raise for the
    rest of the boot while this function still reports the table ready.
    """
    db = await _db_at_schema(
        tmp_path, "failed-alter.db", through_column="origin_session_id",
    )

    async def _disk_full(self, table, column, col_def):
        raise OSError("disk full")

    monkeypatch.setattr(AsyncDatabase, "_migrate_add_column", _disk_full)

    with pytest.raises(Exception, match="disk full"):
        await ensure_restart_requests_table(db)


@pytest.mark.asyncio
async def test_a_silently_skipped_column_fails_instead_of_reporting_ready(
    tmp_path, monkeypatch,
):
    """The post-migration check is what makes "table ready" mean something.

    Modelled on an ALTER that neither raises nor adds the column — the shape a
    mis-scoped Postgres ``information_schema`` lookup produces, where the
    migration is skipped as already-applied and any verification asking the
    same wrong question agrees.
    """
    db = await _db_at_schema(
        tmp_path, "skipped.db", through_column="origin_session_id",
    )
    real = AsyncDatabase._migrate_add_column

    async def _skip_one(self, table, column, col_def):
        if column == "wake_dispatch_count":
            return
        await real(self, table, column, col_def)

    monkeypatch.setattr(AsyncDatabase, "_migrate_add_column", _skip_one)

    with pytest.raises(Exception, match="wake_dispatch_count"):
        await ensure_restart_requests_table(db)

    monkeypatch.undo()
    assert not await db._column_exists("restart_requests", "wake_delivered"), (
        "a migration that cannot complete must leave nothing behind, so the "
        "next boot starts from the same place rather than a partial schema"
    )


@pytest.mark.asyncio
async def test_the_dispatch_sentinel_marks_delivered_rows_not_completed_ones(
    tmp_path,
):
    """Legacy rows get dispatch evidence only where a wake actually landed.

    ``pre-migration`` means "delivered under the old flow; whether a wake was
    dispatched is unrecoverable" — it is deliberately not a claim that one
    was, because some of those rows provably had none (a host with no usable
    dispatcher marks a row delivered without sending anything). Its job is to
    keep '' meaning "no wake was ever dispatched for this row", which is the
    negative evidence #2774 needs.

    So the sentinel is keyed on ``wake_delivered``, never on ``status``: a
    completed-but-undelivered row is one the sweep is still retrying.
    """
    from kestrel_sovereign.features.restart_coordinator.store import (
        PRE_MIGRATION_BOOT_ID,
    )

    db = await _db_at_schema(
        tmp_path, "sentinel.db", through_column="wake_delivered",
    )
    await _insert_raw(
        db, "delivered", status="completed", completed_at="t", wake_delivered=1,
    )
    await _insert_raw(
        db, "undelivered", status="completed", completed_at="t",
        wake_delivered=0,
    )

    await ensure_restart_requests_table(db)

    assert (
        await get_request(db, "delivered")
    ).wake_dispatch_boot_id == PRE_MIGRATION_BOOT_ID
    assert (await get_request(db, "undelivered")).wake_dispatch_boot_id == "", (
        "a completed row whose wake never landed is still being retried; "
        "stamping it would forge evidence of a dispatch that never happened"
    )


@pytest.mark.asyncio
async def test_the_sentinel_backfill_never_reruns_on_a_migrated_database(
    tmp_path,
):
    """Backfills are gated on the schema, so they cannot touch live rows twice.

    A wake dispatched after the migration whose stamp was lost (the same
    SQLite lock contention that cost #2660 its 2,045 signal_log writes) leaves
    a delivered row with an empty stamp — indistinguishable, by value, from a
    legacy row. Any gate other than "am I the one adding this column" re-runs
    the sentinel over it and invents a dispatch record.
    """
    # The case with teeth: a LATER column is still missing, so the migration
    # runs for real rather than short-circuiting on the fast path. The
    # sentinel's own column is already present, so its backfill must not fire.
    db = await _db_at_schema(
        tmp_path, "partial.db", through_column="wake_dispatch_boot_id",
    )
    await _insert_raw(
        db, "stamp-lost", status="completed", completed_at="t",
        wake_delivered=1, wake_dispatch_boot_id="",
    )

    await ensure_restart_requests_table(db)

    assert await db._column_exists("restart_requests", "wake_dispatch_count"), (
        "the missing column must still be added — this is a real migration"
    )
    assert (await get_request(db, "stamp-lost")).wake_dispatch_boot_id == "", (
        "this row was delivered by the CURRENT code, which stamps on "
        "dispatch; an empty stamp here is a lost write, not a legacy row"
    )

    # And on a fully-migrated database the migration is not entered at all.
    # ``ensure_restart_requests_table`` runs on every agent init, and entering
    # takes SQLite's single writer slot (BEGIN IMMEDIATE) — the same
    # every-boot cost #2649 gated its ownership backfills behind.
    fresh = await _backend(tmp_path)
    await _insert_raw(
        fresh, "post-migration", status="completed", completed_at="t",
        wake_delivered=1,
    )
    with patch.object(
        AsyncDatabase, "migration_lock", side_effect=AssertionError(
            "a database with nothing missing must not take the writer slot"
        ),
    ):
        await ensure_restart_requests_table(fresh)
    assert (
        await get_request(fresh, "post-migration")
    ).wake_dispatch_boot_id == ""


@pytest.mark.asyncio
async def test_every_dispatch_is_counted_so_a_wake_storm_shows_in_the_row(
    tmp_path,
):
    """#2738 was ~18 re-emissions inside one boot. Recording only the first
    dispatch would have shown a single timestamp for the whole event."""
    from kestrel_sovereign.features.restart_coordinator.store import (
        mark_wake_dispatched,
    )

    db = await _backend(tmp_path)
    req = await insert_request(
        db, requested_by_agent="did:test:agent", reason="storm",
    )

    for i in range(3):
        assert await mark_wake_dispatched(
            db, req.id, dispatched_at=f"t{i}", boot_id="boot-1",
        ) is True

    row = await get_request(db, req.id)
    assert row.wake_dispatch_count == 3
    assert row.wake_dispatched_at == "t2", "the stamp is the LATEST dispatch"
    assert row.wake_dispatch_boot_id == "boot-1"

    assert await mark_wake_dispatched(
        db, "no-such-request", dispatched_at="t", boot_id="boot-1",
    ) is False, "a write that matched no row must report that it did not land"


@pytest.mark.asyncio
async def test_the_dispatch_is_stamped_before_the_signal_is_handed_over(
    tmp_path, monkeypatch,
):
    """Ordering, asserted directly rather than inferred from a race.

    ``enqueue_signal`` starts the dispatch immediately, so every await after
    it is a point at which the woken turn may already be running and reading
    the row. Stamping afterwards — even one await later — races the very
    reader the stamp exists for, and on a Postgres pool the two run on
    different connections concurrently. Observing the stamp from inside the
    turn (the test below) can pass on timing alone; this pins the mechanism.
    """
    import kestrel_sovereign.features.restart_coordinator.feature as fm

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing", expected_current_status="pending",
    )
    await feat.initialize()

    order: list[str] = []
    real_enqueue = agent.dispatcher.enqueue_signal
    real_mark = fm.mark_wake_dispatched

    def _record_enqueue(signal, **kwargs):
        order.append("enqueue")
        return real_enqueue(signal, **kwargs)

    async def _record_mark(*args, **kwargs):
        order.append("stamp")
        return await real_mark(*args, **kwargs)

    agent.dispatcher.enqueue_signal = _record_enqueue
    monkeypatch.setattr(fm, "mark_wake_dispatched", _record_mark)

    await asyncio.gather(*await feat.on_agent_ready())

    assert order == ["stamp", "enqueue"], (
        f"the dispatch stamp must be durable before the dispatcher can start "
        f"the turn that reads it; got {order}"
    )


@pytest.mark.asyncio
async def test_the_woken_turn_can_see_that_its_own_wake_was_dispatched(
    tmp_path,
):
    """The whole point of #2774, asserted from inside the woken turn.

    ``wake_delivered`` is set from the acknowledgement of ``handle.wait()``,
    which resolves only after ``process_input`` returns — so during the turn
    it is necessarily still 0. Reading it there and concluding "no wake fired"
    is what made the reported row contradict its own consumer. The dispatch
    stamp is written before the turn starts and answers the question the flag
    structurally cannot.
    """
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _PROCESS_BOOT_ID,
    )

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing", expected_current_status="pending",
    )

    seen: dict = {}
    original = agent.process_input

    async def _observe_from_inside_the_turn(prompt, session_id=None):
        row = await get_request(backend, req.id)
        seen["dispatched_at"] = row.wake_dispatched_at
        seen["boot_id"] = row.wake_dispatch_boot_id
        seen["count"] = row.wake_dispatch_count
        seen["delivered"] = row.wake_delivered
        return await original(prompt, session_id=session_id)

    agent.process_input = _observe_from_inside_the_turn

    await feat.initialize()
    await asyncio.gather(*await feat.on_agent_ready())

    assert seen, "the wake never reached a turn"
    assert seen["dispatched_at"], (
        "the dispatch must be stamped BEFORE handle.wait() runs the turn; "
        "stamped afterwards it is invisible to the turn that would read it"
    )
    assert seen["boot_id"] == _PROCESS_BOOT_ID
    assert seen["count"] == 1
    assert seen["delivered"] is False, (
        "wake_delivered cannot be true inside the turn its own wake started — "
        "that asymmetry is what #2774 reported, not a bug to fix here"
    )

    # And delivery is still recorded once the turn returns.
    assert (await get_request(backend, req.id)).wake_delivered is True


@pytest.mark.asyncio
async def test_a_lost_dispatch_stamp_is_reported_and_never_blocks_the_wake(
    tmp_path, caplog,
):
    """Observability is best-effort, but its failure is not silent.

    These columns exist to BE the record of a dispatch, so dropping the write
    without a word is the same asymmetry that made ``wake_delivered``
    untrustworthy.
    """
    feat, _ = await _make_feature(tmp_path)
    ghost = SimpleNamespace(
        id="does-not-exist", wake_dispatched_at="",
        wake_dispatch_boot_id="", wake_dispatch_count=0,
    )

    with caplog.at_level(logging.WARNING):
        await feat._mark_wake_dispatched(ghost)

    assert ghost.wake_dispatched_at == "", (
        "the in-memory row must not claim a stamp the database rejected"
    )
    assert ghost.wake_dispatch_count == 0
    assert any(
        "wake dispatch stamp" in r.getMessage() for r in caplog.records
    ), "a lost dispatch stamp must be reported at WARNING"


@pytest.mark.asyncio
async def test_an_unusable_schema_disables_coordinator_storage_for_the_boot(
    tmp_path,
):
    """Fail closed. A half-migrated table makes every read raise, so carrying
    on with the handle leaves the feature reporting itself enabled while
    waking nobody for the entire boot — the failure mode the store's
    post-migration check exists to catch, reintroduced one level up."""
    backend = await _backend(tmp_path)
    agent = _make_agent(backend)
    feat = RestartCoordinatorFeature(agent)

    with patch(
        "kestrel_sovereign.features.restart_coordinator.feature."
        "ensure_restart_requests_table",
        side_effect=RuntimeError(
            "restart_requests is missing column(s) after migration: "
            "wake_dispatched_at"
        ),
    ), patch(
        "kestrel_sovereign.features.restart_coordinator.feature."
        "ensure_restart_status_events_table",
    ) as events_table:
        await feat.initialize()

    assert feat._db is None, (
        "an unusable schema must drop the storage handle, not just log"
    )
    events_table.assert_not_called()

    result = await feat.list_restart_requests()
    assert result.status is ToolResultStatus.ERROR
    assert "storage unavailable" in result.error


@pytest.mark.asyncio
async def test_a_lost_delivered_write_storms_but_never_claims_delivery(
    tmp_path, caplog, monkeypatch,
):
    """The #2738 mechanism end to end, with the write LOST.

    Re-emission is not the bug — it is the retry guarantee, and it is supposed
    to keep going while the flag reads 0. The bug was the pre-fix behaviour
    where the failed write was swallowed at DEBUG and the in-memory row was
    marked delivered anyway, so the row claimed a delivery the database never
    recorded. #2660 documents 2,045 signal_log writes lost to SQLite lock
    contention, so a lost write is not hypothetical.

    NOTE the logging is deliberately NOT one line per re-emission.
    ``_mark_wake_delivered`` is only reached when the ack supervisor observes
    ``Status.OK``; a re-dispatch that coalesces into an in-flight ack never
    gets there and leaves no log line. The storm is therefore visible in full
    only through ``wake_dispatch_count`` (#2774) — which is precisely what
    that column was added for. Both numbers are asserted exactly, so a change
    to either is caught rather than absorbed.
    """
    from kestrel_sovereign.features.restart_coordinator import feature as fm

    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="pre-restart",
    )
    await update_status(
        backend, req.id, status="executing", expected_current_status="pending",
    )
    await feat.initialize()

    async def _lost_write(db, request_id):
        """The write reports, truthfully, that it matched no row."""
        return False

    monkeypatch.setattr(fm, "mark_wake_delivered", _lost_write)

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            wake_tasks = await feat._reap_post_restart_rows()
            if wake_tasks:
                await asyncio.gather(*wake_tasks)
            await agent.drain_background_tasks()

    row = await get_request(backend, req.id)
    assert row.wake_delivered is False, (
        "the row must never claim a delivery the database did not record"
    )
    assert row.wake_dispatch_count == 3, (
        "the retry is intact and the row itself records the storm"
    )

    lost = [r for r in caplog.records if "matched no row" in r.getMessage()]
    assert len(lost) == 1, (
        f"exactly one dispatch reached the ack path; the other two coalesced "
        f"without reaching it (see docstring). Got {len(lost)} warnings"
    )


# ---------------------------------------------------------------------------
# Self-scoped reads route through the shared DID guard (#3251)
# ---------------------------------------------------------------------------

_SCOPE_DID = "did:test:scope-owner"
_NOT_A_DID = "display-id-not-a-did"


async def _scoped_feature(tmp_path, *, did=_SCOPE_DID):
    """A feature whose agent's ``did`` and ``agent_id`` DIFFER (or whose
    ``did`` is absent), so a site that reads the wrong field binds a value
    the assertion can see."""
    feat, backend = await _make_feature(tmp_path, did=_SCOPE_DID)
    feat.agent = SimpleNamespace(**{**vars(feat.agent), "did": did, "agent_id": _NOT_A_DID})
    return feat, backend


def _status_req():
    return SimpleNamespace(
        id="req-scope", requested_by_agent="", operation="restart_only",
        urgency="normal", policy="idle_agents_only",
    )


@pytest.mark.asyncio
async def test_grant_delegation_checks_the_subject_against_the_did(tmp_path):
    import kestrel_sovereign.features.restart_coordinator.feature as rc  # noqa: F401

    feat, _backend = await _scoped_feature(tmp_path)
    granted = await feat.grant_restart_delegation(subject_agent_did=_SCOPE_DID, operation="restart_only")
    assert granted.status is ToolResultStatus.OK, granted.error
    # A well-formed DID that is not this agent's: the subject check compares
    # against the guard's DID, so a site reading agent_id would accept it.
    mismatched = await feat.grant_restart_delegation(subject_agent_did="did:test:someone-else", operation="restart_only")
    assert mismatched.error and "must identify this agent" in mismatched.error


@pytest.mark.asyncio
async def test_grant_delegation_refuses_without_a_did(tmp_path):
    from kestrel_sovereign.features.restart_coordinator.store import (
        list_restart_delegations as stored_delegations,
    )

    feat, backend = await _scoped_feature(tmp_path, did=None)
    result = await feat.grant_restart_delegation(subject_agent_did=_SCOPE_DID, operation="restart_only")
    assert result.error and "durable identity" in result.error
    assert result.data == {"created": False}
    assert await stored_delegations(backend, subject_agent_did=_SCOPE_DID) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("did", [None, "", 7])
async def test_request_restart_refuses_without_a_did_before_any_authority_work(tmp_path, did):
    feat, backend = await _scoped_feature(tmp_path, did=did)
    result = await feat.request_restart(reason="identity-less request")
    assert result.error and "durable identity" in result.error
    assert result.data == {"created": False}
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_request_restart_binds_the_did_not_agent_id(tmp_path):
    feat, backend = await _scoped_feature(tmp_path)
    result = await feat.request_restart(reason="scoped request")
    assert result.status is ToolResultStatus.OK, result.error
    rows = await list_requests(backend)
    assert [row.requested_by_agent for row in rows] == [_SCOPE_DID]


@pytest.mark.asyncio
async def test_list_delegations_scopes_by_the_did(tmp_path, monkeypatch):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path)
    seen = []

    async def fake_list(db, *, subject_agent_did):
        seen.append(subject_agent_did)
        return []

    monkeypatch.setattr(rc, "list_restart_delegations", fake_list)
    result = await feat.list_restart_delegations()
    assert result.error is None, result.error
    assert seen == [_SCOPE_DID]


@pytest.mark.asyncio
async def test_list_delegations_refuses_without_a_did(tmp_path, monkeypatch):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path, did=None)
    called = AsyncMock(return_value=[])
    monkeypatch.setattr(rc, "list_restart_delegations", called)
    result = await feat.list_restart_delegations()
    assert result.error and "durable identity" in result.error
    called.assert_not_awaited()


@pytest.mark.asyncio
async def test_status_event_is_attributed_to_the_did(tmp_path, monkeypatch):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path)
    built = []
    monkeypatch.setattr(rc, "build_restart_status_event", lambda req, **kw: built.append(kw) or {"state": kw["state"]})
    recorded = AsyncMock()
    monkeypatch.setattr(rc, "record_status_event", recorded)
    feat._resolve_requesting_agent_name = lambda requester: ""
    await feat._emit_status_event(_status_req(), state="pending")
    assert [kw["agent_did"] for kw in built] == [_SCOPE_DID]
    recorded.assert_awaited_once()
    assert recorded.await_args.kwargs["agent_id"] == _SCOPE_DID


@pytest.mark.asyncio
async def test_status_event_is_not_emitted_without_a_did(tmp_path, monkeypatch, caplog):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path, did=None)
    built = AsyncMock()
    monkeypatch.setattr(rc, "build_restart_status_event", built)
    recorded = AsyncMock()
    monkeypatch.setattr(rc, "record_status_event", recorded)
    with caplog.at_level("WARNING", logger="kestrel_sovereign.features.restart_coordinator.feature"):
        await feat._emit_status_event(_status_req(), state="pending")
    built.assert_not_called()
    recorded.assert_not_awaited()
    dropped = [r.getMessage() for r in caplog.records if "identity unavailable" in r.getMessage()]
    assert dropped and "req-scope" in dropped[0], dropped


@pytest.mark.asyncio
async def test_interrupted_update_reset_scopes_by_the_did(tmp_path, monkeypatch):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path)
    reader = AsyncMock(return_value=[])
    monkeypatch.setattr(rc, "list_requests", reader)
    await feat._reset_interrupted_updates()
    reader.assert_awaited_once()
    assert reader.await_args.kwargs["agent_id"] == _SCOPE_DID


@pytest.mark.asyncio
@pytest.mark.parametrize("did", [None, "", 7])
async def test_interrupted_update_reset_never_reads_with_an_empty_scope(tmp_path, monkeypatch, did):
    """``list_requests`` omits the agent predicate for a falsy scope and would
    read every agent's rows; the refusal must stand in front of it."""
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path, did=did)
    reader = AsyncMock(return_value=[])
    monkeypatch.setattr(rc, "list_requests", reader)
    await feat._reset_interrupted_updates()
    reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_post_restart_reap_scopes_by_the_did(tmp_path, monkeypatch):
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path)
    reader = AsyncMock(return_value=[])
    monkeypatch.setattr(rc, "list_requests_needing_wake", reader)
    assert await feat._reap_post_restart_rows() == []
    reader.assert_awaited_once()
    assert reader.await_args.kwargs["agent_id"] == _SCOPE_DID


@pytest.mark.asyncio
@pytest.mark.parametrize("did", [None, "", 7])
async def test_post_restart_reap_never_reads_with_an_empty_scope(tmp_path, monkeypatch, did):
    """``list_requests_needing_wake`` has the same truthiness gate; an empty
    scope would sweep and wake every agent's rows."""
    import kestrel_sovereign.features.restart_coordinator.feature as rc

    feat, _backend = await _scoped_feature(tmp_path, did=did)
    reader = AsyncMock(return_value=[])
    monkeypatch.setattr(rc, "list_requests_needing_wake", reader)
    assert await feat._reap_post_restart_rows() == []
    reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_requester_id_is_the_did_or_nothing(tmp_path):
    feat, _backend = await _scoped_feature(tmp_path)
    assert feat._agent_requester_id() == _SCOPE_DID
    for did in (None, "", 7):
        feat.agent = SimpleNamespace(**{**vars(feat.agent), "did": did})
        assert feat._agent_requester_id() is None


@pytest.mark.asyncio
async def test_request_readers_see_what_the_writer_wrote_for_a_padded_did(tmp_path):
    """The requester read routes through the same guard as the writer, so
    the two agree on the raw value. A whitespace-padded DID is the one
    input on which the old stripping reader disagreed with the writer and
    silently listed nothing."""
    padded = f"  {_SCOPE_DID}  "
    feat, backend = await _scoped_feature(tmp_path, did=padded)
    written = await feat.request_restart(reason="padded requester")
    assert written.status is ToolResultStatus.OK, written.error
    assert [row.requested_by_agent for row in await list_requests(backend)] == [padded]
    listed = await feat.list_restart_requests()
    assert listed.status is ToolResultStatus.OK, listed.error
    assert listed.data["count"] == 1
    assert feat._agent_requester_id() == padded


# ---------------------------------------------------------------------------
# Agent-requested restarts (#3339)
#
# Doctrine: an agent can request a whole-host restart from its own work; the
# coordinator's idle/timeout gate is the control. With no sovereign caller and
# no delegation, a request inside the agent-requestable bounds is sealed on the
# ``agent_request`` basis; anything wider still needs sovereign authority.
# ---------------------------------------------------------------------------


_AGENT_UPDATE = {
    "operation": "update_then_restart",
    "update_profile": "sovereign_local_uv_sync",
    "target_ref": "main",
}


def _point_origin_head(checkout, branch):
    from kestrel_sovereign.features.restart_coordinator import update_profiles

    subprocess.run(
        [
            "git", "-C", str(checkout), "symbolic-ref",
            "refs/remotes/origin/HEAD", f"refs/remotes/origin/{branch}",
        ],
        check=True,
        capture_output=True,
    )
    update_profiles.clear_checkout_default_branch_cache()


_GIT_IDENTITY = (
    "-c", "user.email=restart-test@example.test",
    "-c", "user.name=restart-test",
    "-c", "commit.gpgsign=false",
    "-c", "tag.gpgsign=false",
)


def _run_git(*args):
    subprocess.run(["git", *_GIT_IDENTITY, *args], check=True, capture_output=True)


def _agent_default_checkout(tmp_path, monkeypatch, *, default_branch="main"):
    """A real clone of a throwaway bare origin, standing in for this host's
    Sovereign checkout. ``tmp_path / "seed"`` can push new refs to origin."""
    from kestrel_sovereign.features.restart_coordinator import (
        feature as feature_module,
        update_profiles,
    )

    seed = tmp_path / "seed"
    origin = tmp_path / "origin.git"
    checkout = tmp_path / "sovereign-default"
    _run_git("init", "-q", "-b", "main", str(seed))
    _run_git("-C", str(seed), "commit", "-q", "--allow-empty", "-m", "base")
    _run_git("init", "-q", "--bare", "-b", "main", str(origin))
    _run_git(
        "-C", str(seed), "push", "-q", str(origin),
        "refs/heads/main:refs/heads/main",
    )
    _run_git("clone", "-q", str(origin), str(checkout))
    if default_branch is None:
        _run_git(
            "-C", str(checkout), "symbolic-ref", "-d", "refs/remotes/origin/HEAD",
        )
    elif default_branch != "main":
        _point_origin_head(checkout, default_branch)
    update_profiles.clear_checkout_default_branch_cache()
    path = str(checkout.resolve())
    monkeypatch.setattr(update_profiles, "default_sovereign_repo_path", lambda: path)
    monkeypatch.setattr(feature_module, "default_sovereign_repo_path", lambda: path)
    return path


def _tag_on_origin(tmp_path, name, *, fetch_into_checkout=False):
    """Push a tag named like the branch to origin (optionally fetch it)."""
    seed = tmp_path / "seed"
    _run_git("-C", str(seed), "tag", name)
    _run_git(
        "-C", str(seed), "push", "-q", str(tmp_path / "origin.git"),
        f"refs/tags/{name}:refs/tags/{name}",
    )
    if fetch_into_checkout:
        _run_git(
            "-C", str(tmp_path / "sovereign-default"),
            "fetch", "-q", "--tags", "origin",
        )


def _resigned(row, mutate):
    """Evidence re-signed under the host key after ``mutate`` edits it.

    Models a seal the host itself produced with those contents, so only the
    agent-request checks (not the HMAC) can refuse it.
    """
    from kestrel_sovereign.features.restart_coordinator import authority

    document = json.loads(row.authority_evidence)
    mutate(document)
    return (
        authority._canonical(document).decode("utf-8"),
        authority._signature(document),
    )


async def _write_evidence(backend, request_id, evidence, signature):
    await backend.execute(
        "UPDATE restart_requests SET authority_evidence = ?, "
        "authority_signature = ? WHERE id = ?",
        (evidence, signature, request_id),
    )


@pytest.mark.asyncio
async def test_agent_restart_only_without_caller_is_sealed_verified_and_executes(
    tmp_path,
):
    feat, backend = await _make_feature(tmp_path)

    with caller_context_scope(None):
        created = await feat.request_restart(reason="deploy after merge")
        assert created.status is ToolResultStatus.OK, created.error
        request_id = created.data["request"]["id"]
        row = await get_request(backend, request_id)
        evidence = json.loads(row.authority_evidence)
        verified = await verify_restart_authority_at_use(backend, row)
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn:
            result = await feat.restart_coordinator()

    assert evidence["basis"] == "agent_request"
    assert evidence["actor"] == "did:test:agent"
    assert "delegation" not in evidence
    assert verified == (
        True, "verified agent-requested restart within agent bounds",
    )
    spawn.assert_called_once()
    assert result.data["executed"][0]["request_id"] == request_id
    assert (await get_request(backend, request_id)).status == "executing"


@pytest.mark.asyncio
async def test_sovereign_caller_seal_is_unchanged_by_agent_request_basis(tmp_path):
    """The sovereign path never labels a seal as an agent request."""
    feat, backend = await _make_feature(tmp_path)

    created = await feat.request_restart(reason="operator restart")
    row = await get_request(backend, created.data["request"]["id"])

    evidence = json.loads(row.authority_evidence)
    assert "basis" not in evidence
    assert evidence["actor"] == "test-sovereign"
    assert verify_restart_authority(row) == (
        True, "verified sovereign-key authority",
    )


@pytest.mark.asyncio
async def test_store_insert_without_agent_request_still_requires_sovereign(
    tmp_path,
):
    """Only the request tool opts into the agent-request basis."""
    from kestrel_sovereign.features.restart_coordinator.authority import (
        RestartAuthorityError,
    )

    backend = await _backend(tmp_path)
    with caller_context_scope(None), pytest.raises(Exception) as raised:
        await insert_request(
            backend, requested_by_agent="did:test:agent", reason="direct",
        )
    # The store's transaction wrapper re-raises with the refusal as cause.
    refusal = raised.value
    if not isinstance(refusal, RestartAuthorityError):
        refusal = refusal.__cause__
    assert isinstance(refusal, RestartAuthorityError)
    assert "authenticated sovereign-key caller" in str(refusal)
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_seal_refuses_agent_request_beyond_bounds_independently(
    tmp_path, monkeypatch,
):
    """The host seal re-checks the bounds; the tool's screen is not the gate."""
    from kestrel_sovereign.features.restart_coordinator.authority import (
        RestartAuthorityError,
    )

    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    backend = await _backend(tmp_path)
    with caller_context_scope(None), pytest.raises(Exception) as raised:
        await insert_request(
            backend,
            requested_by_agent="did:test:agent",
            reason="wider than the agent bounds",
            operation="update_then_restart",
            update_repo_path=default_repo,
            update_target_ref="release",
            update_profile="sovereign_local_uv_sync",
            allow_agent_request=True,
        )
    refusal = raised.value
    if not isinstance(refusal, RestartAuthorityError):
        refusal = refusal.__cause__
    assert isinstance(refusal, RestartAuthorityError)
    assert "bound on target_ref" in str(refusal)
    assert await list_requests(backend) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_repo", [False, True])
async def test_agent_update_to_default_branch_is_accepted(
    tmp_path, monkeypatch, explicit_repo,
):
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    extra = {"repo_path": default_repo} if explicit_repo else {}

    with caller_context_scope(None):
        created = await feat.request_restart(
            reason="land merged main", **_AGENT_UPDATE, **extra,
        )

    assert created.status is ToolResultStatus.OK, created.error
    row = await get_request(backend, created.data["request"]["id"])
    assert row.update_repo_path == default_repo
    assert row.update_target_ref == "main"
    assert row.update_allow_migrations is False
    assert json.loads(row.authority_evidence)["basis"] == "agent_request"
    assert (await verify_restart_authority_at_use(backend, row))[0] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "bound"),
    [
        ({"target_ref": "release"}, "target_ref"),
        ({"allow_migrations": True}, "allow_migrations"),
        ({"repo_path": "OTHER"}, "repo_path"),
        ({"update_profile": "not_a_profile"}, "update_profile"),
    ],
    ids=["other-ref", "migrations", "other-repo", "other-profile"],
)
async def test_agent_update_beyond_bounds_is_refused_by_name(
    tmp_path, monkeypatch, overrides, bound,
):
    _agent_default_checkout(tmp_path, monkeypatch)
    other = tmp_path / "other-checkout"
    other.mkdir()
    _git_checkout(other)
    if overrides.get("repo_path") == "OTHER":
        overrides = {"repo_path": str(other)}
    feat, backend = await _make_feature(tmp_path)

    with (
        caller_context_scope(None),
        patch(
            "kestrel_sovereign.features.restart_coordinator.feature."
            "repo_is_git_checkout"
        ) as inspect_checkout,
    ):
        refused = await feat.request_restart(
            reason="too wide", **{**_AGENT_UPDATE, **overrides},
        )

    assert refused.status is ToolResultStatus.ERROR
    assert refused.data == {
        "created": False, "authority": "required", "exceeded_bound": bound,
    }
    assert f"bound on {bound}" in refused.error
    assert (
        "requires an authenticated sovereign-key caller or a sovereign-signed "
        "restart delegation"
    ) in refused.error
    inspect_checkout.assert_not_called()
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_agent_update_without_known_default_branch_is_refused(
    tmp_path, monkeypatch,
):
    """No ``origin/HEAD`` means no default branch, never a guessed ``main``."""
    _agent_default_checkout(tmp_path, monkeypatch, default_branch=None)
    feat, backend = await _make_feature(tmp_path)

    with caller_context_scope(None):
        refused = await feat.request_restart(reason="guess", **_AGENT_UPDATE)

    assert refused.status is ToolResultStatus.ERROR
    assert refused.data["exceeded_bound"] == "target_ref"
    assert "origin/HEAD" in refused.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_agent_restart_only_carrying_migrations_is_refused(tmp_path):
    feat, backend = await _make_feature(tmp_path)

    with caller_context_scope(None):
        refused = await feat.request_restart(
            reason="plain restart", allow_migrations=True,
        )

    assert refused.status is ToolResultStatus.ERROR
    assert refused.data["exceeded_bound"] == "allow_migrations"
    assert await list_requests(backend) == []


def _drop_basis(document):
    document.pop("basis")


def _other_actor(document):
    document["actor"] = "did:test:someone-else"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit",
    [
        "UPDATE restart_requests SET update_target_ref = 'release' WHERE id = ?",
        "UPDATE restart_requests SET update_allow_migrations = 1 WHERE id = ?",
        "UPDATE restart_requests SET update_repo_path = '/elsewhere' WHERE id = ?",
        "UPDATE restart_requests SET update_profile = 'other' WHERE id = ?",
        "actor",
        "basis",
    ],
    ids=["ref", "migrations", "repo", "profile", "actor", "basis"],
)
async def test_edited_agent_request_row_fails_verification_at_executor(
    tmp_path, monkeypatch, edit,
):
    _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]
    row = await get_request(backend, request_id)

    if edit in {"actor", "basis"}:
        # An unsigned edit of the evidence itself: changing the actor, or
        # dropping the basis so the seal reads as a sovereign-caller seal.
        document = json.loads(row.authority_evidence)
        (_other_actor if edit == "actor" else _drop_basis)(document)
        await _write_evidence(
            backend, request_id,
            json.dumps(document, sort_keys=True, separators=(",", ":")),
            row.authority_signature,
        )
    else:
        await backend.execute(edit, (request_id,))

    feat._run_update = AsyncMock(
        side_effect=AssertionError("edited row reached the update runner")
    )
    with caller_context_scope(None), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    edited = await get_request(backend, request_id)
    assert edited.status == "rejected"
    assert edited.status_reason.startswith("authority denied")
    feat._run_update.assert_not_awaited()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_agent_request_seal_with_actor_other_than_requester_fails(tmp_path):
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship")
    request_id = created.data["request"]["id"]
    row = await get_request(backend, request_id)
    await _write_evidence(backend, request_id, *_resigned(row, _other_actor))

    forged = await get_request(backend, request_id)
    assert verify_restart_authority(forged) == (
        False, "agent-request restart authority actor is not the requester",
    )
    with caller_context_scope(None), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()
    assert (await get_request(backend, request_id)).status == "rejected"
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_signed_agent_request_outside_bounds_fails_verification(tmp_path):
    """A validly signed agent seal is still re-checked against the bounds."""
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship")
    request_id = created.data["request"]["id"]
    row = await get_request(backend, request_id)

    def widen(document):
        document["request"]["update_allow_migrations"] = True

    await backend.execute(
        "UPDATE restart_requests SET update_allow_migrations = 1 WHERE id = ?",
        (request_id,),
    )
    await _write_evidence(backend, request_id, *_resigned(row, widen))

    widened = await get_request(backend, request_id)
    verified, reason = verify_restart_authority(widened)
    assert verified is False
    assert "outside the agent-requestable bound on allow_migrations" in reason


@pytest.mark.asyncio
async def test_agent_update_is_rechecked_when_default_branch_moves(
    tmp_path, monkeypatch,
):
    """The executor re-checks the bounds as they stand, not as sealed."""
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]

    _point_origin_head(default_repo, "trunk")
    feat._run_update = AsyncMock(
        side_effect=AssertionError("stale-bound row reached the update runner")
    )
    with caller_context_scope(None), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "bound on target_ref" in row.status_reason
    feat._run_update.assert_not_awaited()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_agent_update_runs_update_then_restart_without_caller(
    tmp_path, monkeypatch,
):
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]

    async def _fake_run_update(self, req, profile):
        assert req.update_repo_path == default_repo
        return {
            "ok": True,
            "profile": "sovereign_local_uv_sync",
            "repo_path": default_repo,
            "target_ref": "main",
            "resolved_ref": "abc1234",
            "steps": [],
            "migration": {"ran": False, "reason": "additive"},
            "failed_step": None,
        }

    with (
        caller_context_scope(None),
        patch.object(RestartCoordinatorFeature, "_run_update", _fake_run_update),
        patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn,
    ):
        await feat.restart_coordinator()

    spawn.assert_called_once()
    assert (await get_request(backend, request_id)).status == "executing"


@pytest.mark.asyncio
async def test_agent_filed_idle_only_request_escalates_after_bounded_deferral(
    tmp_path,
):
    """"Or after a timeout": an agent's request is not starved by a busy host."""
    feat, backend = await _make_feature(tmp_path)
    captured = _attach_emit_capture(feat)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="deploy while busy")
        request_id = created.data["request"]["id"]
        feat.agent._active_request_ids.add("unrelated-busy-turn")

        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn:
            await feat.restart_coordinator()
        spawn.assert_not_called()
        blocked = await get_request(backend, request_id)
        # The deferral clock was resealed with no sovereign caller present.
        assert blocked.first_blocked_at
        assert blocked.escalation_acknowledged is True
        assert json.loads(blocked.authority_evidence)["basis"] == "agent_request"

        assert await clear_deferral_started(
            backend, request_id, expected_current_status="pending",
        )
        assert await mark_deferral_started(
            backend,
            request_id,
            expected_current_status="pending",
            blocked_at=(
                datetime.now(timezone.utc)
                - timedelta(seconds=MAX_IDLE_ONLY_DEFERRAL_SECONDS + 1)
            ).isoformat(),
        )
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn:
            result = await feat.restart_coordinator()

    spawn.assert_called_once()
    assert result.data["executed"][0]["request_id"] == request_id
    assert (await get_request(backend, request_id)).status == "executing"
    assert any(
        event["status"] == "escalated" and event["request_id"] == request_id
        for event in _restart_status_events(captured)
    )


@pytest.mark.asyncio
async def test_agent_request_retry_reseals_without_sovereign_caller(tmp_path):
    """A failed dispatch returns the row for retry under the same agent bounds."""
    feat, backend, agent = await _real_dispatch_feature(tmp_path)
    await feat.initialize()
    feat._restart_dispatch_grace = 0
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship")
        request_id = created.data["request"]["id"]
        first = json.loads(
            (await get_request(backend, request_id)).authority_evidence
        )
        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
            return_value=_dead_child(tmp_path),
        ):
            await feat.restart_coordinator()
        await agent.drain_background_tasks()

        retried = await get_request(backend, request_id)
        assert retried.status == "pending"
        resealed = json.loads(retried.authority_evidence)
        assert resealed["basis"] == "agent_request"
        assert resealed["actor"] == first["actor"] == agent.did
        assert resealed["lifecycle_generation"] != first["lifecycle_generation"]
        assert (await verify_restart_authority_at_use(backend, retried))[0]

        with patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
            return_value=_LiveChild(),
        ) as spawn:
            await feat.restart_coordinator()
        await agent.drain_background_tasks()

    spawn.assert_called_once()
    assert (await get_request(backend, request_id)).status == "executing"


async def _fake_ok_update(self, req, profile):
    return {
        "ok": True,
        "profile": req.update_profile,
        "repo_path": req.update_repo_path,
        "target_ref": req.update_target_ref,
        "resolved_ref": "abc1234",
        "steps": [],
        "migration": {"ran": False, "reason": "additive"},
        "failed_step": None,
    }


async def _run_agent_update_tick(feat):
    """One coordinator tick with no caller; the update runner must not run."""
    feat._run_update = AsyncMock(
        side_effect=AssertionError("refused agent update reached the runner")
    )
    with caller_context_scope(None), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()
    feat._run_update.assert_not_awaited()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_agent_update_boundary_rereads_origin_head_inside_cache_window(
    tmp_path, monkeypatch,
):
    """The cache cannot carry a stale default branch into the update step.

    ``origin/HEAD`` is re-pointed with plain git and the answer cache is NOT
    cleared, so every cached check still believes ``main``; only the
    uncached read immediately before the profile runs can refuse.
    """
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]
    _run_git(
        "-C", default_repo, "symbolic-ref",
        "refs/remotes/origin/HEAD", "refs/remotes/origin/trunk",
    )
    # Still inside the cache window: the cached verification accepts the row.
    row = await get_request(backend, request_id)
    assert (await verify_restart_authority_at_use(backend, row))[0] is True

    await _run_agent_update_tick(feat)

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "bound on target_ref" in row.status_reason
    assert "'main'" in row.status_reason and "'trunk'" in row.status_reason


@pytest.mark.asyncio
async def test_agent_update_refused_when_a_tag_shadows_the_default_branch(
    tmp_path, monkeypatch,
):
    """``git fetch origin main`` selects a tag named ``main`` over the branch."""
    _agent_default_checkout(tmp_path, monkeypatch)
    _tag_on_origin(tmp_path, "main", fetch_into_checkout=True)
    feat, backend = await _make_feature(tmp_path)

    with caller_context_scope(None):
        refused = await feat.request_restart(reason="ship", **_AGENT_UPDATE)

    assert refused.status is ToolResultStatus.ERROR
    assert refused.data["exceeded_bound"] == "target_ref"
    assert "tag named 'main'" in refused.error
    assert "sovereign-key caller" in refused.error
    assert await list_requests(backend) == []


@pytest.mark.asyncio
async def test_seal_refuses_agent_update_when_a_tag_shadows_the_branch(
    tmp_path, monkeypatch,
):
    from kestrel_sovereign.features.restart_coordinator.authority import (
        RestartAuthorityError,
    )

    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    _tag_on_origin(tmp_path, "main", fetch_into_checkout=True)
    backend = await _backend(tmp_path)
    with caller_context_scope(None), pytest.raises(Exception) as raised:
        await insert_request(
            backend,
            requested_by_agent="did:test:agent",
            reason="shadowed",
            operation="update_then_restart",
            update_repo_path=default_repo,
            update_target_ref="main",
            update_profile="sovereign_local_uv_sync",
            allow_agent_request=True,
        )
    refusal = raised.value
    if not isinstance(refusal, RestartAuthorityError):
        refusal = refusal.__cause__
    assert isinstance(refusal, RestartAuthorityError)
    assert "bound on target_ref" in str(refusal)
    assert "tag named 'main'" in str(refusal)


@pytest.mark.asyncio
@pytest.mark.parametrize("fetched", [True, False], ids=["local-tag", "origin-only"])
async def test_agent_update_boundary_refuses_tag_created_after_sealing(
    tmp_path, monkeypatch, fetched,
):
    """A shadowing tag appearing after the seal is caught before the fetch.

    ``local-tag``: the tag reached the checkout (a previous ``fetch --tags``);
    the uncached local read catches it inside the cache window.
    ``origin-only``: the tag exists only on origin, so only asking origin
    catches it; the profile's own fetch would otherwise land on it.
    """
    _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]
    _tag_on_origin(tmp_path, "main", fetch_into_checkout=fetched)

    await _run_agent_update_tick(feat)

    row = await get_request(backend, request_id)
    assert row.status == "rejected"
    assert "bound on target_ref" in row.status_reason
    assert "tag named 'main'" in row.status_reason


@pytest.mark.asyncio
async def test_agent_update_stays_retryable_when_origin_cannot_be_asked(
    tmp_path, monkeypatch,
):
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    feat, backend = await _make_feature(tmp_path)
    with caller_context_scope(None):
        created = await feat.request_restart(reason="ship", **_AGENT_UPDATE)
    request_id = created.data["request"]["id"]
    _run_git(
        "-C", default_repo, "remote", "set-url", "origin",
        str(tmp_path / "no-such-origin.git"),
    )

    await _run_agent_update_tick(feat)

    row = await get_request(backend, request_id)
    assert row.status == "pending"
    assert "could not ask origin" in row.status_reason
    assert (await verify_restart_authority_at_use(backend, row))[0] is True


@pytest.mark.asyncio
async def test_sovereign_update_is_not_subject_to_agent_tag_bound(
    tmp_path, monkeypatch,
):
    """The profile's behavior for sovereign requests is unchanged."""
    default_repo = _agent_default_checkout(tmp_path, monkeypatch)
    _tag_on_origin(tmp_path, "main", fetch_into_checkout=True)
    feat, backend = await _make_feature(tmp_path)

    created = await feat.request_restart(reason="operator ship", **_AGENT_UPDATE)
    assert created.status is ToolResultStatus.OK, created.error
    request_id = created.data["request"]["id"]
    with (
        patch.object(RestartCoordinatorFeature, "_run_update", _fake_ok_update),
        patch.object(
            RestartCoordinatorFeature, "_spawn_restart_subprocess",
        ) as spawn,
    ):
        await feat.restart_coordinator()

    spawn.assert_called_once()
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    assert row.update_repo_path == default_repo


# ---------------------------------------------------------------------------
# Constitution adoption gate (#3517): a restart that would boot agents into
# constitution Safe Mode is refused terminally, with the agents and hashes
# named, before anything restarts. The coordinator judges the installed code
# in a fresh interpreter, which imports the linked package these tests put on
# its PYTHONPATH (``link_installed_package``).
# ---------------------------------------------------------------------------

_ANCHORED_TEXT = b"# Kestrel Constitution\nthe text the fleet is anchored to\n"
_AMENDED_TEXT = b"# Kestrel Constitution\nthe text a merged PR introduced\n"
#: What an update whose resolver renders differently appends to the text.
_RENDERED = b"\n<!-- rendered by the merged release -->\n"


@pytest.fixture
def adoption_project(tmp_path, monkeypatch):
    """The project the coordinator's ``kestrel restart`` child would boot."""
    from tests.utils.constitution_anchor import sha256

    for name in (
        "KESTREL_CONSTITUTION_SOURCE_DESCRIPTOR_PATH",
        "KESTREL_SOVEREIGN_TRUST_ROOT_PATH",
        "KESTREL_DB_BACKEND",
        "KESTREL_DATABASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr("kestrel_sovereign.paths.project_dir", lambda: project)
    return project, sha256


def _link_installed(tmp_path, monkeypatch, constitution):
    """Install a package whose packaged constitution is ``constitution``."""
    from tests.utils.constitution_anchor import link_installed_package

    if sys.platform == "win32":
        pytest.skip("the linked installed package needs POSIX symlinks")
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH", str(constitution)
    )
    package = link_installed_package(tmp_path / "site", constitution)
    monkeypatch.setenv("PYTHONPATH", str(package.root))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    return package


def _install_constitution(tmp_path, monkeypatch, content: bytes):
    constitution = tmp_path / "pkg" / "KESTREL_CONSTITUTION.md"
    constitution.parent.mkdir(parents=True, exist_ok=True)
    constitution.write_bytes(content)
    return _link_installed(tmp_path, monkeypatch, constitution)


@pytest.mark.asyncio
async def test_restart_onto_an_unadopted_constitution_is_refused_terminally(
    tmp_path, monkeypatch, adoption_project,
):
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    installed = _install_constitution(tmp_path, monkeypatch, _AMENDED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="ship the merged constitution PR")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        result = await feat.restart_coordinator()
        again = await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    assert row.completed_at
    for text in (
        "Emma",
        sha256(_ANCHORED_TEXT),
        sha256(_AMENDED_TEXT),
        "constitution Safe Mode",
        "docs/architecture/security/SOVEREIGN_TRUST_ROOT.md",
    ):
        assert text in row.status_reason
    assert result.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    assert result.data["executed"] == []
    # Terminal: the next tick has nothing to run, and the row stays refused.
    assert again.data["pending"] == 0
    assert (await get_request(backend, request_id)).status == "refused"
    events = await list_events_for_request(backend, request_id)
    assert [event.state for event in events][-1] == "refused"
    # A refused request cannot be canceled back into the queue.
    canceled = await feat.cancel_restart_request(request_id)
    assert canceled.data["canceled"] is False

    # Refusal is terminal for its authority too: rewriting the row back to
    # pending, even after the fleet adopts the constitution, is a replay.
    installed.constitution.write_bytes(_ANCHORED_TEXT)
    await backend.execute(
        "UPDATE restart_requests SET status = 'pending' WHERE id = ?",
        (request_id,),
    )
    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()
    spawn.assert_not_called()
    replayed = await get_request(backend, request_id)
    assert replayed.status == "rejected"
    assert "consumed" in replayed.status_reason


@pytest.mark.asyncio
async def test_restart_onto_the_anchored_constitution_proceeds(
    tmp_path, monkeypatch, adoption_project,
):
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _ANCHORED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="routine restart")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        result = await feat.restart_coordinator()

    spawn.assert_called_once()
    assert result.data["refused"] == []
    assert (await get_request(backend, request_id)).status == "executing"


@pytest.mark.asyncio
async def test_update_onto_an_unadopted_constitution_is_refused_before_checkout(
    tmp_path, monkeypatch, adoption_project,
):
    """The fetched revision is judged before the update checks it out."""
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        commit_constitution,
        git,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    commit_constitution(origin, _AMENDED_TEXT, "merge the constitution PR")
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(checkout / PACKAGED_CONSTITUTION_RELPATH),
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    head = git(checkout, "rev-parse", "HEAD").strip()
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="ship the merged constitution PR",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(checkout),
    )
    assert created.status is ToolResultStatus.OK, created.error
    request_id = created.data["request"]["id"]

    ran = []
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        ran.append(step.name)
        if step.name == "fetch":
            return await real_step(self, step)
        return {
            "step": step.name, "argv": list(step.argv), "returncode": 0,
            "ok": True, "stdout_tail": "", "stderr_tail": "",
        }

    with patch.object(RestartCoordinatorFeature, "_run_update_step", _step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        result = await feat.restart_coordinator()

    assert ran == ["fetch"]
    spawn.assert_not_called()
    assert git(checkout, "rev-parse", "HEAD").strip() == head
    assert (checkout / PACKAGED_CONSTITUTION_RELPATH).read_bytes() == _ANCHORED_TEXT
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    for text in ("Emma", sha256(_ANCHORED_TEXT), sha256(_AMENDED_TEXT)):
        assert text in row.status_reason
    assert row.update_log_dict()["failed_step"] == "constitution_adoption"
    assert result.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    events = await list_events_for_request(backend, request_id)
    assert [event.state for event in events][-1] == "refused"


async def _request_update_onto_unchanged_text(
    tmp_path, monkeypatch, adoption_project, *, install,
):
    """Request an update_then_restart whose release leaves the text alone.

    Returns ``(feat, backend, request_id, ran, step)``: ``step`` stands in
    for ``_run_update_step``, recording each step's name in ``ran``. The
    fetch is real; ``install`` runs on the installed package when the
    profile's install step would, and every other step succeeds.
    """
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        git,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    (origin / "README.md").write_text("a release\n")
    git(origin, "add", "README.md")
    git(origin, "commit", "-q", "-m", "a release that leaves the text alone")
    package = _link_installed(
        tmp_path, monkeypatch, checkout / PACKAGED_CONSTITUTION_RELPATH
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="ship the merged release",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(checkout),
    )
    assert created.status is ToolResultStatus.OK, created.error
    request_id = created.data["request"]["id"]

    ran = []
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        ran.append(step.name)
        if step.name == "fetch":
            return await real_step(self, step)
        if step.name == "install":
            install(package)
        return {
            "step": step.name, "argv": list(step.argv), "returncode": 0,
            "ok": True, "stdout_tail": "", "stderr_tail": "",
        }

    return feat, backend, request_id, ran, _step


async def _update_onto_unchanged_text(
    tmp_path, monkeypatch, adoption_project, *, install,
):
    """Run an update_then_restart whose release leaves the text alone.

    See :func:`_request_update_onto_unchanged_text`. Returns
    ``(result, row, steps_run, spawn, events)``.
    """
    feat, backend, request_id, ran, step = (
        await _request_update_onto_unchanged_text(
            tmp_path, monkeypatch, adoption_project, install=install,
        )
    )
    with patch.object(RestartCoordinatorFeature, "_run_update_step", step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        result = await feat.restart_coordinator()
    row = await get_request(backend, request_id)
    events = await list_events_for_request(backend, request_id)
    return result, row, ran, spawn, events


@pytest.mark.asyncio
async def test_update_whose_install_renders_the_text_differently_is_refused(
    tmp_path, monkeypatch, adoption_project,
):
    """The fetched text matches; the code the update installed does not.

    The check after the fetch runs this host's own resolver, which an update
    replaces on disk but not in this process. The installed code is judged in
    a fresh interpreter before anything restarts.
    """
    _, sha256 = adoption_project

    result, row, ran, spawn, events = await _update_onto_unchanged_text(
        tmp_path, monkeypatch, adoption_project,
        install=lambda package: package.change_rendering(_RENDERED),
    )

    assert "install" in ran and ran[-1] == "resolve_ref"
    spawn.assert_not_called()
    assert row.status == "refused"
    assert row.completed_at
    for text in (
        "Emma",
        sha256(_ANCHORED_TEXT),
        sha256(_ANCHORED_TEXT + _RENDERED),
        "the installed code",
        "The update itself is installed",
    ):
        assert text in row.status_reason
    assert row.update_log_dict()["failed_step"] == "constitution_adoption"
    assert result.data["refused"] == [
        {"request_id": row.id, "reason": row.status_reason}
    ]
    assert result.data["executed"] == []
    assert [event.state for event in events][-1] == "refused"


@pytest.mark.asyncio
async def test_update_whose_install_keeps_the_anchored_hash_restarts(
    tmp_path, monkeypatch, adoption_project,
):
    result, row, ran, spawn, _ = await _update_onto_unchanged_text(
        tmp_path, monkeypatch, adoption_project, install=lambda package: None,
    )

    assert ran[-1] == "resolve_ref"
    spawn.assert_called_once()
    assert row.status == "executing"
    assert result.data["refused"] == []


def _verdicts_by_agent(check):
    return {
        verdict["agent"]: (
            verdict["status"],
            verdict["anchored_hash"],
            verdict["governing_hash"],
        )
        for verdict in check["verdicts"]
    }


@pytest.mark.asyncio
async def test_a_restart_records_the_adoption_check_it_passed(
    tmp_path, monkeypatch, adoption_project,
):
    """#3522: a pass is evidence the gate ran, not just the absence of a refusal.

    The request row and its status events carry the check: for every local
    agent, the anchored hash, the hash the installed code governs by, and
    the verdict.
    """
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _ANCHORED_TEXT)
    seed_anchored_agents(
        project,
        {"Emma": sha256(_ANCHORED_TEXT), "Kite": sha256(_ANCHORED_TEXT)},
    )
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="routine restart")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    spawn.assert_called_once()
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    [check] = row.constitution_checks_list()
    assert check["stage"] == "installed_code"
    assert check["result"] == "passed"
    assert check["code"] == "the installed code"
    assert check["checked_at"]
    anchored = sha256(_ANCHORED_TEXT)
    assert _verdicts_by_agent(check) == {
        "Emma": ("match", anchored, anchored),
        "Kite": ("match", anchored, anchored),
    }
    assert row.to_public_dict()["constitution_checks"] == [check]
    events = await list_events_for_request(backend, request_id)
    executing = [e for e in events if e.state == "executing"]
    assert executing
    assert executing[-1].to_public_dict()["payload"]["constitution_checks"] == [
        check
    ]


@pytest.mark.asyncio
async def test_a_refused_restart_records_the_check_that_refused_it(
    tmp_path, monkeypatch, adoption_project,
):
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _AMENDED_TEXT)
    seed_anchored_agents(
        project,
        {"Emma": sha256(_ANCHORED_TEXT), "Kite": sha256(_AMENDED_TEXT)},
    )
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="ship the merged constitution PR")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    [check] = row.constitution_checks_list()
    assert check["stage"] == "installed_code"
    assert check["result"] == "refused"
    assert _verdicts_by_agent(check) == {
        "Emma": ("mismatch", sha256(_ANCHORED_TEXT), sha256(_AMENDED_TEXT)),
        "Kite": ("match", sha256(_AMENDED_TEXT), sha256(_AMENDED_TEXT)),
    }
    events = await list_events_for_request(backend, request_id)
    assert events[-1].state == "refused"
    assert events[-1].to_public_dict()["payload"]["constitution_checks"] == [check]


@pytest.mark.asyncio
async def test_an_update_records_both_adoption_checks(
    tmp_path, monkeypatch, adoption_project,
):
    """The fetched revision before checkout, then the installed code."""
    _, sha256 = adoption_project

    _, row, _, spawn, events = await _update_onto_unchanged_text(
        tmp_path, monkeypatch, adoption_project, install=lambda package: None,
    )

    spawn.assert_called_once()
    fetched, installed = row.constitution_checks_list()
    assert fetched["stage"] == "fetched_revision"
    # The commit pinned after the fetch, never the movable FETCH_HEAD (#3832).
    [pin] = [
        s for s in row.update_log_dict()["steps"]
        if s["step"] == "pin_fetched_commit"
    ]
    assert fetched["code"].startswith(f"{pin['stdout_tail']} of ")
    assert installed["stage"] == "installed_code"
    anchored = sha256(_ANCHORED_TEXT)
    for check in (fetched, installed):
        assert check["result"] == "passed"
        assert _verdicts_by_agent(check) == {
            "Emma": ("match", anchored, anchored),
        }
    executing = [e for e in events if e.state == "executing"]
    assert executing[-1].to_public_dict()["payload"]["constitution_checks"] == [
        fetched, installed,
    ]


@pytest.mark.asyncio
async def test_an_update_refused_at_the_fetch_records_that_check(
    tmp_path, monkeypatch, adoption_project,
):
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        commit_constitution,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    commit_constitution(origin, _AMENDED_TEXT, "merge the constitution PR")
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(checkout / PACKAGED_CONSTITUTION_RELPATH),
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="ship the merged constitution PR",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(checkout),
    )
    request_id = created.data["request"]["id"]
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        if step.name == "fetch":
            return await real_step(self, step)
        raise AssertionError(f"{step.name} ran after a refused fetch")

    with patch.object(RestartCoordinatorFeature, "_run_update_step", _step), \
            patch.object(RestartCoordinatorFeature, "_spawn_restart_subprocess"):
        await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "refused"
    [fetched] = row.constitution_checks_list()
    assert fetched["stage"] == "fetched_revision"
    assert fetched["result"] == "refused"
    assert _verdicts_by_agent(fetched) == {
        "Emma": ("mismatch", sha256(_ANCHORED_TEXT), sha256(_AMENDED_TEXT)),
    }
    events = await list_events_for_request(backend, request_id)
    assert events[-1].state == "refused"
    assert events[-1].to_public_dict()["payload"]["constitution_checks"] == [
        fetched
    ]


@pytest.mark.asyncio
async def test_an_unverifiable_check_is_recorded_with_its_error(
    tmp_path, monkeypatch, adoption_project,
):
    project, _ = adoption_project
    (project / "multi_agent.toml").write_text("[agents\n")
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="routine restart")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    [check] = row.constitution_checks_list()
    assert check["result"] == "unverifiable"
    assert check["verdicts"] == []
    assert "multi-agent configuration is invalid" in check["error"]


#: The store write the coordinator records the adoption checks with.
_CHECKS_WRITE = (
    "kestrel_sovereign.features.restart_coordinator.feature."
    "record_constitution_checks"
)


class _FailingChecksWrite:
    """``record_constitution_checks`` whose chosen calls fail as storage does.

    ``fail_calls`` are 1-based call numbers; every other call writes for real.
    """

    def __init__(self, *fail_calls: int):
        from kestrel_sovereign.features.restart_coordinator.store import (
            record_constitution_checks,
        )

        self._real = record_constitution_checks
        self.fail_calls = set(fail_calls)
        self.calls = 0

    async def __call__(self, db, request_id, constitution_checks):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise sqlite3.OperationalError("database is locked")
        return await self._real(db, request_id, constitution_checks)


async def _sweep_after_reboot(backend, monkeypatch):
    """The coordinator of the process a dispatched restart booted."""
    monkeypatch.setattr(
        "kestrel_sovereign.features.restart_coordinator.feature._PROCESS_BOOT_ID",
        "the-boot-the-restart-started",
    )
    feat = RestartCoordinatorFeature(
        _make_agent(backend, dispatcher=_CapturingDispatcher())
    )
    await feat.initialize()
    await feat.on_agent_ready()
    return feat


@pytest.mark.asyncio
async def test_record_constitution_checks_reports_a_write_that_matched_no_row(
    tmp_path,
):
    backend = await _backend(tmp_path)
    req = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="routine",
    )

    assert await record_constitution_checks(backend, req.id, "[]") is True
    assert await record_constitution_checks(backend, "no-such-request", "[]") is False


@pytest.mark.asyncio
async def test_checks_that_land_on_no_row_are_unrecorded(tmp_path):
    from kestrel_sovereign.features.restart_coordinator.feature import (
        _ConstitutionChecksUnrecorded,
    )

    feat, _ = await _make_feature(tmp_path)
    req = SimpleNamespace(id="no-such-request", constitution_checks="")

    with pytest.raises(_ConstitutionChecksUnrecorded, match="matched no row"):
        await feat._record_constitution_checks(req, [{"stage": "installed_code"}])
    assert req.constitution_checks == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("queued_status", ["pending", "approved"])
async def test_a_restart_whose_checks_cannot_be_recorded_is_not_dispatched(
    tmp_path, monkeypatch, adoption_project, queued_status,
):
    """#3522 ruling: recording the verdict is a precondition of the restart.

    The failed write leaves the request queued as it was, its status reason
    naming the failure. The next tick checks again, records it, and
    dispatches; and the completed event the restarted process emits carries
    what was recorded.
    """
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _ANCHORED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="routine restart")
    request_id = created.data["request"]["id"]
    await backend.execute(
        "UPDATE restart_requests SET status = ? WHERE id = ?",
        (queued_status, request_id),
    )
    write = _FailingChecksWrite(1)

    with patch(_CHECKS_WRITE, write), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        first = await feat.restart_coordinator()

        spawn.assert_not_called()
        row = await get_request(backend, request_id)
        assert row.status == queued_status
        assert row.executing_boot_id == ""
        assert "could not be recorded" in row.status_reason
        assert "database is locked" in row.status_reason
        assert row.constitution_checks_list() == []
        assert first.data["executed"] == []
        assert first.data["refused"] == []
        assert [d["request_id"] for d in first.data["deferred"]] == [request_id]
        events = await list_events_for_request(backend, request_id)
        assert events[-1].state == "pending"
        assert "could not be recorded" in events[-1].to_public_dict()["payload"][
            "deferral_reason"
        ]

        second = await feat.restart_coordinator()

    spawn.assert_called_once()
    assert write.calls == 2
    assert second.data["executed"] == [{"request_id": request_id}]
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    [check] = row.constitution_checks_list()
    assert check["stage"] == "installed_code"
    assert check["result"] == "passed"
    anchored = sha256(_ANCHORED_TEXT)
    assert _verdicts_by_agent(check) == {"Emma": ("match", anchored, anchored)}

    await _sweep_after_reboot(backend, monkeypatch)

    assert (await get_request(backend, request_id)).status == "completed"
    events = await list_events_for_request(backend, request_id)
    assert events[-1].state == "completed"
    assert events[-1].to_public_dict()["payload"]["constitution_checks"] == [check]


@pytest.mark.asyncio
async def test_a_refusal_whose_check_cannot_be_recorded_is_not_terminal(
    tmp_path, monkeypatch, adoption_project,
):
    """A storage failure is no verdict: refused only once the check is recorded."""
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _AMENDED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="ship the merged constitution PR")
    request_id = created.data["request"]["id"]

    with patch(_CHECKS_WRITE, _FailingChecksWrite(1)), patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        first = await feat.restart_coordinator()
        row = await get_request(backend, request_id)
        assert row.status == "pending"
        assert not row.completed_at
        assert "could not be recorded" in row.status_reason
        assert first.data["refused"] == []

        second = await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    assert second.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    [check] = row.constitution_checks_list()
    assert check["result"] == "refused"
    assert _verdicts_by_agent(check) == {
        "Emma": ("mismatch", sha256(_ANCHORED_TEXT), sha256(_AMENDED_TEXT)),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_write",
    [
        pytest.param(1, id="clearing-the-last-attempt"),
        pytest.param(2, id="fetched-revision"),
        pytest.param(3, id="installed-code"),
    ],
)
async def test_an_update_whose_checks_cannot_be_recorded_is_not_restarted(
    tmp_path, monkeypatch, adoption_project, failing_write,
):
    """#3522 ruling, on the update path: no checkout or restart without them.

    The update writes the checks three times: clearing the last attempt's,
    after the fetched revision's check (before checkout), and after the
    installed code's (before the restart). Whichever fails, the request goes
    back to pending, and the next tick records both checks and restarts.
    """
    _, sha256 = adoption_project
    feat, backend, request_id, ran, step = (
        await _request_update_onto_unchanged_text(
            tmp_path, monkeypatch, adoption_project, install=lambda package: None,
        )
    )
    write = _FailingChecksWrite(failing_write)

    with patch(_CHECKS_WRITE, write), \
            patch.object(RestartCoordinatorFeature, "_run_update_step", step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        first = await feat.restart_coordinator()

        spawn.assert_not_called()
        first_attempt = list(ran)
        row = await get_request(backend, request_id)
        assert row.status == "pending"
        assert "could not be recorded" in row.status_reason
        assert "database is locked" in row.status_reason
        assert row.update_log_dict()["failed_step"] == "constitution_checks"
        assert first.data["executed"] == []
        assert first.data["refused"] == []
        [deferred] = first.data["deferred"]
        assert "could not be recorded; retryable" in deferred["reason"]
        if failing_write == 1:
            assert first_attempt == []
        elif failing_write == 2:
            assert first_attempt == ["fetch"]
        else:
            assert "install" in first_attempt
            assert first_attempt[-1] == "resolve_ref"
            assert "The update itself is installed" in row.status_reason

        ran.clear()
        await feat.restart_coordinator()

    spawn.assert_called_once()
    assert ran[0] == "fetch" and ran[-1] == "resolve_ref"
    row = await get_request(backend, request_id)
    assert row.status == "executing"
    fetched, installed = row.constitution_checks_list()
    assert [fetched["stage"], installed["stage"]] == [
        "fetched_revision", "installed_code",
    ]
    anchored = sha256(_ANCHORED_TEXT)
    for check in (fetched, installed):
        assert check["result"] == "passed"
        assert _verdicts_by_agent(check) == {"Emma": ("match", anchored, anchored)}

    await _sweep_after_reboot(backend, monkeypatch)

    events = await list_events_for_request(backend, request_id)
    assert events[-1].state == "completed"
    assert events[-1].to_public_dict()["payload"]["constitution_checks"] == [
        fetched, installed,
    ]


@pytest.mark.asyncio
async def test_an_update_refusal_whose_check_cannot_be_recorded_is_not_terminal(
    tmp_path, monkeypatch, adoption_project,
):
    """The fetched revision would be refused, but not on an unrecorded check."""
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        commit_constitution,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    commit_constitution(origin, _AMENDED_TEXT, "merge the constitution PR")
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(checkout / PACKAGED_CONSTITUTION_RELPATH),
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="ship the merged constitution PR",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(checkout),
    )
    request_id = created.data["request"]["id"]
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        if step.name == "fetch":
            return await real_step(self, step)
        raise AssertionError(f"{step.name} ran after the fetched revision")

    # The second write is the fetched revision's check.
    with patch(_CHECKS_WRITE, _FailingChecksWrite(2)), \
            patch.object(RestartCoordinatorFeature, "_run_update_step", _step), \
            patch.object(RestartCoordinatorFeature, "_spawn_restart_subprocess"):
        first = await feat.restart_coordinator()
        row = await get_request(backend, request_id)
        assert row.status == "pending"
        assert not row.completed_at
        assert "could not be recorded" in row.status_reason
        assert first.data["refused"] == []

        second = await feat.restart_coordinator()

    row = await get_request(backend, request_id)
    assert row.status == "refused"
    assert second.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    [fetched] = row.constitution_checks_list()
    assert fetched["stage"] == "fetched_revision"
    assert fetched["result"] == "refused"


@pytest.mark.asyncio
async def test_restart_onto_installed_code_that_renders_differently_is_refused(
    tmp_path, monkeypatch, adoption_project,
):
    """Code installed after this host booted is judged as installed."""
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    installed = _install_constitution(tmp_path, monkeypatch, _ANCHORED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    installed.change_rendering(_RENDERED)
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="pick up the installed release")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    assert sha256(_ANCHORED_TEXT + _RENDERED) in row.status_reason


# ---------------------------------------------------------------------------
# Offline migration gate (#3832): an agent must never deploy itself onto code
# that requires an offline migration an agent database has not had. The 2026
# native A2A release refused to start on draft A2A data and the fleet was down
# 31 hours. The fetched revision's declarations are read before checkout; the
# installed code judges its own before any restart. Refusal is terminal.
# ---------------------------------------------------------------------------

_OFFLINE_RUNBOOK = "docs/architecture/a2a/OFFLINE_CUTOVER.md"


def _leave_draft_a2a_data(project, name="emma"):
    db = project / "agent_data" / name / "kestrel_prime.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute("CREATE TABLE a2a_outbound_tasks (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO a2a_outbound_tasks VALUES ('draft-1')")
    conn.close()


@pytest.mark.asyncio
async def test_update_onto_a_pending_offline_migration_is_refused_before_checkout(
    tmp_path, monkeypatch, adoption_project,
):
    from kestrel_sovereign.offline_migrations import (
        MANIFEST_RELPATH,
        packaged_manifest,
    )
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        git,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    manifest = origin / MANIFEST_RELPATH
    manifest.write_bytes(packaged_manifest())
    git(origin, "add", MANIFEST_RELPATH)
    git(origin, "commit", "-q", "-m", "merge the native A2A release")
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(checkout / PACKAGED_CONSTITUTION_RELPATH),
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    _leave_draft_a2a_data(project)
    head = git(checkout, "rev-parse", "HEAD").strip()
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(
        reason="ship the native A2A release",
        operation="update_then_restart",
        update_profile="sovereign_local_uv_sync",
        target_ref="main",
        repo_path=str(checkout),
    )
    assert created.status is ToolResultStatus.OK, created.error
    request_id = created.data["request"]["id"]

    ran = []
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        ran.append(step.name)
        if step.name == "fetch":
            return await real_step(self, step)
        return {
            "step": step.name, "argv": list(step.argv), "returncode": 0,
            "ok": True, "stdout_tail": "", "stderr_tail": "",
        }

    with patch.object(RestartCoordinatorFeature, "_run_update_step", _step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        result = await feat.restart_coordinator()
        again = await feat.restart_coordinator()

    assert ran == ["fetch"]
    spawn.assert_not_called()
    assert git(checkout, "rev-parse", "HEAD").strip() == head
    assert not (checkout / MANIFEST_RELPATH).exists()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    assert row.completed_at
    for text in (
        "offline migration required",
        "Emma",
        "native-a2a-cutover",
        "Draft A2A data remains",
        _OFFLINE_RUNBOOK,
        "an agent cannot",
    ):
        assert text in row.status_reason
    log = row.update_log_dict()
    assert log["failed_step"] == "offline_migration"
    [check] = log["offline_migration_checks"]
    assert check["stage"] == "fetched_revision"
    assert check["result"] == "refused"
    assert check["code"] == f"{git(origin, 'rev-parse', 'HEAD').strip()} of {checkout}"
    assert result.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    # Terminal: polling again cannot run the migration.
    assert again.data["pending"] == 0
    events = await list_events_for_request(backend, request_id)
    assert [event.state for event in events][-1] == "refused"


@pytest.mark.asyncio
async def test_update_whose_installed_code_requires_a_pending_migration_is_refused(
    tmp_path, monkeypatch, adoption_project,
):
    """The fetched revision declared nothing; the code it installed does."""
    feat, backend, request_id, ran, step = (
        await _request_update_onto_unchanged_text(
            tmp_path, monkeypatch, adoption_project, install=lambda package: None,
        )
    )
    project, _ = adoption_project
    _leave_draft_a2a_data(project)

    with patch.object(RestartCoordinatorFeature, "_run_update_step", step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        result = await feat.restart_coordinator()

    assert "install" in ran and ran[-1] == "resolve_ref"
    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    for text in (
        "Emma",
        "the installed code",
        _OFFLINE_RUNBOOK,
        "The update itself is installed; only the restart was refused.",
    ):
        assert text in row.status_reason
    log = row.update_log_dict()
    assert log["failed_step"] == "offline_migration"
    fetched, installed = log["offline_migration_checks"]
    assert (fetched["stage"], fetched["result"]) == ("fetched_revision", "passed")
    assert fetched["findings"] == []
    assert (installed["stage"], installed["result"]) == ("installed_code", "refused")
    assert result.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]


@pytest.mark.asyncio
async def test_restart_onto_code_requiring_a_pending_migration_is_refused(
    tmp_path, monkeypatch, adoption_project,
):
    from tests.utils.constitution_anchor import seed_anchored_agents

    project, sha256 = adoption_project
    _install_constitution(tmp_path, monkeypatch, _ANCHORED_TEXT)
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    _leave_draft_a2a_data(project)
    feat, backend = await _make_feature(tmp_path)
    created = await feat.request_restart(reason="pick up the installed release")
    request_id = created.data["request"]["id"]

    with patch.object(
        RestartCoordinatorFeature, "_spawn_restart_subprocess",
    ) as spawn:
        result = await feat.restart_coordinator()

    spawn.assert_not_called()
    row = await get_request(backend, request_id)
    assert row.status == "refused"
    for text in ("offline migration required", "Emma", _OFFLINE_RUNBOOK):
        assert text in row.status_reason
    assert result.data["refused"] == [
        {"request_id": request_id, "reason": row.status_reason}
    ]
    assert result.data["executed"] == []


@pytest.mark.asyncio
async def test_a_fetch_after_the_checks_cannot_retarget_the_checkout(
    tmp_path, monkeypatch, adoption_project,
):
    """The reviewer's reproduction (#3832): the checks passed commit A, then
    another fetch rewrote FETCH_HEAD to B, which requires the cutover Emma
    still needs, and the profile checked out FETCH_HEAD. Every step after the
    fetch now lands the commit pinned right after it."""
    from kestrel_sovereign.offline_migrations import (
        MANIFEST_RELPATH,
        packaged_manifest,
    )
    from tests.utils.constitution_anchor import (
        PACKAGED_CONSTITUTION_RELPATH,
        git,
        origin_and_clone,
        seed_anchored_agents,
    )

    project, sha256 = adoption_project
    origin, checkout = origin_and_clone(tmp_path, _ANCHORED_TEXT)
    (origin / "README.md").write_text("a release that declares nothing\n")
    git(origin, "add", "README.md")
    git(origin, "commit", "-q", "-m", "a release that declares nothing")
    judged = git(origin, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(
        "kestrel_sovereign.config.CONSTITUTION_PATH",
        str(checkout / PACKAGED_CONSTITUTION_RELPATH),
    )
    seed_anchored_agents(project, {"Emma": sha256(_ANCHORED_TEXT)})
    _leave_draft_a2a_data(project)
    feat, backend = await _make_feature(tmp_path)
    profile = get_update_profile("sovereign_local_uv_sync")
    row = await insert_request(
        backend, requested_by_agent="did:test:agent", reason="update",
    )
    req = SimpleNamespace(
        id=row.id,
        update_repo_path=str(checkout),
        update_target_ref="main",
        update_allow_migrations=False,
    )
    real_step = RestartCoordinatorFeature._run_update_step

    async def _step(self, step):
        if step.name == "checkout":
            # Another fetch lands B on FETCH_HEAD after the checks judged A.
            manifest = origin / MANIFEST_RELPATH
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_bytes(packaged_manifest())
            git(origin, "add", MANIFEST_RELPATH)
            git(origin, "commit", "-q", "-m", "merge the native A2A release")
            git(checkout, "fetch", "-q", "origin", "main")
        if step.name in ("fetch", "checkout", "reattach_branch"):
            return await real_step(self, step)
        ok = step.name != "install"
        return {
            "step": step.name, "argv": list(step.argv),
            "returncode": 0 if ok else 1, "ok": ok,
            "stdout_tail": "", "stderr_tail": "" if ok else "stop here",
        }

    with patch.object(RestartCoordinatorFeature, "_run_update_step", _step), \
            patch.object(
                RestartCoordinatorFeature, "_spawn_restart_subprocess",
            ) as spawn:
        update = await feat._run_update(req, profile)

    spawn.assert_not_called()
    assert git(checkout, "rev-parse", "FETCH_HEAD").strip() != judged
    assert git(checkout, "rev-parse", "HEAD").strip() == judged
    assert not (checkout / MANIFEST_RELPATH).exists()
    steps = {s["step"]: s for s in update["steps"]}
    assert steps["pin_fetched_commit"]["stdout_tail"] == judged
    assert steps["checkout"]["argv"][-1] == judged
    assert "staying detached" in steps["reattach_branch"]["stdout_tail"]
    [migration] = update["offline_migration_checks"]
    assert (migration["result"], migration["code"]) == (
        "passed", f"{judged} of {checkout}",
    )
    assert update["failed_step"] == "install"
