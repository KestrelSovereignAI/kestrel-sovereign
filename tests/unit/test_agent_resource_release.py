"""Irreversible releases wait for an agent's storage to let go (#4328).

A storage close that overruns its deadline lets an agent's shutdown complete
DEGRADED while the worker the close started may still be in its native close
(#4000). Every irreversible release of that agent's resources goes through
one function, ``AgentResourceReleases.release_agent_resources``, gated on a
retained ``StorageRetirementHandle`` (the agent's primary database and its
shutdown, never the agent). While that handle is pending the function
returns ``AgentReleaseDeferred`` and registers the release on the handle;
when the handle completes the whole release runs once. Nothing polls for it.

The acceptance cases run a real booted agent, a real ``AgentManager`` and the
agent's real SQLite backend, with the primary connection's native close held
on its worker until the test releases it.
"""

from __future__ import annotations

import ast
import asyncio
import gc
import pathlib
import sys
import threading
import types
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from fastapi import HTTPException

import kestrel_sovereign
import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign import server
from kestrel_sovereign.endpoints.models import delete_agent
from kestrel_sovereign.hold import enforcement
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import (
    AgentManager,
    AgentOperationAdmission,
)
from kestrel_sovereign.multi_agent.agent_release import (
    AgentRelease,
    AgentReleaseDeferred,
    AgentResourceReleases,
    AgentResourcesReleased,
)
from kestrel_sovereign.features.spawn.feature import SpawnFeature
from kestrel_sovereign.spawn.delegated_obligations import STATE_OPEN
from kestrel_sovereign.spawn.delegated_wallet import create_delegated_wallet
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.retirement import (
    StorageRetirementHandle,
    agent_storage_retirement_handle,
)
from tests.shared.booted_agent import booted_agent
from tests.unit.test_host_shutdown_budget import (
    _BUDGET_SECONDS,
    _first_teardown_leaving_a_held_storage_close_retained,
    _hold_native_close,
    _join_the_released_worker,
    _serving_host,
    host_budget,  # noqa: F401 - the fixture, requested by name below
)
from tests.utils.aiosqlite_workers import aiosqlite_worker
from tests.utils.settlement_wallet import SettlementWallet
from tests.utils.virtual_clock import (
    await_within_hang_guard,
    pinned_loop_clock,
    wait_for_thread_event,
)

_PROVENANCE = "test:agent_resource_release"


# ---------------------------------------------------------------------------
# Shared harness
# ---------------------------------------------------------------------------


class _Refunds:
    """Every delegated refund the manager makes, in order."""

    def __init__(self):
        self.names: list[str] = []
        #: Refunds that wait for their event before they are made.
        self.gates: dict[str, asyncio.Event] = {}
        #: Refunds that end in this error once attempted.
        self.failures: dict[str, BaseException] = {}

    async def until(self, *names: str) -> None:
        async def made():
            while self.names[: len(names)] != list(names):
                await asyncio.sleep(0.01)

        await await_within_hang_guard(made(), step=f"the refunds of {names}")


@pytest.fixture
def refunds(monkeypatch):
    made = _Refunds()

    async def refund(_manager, child_name, *, delegated, parent_wallet):
        gate = made.gates.get(child_name)
        if gate is not None:
            await gate.wait()
        made.names.append(child_name)
        failure = made.failures.get(child_name)
        if failure is not None:
            raise failure

    # On the class: a closure on the instance would be a path from the
    # manager to whatever it captured.
    monkeypatch.setattr(AgentManager, "_release_child_budget_entry", refund)
    return made


def _delegated(child_did: str, parent_did: str = "did:test:creditor"):
    return SimpleNamespace(
        allocation=SimpleNamespace(
            child_did=child_did,
            parent_did=parent_did,
            allocation_id=f"allocation:{child_did}",
            amount=Decimal("5"),
        ),
        fence_spending=lambda: None,
    )


def _host(manager: AgentManager, name: str, agent, *, parent_wallet=None):
    """Publish ``agent`` under ``name`` with a delegated budget hold."""
    manager._agents[name] = agent
    manager._agent_names[agent.did] = name
    delegated = _delegated(agent.did)
    manager._child_budgets[name] = (
        delegated, SimpleNamespace() if parent_wallet is None else parent_wallet,
    )
    return delegated


class _HeldClose:
    """``agent``'s primary native close held on its worker until released.

    Watched (the default): the loop clock is pinned from before the close
    arms its deadline, so the deadline passes only when
    :meth:`overrun_watched` moves the clock, while the bounded shutdown tail
    still watches the close and records it DEGRADED (the direct path).
    Unwatched: the close runs on the real clock and overruns its own
    deadline in about a second, while the native close stays held.
    """

    def __init__(self, agent, monkeypatch, *, watched: bool = True):
        loop = asyncio.get_running_loop()
        self.database = agent._raw_storage.db
        connection = self.database.backend._connection
        self.worker = aiosqlite_worker(connection)
        self.entered, self.release = _hold_native_close(connection)
        self.armed = loop.create_future()
        if not watched:
            return
        finish_close = sqlite_backend_module._finish_aiosqlite_connection_close
        armed = self.armed

        async def finish_on_a_held_clock(conn, **kwargs):
            if conn is not connection or armed.done():
                return await finish_close(conn, **kwargs)
            with pinned_loop_clock() as clock:
                armed.set_result((clock, kwargs["deadline"]))
                return await finish_close(conn, **kwargs)

        monkeypatch.setattr(
            sqlite_backend_module, "_finish_aiosqlite_connection_close",
            finish_on_a_held_clock,
        )

    async def overrun_watched(self) -> None:
        clock, deadline = await await_within_hang_guard(
            self.armed, step="the primary close arming its deadline"
        )
        await wait_for_thread_event(self.entered, step="the held native close")
        clock.advance(deadline - asyncio.get_running_loop().time() + 0.05)


async def _remove_leaving_storage_retiring(manager, name, held):
    """Remove ``name`` while its close overruns in the tail's watch."""
    removal = asyncio.create_task(manager.remove_agent(name))
    await held.overrun_watched()
    removed = await await_within_hang_guard(removal, step=f"removing {name}")
    assert removed is True
    assert name not in manager._agents
    assert held.worker.is_alive() and held.database.connection_retirement_pending


async def _until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.01)


async def _nothing_runs_on_its_own(refunds) -> None:
    for _turn in range(50):
        await asyncio.sleep(0)
    assert refunds.names == []


def path_from(root, target):
    """The reference path from ``root`` to ``target``, or None.

    Modules, classes, event loops and threads are not followed: they reach
    everything. A Task is followed only into its own coroutine, never into
    the callbacks of the Tasks waiting on it.
    """
    module_dicts = {
        id(vars(module)) for module in list(sys.modules.values())
        if module is not None and hasattr(module, "__dict__")
    }
    parents = {id(root): None}
    frontier = [root]
    while frontier:
        current = frontier.pop(0)
        if current is target:
            chain, node = [], current
            while node is not None:
                chain.append(type(node).__qualname__)
                node = parents[id(node)]
            return " <- ".join(chain)
        if isinstance(current, asyncio.Future):
            referents = (
                [current.get_coro()] if isinstance(current, asyncio.Task) else []
            )
        else:
            referents = gc.get_referents(current)
        for referent in referents:
            if id(referent) in parents or id(referent) in module_dicts:
                continue
            if isinstance(referent, (
                types.ModuleType, type, asyncio.AbstractEventLoop, threading.Thread,
            )):
                continue
            parents[id(referent)] = current
            frontier.append(referent)
    return None


# ---------------------------------------------------------------------------
# One function: nothing else releases
# ---------------------------------------------------------------------------


def _referrers(names):
    """Which function or method of the package refers to each of ``names``.

    A nested function counts as its enclosing method or function. Imports
    and definitions do not count; references do, called or passed.
    """
    root = pathlib.Path(kestrel_sovereign.__file__).parent
    found = {name: set() for name in names}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))

        def visit(node, owner):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(child, ast.ClassDef):
                    visit(child, child.name if owner is None else owner)
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if owner is None:
                        qualified = child.name
                    elif "." not in owner and owner[:1].isupper():
                        qualified = f"{owner}.{child.name}"
                    else:
                        qualified = owner
                    visit(child, qualified)
                    continue
                name = None
                if isinstance(child, ast.Name):
                    name = child.id
                elif isinstance(child, ast.Attribute):
                    name = child.attr
                if name in found and owner is not None:
                    found[name].add(owner)
                visit(child, owner)

        visit(tree, None)
    return found


def test_the_refund_and_runtime_removal_have_no_caller_but_release_agent_resources():
    """Every way to the delegated refund and to ``remove_runtime_namespace``
    starts at ``release_agent_resources`` (the refund's operator retry aside,
    see below): each link in both chains has
    exactly the one referrer named here, and the chain's head,
    ``AgentManager._admit_agent_release``, is reached only from that
    function (#4328). A new caller of any link fails this test."""
    expected = {
        # The refund: settled only through the creditor wallet's declared
        # status read, inside one settlement pass (ct-4328-3 Part C (5)).
        # A pass is triggered only by the debtor's release (this chain) or
        # the operator's settle request, which skips an obligation whose
        # release this function still owns.
        "settle_delegated_allocation": {
            "AgentManager._run_delegated_settlement_pass",
        },
        "_run_delegated_settlement_pass": {
            "AgentManager._release_child_budget_entry",
            "AgentManager.settle_open_delegated_obligations",
        },
        # The legacy plain-deposit refund is no longer reached by the manager.
        "release_delegated_wallet": set(),
        "_release_child_budget_entry": {"AgentManager._release_child_budget"},
        "_release_child_budget": {
            "AgentManager._release_child_budget_cancellation_safe",
        },
        "_release_child_budget_cancellation_safe": {
            "AgentManager._create_child_budget_release_task",
        },
        "_create_child_budget_release_task": {
            "AgentManager._start_child_budget_release",
            "AgentManager._start_owned_child_budget_release",
        },
        # An ordinary refund, joined by the terminal drain, and one its
        # caller (a spawn rollback) owns and joins.
        "_start_child_budget_release": {"AgentManager._admit_agent_release"},
        "_start_owned_child_budget_release": {"AgentManager._admit_agent_release"},
        # The runtime namespace removal, by all three paths.
        "remove_runtime_namespace": {
            "remove_agent_runtime_namespace",
            "AgentManager._admit_runtime_namespace_removal",
        },
        "remove_agent_runtime_namespace": {
            "AgentManager._admit_runtime_namespace_removal",
        },
        "_admit_runtime_namespace_removal": {"AgentManager._admit_agent_release"},
        # Both start here.
        "_admit_agent_release": {"AgentResourceReleases.release_agent_resources"},
    }
    assert _referrers(expected) == expected


# ---------------------------------------------------------------------------
# The handle and the registry
# ---------------------------------------------------------------------------


def test_an_agent_without_storage_has_no_handle():
    assert agent_storage_retirement_handle(SimpleNamespace()) is None
    assert agent_storage_retirement_handle(
        SimpleNamespace(_raw_storage=SimpleNamespace(db=None))
    ) is None


@pytest.mark.asyncio
async def test_a_release_registered_after_the_worker_exited_runs_once_the_close_completes(
    tmp_path,
):
    """A connection whose worker has already exited while its close has not
    finished is still retiring. A release registered then is deferred, and
    it runs, once, when that close completes: nothing waits on the worker's
    exit alone, and nothing polls (#4328)."""
    backend = sqlite_backend_module.SQLiteBackend(str(tmp_path / "exited.db"))
    connection = await aiosqlite.connect(str(tmp_path / "exited.db"))
    await connection.close()
    assert not sqlite_backend_module._aiosqlite_worker_is_alive(connection)
    close_may_finish = asyncio.Event()

    async def close_still_running():
        await close_may_finish.wait()

    close_task = asyncio.create_task(close_still_running())
    backend._retired_connection_closes[connection] = (
        sqlite_backend_module._RetainedAiosqliteClose(close_task=close_task)
    )
    assert backend.connection_retirement_pending

    released = []

    class Owner:
        def _admit_agent_release(self, name, release):
            released.append((name, release))
            return None

        def _agent_release_deferred(self, name, release, reason):
            return None

        async def _agent_release_ready(self):
            return None

        def _agent_release_admissible(self):
            return True

        def _agent_release_lock(self):
            return lock

        async def _agent_released(self, name):
            released.append(("released", name))

    lock = asyncio.Lock()
    releases = AgentResourceReleases(Owner())
    releases.retain("Exited", StorageRetirementHandle(backend))
    outcome = releases.release_agent_resources("Exited", AgentRelease(refund=True))
    assert isinstance(outcome, AgentReleaseDeferred)
    assert releases.reserves("Exited") and releases.deferred_refund("Exited")
    for _turn in range(50):
        await asyncio.sleep(0)
    assert released == []

    close_may_finish.set()
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("Exited")),
        step="the deferred release running once the close completes",
    )
    assert released == [("Exited", AgentRelease(refund=True)), ("released", "Exited")]
    assert not releases.pending


@pytest.mark.asyncio
async def test_a_release_deferred_while_only_the_sqlalchemy_engine_retires_runs_after_it(
    tmp_path,
):
    """A database whose backend has retired but whose SQLAlchemy engine is
    still being disposed is still retiring; its deferred release runs once
    the disposal ends."""
    from kestrel_sovereign.storage.sqla.session import SovereignSqlaSessionFactory

    database = object.__new__(AsyncDatabase)
    database._backend = SimpleNamespace(connection_retirement_pending=False)
    factory = object.__new__(SovereignSqlaSessionFactory)
    factory._session_close_tasks = set()
    factory._driver_close_tasks = set()
    factory._retired_sqlite_closes = {}
    dispose_may_finish = asyncio.Event()
    factory._engine_dispose_task = asyncio.create_task(dispose_may_finish.wait())
    database._sovereign_sqla_retirement_owner = factory
    assert database.connection_retirement_pending

    releases = AgentResourceReleases()
    releases.retain("EngineOnly", StorageRetirementHandle(database))
    assert isinstance(
        releases.release_agent_resources("EngineOnly"), AgentReleaseDeferred
    )
    for _turn in range(50):
        await asyncio.sleep(0)
    assert releases.reserves("EngineOnly")

    dispose_may_finish.set()
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("EngineOnly")),
        step="the release once the engine disposal ends",
    )
    assert isinstance(
        releases.release_agent_resources("EngineOnly"), AgentResourcesReleased
    )


class _RetiringDatabase:
    """A database whose retirement the test ends."""

    def __init__(self, retiring: bool = True):
        self.connection_retirement_pending = retiring
        self._retired = asyncio.Event()
        if not retiring:
            self._retired.set()

    def retire(self) -> None:
        self.connection_retirement_pending = False
        self._retired.set()

    async def wait_for_connection_retirement(self) -> None:
        await self._retired.wait()


class _RecordingOwner:
    """An owner that records what it admits and what it is told was deferred."""

    def __init__(self):
        self.admitted: list[tuple[str, AgentRelease]] = []
        self.released: list[str] = []
        self.deferred: list[tuple[str, AgentRelease, str]] = []
        self.settle_gate: asyncio.Event | None = None
        self.lock = asyncio.Lock()

    def _admit_agent_release(self, name, release):
        self.admitted.append((name, release))
        return name

    async def _settle_agent_release(self, name, admission):
        if self.settle_gate is not None:
            await self.settle_gate.wait()
        return []

    def _agent_release_deferred(self, name, release, reason):
        self.deferred.append((name, release, reason))

    async def _agent_release_ready(self):
        return None

    def _agent_release_admissible(self):
        return True

    def _agent_release_lock(self):
        return self.lock

    async def _agent_released(self, name):
        self.released.append(name)


@pytest.mark.asyncio
async def test_a_release_whose_runner_ended_unrun_runs_whole_and_once():
    """A registered release whose runner ended before running it (its event
    loop ended) is not stranded: a later release of the same agent is
    deferred behind it, and both run together, once."""
    from kestrel_sovereign.multi_agent.agent_release import RuntimeNamespaceRelease

    owner, database = _RecordingOwner(), _RetiringDatabase()
    releases = AgentResourceReleases(owner)
    releases.retain("Stranded", StorageRetirementHandle(database))
    assert isinstance(
        releases.release_agent_resources("Stranded", AgentRelease(refund=True)),
        AgentReleaseDeferred,
    )
    [entry] = releases._entries.values()
    entry.runner.cancel()
    await asyncio.wait({entry.runner})
    database.retire()
    runtime = RuntimeNamespaceRelease(agent_name="Stranded", agent_id="did:test:stranded")
    later = releases.release_agent_resources("Stranded", AgentRelease(runtime=runtime))
    assert isinstance(later, AgentReleaseDeferred)
    assert owner.admitted == []
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("Stranded")), step="the whole release",
    )
    [(name, admitted)] = owner.admitted
    assert name == "Stranded" and admitted.refund and admitted.runtime is not None
    assert owner.released == ["Stranded"]


@pytest.mark.asyncio
async def test_a_deferral_whose_durable_record_fails_still_runs_its_release():
    """The owner's durable record of a deferral (a refund's obligation) can
    fail to write. That failure reaches the caller, but the release it
    deferred is registered with a runner already armed, so it still runs,
    whole and once, when the storage lets go: it is never left registered
    with nothing to run it."""
    owner, database = _RecordingOwner(), _RetiringDatabase()

    def record_fails(name, release, reason):
        raise OSError("the obligation store is not writable")

    owner._agent_release_deferred = record_fails
    releases = AgentResourceReleases(owner)
    releases.retain("Unrecorded", StorageRetirementHandle(database))
    with pytest.raises(OSError, match="not writable"):
        releases.release_agent_resources("Unrecorded", AgentRelease(refund=True))
    [entry] = releases._entries.values()
    assert entry.release is not None and entry.running
    assert owner.admitted == []
    database.retire()
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("Unrecorded")),
        step="the release whose deferral was not recorded",
    )
    [(name, admitted)] = owner.admitted
    assert name == "Unrecorded" and admitted.refund
    assert owner.released == ["Unrecorded"]


@pytest.mark.asyncio
async def test_storage_that_has_let_go_reserves_nothing():
    """A retained handle whose storage has let go, with nothing registered,
    does not keep the name; the empty release lets it go."""
    releases = AgentResourceReleases(_RecordingOwner())
    releases.retain("Settled", StorageRetirementHandle(_RetiringDatabase(retiring=False)))
    assert not releases.reserves("Settled") and not releases.pending
    assert isinstance(
        releases.release_agent_resources("Settled"), AgentResourcesReleased
    )
    assert "settled" not in releases._entries


@pytest.mark.asyncio
async def test_a_handle_retained_while_a_release_runs_keeps_the_name():
    """A handle retained for the agent while its deferred release is running
    (a later shutdown of the same name) keeps the name reserved until that
    handle completes too; the release itself is not run again."""
    owner, database = _RecordingOwner(), _RetiringDatabase()
    owner.settle_gate = asyncio.Event()
    releases = AgentResourceReleases(owner)
    releases.retain("Again", StorageRetirementHandle(database))
    releases.release_agent_resources("Again", AgentRelease(refund=True))
    database.retire()
    await await_within_hang_guard(
        _until(lambda: owner.admitted), step="the deferred release being admitted",
    )
    shutdown = asyncio.get_running_loop().create_future()
    releases.retain("Again", StorageRetirementHandle(None, shutdown=shutdown))
    owner.settle_gate.set()
    for _turn in range(50):
        await asyncio.sleep(0)
    assert releases.reserves("Again")
    shutdown.set_result(None)
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("Again")), step="the second handle",
    )
    assert [name for name, _release in owner.admitted] == ["Again"]


# ---------------------------------------------------------------------------
# The gap, closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_manager_keeps_the_storage_handle_not_the_agent(
    tmp_path, monkeypatch, refunds
):
    """Before #4328 no release could reach the retirement fact: the manager
    dropped its agent before admitting the refund, and nothing it held led
    to the database, so the refund ran while the worker was still in its
    native close. The manager now holds the database through its retained
    handle, never the agent; the refund is deferred while that database is
    retiring, and the retirement completing runs it once and lets the
    handle go."""
    async with booted_agent(
        tmp_path / "child", name="HandleChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "HandleChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "HandleChild", held)
            await _nothing_runs_on_its_own(refunds)
            assert manager._releases().deferred_refund("HandleChild")
            assert path_from(manager, agent) is None
            to_database = path_from(manager, held.database)
            assert to_database is not None and "StorageRetirementHandle" in to_database
            assert manager.agent_releases_pending()
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("HandleChild")
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="the deferred release finishing",
        )
        assert refunds.names == ["HandleChild"]
        assert "HandleChild" not in manager._child_budgets
        assert not manager._releases().reserves("HandleChild")
        assert path_from(manager, held.database) is None


@pytest.mark.asyncio
async def test_a_removal_whose_storage_retired_refunds_at_once_and_keeps_nothing(
    tmp_path, refunds
):
    """A removal whose storage close finished has nothing to wait for: the
    refund runs during the removal, and the manager keeps no handle."""
    async with booted_agent(
        tmp_path / "child", name="CleanChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "CleanChild", agent)
        database = agent._raw_storage.db
        assert await manager.remove_agent("CleanChild") is True
        assert refunds.names == ["CleanChild"]
        assert not database.connection_retirement_pending
        assert not manager._releases().reserves("CleanChild")
        assert path_from(manager, database) is None
        assert not manager.agent_releases_pending()


# ---------------------------------------------------------------------------
# Acceptance cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_case_1_a_quarantined_removal_does_not_refund_while_storage_retires(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 1: a removal handed to quarantine before its outcome
    is known does not refund the delegated budget, while the shutdown runs
    nor once it has ended with the worker still in its native close. The
    name stays reserved; the worker's exit runs the one refund."""
    async with booted_agent(
        tmp_path / "child", name="QuarantineChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "QuarantineChild", agent)
        held = _HeldClose(agent, monkeypatch, watched=False)
        monkeypatch.setattr(agent_manager_module, "SHUTDOWN_TIMEOUT", 0.2)
        try:
            removed = await await_within_hang_guard(
                manager.remove_agent("QuarantineChild"),
                step="removing QuarantineChild",
            )
            assert removed is True
            reapers = {
                record.task
                for record in manager._quarantined_shutdown_reapers.values()
            }
            assert reapers, "the shutdown was not handed to quarantined cleanup"
            assert refunds.names == []
            assert manager._releases().deferred_refund("QuarantineChild")
            await wait_for_thread_event(held.entered, step="the held native close")
            await await_within_hang_guard(
                asyncio.wait(reapers), step="the quarantined shutdown",
            )
            assert held.worker.is_alive()
            assert held.database.connection_retirement_pending
            await _nothing_runs_on_its_own(refunds)
            assert "QuarantineChild" in manager._child_budgets
            # The deferred hold and the retained handle each reserve the name.
            with pytest.raises(
                RuntimeError,
                match="unresolved delegated budget cleanup|not yet released",
            ):
                await manager._admit_agent_operation("QuarantineChild", kind="load")
            manager._child_budgets.pop("QuarantineChild")
            with pytest.raises(RuntimeError, match="not yet released"):
                await manager._admit_agent_operation("QuarantineChild", kind="load")
            manager._child_budgets["QuarantineChild"] = (
                _delegated(agent.did), SimpleNamespace(),
            )
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("QuarantineChild")
        await await_within_hang_guard(
            _until(lambda: not manager._releases().reserves("QuarantineChild")),
            step="the deferred release finishing",
        )
        assert refunds.names == ["QuarantineChild"]
        assert "QuarantineChild" not in manager._child_budgets


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later", ["removal", "fleet-shutdown", "spawn-rollback-refund"],
)
async def test_case_2_a_later_owner_does_not_refund_a_deferred_budget(
    tmp_path, monkeypatch, refunds, later
):
    """Acceptance case 2: while the worker still runs, a later removal of the
    same agent, a fleet shutdown's terminal drain, and a spawn rollback's
    refund all leave its refund deferred. The removal is refused with the
    existing ValueError; the other two treat the deferral as not failed.
    Nothing is refunded until the worker exits, and then once."""
    async with booted_agent(
        tmp_path / "child", name="LaterChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "LaterChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "LaterChild", held)
            if later == "removal":
                with pytest.raises(ValueError, match="not yet released"):
                    await manager.remove_agent("LaterChild")
            elif later == "fleet-shutdown":
                await await_within_hang_guard(
                    manager.shutdown_all(), step="the fleet shutdown"
                )
            else:
                assert await manager._release_rolled_back_child_budget(
                    "LaterChild"
                ) is False
                assert await manager._child_runtime_or_delegated_hold_is_live(
                    "LaterChild"
                ) == (False, False)
            assert held.worker.is_alive()
            await _nothing_runs_on_its_own(refunds)
            assert "LaterChild" in manager._child_budgets
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("LaterChild")
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="the deferred release finishing",
        )
        assert refunds.names == ["LaterChild"]


@pytest.mark.asyncio
async def test_case_4_a_retried_delete_is_a_controlled_409(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 4: DELETE of an agent whose removal was handed to
    quarantine while its storage close was held succeeds; retrying it while
    the storage still retires is a controlled 409, not a 500."""
    async with booted_agent(
        tmp_path / "child", name="DeletedChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "DeletedChild", agent)
        held = _HeldClose(agent, monkeypatch, watched=False)
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(agent_manager=manager))
        )
        monkeypatch.setattr(agent_manager_module, "SHUTDOWN_TIMEOUT", 0.2)
        try:
            first = await await_within_hang_guard(
                delete_agent.__wrapped__(request, "DeletedChild"),
                step="the first DELETE",
            )
            assert first["success"] is True
            reapers = {
                record.task
                for record in manager._quarantined_shutdown_reapers.values()
            }
            await wait_for_thread_event(held.entered, step="the held native close")
            await await_within_hang_guard(
                asyncio.wait(reapers), step="the quarantined shutdown",
            )
            assert held.worker.is_alive()
            assert held.database.connection_retirement_pending
            with pytest.raises(HTTPException) as retried:
                await delete_agent.__wrapped__(request, "DeletedChild")
            assert retried.value.status_code == 409
            assert "not yet released" in str(retried.value.detail)
            assert refunds.names == []
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("DeletedChild")


@pytest.mark.asyncio
async def test_case_5_a_standalone_session_reports_storage_not_yet_released(
    tmp_path, monkeypatch
):
    """Acceptance case 5: ``kestrel shell`` and ``python -m
    kestrel_sovereign.main`` finish through ``complete_bound_agent_shutdown``.
    With the worker still in its native close it raises nothing and reports
    the storage not yet released; once the worker has exited, released."""
    closed_contexts = []

    async def close_context(context):
        closed_contexts.append(context)

    monkeypatch.setattr(enforcement, "close_bound_host_context", close_context)
    async with booted_agent(
        tmp_path, name="ShellAgent", provenance=_PROVENANCE, features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            held.step_may_finish.set()
            await await_within_hang_guard(
                asyncio.wait({held.retained}), step="the retained storage close",
            )
            context = object()
            released = await enforcement.complete_bound_agent_shutdown(
                agent, context, prior_errors=[held.first.exception()],
            )
            assert released is False
            assert held.worker.is_alive()
            assert closed_contexts == [context]
        await _join_the_released_worker(held.worker)
        assert await enforcement.complete_bound_agent_shutdown(agent, context) is True
    for module in ("cli", "main"):
        source = pathlib.Path(kestrel_sovereign.__file__).with_name(f"{module}.py")
        assert "print(STORAGE_NOT_YET_RELEASED)" in source.read_text(), module


@asynccontextmanager
async def _lifespan_teardown_leaving_storage_retiring(
    tmp_path, monkeypatch, name, *, topology
):
    """A host lifespan whose one agent's storage close was retained, still
    held, before the lifespan's teardown runs."""
    async with booted_agent(
        tmp_path, name=name, provenance=_PROVENANCE, features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            held.step_may_finish.set()
            await await_within_hang_guard(
                asyncio.wait({held.retained}), step="the retained storage close",
            )
            async with _serving_host(agent, name, topology=topology) as (
                manager, driver,
            ):
                if manager is not None:
                    manager._child_budgets[name] = (
                        _delegated(agent.did), SimpleNamespace(),
                    )
                yield SimpleNamespace(
                    agent=agent, manager=manager, driver=driver,
                    app=driver.config.app, held=held,
                )
        await _join_the_released_worker(held.worker)


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_case_6_a_new_lifespan_is_refused_until_storage_retires(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 6: the fleet lifespan's teardown keeps its agent
    manager while an agent's storage is retiring, so a new lifespan is
    refused and the databases cannot reopen under the live worker. Once the
    worker exits the deferred refund runs, and the next lifespan's start
    lets the manager go and is admitted."""
    async with _lifespan_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "LifespanAgent", topology="fleet",
    ) as fleet:
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.held.worker.is_alive()
        assert fleet.app.state.agent_manager is fleet.manager
        await _nothing_runs_on_its_own(refunds)
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(fleet.app)
        assert fleet.app.state.agent_manager is fleet.manager
        fleet.held.release.set()
        await _join_the_released_worker(fleet.held.worker)
        await refunds.until("LifespanAgent")
        await await_within_hang_guard(
            _until(lambda: not fleet.manager.agent_releases_pending()),
            step="the deferred release finishing",
        )
        server._require_retired_server_resources(fleet.app)
        assert fleet.app.state.agent_manager is None
        assert refunds.names == ["LifespanAgent"]


def _errors_in(error: BaseException | None) -> list[BaseException]:
    """``error`` and every error its cause, context or group carries."""
    found: list[BaseException] = []
    pending = [error]
    while pending:
        current = pending.pop()
        if current is None or any(current is known for known in found):
            continue
        found.append(current)
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return found


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
@pytest.mark.parametrize("kind", ["cancelled", "failed"])
async def test_a_deferred_refund_failure_is_surfaced_at_the_next_lifespan(
    tmp_path, monkeypatch, refunds, kind
):
    """A deferred refund that fails is surfaced, never dropped with the
    manager (rv-4328-2). Only ``Exception`` instances are grouped into the
    refusal; a ``CancelledError`` is not a refusal to report and propagates
    as itself (rv-4328-3). Either way the manager is kept, on every start."""
    async with _lifespan_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "CancelledRefundAgent", topology="fleet",
    ) as fleet:
        refunds.failures["CancelledRefundAgent"] = (
            asyncio.CancelledError("the refund was cancelled by a third party")
            if kind == "cancelled"
            else RuntimeError("the creditor wallet refused the refund")
        )
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.app.state.agent_manager is fleet.manager
        fleet.held.release.set()
        await _join_the_released_worker(fleet.held.worker)
        await await_within_hang_guard(
            _until(lambda: fleet.manager.deferred_agent_release_failures()),
            step="the deferred refund failing",
        )
        [failure] = fleet.manager.deferred_agent_release_failures()
        for _start in range(2):
            if kind == "cancelled":
                assert isinstance(failure, asyncio.CancelledError)
                with pytest.raises(asyncio.CancelledError) as raised:
                    server._require_retired_server_resources(fleet.app)
                assert raised.value is failure
            else:
                with pytest.raises(
                    RuntimeError, match="must retire before restart",
                ) as refused:
                    server._require_retired_server_resources(fleet.app)
                group = refused.value.__cause__
                assert isinstance(group, ExceptionGroup)
                assert any(
                    error is failure for error in _errors_in(refused.value)
                ), "the failed refund is not carried by the refusal"
            assert fleet.app.state.agent_manager is fleet.manager
        assert refunds.names == ["CancelledRefundAgent"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_case_6_a_standalone_lifespan_is_refused_until_storage_retires(
    tmp_path, monkeypatch
):
    """Acceptance case 6, standalone topology: the teardown lets the agent go
    but keeps its storage handle, never the agent, and a new lifespan, which
    would open the same databases, is refused until the handle completes."""
    async with _lifespan_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "StandaloneAgent", topology="single",
    ) as host:
        await asyncio.wait_for(host.driver.shutdown(), _BUDGET_SECONDS)
        assert not host.driver.should_exit, "the lifespan teardown failed"
        assert host.held.worker.is_alive()
        assert host.app.state.agent is None
        releases = host.app.state.agent_resource_releases
        assert releases.pending
        assert path_from(releases, host.agent) is None
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(host.app)
        host.held.release.set()
        await _join_the_released_worker(host.held.worker)
        await await_within_hang_guard(
            _until(lambda: not releases.pending), step="the handle completing",
        )
        server._require_retired_server_resources(host.app)
        assert host.app.state.agent_resource_releases is None


# ---------------------------------------------------------------------------
# A standalone root's spawn tree
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stopped_standalone_root_is_not_paid_a_refund_deferred_past_its_shutdown(
    tmp_path, monkeypatch
):
    """A standalone root's spawn manager publishes the root itself, and the
    root's shutdown never goes through ``remove_agent``. Its descendant whose
    close overran has its refund deferred until that storage lets go, which
    is after the root's own shutdown has closed its wallet. That refund is
    not paid into the root's wallet: the root stopped being a live creditor
    once its descendants were stopped, so the refund stays owed (an open
    obligation with its amount). Restored (a re-enable), the root is a live
    creditor again and one operator pass pays it once (rv-4328-3, r7 F1).

    The real refund path and settlement router run, against a fake wallet."""
    root_did = "did:test:standalone-root"
    async with booted_agent(
        tmp_path / "child", name="DeferredChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path, startup_roster_enabled=False)
        wallet = SettlementWallet(agent_id=root_did, initial_balance=100)
        root = SimpleNamespace(did=root_did, agent_id=root_did, wallet=wallet)
        manager._agents["Root"] = root
        manager._agent_names[root_did] = "Root"
        delegated = await create_delegated_wallet(
            wallet, root_did, agent.did, Decimal("30"),
        )
        await delegated.transfer(Decimal("10"), "work")
        manager._agents["DeferredChild"] = agent
        manager._agent_names[agent.did] = "DeferredChild"
        manager._child_budgets["DeferredChild"] = (delegated, wallet)
        held = _HeldClose(agent, monkeypatch)
        stopped = []

        async def stop_descendants(parent_did, *, offboard_runtime):
            assert (parent_did, offboard_runtime) == (root_did, False)
            await _remove_leaving_storage_retiring(manager, "DeferredChild", held)
            stopped.append(parent_did)
            return 1

        monkeypatch.setattr(manager, "terminate_children", stop_descendants)
        try:
            await await_within_hang_guard(
                manager.shutdown_spawn_authority_tree(root),
                step="stopping the root's spawn tree",
            )
            assert stopped == [root_did]
            assert held.worker.is_alive()
            assert manager._releases().deferred_refund("DeferredChild")
            # The root is still published in its own spawn manager, with the
            # wallet its shutdown now closes.
            assert manager._agents["Root"] is root
            with pytest.raises(ValueError, match="not live"):
                await manager.settle_open_delegated_obligations("Root")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="the deferred refund running",
        )
        assert manager.deferred_agent_release_failures() == []
        assert wallet.status_calls == [] and wallet.release_calls == []
        assert wallet.credits == []
        [owed] = manager._delegated_obligations().obligations()
        assert owed.key == (delegated.allocation.allocation_id, root_did)
        assert (owed.state, owed.amount) == (STATE_OPEN, "20")
        assert "DeferredChild" not in manager._child_budgets

        # Re-enabled, the root is restored and is a live creditor again.
        monkeypatch.setattr(manager, "load_from_config", AsyncMock(return_value=0))
        await manager.restore_spawn_authority_tree(root)
        await manager.settle_open_delegated_obligations("Root")
        assert wallet.credits == [Decimal("20")]
        assert manager._delegated_obligations().obligations() == []


@pytest.mark.asyncio
async def test_a_standalone_teardown_keeps_the_roots_spawn_manager_while_storage_retires(
    monkeypatch,
):
    """The standalone teardown asks the root's Spawn feature for its own
    spawn manager and keeps it, as a fleet's manager is kept, while a
    stopped descendant's storage is still retiring: a new lifespan, which
    would restore those descendants and reopen their databases, is refused
    until that storage lets go and its deferred release has run (r7 F1)."""
    from fastapi import FastAPI

    manager = AgentManager(startup_roster_enabled=False)
    database = _RetiringDatabase()
    owner = _RecordingOwner()
    releases = AgentResourceReleases(owner)
    releases.retain("StoppedChild", StorageRetirementHandle(database))
    assert isinstance(
        releases.release_agent_resources("StoppedChild", AgentRelease(refund=True)),
        AgentReleaseDeferred,
    )
    manager._agent_resource_releases = releases
    assert manager.agent_releases_pending()
    feature = SpawnFeature.__new__(SpawnFeature)
    feature._retained_standalone_manager = manager
    assert feature.standalone_spawn_manager() is manager
    root = SimpleNamespace(
        get_feature=lambda name: feature if name == "SpawnFeature" else None,
    )
    shutdowns = []

    async def stopped(agent, **_kwargs):
        shutdowns.append(agent)
        return True

    monkeypatch.setattr(server, "_shutdown_single_agent", stopped)
    app = FastAPI()
    app.state.agent = root
    await server._shutdown_server_agents(app)
    assert shutdowns == [root]
    assert app.state.agent is None
    assert app.state.agent_managers_releasing == [manager]
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)

    database.retire()
    await await_within_hang_guard(
        _until(lambda: not manager.agent_releases_pending()),
        step="the descendant's deferred release",
    )
    assert [name for name, _release in owner.admitted] == ["StoppedChild"]
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []


class _CloseFailed:
    """A primary database whose retirement nothing can complete."""

    connection_retirement_pending = True
    connection_retirement_failed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("spawn_feature", ["serving", "soft-disabled"])
async def test_a_standalone_roots_spawn_tree_is_in_health_and_reached_by_the_host_routes(
    tmp_path, monkeypatch, spawn_feature,
):
    """A standalone server has no ``app.state.agent_manager``: its root's
    descendants live in the manager its Spawn feature owns, kept by the
    feature while the root serves, and retained once a soft-disable stopped
    the tree. ``/health/detailed`` reports that manager's
    ``agent_resource_releases`` check, and the host release routes act on
    it: a descendant whose storage close failed, and the open obligation its
    deferred refund recorded, are never silent, and an operator can release
    them (C3, rv-4328-2). Before this, health returned only the root's own
    result and every route answered 503.

    The real refund path and settlement router then pay the creditor once,
    against a fake wallet."""
    import httpx
    from unittest.mock import MagicMock

    from tests.unit.test_delegated_settlement import _held

    manager, wallet, _delegated_budget = await _held(tmp_path)
    releases = manager._releases()
    releases.retain("Debtor", StorageRetirementHandle(_CloseFailed()))
    held = releases.release_agent_resources("Debtor", AgentRelease(refund=True))
    assert isinstance(held, AgentReleaseDeferred) and held.held
    [owed] = manager._delegated_obligations().obligations()
    assert (owed.state, owed.amount) == (STATE_OPEN, None)

    feature = SpawnFeature.__new__(SpawnFeature)
    if spawn_feature == "serving":
        feature._agent_manager = manager
        feature._standalone_manager_owned = True
    else:
        feature._retained_standalone_manager = manager
    health_feature = MagicMock()
    health_feature.get_latest = AsyncMock(
        return_value={"status": "healthy", "checks": []},
    )
    health_feature.__class__.__name__ = "HealthFeature"
    root = MagicMock()
    root.features = {"HealthFeature": health_feature}
    root.get_feature = lambda name: feature if name == "SpawnFeature" else None

    app = server.app
    for attribute, value in (
        ("agent", root), ("agent_manager", None), ("startup_error", None),
        ("mandatory_feature_failures", []),
    ):
        monkeypatch.setattr(app.state, attribute, value, raising=False)
    monkeypatch.setenv("KESTREL_API_KEY", "standalone-test-key")
    headers = {"X-API-Key": "standalone-test-key"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://host.test",
    ) as client:
        detailed = await client.get("/health/detailed", headers=headers)
        assert detailed.status_code == 200, detailed.text
        body = detailed.json()
        [check] = [
            check for check in body["checks"]
            if check["name"] == "agent_resource_releases"
        ]
        assert check["status"] == "fail", check
        assert check["details"]["failed_storage_retirements"] == ["Debtor"]
        obligations = check["details"]["delegated_refund_obligations"]
        assert obligations["open_obligations"] == 1, obligations
        assert body["status"] == "degraded"

        released = await client.post(
            "/api/host/releases/failed-storage/Debtor",
            json={"reason": "the database file was checked by hand"},
            headers=headers,
        )
        assert released.status_code == 200, released.text
        await await_within_hang_guard(
            _until(lambda: not releases.reserves("Debtor")),
            step="the operator-released descendant's release",
        )
        assert wallet.credits == [Decimal("20")]
        assert manager._delegated_obligations().obligations() == []
        settled = await client.get("/health/detailed", headers=headers)
    [check] = [
        check for check in settled.json()["checks"]
        if check["name"] == "agent_resource_releases"
    ]
    assert check["status"] == "pass", check


# ---------------------------------------------------------------------------
# Reopening the databases, and agents never published
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_name_is_not_admitted_again_while_its_storage_retires(
    tmp_path, monkeypatch, refunds
):
    """Admitting the removed agent's name again (load, create or spawn)
    reopens its databases: it is refused while its storage is retiring, even
    with no delegated hold left to reserve it, and admitted once the
    deferred release has run."""
    async with booted_agent(
        tmp_path / "child", name="ReopenChild", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        manager._agents["ReopenChild"] = agent
        manager._agent_names[agent.did] = "ReopenChild"
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "ReopenChild", held)
            with pytest.raises(RuntimeError, match="not yet released"):
                await manager._admit_agent_operation("ReopenChild", kind="load")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await await_within_hang_guard(
            _until(lambda: not manager._releases().reserves("ReopenChild")),
            step="the deferred release finishing",
        )
        admission, owned = await manager._admit_agent_operation(
            "ReopenChild", kind="load"
        )
        assert owned
        await manager._release_agent_operation(admission)


@pytest.mark.asyncio
async def test_a_never_published_agent_keeps_its_handle_through_a_rollback(
    tmp_path, monkeypatch, refunds
):
    """An initialized agent that is never published is shut down by the
    manager too. Its handle is retained before that shutdown starts, so a
    rolled-back spawn's refund afterwards is deferred while the worker runs,
    not failed, and runs once the worker exits."""
    async with booted_agent(
        tmp_path / "child", name="Unpublished", provenance=_PROVENANCE,
        features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        manager._child_budgets["Unpublished"] = (_delegated(agent.did), SimpleNamespace())
        held = _HeldClose(agent, monkeypatch)
        try:
            discard = asyncio.create_task(
                manager._shutdown_retained_unregistered_agent("Unpublished", agent)
            )
            await held.overrun_watched()
            await await_within_hang_guard(discard, step="the unpublished agent's shutdown")
            assert held.worker.is_alive()
            assert manager._releases().reserves("Unpublished")
            assert await manager._release_rolled_back_child_budget("Unpublished") is False
            await _nothing_runs_on_its_own(refunds)
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("Unpublished")
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="the deferred release finishing",
        )
        assert refunds.names == ["Unpublished"]


@pytest.mark.asyncio
async def test_a_failed_spawn_cleanup_refunds_after_the_drain_seals_and_the_drain_returns(
    tmp_path, refunds,
):
    """A failed-spawn cleanup admitted before a terminal drain sealed can
    reach its refund only after the seal. The rollback owns and joins that
    refund, so the seal does not refuse it: refused, the cleanup would retry
    it every second under the drain's join and the drain would never return.
    Here the cleanup finishes, the drain returns, and the hold is refunded
    once with no unsafe ordinary-release evidence left behind (#4328)."""
    name = "SealedRollbackChild"
    did = "did:test:sealed-rollback-child"
    child = SimpleNamespace(did=did, agent_id=did)
    manager = AgentManager(base_data_dir=tmp_path)
    manager._child_budgets[name] = (_delegated(did), SimpleNamespace())
    admission = AgentOperationAdmission(
        name=name,
        canonical_name=name.casefold(),
        kind="spawn",
        registration_epoch=0,
        owner_task=asyncio.current_task(),
        child=child,
        unpublished_cleanup_deferred_to_spawn=True,
    )
    shutdown_started = asyncio.Event()
    shutdown_may_finish = asyncio.Event()

    async def discard(child_name, agent):
        shutdown_started.set()
        await shutdown_may_finish.wait()

    manager._discard_unpublished_initialized_agent = discard

    async def offboard(agent, **_kwargs):
        return False, None

    manager._offboard_agent_runtime_namespace = offboard

    assert await manager._handoff_failed_spawn_cleanup(admission, child) is False
    await await_within_hang_guard(
        shutdown_started.wait(), step="the failed spawn's shutdown starting",
    )
    drain = asyncio.create_task(manager.drain_quarantined_shutdowns())
    try:
        await await_within_hang_guard(
            _until(lambda: manager._quarantined_shutdown_handoffs_sealed),
            step="the terminal drain sealing",
        )
        assert refunds.names == []
        shutdown_may_finish.set()
        await await_within_hang_guard(
            _until(lambda: refunds.names == [name]),
            step="the rolled-back spawn's refund after the drain sealed",
        )
        await await_within_hang_guard(
            drain, step="the drain joining the failed-spawn cleanup",
        )
    finally:
        shutdown_may_finish.set()
        if not drain.done():
            # Only a regression reaches here. Nothing can cancel the drain
            # while it joins the cleanup, which retries its refused refund:
            # let that retry through so the drain ends and the loop closes.
            manager._quarantined_shutdown_handoffs_sealed = False
            await asyncio.wait({drain}, timeout=10.0)
    assert refunds.names == [name]
    assert name not in manager._child_budgets
    assert manager._quarantined_shutdown_reapers == {}
    assert manager._inflight_removal_budget_releases == {}
    assert manager._unsafe_removal_budget_release_failures == {}


@pytest.mark.asyncio
async def test_a_rollback_refund_that_fails_once_leaves_no_unsafe_release(
    tmp_path, refunds,
):
    """The rollback retries its own refund. A failure its retry then fixes
    reaches the rollback alone: it is not registered as an ordinary release,
    whose unsafe evidence every later terminal drain would report until an
    operator acknowledged it."""
    name = "RetriedRollbackChild"
    manager = AgentManager(base_data_dir=tmp_path)
    manager._child_budgets[name] = (
        _delegated("did:test:retried-rollback-child"), SimpleNamespace(),
    )
    refunds.failures[name] = RuntimeError("the creditor wallet is busy")
    with pytest.raises(RuntimeError, match="the creditor wallet is busy"):
        await manager._release_rolled_back_child_budget(name)
    assert name in manager._child_budgets
    refunds.failures.pop(name)
    await manager._release_rolled_back_child_budget(name)
    assert refunds.names == [name, name]
    assert name not in manager._child_budgets
    assert manager._inflight_removal_budget_releases == {}
    assert manager._unsafe_removal_budget_release_failures == {}


# ---------------------------------------------------------------------------
# Storage that never started closing, and a close that failed (rv-4328-2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_close_that_never_started_completes_as_not_retiring(tmp_path):
    """A shutdown that ended before it started the storage close leaves an
    open connection with nothing retiring: the handle reads not retiring, and
    the release is admitted at once rather than waiting forever."""
    from kestrel_sovereign.storage.retirement import StorageRetirementState

    backend = sqlite_backend_module.SQLiteBackend(str(tmp_path / "open.db"))
    await backend.connect()
    try:
        assert backend.is_connected and not backend.connection_retirement_pending
        handle = StorageRetirementHandle(backend)
        assert handle.state is StorageRetirementState.NOT_RETIRING
        assert not handle.retiring
        owner = _RecordingOwner()
        releases = AgentResourceReleases(owner)
        releases.retain("NeverClosed", handle)
        outcome = releases.release_agent_resources("NeverClosed", AgentRelease(refund=True))
        assert isinstance(outcome, AgentResourcesReleased)
        assert owner.admitted == [("NeverClosed", AgentRelease(refund=True))]
        assert not releases.reserves("NeverClosed") and not releases.pending
    finally:
        await backend.close()


async def _backend_whose_close_failed(tmp_path):
    """A backend retaining one close whose native retirement can never be
    confirmed: its worker exited, its close task finished, and nothing left
    would confirm the native connection retired."""
    backend = sqlite_backend_module.SQLiteBackend(str(tmp_path / "failed.db"))
    connection = await aiosqlite.connect(str(tmp_path / "failed.db"))
    await connection.close()
    assert not sqlite_backend_module._aiosqlite_worker_is_alive(connection)

    async def failed_close():
        raise OSError("the native close failed")

    close_task = asyncio.create_task(failed_close())
    await asyncio.wait({close_task})
    backend._retired_connection_closes[connection] = (
        sqlite_backend_module._RetainedAiosqliteClose(
            close_task=close_task,
            acquisition=sqlite_backend_module._SQLiteAcquisition(),
        )
    )
    return backend


@pytest.mark.asyncio
async def test_a_failed_close_reads_failed_and_is_never_waited_for(tmp_path):
    from kestrel_sovereign.storage.retirement import StorageRetirementState

    backend = await _backend_whose_close_failed(tmp_path)
    assert backend.connection_retirement_pending is True
    assert backend.connection_retirement_failed is True
    # Returns at once instead of waiting for a retirement that cannot come.
    await await_within_hang_guard(
        backend.wait_for_connection_retirement(), step="a failed close's wait",
    )
    handle = StorageRetirementHandle(backend)
    assert handle.state is StorageRetirementState.FAILED
    assert await await_within_hang_guard(
        handle.wait(), step="the handle's wait on a failed close",
    ) is StorageRetirementState.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", ["before-it-failed", "after-it-failed"])
async def test_a_failed_close_releases_nothing_until_an_operator_releases_it(
    tmp_path, registered
):
    """A close that failed completes with a typed failure: nothing is
    released, the name stays reserved, the failure is named and counted, and
    only an operator's release runs the registered release, once."""
    from kestrel_sovereign.multi_agent.agent_release import StorageRetirementFailed

    owner = _RecordingOwner()
    releases = AgentResourceReleases(owner)
    if registered == "before-it-failed":
        database = _RetiringDatabase()
        releases.retain("FailedClose", StorageRetirementHandle(database))
        outcome = releases.release_agent_resources("FailedClose", AgentRelease(refund=True))
        assert isinstance(outcome, AgentReleaseDeferred) and not outcome.held
        database.connection_retirement_failed = True
        database._retired.set()
        await await_within_hang_guard(
            _until(lambda: releases.failed_retirements()),
            step="the runner observing the failed close",
        )
    else:
        backend = await _backend_whose_close_failed(tmp_path)
        releases.retain("FailedClose", StorageRetirementHandle(backend))
        outcome = releases.release_agent_resources("FailedClose", AgentRelease(refund=True))
        assert isinstance(outcome, AgentReleaseDeferred) and outcome.held
        assert outcome.reason == "storage_close_failed"
    for _turn in range(50):
        await asyncio.sleep(0)
    assert owner.admitted == []
    assert releases.reserves("FailedClose") and releases.pending
    assert releases.failed_retirements() == ["FailedClose"]
    [failure] = releases.deferred_release_failures
    assert isinstance(failure, StorageRetirementFailed)
    assert failure.agent_name == "FailedClose"
    # Asking again releases nothing and records nothing new.
    again = releases.release_agent_resources("FailedClose")
    assert isinstance(again, AgentReleaseDeferred) and again.held
    assert len(releases.deferred_release_failures) == 1

    assert releases.release_after_failed_retirement("FailedClose") is True
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("FailedClose")),
        step="the operator-released release",
    )
    assert owner.admitted == [("FailedClose", AgentRelease(refund=True))]
    assert releases.release_after_failed_retirement("FailedClose") is False


@pytest.mark.asyncio
async def test_the_manager_names_and_counts_a_failed_close_for_health(tmp_path):
    manager = AgentManager(base_data_dir=tmp_path)
    backend = await _backend_whose_close_failed(tmp_path)
    manager._releases().retain("Failed", StorageRetirementHandle(backend))
    manager._releases().release_agent_resources("Failed", AgentRelease(refund=True))
    health = manager.agent_release_health()
    assert health["failed_storage_retirements"] == ["Failed"]
    check = server._agent_release_health_check(manager)
    assert check["status"] == "fail"
    assert manager.deferred_agent_release_failures()
    assert manager.release_after_failed_storage_retirement("Failed") is True
    assert manager.deferred_agent_release_failures() == []


# ---------------------------------------------------------------------------
# A deferred release's failure is kept only while the record that owns it is
# ---------------------------------------------------------------------------


def _operator_hold(name: str):
    from kestrel_sovereign.spawn.delegated_obligations import (
        DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_RELEASE_REJECTED,
        STATE_DEFERRED,
        DelegatedRefundHeld,
        DelegatedRefundObligation,
    )

    return DelegatedRefundHeld(DelegatedRefundObligation(
        allocation_id=f"allocation:{name}", creditor_agent_id="did:test:creditor",
        creditor_did="did:test:creditor", creditor_name="Creditor",
        debtor_name=name, debtor_did=f"did:test:{name}", allocation_amount="5",
        currency="FIL", state=STATE_DEFERRED, reason=DEFER_OPERATOR_CONFLICT_HOLD,
        source=SOURCE_RELEASE_REJECTED,
    ))


def _acknowledge_owning_record(manager: AgentManager, record: str) -> None:
    kind, _sep, record_id = record.partition(":")
    if kind == "unsafe_removal_budget_release":
        assert manager.acknowledge_unsafe_removal_budget_release_failure(record_id)
    else:
        assert kind == "unsafe_quarantined_shutdown", record
        assert manager.acknowledge_unsafe_quarantined_shutdown_failure(record_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["refund", "removal"])
async def test_a_deferred_release_failure_is_let_go_once_its_owning_record_is_acknowledged(
    tmp_path, refunds, kind,
):
    """A deferred release has no caller, so its failure keeps a server from
    letting the manager go and refuses the next lifespan (rv-4328-2). It is
    not a record of its own: it is named in health with the one record that
    owns it (an unsafe refund or cleanup record), and acknowledging that
    record lets go of the failure and of the manager. Before this, nothing
    ever cleared it and every later lifespan was refused for good."""
    from fastapi import FastAPI

    from kestrel_sovereign.multi_agent.agent_release import RuntimeNamespaceRelease

    name = "FailingRelease"
    manager = AgentManager(base_data_dir=tmp_path)
    if kind == "refund":
        manager._child_budgets[name] = (
            _delegated("did:test:failing-release"), SimpleNamespace(),
        )
        refunds.failures[name] = RuntimeError("the creditor wallet refused the refund")
        release = AgentRelease(refund=True)
    else:
        release = AgentRelease(runtime=RuntimeNamespaceRelease(
            agent_name=name, agent_id="did:test:failing-release",
            target_error=RuntimeError("the runtime namespace cannot be resolved"),
        ))
    database = _RetiringDatabase()
    releases = manager._releases()
    releases.retain(name, StorageRetirementHandle(database))
    assert isinstance(releases.release_agent_resources(name, release), AgentReleaseDeferred)
    app = FastAPI()
    app.state.agent_managers_releasing = [manager]

    database.retire()
    await await_within_hang_guard(
        _until(lambda: manager.deferred_agent_release_failures()),
        step="the deferred release failing",
    )
    [failure] = manager.deferred_agent_release_failures()
    [reported] = manager.agent_release_health()["deferred_release_failures"]
    assert reported["agent_name"] == name
    assert reported["record"].startswith(
        "unsafe_removal_budget_release:" if kind == "refund"
        else "unsafe_quarantined_shutdown:"
    ), reported
    assert server._agent_release_health_check(manager)["status"] == "fail"
    for _start in range(2):
        with pytest.raises(RuntimeError, match="must retire before restart") as refused:
            server._require_retired_server_resources(app)
        assert any(error is failure for error in _errors_in(refused.value))
        assert app.state.agent_managers_releasing == [manager]

    _acknowledge_owning_record(manager, reported["record"])
    assert manager.deferred_agent_release_failures() == []
    assert manager.agent_release_health()["deferred_release_failures"] == []
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []


@pytest.mark.asyncio
async def test_a_held_deferred_refund_is_owned_by_its_obligation_not_kept_by_the_manager(
    tmp_path, refunds,
):
    """A deferred refund held for an operator is owned by its durable
    obligation in operator_conflict_hold, which outlives the manager, is
    reported in health and is resolved by an operator. It is not kept as a
    failure of the manager: that would refuse every later lifespan, and the
    lifespan is where an operator resolves it."""
    from fastapi import FastAPI

    name = "HeldRefund"
    manager = AgentManager(base_data_dir=tmp_path)
    manager._child_budgets[name] = (_delegated("did:test:held-refund"), SimpleNamespace())
    refunds.failures[name] = _operator_hold(name)
    database = _RetiringDatabase()
    releases = manager._releases()
    releases.retain(name, StorageRetirementHandle(database))
    assert isinstance(
        releases.release_agent_resources(name, AgentRelease(refund=True)),
        AgentReleaseDeferred,
    )
    app = FastAPI()
    app.state.agent_managers_releasing = [manager]

    database.retire()
    await await_within_hang_guard(
        _until(lambda: not manager.agent_releases_pending()),
        step="the deferred refund being held",
    )
    assert refunds.names == [name]
    assert name not in manager._child_budgets, "the obligation, not the hold, owns it"
    assert manager.deferred_agent_release_failures() == []
    assert manager.agent_release_health()["deferred_release_failures"] == []
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []
