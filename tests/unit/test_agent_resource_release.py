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
import logging
import pathlib
import sys
import threading
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace

import aiosqlite
import pytest
from fastapi import HTTPException

import kestrel_sovereign
import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign import server
from kestrel_sovereign.endpoints.models import delete_agent
from kestrel_sovereign.hold import enforcement
from kestrel_sovereign.inception_service import generate_secp256k1_keypair
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.multi_agent.config import LocalAgentConfig
from kestrel_sovereign.multi_agent.agent_release import (
    AgentRelease,
    AgentReleaseDeferred,
    AgentResourceReleases,
    AgentResourcesReleased,
)
from kestrel_sovereign.spawn.authority_registry import SpawnAuthorityWitness
from kestrel_sovereign.spawn.mandate import SpawnMandate, sign_mandate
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


def _delegated(child_did: str):
    return SimpleNamespace(
        allocation=SimpleNamespace(child_did=child_did),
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
    starts at ``release_agent_resources``: each link in both chains has
    exactly the one referrer named here, and the chain's head,
    ``AgentManager._admit_agent_release``, is reached only from that
    function (#4328). A new caller of any link fails this test."""
    expected = {
        # The refund.
        "refund_to_parent": {"release_delegated_wallet"},
        "release_delegated_wallet": {"AgentManager._release_child_budget_entry"},
        "_release_child_budget_entry": {"AgentManager._release_child_budget"},
        "_release_child_budget": {
            "AgentManager._release_child_budget_cancellation_safe",
        },
        "_release_child_budget_cancellation_safe": {
            "AgentManager._start_child_budget_release",
        },
        "_start_child_budget_release": {"AgentManager._admit_agent_release"},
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

        def _agent_release_dependencies(self, name):
            return ()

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
    """An owner that records what it admits; its descendants are ``holds``."""

    def __init__(self):
        self.admitted: list[tuple[str, AgentRelease]] = []
        self.released: list[str] = []
        self.holds: dict[str, list[str]] = {}
        self.settle_gate: asyncio.Event | None = None
        self.lock = asyncio.Lock()

    def _admit_agent_release(self, name, release):
        self.admitted.append((name, release))
        return name

    async def _settle_agent_release(self, name, admission):
        if self.settle_gate is not None:
            await self.settle_gate.wait()
        return []

    def _agent_release_dependencies(self, name):
        return list(self.holds.get(name, ()))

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
async def test_a_child_release_that_keeps_failing_is_not_retried_by_its_parent():
    """A descendant whose deferred release fails at admission keeps its hold
    and is not retried in a loop by its waiting parent: the parent waits for
    something to let go instead of repeating the failure."""
    owner, database = _RecordingOwner(), _RetiringDatabase()
    attempts = []

    def admit(name, release):
        attempts.append(name)
        if name == "FailingChild":
            raise RuntimeError("the child's refund cannot be admitted")
        return name

    owner._admit_agent_release = admit
    owner.holds["WaitingParent"] = ["FailingChild"]
    releases = AgentResourceReleases(owner)
    releases.retain("FailingChild", StorageRetirementHandle(database))
    releases.release_agent_resources("FailingChild", AgentRelease(refund=True))
    assert isinstance(
        releases.release_agent_resources("WaitingParent", AgentRelease(refund=True)),
        AgentReleaseDeferred,
    )
    database.retire()
    for _turn in range(300):
        await asyncio.sleep(0)
    assert attempts == ["FailingChild"]
    assert releases.reserves("FailingChild") and releases.reserves("WaitingParent")


def test_a_release_parked_when_its_loop_ended_runs_on_the_next_loop():
    """A deferred release parked behind a descendant's hold when its event
    loop ends is re-armed on the next loop and waits there on that loop's
    own wake-up, then runs once the hold is let go."""
    owner = _RecordingOwner()
    owner.holds["CrossLoopParent"] = ["CrossLoopChild"]
    releases = AgentResourceReleases(owner)

    async def first_loop():
        releases.release_agent_resources("CrossLoopParent", AgentRelease(refund=True))
        for _turn in range(50):
            await asyncio.sleep(0)

    async def next_loop():
        owner.lock = asyncio.Lock()
        releases.resume_deferred_releases()
        for _turn in range(50):
            await asyncio.sleep(0)
        assert owner.admitted == []
        owner.holds.clear()
        releases.notify_released()
        await await_within_hang_guard(
            _until(lambda: not releases.reserves("CrossLoopParent")),
            step="the parent's release on the next loop",
        )

    asyncio.run(first_loop())
    assert releases.reserves("CrossLoopParent") and owner.admitted == []
    asyncio.run(next_loop())
    assert owner.admitted == [("CrossLoopParent", AgentRelease(refund=True))]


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


@pytest.mark.asyncio
async def test_a_parent_waits_while_a_descendant_still_holds_with_nothing_running():
    """A descendant whose refund failed keeps its hold with nothing running
    to release it. The parent's refund would strand that hold, so it waits,
    without polling, until the owner reports something let go (#2113)."""
    owner = _RecordingOwner()
    owner.holds["Parent"] = ["Child"]
    releases = AgentResourceReleases(owner)
    outcome = releases.release_agent_resources("Parent", AgentRelease(refund=True))
    assert isinstance(outcome, AgentReleaseDeferred)
    assert "descendant" in outcome.reason
    for _turn in range(50):
        await asyncio.sleep(0)
    assert owner.admitted == []
    owner.holds.clear()
    releases.notify_released()
    await await_within_hang_guard(
        _until(lambda: not releases.reserves("Parent")), step="the parent's refund",
    )
    assert owner.admitted == [("Parent", AgentRelease(refund=True))]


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


def _register_persistent_child(manager, parent, child, name: str) -> None:
    """Record ``child`` as a persistent spawn of ``parent`` (#4328 case 3).

    A committed, parent-signed mandate with ``ttl_seconds=0`` and the
    persistent registration a fleet shutdown keeps for the next boot: the
    child is a durable descendant of its parent.
    """
    private_key, _public_key = generate_secp256k1_keypair()
    mandate = sign_mandate(
        SpawnMandate(parent_did=parent.did, child_did=child.did, ttl_seconds=0),
        private_key,
    )
    canonical = manager._canonical_agent_name(name)
    manager._child_mandates[name] = mandate
    manager._persistent_spawn_registrations[canonical] = (name, child.did)
    manager._persistent_spawn_parent_dids[canonical] = (child.did, parent.did)
    manager._persistent_spawn_mandates[canonical] = mandate
    assert manager.persistent_spawn_cleanup_children(parent_did=parent.did) == (
        (name, child.did),
    )


def _register_registry_witness(monkeypatch, manager, parent, child, name: str):
    """Leave ``child`` only as a host registry witness of ``parent``.

    The state a crash leaves after the host commits the signed witness and
    before the relationship maps are projected: the registry is the child's
    only restart rail, and the parent's own live key verifies it.
    """
    parent_state = vars(parent)
    mandate = sign_mandate(
        SpawnMandate(parent_did=parent.did, child_did=child.did, ttl_seconds=0),
        parent_state.get("_private_key"),
        parent_identity=parent_state.get("identity"),
    )
    witness = SpawnAuthorityWitness(
        child_name=name,
        child_did=child.did,
        parent_did=parent.did,
        mandate=mandate,
        config=LocalAgentConfig(data_dir=pathlib.Path("agent_data") / name, port=8801),
    )
    monkeypatch.setattr(
        AgentManager, "active_spawn_authority_witnesses", lambda _self: (witness,),
    )
    assert manager._registry_spawn_cleanup_witnesses(parent.did) == (witness,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "child_kind", ["budgeted", "persistent", "registry-witness"],
)
async def test_case_3_a_fleet_shutdown_stops_the_parent_and_reports_it_incomplete(
    tmp_path, monkeypatch, refunds, caplog, child_kind
):
    """Acceptance case 3: in a fleet shutdown, a budgeted parent of a child
    whose storage is still retiring is shut down all the same. The child's
    refund is deferred, and the parent's after it (#2113's leaf-first order);
    the shutdown returns without raising and reports itself incomplete. When
    the worker exits, the child's refund runs, then the parent's, once each.

    ``persistent``: the child is a durable spawn of the parent (a committed
    ``ttl_seconds=0`` mandate and the persistent registration the fleet
    shutdown keeps). ``registry-witness``: the child is known only through
    the host's signed spawn-authority witness. Either way, a stopped child
    whose refund is deferred is not a live descendant, so the parent is still
    shut down."""
    caplog.set_level(logging.WARNING)
    async with booted_agent(
        tmp_path / "parent", name="FleetParent", provenance=_PROVENANCE,
        features=set(),
    ) as parent, booted_agent(
        tmp_path / "child", name="FleetChild", provenance=_PROVENANCE,
        features=set(),
    ) as child:
        manager = AgentManager(base_data_dir=tmp_path)
        parent_wallet = _host(manager, "FleetParent", parent)
        _host(manager, "FleetChild", child, parent_wallet=parent_wallet)
        manager._parent_children[parent.did] = ["FleetChild"]
        if child_kind == "persistent":
            _register_persistent_child(manager, parent, child, "FleetChild")
        elif child_kind == "registry-witness":
            _register_registry_witness(
                monkeypatch, manager, parent, child, "FleetChild",
            )
        held = _HeldClose(child, monkeypatch)
        child_refund = refunds.gates["FleetChild"] = asyncio.Event()
        try:
            teardown = asyncio.create_task(manager.shutdown_all())
            await held.overrun_watched()
            await await_within_hang_guard(teardown, step="the fleet shutdown")
            assert not manager._agents, "the budgeted parent was not stopped"
            assert "has signed child agents" not in caplog.text
            assert "Fleet shutdown incomplete" in caplog.text
            assert held.worker.is_alive()
            await _nothing_runs_on_its_own(refunds)
            assert set(manager._releases().deferred_names()) == {
                "FleetChild", "FleetParent",
            }
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await await_within_hang_guard(
            _until(lambda: "FleetChild" in manager._inflight_removal_budget_releases_by_child),
            step="the child's refund starting",
        )
        for _turn in range(50):
            await asyncio.sleep(0)
        assert refunds.names == []
        assert "FleetParent" not in manager._inflight_removal_budget_releases_by_child, (
            "the parent's refund started before its child's ended"
        )
        child_refund.set()
        await refunds.until("FleetChild", "FleetParent")
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="both deferred releases finishing",
        )
        assert refunds.names == ["FleetChild", "FleetParent"]
        assert not manager._child_budgets
        if child_kind == "persistent":
            # Not destructive: the next boot restarts the child.
            assert manager._persistent_spawn_registrations[
                manager._canonical_agent_name("FleetChild")
            ] == ("FleetChild", child.did)


@pytest.mark.asyncio
async def test_a_parent_with_no_storage_of_its_own_still_refunds_after_its_child(
    tmp_path, monkeypatch, refunds
):
    """A budgeted parent the manager never ran (an unpublished hold) has no
    storage handle of its own. Its refund is still deferred behind its
    child's, whatever the case of its name, and runs after it (#2113)."""
    async with booted_agent(
        tmp_path / "child", name="MixedCaseChild", provenance=_PROVENANCE,
        features=set(),
    ) as child:
        manager = AgentManager(base_data_dir=tmp_path)
        parent_wallet = _delegated("did:test:unrun-parent")
        manager._child_budgets["UnrunParent"] = (parent_wallet, SimpleNamespace())
        _host(manager, "MixedCaseChild", child, parent_wallet=parent_wallet)
        held = _HeldClose(child, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "MixedCaseChild", held)
            assert manager._admit_child_budget_release("UnrunParent") is None
            await _nothing_runs_on_its_own(refunds)
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("MixedCaseChild", "UnrunParent")
        await await_within_hang_guard(
            _until(lambda: not manager.agent_releases_pending()),
            step="both deferred releases finishing",
        )
        assert refunds.names == ["MixedCaseChild", "UnrunParent"]


@pytest.mark.asyncio
async def test_a_parent_behind_a_left_over_child_hold_refunds_once_that_is_refunded(
    tmp_path, refunds
):
    """A child's hold left after a failed refund keeps its parent's refund
    deferred. Refunding the child later, by any path, wakes the parent's
    deferred release, which then runs, once and after the child's."""
    manager = AgentManager(base_data_dir=tmp_path)
    parent_wallet = _delegated("did:test:parent-of-left-over-hold")
    manager._child_budgets["LeftOverParent"] = (parent_wallet, SimpleNamespace())
    manager._child_budgets["LeftOverChild"] = (
        _delegated("did:test:left-over-child"), parent_wallet,
    )
    assert manager._admit_child_budget_release("LeftOverParent") is None
    await _nothing_runs_on_its_own(refunds)
    child_refund = manager._admit_child_budget_release("LeftOverChild")
    await manager._await_child_budget_release_cancellation_safe(child_refund.task)
    await refunds.until("LeftOverChild", "LeftOverParent")
    await await_within_hang_guard(
        _until(lambda: not manager.agent_releases_pending()),
        step="the parent's deferred release",
    )
    assert refunds.names == ["LeftOverChild", "LeftOverParent"]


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
async def test_a_deferred_refund_that_was_cancelled_keeps_the_new_lifespan_refused(
    tmp_path, monkeypatch, refunds
):
    """A deferred refund that ends cancelled is a failure of a control type.
    The next lifespan's start keeps the manager and refuses with the
    ordinary refusal, carrying that cancellation, rather than failing with a
    TypeError from nesting it in an ExceptionGroup and losing it; and it
    keeps refusing on every later start."""
    async with _lifespan_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "CancelledRefundAgent", topology="fleet",
    ) as fleet:
        refunds.failures["CancelledRefundAgent"] = asyncio.CancelledError(
            "the refund was cancelled by a third party"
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
        assert isinstance(failure, asyncio.CancelledError)
        for _start in range(2):
            with pytest.raises(
                RuntimeError, match="must retire before restart",
            ) as refused:
                server._require_retired_server_resources(fleet.app)
            assert any(
                error is failure for error in _errors_in(refused.value)
            ), "the cancelled refund is not carried by the refusal"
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


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_case_7_a_primary_close_overrun_does_not_fail_the_fleet_teardown(
    tmp_path, monkeypatch, refunds, caplog
):
    """Acceptance case 7: a fleet lifespan teardown whose agent's primary
    storage close overran, with the worker still in its native close, does
    not fail: the agent's shutdown completes DEGRADED, every later phase
    runs, and the teardown returns."""
    caplog.set_level(logging.INFO)
    async with _lifespan_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "OverrunAgent", topology="fleet",
    ) as fleet:
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.app.state._lifespan_teardown_error is None
        assert "Application shutdown complete." in caplog.text
        assert "durable cleanup was DEGRADED" in caplog.text
        assert fleet.held.worker.is_alive()
        # Returning is not releasing: nothing was refunded under the worker.
        await _nothing_runs_on_its_own(refunds)
        assert fleet.manager.agent_releases_pending()
        fleet.held.release.set()
        await _join_the_released_worker(fleet.held.worker)
        await refunds.until("OverrunAgent")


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
