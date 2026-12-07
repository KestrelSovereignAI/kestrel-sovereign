"""Irreversible releases wait for an agent's storage to retire (#4328).

A storage close that overruns its deadline lets the agent's shutdown complete
DEGRADED while the worker the close started may still be in its native close
(#4000). The agent manager keeps only that agent's primary database, as a
``StorageRetirementHandle``, and every irreversible release asks it, live, when
it would run: the delegated budget refund, the release of quarantined cleanup,
admitting the agent's name again (which reopens its databases), and a new host
lifespan. A refused release is held; the retirement completing, or a later
sweep, finishes it. Nothing waits for the retirement.

Every test here runs a real booted agent, a real ``AgentManager`` and the
agent's real SQLite backend, with the primary connection's native close held
on its worker until the test releases it.
"""

from __future__ import annotations

import asyncio
import gc
from decimal import Decimal
import logging
import sys
import threading
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign import server
from kestrel_sovereign.endpoints.models import delete_agent
from kestrel_sovereign.hold import enforcement
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.spawn.mandate import SpawnMandate
from kestrel_sovereign.storage.retirement import (
    StorageRetirementHandle,
    agent_storage_retirement_handle,
)
from tests.shared.booted_agent import booted_agent
from tests.unit.test_host_shutdown_budget import (
    _first_teardown_leaving_a_held_storage_close_retained,
    _hold_native_close,
    _join_the_released_worker,
    _BUDGET_SECONDS,
    _serving_host,
    host_budget,  # noqa: F401 - the fixture, requested by name below
)
from tests.utils.aiosqlite_workers import aiosqlite_worker
from tests.utils.virtual_clock import (
    await_within_hang_guard,
    pinned_loop_clock,
    wait_for_thread_event,
)


# ---------------------------------------------------------------------------
# The handle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("database", "pending", "reported", "still_open"),
    [
        (SimpleNamespace(), True, False, False),
        (SimpleNamespace(connection_retirement_pending=None), True, False, False),
        (SimpleNamespace(connection_retirement_pending=True), True, True, False),
        (SimpleNamespace(connection_retirement_pending=False), False, False, False),
        (
            SimpleNamespace(
                connection_retirement_pending=False,
                backend=SimpleNamespace(
                    connection_retirement_pending=False, is_connected=True,
                ),
            ),
            False, False, True,
        ),
        (
            SimpleNamespace(
                connection_retirement_pending=False,
                backend=SimpleNamespace(is_connected=True),
            ),
            False, False, False,
        ),
    ],
    ids=[
        "no-property", "unknown", "retiring", "retired",
        "sqlite-still-open", "backend-without-retirement-still-open",
    ],
)
def test_the_handle_reads_retirement_live_and_fails_closed(
    database, pending, reported, still_open
):
    """Only a database that explicitly reports nothing retiring counts as
    retired; one that cannot say is still retiring, but is not reported to
    an operator as retiring. An open connection is not a retirement: it
    counts, through ``open``, only while the shutdown that closes it runs. A
    backend that owns no retiring workers (PostgreSQL) is never ``open``."""
    handle = StorageRetirementHandle(database)
    assert handle.pending is pending
    assert handle.reported_retiring is reported
    assert handle.open is still_open


def test_an_agent_without_storage_has_no_handle(tmp_path):
    assert agent_storage_retirement_handle(SimpleNamespace()) is None
    assert agent_storage_retirement_handle(
        SimpleNamespace(_raw_storage=SimpleNamespace(db=None))
    ) is None


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


class _Refunds:
    """Every delegated refund the manager performs, in order."""

    def __init__(self):
        self.names: list[str] = []
        #: Refunds that wait for their event before they are made.
        self.gates: dict[str, asyncio.Event] = {}
        #: Refunds that fail, with the error they raise, instead.
        self.failures: dict[str, Exception] = {}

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
        failure = made.failures.get(child_name)
        if failure is not None:
            raise failure
        made.names.append(child_name)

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

    The loop clock is pinned from before the close arms its deadline, so its
    deadline passes only when :meth:`overrun_watched` moves the clock: the
    bounded shutdown tail is still watching the close, which records the
    overrun DEGRADED (the direct path).
    """

    def __init__(self, agent, monkeypatch, *, watched: bool = True):
        loop = asyncio.get_running_loop()
        self.database = agent._raw_storage.db
        connection = self.database.backend._connection
        self.worker = aiosqlite_worker(connection)
        self.entered, self.release = _hold_native_close(connection)
        self.armed = loop.create_future()
        if not watched:
            # The close runs on the real clock: it overruns its own deadline
            # in about a second, while the native close stays held.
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

    async def retire(self) -> None:
        self.release.set()
        await _join_the_released_worker(self.worker)


async def _remove_leaving_storage_retiring(manager, name, held):
    """Remove ``name`` while its close overruns in the tail's watch."""
    removal = asyncio.create_task(manager.remove_agent(name))
    await held.overrun_watched()
    removed = await await_within_hang_guard(removal, step=f"removing {name}")
    assert removed is True
    assert name not in manager._agents
    assert held.worker.is_alive() and held.database.connection_retirement_pending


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
# The gap, closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_manager_keeps_the_storage_handle_not_the_agent(
    tmp_path, monkeypatch, refunds
):
    """On main no release primitive could reach the retirement fact: the
    manager dropped its agent reference before the refund was admitted, and
    nothing it held led to the database, so the refund ran while the worker
    was still in its native close (#4328 step 1). Now the manager holds the
    database through its retirement handle, never the agent; the refund is
    held while that database is retiring; and once the worker exits, the
    retirement itself finishes the refund and the handle goes."""
    async with booted_agent(
        tmp_path / "child", name="HandleChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "HandleChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "HandleChild", held)
            assert refunds.names == []
            assert manager._retirement_held_budgets == {"HandleChild"}
            assert path_from(manager, agent) is None
            to_database = path_from(manager, held.database)
            assert to_database is not None and "StorageRetirementHandle" in to_database
            assert manager.storage_retirement_pending()
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("HandleChild")
        assert "HandleChild" not in manager._child_budgets
        assert not manager._retirement_held_budgets
        assert not manager._storage_retirements
        assert path_from(manager, held.database) is None
        assert not manager.storage_retirement_pending()


@pytest.mark.asyncio
async def test_a_removal_whose_storage_retired_refunds_at_once_and_keeps_nothing(
    tmp_path, refunds
):
    """A removal whose storage close finished has nothing to wait for: the
    refund runs as before, and the manager keeps no handle to the agent's
    database."""
    async with booted_agent(
        tmp_path / "child", name="CleanChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "CleanChild", agent)
        database = agent._raw_storage.db
        assert await manager.remove_agent("CleanChild") is True
        assert refunds.names == ["CleanChild"]
        assert not database.connection_retirement_pending
        assert not manager._storage_retirements
        assert not manager._retirement_held_budgets
        assert path_from(manager, database) is None
        assert not manager.storage_retirement_pending()


# ---------------------------------------------------------------------------
# Acceptance cases
# ---------------------------------------------------------------------------


async def _remove_handing_off_to_quarantine(manager, name, held, monkeypatch):
    """Remove ``name`` with its per-agent bound spent before its storage
    close ends: the removal hands the shutdown, and the budget refund, to
    quarantined cleanup before their outcome is known."""
    monkeypatch.setattr(agent_manager_module, "SHUTDOWN_TIMEOUT", 0.2)
    removed = await await_within_hang_guard(
        manager.remove_agent(name), step=f"removing {name}"
    )
    assert removed is True
    tasks = {record.task for record in manager._quarantined_shutdown_reapers.values()}
    assert tasks, "the shutdown was not handed to quarantined cleanup"
    await wait_for_thread_event(held.entered, step="the held native close")
    await await_within_hang_guard(
        asyncio.wait(tasks), step="the quarantined shutdown and refund"
    )
    assert held.worker.is_alive() and held.database.connection_retirement_pending


@pytest.mark.asyncio
async def test_case_1_a_quarantined_removal_does_not_refund_while_storage_retires(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 1: a removal handed off to quarantine before its outcome
    is known does not refund the delegated budget while the storage retires.
    The quarantine record is held when its cleanup completes, keeping the
    name reserved; the worker's exit releases it and performs the one
    refund."""
    async with booted_agent(
        tmp_path / "child", name="QuarantineChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "QuarantineChild", agent)
        held = _HeldClose(agent, monkeypatch, watched=False)
        try:
            await _remove_handing_off_to_quarantine(
                manager, "QuarantineChild", held, monkeypatch
            )
            assert refunds.names == []
            assert "QuarantineChild" in manager._child_budgets
            assert not manager._quarantined_shutdown_reapers
            assert manager._retirement_held_quarantine
            assert {
                record.agent_name
                for record in manager._retirement_held_quarantine.values()
            } == {"QuarantineChild"}
            listed = manager.quarantined_shutdowns()
            assert set(listed) == set(manager._retirement_held_quarantine)
            assert all(
                entry["held_until_storage_retires"] and entry["failure"] is None
                for entry in listed.values()
            )
            assert manager._quarantined_cleanup_name_is_reserved("quarantinechild")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("QuarantineChild")
        assert refunds.names == ["QuarantineChild"]
        await await_within_hang_guard(
            _until(lambda: not manager._retirement_held_quarantine),
            step="the held quarantine records' release",
        )
        assert not manager._quarantined_cleanup_name_is_reserved("quarantinechild")


async def _until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.01)


async def _no_refund_starts_on_its_own(manager, refunds) -> None:
    """After a fleet teardown nothing finishes a held release by itself: the
    worker's exit wakes no sweep (#4328)."""
    for _turn in range(20):
        await asyncio.sleep(0)
    assert refunds.names == []
    assert not manager._inflight_removal_budget_releases
    assert manager._storage_retirement_sweep is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later", ["removal", "terminal-drain", "release-started-by-another-owner"]
)
async def test_case_2_a_later_owner_does_not_refund_a_held_budget(
    tmp_path, monkeypatch, refunds, later
):
    """Acceptance case 2: while the worker still runs, a later removal of the
    same agent, a fleet shutdown's terminal drain, and a release started for
    it by any other owner all leave its refund held. The removal is refused
    with the existing ValueError; nothing is refunded and nothing fails. The
    worker's exit then finishes the refund, except after a fleet teardown,
    when only the next finish does (the cascade through ``terminate_child``
    is its own test below)."""
    async with booted_agent(
        tmp_path / "child", name="LaterChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "LaterChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "LaterChild", held)
            if later == "removal":
                with pytest.raises(ValueError, match="still retiring"):
                    await manager.remove_agent("LaterChild")
            elif later == "terminal-drain":
                await await_within_hang_guard(
                    manager.shutdown_all(), step="the fleet shutdown"
                )
            else:
                async with manager._lock:
                    record = manager._start_child_budget_release("LaterChild")
                await await_within_hang_guard(
                    asyncio.wait({record.task}), step="the release"
                )
            assert held.worker.is_alive()
            assert refunds.names == []
            assert "LaterChild" in manager._child_budgets
            assert manager._retirement_held_budgets == {"LaterChild"}
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        if later == "terminal-drain":
            await _no_refund_starts_on_its_own(manager, refunds)
            assert await manager.finish_storage_retirement_holds() is False
        await refunds.until("LaterChild")
        assert refunds.names == ["LaterChild"]


async def _parent_refunds_only_after_its_child(manager, refunds, child_refund):
    """Let the child's gated refund go once it has started and the parent's
    has had every chance to start too: the parent's is made only after the
    child's has finished (leaf-first, #2113)."""
    await await_within_hang_guard(
        _until(
            lambda: "FleetChild" in manager._inflight_removal_budget_releases_by_child
        ),
        step="the child's refund starting",
    )
    for _turn in range(20):
        await asyncio.sleep(0)
    assert refunds.names == [], "the parent refunded before its child"
    assert "FleetParent" not in manager._inflight_removal_budget_releases_by_child
    assert "FleetParent" in manager._child_budgets
    child_refund.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_exits", ["after-the-fleet-teardown", "while-the-drain-is-sealed"]
)
async def test_case_3_a_fleet_shutdown_stops_the_parent_and_reports_it_incomplete(
    tmp_path, monkeypatch, refunds, caplog, worker_exits
):
    """Acceptance case 3: in a fleet shutdown, a budgeted parent of a child
    whose storage is still retiring is shut down all the same. The child's
    refund is held, and the parent's with it, leaf-first; the shutdown
    returns, reporting itself incomplete, without waiting for the worker.

    A worker that exits after the teardown wakes nothing: the next finish
    makes the child's refund, then the parent's. One that exits while the
    terminal drain has sealed admission lets the teardown itself make both,
    in that order, joining each before it returns."""
    caplog.set_level(logging.WARNING)
    async with booted_agent(
        tmp_path / "parent", name="FleetParent",
        provenance="test:storage_retirement_holds", features=set(),
    ) as parent, booted_agent(
        tmp_path / "child", name="FleetChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as child:
        manager = AgentManager(base_data_dir=tmp_path)
        parent_wallet = _host(manager, "FleetParent", parent)
        _host(manager, "FleetChild", child, parent_wallet=parent_wallet)
        manager._parent_children[parent.did] = ["FleetChild"]
        held = _HeldClose(child, monkeypatch)
        # The child's refund is still running when the parent's could start.
        child_refund = refunds.gates["FleetChild"] = asyncio.Event()
        if worker_exits == "while-the-drain-is-sealed":
            set_seal = manager._set_quarantined_shutdown_handoffs_sealed

            async def seal_and_let_the_worker_exit(sealed, **kwargs):
                outcome = await set_seal(sealed, **kwargs)
                if sealed:
                    held.release.set()
                    await _join_the_released_worker(held.worker)
                    # The worker's exit wakes no sweep during the teardown.
                    await _no_refund_starts_on_its_own(manager, refunds)
                return outcome

            monkeypatch.setattr(
                manager, "_set_quarantined_shutdown_handoffs_sealed",
                seal_and_let_the_worker_exit,
            )
        try:
            teardown = asyncio.create_task(manager.shutdown_all())
            await held.overrun_watched()
            if worker_exits == "while-the-drain-is-sealed":
                await _parent_refunds_only_after_its_child(
                    manager, refunds, child_refund
                )
                await await_within_hang_guard(teardown, step="the fleet teardown")
                assert not manager._agents, "the budgeted parent was not stopped"
                assert refunds.names == ["FleetChild", "FleetParent"]
                assert not manager._child_budgets
                assert not manager.storage_retirement_pending()
                return
            await await_within_hang_guard(teardown, step="the fleet teardown")
            assert not manager._agents, "the budgeted parent was not stopped"
            assert "Fleet shutdown incomplete" in caplog.text
            assert held.worker.is_alive()
            assert refunds.names == []
            assert manager._retirement_held_budgets == {
                "FleetParent", "FleetChild",
            }
            assert manager.storage_retirement_holds()[
                "delegated_budget_refunds"
            ] == ["FleetChild", "FleetParent"]
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await _no_refund_starts_on_its_own(manager, refunds)
        finish = asyncio.create_task(manager.finish_storage_retirement_holds())
        await _parent_refunds_only_after_its_child(manager, refunds, child_refund)
        assert await await_within_hang_guard(finish, step="the finish") is False
        assert refunds.names == ["FleetChild", "FleetParent"]
        assert not manager._child_budgets


@pytest.mark.asyncio
async def test_case_4_a_retried_delete_is_a_controlled_409(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 4: DELETE of an agent whose removal was handed to
    quarantine while its storage close was held succeeds; retrying it while
    the storage still retires is a controlled 409, not a 500."""
    async with booted_agent(
        tmp_path / "child", name="DeletedChild",
        provenance="test:storage_retirement_holds", features=set(),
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
            await wait_for_thread_event(held.entered, step="the held native close")
            with pytest.raises(HTTPException) as retried:
                await delete_agent.__wrapped__(request, "DeletedChild")
            assert retried.value.status_code == 409
            assert "still retiring" in str(retried.value.detail)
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
    When the agent's storage close was retained and its worker is still in
    the native close, it raises nothing (no traceback) and reports that the
    storage is not yet released; once the worker has exited it reports
    nothing."""
    closed_contexts = []

    async def close_context(context):
        closed_contexts.append(context)

    monkeypatch.setattr(enforcement, "close_bound_host_context", close_context)
    reported: list[str] = []
    async with booted_agent(
        tmp_path, name="ShellAgent",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            held.step_may_finish.set()
            await await_within_hang_guard(
                asyncio.wait({held.retained}), step="the retained storage close",
            )
            context = object()
            await enforcement.complete_bound_agent_shutdown(
                agent, context, prior_errors=[held.first.exception()],
                report=reported.append,
            )
            assert held.worker.is_alive()
            assert reported == [enforcement.STORAGE_NOT_YET_RELEASED]
            assert closed_contexts == [context]
        await _join_the_released_worker(held.worker)
        await enforcement.complete_bound_agent_shutdown(
            agent, context, report=reported.append,
        )
        assert reported == [enforcement.STORAGE_NOT_YET_RELEASED]


@asynccontextmanager
async def _fleet_teardown_leaving_storage_retiring(tmp_path, monkeypatch, name):
    """A fleet lifespan whose one agent's storage close was retained, still
    held, before the lifespan's teardown runs."""
    async with booted_agent(
        tmp_path, name=name, provenance="test:storage_retirement_holds",
        features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            held.step_may_finish.set()
            await await_within_hang_guard(
                asyncio.wait({held.retained}), step="the retained storage close",
            )
            async with _serving_host(agent, name, topology="fleet") as (
                manager, driver,
            ):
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
    refused and the databases cannot be reopened under the live worker. The
    hold survives into the next lifespan's start, which runs the manager's
    sweep: once the worker has exited it finishes the held refund, lets the
    manager go, and admits the new lifespan."""
    async with _fleet_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "LifespanAgent"
    ) as fleet:
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.held.worker.is_alive()
        assert fleet.app.state.agent_manager is fleet.manager
        assert refunds.names == []
        await server._release_retired_agent_storage(fleet.app)
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(fleet.app)
        # The refund is still running when the next lifespan's start asks:
        # it joins it before letting the manager go.
        refund_gate = refunds.gates["LifespanAgent"] = asyncio.Event()
        fleet.held.release.set()
        await _join_the_released_worker(fleet.held.worker)
        next_start = asyncio.create_task(
            server._release_retired_agent_storage(fleet.app)
        )
        await await_within_hang_guard(
            _until(
                lambda: "LifespanAgent"
                in fleet.manager._inflight_removal_budget_releases_by_child
            ),
            step="the held refund starting",
        )
        for _turn in range(20):
            await asyncio.sleep(0)
        assert not next_start.done()
        assert fleet.app.state.agent_manager is fleet.manager
        refund_gate.set()
        await await_within_hang_guard(next_start, step="the next lifespan's start")
        assert refunds.names == ["LifespanAgent"]
        assert fleet.app.state.agent_manager is None
        server._require_retired_server_resources(fleet.app)


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_case_7_a_primary_close_overrun_does_not_fail_the_fleet_teardown(
    tmp_path, monkeypatch, refunds, caplog
):
    """Acceptance case 7: a fleet lifespan teardown whose agent's primary
    storage close overran, with the worker still in its native close, does
    not fail outright: the agent's shutdown completes DEGRADED and the
    teardown returns."""
    caplog.set_level(logging.INFO)
    async with _fleet_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "OverrunAgent"
    ) as fleet:
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.app.state._lifespan_teardown_error is None
        assert "Application shutdown complete." in caplog.text
        assert "durable cleanup was DEGRADED" in caplog.text


# ---------------------------------------------------------------------------
# Reopening the agent's databases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_name_is_not_admitted_again_while_its_storage_retires(
    tmp_path, monkeypatch, refunds
):
    """Admitting the removed agent's name again (load, create or spawn) opens
    its databases again: it is refused while its storage is retiring, and
    admitted once the worker has exited."""
    async with booted_agent(
        tmp_path / "child", name="ReopenChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "ReopenChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "ReopenChild", held)
            await refunds.until()
            # The refund is held too; that hold reserves the name on its own.
            manager._child_budgets.pop("ReopenChild")
            manager._retirement_held_budgets.clear()
            with pytest.raises(RuntimeError, match="storage is still retiring"):
                await manager._admit_agent_operation("ReopenChild", kind="load")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        admission, owned = await manager._admit_agent_operation(
            "ReopenChild", kind="load"
        )
        assert owned
        await manager._release_agent_operation(admission)


# ---------------------------------------------------------------------------
# Review findings: every door that drops an agent, failed cleanup, deferred
# refunds and the standalone server
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_a_standalone_lifespan_is_refused_until_its_agents_storage_retires(
    tmp_path, monkeypatch
):
    """The standalone server's teardown drops its agent once the agent's
    shutdown completes, even DEGRADED with the worker still in its native
    close. It keeps that agent's storage handle, never the agent, and a new
    lifespan, which would open the same databases, is refused until the
    handle reads retired."""
    async with booted_agent(
        tmp_path, name="StandaloneAgent",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            held.step_may_finish.set()
            await await_within_hang_guard(
                asyncio.wait({held.retained}), step="the retained storage close",
            )
            async with _serving_host(agent, "StandaloneAgent", topology="single") as (
                _manager, driver,
            ):
                app = driver.config.app
                await asyncio.wait_for(driver.shutdown(), _BUDGET_SECONDS)
                assert not driver.should_exit, "the lifespan teardown failed"
                assert held.worker.is_alive()
                assert app.state.agent is None
                [handle] = app.state.agent_storage_retiring
                assert isinstance(handle, StorageRetirementHandle)
                assert path_from(handle, agent) is None
                await server._release_retired_agent_storage(app)
                with pytest.raises(RuntimeError, match="must retire before restart"):
                    server._require_retired_server_resources(app)
                held.release.set()
                await _join_the_released_worker(held.worker)
                await server._release_retired_agent_storage(app)
                assert app.state.agent_storage_retiring == []
                server._require_retired_server_resources(app)


_DRAIN_FAILED = "quarantined shutdown reapers or ordinary budget releases failed"


def _failing_storage_closer(manager, name, agent_id, failure):
    """Retain, for ``name``, a quarantined shutdown that has already failed."""
    task = asyncio.get_running_loop().create_future()
    task.set_exception(failure)
    return manager._retain_quarantined_cleanup(
        name=name, agent_id=agent_id, task=task, closes_storage=True,
    )


@pytest.mark.asyncio
async def test_a_failed_quarantined_cleanup_is_not_held_and_the_drain_reports_it(
    tmp_path, monkeypatch, refunds
):
    """A quarantined cleanup that failed while the agent's storage is still
    retiring is not held: it is unsafe evidence at once, listed by
    ``quarantined_shutdowns()``, keeping the name reserved until an operator
    acknowledges it, and the terminal drain reports it. The refund is held
    until the worker exits, and only that."""
    async with booted_agent(
        tmp_path / "child", name="FailedChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "FailedChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "FailedChild", held)
            reaper_id = _failing_storage_closer(
                manager, "FailedChild", agent.did, RuntimeError("cleanup broke"),
            )
            assert not manager._retirement_held_quarantine
            assert reaper_id in manager._unsafe_quarantined_shutdown_failures
            assert manager.quarantined_shutdowns()[reaper_id]["failure"] == (
                "RuntimeError: cleanup broke"
            )
            assert manager._quarantined_cleanup_name_is_reserved("failedchild")
            with pytest.raises(ExceptionGroup, match=_DRAIN_FAILED) as drained:
                await manager.drain_quarantined_shutdowns()
            assert reaper_id in repr(drained.value)
            assert refunds.names == []
            assert manager._retirement_held_budgets == {"FailedChild"}
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("FailedChild")
        assert manager.acknowledge_unsafe_quarantined_shutdown_failure(reaper_id)
        assert not manager._quarantined_cleanup_name_is_reserved("failedchild")


@pytest.mark.asyncio
async def test_storage_a_failed_shutdown_left_open_holds_nothing_forever(
    tmp_path, monkeypatch, refunds
):
    """A quarantined shutdown that fails before it closes the agent's storage
    leaves the connection open, not retiring: nothing will retire it. The
    refund held while that shutdown ran is then made, the handle is dropped,
    and the failure is unsafe evidence the drain reports, so nothing waits
    for a retirement that will never come."""
    async with booted_agent(
        tmp_path / "child", name="OpenChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "OpenChild", agent)
        database = agent._raw_storage.db
        handle = agent.storage_retirement_handle()
        assert handle.open and not handle.pending
        closer = asyncio.get_running_loop().create_future()
        manager._retain_quarantined_cleanup(
            name="OpenChild", agent_id=agent.did, task=closer,
            closes_storage=True,
        )
        manager._agents.pop("OpenChild")
        manager._retain_storage_retirement("OpenChild", agent)
        async with manager._lock:
            record = manager._start_child_budget_release("OpenChild")
        await await_within_hang_guard(asyncio.wait({record.task}), step="the release")
        assert refunds.names == []
        assert manager._retirement_held_budgets == {"OpenChild"}
        closer.set_exception(RuntimeError("shutdown broke before its close"))
        await refunds.until("OpenChild")
        assert not manager._storage_retirements
        assert not manager.storage_retirement_pending()
        assert database.backend.is_connected
        with pytest.raises(ExceptionGroup, match=_DRAIN_FAILED) as drained:
            await manager.drain_quarantined_shutdowns()
        assert "OpenChild" in repr(drained.value)


@pytest.mark.asyncio
async def test_an_unpublished_agent_dropped_after_shutdown_keeps_its_handle(
    tmp_path, monkeypatch, refunds
):
    """An initialized agent never published (a spawn rollback, a failed
    load) is shut down and dropped outside ``remove_agent``. The manager
    keeps its storage handle there too, so the rollback's refund is held and
    its name is not admitted again while the worker runs."""
    async with booted_agent(
        tmp_path / "child", name="RolledBack",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        manager._child_budgets["RolledBack"] = (
            _delegated(agent.did), SimpleNamespace(),
        )
        held = _HeldClose(agent, monkeypatch)
        try:
            discard = asyncio.create_task(
                manager._discard_unpublished_initialized_agent("RolledBack", agent)
            )
            await held.overrun_watched()
            await await_within_hang_guard(discard, step="the unpublished cleanup")
            assert held.worker.is_alive() and held.database.connection_retirement_pending
            assert path_from(manager, agent) is None
            await await_within_hang_guard(
                manager._release_child_budget_cancellation_safe("RolledBack"),
                step="the rollback's refund",
            )
            assert refunds.names == []
            assert manager._retirement_held_budgets == {"RolledBack"}
            assert manager.storage_retirement_holds()["retiring_storage"] == [
                "rolledback"
            ]
            # The held refund reserves the name on its own; without it, the
            # retiring storage still does.
            budget = manager._child_budgets.pop("RolledBack")
            manager._retirement_held_budgets.clear()
            with pytest.raises(RuntimeError, match="storage is still retiring"):
                await manager._admit_agent_operation("RolledBack", kind="load")
            manager._child_budgets["RolledBack"] = budget
            manager._retirement_held_budgets.add("RolledBack")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("RolledBack")


@pytest.mark.asyncio
async def test_case_2_terminating_the_parent_cascades_past_a_stopped_child(
    tmp_path, monkeypatch, refunds
):
    """Acceptance case 2, through the real cascade: a child an earlier removal
    stopped, whose storage is still retiring, is not removed again when its
    parent is terminated. ``terminate_child`` of the parent succeeds; the
    child's refund stays held, and the parent's waits for it."""
    root_did = "did:pkh:storage-retirement-root"
    async with booted_agent(
        tmp_path / "parent", name="CascadeParent",
        provenance="test:storage_retirement_holds", features=set(),
    ) as parent, booted_agent(
        tmp_path / "child", name="CascadeChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as child:
        manager = AgentManager(base_data_dir=tmp_path)
        parent_wallet = _host(manager, "CascadeParent", parent)
        _host(manager, "CascadeChild", child, parent_wallet=parent_wallet)
        manager._parent_children[root_did] = ["CascadeParent"]
        manager._parent_children[parent.did] = ["CascadeChild"]
        manager._child_mandates["CascadeParent"] = SpawnMandate(
            parent_did=root_did, purpose="storage retirement cascade"
        )
        manager._child_mandates["CascadeChild"] = SpawnMandate(
            parent_did=parent.did, purpose="storage retirement cascade"
        )
        relations = {
            parent.did: (root_did, "CascadeParent"),
            child.did: (parent.did, "CascadeChild"),
        }

        async def authoritative_relations():
            return dict(relations)

        monkeypatch.setattr(
            manager, "get_authoritative_spawn_relations", authoritative_relations
        )
        held = _HeldClose(child, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "CascadeChild", held)
            terminated = await await_within_hang_guard(
                manager.terminate_child(root_did, "CascadeParent"),
                step="terminating the parent",
            )
            assert terminated is True
            assert not manager._agents
            assert refunds.names == []
            assert manager._retirement_held_budgets == {
                "CascadeChild", "CascadeParent",
            }
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("CascadeChild", "CascadeParent")


@pytest.mark.asyncio
async def test_a_held_refund_reaches_a_stopped_parents_real_wallet(
    tmp_path, monkeypatch
):
    """Nothing stubbed between the manager and the wallets: in a fleet
    teardown the budgeted parent is stopped while its child's storage
    retires. Once the worker has exited, the next finish refunds the child's
    unspent budget into the stopped parent's delegated wallet, then the
    parent's, the child's refund included, into the root wallet."""
    from tests.unit.test_spawn_budget_enforcement import FakeWallet
    from kestrel_sovereign.spawn.delegated_wallet import create_delegated_wallet

    async with booted_agent(
        tmp_path / "parent", name="WalletParent",
        provenance="test:storage_retirement_holds", features=set(),
    ) as parent, booted_agent(
        tmp_path / "child", name="WalletChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as child:
        root = FakeWallet(initial_balance=Decimal("100"))
        parent_wallet = await create_delegated_wallet(
            root, "did:pkh:wallet-root", parent.did, Decimal("10"),
        )
        child_wallet = await create_delegated_wallet(
            parent_wallet, parent.did, child.did, Decimal("4"),
        )
        assert root.get_balance() == Decimal("90")
        manager = AgentManager(base_data_dir=tmp_path)
        for name, agent in (("WalletParent", parent), ("WalletChild", child)):
            manager._agents[name] = agent
            manager._agent_names[agent.did] = name
        manager._child_budgets["WalletParent"] = (parent_wallet, root)
        manager._child_budgets["WalletChild"] = (child_wallet, parent_wallet)
        manager._parent_children[parent.did] = ["WalletChild"]
        held = _HeldClose(child, monkeypatch)
        try:
            teardown = asyncio.create_task(manager.shutdown_all())
            await held.overrun_watched()
            await await_within_hang_guard(teardown, step="the fleet teardown")
            assert not manager._agents
            assert root.get_balance() == Decimal("90")
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        assert await await_within_hang_guard(
            manager.finish_storage_retirement_holds(), step="the finish",
        ) is False
        assert not manager._child_budgets
        assert root.get_balance() == Decimal("100")


@pytest.mark.asyncio
@pytest.mark.usefixtures("host_budget")
async def test_a_held_refund_that_fails_refuses_the_next_lifespan_with_its_cause(
    tmp_path, monkeypatch, refunds
):
    """A refund held through a fleet teardown runs at the next lifespan's
    start. When it fails, its outcome is not dropped with the manager: the
    manager is kept, the new lifespan is refused, and the failure is the
    refusal's cause."""
    async with _fleet_teardown_leaving_storage_retiring(
        tmp_path, monkeypatch, "FailingRefund"
    ) as fleet:
        await asyncio.wait_for(fleet.driver.shutdown(), _BUDGET_SECONDS)
        assert not fleet.driver.should_exit, "the lifespan teardown failed"
        assert fleet.app.state.agent_managers_retiring_storage == [fleet.manager]
        refunds.failures["FailingRefund"] = RuntimeError("wallet refused the refund")
        fleet.held.release.set()
        await _join_the_released_worker(fleet.held.worker)
        await _no_refund_starts_on_its_own(fleet.manager, refunds)
        with pytest.raises(
            RuntimeError, match="must retire before restart"
        ) as refused:
            await server._release_retired_agent_storage(fleet.app)
        cause = refused.value.__cause__
        assert isinstance(cause, ExceptionGroup)
        assert "ordinary budget releases failed" in str(cause)
        [release_id] = fleet.manager.unsafe_removal_budget_release_failures()
        assert release_id in repr(cause)
        assert fleet.manager.unsafe_removal_budget_release_failures()[release_id][
            "failure"
        ] == "RuntimeError: wallet refused the refund"
        assert fleet.app.state.agent_managers_retiring_storage == [fleet.manager]
        assert fleet.app.state.agent_manager is fleet.manager
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(fleet.app)
        assert refunds.names == []


@pytest.mark.asyncio
async def test_storage_a_failed_shutdown_left_open_is_not_reported_as_retiring(
    monkeypatch,
):
    """``kestrel shell`` and ``python -m kestrel_sovereign.main`` report
    "not yet released" only when the database itself says a connection is
    still retiring, never for storage a failed shutdown left open or a
    database that cannot say."""

    async def close_context(_context):
        return None

    monkeypatch.setattr(enforcement, "close_bound_host_context", close_context)
    for database in (
        SimpleNamespace(
            connection_retirement_pending=False,
            backend=SimpleNamespace(
                connection_retirement_pending=False, is_connected=True,
            ),
        ),
        SimpleNamespace(connection_retirement_pending=None),
    ):
        reported: list[str] = []
        agent = SimpleNamespace(_raw_storage=SimpleNamespace(db=database))
        await enforcement.complete_bound_agent_shutdown(
            agent, object(), report=reported.append,
        )
        assert reported == []
    reported = []
    agent = SimpleNamespace(
        _raw_storage=SimpleNamespace(
            db=SimpleNamespace(connection_retirement_pending=True)
        )
    )
    await enforcement.complete_bound_agent_shutdown(
        agent, object(), report=reported.append,
    )
    assert reported == [enforcement.STORAGE_NOT_YET_RELEASED]


@pytest.mark.asyncio
async def test_a_failed_startup_keeps_a_manager_holding_releases(
    tmp_path, monkeypatch, refunds
):
    """A multi-agent startup that fails rolls its manager back and drops it
    once it publishes no agent. A manager that still holds releases for an
    agent whose storage is retiring is kept for the outer teardown instead,
    which then keeps it until they are finished."""
    async with booted_agent(
        tmp_path / "child", name="StartupChild",
        provenance="test:storage_retirement_holds", features=set(),
    ) as agent:
        manager = AgentManager(base_data_dir=tmp_path)
        _host(manager, "StartupChild", agent)
        held = _HeldClose(agent, monkeypatch)
        try:
            await _remove_leaving_storage_retiring(manager, "StartupChild", held)
            assert not manager.list_agents()
            assert server._startup_rollback_retired(manager) is False
        finally:
            held.release.set()
        await _join_the_released_worker(held.worker)
        await refunds.until("StartupChild")
        assert server._startup_rollback_retired(manager) is True

