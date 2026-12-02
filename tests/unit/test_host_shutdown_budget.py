"""Host shutdown under its one budget, with a real booted agent (#4028).

Every ``kestrel restart`` ended in SIGKILL: each agent's shutdown started a
remote snapshot upload of a gigabyte-sized database, the per-agent bound
quarantined the agent, and the fleet's terminal drain then joined that
upload without a bound. Shutdown now records the snapshot as owed, and the
drain cancels any upload still running at the host shutdown budget, naming
it, so the lifespan returns before SIGKILL.

These tests run the real lifespan teardown (``server._lifespan_teardown_owner``)
under uvicorn's own lifespan driver, over a real ``AgentManager`` (or the
standalone server's single agent) and a real booted agent whose sync service
has a remote target the test controls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from uvicorn.config import Config
from uvicorn.lifespan.on import LifespanOn

import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign import server
from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    _explicit_control_chain,
)
from kestrel_sovereign.kestrel_agent import (
    KestrelAgent,
    agent_shutdown_completion_owners,
    await_agent_shutdown_completion,
)
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent import process_manager
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.storage.sync.service import SyncService
from kestrel_sovereign.storage.sync.targets import SyncResult, SyncTarget, TrustTier
from tests.shared.booted_agent import booted_agent
from tests.utils.aiosqlite_workers import aiosqlite_worker
from tests.utils.virtual_clock import (
    HANG_GUARD_SECONDS,
    await_within_hang_guard,
    pinned_loop_clock,
    wait_for_thread_event,
)

#: The host budget these tests configure: short enough that a hang shows as
#: a timeout well inside pytest's own, long enough to hold the per-agent
#: bound (agent_manager.SHUTDOWN_TIMEOUT) and the reserve.
_BUDGET_SECONDS = 20.0


class _RemoteTarget(SyncTarget):
    """A remote backup destination; a blocking one never finishes alone."""

    kind = "gcs"

    def __init__(self, name: str, *, blocks: bool):
        self._name = name
        self._blocks = blocks
        self.calls = 0
        self.uploads = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    @property
    def name(self) -> str:
        return self._name

    @property
    def trust_tier(self) -> TrustTier:
        return TrustTier.EXPEDIENT

    async def sync_snapshot(self, db_path: Path) -> SyncResult:
        self.calls += 1
        self.entered.set()
        if self._blocks:
            await self.release.wait()
        self.uploads += 1
        return SyncResult(
            success=True,
            target_name=self.name,
            bytes_synced=Path(db_path).stat().st_size,
            frames_synced=0,
            timestamp=datetime.now(timezone.utc),
        )

    async def sync_wal(self, wal_path: Path, position: int) -> SyncResult:
        raise AssertionError("the sync service never streams the WAL")

    async def get_latest_position(self):
        return None


@pytest.fixture
def host_budget(monkeypatch):
    """Configure the one host budget; the lifespan reads it at teardown."""
    monkeypatch.setattr(process_manager, "HOST_SHUTDOWN_BUDGET_SECONDS", _BUDGET_SECONDS)
    monkeypatch.setattr(
        process_manager,
        "HOST_SHUTDOWN_REMOTE_WORK_SECONDS",
        _BUDGET_SECONDS - process_manager.HOST_SHUTDOWN_RESERVE_SECONDS,
    )
    return _BUDGET_SECONDS


async def _install_sync(agent, target: SyncTarget) -> SyncService:
    """Give the booted agent a sync service with ``target``.

    A test instance's remote tiers are denied by policy, so the service the
    production boot builds can never carry an upload target here.
    """
    service = SyncService(db_path=agent.storage_path)
    service.add_target(target)
    await service.start()
    agent._sync_service = service
    agent._resource_custody().acquire("sync_service")
    return service


@asynccontextmanager
async def _serving_host(agent, name: str, *, topology: str = "fleet"):
    """A started host lifespan serving ``agent``: as a one-agent fleet, or as
    the standalone server's single agent."""
    app = FastAPI()
    manager = None
    if topology == "fleet":
        manager = AgentManager()
        manager._agents[name] = agent
        manager._agent_names[agent.did] = name
        app.state.agent_manager = manager
    else:
        app.state.agent = agent

    @asynccontextmanager
    async def lifespan(app):
        async with server._lifespan_teardown_owner(app):
            yield

    app.router.lifespan_context = lifespan
    driver = LifespanOn(Config(app=app, lifespan="on", log_config=None))
    await driver.startup()
    assert not driver.should_exit, "the test host did not start"
    yield manager, driver


def _owed_in_state_file(agent):
    state = json.loads(Path(f"{agent.storage_path}.sync").read_text())
    return state["remote_snapshot_owed_since"]


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", ["fleet", "single"])
async def test_an_upload_blocked_at_its_target_does_not_hold_up_host_shutdown(
    tmp_path, host_budget, caplog, topology
):
    """A scheduled backup still uploading when the host stops is cancelled at
    the budget, by name, and the lifespan returns normally."""
    caplog.set_level(logging.INFO)
    target = _RemoteTarget("gs://budget-test/kestrel/blocked", blocks=True)
    async with booted_agent(
        tmp_path, name="BudgetBlocked", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        service = await _install_sync(agent, target)
        backup = asyncio.create_task(service.snapshot_if_changed())
        lifespan = None
        try:
            async with _serving_host(
                agent, "BudgetBlocked", topology=topology
            ) as (manager, driver):
                await asyncio.wait_for(target.entered.wait(), 5)
                lifespan = asyncio.create_task(driver.shutdown())
                done, _ = await asyncio.wait({lifespan}, timeout=host_budget)
                assert lifespan in done, (
                    "host shutdown did not return within its budget; the drain "
                    "is still joining the blocked upload"
                )
                assert not driver.should_exit, "the lifespan shutdown failed"
            results = await asyncio.wait_for(backup, 5)
        finally:
            target.release.set()
            for task in (backup, lifespan):
                if task is not None:
                    await asyncio.wait({task}, timeout=30)

        if topology == "fleet":
            assert "All agents shut down" in caplog.text
            assert manager.get_agent("BudgetBlocked") is None
        assert "Application shutdown complete." in caplog.text
        assert (
            "snapshot to gs://budget-test/kestrel/blocked cancelled at shutdown budget"
            in caplog.text
        )
        assert results[target.name].error == "cancelled at shutdown budget"
        assert target.calls == 1 and target.uploads == 0, (
            "shutdown started an upload of its own"
        )
        assert _owed_in_state_file(agent) is not None, "no remote snapshot is owed"


@pytest.mark.asyncio
async def test_the_owed_snapshot_goes_out_with_the_next_scheduled_backup(
    tmp_path, host_budget, caplog
):
    caplog.set_level(logging.INFO)
    before = _RemoteTarget("gs://budget-test/kestrel/owed", blocks=False)
    async with booted_agent(
        tmp_path, name="BudgetOwed", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        db_path = agent.storage_path
        await _install_sync(agent, before)
        scheduler = SchedulerFeature(SimpleNamespace(did=agent.did, features={}))
        scheduler.agent._sync_service = agent._sync_service
        assert json.loads(await scheduler._handle_backup_snapshot({}))["success"]
        assert before.uploads == 1
        # A write after the backup: the remote copy is now behind.
        await agent._raw_storage.db.execute(
            "CREATE TABLE IF NOT EXISTS budget_owed_probe (value TEXT)"
        )
        async with _serving_host(agent, "BudgetOwed") as (_manager, driver):
            await asyncio.wait_for(driver.shutdown(), host_budget)
        assert before.uploads == 1, "shutdown uploaded a snapshot"
        assert _owed_in_state_file(agent) is not None

    # The next process: a fresh sync service on the same database and state.
    after = _RemoteTarget("gs://budget-test/kestrel/owed", blocks=False)
    service = SyncService(db_path=db_path)
    service.add_target(after)
    await service.start()
    assert service.remote_snapshot_owed is not None
    scheduler = SchedulerFeature(SimpleNamespace(did="did:test:next", features={}))
    scheduler.agent._sync_service = service

    sent = json.loads(await scheduler._handle_backup_snapshot({}))

    assert sent["success"] and sent["targets"][after.name]["attempted"]
    assert after.uploads == 1
    assert service.remote_snapshot_owed is None
    assert json.loads(Path(f"{db_path}.sync").read_text())[
        "remote_snapshot_owed_since"
    ] is None, "the owed marker was not cleared on disk"
    assert "Owed remote snapshot" in caplog.text
    await service.stop()


@pytest.mark.asyncio
async def test_with_healthy_targets_shutdown_keeps_local_durability_within_the_agent_bound(
    tmp_path, host_budget, caplog
):
    caplog.set_level(logging.INFO)
    target = _RemoteTarget("gs://budget-test/kestrel/healthy", blocks=False)
    async with booted_agent(
        tmp_path, name="BudgetHealthy", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        await _install_sync(agent, target)
        backend = agent._raw_storage.db.backend
        async with _serving_host(agent, "BudgetHealthy") as (manager, driver):
            loop = asyncio.get_running_loop()
            started = loop.time()
            await asyncio.wait_for(driver.shutdown(), host_budget)
            elapsed = loop.time() - started

        assert elapsed < agent_manager_module.SHUTDOWN_TIMEOUT, elapsed
        assert "exceeded its shutdown bound" not in caplog.text
        assert not manager._quarantined_shutdown_reapers
        assert not manager._quarantined_shutdown_history, "an agent was quarantined"
        assert "All agents shut down" in caplog.text
        assert "Application shutdown complete." in caplog.text
        # Local durability: the database closed and its WAL checkpointed.
        assert backend._connection is None
        wal = Path(f"{agent.storage_path}-wal")
        assert not wal.exists() or wal.stat().st_size == 0
        assert target.calls == 0, "shutdown uploaded a snapshot"
        assert _owed_in_state_file(agent) is not None


@pytest.mark.asyncio
async def test_an_owed_record_that_cannot_be_written_fails_its_shutdown_step_by_name(
    tmp_path, host_budget, caplog
):
    """The shutdown does not report a snapshot as owed when its record never
    reached the state file: it names the failed step and calls the cleanup
    degraded."""
    caplog.set_level(logging.INFO)
    target = _RemoteTarget("gs://budget-test/kestrel/unwritable", blocks=False)
    async with booted_agent(
        tmp_path, name="BudgetUnwritable", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        await _install_sync(agent, target)
        state = Path(f"{agent.storage_path}.sync")
        state.mkdir()
        async with _serving_host(agent, "BudgetUnwritable") as (_manager, driver):
            await asyncio.wait_for(driver.shutdown(), host_budget)

    assert "Durable shutdown step 'sync-snapshot-owed' failed" in caplog.text
    assert f"sync state {state} was not written" in caplog.text
    assert "owed to gs://budget-test/kestrel/unwritable since" not in caplog.text, (
        "shutdown reported a snapshot as owed that was never recorded"
    )
    assert "durable cleanup was DEGRADED" in caplog.text
    assert "Kestrel Agent async shutdown complete." not in caplog.text
    assert "Application shutdown complete." in caplog.text
    assert target.calls == 0, "shutdown uploaded a snapshot"


@pytest.mark.asyncio
async def test_cleanup_an_earlier_teardown_left_running_is_held_to_the_budget(
    tmp_path, host_budget, caplog
):
    """The standalone server first joins cleanup an earlier teardown left
    running. That join waits only until the budget, as the later one does."""
    caplog.set_level(logging.INFO)
    target = _RemoteTarget("gs://budget-test/kestrel/earlier", blocks=True)
    async with booted_agent(
        tmp_path, name="BudgetEarlier", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        service = await _install_sync(agent, target)
        backup = asyncio.create_task(service.snapshot_if_changed())
        lifespan = None
        try:
            await asyncio.wait_for(target.entered.wait(), 5)
            # An earlier teardown whose own bound ran out: its durable tail
            # is retained, still waiting on the upload.
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(agent.shutdown(), 2)
            assert any(
                not owner.done() for owner in agent_shutdown_completion_owners(agent)
            ), "the earlier teardown left no cleanup running"

            async with _serving_host(
                agent, "BudgetEarlier", topology="single"
            ) as (_manager, driver):
                lifespan = asyncio.create_task(driver.shutdown())
                done, _ = await asyncio.wait({lifespan}, timeout=host_budget)
                assert lifespan in done, (
                    "host shutdown did not return within its budget; it is "
                    "joining the earlier teardown's cleanup without one"
                )
                assert not driver.should_exit, "the lifespan shutdown failed"
            results = await asyncio.wait_for(backup, 5)
        finally:
            target.release.set()
            for task in (backup, lifespan):
                if task is not None:
                    await asyncio.wait({task}, timeout=30)

        assert "Application shutdown complete." in caplog.text
        assert (
            "snapshot to gs://budget-test/kestrel/earlier cancelled at shutdown budget"
            in caplog.text
        )
        assert results[target.name].error == "cancelled at shutdown budget"
        assert target.uploads == 0
        assert _owed_in_state_file(agent) is not None


def _hold_native_close(connection):
    """Hold ``connection``'s native close on its worker until released.

    The hold sits inside the timed native close, where SQLite runs a WAL
    database's final checkpoint, so the time shows as the close's
    ``checkpoint`` phase, as a slow checkpoint's would.
    """
    entered, release = threading.Event(), threading.Event()

    class _HeldNativeClose(sqlite3.Connection):
        def close(self):
            entered.set()
            release.wait(HANG_GUARD_SECONDS)
            super().close()

    native = connection._connection
    native.__class__ = type(
        "HeldNativeConnection", (type(native), _HeldNativeClose), {}
    )
    return entered, release


async def _later_shutdowns_return_degraded(agent, name, host_budget, caplog):
    """Run a later shutdown, then a lifespan teardown, of ``agent``: each must
    return the durable cleanup's recorded DEGRADED result, raising nothing."""
    later = len(caplog.records)
    try:
        await agent.shutdown()
        async with _serving_host(agent, name, topology="single") as (
            _manager, driver,
        ):
            await asyncio.wait_for(driver.shutdown(), host_budget)
            assert not driver.should_exit, "the lifespan teardown failed"
    except (
        asyncio.CancelledError, sqlite_backend_module.SQLiteCloseOverrunError,
    ) as raised:
        pytest.fail(f"a later shutdown raised {raised!r}")
    reported = [
        record.getMessage()
        for record in caplog.records[later:]
        if record.getMessage().startswith("Kestrel Agent")
        and "shutdown" in record.getMessage()
    ]
    assert len(reported) == 2 and all(
        message.startswith(
            "Kestrel Agent async shutdown complete, but durable cleanup "
            "was DEGRADED"
        )
        for message in reported
    ), reported
    assert "Application shutdown complete." in caplog.text


@pytest.mark.asyncio
async def test_a_storage_close_past_the_callers_deadline_leaves_later_shutdowns_degraded(
    tmp_path, host_budget, caplog, monkeypatch
):
    """A caller whose deadline falls while storage close is still running is
    the only one cancelled (#4000). The close's overrun is recorded as
    degraded cleanup, and a later shutdown and the lifespan teardown return
    that result: none of them raises the first caller's cancellation."""
    caplog.set_level(logging.INFO)
    async with booted_agent(
        tmp_path, name="BudgetOverrun", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        loop = asyncio.get_running_loop()
        connection = agent._raw_storage.db.backend._connection
        worker = aiosqlite_worker(connection)
        entered, release = _hold_native_close(connection)
        finish_close = sqlite_backend_module._finish_aiosqlite_connection_close
        armed = loop.create_future()

        async def finish_on_a_held_clock(conn, **kwargs):
            if conn is not connection:
                return await finish_close(conn, **kwargs)
            # The loop clock stands still from before this close arms its
            # deadline wait, so that deadline passes only where the test
            # moves the clock, however loaded the runner is.
            with pinned_loop_clock() as clock:
                armed.set_result((clock, kwargs["deadline"]))
                return await finish_close(conn, **kwargs)

        monkeypatch.setattr(
            sqlite_backend_module,
            "_finish_aiosqlite_connection_close",
            finish_on_a_held_clock,
        )
        caller_deadlines = []

        async def first_teardown():
            async with asyncio.timeout(None) as deadline:
                caller_deadlines.append(deadline)
                await agent.shutdown()

        first = asyncio.create_task(first_teardown())
        try:
            clock, close_deadline = await await_within_hang_guard(
                armed, step="the primary storage close arming its deadline"
            )
            await wait_for_thread_event(
                entered, step="the primary native close holding on its worker"
            )
            # The first caller's deadline falls while the native close is
            # held; the close's own deadline passes 50 ms before its timer
            # can run, as when the loop was busy at that moment.
            caller_deadlines[0].reschedule(loop.time())
            clock.advance(close_deadline - loop.time() + 0.05)
            with pytest.raises(TimeoutError):
                await await_within_hang_guard(
                    first, step="the first caller's shutdown"
                )
        finally:
            release.set()
        await await_within_hang_guard(
            asyncio.to_thread(worker.join, HANG_GUARD_SECONDS),
            step="joining the primary connection's worker",
        )
        assert not worker.is_alive()

        # A later shutdown, and the lifespan teardown's, each return the
        # recorded degraded result; neither raises the first caller's
        # cancellation.
        await _later_shutdowns_return_degraded(
            agent, "BudgetOverrun", host_budget, caplog
        )

    # The overrun the first caller's shutdown recorded: the time went to the
    # held native close, and its deadline was seen after it had passed.
    [overrun] = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("SQLite connection close did not complete")
        and "database=kestrel_prime.db" in record.getMessage()
    ]
    past_deadline = re.search(r"\bpast_deadline=([0-9.]+)s\b", overrun)
    assert past_deadline is not None and float(past_deadline.group(1)) > 0, overrun
    assert re.search(r"\bcheckpoint>=[0-9.]+s close=not-started\b", overrun), overrun


@asynccontextmanager
async def _first_teardown_leaving_a_held_storage_close_retained(
    agent, monkeypatch, *, first_teardown_seconds: float = HANG_GUARD_SECONDS
):
    """Run a first teardown whose caller's deadline ends the durable tail
    while the primary storage close is still held, as the production default
    does (#4000). Yields once that teardown has returned, within
    ``first_teardown_seconds``, with the storage-close step retained and
    still running.

    The yielded namespace carries ``first`` (the first teardown's Task, done),
    ``retained`` (the storage-close step's Task), ``worker``
    (the primary connection's worker), ``step_may_finish`` (lets the step end
    in its overrun) and ``release`` (lets the held native close return, so
    the worker can retire). Leaving the block sets both.
    """
    loop = asyncio.get_running_loop()
    connection = agent._raw_storage.db.backend._connection
    worker = aiosqlite_worker(connection)
    entered, release = _hold_native_close(connection)
    finish_close = sqlite_backend_module._finish_aiosqlite_connection_close
    run_tail = agent._run_durable_shutdown_tail
    armed = loop.create_future()
    step_may_finish = asyncio.Event()
    tail_reserves = []

    async def tail_recording_its_reserve(tail_reserve, **kwargs):
        tail_reserves.append(tail_reserve)
        return await run_tail(tail_reserve, **kwargs)

    async def finish_on_a_held_clock(conn, **kwargs):
        if conn is not connection:
            return await finish_close(conn, **kwargs)
        # The loop clock stands still from before this close arms its
        # deadline wait until the storage-close step has finished, so
        # every deadline passes only where the test moves the clock.
        with pinned_loop_clock() as clock:
            armed.set_result(clock)
            try:
                return await finish_close(conn, **kwargs)
            finally:
                # The step finishes only once the first shutdown has
                # returned, as a close still running when its observer
                # stopped watching does.
                await step_may_finish.wait()

    monkeypatch.setattr(
        agent, "_run_durable_shutdown_tail", tail_recording_its_reserve
    )
    monkeypatch.setattr(
        sqlite_backend_module,
        "_finish_aiosqlite_connection_close",
        finish_on_a_held_clock,
    )
    caller_deadlines = []

    async def first_teardown():
        async with asyncio.timeout(None) as deadline:
            caller_deadlines.append(deadline)
            await agent.shutdown()

    first = asyncio.create_task(first_teardown())
    try:
        clock = await await_within_hang_guard(
            armed, step="the primary storage close arming its deadline"
        )
        await wait_for_thread_event(
            entered, step="the primary native close holding on its worker"
        )
        # The tail took its deadline before the clock stood still, so
        # that deadline is no later than now plus its reserve. The first
        # caller's deadline falls there: the storage close it withdraws
        # from has no time left in the tail.
        [tail_reserve] = tail_reserves
        caller_deadlines[0].reschedule(loop.time() + tail_reserve)
        clock.advance(tail_reserve)
        await await_within_hang_guard(
            asyncio.wait({first}),
            step="the first caller's shutdown after its deadline",
            seconds=first_teardown_seconds,
        )
        [retained] = agent._durable_shutdown_tail_tasks
        assert not retained.done(), (
            "the first shutdown waited for the storage close it had no "
            "time left for"
        )
        yield SimpleNamespace(
            first=first,
            retained=retained,
            worker=worker,
            step_may_finish=step_may_finish,
            release=release,
        )
    finally:
        step_may_finish.set()
        release.set()


async def _join_the_released_worker(worker) -> None:
    await await_within_hang_guard(
        asyncio.to_thread(worker.join, HANG_GUARD_SECONDS),
        step="joining the primary connection's worker",
    )
    assert not worker.is_alive()


@pytest.mark.asyncio
async def test_a_storage_close_left_running_when_the_callers_deadline_ends_the_tail_is_recorded_degraded(
    tmp_path, host_budget, caplog, monkeypatch
):
    """The production default: a caller's deadline is the durable tail's own,
    so a storage close still running when it falls gets no grace. The tail
    retains the close and stops watching it (#4000). Once the worker it left
    running has retired, the close's overrun is recorded as degraded cleanup:
    a later shutdown and the lifespan teardown each return that result, and
    neither raises the overrun."""
    caplog.set_level(logging.INFO)
    async with booted_agent(
        tmp_path, name="BudgetRetained", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        async with _first_teardown_leaving_a_held_storage_close_retained(
            agent, monkeypatch
        ) as held:
            assert isinstance(held.first.exception(), TimeoutError)
            retained, worker = held.retained, held.worker
        await await_within_hang_guard(
            asyncio.wait({retained}), step="the retained storage-close step"
        )
        assert isinstance(
            retained.exception(), sqlite_backend_module.SQLiteCloseOverrunError
        ), retained.exception()
        await _join_the_released_worker(worker)
        assert not agent._raw_storage.db.connection_retirement_pending

        await _later_shutdowns_return_degraded(
            agent, "BudgetRetained", host_budget, caplog
        )
        assert not agent._durable_shutdown_tail_tasks


@pytest.mark.asyncio
async def test_a_retained_storage_close_whose_worker_has_not_retired_raises_its_overrun(
    tmp_path, host_budget, caplog, monkeypatch
):
    """A retained storage-close step that ended in an overrun while the worker
    it left running has not retired is not recorded as degraded (#4000). Its
    observers get the overrun, ``SQLiteCloseOverrunError``, as before #4000,
    and never a ``CancelledError``. The step is classified once, by its first
    observer, so it is still raised once the worker has retired."""
    caplog.set_level(logging.INFO)
    body_completed = False
    exit_failure = None
    try:
        async with booted_agent(
            tmp_path, name="BudgetUnretired",
            provenance="test:host_shutdown_budget", features=set(),
        ) as agent:
            async with _first_teardown_leaving_a_held_storage_close_retained(
                agent, monkeypatch
            ) as held:
                assert isinstance(held.first.exception(), TimeoutError)
                retained, worker = held.retained, held.worker
                # The step ends in its overrun while the native close it
                # started is still held on the worker.
                held.step_may_finish.set()
                await await_within_hang_guard(
                    asyncio.wait({retained}),
                    step="the retained storage-close step",
                )
                overrun = retained.exception()
                assert isinstance(
                    overrun, sqlite_backend_module.SQLiteCloseOverrunError
                ), overrun
                assert worker.is_alive()
                assert agent._raw_storage.db.connection_retirement_pending

                for observer in (
                    agent.wait_for_shutdown_completion, agent.shutdown,
                ):
                    with pytest.raises(BaseException) as raised:
                        await await_within_hang_guard(
                            observer(), step=f"a later {observer.__name__}"
                        )
                    assert isinstance(
                        raised.value,
                        sqlite_backend_module.SQLiteCloseOverrunError,
                    ), raised.value
                    # The overrun's own chain carries its deadline timer's
                    # cancellation; nothing the observer adds is one.
                    own = {id(error) for error in _explicit_control_chain(overrun)}
                    added = [
                        error for error in _explicit_control_chain(raised.value)
                        if id(error) not in own
                    ]
                    assert id(overrun) in {
                        id(error) for error in _explicit_control_chain(raised.value)
                    }
                    assert not any(
                        isinstance(error, asyncio.CancelledError)
                        for error in added
                    ), added
                assert retained in agent._durable_shutdown_tail_tasks
            await _join_the_released_worker(worker)

            with pytest.raises(
                sqlite_backend_module.SQLiteCloseOverrunError
            ) as still:
                await agent.wait_for_shutdown_completion()
            assert overrun in tuple(_explicit_control_chain(still.value))
            body_completed = True
    except Exception as error:
        # The fixture's own final teardown raises the overrun again. It must
        # not stand in for a failure of the body, which it would replace.
        exit_failure = error
    if not body_completed:
        raise AssertionError(
            "the test body failed; the fixture's teardown then raised "
            f"{exit_failure!r}"
        ) from exit_failure
    assert isinstance(
        exit_failure, sqlite_backend_module.SQLiteCloseOverrunError
    ), exit_failure
    [classified] = [
        record for record in caplog.records
        if "has not retired the connection it left running" in record.getMessage()
    ]
    assert classified.exc_info is not None and classified.exc_info[1] is overrun


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    [
        "close-overrun",
        "close-overrun-carrying-control",
        "close-overrun-after-cancel-request",
        "failure",
    ],
)
async def test_joining_a_retained_tail_step_records_only_a_close_overrun_as_degraded(
    tmp_path, ending
):
    """A retained durable tail step that ended in a close overrun is recorded
    as degraded cleanup, and no observer that joins it raises it (#4000). A
    step that failed, whose overrun carries control evidence, or whose own
    Task was asked to cancel is still raised to every observer: that is
    evidence its observers must see."""
    agent = KestrelAgent(
        did="did:test:retained-tail-step",
        storage_path=str(tmp_path / "unopened-agent.db"),
    )
    # Primary storage reports its connection retired: only then is an
    # overrun recorded as degraded (an unreadable retirement is raised).
    agent._raw_storage = SimpleNamespace(
        db=SimpleNamespace(connection_retirement_pending=False)
    )
    if ending == "failure":
        ended = OSError("the retained tail step failed")
    else:
        ended = sqlite_backend_module.SQLiteCloseOverrunError(
            "SQLite connection close did not complete within 1.01s"
        )
    if ending == "close-overrun-carrying-control":
        ended.__cause__ = ExecutionAuthorityError("authority withdrawn mid-close")
    proceed = asyncio.Event()

    async def step():
        try:
            await proceed.wait()
        except asyncio.CancelledError as cancelled:
            raise ended from cancelled
        raise ended

    retained = asyncio.create_task(step())
    await asyncio.sleep(0)
    if ending == "close-overrun-after-cancel-request":
        retained.cancel()
    else:
        proceed.set()
    await asyncio.wait({retained})
    assert retained.exception() is ended
    agent._durable_shutdown_tail_tasks.add(retained)

    for _observer in range(2):
        if ending == "close-overrun":
            await agent.wait_for_shutdown_completion()
        else:
            with pytest.raises(BaseException) as raised:
                await agent.wait_for_shutdown_completion()
            assert ended in tuple(_explicit_control_chain(raised.value))
    if ending == "close-overrun":
        assert agent._durable_cleanup_degraded
        assert not agent._durable_shutdown_tail_tasks
    else:
        assert not agent._durable_cleanup_degraded


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observer", ["wait_for_shutdown_completion", "await_agent_shutdown_completion"]
)
@pytest.mark.parametrize("retirement", ["confirmed", "confirmed-between-observers"])
async def test_concurrent_observers_of_one_held_retained_close_get_the_same_result(
    tmp_path, observer, retirement
):
    """Two observers that both joined one retained storage-close step while it
    was still held get the same result when it ends in a close overrun
    (#4000). The first to resume classifies the step, and may stop retaining
    it; the second gets that classification, and does not read the step as
    never retained. It does so even when primary storage confirms its
    retirement between the two: an overrun raised to the first observer, as
    retirement was then unconfirmed, is raised to the second too."""
    agent = KestrelAgent(
        did="did:test:concurrent-completion-observers",
        storage_path=str(tmp_path / "unopened-agent.db"),
    )
    agent._raw_storage = SimpleNamespace(
        db=SimpleNamespace(connection_retirement_pending=False)
    )
    if retirement == "confirmed-between-observers":
        readings = iter((True, False))
        agent._primary_storage_retirement_pending = lambda: next(readings, False)
    ended = sqlite_backend_module.SQLiteCloseOverrunError(
        "SQLite connection close did not complete within 1.01s"
    )
    held = asyncio.Event()

    async def step():
        await held.wait()
        raise ended

    retained = asyncio.create_task(step())
    agent._durable_shutdown_tail_tasks.add(retained)

    def observe():
        if observer == "wait_for_shutdown_completion":
            return agent.wait_for_shutdown_completion()
        return await_agent_shutdown_completion(agent)

    observers = asyncio.gather(observe(), observe(), return_exceptions=True)
    # Both observers take the still-held step as pending before it ends.
    for _turn in range(20):
        await asyncio.sleep(0)
    assert not retained.done()
    held.set()
    first, second = await await_within_hang_guard(
        observers, step="the two completion observers"
    )

    if retirement == "confirmed":
        assert not isinstance(first, BaseException), first
        assert not isinstance(second, BaseException), (
            f"the second observer raised what the first recorded: {second!r}"
        )
        assert first == second
        assert agent._durable_cleanup_degraded
        assert not agent._durable_shutdown_tail_tasks
    else:
        for result in (first, second):
            assert isinstance(result, BaseException), (
                f"an observer did not raise what the other did: {result!r}"
            )
            assert ended in tuple(_explicit_control_chain(result)), result
        assert not agent._durable_cleanup_degraded
        assert retained in agent._durable_shutdown_tail_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("carried", ["as-its-cause", "beside-its-deadline"])
async def test_a_close_overrun_carrying_another_failure_is_raised_and_its_chain_logged(
    tmp_path, caplog, carried
):
    """An overrun whose explicit causes carry another failure is not only an
    overrun (#4000). A retained step that ended in it is raised to its
    observer, not recorded as degraded, and the step's whole cause chain is
    logged, so the other failure shows."""
    caplog.set_level(logging.WARNING)
    agent = KestrelAgent(
        did="did:test:overrun-carrying-failure",
        storage_path=str(tmp_path / "unopened-agent.db"),
    )
    hidden = OSError("the retired SQLAlchemy factory could not be finalized")
    ended = sqlite_backend_module.SQLiteCloseOverrunError(
        "SQLite connection close did not complete within 1.01s"
    )
    if carried == "as-its-cause":
        ended.__cause__ = hidden
    else:
        deadline = TimeoutError()
        deadline.__cause__ = asyncio.CancelledError()
        sqlite_backend_module._mark_close_deadline(deadline)
        ended.__cause__ = BaseExceptionGroup(
            "original execution terminal evidence", [deadline, hidden]
        )

    assert not sqlite_backend_module.is_close_overrun_report(ended)

    async def step():
        raise ended

    retained = asyncio.create_task(step())
    await asyncio.wait({retained})
    agent._durable_shutdown_tail_tasks.add(retained)

    with pytest.raises(BaseException) as raised:
        await agent.wait_for_shutdown_completion()
    assert hidden in tuple(_explicit_control_chain(raised.value))
    assert not agent._durable_cleanup_degraded
    logged = [
        record for record in caplog.records
        if record.exc_info is not None and record.exc_info[1] is ended
    ]
    assert logged, "the retained step's overrun was not logged with its chain"
    assert (
        "OSError: the retired SQLAlchemy factory could not be finalized"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_a_callers_deadline_in_the_tail_after_a_refused_storage_admission_stays_bounded(
    tmp_path, caplog
):
    """A caller whose deadline falls in the durable tail after a storage
    step's admission was refused gets a bounded teardown (#4000). The tail
    raises the refusal together with that caller's own withdrawal, so the
    teardown does not go on to join, without any bound, the storage close the
    caller withdrew from. The withdrawal is still not kept for a later
    teardown."""
    from kestrel_sovereign import _async_ownership

    caplog.set_level(logging.INFO)
    refused = RuntimeError("the storage pre-close admission was refused")
    create_owned_task = _async_ownership.create_owned_task

    def refuse_the_storage_preclose(coro, *args, **kwargs):
        if getattr(coro, "__qualname__", "").endswith(".run_preclose"):
            coro.close()
            raise refused
        return create_owned_task(coro, *args, **kwargs)

    body_completed = False
    exit_failure = None
    try:
        async with booted_agent(
            tmp_path, name="BudgetRefusedAdmission",
            provenance="test:host_shutdown_budget", features=set(),
        ) as agent:
            with pytest.MonkeyPatch.context() as patches:
                patches.setattr(
                    _async_ownership, "create_owned_task",
                    refuse_the_storage_preclose,
                )
                # A first teardown that waits for the storage close its
                # caller withdrew from waits until this hang guard fails it.
                async with _first_teardown_leaving_a_held_storage_close_retained(
                    agent, patches, first_teardown_seconds=10.0,
                ) as held:
                    retained, worker = held.retained, held.worker
                    raised = held.first.exception()
                    assert raised is not None
                    reported = tuple(_explicit_control_chain(raised))
                    assert refused in reported
                    withdrawals = [
                        error for error in reported
                        if isinstance(error, asyncio.CancelledError)
                    ]
                    assert withdrawals, (
                        "the tail did not report the caller's withdrawal"
                    )
                await await_within_hang_guard(
                    asyncio.wait({retained}),
                    step="the retained storage-close step",
                )
                await _join_the_released_worker(worker)
            # The refusal stays this agent's control evidence; the first
            # caller's withdrawal does not.
            with pytest.raises(BaseException) as later:
                await agent.shutdown()
            assert not isinstance(later.value, asyncio.CancelledError), later.value
            kept = tuple(_explicit_control_chain(later.value))
            assert refused in kept
            assert all(
                withdrawal not in kept for withdrawal in withdrawals
            ), "a later teardown raised the first caller's withdrawal"
            body_completed = True
    except Exception as error:
        # The fixture's own final teardown reports the refusal again. It must
        # not stand in for a failure of the body, which it would replace.
        exit_failure = error
    if not body_completed:
        raise AssertionError(
            "the test body failed; the fixture's teardown then raised "
            f"{exit_failure!r}"
        ) from exit_failure
    assert exit_failure is not None
    assert refused in tuple(_explicit_control_chain(exit_failure))

@pytest.mark.asyncio
async def test_without_a_scheduled_backup_the_owed_snapshot_goes_out_at_the_next_start(
    tmp_path, host_budget, caplog
):
    """An agent whose features schedule no backup still sends the snapshot
    its shutdown recorded as owed: its sync service does, once it is past
    its deadline."""
    caplog.set_level(logging.INFO)
    async with booted_agent(
        tmp_path, name="BudgetNoScheduler", provenance="test:host_shutdown_budget",
        features=set(),
    ) as agent:
        assert "SchedulerFeature" not in agent.features
        db_path = agent.storage_path
        await _install_sync(
            agent, _RemoteTarget("gs://budget-test/kestrel/unscheduled", blocks=False)
        )
        async with _serving_host(agent, "BudgetNoScheduler") as (_manager, driver):
            await asyncio.wait_for(driver.shutdown(), host_budget)
        assert _owed_in_state_file(agent) is not None

    # The next process: the sync service its boot starts, past the deadline.
    after = _RemoteTarget("gs://budget-test/kestrel/unscheduled", blocks=False)
    service = SyncService(db_path=db_path, owed_snapshot_deadline_seconds=0)
    service.add_target(after)
    await service.start()
    try:
        await asyncio.wait_for(after.entered.wait(), 5)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while service.remote_snapshot_owed is not None:
            assert loop.time() < deadline, "the owed snapshot was never cleared"
            await asyncio.sleep(0.01)
    finally:
        await service.stop()

    assert after.uploads == 1
    assert json.loads(Path(f"{db_path}.sync").read_text())[
        "remote_snapshot_owed_since"
    ] is None, "the owed marker was not cleared on disk"
    assert "Owed remote snapshot" in caplog.text


@pytest.mark.parametrize(
    ("raw_storage", "pending"),
    [
        (None, True),
        (SimpleNamespace(), True),
        (SimpleNamespace(db=SimpleNamespace()), True),
        (SimpleNamespace(db=SimpleNamespace(connection_retirement_pending=None)), True),
        (SimpleNamespace(db=SimpleNamespace(connection_retirement_pending=True)), True),
        (SimpleNamespace(db=SimpleNamespace(connection_retirement_pending=False)), False),
    ],
    ids=["no-storage", "no-database", "no-property", "unknown", "pending", "retired"],
)
def test_only_an_explicit_retirement_reads_as_retired(tmp_path, raw_storage, pending):
    """Primary storage's retirement is read live and fails closed (#4000):
    only the database explicitly reporting its connection retired counts as
    retired. Anything it cannot read is unconfirmed, so a retained overrun is
    raised as on main rather than recorded as degraded."""
    agent = KestrelAgent(
        did="did:test:retirement-reader",
        storage_path=str(tmp_path / "unopened-agent.db"),
    )
    agent._raw_storage = raw_storage

    assert agent._primary_storage_retirement_pending() is pending
