"""Where an overrunning SQLite close spent its time (#4000).

An overrun report splits its elapsed time into ``retire_wait`` (waiting for
earlier work on the connection to retire), ``checkpoint`` (the worker's
native close, where SQLite runs a WAL database's final checkpoint) and
``close`` (after the native close returned), plus ``queued_wait`` (the close
started but the worker had not begun it) and ``past_deadline`` (how late the
overrun was seen). These tests pin that a held worker, a slow native close and
a late deadline each land in their own phase.
"""

import asyncio
import errno
import re
import sqlite3
import threading
import time

import pytest

import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign.storage.db import ConnectionError, SQLiteBackend
from kestrel_sovereign.storage.db.close_timing import (
    CloseTimedSQLiteConnection,
    native_close_times,
)
from kestrel_sovereign.storage.db.native_journal_programs import (
    _NativeJournalSQLiteConnection,
)
from kestrel_sovereign.storage.db.sqlite import (
    SQLiteCloseOverrunError,
    _SQLiteClosePhases,
)
from tests.utils.aiosqlite_workers import aiosqlite_worker
from tests.utils.virtual_clock import HANG_GUARD_SECONDS, await_within_hang_guard

_SHORT_WINDOW_S = 0.05


@pytest.fixture
def short_close_window(monkeypatch):
    monkeypatch.setattr(
        sqlite_backend_module, "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S", _SHORT_WINDOW_S,
    )


def _overrun(error: BaseException) -> SQLiteCloseOverrunError:
    """The overrun in ``error``'s cause and context chain."""
    seen = set()
    pending = [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, SQLiteCloseOverrunError):
            return current
        pending.extend((current.__cause__, current.__context__))
        pending.extend(getattr(current, "exceptions", ()))
    raise AssertionError(f"no close overrun in {error!r}")


def _seconds(message: str, phase: str) -> float:
    match = re.search(rf"\b{phase}=([0-9.]+)s\b", message)
    assert match is not None, f"{phase} missing from {message!r}"
    return float(match.group(1))


async def _join_retirement(backend: SQLiteBackend, worker: threading.Thread) -> None:
    """Join the retained close of a released worker, then the worker itself."""
    retirement_tasks = [
        retained.retirement_task
        for retained in backend._retired_connection_closes.values()
        if retained.retirement_task is not None
    ]
    await await_within_hang_guard(
        asyncio.gather(*retirement_tasks, return_exceptions=True),
        step="joining the retained SQLite close",
    )
    await await_within_hang_guard(
        asyncio.to_thread(worker.join, HANG_GUARD_SECONDS),
        step="joining the released SQLite worker",
    )
    assert not worker.is_alive()
    assert not backend.connection_retirement_pending


def test_a_timed_connection_records_only_its_first_close(tmp_path):
    native = CloseTimedSQLiteConnection(str(tmp_path / "timed.db"))
    assert native_close_times(native) == (None, None)
    before = time.monotonic()

    native.close()

    started, returned = native_close_times(native)
    assert before <= started <= returned <= time.monotonic()
    native.close()
    assert native_close_times(native) == (started, returned)


def test_the_primary_journal_connection_records_its_close():
    native = _NativeJournalSQLiteConnection(":memory:")

    native.close()

    started, returned = native_close_times(native)
    assert started is not None and returned is not None


def test_retire_wait_and_not_queued_are_documented_as_reported():
    """#4323 item 2: ``retire_wait`` counts only the wait for a cancelled
    write's drain, never a join of an earlier close of the same connection,
    and ``queued_wait=not-queued`` (a close that joined a close task started
    elsewhere) is documented with the other values."""
    from pathlib import Path

    phases = " ".join(_SQLiteClosePhases.__doc__.split())
    retire_wait = phases.split("``retire_wait``", 1)[1].split("* ``", 1)[0]
    assert "Nothing else adds to it" in retire_wait
    assert "earlier close" not in retire_wait
    assert "``not-queued``" in phases
    architecture = (
        Path(__file__).resolve().parents[3]
        / "docs" / "architecture" / "storage" / "STORAGE_ARCHITECTURE.md"
    ).read_text()
    assert "`queued_wait=not-queued` means this close did not start" in architecture
    assert "nothing else is counted there" in architecture


def test_a_connection_another_opener_created_reports_unknown_phases():
    native = sqlite3.connect(":memory:")
    try:
        assert native_close_times(native) is None
        assert _SQLiteClosePhases(native=native).describe(0.0, 1.0, 1.0) == (
            "retire_wait=0.000s checkpoint=unknown close=unknown "
            "queued_wait=not-queued"
        )
    finally:
        native.close()


@pytest.mark.parametrize(
    ("native_started", "native_returned", "expected"),
    [
        (
            None, None,
            "retire_wait=1.250s checkpoint=not-started close=not-started "
            "queued_wait>=0.750s past_deadline=0.990s",
        ),
        (
            11.5, None,
            "retire_wait=1.250s checkpoint>=0.500s close=not-started "
            "queued_wait=0.250s past_deadline=0.990s",
        ),
        (
            11.5, 11.75,
            "retire_wait=1.250s checkpoint=0.250s close=0.250s "
            "queued_wait=0.250s past_deadline=0.990s",
        ),
        (
            # The worker began after the moment reported: not yet started.
            12.5, None,
            "retire_wait=1.250s checkpoint=not-started close=not-started "
            "queued_wait>=0.750s past_deadline=0.990s",
        ),
    ],
)
def test_each_stage_of_a_close_lands_in_its_own_phase(
    native_started, native_returned, expected
):
    native = CloseTimedSQLiteConnection(":memory:")
    try:
        native.native_close_started_at = native_started
        native.native_close_returned_at = native_returned
        phases = _SQLiteClosePhases(
            native=native, retire_wait_s=1.25, queued_at=11.25, deadline=101.01,
        )

        assert phases.describe(10.0, 12.0, 102.0) == expected
    finally:
        sqlite3.Connection.close(native)


def test_a_deadline_seen_on_time_reports_nothing_past_it():
    phases = _SQLiteClosePhases(deadline=5.0)

    assert phases.describe(0.0, 1.0, 4.0).endswith("past_deadline=0.000s")


def _native_close_held_inside(entered: threading.Event, release: threading.Event):
    """A timed native connection whose close holds after its timing began."""

    class HoldClose(sqlite3.Connection):
        def close(self):
            entered.set()
            release.wait(HANG_GUARD_SECONDS)
            super().close()

    class HeldInsideTimedClose(CloseTimedSQLiteConnection, HoldClose):
        pass

    return HeldInsideTimedClose


@pytest.mark.asyncio
async def test_an_overrun_inside_the_native_close_is_reported_as_checkpoint(
    tmp_path, short_close_window
):
    """The worker was inside its own close: no retire-wait, the time is there."""
    path = tmp_path / "held-native.db"
    backend = SQLiteBackend(str(path))
    entered, release = threading.Event(), threading.Event()
    connection = await backend._acquire_connection(
        str(path), factory=_native_close_held_inside(entered, release),
    )
    worker = aiosqlite_worker(connection)
    try:
        with pytest.raises(ConnectionError) as raised:
            await sqlite_backend_module._close_aiosqlite_connection(
                connection,
                retained_closes=backend._retired_connection_closes,
                diagnostics=backend._close_diagnostics(),
            )
        assert entered.is_set()
    finally:
        release.set()
        await _join_retirement(backend, worker)

    message = str(_overrun(raised.value))
    assert "database=held-native.db" in message
    assert _seconds(message, "retire_wait") == 0.0
    assert re.search(r"checkpoint>=[0-9.]+s close=not-started", message)
    assert _seconds(message, "queued_wait") < _seconds(message, "elapsed")
    assert _seconds(message, "past_deadline") < _seconds(message, "elapsed")


@pytest.mark.asyncio
async def test_an_overrun_behind_a_cancelled_write_reports_its_retire_wait(
    tmp_path, short_close_window
):
    """The close waited for a cancelled write still running on the worker."""
    backend = SQLiteBackend(str(tmp_path / "drain.db"))
    await backend.connect()
    connection = backend._ensure_connected()
    worker = aiosqlite_worker(connection)
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()

    def hold(value):
        loop.call_soon_threadsafe(entered.set)
        release.wait(HANG_GUARD_SECONDS)
        return value

    await connection.create_function("hold", 1, hold)
    await backend.execute("CREATE TABLE t (v INTEGER)")
    await backend.execute("INSERT INTO t VALUES (0)")
    write = asyncio.create_task(backend.execute("UPDATE t SET v = hold(v)"))
    await await_within_hang_guard(entered.wait(), step="the held write on the worker")
    write.cancel()
    await asyncio.gather(write, return_exceptions=True)
    assert backend._cancelled_write_drain is not None
    try:
        with pytest.raises(ConnectionError) as raised:
            await backend.close()
    finally:
        release.set()
        await _join_retirement(backend, worker)

    message = str(_overrun(raised.value))
    assert _seconds(message, "retire_wait") >= _SHORT_WINDOW_S
    assert "checkpoint=not-started close=not-started" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt_error", "only_an_overrun"),
    [
        # CPython clears the handle as its native close begins, so interrupt()
        # then finds a closed database: where the close was, not a failure.
        (sqlite3.ProgrammingError("Cannot operate on a closed database."), True),
        (sqlite3.OperationalError("the interrupt itself failed"), False),
    ],
)
async def test_an_overrun_reports_only_an_interrupt_that_found_its_close_begun(
    tmp_path, short_close_window, interrupt_error, only_an_overrun
):
    """An overrun inside the native close is only an overrun report when the
    interrupt it attempted failed because that close had begun (#4000). Any
    other interrupt failure it carries is a failure of its own."""
    path = tmp_path / "held-native.db"
    backend = SQLiteBackend(str(path))
    entered, release = threading.Event(), threading.Event()

    class InterruptAfterCloseBegan(_native_close_held_inside(entered, release)):
        def interrupt(self):
            raise interrupt_error

    connection = await backend._acquire_connection(
        str(path), factory=InterruptAfterCloseBegan,
    )
    worker = aiosqlite_worker(connection)
    try:
        with pytest.raises(ConnectionError) as raised:
            await sqlite_backend_module._close_aiosqlite_connection(
                connection,
                retained_closes=backend._retired_connection_closes,
                diagnostics=backend._close_diagnostics(),
            )
        assert entered.is_set()
    finally:
        release.set()
        await _join_retirement(backend, worker)

    overrun = _overrun(raised.value)
    assert overrun.__cause__ is interrupt_error
    assert (
        sqlite_backend_module.is_close_overrun_report(overrun) is only_an_overrun
    )


def _asyncio_shaped_timeout() -> TimeoutError:
    """A ``TimeoutError`` shaped as ``asyncio.timeout`` raises it."""
    deadline = TimeoutError()
    deadline.__cause__ = asyncio.CancelledError()
    return deadline


def _deadline_timeout() -> TimeoutError:
    """The close's own deadline, marked where its timer fired."""
    deadline = _asyncio_shaped_timeout()
    sqlite_backend_module._mark_close_deadline(deadline)
    return deadline


@pytest.mark.parametrize(
    ("carried", "only_an_overrun"),
    [
        (_deadline_timeout, True),
        (lambda: TimeoutError(errno.ETIMEDOUT, "an I/O timeout"), False),
        (lambda: TimeoutError("a timeout with no deadline behind it"), False),
        # Shaped exactly as asyncio.timeout raises it, but not this close's
        # own timer: a drain's deadline, say. A failure of its own.
        (_asyncio_shaped_timeout, False),
        (asyncio.CancelledError, False),
    ],
    ids=[
        "its-deadline", "an-io-timeout", "an-uncaused-timeout",
        "another-asyncio-timeout", "a-bare-cancellation",
    ],
)
def test_only_the_overruns_own_deadline_is_part_of_its_report(
    carried, only_an_overrun
):
    """An overrun's deadline is a ``TimeoutError`` caused by the timer's own
    cancellation (#4000). ``TimeoutError`` is also the ``OSError`` for
    ``ETIMEDOUT``: an overrun that carries one of those carries a failure,
    and is not only an overrun report."""
    overrun = SQLiteCloseOverrunError(
        "SQLite connection close did not complete within 1.01s"
    )
    overrun.__cause__ = carried()

    assert (
        sqlite_backend_module.is_close_overrun_report(overrun) is only_an_overrun
    )


@pytest.mark.asyncio
async def test_a_worker_exit_wait_that_times_out_marks_its_own_deadline():
    """The worker-exit wait raises its overrun from its own timer's
    ``TimeoutError``, marked where that timer fired, so the overrun is only an
    overrun report (#4000). Unmarked, the same timeout would read as another
    failure the overrun carries."""

    class _StuckWorker:
        def is_alive(self):
            return True

    class _Connection:
        _thread = _StuckWorker()

    diagnostics = sqlite_backend_module._SQLiteCloseDiagnostics(
        started_at=asyncio.get_running_loop().time(),
        database="worker-exit.db",
        journal_mode="wal",
        wal=None,
    )
    with pytest.raises(SQLiteCloseOverrunError) as raised:
        await sqlite_backend_module._wait_for_aiosqlite_worker_shutdown(
            _Connection(), timeout_s=0.01, diagnostics=diagnostics,
        )

    deadline = raised.value.__cause__
    assert isinstance(deadline, TimeoutError)
    assert sqlite_backend_module.is_close_overrun_report(raised.value)
