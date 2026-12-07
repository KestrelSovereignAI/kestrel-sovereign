"""A close issued while a commit is running on the shared connection (#4393).

``SQLiteBackend.close`` interrupts a transaction still open on the shared
connection and closes the connection under it, so a COMMIT that was in
flight meets a closed database and reports an unknown outcome. That is the
defect #4393 tracks, not intended behaviour: the test below says what close
should do, and is a strict xfail until #4393 lands. Its fix must make it
pass and remove the marker.
"""

import asyncio
import inspect
import sqlite3
from contextlib import closing

import pytest

from kestrel_sovereign.execution_custody import ExecutionCommitOutcomeError
from kestrel_sovereign.storage.db import SQLiteBackend
from tests.utils.virtual_clock import await_within_hang_guard


async def _until_returned_or_waiting(task):
    """Until ``task`` has started and either ended or is suspended.

    This reads the task's own state, not any one thing it might wait on, so
    whatever a close waits on, its first wait ends this.
    """
    while not (
        task.done()
        or inspect.getcoroutinestate(task.get_coro()) == inspect.CORO_SUSPENDED
    ):
        await asyncio.sleep(0)


def _unknown_commit_outcome(error):
    """The unknown-outcome commit error in ``error``, a group's leaves included."""
    if isinstance(error, BaseExceptionGroup):
        for inner in error.exceptions:
            found = _unknown_commit_outcome(inner)
            if found is not None:
                return found
        return None
    if type(error) is ExecutionCommitOutcomeError and error.commit_outcome == "unknown":
        return error
    return None


async def _retire(*tasks):
    """Cancel and settle whichever of ``tasks`` has not ended, retrieving every
    outcome, so no exit leaves one running or unobserved."""
    tasks = [task for task in tasks if task is not None]
    for task in tasks:
        if not task.done():
            task.cancel()
    pending = [task for task in tasks if not task.done()]
    if pending:
        await asyncio.wait(pending, timeout=10)
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()


@pytest.mark.xfail(
    strict=True,
    raises=ExecutionCommitOutcomeError,
    reason="#4393: close() interrupts a running shared-connection transaction",
)
async def test_close_lets_a_commit_running_on_the_shared_connection_complete(tmp_path):
    """Close during a held COMMIT on the shared connection; the COMMIT lands.

    The commit is held on an event after the transaction's write and before
    its native COMMIT, so close() always starts with the transaction open.
    It is released as soon as close() has been called and has either
    returned or is suspended, read from close's own task: a close that waits
    for the transaction, on whatever, lets it commit, and one that does not
    has closed the connection first. The order is fixed by events, not time.

    Today close() reaches its first suspension already closing the
    connection, with its native close queued ahead of the released COMMIT,
    so the COMMIT fails and its outcome is unknown. Only that, raised as an
    ``ExecutionCommitOutcomeError``, is the expected failure; any other
    error, a hang-guard timeout included, fails the test outright.
    """
    path = tmp_path / "close-during-commit.db"
    backend = SQLiteBackend(str(path))
    await backend.connect()
    await backend.execute("CREATE TABLE effects (id INTEGER PRIMARY KEY)")

    commit_held = asyncio.Event()
    release_commit = asyncio.Event()
    commit_write = backend._commit_write

    async def held_commit_write(conn, **kwargs):
        commit_held.set()
        await release_commit.wait()
        return await commit_write(conn, **kwargs)

    backend._commit_write = held_commit_write

    async def write_one():
        async with backend.transaction():
            await backend.execute("INSERT INTO effects (id) VALUES (1)")

    writing = asyncio.create_task(write_one())
    close_task = None
    try:
        await await_within_hang_guard(
            commit_held.wait(), step="the transaction reaching its COMMIT"
        )
        assert backend._in_transaction

        close_task = asyncio.create_task(backend.close())
        try:
            await await_within_hang_guard(
                _until_returned_or_waiting(close_task),
                step="close() returning or waiting",
            )
        finally:
            release_commit.set()
        write_error, close_error = await await_within_hang_guard(
            asyncio.gather(writing, close_task, return_exceptions=True),
            step="the commit and the close finishing",
        )
    finally:
        release_commit.set()
        await _retire(writing, close_task)
        if backend.is_connected:
            await backend.close()

    unknown = _unknown_commit_outcome(write_error)
    if unknown is not None:
        # #4393's own failure, alone, so the marker's raises= matches only it.
        raise unknown
    assert write_error is None, f"the held commit did not complete: {write_error!r}"
    assert close_error is None, f"close failed: {close_error!r}"
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute("SELECT id FROM effects").fetchall() == [(1,)]
