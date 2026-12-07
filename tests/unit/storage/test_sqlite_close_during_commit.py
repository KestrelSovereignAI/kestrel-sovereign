"""A close issued while a commit is running on the shared connection (#4393).

``SQLiteBackend.close`` interrupts a transaction still open on the shared
connection and closes the connection under it, so a COMMIT that was in
flight meets a closed database and reports an unknown outcome. That is the
defect #4393 tracks, not intended behaviour: the test below says what close
should do, and is a strict xfail until #4393 lands. Its fix must make it
pass and remove the marker.
"""

import asyncio
import sqlite3
from contextlib import closing

import pytest

from kestrel_sovereign.storage.db import SQLiteBackend
from tests.utils.virtual_clock import await_within_hang_guard


class _ObservedWriterLock(asyncio.Lock):
    """The backend's writer lock, recording a waiter that finds it held."""

    def __init__(self):
        super().__init__()
        self.contended = asyncio.Event()

    async def acquire(self):
        if self.locked():
            self.contended.set()
        return await super().acquire()


@pytest.mark.xfail(
    strict=True,
    reason="#4393: close() interrupts a running shared-connection transaction",
)
async def test_close_lets_a_commit_running_on_the_shared_connection_complete(
    tmp_path, monkeypatch
):
    """Close during a held COMMIT on the shared connection; the COMMIT lands.

    The commit is held on an event after the transaction's write and before
    its native COMMIT, so close() always starts with the transaction open.
    It is released once close() has either returned or started waiting for
    the writer lock the transaction holds; whichever close does, the order
    is fixed by events, not by time. Today close() returns having closed the
    connection, and the released COMMIT fails on it.
    """
    path = tmp_path / "close-during-commit.db"
    backend = SQLiteBackend(str(path))
    await backend.connect()
    await backend.execute("CREATE TABLE effects (id INTEGER PRIMARY KEY)")

    writer_lock = _ObservedWriterLock()
    monkeypatch.setattr(backend, "_write_lock", writer_lock)
    commit_held = asyncio.Event()
    release_commit = asyncio.Event()
    commit_write = backend._commit_write

    async def held_commit_write(conn, **kwargs):
        commit_held.set()
        await release_commit.wait()
        return await commit_write(conn, **kwargs)

    monkeypatch.setattr(backend, "_commit_write", held_commit_write)

    async def write_one():
        async with backend.transaction():
            await backend.execute("INSERT INTO effects (id) VALUES (1)")

    writing = asyncio.create_task(write_one())
    await await_within_hang_guard(
        commit_held.wait(), step="the transaction reaching its COMMIT"
    )
    assert backend._in_transaction

    close_task = asyncio.create_task(backend.close())
    close_waits = asyncio.create_task(writer_lock.contended.wait())
    try:
        await await_within_hang_guard(
            asyncio.wait({close_task, close_waits}, return_when=asyncio.FIRST_COMPLETED),
            step="close() returning or waiting for the writer lock",
        )
    finally:
        close_waits.cancel()
        release_commit.set()
    write_error, close_error = await await_within_hang_guard(
        asyncio.gather(writing, close_task, return_exceptions=True),
        step="the commit and the close finishing",
    )

    assert write_error is None, f"the held commit did not complete: {write_error!r}"
    assert close_error is None, f"close failed: {close_error!r}"
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute("SELECT id FROM effects").fetchall() == [(1,)]
