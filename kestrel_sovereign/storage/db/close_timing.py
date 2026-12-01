"""When a SQLite connection's native close ran on its worker (#4000).

aiosqlite closes the native connection on the connection's own worker
thread. When that is the last connection to a WAL database, SQLite's close
runs the final checkpoint, copying the whole -wal into the main file and
syncing it. An overrunning close therefore cannot say where its time went
from the event loop alone: the loop sees one awaitable that did not finish.

A native connection of this class records, on the worker, when its close
began and when it returned. An overrun report splits its elapsed time at
those two points: the time before the native close began (the close waited
for earlier work on the connection, or the worker had not reached it), the
native close itself, and the time after it returned (worker exit and the
close's acknowledgement).
"""

from __future__ import annotations

import sqlite3
import time
from typing import Optional


class CloseTimedSQLiteConnection(sqlite3.Connection):
    """A native SQLite connection that records when its close ran.

    Both times are ``time.monotonic()`` readings taken on the thread that
    closed it. Only the first close is timed: a later close of an already
    closed connection does nothing.
    """

    native_close_started_at: Optional[float] = None
    native_close_returned_at: Optional[float] = None

    def close(self) -> None:
        if self.native_close_started_at is not None:
            super().close()
            return
        self.native_close_started_at = time.monotonic()
        try:
            super().close()
        finally:
            self.native_close_returned_at = time.monotonic()


def native_close_times(
    native: object,
) -> Optional[tuple[Optional[float], Optional[float]]]:
    """``(started, returned)`` for a timed native connection, else ``None``.

    ``None`` means the connection does not record its close (a connection
    some other opener created), not that its close has not run.
    """
    if not isinstance(native, CloseTimedSQLiteConnection):
        return None
    # The worker writes the start before the return: read the return first,
    # so a close seen as returned is never also seen as not yet started.
    returned = native.native_close_returned_at
    return native.native_close_started_at, returned
