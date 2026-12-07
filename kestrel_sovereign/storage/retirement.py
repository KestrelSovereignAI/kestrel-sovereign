"""Whether an agent's storage has retired, asked at each irreversible release.

A SQLite close that overruns its deadline returns while the worker it started
may still be running the native close (#4000). The agent's shutdown then
completes DEGRADED, but its storage has not let go. A release that cannot be
undone (refunding a delegated budget, releasing quarantine, admitting the same
name again or starting a new host lifespan) must not run until it has (#4328).

The owner of those releases keeps a :class:`StorageRetirementHandle` for the
agent: the agent's primary database, never the agent. Each release asks it at
the moment it would run. It is a live read, never a recorded outcome.
"""

from __future__ import annotations

from typing import Any, Callable, Optional


class StorageRetirementHandle:
    """An agent's primary database, kept only to ask whether it has retired."""

    __slots__ = ("_database",)

    def __init__(self, database: Any) -> None:
        self._database = database

    @property
    def pending(self) -> bool:
        """Whether a connection of this storage is still retiring.

        Read live, every time. Only an explicit ``False`` from the database's
        ``connection_retirement_pending`` counts as retired, so a database
        that cannot say reads as pending (fail closed).
        """
        pending = getattr(self._database, "connection_retirement_pending", None)
        return pending is not False

    @property
    def reported_retiring(self) -> bool:
        """Whether the database itself says a connection is still retiring.

        Unlike :attr:`pending`, a database that cannot say does not count:
        this is what an operator is told, never what a release asks.
        """
        pending = getattr(self._database, "connection_retirement_pending", None)
        return pending is True

    @property
    def open(self) -> bool:
        """Whether the backend's own connection is still open, not yet closed.

        Only for a backend that retires its connections on workers (SQLite).
        Its close has not begun, or has not finished. That counts only while
        the shutdown that closes it is still running: a connection left open
        once that has ended is not closing, and nothing will retire it.
        """
        backend = getattr(self._database, "backend", None)
        return (
            getattr(backend, "connection_retirement_pending", None) is not None
            and getattr(backend, "is_connected", None) is True
        )

    def notify_when_retired(self, callback: Callable[[], None]) -> bool:
        """Call ``callback()`` as a retiring worker exits; False if none is.

        Each call means only that the retirement may now be complete:
        ``callback`` re-reads :attr:`pending`. It runs on the event loop inside
        the backend's bookkeeping, so it must only schedule further work.
        """
        add = getattr(self._database, "add_connection_retirement_callback", None)
        return callable(add) and add(callback) is True


def agent_storage_retirement_handle(agent: Any) -> Optional[StorageRetirementHandle]:
    """The handle for ``agent``'s primary database, or None when it has none.

    Read from the agent's own instance state, never through attribute lookup
    that a test double could answer. An agent that never opened storage has
    nothing to retire.
    """
    storage = getattr(agent, "__dict__", {}).get("_raw_storage")
    database = getattr(storage, "db", None) if storage is not None else None
    if database is None:
        return None
    return StorageRetirementHandle(database)
