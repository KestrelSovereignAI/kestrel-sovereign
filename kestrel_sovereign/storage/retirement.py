"""Whether an agent's storage has let go, asked before any irreversible release.

A SQLite close that overruns its deadline returns while the worker it started
may still be in the native close (#4000). The agent's shutdown then completes
DEGRADED, but its storage has not let go. A release that cannot be undone
(refunding a delegated budget, removing the runtime namespace, admitting the
same name again so its databases reopen, or starting a new host lifespan)
must not run until it has (#4328).

The owner of those releases keeps a :class:`StorageRetirementHandle` for the
agent: the agent's primary database and the shutdown work that will close it,
never the agent. The handle is read live every time; it is never a recorded
outcome.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional


class StorageRetirementHandle:
    """An agent's primary database and shutdown, kept to ask if storage let go."""

    __slots__ = ("_database", "_shutdowns")

    def __init__(
        self, database: Any, *, shutdown: Optional[asyncio.Future] = None,
    ) -> None:
        self._database = database
        self._shutdowns: list[asyncio.Future] = []
        if shutdown is not None:
            self.include_shutdown(shutdown)

    def include_shutdown(self, shutdown: asyncio.Future) -> None:
        """Also wait for ``shutdown``: storage is closed only once it ends."""
        if all(shutdown is not known for known in self._shutdowns):
            self._shutdowns.append(shutdown)

    def include(self, other: "StorageRetirementHandle") -> None:
        """Also wait for everything ``other`` waits for."""
        if self._database is None:
            self._database = other._database
        for shutdown in other._shutdowns:
            self.include_shutdown(shutdown)

    def _running_shutdowns(self) -> list[asyncio.Future]:
        # A finished shutdown is dropped, so a completed Task (its coroutine
        # locals and traceback) is never kept by a handle.
        self._shutdowns = [shutdown for shutdown in self._shutdowns if not shutdown.done()]
        return list(self._shutdowns)

    @property
    def pending(self) -> bool:
        """Whether the agent's storage has not yet let go.

        True while a shutdown that closes it is still running, or while its
        primary database reports a connection still retiring. Only an
        explicit ``False`` from that database counts as retired (fail
        closed).
        """
        if self._running_shutdowns():
            return True
        if self._database is None:
            return False
        return (
            getattr(self._database, "connection_retirement_pending", None)
            is not False
        )

    async def wait(self) -> None:
        """Return once :attr:`pending` reads False.

        It waits on the shutdowns, then on the database's own retirement
        tasks, including a close still running after its worker exited and a
        SQLAlchemy engine that is the only thing retiring. It never raises
        their outcomes, and it does not return while a retirement can no
        longer complete.
        """
        while self.pending:
            shutdowns = self._running_shutdowns()
            if shutdowns:
                await asyncio.wait(shutdowns)
                continue
            wait = getattr(self._database, "wait_for_connection_retirement", None)
            reported = getattr(self._database, "connection_retirement_pending", None)
            if wait is None or reported is not True:
                # A database that cannot say it is retiring, or cannot be
                # waited on, can never be confirmed retired (fail closed).
                await asyncio.get_running_loop().create_future()
            await wait()


def agent_storage_retirement_handle(
    agent: Any, *, shutdown: Optional[asyncio.Future] = None,
) -> Optional[StorageRetirementHandle]:
    """A handle for ``agent``'s primary database, or None when it has none.

    Read from the agent's own instance state, never through attribute lookup
    that a test double could answer. An agent that never opened storage has
    nothing to retire.
    """
    storage = getattr(agent, "__dict__", {}).get("_raw_storage")
    database = getattr(storage, "db", None) if storage is not None else None
    if database is None:
        return None
    return StorageRetirementHandle(database, shutdown=shutdown)
