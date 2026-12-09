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
outcome. It is in one of three states (:class:`StorageRetirementState`):

* ``RETIRING``: a shutdown that closes the storage is still running, or the
  primary database reports a connection still retiring that can still end;
* ``NOT_RETIRING``: nothing is retiring. That is the case once a close has
  retired its connections, and also when the shutdown ended without ever
  starting the close (rv-4328-2);
* ``FAILED``: the database reports a retirement that nothing left can
  complete. The close failed, so the storage is never confirmed released.
"""

from __future__ import annotations

import asyncio
import enum
from typing import Any, Optional


class StorageRetirementState(enum.Enum):
    """What an agent's storage is doing, read live (#4328)."""

    RETIRING = "retiring"
    NOT_RETIRING = "not_retiring"
    FAILED = "failed"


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
    def state(self) -> StorageRetirementState:
        """The storage's state now, read from the shutdowns and the database.

        A running shutdown keeps it ``RETIRING``. Otherwise the primary
        database decides: an explicit ``False`` for a pending retirement is
        ``NOT_RETIRING``; a pending retirement it reports failed is
        ``FAILED``; anything it cannot answer is ``RETIRING`` (fail closed).
        """
        if self._running_shutdowns():
            return StorageRetirementState.RETIRING
        if self._database is None:
            return StorageRetirementState.NOT_RETIRING
        pending = getattr(self._database, "connection_retirement_pending", None)
        if pending is False:
            return StorageRetirementState.NOT_RETIRING
        if pending is True and getattr(
            self._database, "connection_retirement_failed", None
        ) is True:
            return StorageRetirementState.FAILED
        return StorageRetirementState.RETIRING

    @property
    def retiring(self) -> bool:
        """Whether the storage is still letting go: the release gate's question."""
        return self.state is StorageRetirementState.RETIRING

    @property
    def failed(self) -> bool:
        """Whether the storage's close failed and it will never let go."""
        return self.state is StorageRetirementState.FAILED

    async def wait(self) -> StorageRetirementState:
        """Return the state once it is no longer ``RETIRING``.

        It waits on the shutdowns, then on the database's own retirement
        tasks, including a close still running after its worker exited and a
        SQLAlchemy engine that is the only thing retiring. It never raises
        their outcomes, and it never waits on a retirement that nothing left
        can complete: that returns ``FAILED``.
        """
        while True:
            state = self.state
            if state is not StorageRetirementState.RETIRING:
                return state
            shutdowns = self._running_shutdowns()
            if shutdowns:
                await asyncio.wait(shutdowns)
                continue
            wait = getattr(self._database, "wait_for_connection_retirement", None)
            if wait is None:
                # A database that reports neither an explicit retirement nor
                # a way to wait for one can never be confirmed released.
                return StorageRetirementState.FAILED
            await wait()
            if self.state is StorageRetirementState.RETIRING and getattr(
                self._database, "connection_retirement_pending", None
            ) is not True:
                # The database returned from its wait without answering:
                # it cannot be confirmed released (fail closed).
                return StorageRetirementState.FAILED


def agent_raw_storage(agent: Any) -> Any:
    """``agent``'s own storage, beneath its privacy wrapper, or None.

    Read from the agent's own instance state, never through attribute lookup
    that a test double could answer. ``agent.storage`` is the privacy
    wrapper, which answers neither ``db`` nor ``backend_type``.
    """
    return getattr(agent, "__dict__", {}).get("_raw_storage")


def agent_storage_retirement_handle(
    agent: Any, *, shutdown: Optional[asyncio.Future] = None,
) -> Optional[StorageRetirementHandle]:
    """A handle for ``agent``'s primary database, or None when it has none.

    An agent that never opened storage has nothing to retire.
    """
    storage = agent_raw_storage(agent)
    database = getattr(storage, "db", None) if storage is not None else None
    if database is None and shutdown is None:
        return None
    return StorageRetirementHandle(database, shutdown=shutdown)
