"""Whether an agent's storage has let go, asked before any irreversible release.

A SQLite close that overruns its deadline returns while the worker it started
may still be in the native close (#4000). Until that worker has retired, the
agent's databases have not let go, and nothing that cannot be undone may be
released for the agent (#4328): refunding its delegated budget, removing its
runtime namespace, ending its quarantine reservation so the same name can be
admitted (and its databases reopened), or starting a new host lifespan.

The owner of those releases keeps a :class:`StorageRetirementHandle` for the
agent from the moment its shutdown starts: the agent's primary database and
the shutdown that will close it, never the agent. The handle is read live
every time it is asked; it is never a recorded outcome. Its only question is
:attr:`StorageRetirementHandle.hold_reason`: ``None`` once the storage has let
go, otherwise why not.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

#: The agent's shutdown, which closes its storage, is still running.
HOLD_SHUTDOWN_RUNNING = "shutdown_running"
#: The primary database reports a connection still retiring (#4000).
HOLD_STORAGE_RETIRING = "storage_retiring"
#: The primary database cannot say whether its connections retired; that is
#: never read as retired (fail closed).
HOLD_STORAGE_UNCONFIRMED = "storage_unconfirmed"

#: Every reason a release can be held, in report order.
HOLD_REASONS: tuple[str, ...] = (
    HOLD_SHUTDOWN_RUNNING,
    HOLD_STORAGE_RETIRING,
    HOLD_STORAGE_UNCONFIRMED,
)


class StorageRetirementHandle:
    """An agent's primary database and shutdowns, kept to ask if storage let go."""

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
        """Also ask everything ``other`` asks."""
        if self._database is None:
            self._database = other._database
        for shutdown in other._shutdowns:
            self.include_shutdown(shutdown)

    @property
    def hold_reason(self) -> Optional[str]:
        """Why the storage has not let go, read live now; None once it has.

        A shutdown still running holds it. Otherwise the primary database
        decides: only an explicit ``False`` from ``connection_retirement_pending``
        reads as let go; ``True`` is a connection still retiring, and anything
        else cannot confirm a retirement.
        """
        # A finished shutdown is dropped, so a completed Task (its coroutine
        # locals and traceback) is never kept by a handle.
        self._shutdowns = [shutdown for shutdown in self._shutdowns if not shutdown.done()]
        if self._shutdowns:
            return HOLD_SHUTDOWN_RUNNING
        if self._database is None:
            return None
        pending = getattr(self._database, "connection_retirement_pending", None)
        if pending is False:
            return None
        if pending is True:
            return HOLD_STORAGE_RETIRING
        return HOLD_STORAGE_UNCONFIRMED

    @property
    def retiring(self) -> bool:
        """Whether the storage has not yet let go: the release gate's question."""
        return self.hold_reason is not None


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

    An agent that never opened storage, and whose shutdown is not running,
    has nothing to retire.
    """
    storage = agent_raw_storage(agent)
    database = getattr(storage, "db", None) if storage is not None else None
    if database is None and shutdown is None:
        return None
    return StorageRetirementHandle(database, shutdown=shutdown)
