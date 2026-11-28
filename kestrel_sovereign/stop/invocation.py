"""Distributed ownership and cooperative cancellation for live invocations.

Stop receipts prove what an operation reported.  This module supplies the
missing live-work authority in horizontally scaled deployments: every process
registers its active generations in the shared Stop database, and the process
that receives Stop marks those rows for their owning process to cancel.

Only domain-separated digests of turn IDs are durable.  The raw ID required to
address an in-process task remains in the owning process's memory.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from typing import Any
from uuid import uuid4

from kestrel_sovereign._async_ownership import (
    await_owned_task,
    create_owned_task,
    gather_owned,
    owned_task_error,
    pending_owned_retirement_error,
    raise_owned_outcome,
    wait_owned_tasks_until,
)
from kestrel_sovereign.agent.invocation import (
    InvocationSelfFencedError,
    validate_invocation_id,
)
from kestrel_sovereign.agent.request_lifecycle import RequestCompletionDisposition
from kestrel_sovereign.execution_custody import (
    bind_execution_cleanup,
    current_execution_custody, execution_cleanup_debts, execution_denial_scopes,
    execution_terminal_error, is_execution_control_error,
)
from kestrel_sdk.storage.database.interface import TransactionError
from kestrel_sovereign.storage.database_clock import (
    database_backend_type,
    database_clock,
    database_lease_cutoff_sql,
    database_lease_cutoff_text,
    database_now_sql,
    database_timestamp_text,
)

from .owner_heartbeat import (
    PHASE_COMMIT,
    PHASE_INVENTORY,
    PHASE_OPEN,
    PHASE_SLOT_WAIT,
    PHASE_WRITE,
    OwnerHeartbeat,
    OwnerRenewal,
    PhaseReporter,
    independent_database_opener,
)
from .receipt import (
    STOP_OWNER_LEASE_SECONDS,
    StopReceiptStore,
    opaque_stop_identifier,
)
from .types import StopDisposition

_SCHEMA_LOCK = "stop_invocations_v1"

# Canonical DDL for the two generation ledgers. ONE spelling each: the same
# template creates a table fresh and adopts a legacy-shaped one, so the two
# cannot drift (#2804). ``{table}`` is the only placeholder.
STOP_ACTIVE_INVOCATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS {table} ("
    "generation_id TEXT NOT NULL PRIMARY KEY, "
    "agent_id TEXT NOT NULL, "
    "turn_digest TEXT NOT NULL, "
    "public_turn_digest TEXT, "
    "request_generation INTEGER NOT NULL, "
    "owner_id TEXT NOT NULL, "
    "stop_requested INTEGER NOT NULL DEFAULT 0, "
    "registered_at TEXT NOT NULL, "
    "heartbeat_at TEXT NOT NULL, "
    "CHECK (request_generation > 0), "
    "CHECK (stop_requested IN (0, 1)))"
)
STOP_UNRESOLVED_INVOCATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS {table} ("
    "generation_id TEXT NOT NULL PRIMARY KEY, "
    "agent_id TEXT NOT NULL, "
    "turn_digest TEXT NOT NULL, "
    "public_turn_digest TEXT, "
    "request_generation INTEGER NOT NULL, "
    "owner_id TEXT NOT NULL, "
    "expired_at TEXT NOT NULL, "
    "CHECK (request_generation > 0))"
)
_EXACT_GENERATION_COLUMN = "request_generation"
_EXACT_GENERATION_CHECK = "request_generation > 0"
_TURN_ID_DOMAIN = b"kestrel:distributed-stop-turn:v1\0"
_PUBLIC_TURN_ID_DOMAIN = b"kestrel:distributed-stop-public-turn:v1\0"
_DEFAULT_POLL_SECONDS = 0.1
_DEFAULT_WAIT_SECONDS = 4.0
_DEFAULT_OWNER_LEASE_SECONDS = STOP_OWNER_LEASE_SECONDS
# Teardown must be bounded. close() runs in the server's shutdown phases, and
# the completion retry loop only consults ``_closing`` on its EXCEPTION path --
# a settle that hangs rather than raises never reaches that check, so an
# unbounded join here is a wedge no signal can break.
_DEFAULT_CLOSE_DRAIN_SECONDS = 10.0
# A wall-clock gap that exceeds the monotonic gap over the same interval by
# this much is a clock discontinuity (#4081): the host slept, which stops the
# monotonic clock and not the database's wall clock, or its wall clock was
# stepped. One second is far above the two clocks' drift between renewals.
_CLOCK_DISCONTINUITY_SECONDS = 1.0
# Why a renewal left an expired row expired (#4081). Each is the whole reason
# a fence names; only a row that meets none of them is revived.
_KEPT_STOP_REQUESTED = "a Stop was requested for it"
_KEPT_UNRESOLVED = "it already has an unresolved record"
_KEPT_NO_MONOTONIC_LEASE = "no monotonic lease of its owner vouched for it"
_KEPT_HEARTBEAT_CHANGED = "its heartbeat changed before it could be revived"
logger = logging.getLogger(__name__)


def _turn_digest(turn_id: str) -> str:
    encoded = turn_id.encode("utf-8")
    return (
        "sha256:"
        + hashlib.sha256(
            _TURN_ID_DOMAIN + len(encoded).to_bytes(4, "big") + encoded
        ).hexdigest()
    )


def _public_turn_digest(turn_id: str) -> str:
    encoded = turn_id.encode("utf-8")
    return (
        "sha256:"
        + hashlib.sha256(
            _PUBLIC_TURN_ID_DOMAIN + len(encoded).to_bytes(4, "big") + encoded
        ).hexdigest()
    )


def _required_identity(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"distributed Stop {field} must be concrete")
    return value


def _required_opaque_identity(value: object, field: str) -> str:
    try:
        return validate_invocation_id(value)
    except ValueError as error:
        raise ValueError(
            f"distributed Stop {field} must be a valid opaque identity"
        ) from error


class StopLegacyRegistrationsError(RuntimeError):
    """A generation ledger predates exact generations and still holds rows.

    Raised by :meth:`DistributedInvocationStore.ensure_schema` instead of
    adopting the table. A registration written before ``request_generation``
    existed has no recorded generation, and no value in the column's domain
    is honest for it: inventing one is exactly the imprecision the column was
    added to remove (``cb5154e2b``). The boot that raises this never registers
    a turn, so nothing runs against the half-shaped ledger; it keeps refusing
    until the rows are gone (#3292).
    """

    def __init__(self, table: str, count: int):
        self.table = table
        self.count = count
        message = (
            f"{table} predates exact Stop generations and still holds {count} "
            "registration(s) with no recorded generation; refusing to adopt "
            "the schema. Those rows were written by pre-release Stop code "
            "(#3292): confirm no owner is live, delete the rows WHERE "
            f"{_EXACT_GENERATION_COLUMN} IS NULL, and start again. No value "
            "can be invented for them."
        )
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class DistributedStopTicket:
    """The exact durable generations selected at Stop linearization."""

    generation_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ClockGaps:
    """How far each clock moved between two readings (#4081)."""

    wall_seconds: float
    monotonic_seconds: float

    @property
    def discontinuity(self) -> bool:
        """Whether the wall clock outran the monotonic clock by a second."""

        return (
            self.wall_seconds - self.monotonic_seconds
            >= _CLOCK_DISCONTINUITY_SECONDS
        )

    def describe(self) -> str:
        text = (
            f"the wall clock moved {self.wall_seconds:+.1f} s and the "
            f"monotonic clock {self.monotonic_seconds:+.1f} s"
        )
        if self.discontinuity:
            text += ": clock discontinuity"
        return text


@dataclass(frozen=True, slots=True)
class _ClockReading:
    """Both clocks, read once by one renewal (#4081).

    ``database_now`` is the Stop database's wall clock, the clock every
    heartbeat is written and judged by. ``monotonic`` is ``time.monotonic()``
    just after it was read: the clock the owner judges its own lease by.
    """

    database_now: datetime
    monotonic: float

    def gaps_since(self, earlier: "_ClockReading") -> _ClockGaps:
        return _ClockGaps(
            wall_seconds=(
                self.database_now - earlier.database_now
            ).total_seconds(),
            monotonic_seconds=self.monotonic - earlier.monotonic,
        )


@dataclass(frozen=True, slots=True)
class _ExpiredGeneration:
    """A row of the owner's that was present but past the lease cutoff.

    ``kept`` says why a renewal did not revive it. It is ``None`` for a read
    that renews nothing, which judges no row for revival.
    """

    generation_id: str
    kept: str | None


@dataclass(frozen=True, slots=True)
class _OwnerRow:
    """One of the owner's durable rows, as one read classified it."""

    generation_id: str
    heartbeat_at: object
    stop_requested: bool
    live: bool


@dataclass(frozen=True, slots=True)
class _OwnerPoll:
    """One heartbeat result for an invocation owner.

    Every row of the owner's is in exactly one state (#4081): LIVE (inside
    the lease, in ``live_generation_ids``, which includes any row this
    renewal revived), EXPIRED (present but past the lease cutoff, in
    ``expired``), or ABSENT (in neither: removed, reaped or never written).
    ``stop_generation_ids`` names the present rows a Stop has marked, live or
    expired. ``clock`` is the renewal's reading of both clocks; a read that
    renews nothing takes none.
    """

    live_generation_ids: tuple[str, ...]
    stop_generation_ids: tuple[str, ...]
    expired: tuple[_ExpiredGeneration, ...] = ()
    revived_generation_ids: tuple[str, ...] = ()
    clock: _ClockReading | None = None

    def expired_generation(self, generation_id: str) -> _ExpiredGeneration | None:
        return next(
            (row for row in self.expired if row.generation_id == generation_id),
            None,
        )


class _RevivalBasis:
    """What a renewal consults before it revives an expired row (#4081).

    A heartbeat is judged by the database's wall clock, the owner's lease by
    the monotonic clock. When the host sleeps the first keeps running and the
    second stops, so a renewal can find its rows past the cutoff while the
    owner renewed them well within its own lease. Such a row is revived only
    while the owner's monotonic lease holds: no generation the registry's
    lease protects was last renewed a lease or more ago (``now - oldest <
    lease``, the registry's own lapse test).

    The registry's loop publishes its owner and that ``oldest`` instant, and
    withdraws them once the owner is fenced; the heartbeat's thread reads them
    inside the renewal transaction. They are one immutable pair swapped under
    a lock, and the thread reads nothing else of the registry's. A published
    instant can lag the registry by one relay interval, which only makes it
    older, so the test errs toward fencing.

    It also keeps the heartbeat's previous clock reading, so a revival names
    how far each clock moved since then. Only the heartbeat's thread uses it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lease: tuple[str, float | None] | None = None
        self._previous_clock: _ClockReading | None = None

    def publish(self, owner_id: str, oldest: float | None) -> None:
        with self._lock:
            self._lease = (owner_id, oldest)

    def withdraw(self) -> None:
        with self._lock:
            self._lease = None

    def kept(self, owner_id: str, lease_seconds: float, now: float) -> str | None:
        """Why the owner's monotonic lease cannot revive a row, or ``None``."""

        with self._lock:
            lease = self._lease
        if lease is None or lease[0] != owner_id or lease[1] is None:
            return _KEPT_NO_MONOTONIC_LEASE
        held = now - lease[1]
        if held >= lease_seconds:
            return (
                "the owner's monotonic lease had lapsed (not renewed for "
                f"{held:.1f} s, lease is {lease_seconds:.1f} s)"
            )
        return None

    def advance(self, reading: _ClockReading) -> _ClockGaps | None:
        """Record ``reading``; return the gaps since the previous one."""

        previous = self._previous_clock
        self._previous_clock = reading
        return None if previous is None else reading.gaps_since(previous)


@dataclass(frozen=True, slots=True)
class _LocalGeneration:
    """One in-process generation and the owner identity that admitted it.

    The owner is recorded per generation because a fenced owner is replaced
    rather than revived (#3337): settlement and turn binding must keep using
    the identity the durable row was written under, while the lease relay
    renews only the current owner's rows.
    """

    agent: object
    turn_id: str
    generation: int
    owner_id: str
    # ``time.monotonic()`` once the durable insert had committed: an owner
    # renewal that started later must have found this row.
    admitted_at: float


@dataclass(frozen=True, slots=True)
class _HeartbeatRestartFailure:
    """A restarted owner heartbeat thread that failed to renew one owner.

    ``launched_at`` is when that thread was started, or its start attempted;
    ``reason`` is the heartbeat's state when it was found to have failed. The
    failure stands through every later restart, until the heartbeat renews
    ``owner_id`` in a renewal that started no earlier (#3987).
    """

    owner_id: str
    launched_at: float
    reason: str


class _TerminalStopDatabase:
    """Private executor for the fixed exact-identity settlement, never exposed."""

    backend_type = "postgres"

    def __init__(self, connection: Any):
        self._connection = connection

    @asynccontextmanager
    async def transaction(self, *, immediate=False):
        async with self._connection.transaction():
            yield

    async def execute(self, query, params=()):
        from kestrel_sovereign.storage.db.placeholder import sqlite_to_postgres

        result = await self._connection.execute(sqlite_to_postgres(query)[0], *params)
        return int(result.rsplit(" ", 1)[-1])

    async def fetchone(self, query, params=()):
        from kestrel_sovereign.storage.db.placeholder import sqlite_to_postgres

        row = await self._connection.fetchrow(sqlite_to_postgres(query)[0], *params)
        return tuple(row.values()) if row is not None else None


async def _settle_stop_on_connection(
    connection, generation_id, owner_id, disposition, abandon_if=None,
):
    """Reuse canonical settlement SQL, with no ordinary work admission."""
    generation_id = _required_identity(generation_id, "generation identity")
    owner_id = _required_identity(owner_id, "owner identity")
    if not isinstance(disposition, RequestCompletionDisposition):
        raise TypeError("distributed Stop settlement disposition must be typed")
    store = DistributedInvocationStore(_TerminalStopDatabase(connection))
    await store._settle_rows(
        generation_id, owner_id, disposition, abandon_if=abandon_if
    )


class DistributedInvocationStore:
    """Portable SQL authority for active invocation ownership."""

    def __init__(self, db: Any):
        self._db = db

    async def ensure_schema(self) -> None:
        # Admission consults acknowledged receipt evidence as well as the
        # in-progress fence, so the paired schema is part of this authority's
        # readiness contract even when constructed outside the server.
        await StopReceiptStore(self._db).ensure_schema()
        async with self._db.migration_lock(_SCHEMA_LOCK):
            await self._db.execute(
                STOP_ACTIVE_INVOCATIONS_DDL.format(
                    table="stop_active_invocations"
                )
            )
            await self._db.execute(
                "CREATE TABLE IF NOT EXISTS stop_invocation_fences ("
                "agent_id TEXT NOT NULL, "
                "turn_digest TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "PRIMARY KEY (agent_id, turn_digest))"
            )
            await self._db.execute(
                STOP_UNRESOLVED_INVOCATIONS_DDL.format(
                    table="stop_unresolved_invocations"
                )
            )
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_stop_active_agent_turn "
                "ON stop_active_invocations(agent_id, turn_digest)"
            )
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_stop_active_owner "
                "ON stop_active_invocations(owner_id, stop_requested)"
            )
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_stop_unresolved_agent_turn "
                "ON stop_unresolved_invocations(agent_id, turn_digest)"
            )
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_stop_unresolved_owner "
                "ON stop_unresolved_invocations(owner_id)"
            )
        # A ledger created before ``request_generation`` (pre-release Stop
        # code, #3292) must reach the canonical shape before anything reads or
        # writes it: ``register()`` names the column on every cognition turn.
        await self._adopt_exact_generation(
            "stop_active_invocations",
            STOP_ACTIVE_INVOCATIONS_DDL,
            lock_name=f"{_SCHEMA_LOCK}:active",
        )
        await self._adopt_exact_generation(
            "stop_unresolved_invocations",
            STOP_UNRESOLVED_INVOCATIONS_DDL,
            lock_name=f"{_SCHEMA_LOCK}:unresolved",
        )
        await self._db.migrate_columns_once(
            "stop_active_invocations",
            (("public_turn_digest", "TEXT"),),
            lock_name=f"{_SCHEMA_LOCK}:active-public-turn",
        )
        await self._db.migrate_columns_once(
            "stop_unresolved_invocations",
            (("public_turn_digest", "TEXT"),),
            lock_name=f"{_SCHEMA_LOCK}:unresolved-public-turn",
        )
        await self._db.ensure_index(
            "idx_stop_active_agent_public_turn",
            "stop_active_invocations",
            "agent_id, public_turn_digest",
            where="public_turn_digest IS NOT NULL",
        )
        await self._db.ensure_index(
            "idx_stop_unresolved_agent_public_turn",
            "stop_unresolved_invocations",
            "agent_id, public_turn_digest",
            where="public_turn_digest IS NOT NULL",
        )

    async def _adopt_exact_generation(
        self, table: str, canonical_ddl: str, *, lock_name: str
    ) -> None:
        """Carry a ledger created before ``request_generation`` to canonical.

        ``cb5154e2b`` put the column in the ``CREATE TABLE`` alone, so a table
        that already existed never gained it, and on such a host every
        ``register()`` fails at its INSERT: no agent can begin a cognition
        turn, while every action-mode scheduled tool still reports success
        (#3292). Adoption takes the #3289 posture: an **empty** legacy ledger
        is carried to the canonical shape; one that still holds rows is
        refused with the reason named, because a registration that never
        recorded its exact generation has no honest value for the column.

        The column is added nullable first (``migrate_columns_once`` is the
        only portable ALTER: SQLite cannot add a NOT NULL column without a
        default, and a default *is* the invented value), which makes a legacy
        row exactly a NULL row. ``ensure_check_constraint`` then converges the
        shape inside one migration transaction: its remediation refuses while
        any NULL row exists and, on PostgreSQL, sets NOT NULL in place (a
        rebuild there discards concurrent writes; on SQLite the rebuild into
        ``canonical_ddl`` supplies NOT NULL itself). A refused host refuses on
        every boot until the rows are gone and registers nothing in between:
        the server does not come up. Both probes are no-ops on a canonical
        ledger, so a fresh host pays two reads per boot and is never rebuilt.
        """
        await self._db.migrate_columns_once(
            table,
            ((_EXACT_GENERATION_COLUMN, "INTEGER"),),
            lock_name=f"{lock_name}-request-generation",
        )

        async def _refuse_unrecorded_generations() -> None:
            unrecorded = await self._db.fetchval(
                f"SELECT COUNT(*) FROM {table} "
                f"WHERE {_EXACT_GENERATION_COLUMN} IS NULL"
            )
            if unrecorded:
                raise StopLegacyRegistrationsError(table, int(unrecorded))
            if self._db.backend_type == "postgres":
                await self._db.execute(
                    f"ALTER TABLE {table} "
                    f"ALTER COLUMN {_EXACT_GENERATION_COLUMN} SET NOT NULL"
                )

        try:
            await self._db.ensure_check_constraint(
                table,
                f"{table}_{_EXACT_GENERATION_COLUMN}_check",
                _EXACT_GENERATION_CHECK,
                canonical_ddl=canonical_ddl,
                remediation=_refuse_unrecorded_generations,
                lock_name=f"{lock_name}-request-generation-check",
            )
        except TransactionError as exc:
            # The migration transaction wraps whatever its block raised. The
            # refusal is a named boot outcome, not a storage fault: surface it
            # as itself so the boot log and any caller can tell the two apart.
            if isinstance(exc.__cause__, StopLegacyRegistrationsError):
                raise exc.__cause__ from exc
            raise

    async def _lock_agent(self, agent_id: str) -> None:
        if getattr(self._db, "backend_type", "") != "postgres":
            return
        await self._db.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
            (f"kestrel:stop:active-agent:{agent_id}",),
        )

    async def agent_has_unsettled_work(self, agent_id: str) -> bool:
        """Report whether any replica still owns or preserves this agent's work."""

        agent_id = _required_identity(agent_id, "agent identity")
        row = await self._db.fetchone(
            "SELECT generation_id FROM stop_active_invocations "
            "WHERE agent_id = ? UNION ALL "
            "SELECT generation_id FROM stop_unresolved_invocations "
            "WHERE agent_id = ? LIMIT 1",
            (agent_id, agent_id),
        )
        return row is not None

    async def register(
        self,
        *,
        generation_id: str,
        agent_id: str,
        turn_id: str,
        owner_id: str,
        request_generation: int,
    ) -> bool:
        """Register before cognition, or refuse an exact fenced turn."""

        generation_id = _required_identity(generation_id, "generation identity")
        agent_id = _required_identity(agent_id, "agent identity")
        turn_id = _required_opaque_identity(turn_id, "turn identity")
        owner_id = _required_identity(owner_id, "owner identity")
        if (
            not isinstance(request_generation, int)
            or isinstance(request_generation, bool)
            or request_generation <= 0
        ):
            raise ValueError(
                "distributed Stop request generation must be a positive integer"
            )
        digest = _turn_digest(turn_id)
        async with self._db.transaction(immediate=True):
            await self._lock_agent(agent_id)
            fenced = await self._db.fetchone(
                "SELECT 1 FROM stop_invocation_fences "
                "WHERE agent_id = ? AND turn_digest = ?",
                (agent_id, digest),
            )
            acknowledged = await self._db.fetchone(
                "SELECT 1 FROM stop_receipts AS receipt "
                "JOIN stop_receipt_outcomes AS outcome "
                "ON outcome.receipt_id = receipt.receipt_id "
                "WHERE receipt.scope = 'turn' "
                "AND receipt.target_agent_id = ? "
                "AND receipt.requested_target = ? "
                "AND outcome.disposition IN ('stopped', 'already_complete') "
                "LIMIT 1",
                (agent_id, opaque_stop_identifier("target", turn_id)),
            )
            if fenced is not None or acknowledged is not None:
                return False
            now_sql = database_now_sql(self._db)
            inserted = await self._db.execute(
                "INSERT INTO stop_active_invocations ("
                "generation_id, agent_id, turn_digest, request_generation, owner_id, "
                "stop_requested, registered_at, heartbeat_at"
                f") VALUES (?, ?, ?, ?, ?, 0, {now_sql}, {now_sql})",
                (
                    generation_id,
                    agent_id,
                    digest,
                    request_generation,
                    owner_id,
                ),
            )
            if inserted != 1:
                raise RuntimeError("distributed Stop registration was not durable")
        return True

    async def bind_public_turn(
        self,
        *,
        generation_id: str,
        owner_id: str,
        agent_id: str,
        turn_id: str,
    ) -> bool:
        """Bind a public turn to one durable generation before cognition."""

        generation_id = _required_identity(generation_id, "generation identity")
        owner_id = _required_identity(owner_id, "owner identity")
        agent_id = _required_identity(agent_id, "agent identity")
        turn_id = _required_opaque_identity(turn_id, "public turn identity")
        digest = _public_turn_digest(turn_id)
        async with self._db.transaction(immediate=True):
            await self._lock_agent(agent_id)
            row = await self._db.fetchone(
                "SELECT public_turn_digest, stop_requested "
                "FROM stop_active_invocations "
                "WHERE generation_id = ? AND owner_id = ? AND agent_id = ?",
                (generation_id, owner_id, agent_id),
            )
            if row is None:
                return False
            if int(row[1]) == 1:
                return False
            if row[0] is not None:
                if str(row[0]) != digest:
                    raise RuntimeError(
                        "distributed Stop generation already has a public turn"
                    )
                return True
            fenced = await self._db.fetchone(
                "SELECT 1 FROM stop_invocation_fences "
                "WHERE agent_id = ? AND turn_digest = ?",
                (agent_id, digest),
            )
            acknowledged = await self._db.fetchone(
                "SELECT 1 FROM stop_receipts AS receipt "
                "JOIN stop_receipt_outcomes AS outcome "
                "ON outcome.receipt_id = receipt.receipt_id "
                "WHERE receipt.scope = 'turn' "
                "AND receipt.target_agent_id = ? "
                "AND receipt.requested_target = ? "
                "AND outcome.disposition IN ('stopped', 'already_complete') "
                "LIMIT 1",
                (
                    agent_id,
                    opaque_stop_identifier("public_turn_target", turn_id),
                ),
            )
            if fenced is not None or acknowledged is not None:
                return False
            conflict = await self._db.fetchone(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE agent_id = ? AND public_turn_digest = ? "
                "UNION ALL "
                "SELECT generation_id FROM stop_unresolved_invocations "
                "WHERE agent_id = ? AND public_turn_digest = ? LIMIT 1",
                (agent_id, digest, agent_id, digest),
            )
            if conflict is not None and str(conflict[0]) != generation_id:
                raise RuntimeError(
                    "distributed Stop public turn has multiple generations"
                )
            changed = await self._db.execute(
                "UPDATE stop_active_invocations SET public_turn_digest = ? "
                "WHERE generation_id = ? AND owner_id = ? AND agent_id = ? "
                "AND public_turn_digest IS NULL",
                (digest, generation_id, owner_id, agent_id),
            )
            if changed != 1:
                raise RuntimeError(
                    "distributed Stop public-turn binding changed inside its lock"
                )
        return True

    async def settle(
        self,
        generation_id: str,
        owner_id: str,
        disposition: RequestCompletionDisposition,
        *,
        abandon_if: Callable[[], bool] | None = None,
    ) -> None:
        """Apply the only valid terminal transition for one generation.

        A generation may disappear from shared authority only when its owner
        observed completion.  ``ABANDONED`` means the terminal state is
        unknown, so it is moved to the unresolved ledger instead.  This is the
        lifecycle invariant used by local cleanup and remote Stop results.

        ``abandon_if`` is asked once the settlement holds its transaction's
        database custody, immediately before any row is deleted. When it
        answers true, a ``COMPLETED`` settlement is recorded ``ABANDONED``:
        a settlement that queued behind another writer then reflects what
        became true while it waited, not what was true when it was decided.
        It must not await or touch the database.
        """

        generation_id = _required_identity(generation_id, "generation identity")
        owner_id = _required_identity(owner_id, "owner identity")
        if not isinstance(disposition, RequestCompletionDisposition):
            raise TypeError("distributed Stop settlement disposition must be typed")
        from kestrel_sovereign.execution_custody import current_execution_custody
        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        backend = getattr(self._db, "backend", None)
        if isinstance(backend, PostgresBackend) and current_execution_custody(backend):
            await backend.settle_stop_invocation(
                generation_id, owner_id, disposition, abandon_if=abandon_if
            )
            return
        await self._settle_rows(
            generation_id, owner_id, disposition, abandon_if=abandon_if
        )

    async def _settle_rows(
        self,
        generation_id: str,
        owner_id: str,
        disposition: RequestCompletionDisposition,
        *,
        abandon_if: Callable[[], bool] | None = None,
    ) -> None:
        async with self._db.transaction(immediate=True):
            row = await self._db.fetchone(
                "SELECT agent_id FROM stop_active_invocations "
                "WHERE generation_id = ? AND owner_id = ? "
                "UNION ALL "
                "SELECT agent_id FROM stop_unresolved_invocations "
                "WHERE generation_id = ? AND owner_id = ?",
                (generation_id, owner_id, generation_id, owner_id),
            )
            if row is None:
                return
            agent_id = _required_identity(row[0], "stored agent identity")
            await self._lock_agent(agent_id)
            active = await self._db.fetchone(
                "SELECT agent_id FROM stop_active_invocations "
                "WHERE generation_id = ? AND owner_id = ?",
                (generation_id, owner_id),
            )
            unresolved = await self._db.fetchone(
                "SELECT agent_id FROM stop_unresolved_invocations "
                "WHERE generation_id = ? AND owner_id = ?",
                (generation_id, owner_id),
            )
            if active is not None and unresolved is not None:
                raise RuntimeError(
                    "distributed Stop generation exists in multiple lifecycle states"
                )
            if (
                disposition is RequestCompletionDisposition.COMPLETED
                and abandon_if is not None
                and abandon_if()
            ):
                disposition = RequestCompletionDisposition.ABANDONED
            if disposition is RequestCompletionDisposition.ABANDONED:
                if unresolved is not None:
                    return
                if active is None:
                    return
                now_sql = database_now_sql(self._db)
                inserted = await self._db.execute(
                    "INSERT INTO stop_unresolved_invocations ("
                    "generation_id, agent_id, turn_digest, public_turn_digest, "
                    "request_generation, owner_id, expired_at) "
                    "SELECT generation_id, agent_id, turn_digest, "
                    "public_turn_digest, request_generation, owner_id, "
                    f"{now_sql} FROM stop_active_invocations "
                    "WHERE generation_id = ? AND owner_id = ?",
                    (generation_id, owner_id),
                )
                deleted = await self._db.execute(
                    "DELETE FROM stop_active_invocations "
                    "WHERE generation_id = ? AND owner_id = ?",
                    (generation_id, owner_id),
                )
                if inserted != 1 or deleted != 1:
                    raise RuntimeError(
                        "distributed Stop abandonment changed inside its agent lock"
                    )
                return
            deleted_active = await self._db.execute(
                "DELETE FROM stop_active_invocations "
                "WHERE generation_id = ? AND owner_id = ?",
                (generation_id, owner_id),
            )
            deleted_unresolved = await self._db.execute(
                "DELETE FROM stop_unresolved_invocations "
                "WHERE generation_id = ? AND owner_id = ?",
                (generation_id, owner_id),
            )
            if deleted_active + deleted_unresolved != 1:
                raise RuntimeError(
                    "distributed Stop completion changed inside its agent lock"
                )

    async def complete(self, generation_id: str, owner_id: str) -> None:
        """Record an owner-observed terminal completion."""

        await self.settle(
            generation_id,
            owner_id,
            RequestCompletionDisposition.COMPLETED,
        )

    async def abandon(self, generation_id: str, owner_id: str) -> None:
        """Preserve a generation whose terminal outcome is indeterminate."""

        await self.settle(
            generation_id,
            owner_id,
            RequestCompletionDisposition.ABANDONED,
        )

    async def mark_turn(
        self,
        agent_id: str,
        turn_id: str,
    ) -> DistributedStopTicket:
        """Fence one request address and mark all of its live deliveries."""

        agent_id = _required_identity(agent_id, "agent identity")
        turn_id = _required_opaque_identity(turn_id, "turn identity")
        digest = _turn_digest(turn_id)
        async with self._db.transaction(immediate=True):
            await self._lock_agent(agent_id)
            now_sql = database_now_sql(self._db)
            await self._db.execute(
                "INSERT INTO stop_invocation_fences "
                "(agent_id, turn_digest, created_at) "
                f"SELECT ?, ?, {now_sql} WHERE NOT EXISTS ("
                "SELECT 1 FROM stop_invocation_fences "
                "WHERE agent_id = ? AND turn_digest = ?)",
                (agent_id, digest, agent_id, digest),
            )
            rows = await self._db.fetchall(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE agent_id = ? AND turn_digest = ? "
                "UNION ALL "
                "SELECT generation_id FROM stop_unresolved_invocations "
                "WHERE agent_id = ? AND turn_digest = ? "
                "ORDER BY generation_id",
                (agent_id, digest, agent_id, digest),
            )
            generation_ids = tuple(str(row[0]) for row in rows)
            if generation_ids:
                changed = await self._db.execute(
                    "UPDATE stop_active_invocations SET stop_requested = 1 "
                    "WHERE agent_id = ? AND turn_digest = ?",
                    (agent_id, digest),
                )
                active_count = await self._db.fetchone(
                    "SELECT COUNT(*) FROM stop_active_invocations "
                    "WHERE agent_id = ? AND turn_digest = ?",
                    (agent_id, digest),
                )
                expected_changed = int(active_count[0]) if active_count else 0
                if changed != expected_changed:
                    raise RuntimeError(
                        "distributed Stop turn inventory changed inside its lock"
                    )
        return DistributedStopTicket(generation_ids)

    async def mark_public_turn(
        self,
        agent_id: str,
        turn_id: str,
    ) -> DistributedStopTicket:
        """Fence a public turn and mark its one durable UUID generation."""

        agent_id = _required_identity(agent_id, "agent identity")
        turn_id = _required_opaque_identity(turn_id, "public turn identity")
        digest = _public_turn_digest(turn_id)
        async with self._db.transaction(immediate=True):
            await self._lock_agent(agent_id)
            now_sql = database_now_sql(self._db)
            await self._db.execute(
                "INSERT INTO stop_invocation_fences "
                "(agent_id, turn_digest, created_at) "
                f"SELECT ?, ?, {now_sql} WHERE NOT EXISTS ("
                "SELECT 1 FROM stop_invocation_fences "
                "WHERE agent_id = ? AND turn_digest = ?)",
                (agent_id, digest, agent_id, digest),
            )
            rows = await self._db.fetchall(
                "SELECT generation_id, 1 AS active "
                "FROM stop_active_invocations "
                "WHERE agent_id = ? AND public_turn_digest = ? "
                "UNION ALL "
                "SELECT generation_id, 0 AS active "
                "FROM stop_unresolved_invocations "
                "WHERE agent_id = ? AND public_turn_digest = ? "
                "ORDER BY generation_id",
                (agent_id, digest, agent_id, digest),
            )
            if len(rows) > 1:
                raise RuntimeError(
                    "distributed Stop public turn resolved to multiple generations"
                )
            generation_ids = tuple(str(row[0]) for row in rows)
            if rows and int(rows[0][1]) == 1:
                changed = await self._db.execute(
                    "UPDATE stop_active_invocations SET stop_requested = 1 "
                    "WHERE generation_id = ? AND agent_id = ? "
                    "AND public_turn_digest = ?",
                    (generation_ids[0], agent_id, digest),
                )
                if changed != 1:
                    raise RuntimeError(
                        "distributed Stop public turn changed inside its lock"
                    )
        return DistributedStopTicket(generation_ids)

    async def mark_agent(self, agent_id: str) -> DistributedStopTicket:
        """Mark the agent's current work; later units are outside this Stop."""

        agent_id = _required_identity(agent_id, "agent identity")
        async with self._db.transaction(immediate=True):
            await self._lock_agent(agent_id)
            rows = await self._db.fetchall(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE agent_id = ? "
                "UNION ALL "
                "SELECT generation_id FROM stop_unresolved_invocations "
                "WHERE agent_id = ? ORDER BY generation_id",
                (agent_id, agent_id),
            )
            generation_ids = tuple(str(row[0]) for row in rows)
            if generation_ids:
                changed = await self._db.execute(
                    "UPDATE stop_active_invocations SET stop_requested = 1 "
                    "WHERE agent_id = ?",
                    (agent_id,),
                )
                active_count = await self._db.fetchone(
                    "SELECT COUNT(*) FROM stop_active_invocations "
                    "WHERE agent_id = ?",
                    (agent_id,),
                )
                expected_changed = int(active_count[0]) if active_count else 0
                if changed != expected_changed:
                    raise RuntimeError(
                        "distributed Stop agent inventory changed inside its lock"
                    )
        return DistributedStopTicket(generation_ids)

    async def poll_owner(
        self,
        owner_id: str,
        *,
        lease_seconds: float,
        phase: PhaseReporter | None = None,
        revival: _RevivalBasis | None = None,
    ) -> _OwnerPoll:
        """Renew an owner's live rows and return its exact durable inventory.

        Each of the owner's rows is read once, locked, and sorted into LIVE,
        EXPIRED or ABSENT (#4081). A live row is renewed. An expired row is
        revived only when ``revival`` vouches that the owner's monotonic lease
        still holds, no Stop has marked it, and it has no unresolved record;
        the revival is a compare-and-swap on the heartbeat this renewal read.
        Anything else is left expired, and the registry fences: a process that
        resumes after its own lease lapsed must self-fence and start a new
        owner rather than reclaim work another replica may already have
        reaped. Without ``revival`` nothing is revived.

        The renewal reads the database's wall clock once and records it, with
        the monotonic clock, on the result. A revival logs one warning naming
        how far each clock moved since ``revival``'s previous reading.

        The registry calls this only from its owner heartbeat, on that
        heartbeat's own thread and connection (#3889). ``phase`` is told each
        phase of the renewal as it enters it (#4081): on SQLite
        ``slot_wait`` until ``BEGIN IMMEDIATE`` returns, then ``write``,
        ``inventory`` and ``commit``; on PostgreSQL ``open`` until the
        transaction holds a connection, then ``write``, where a wait for a
        row lock falls, ``inventory`` and ``commit``.
        """

        owner_id = _required_identity(owner_id, "owner identity")
        if lease_seconds <= 0:
            raise ValueError("distributed Stop owner lease must be positive")
        # The heartbeat is stoppable between renewals, not inside an accepted
        # renewal's native COMMIT acknowledgement. Retain this finite original
        # transaction until physical settlement, then propagate caller Stop.
        task = create_owned_task(
            self._poll_owner_transaction(
                owner_id, lease_seconds=lease_seconds, phase=phase,
                revival=revival,
            ),
            name=f"distributed-stop-owner-poll:{owner_id}",
        )
        return raise_owned_outcome(await await_owned_task(task),
            operation="distributed Stop owner renewal")

    async def _poll_owner_transaction(
        self,
        owner_id: str,
        *,
        lease_seconds: float,
        phase: PhaseReporter | None,
        revival: _RevivalBasis | None,
    ) -> _OwnerPoll:
        def enter(name: str) -> None:
            if phase is not None:
                phase(name)

        # Every SQLite transaction waits for the writer slot in BEGIN
        # IMMEDIATE, on a connection the heartbeat opened. A PostgreSQL
        # transaction first acquires a pool connection, which the heartbeat's
        # pool establishes only when asked for one; its BEGIN takes no lock,
        # so its wait is the locking read's, for a row lock.
        if database_backend_type(self._db) == "sqlite":
            enter(PHASE_SLOT_WAIT)
        else:
            enter(PHASE_OPEN)
        async with self._db.transaction(immediate=True):
            enter(PHASE_WRITE)
            rows = await self._owner_rows(
                owner_id, lease_seconds=lease_seconds, lock=True
            )
            reading = _ClockReading(
                await database_clock(self._db), time.monotonic()
            )
            # Every heartbeat this renewal writes is that one reading, so its
            # inventory below judges them at the instant they were written.
            now_text = database_timestamp_text(self._db, reading.database_now)
            live = tuple(row.generation_id for row in rows if row.live)
            if live:
                placeholders = ", ".join("?" for _ in live)
                renewed = await self._db.execute(
                    "UPDATE stop_active_invocations SET heartbeat_at = ? "
                    f"WHERE owner_id = ? AND generation_id IN ({placeholders})",
                    (now_text, owner_id, *live),
                )
                if renewed != len(live):
                    raise RuntimeError(
                        "distributed Stop owner rows changed inside their lock"
                    )
            revived, kept = await self._revive_expired(
                owner_id,
                tuple(row for row in rows if not row.live),
                lease_seconds=lease_seconds,
                revival=revival,
                now_text=now_text,
            )
            enter(PHASE_INVENTORY)
            poll = await self._owner_inventory(
                owner_id,
                lease_seconds=lease_seconds,
                revived=revived,
                kept=kept,
                clock=reading,
            )
            # The transaction commits as this block exits.
            enter(PHASE_COMMIT)
        if revival is not None:
            gaps = revival.advance(reading)
            if poll.revived_generation_ids:
                clocks = (
                    "The heartbeat had no earlier clock reading, so the "
                    "clocks' gaps are unknown."
                    if gaps is None
                    else f"Since the heartbeat's previous renewal {gaps.describe()}."
                )
                logger.warning(
                    "Distributed Stop owner lease revived %d expired "
                    "generation(s): their heartbeat was past the lease by the "
                    "database's wall clock while the owner's monotonic lease "
                    "held. %s",
                    len(poll.revived_generation_ids),
                    clocks,
                )
        return poll

    async def _revive_expired(
        self,
        owner_id: str,
        expired: tuple[_OwnerRow, ...],
        *,
        lease_seconds: float,
        revival: _RevivalBasis | None,
        now_text: str,
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        """Revive the expired rows that may be; say why each other one may not.

        Runs inside the renewal transaction, after the owner's rows were read
        and locked; a revived row's heartbeat is ``now_text``, the renewal's
        clock reading. Returns the revived generations and, for each other
        expired row, why it was kept expired.
        """

        kept: dict[str, str] = {}
        candidates: list[_OwnerRow] = []
        for row in expired:
            if row.stop_requested:
                kept[row.generation_id] = _KEPT_STOP_REQUESTED
            else:
                candidates.append(row)
        if not candidates:
            return (), kept
        placeholders = ", ".join("?" for _ in candidates)
        unresolved = {
            str(row[0])
            for row in await self._db.fetchall(
                "SELECT generation_id FROM stop_unresolved_invocations "
                f"WHERE generation_id IN ({placeholders})",
                tuple(row.generation_id for row in candidates),
            )
        }
        lease_kept = (
            _KEPT_NO_MONOTONIC_LEASE
            if revival is None
            else revival.kept(owner_id, float(lease_seconds), time.monotonic())
        )
        revived: list[str] = []
        for row in candidates:
            if row.generation_id in unresolved:
                kept[row.generation_id] = _KEPT_UNRESOLVED
                continue
            if lease_kept is not None:
                kept[row.generation_id] = lease_kept
                continue
            changed = await self._db.execute(
                "UPDATE stop_active_invocations SET heartbeat_at = ? "
                "WHERE generation_id = ? AND owner_id = ? AND heartbeat_at = ?",
                (now_text, row.generation_id, owner_id, row.heartbeat_at),
            )
            if changed == 1:
                revived.append(row.generation_id)
            elif changed == 0:
                kept[row.generation_id] = _KEPT_HEARTBEAT_CHANGED
            else:
                raise RuntimeError(
                    "distributed Stop owner revival changed multiple rows"
                )
        return tuple(revived), kept

    async def read_owner(
        self,
        owner_id: str,
        *,
        lease_seconds: float,
    ) -> _OwnerPoll:
        """Return an owner's classified inventory without renewing its lease.

        Only the owner heartbeat renews (#3889). A read on the server's loop
        can confirm a generation before cognition, never extend its lease or
        revive a row: it reports expired rows without judging them for revival.
        """

        owner_id = _required_identity(owner_id, "owner identity")
        if lease_seconds <= 0:
            raise ValueError("distributed Stop owner lease must be positive")
        return await self._owner_inventory(owner_id, lease_seconds=lease_seconds)

    async def _owner_rows(
        self,
        owner_id: str,
        *,
        lease_seconds: float,
        lock: bool,
        now: datetime | None = None,
    ) -> tuple[_OwnerRow, ...]:
        """Every row of the owner's, each classified against the lease cutoff.

        ``lock`` takes each row's lock on PostgreSQL, so nothing can change
        the rows until the transaction ends; a SQLite transaction already
        holds the writer slot. The cutoff is a lease before ``now``, a reading
        of the database clock, when one is given, and otherwise before the
        statement's own clock.
        """

        if now is None:
            cutoff_sql, cutoff_args = database_lease_cutoff_sql(
                self._db, float(lease_seconds)
            )
        else:
            cutoff_sql = "?"
            cutoff_args = (
                database_lease_cutoff_text(self._db, now, float(lease_seconds)),
            )
        lock_clause = (
            " FOR UPDATE"
            if lock and database_backend_type(self._db) == "postgres"
            else ""
        )
        rows = await self._db.fetchall(
            "SELECT generation_id, heartbeat_at, stop_requested, "
            f"CASE WHEN heartbeat_at > {cutoff_sql} THEN 1 ELSE 0 END "
            "FROM stop_active_invocations WHERE owner_id = ? "
            f"ORDER BY generation_id{lock_clause}",
            (*cutoff_args, owner_id),
        )
        return tuple(
            _OwnerRow(
                generation_id=str(row[0]),
                heartbeat_at=row[1],
                stop_requested=int(row[2]) == 1,
                live=int(row[3]) == 1,
            )
            for row in rows
        )

    async def _owner_inventory(
        self,
        owner_id: str,
        *,
        lease_seconds: float,
        revived: tuple[str, ...] = (),
        kept: dict[str, str] | None = None,
        clock: _ClockReading | None = None,
    ) -> _OwnerPoll:
        """The owner's rows as the renewal left them, or as they are now.

        A renewal passes its own clock reading, so the rows it renewed or
        revived are judged at the instant it read and are live, however long
        the host paused between its writes and this read (#4081).
        """

        rows = await self._owner_rows(
            owner_id,
            lease_seconds=lease_seconds,
            lock=False,
            now=None if clock is None else clock.database_now,
        )
        live = tuple(row.generation_id for row in rows if row.live)
        kept = kept or {}
        return _OwnerPoll(
            live_generation_ids=live,
            stop_generation_ids=tuple(
                row.generation_id for row in rows if row.stop_requested
            ),
            expired=tuple(
                _ExpiredGeneration(row.generation_id, kept.get(row.generation_id))
                for row in rows
                if not row.live
            ),
            revived_generation_ids=tuple(
                generation_id for generation_id in revived if generation_id in live
            ),
            clock=clock,
        )

    async def reap_expired(
        self,
        generation_ids: tuple[str, ...],
        *,
        lease_seconds: float,
    ) -> tuple[str, ...]:
        """CAS-retire expired owners while preserving indeterminate work."""

        if not generation_ids:
            return ()
        if lease_seconds <= 0:
            raise ValueError("distributed Stop owner lease must be positive")
        placeholders = ", ".join("?" for _ in generation_ids)
        cutoff_sql, cutoff_args = database_lease_cutoff_sql(
            self._db, float(lease_seconds)
        )
        reaped: list[str] = []
        async with self._db.transaction(immediate=True):
            rows = await self._db.fetchall(
                "SELECT generation_id, agent_id, heartbeat_at "
                "FROM stop_active_invocations "
                f"WHERE generation_id IN ({placeholders}) "
                f"AND heartbeat_at <= {cutoff_sql} ORDER BY generation_id",
                (*generation_ids, *cutoff_args),
            )
            for agent_id in sorted({str(row[1]) for row in rows}):
                await self._lock_agent(
                    _required_identity(agent_id, "stored agent identity")
                )
            for generation_id, _agent_id, observed_heartbeat in rows:
                if await self._retire_expired_generation(
                    str(generation_id),
                    observed_heartbeat,
                    lease_seconds=lease_seconds,
                ):
                    reaped.append(str(generation_id))
        return tuple(reaped)

    async def _retire_expired_generation(
        self,
        generation_id: str,
        observed_heartbeat: object,
        *,
        lease_seconds: float,
    ) -> bool:
        """Move one generation to the unresolved ledger if it is still expired.

        Runs inside :meth:`reap_expired`'s transaction, holding the agent's
        lock. ``observed_heartbeat`` is the heartbeat that transaction read:
        both statements are conditioned on it, so a renewal that won the race
        -- including one that revived the row (#4081) -- makes this a no-op
        instead of retiring a live owner from a stale read. On PostgreSQL the
        row is locked first, so a revival cannot commit between the two.
        """

        if database_backend_type(self._db) == "postgres":
            await self._db.fetchall(
                "SELECT generation_id FROM stop_active_invocations "
                "WHERE generation_id = ? FOR UPDATE",
                (generation_id,),
            )
        cutoff_sql, cutoff_args = database_lease_cutoff_sql(
            self._db, float(lease_seconds)
        )
        now_sql = database_now_sql(self._db)
        changed = await self._db.execute(
            "INSERT INTO stop_unresolved_invocations ("
            "generation_id, agent_id, turn_digest, public_turn_digest, "
            "request_generation, owner_id, expired_at) "
            "SELECT generation_id, agent_id, turn_digest, "
            "public_turn_digest, request_generation, owner_id, "
            f"{now_sql} FROM stop_active_invocations "
            "WHERE generation_id = ? AND heartbeat_at = ? "
            f"AND heartbeat_at <= {cutoff_sql} "
            "AND NOT EXISTS (SELECT 1 FROM stop_unresolved_invocations "
            "WHERE generation_id = ?)",
            (
                generation_id,
                observed_heartbeat,
                *cutoff_args,
                generation_id,
            ),
        )
        if changed == 0:
            return False
        if changed != 1:
            raise RuntimeError(
                "distributed Stop stale-owner reap changed multiple rows"
            )
        deleted = await self._db.execute(
            "DELETE FROM stop_active_invocations "
            "WHERE generation_id = ? AND heartbeat_at = ?",
            (generation_id, observed_heartbeat),
        )
        if deleted != 1:
            raise RuntimeError(
                "distributed Stop expired-owner retirement lost its row"
            )
        return True

    async def remaining(
        self,
        generation_ids: tuple[str, ...],
    ) -> tuple[tuple[str, str], ...]:
        """Return selected live or unresolved generations and their timestamps."""

        if not generation_ids:
            return ()
        placeholders = ", ".join("?" for _ in generation_ids)
        rows = await self._db.fetchall(
            "SELECT generation_id, heartbeat_at FROM stop_active_invocations "
            f"WHERE generation_id IN ({placeholders}) "
            "UNION ALL "
            "SELECT generation_id, expired_at FROM stop_unresolved_invocations "
            f"WHERE generation_id IN ({placeholders}) ORDER BY generation_id",
            (*generation_ids, *generation_ids),
        )
        return tuple((str(row[0]), str(row[1])) for row in rows)

    async def abandon_owner(self, owner_id: str) -> None:
        """Preserve every unsettled generation when an owner exits."""

        owner_id = _required_identity(owner_id, "owner identity")
        rows = await self._db.fetchall(
            "SELECT generation_id FROM stop_active_invocations "
            "WHERE owner_id = ? ORDER BY generation_id",
            (owner_id,),
        )
        for row in rows:
            await self.abandon(str(row[0]), owner_id)


def _registry_control_boundary(function):
    @wraps(function)
    async def guarded(self, *args, **kwargs):
        self._require_terminal_control()
        try:
            result = await function(self, *args, **kwargs)
        except BaseException as error:
            self._retain_terminal_control(error)
            raise
        self._require_terminal_control()
        return result
    return guarded


class DistributedInvocationRegistry:
    """One process's live map and relay for shared Stop requests.

    The owner lease is renewed only by :class:`OwnerHeartbeat`, on a thread
    and connection of its own, never by this registry's event loop (#3889).
    The relay folds each renewal into the lease on the loop and delivers the
    Stop marks it carried. So a synchronous stall in one agent's turn delays
    Stop delivery until the loop runs again, but it does not let the lease
    lapse or cancel another agent's turn. Each generation's lease is tracked
    from the earliest instant its durable heartbeat is known to cover: its own
    insert, then every renewal that found it live.

    Owner lease loss fences the owner's in-flight generations immediately; it
    is never a permanent state of the process (#3337). The fenced owner
    identity is retired, and ownership for new work is re-established under a
    fresh owner identity and epoch, so a stale lease can never be revived. If
    re-establishment fails, the registry stays fenced and reports why through
    :attr:`owner_fence_reason` until a later attempt succeeds. Once a
    restarted heartbeat has failed to renew the current owner, the registry
    admits nothing under it and reports it the same way, through every later
    restart, until the heartbeat renews that owner (#3987).
    """

    def __init__(
        self,
        store: DistributedInvocationStore,
        *,
        poll_seconds: float = _DEFAULT_POLL_SECONDS,
        owner_lease_seconds: float = _DEFAULT_OWNER_LEASE_SECONDS,
    ) -> None:
        if not isinstance(store, DistributedInvocationStore):
            raise TypeError("distributed Stop registry requires its typed store")
        if poll_seconds <= 0:
            raise ValueError("distributed Stop poll interval must be positive")
        if owner_lease_seconds <= poll_seconds:
            raise ValueError(
                "distributed Stop owner lease must exceed its poll interval"
            )
        self._store = store
        # This shared service owns its original host/storage lifetime, not
        # every tenant/turn scope a caller subsequently brings to an API.
        self._runtime_custody = current_execution_custody(store._db.backend)
        self._owner_id = uuid4().hex
        self._owner_epoch = 1
        self._poll_seconds = float(poll_seconds)
        self._owner_lease_seconds = float(owner_lease_seconds)
        self._active: dict[str, _LocalGeneration] = {}
        self._by_local_generation: dict[tuple[int, str, int], str] = {}
        self._registration_lock = asyncio.Lock()
        self._registration_tasks: set[asyncio.Task[bool]] = set()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._cleanup_keys: set[tuple[int, str, int]] = set()
        self._completing_generation_ids: set[str] = set()
        self._relay_task: asyncio.Task[None] | None = None
        self._closing = False
        self._lease_lost = False
        self._fence_reason: str | None = None
        self._reacquisition_failure: str | None = None
        self._next_relay_reacquisition_at: float | None = None
        # Per generation, a ``time.monotonic()`` instant no later than its
        # durable heartbeat: the lease covers it for one lease after this.
        self._renewed_at: dict[str, float] = {}
        self._heartbeat: OwnerHeartbeat | None = None
        self._observed_renewal: OwnerRenewal | None = None
        # ``time.monotonic()`` when the heartbeat was last observed, so a
        # fence reports how long the registry had not looked (#4081).
        self._observed_at: float | None = None
        # The owner's monotonic lease, published for the heartbeat's thread so
        # a renewal can revive a row only while that lease holds (#4081).
        self._revival = _RevivalBasis()
        # The two newest renewals' clock readings the registry observed, and
        # the gaps between them, which every fence reason names (#4081).
        self._clock_renewal: OwnerRenewal | None = None
        self._clock_reading: _ClockReading | None = None
        self._clock_gaps: _ClockGaps | None = None
        # The heartbeat thread (by launch count) whose exit was reported.
        self._reported_heartbeat_exit = 0
        # A restarted heartbeat's failure to renew the current owner, kept
        # past later restarts until the heartbeat renews that owner (#3987).
        self._heartbeat_restart_failure: _HeartbeatRestartFailure | None = None
        # The identity a fenced registry will adopt once the heartbeat has
        # renewed it in time, and when the heartbeat was pointed at it.
        self._candidate_owner_id: str | None = None
        self._candidate_since: float | None = None
        self._terminal_control: BaseException | None = None

    def _retain_terminal_control(self, error: BaseException) -> None:
        if is_execution_control_error(error):
            denied = execution_denial_scopes(error)
            if (denied is not None and not execution_cleanup_debts(error)
                    and all(scope not in self._runtime_custody for scope in denied)):
                # Pure external-scope refusal remains on the original caller
                # receipt. It grants no work and cannot retire a healthy
                # process-wide Stop owner or another tenant's generations.
                # Unscoped denial, native retirement debt, commit uncertainty
                # and loss of this service's original custody still fail closed.
                return
            self._terminal_control = execution_terminal_error(self._terminal_control, error)
            self._fail_closed_owner("original execution control retained by Stop settlement")

    def _require_terminal_control(self) -> None:
        if self._terminal_control is not None:
            raise self._terminal_control

    def start(self) -> None:
        self._require_terminal_control()
        if self._heartbeat is None:
            lease_seconds = self._owner_lease_seconds
            revival = self._revival

            async def renew(database, owner_id: str) -> _OwnerPoll:
                return await DistributedInvocationStore(database).poll_owner(
                    owner_id,
                    lease_seconds=lease_seconds,
                    phase=heartbeat.enter_phase,
                    revival=revival,
                )

            heartbeat = OwnerHeartbeat(
                independent_database_opener(self._store._db),
                renew,
                interval_seconds=self._poll_seconds,
                lease_seconds=lease_seconds,
            )
            heartbeat.start(
                self._candidate_owner_id if self._lease_lost else self._owner_id
            )
            self._heartbeat = heartbeat
        if self._relay_task is None:
            self._relay_task = asyncio.create_task(
                self._relay(), name="distributed-stop-relay"
            )

    def attach(self, agent: object) -> None:
        self._require_terminal_control()
        if self._closing:
            raise RuntimeError("distributed Stop registry is closing")
        if self._lease_lost:
            raise RuntimeError("distributed Stop owner lease was lost")
        agent.__dict__["_distributed_invocation_registry"] = self

    @property
    def owner_lifecycle_status(self) -> str:
        """Health-facing status of this process's current owner lease.

        ``self_fenced`` while the lease is lost, and from a restarted owner
        heartbeat's failure to renew the current owner until the heartbeat
        renews it (#3987): admissions are refused then too, though nothing is
        held to fence.
        """

        if self._lease_lost:
            return "self_fenced"
        if self._heartbeat_unavailable(time.monotonic()) is not None:
            return "self_fenced"
        return "healthy"

    @property
    def owner_epoch(self) -> int:
        """Monotonic count of owner identities this registry has held."""

        return self._owner_epoch

    @property
    def owner_fence_reason(self) -> str | None:
        """Why the registry is fenced now, or ``None`` while it can admit.

        Names both the lease loss and, once one was attempted, why ownership
        could not yet be re-established. An owner whose restarted heartbeat
        failed to renew it is named with the heartbeat's state, until the
        heartbeat renews it, through any restart in between.
        """

        if not self._lease_lost:
            unavailable = self._heartbeat_unavailable(time.monotonic())
            if unavailable is None:
                return None
            return (
                f"epoch {self._owner_epoch}: the owner heartbeat was restarted "
                f"and has not renewed the owner lease: {unavailable}"
            )
        reason = self._fence_reason or "owner lease lost"
        if self._reacquisition_failure is None:
            return f"epoch {self._owner_epoch}: {reason}"
        return (
            f"epoch {self._owner_epoch}: {reason}; re-establishment failed: "
            f"{self._reacquisition_failure}"
        )

    def _lease_owned_generation_ids(self) -> tuple[str, ...]:
        """Generations the current owner's lease must keep renewed."""

        owner_id = self._owner_id
        return tuple(
            generation_id
            for generation_id, target in self._active.items()
            if target.owner_id == owner_id
            and generation_id not in self._completing_generation_ids
        )

    @staticmethod
    def _agent_id(agent: object) -> str:
        agent_id = getattr(agent, "agent_id", None)
        return (
            agent_id
            if isinstance(agent_id, str) and agent_id.strip()
            else "local-agent"
        )

    def _observe_owner_heartbeat(self) -> None:
        """Fold the heartbeat's newest successful renewal into the lease, or fence.

        Runs on the registry's loop: from the relay every poll interval, and
        before each admission decision, so the first decision after a stall
        reads the renewals the heartbeat made while the loop was blocked
        rather than a lease that only looks expired. It reads the newest
        successful renewal, never merely the newest attempt: a failed attempt
        just before the loop resumed does not hide the renewals made during
        the stall.

        A generation committed before a renewal started must be in that
        renewal's inventory, unless it has since begun completion; otherwise
        its durable row expired or was removed. A generation in the inventory
        was renewed no earlier than the renewal started. Then every generation
        the current owner holds must have been renewed within one lease.
        Before any of that, a renewal's execution control is held and fences.

        Those inventory facts are applied on every observation, including to
        a renewal already observed: a generation whose admission was waiting
        for its insert's reply when that renewal was folded in is published
        afterwards, and the renewal still renewed its row. Only the renewal's
        Stop marks are delivered once.

        Every run records when it ended, whatever it found, so a fence names
        how long the registry had gone without observing the heartbeat: a
        lapse noticed late means the loop did not observe either (#4081).
        """

        try:
            self._heartbeat_attempt()
            if self._lease_lost:
                return
            if (
                self._heartbeat_restart_failure is not None
                and self._standing_restart_failure() is None
            ):
                self._heartbeat_restart_failure = None
            owner_id = self._owner_id
            heartbeat = self._heartbeat
            renewal = heartbeat.latest_renewed() if heartbeat is not None else None
            if renewal is not None:
                self._fold_clock_reading(renewal)
            if renewal is not None and renewal.owner_id == owner_id:
                unobserved = renewal is not self._observed_renewal
                self._observed_renewal = renewal
                live = set(renewal.poll.live_generation_ids)
                lease_owned = self._lease_owned_generation_ids()
                lost = tuple(
                    generation_id
                    for generation_id in lease_owned
                    if generation_id not in live
                    and self._active[generation_id].admitted_at < renewal.started
                )
                for generation_id in lease_owned:
                    if (
                        generation_id in live
                        and self._renewed_at[generation_id] < renewal.started
                    ):
                        self._renewed_at[generation_id] = renewal.started
                if lost:
                    # A row that expired because the owner's own lease lapsed
                    # is a lapse, whatever the renewal found (#4081).
                    now = time.monotonic()
                    oldest = self._oldest_lease_renewal()
                    if (
                        oldest is not None
                        and now - oldest >= self._owner_lease_seconds
                    ):
                        self._fail_closed_owner(
                            self._lease_lapse_reason(now, oldest)
                        )
                    else:
                        self._fail_closed_owner(
                            self._lost_generation_reason(renewal.poll, lost[0])
                        )
                    return
                for generation_id in (
                    renewal.poll.stop_generation_ids if unobserved else ()
                ):
                    target = self._active.get(generation_id)
                    if target is None or target.owner_id != owner_id:
                        continue
                    cancel = getattr(target.agent, "cancel_current_request", None)
                    if callable(cancel):
                        cancel(
                            request_id=target.turn_id,
                            generation=target.generation,
                        )
            now = time.monotonic()
            oldest = self._oldest_lease_renewal()
            if oldest is not None and now - oldest >= self._owner_lease_seconds:
                self._fail_closed_owner(self._lease_lapse_reason(now, oldest))
        finally:
            # On every exit, after any fence this observation logged.
            self._observed_at = time.monotonic()
            self._publish_lease_basis()

    def _oldest_lease_renewal(self) -> float | None:
        """The oldest instant the current owner's lease is known to cover."""

        return min(
            (
                self._renewed_at[generation_id]
                for generation_id in self._lease_owned_generation_ids()
            ),
            default=None,
        )

    def _publish_lease_basis(self) -> None:
        """Tell the heartbeat whether the owner's monotonic lease holds."""

        if self._lease_lost or self._closing:
            self._revival.withdraw()
            return
        self._revival.publish(self._owner_id, self._oldest_lease_renewal())

    def _fold_clock_reading(self, renewal: OwnerRenewal) -> None:
        """Take a newly observed renewal's clock reading, of whichever owner.

        The gaps between it and the reading observed before it are what a
        fence names: a host that slept between the two shows a wall-clock gap
        far above the monotonic one (#4081).
        """

        if renewal is self._clock_renewal:
            return
        self._clock_renewal = renewal
        reading = renewal.poll.clock
        if reading is None:
            return
        if self._clock_reading is not None:
            self._clock_gaps = reading.gaps_since(self._clock_reading)
        self._clock_reading = reading

    def _clock_gap_clause(self) -> str:
        gaps = self._clock_gaps
        if gaps is None:
            return (
                "fewer than two observed renewals have read the clocks, so "
                "their gaps are unknown"
            )
        return f"between the last two observed renewals {gaps.describe()}"

    @staticmethod
    def _lost_generation_reason(poll: _OwnerPoll, generation_id: str) -> str:
        expired = poll.expired_generation(generation_id)
        if expired is None:
            return (
                "durable generation was lost: the owner heartbeat's renewal "
                "found it removed"
            )
        return (
            "durable generation was lost: the owner heartbeat's renewal found "
            "it expired and did not revive it: "
            + (expired.kept or _KEPT_NO_MONOTONIC_LEASE)
        )

    def _heartbeat_attempt(self) -> OwnerRenewal | None:
        """The heartbeat's newest renewal attempt, once its control is held.

        A renewal error carrying execution control is never retried (#3889):
        the heartbeat stops renewing and keeps the original exception on that
        attempt. Here, on the registry's loop, the same exception is retained
        as terminal control and the owner fences, as when the relay renewed:
        work past its durable write sees a fenced owner, a call that has not
        written yet is refused with that exception, and close raises it.
        """

        heartbeat = self._heartbeat
        renewal = heartbeat.latest() if heartbeat is not None else None
        if renewal is not None and renewal.control is not None:
            self._retain_terminal_control(renewal.control)
            self._fail_closed_owner(
                "owner heartbeat renewal raised original execution control "
                f"({renewal.failure})"
            )
        return renewal

    def _note_heartbeat_exit(self) -> None:
        """Report, once per thread, a heartbeat thread that has exited.

        The relay calls this every poll interval whatever the registry holds,
        so an exit is reported within one interval, naming why the thread
        exited, rather than once some generation's lease has aged.
        """

        heartbeat = self._heartbeat
        if heartbeat is None or self._closing:
            return
        cause = heartbeat.exit_cause()
        launches = heartbeat.launches
        if cause is None or self._reported_heartbeat_exit == launches:
            return
        self._reported_heartbeat_exit = launches
        in_flight = (
            0 if self._lease_lost else len(self._lease_owned_generation_ids())
        )
        logger.error(
            "Distributed Stop owner heartbeat thread has exited (%s): nothing "
            "renews the owner lease (epoch %d) until it is restarted. %d "
            "in-flight generation(s) fence once their lease lapses, and "
            "re-establishing ownership restarts it; otherwise the next "
            "admission restarts it and admits nothing until it has renewed "
            "the owner.",
            cause,
            self._owner_epoch,
            in_flight,
        )

    async def _require_renewing_heartbeat(self) -> None:
        """Admit only under a heartbeat that renews the current owner.

        Callers hold ``_registration_lock``. Work admitted while the heartbeat
        thread has exited is never renewed, so it would be self-fenced one
        lease later. An exited heartbeat is restarted once, and admission
        waits, for at most one lease from that start, until the new thread has
        renewed the current owner; otherwise it is refused, naming the
        heartbeat's state. The thread :meth:`start` launched with the registry
        is not waited for: its renewals keep the lease of what it admits, as
        before. A lease that lapsed meanwhile is left to the caller's check.
        """

        heartbeat = self._heartbeat
        if heartbeat is None:
            return
        if not heartbeat.alive:
            self._note_heartbeat_exit()
            if not self._restart_heartbeat():
                raise InvocationSelfFencedError(
                    "distributed Stop owner heartbeat could not be restarted, "
                    "so admission was refused: "
                    + heartbeat.describe(time.monotonic(), self._owner_lease_seconds)
                )
            if self._lease_lost:
                return
        if heartbeat.launches < 2:
            return
        owner_id = self._owner_id
        while not heartbeat.renewed_since_launch(owner_id):
            self._heartbeat_attempt()
            self._require_terminal_control()
            if self._lease_lost:
                return
            unavailable = self._newest_restart_failure(time.monotonic())
            if unavailable is not None:
                self._note_heartbeat_exit()
                self._record_restart_failure(time.monotonic())
                raise InvocationSelfFencedError(
                    "distributed Stop owner heartbeat was restarted and has not "
                    "renewed the owner lease, so admission was refused: "
                    + unavailable
                )
            await asyncio.sleep(self._poll_seconds)

    def _restart_heartbeat(self) -> bool:
        """Start a new heartbeat thread for the current owner, if it may run.

        Callers hold ``_registration_lock`` and have seen the thread exit.
        Work already in flight whose lease lapsed fences first: a new thread
        must not renew an owner whose lease has expired, and then nothing is
        started. Returns ``False`` only when a thread should have started and
        did not, including when it could not be started at all.

        A thread being replaced that had failed to renew the current owner,
        and a new one that could not be started, are retained as the owner's
        restart failure, so health keeps reporting it while the next thread
        has not renewed yet (#3987).
        """

        heartbeat = self._heartbeat
        self._observe_owner_heartbeat()
        self._require_terminal_control()
        if self._lease_lost:
            return True
        self._record_restart_failure(time.monotonic())
        try:
            return heartbeat.ensure_running()
        finally:
            self._record_restart_failure(time.monotonic())

    def _newest_restart_failure(self, now: float) -> str | None:
        """Why the newest restarted heartbeat thread failed the current owner.

        A thread started after the previous one exited admits no work until it
        has renewed the current owner (#3889). It has failed to once it exited
        without doing so (or could not be started), or once a lease has passed
        since it started; admission refuses from then on, naming the
        heartbeat's state. ``None`` for a heartbeat that was never restarted,
        whose newest thread has renewed the current owner since it started, or
        whose newest thread is still within its first lease: admission waits
        for that one. This judges the newest thread alone; health also reports
        an earlier restart's failure (:meth:`_heartbeat_unavailable`).
        """

        heartbeat = self._heartbeat
        if heartbeat is None or heartbeat.launches < 2:
            return None
        if heartbeat.renewed_since_launch(self._owner_id):
            return None
        if heartbeat.alive and now < heartbeat.launched_at + self._owner_lease_seconds:
            return None
        return heartbeat.describe(now, self._owner_lease_seconds)

    def _record_restart_failure(self, now: float) -> None:
        """Retain the newest restarted thread's failure, if it has failed."""

        reason = self._newest_restart_failure(now)
        if reason is None:
            return
        self._heartbeat_restart_failure = _HeartbeatRestartFailure(
            owner_id=self._owner_id,
            launched_at=self._heartbeat.launched_at,
            reason=reason,
        )

    def _standing_restart_failure(self) -> _HeartbeatRestartFailure | None:
        """The retained restart failure, unless the owner was renewed since.

        It stands for the current owner until the heartbeat has renewed that
        owner in a renewal that started no earlier than the failed thread did.
        A failure of an owner the registry has since replaced stands for
        nothing.
        """

        failure = self._heartbeat_restart_failure
        if failure is None or failure.owner_id != self._owner_id:
            return None
        heartbeat = self._heartbeat
        renewed = heartbeat.latest_renewed() if heartbeat is not None else None
        if (
            renewed is not None
            and renewed.owner_id == failure.owner_id
            and renewed.started >= failure.launched_at
        ):
            return None
        return failure

    def _heartbeat_unavailable(self, now: float) -> str | None:
        """Why health reports the current owner's heartbeat unavailable.

        From a restarted heartbeat thread's failure to renew the current owner
        until the heartbeat renews it (#3987). A later restart does not clear
        it: while the thread that replaced the failed one is still within its
        first lease and has not renewed, admission waits for it, but health
        names the failure it has not yet recovered from, then that thread's
        state. ``None`` while the owner is not held back by its heartbeat.
        """

        newest = self._newest_restart_failure(now)
        if newest is not None:
            return newest
        standing = self._standing_restart_failure()
        if standing is None:
            return None
        return (
            f"{standing.reason}; the next restart has not renewed it yet: "
            + self._heartbeat.describe(now, self._owner_lease_seconds)
        )

    async def _relay_restart_heartbeat(self) -> None:
        """Restart a restarted heartbeat that exited before it renewed.

        That includes a thread that could not be started. Health reports that
        owner as unavailable, so a load balancer may stop sending the
        admissions that would otherwise restart it again. Once a lease has
        passed since its newest start, the relay restarts it; health keeps
        reporting the failure until a thread renews the owner. Any other
        exited heartbeat (one never restarted, or one that renewed the current
        owner since its newest start) reads as healthy and is still left to
        the next admission, as before.
        """

        heartbeat = self._heartbeat
        if (
            heartbeat is None
            or self._lease_lost
            or heartbeat.alive
            or heartbeat.launches < 2
            or time.monotonic() < heartbeat.launched_at + self._owner_lease_seconds
        ):
            return
        async with self._registration_lock:
            if (
                self._closing
                or self._lease_lost
                or heartbeat.alive
                or self._newest_restart_failure(time.monotonic()) is None
            ):
                return
            self._restart_heartbeat()

    def _renewal_raised_control(self) -> bool:
        """Whether a heartbeat renewal has raised execution control.

        A pure read of the heartbeat, so a settlement can ask it inside its
        transaction; holding the control and fencing are left to the next
        observation (:meth:`_heartbeat_attempt`).
        """

        heartbeat = self._heartbeat
        renewal = heartbeat.latest() if heartbeat is not None else None
        return renewal is not None and renewal.control is not None

    def _lease_lapse_reason(self, now: float, renewed_at: float) -> str:
        heartbeat = self._heartbeat
        state = (
            "the owner heartbeat is not running"
            if heartbeat is None
            else heartbeat.describe(now, self._owner_lease_seconds)
        )
        return (
            f"owner lease not renewed for {now - renewed_at:.1f} s "
            f"(lease is {self._owner_lease_seconds:.1f} s): {state}"
        )

    @_registry_control_boundary
    async def _confirm_generation(
        self,
        generation_id: str,
        *,
        operation: str,
    ) -> _OwnerPoll:
        """Re-read one generation's durable row before cognition.

        The read renews nothing: it shows whether a peer marked or reaped the
        row while it was being admitted or bound. A row that is present but
        past the lease cutoff is left to the heartbeat, which revives it or
        fences (#4081); the owner's own lease is judged by the observation
        that follows the read. Execution control a renewal raised while the
        read awaited outranks every lease-loss outcome here: the caller
        receives that original exception, never a self-fence.
        """

        owner_id = self._owner_id
        try:
            polled = await self._store.read_owner(
                owner_id,
                lease_seconds=self._owner_lease_seconds,
            )
        except Exception as error:
            if is_execution_control_error(error):
                raise
            self._heartbeat_attempt()
            self._require_terminal_control()
            self._fail_closed_owner(
                f"owner inventory could not be read {operation} "
                f"({type(error).__name__})",
                owner_id=owner_id,
            )
            raise InvocationSelfFencedError(
                f"distributed Stop owner inventory could not be read {operation}"
            ) from error
        self._observe_owner_heartbeat()
        self._require_terminal_control()
        if (
            generation_id not in polled.live_generation_ids
            and polled.expired_generation(generation_id) is None
        ):
            self._fail_closed_owner(
                f"durable generation was lost {operation}: it was removed",
                owner_id=owner_id,
            )
            raise InvocationSelfFencedError(
                f"distributed Stop durable generation was lost {operation}"
            )
        if self._lease_lost:
            raise InvocationSelfFencedError(
                f"distributed Stop owner lease expired {operation}"
            )
        return polled

    @_registry_control_boundary
    async def register(
        self,
        agent: object,
        turn_id: str,
        generation: int,
    ) -> bool:
        if self._closing:
            raise RuntimeError("distributed Stop registry is closing")
        key = (id(agent), turn_id, generation)

        async def publish() -> bool:
            async with self._registration_lock:
                if self._lease_lost:
                    # The fenced owner's generations were already cancelled
                    # when the lease was lost. New work never inherits that
                    # identity: it waits for a fresh owner or is refused.
                    await self._reacquire_owner_lease()
                if self._lease_lost:
                    raise InvocationSelfFencedError(
                        "distributed Stop owner lease was lost and could not "
                        f"be re-established ({self.owner_fence_reason})"
                    )
                await self._require_renewing_heartbeat()
                self._observe_owner_heartbeat()
                # Control this observation held refuses the admission, as
                # it would have had the relay held it first.
                self._require_terminal_control()
                if self._lease_lost:
                    raise InvocationSelfFencedError(
                        "distributed Stop owner lease expired before admission "
                        f"({self.owner_fence_reason})"
                    )
                existing_generation_id = self._by_local_generation.get(key)
                if existing_generation_id is not None:
                    existing = self._active.get(existing_generation_id)
                    if existing is None or existing.owner_id != self._owner_id:
                        # Admitted under an owner that was fenced and replaced.
                        # Its durable row is neither renewed nor polled by the
                        # successor, so nested work under that generation
                        # would run where a Stop cannot reach it.
                        raise InvocationSelfFencedError(
                            "distributed Stop owner lease was lost for this "
                            "request generation"
                        )
                    return True
                generation_id = uuid4().hex
                # The insert writes the row's first heartbeat no earlier.
                admission_started = time.monotonic()
                owner_id = self._owner_id
                admitted = await self._store.register(
                    generation_id=generation_id,
                    agent_id=self._agent_id(agent),
                    turn_id=turn_id,
                    owner_id=owner_id,
                    request_generation=generation,
                )
                if not admitted:
                    return False
                had_other_lease_owned_work = bool(
                    self._lease_owned_generation_ids()
                )
                # The durable insert establishes cleanup ownership. Publish
                # that ownership locally before any lease-loss branch can
                # fail, so complete_soon can retry transient deletion errors.
                self._by_local_generation[key] = generation_id
                self._active[generation_id] = _LocalGeneration(
                    agent, turn_id, generation, owner_id, time.monotonic()
                )
                self._renewed_at[generation_id] = admission_started
                # The insert awaited the database; the older rows' leases, and
                # this one's, must still hold. A new row is provisional, never
                # authority to revive an owner whose lease lapsed meanwhile.
                self._observe_owner_heartbeat()
                if self._lease_lost:
                    # Held execution control is raised as itself, and the row
                    # is left to the caller's abandonment, never completed.
                    self._require_terminal_control()
                    self.complete_soon(agent, turn_id, generation)
                    raise InvocationSelfFencedError(
                        "distributed Stop owner lease was lost during admission"
                    )
                if not had_other_lease_owned_work:
                    # A peer can mark or reap the row while its insert reply
                    # is delayed. With other work in flight the relay reads
                    # every renewal; an idle owner re-reads the row here.
                    try:
                        polled = await self._confirm_generation(
                            generation_id,
                            operation="during admission",
                        )
                    except InvocationSelfFencedError as error:
                        self.complete_soon(
                            agent, turn_id, generation,
                            disposition=(
                                RequestCompletionDisposition.ABANDONED
                                if is_execution_control_error(error)
                                else RequestCompletionDisposition.COMPLETED
                            ),
                        )
                        raise
                    if generation_id in polled.stop_generation_ids:
                        self.complete_soon(agent, turn_id, generation)
                        return False
                return True

        owner = asyncio.create_task(publish(), name="distributed-stop-register")
        self._registration_tasks.add(owner)
        owner.add_done_callback(self._registration_tasks.discard)
        outcome = await await_owned_task(owner)
        return raise_owned_outcome(
            outcome, operation="distributed Stop invocation registration"
        )

    @_registry_control_boundary
    async def bind_public_turn(
        self,
        agent: object,
        turn_id: str,
        request_id: str,
        generation: int,
    ) -> bool:
        """Publish a public turn against its server-owned durable UUID."""

        if self._closing:
            raise RuntimeError("distributed Stop registry is closing")
        async with self._registration_lock:
            if self._lease_lost:
                self._require_terminal_control()
                raise InvocationSelfFencedError(
                    "distributed Stop owner lease was lost before turn binding"
                )
            key = (id(agent), request_id, generation)
            generation_id = self._by_local_generation.get(key)
            if (
                generation_id is None
                or generation_id in self._completing_generation_ids
            ):
                return False
            target = self._active.get(generation_id)
            if target is None or target.owner_id != self._owner_id:
                # Admitted under an owner that was fenced and replaced. Its
                # lease cannot be revived by the owner that succeeded it.
                raise InvocationSelfFencedError(
                    "distributed Stop owner lease was lost before turn binding"
                )
            self._observe_owner_heartbeat()
            self._require_terminal_control()
            if self._lease_lost:
                raise InvocationSelfFencedError(
                    "distributed Stop owner lease expired before turn binding"
                )
            polled = await self._confirm_generation(
                generation_id,
                operation="before turn binding",
            )
            if generation_id in polled.stop_generation_ids:
                return False
            bound = await self._store.bind_public_turn(
                generation_id=generation_id,
                owner_id=self._owner_id,
                agent_id=self._agent_id(agent),
                turn_id=turn_id,
            )
            self._observe_owner_heartbeat()
            self._require_terminal_control()
            if self._lease_lost:
                raise InvocationSelfFencedError(
                    "distributed Stop owner lease expired during turn binding"
                )
            return bound

    def complete_soon(
        self,
        agent: object,
        turn_id: str,
        generation: int,
        *,
        disposition: RequestCompletionDisposition = (
            RequestCompletionDisposition.COMPLETED
        ),
    ) -> None:
        """Own durable lifecycle settlement from synchronous cleanup."""

        if not isinstance(disposition, RequestCompletionDisposition):
            raise TypeError("distributed Stop completion disposition must be typed")

        key = (id(agent), turn_id, generation)
        generation_id = self._by_local_generation.get(key)
        if generation_id is None or key in self._cleanup_keys:
            return
        # Settle under the owner that wrote the durable row, even when that
        # owner has since been fenced and replaced by a newer epoch.
        owner_id = self._active[generation_id].owner_id
        self._cleanup_keys.add(key)
        # Durable deletion may become visible to a concurrent relay before
        # this task resumes to retire the local map. Mark the row synchronously
        # so that ordinary completion cannot look like owner lease loss.
        self._completing_generation_ids.add(generation_id)

        async def complete() -> None:
            try:
                while True:
                    # Once a renewal has raised execution control, including
                    # one no observation has read yet, no generation is
                    # recorded completed: it is preserved as unresolved, so
                    # a Stop for it reports it unreachable. The settlement
                    # asks again once it holds the database, because a
                    # renewal can raise control while it waits for a writer.
                    renewal = self._heartbeat_attempt()
                    try:
                        await self._store.settle(
                            generation_id,
                            owner_id,
                            RequestCompletionDisposition.ABANDONED
                            if renewal is not None and renewal.control is not None
                            else disposition,
                            abandon_if=self._renewal_raised_control,
                        )
                    except BaseException as error:
                        if is_execution_control_error(error):
                            self._retain_terminal_control(error)
                            raise
                        if not isinstance(error, Exception):
                            raise
                        logger.error(
                            "Distributed Stop completion failed; retrying (%s)",
                            type(error).__name__,
                            exc_info=(type(error), error, error.__traceback__),
                        )
                        if self._closing:
                            # Shutdown will conservatively move the still-active
                            # row to unresolved. A queued settlement always gets
                            # this first attempt, so a healthy store cannot turn
                            # known completion into indeterminacy merely because
                            # close won the event-loop race.
                            return
                        await asyncio.sleep(self._poll_seconds)
                        continue
                    self._by_local_generation.pop(key, None)
                    self._active.pop(generation_id, None)
                    self._renewed_at.pop(generation_id, None)
                    self._completing_generation_ids.discard(generation_id)
                    return
            finally:
                self._cleanup_keys.discard(key)
                if self._closing:
                    self._completing_generation_ids.discard(generation_id)

        task = asyncio.create_task(
            complete(), name=f"distributed-stop-complete:{generation_id}"
        )
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._consume_cleanup)

    def _consume_cleanup(self, task: asyncio.Task[None]) -> None:
        self._cleanup_tasks.discard(task)
        error = owned_task_error(task)
        if error is not None:
            self._retain_terminal_control(error)
            logger.error(
                "Distributed Stop completion failed (%s)",
                type(error).__name__,
                exc_info=(type(error), error, error.__traceback__),
            )

    @_registry_control_boundary
    async def request_turn(
        self,
        agent_id: str,
        turn_id: str,
    ) -> DistributedStopTicket:
        return await self._store.mark_turn(agent_id, turn_id)

    @_registry_control_boundary
    async def request_public_turn(
        self,
        agent_id: str,
        turn_id: str,
    ) -> DistributedStopTicket:
        return await self._store.mark_public_turn(agent_id, turn_id)

    @_registry_control_boundary
    async def request_agent(self, agent_id: str) -> DistributedStopTicket:
        return await self._store.mark_agent(agent_id)

    @_registry_control_boundary
    async def agent_has_unsettled_work(self, agent_id: str) -> bool:
        """Expose the durable fleet inventory without marking it for Stop."""

        return await self._store.agent_has_unsettled_work(agent_id)

    def cancel_local_ticket(
        self,
        ticket: DistributedStopTicket,
    ) -> tuple[tuple[str, int], ...]:
        """Cancel only local generations captured by a durable Stop ticket.

        Agent-wide Stop deliberately has no fence against work admitted after
        its database snapshot. Mapping the ticket's server-owned generation
        UUIDs back to this process's exact request generations preserves that
        same linearization point locally; re-reading an agent-wide live set
        here would widen Stop to later work on this replica only.
        """

        if not isinstance(ticket, DistributedStopTicket):
            raise TypeError("distributed Stop cancellation requires a typed ticket")
        cancelled: list[tuple[str, int]] = []
        for generation_id in ticket.generation_ids:
            target = self._active.get(generation_id)
            if target is None:
                continue
            cancel = getattr(target.agent, "cancel_current_request", None)
            if callable(cancel) and cancel(
                request_id=target.turn_id,
                generation=target.generation,
            ):
                cancelled.append((target.turn_id, target.generation))
        return tuple(cancelled)

    @_registry_control_boundary
    async def wait_for_stop(
        self,
        ticket: DistributedStopTicket,
        *,
        timeout_seconds: float = _DEFAULT_WAIT_SECONDS,
    ) -> StopDisposition:
        if not ticket.generation_ids:
            return StopDisposition.ALREADY_COMPLETE
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        while True:
            remaining = await self._store.remaining(ticket.generation_ids)
            if not remaining:
                return StopDisposition.STOPPED
            reaped = await self._store.reap_expired(
                tuple(generation_id for generation_id, _heartbeat in remaining),
                lease_seconds=self._owner_lease_seconds,
            )
            if reaped:
                continue
            if asyncio.get_running_loop().time() >= deadline:
                # A dead or partitioned owner remains UNREACHABLE; liveness
                # uncertainty is never rewritten as already complete.
                return StopDisposition.UNREACHABLE
            await asyncio.sleep(self._poll_seconds)

    def _fail_closed_owner(
        self,
        reason: str = "owner lease lost",
        *,
        owner_id: str | None = None,
    ) -> None:
        """Fence every generation the current owner's lease protects.

        ``owner_id`` names the owner an asynchronous observation was made
        about. An observation about an owner that has already been replaced
        must not fence its successor.

        Every fence reason ends with how far the wall and monotonic clocks
        moved between the last two observed renewals, naming a clock
        discontinuity when the wall clock outran the monotonic one (#4081).
        """

        if self._lease_lost:
            return
        if owner_id is not None and owner_id != self._owner_id:
            return
        self._lease_lost = True
        # Nothing the fenced owner holds is revived from here on.
        self._revival.withdraw()
        reason = f"{reason}; {self._clock_gap_clause()}"
        self._fence_reason = reason
        self._reacquisition_failure = None
        self._next_relay_reacquisition_at = None
        # The fenced identity is never renewed again.
        self._retarget_candidate()
        live_work = tuple(
            self._active[generation_id]
            for generation_id in self._lease_owned_generation_ids()
        )
        observed_at = self._observed_at
        observed = (
            "had not observed the owner heartbeat before"
            if observed_at is None
            else (
                "last observed the owner heartbeat "
                f"{time.monotonic() - observed_at:.1f} s earlier"
            )
        )
        logger.error(
            "Distributed Stop owner FENCED (epoch %d): %s. The registry %s. "
            "%d in-flight generation(s) self-fenced; new admissions wait for "
            "ownership to be re-established under a fresh owner identity.",
            self._owner_epoch,
            reason,
            observed,
            len(live_work),
        )
        for target in live_work:
            agent = target.agent
            self_fence = getattr(
                type(agent),
                "self_fence_current_request",
                None,
            )
            cancel = getattr(agent, "cancel_current_request", None)
            if callable(self_fence) or callable(cancel):
                try:
                    if callable(self_fence):
                        self_fence(
                            agent,
                            request_id=target.turn_id,
                            generation=target.generation,
                        )
                    else:
                        cancel(
                            request_id=target.turn_id,
                            generation=target.generation,
                        )
                except Exception as error:
                    if is_execution_control_error(error):
                        raise
                    logger.exception(
                        "Distributed Stop owner self-fence cancellation failed"
                    )

    def _retarget_candidate(self) -> None:
        """Point the heartbeat at a fresh identity for the next owner epoch."""

        self._candidate_owner_id = uuid4().hex
        self._candidate_since = time.monotonic()
        if self._heartbeat is not None:
            self._heartbeat.retarget(self._candidate_owner_id)

    def _record_reacquisition_failure(self, failure: str) -> None:
        if failure != self._reacquisition_failure:
            logger.error(
                "Distributed Stop owner lease could NOT be re-established "
                "(fenced epoch %d: %s): %s. Every new invocation on this "
                "process is refused until it is; /health/detailed reports "
                "distributed_invocation_owner. Operator action: restore the "
                "Stop database's availability and latency; the registry "
                "retries on its own.",
                self._owner_epoch,
                self._fence_reason,
                failure,
            )
        self._reacquisition_failure = failure

    @_registry_control_boundary
    async def _reacquire_owner_lease(self) -> None:
        """Re-establish ownership for new work under a fresh owner identity.

        Callers hold ``_registration_lock``. The fenced owner identity is
        retired, never renewed: its rows keep that identity, stop being
        heartbeated, and are either settled by their own cleanup or reaped by
        a peer. The replacement identity is the one the heartbeat has renewed
        since the fence, and it must prove the heartbeat reaches the shared
        lease clock inside one lease before it may admit anything. An idle
        owner holds no durable rows, so that renewal is the whole acquisition;
        the first admission then starts the new owner's lease as usual.
        """

        if not self._lease_lost or self._closing:
            return
        heartbeat = self._heartbeat
        if heartbeat is None:
            self._record_reacquisition_failure(
                "the owner heartbeat is not running (the registry was not started)"
            )
            return
        renewal = self._heartbeat_attempt()
        # Held control is raised, never read as an unavailable store.
        self._require_terminal_control()
        self._note_heartbeat_exit()
        heartbeat.ensure_running()
        candidate = self._candidate_owner_id
        since = self._candidate_since
        deadline = time.monotonic() + self._owner_lease_seconds
        while (
            renewal is None
            or renewal.owner_id != candidate
            or renewal.started < since
        ):
            if time.monotonic() >= deadline:
                self._record_reacquisition_failure(
                    "the owner heartbeat did not renew the new owner identity "
                    f"within {self._owner_lease_seconds:.1f} s: "
                    + heartbeat.describe(time.monotonic(), self._owner_lease_seconds)
                )
                return
            await asyncio.sleep(self._poll_seconds)
            if not self._lease_lost or self._closing:
                return
            renewal = self._heartbeat_attempt()
            self._require_terminal_control()
        failure = None
        if renewal.poll is None:
            failure = f"owner lease store unavailable ({renewal.failure})"
        elif renewal.finished - renewal.started >= self._owner_lease_seconds:
            failure = "owner lease store answered after the lease window"
        elif renewal.poll.live_generation_ids:
            failure = "fresh owner identity already holds durable generations"
        if failure is not None:
            self._record_reacquisition_failure(failure)
            self._retarget_candidate()
            return
        if not self._lease_lost or self._closing:
            return
        fenced_epoch = self._owner_epoch
        fenced_reason = self._fence_reason
        self._owner_id = candidate
        self._owner_epoch = fenced_epoch + 1
        self._observed_renewal = renewal
        # A restart failure of the fenced owner stands for nothing now.
        self._heartbeat_restart_failure = None
        self._candidate_owner_id = None
        self._candidate_since = None
        self._lease_lost = False
        self._fence_reason = None
        self._reacquisition_failure = None
        self._next_relay_reacquisition_at = None
        logger.warning(
            "Distributed Stop owner lease re-established as epoch %d after "
            "epoch %d was fenced (%s); admitting new invocations.",
            self._owner_epoch,
            fenced_epoch,
            fenced_reason,
        )

    async def _relay_reacquire_owner_lease(self) -> None:
        """Converge a fenced registry without waiting for new traffic.

        Readiness reports a fenced owner as unhealthy, so a load balancer may
        stop sending the very admissions that would otherwise heal it.
        """

        loop = asyncio.get_running_loop()
        next_attempt = self._next_relay_reacquisition_at
        if next_attempt is not None and loop.time() < next_attempt:
            return
        async with self._registration_lock:
            await self._reacquire_owner_lease()
        if self._lease_lost:
            self._next_relay_reacquisition_at = (
                loop.time() + self._owner_lease_seconds
            )

    @_registry_control_boundary
    async def _relay(self) -> None:
        while not self._closing:
            try:
                self._note_heartbeat_exit()
                if self._lease_lost:
                    await self._relay_reacquire_owner_lease()
                else:
                    self._observe_owner_heartbeat()
                    await self._relay_restart_heartbeat()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if is_execution_control_error(error):
                    raise
                logger.error(
                    "Distributed Stop relay failed (%s)",
                    type(error).__name__,
                    exc_info=(type(error), error, error.__traceback__),
                )
            await asyncio.sleep(self._poll_seconds)

    async def _abandon_owner_before(self, owner_id: str, deadline: float) -> None:
        remaining = deadline - asyncio.get_running_loop().time()
        try:
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(
                self._store.abandon_owner(owner_id),
                timeout=remaining,
            )
        except BaseException as error:
            if is_execution_control_error(error):
                self._retain_terminal_control(error)
                return
            if not isinstance(error, Exception):
                raise
            # Owner abandonment is recoverable: the lease expires and
            # reap_expired() retires the rows into the unresolved ledger.
            # Never hold teardown open for it.
            logger.warning(
                "Distributed Stop owner abandonment did not complete for "
                "the %s owner (%s)",
                "current" if owner_id == self._owner_id else "fenced",
                type(error).__name__,
            )

    async def close(self) -> None:
        self._closing = True
        # A closing registry abandons its rows; none is revived meanwhile.
        self._revival.withdraw()
        withdrawal = None
        failure = None
        relay = self._relay_task
        if relay is not None:
            relay.cancel()
            outcome = await await_owned_task(relay)
            withdrawal = outcome.cancellation
            if outcome.error is not None:
                self._retain_terminal_control(outcome.error)
                if not isinstance(outcome.error, asyncio.CancelledError) and not is_execution_control_error(outcome.error):
                    failure = outcome.error
            self._relay_task = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _DEFAULT_CLOSE_DRAIN_SECONDS
        for label, tasks in (
            ("registration", self._registration_tasks),
            ("completion", self._cleanup_tasks),
        ):
            while tasks:
                observation = await wait_owned_tasks_until(tuple(tasks), deadline=deadline)
                withdrawal = execution_terminal_error(
                    withdrawal, observation.cancellation, retain_originals=True,
                )
                done, pending = observation.result
                for task in done:
                    error = owned_task_error(task)
                    if error is not None:
                        self._retain_terminal_control(error)
                    tasks.discard(task)
                if pending:
                    logger.warning(
                        "Distributed Stop close timed out after %.1fs with %d "
                        "%s task(s) still running; retaining original ownership",
                        _DEFAULT_CLOSE_DRAIN_SECONDS, len(pending), label,
                    )
                    break
        # Every epoch gets an independent admission attempt. A refused child
        # cannot abandon an earlier accepted native writer, cancel a sibling,
        # or bypass aggregation of already-known original control.
        owner_ids = [self._owner_id] + sorted(
            {target.owner_id for target in self._active.values()}
            - {self._owner_id}
        )
        abandon_deadline = max(deadline, loop.time() + 1.0)
        try:
            await gather_owned(
                (self._abandon_owner_before(owner_id, abandon_deadline)
                 for owner_id in owner_ids),
                cancel_siblings_on_error=False,
                retirement_resource=self,
                retain_originals=True,
            )
        except BaseException as error:
            failure = execution_terminal_error(failure, error, retain_originals=True)
        heartbeat = self._heartbeat
        unretired_heartbeat = None
        if heartbeat is not None:
            # The lease was renewed through the drain and abandonment above.
            # Stopping only now lets a row left behind expire on schedule.
            with bind_execution_cleanup(self):
                closer = create_owned_task(
                    heartbeat.stop(timeout=max(abandon_deadline - loop.time(), 1.0)),
                    name="distributed-stop-heartbeat-stop",
                )
            stopped = await await_owned_task(closer)
            withdrawal = execution_terminal_error(
                withdrawal, stopped.cancellation, retain_originals=True,
            )
            last_attempt = heartbeat.latest()
            if last_attempt is not None and last_attempt.control is not None:
                # Possibly raised by the renewal that stop() let finish.
                self._retain_terminal_control(last_attempt.control)
            if stopped.error is not None:
                failure = execution_terminal_error(
                    failure, stopped.error, retain_originals=True,
                )
            elif stopped.result is not True:
                # Its thread is still running, or a connection it opened did
                # not close: it may still hold that connection and a native
                # transaction on it. Close is not done until it has retired;
                # the registry, and its database, stay owned until then.
                unretired_heartbeat = heartbeat.retirement_error()
        pending = pending_owned_retirement_error(
            self, (*self._registration_tasks, *self._cleanup_tasks),
            message="Distributed Stop close still owns unfinished native settlement",
        )
        if pending is None and unretired_heartbeat is None and failure is None:
            self._active.clear()
            self._by_local_generation.clear()
            self._renewed_at.clear()
            self._cleanup_keys.clear()
            self._completing_generation_ids.clear()
        terminal = execution_terminal_error(
            self._terminal_control, pending, unretired_heartbeat, failure,
            withdrawal, retain_originals=True,
        )
        if terminal is not None:
            raise terminal


__all__ = [
    "DistributedInvocationRegistry",
    "DistributedInvocationStore",
    "DistributedStopTicket",
]
