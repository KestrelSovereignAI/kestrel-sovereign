"""The Distributed Stop owner's lease heartbeat, on a thread of its own (#3889).

The owner lease (``STOP_OWNER_LEASE_SECONDS``) is how other replicas know
this process still owns its in-flight generations. It used to be renewed by a
task on the event loop every agent's turn runs on, so a synchronous section
longer than the lease in one agent's turn let it lapse: the owner was fenced
and every agent's in-flight turn on the host was cancelled (#3745).

The heartbeat renews it from a daemon thread that runs its own event loop over
its own connection to the Stop database. It shares neither the server's loop
nor its connection, so a stalled loop no longer reaches the lease. What a
renewal proves is that this process is alive, not that any agent's loop is
responsive: a stall is reported by the event-loop stall watchdog and is never
a reason to fence.

When the process dies, or none of its threads can run, renewals stop and the
lease expires within its usual bound. So it does when the heartbeat thread
itself stops: the registry fences once its newest renewal is a lease old. The
heartbeat also stops once the thread that started it (the registry's loop
thread) has ended, closing its connection, so an interpreter that exits without
closing the registry is not kept alive by the connection's worker thread.

A heartbeat thread that exits without being stopped records why. The registry
reports the exit within one relay interval, whether or not any work is in
flight, and restarts the thread only for new work: an admission that finds it
exited starts a new one and admits nothing until that thread has renewed the
owner, so it never admits work that would be self-fenced one lease later. A
restarted thread that has not renewed the owner once it exited, or once a lease
has passed since it started, makes the owner's health unavailable, naming why.
That stands through every later restart, until the heartbeat renews the owner
(#3987). A thread that cannot be started at all counts as a launch whose thread
never ran, and is named the same way.

The heartbeat only publishes renewals. The registry folds each one into its
lease on its own loop, where its generations live, so the thread never touches
the loop's objects. Every renewal names the owner it renewed, and a renewal of
an owner the registry has since replaced describes nothing it holds. The newest
successful renewal is kept apart from the newest attempt: a stalled loop may
next look after a failed attempt, and the renewals made during the stall still
hold the lease.

The heartbeat changes where a renewal runs, not what its failure means. A
renewal error that carries execution control (``is_execution_control_error``),
such as a lost COMMIT acknowledgement, is never retried: the heartbeat keeps
the original exception on that attempt and renews nothing more. The registry
retains it on its own loop as terminal control, which fences the owner, refuses
new work and raises it at close, as when the relay renewed. Any other error is
retried, and the lease is judged only against the last successful renewal, so
a run of them fences once one lease has passed since it.

The renewal is one statement on the owner's own row of ``stop_owner_leases``
(#4280). On SQLite that table is alone in its own file, so a renewal never
waits for the host database's writer slot; on PostgreSQL it is in the Stop
database and touches no generation row. Only the lease row's own writers, and
the volume's write latency, can hold it back.

A renewal names where its time goes (#4081). The attempt in flight is in
one phase at a time, each lasting until the next is entered: ``open`` from the
start of an attempt that opens its connections, then the phases its renewal
enters (:meth:`OwnerHeartbeat.enter_phase`). On SQLite those are ``slot_wait``
until ``BEGIN IMMEDIATE`` returns with the lease file's writer slot,
``write``, ``commit``, ``clock``, the one read of the lease store's clock
after the statement, and then ``inventory``, the read of the owner's
generations after the lease statement committed. On PostgreSQL the renewal
names ``open`` until its transaction holds a connection: the heartbeat's pool
connects only when a transaction first asks it for a connection, and connects
again after losing one. Then ``write`` (a wait for the lease row's lock is
inside it), ``commit``, ``clock`` and ``inventory``. A renewal that changed no
row reads its row back in ``commit`` and then, when it found the row ended or
missing, reads the clock in ``clock`` (#4300). A fence reason names the phase
the attempt in flight is in and how long it has been in it, and an attempt
that takes a quarter of the lease or more logs every phase's duration once it
finishes.

An identity's lease can be over (#4280): declared ended by a peer, its row
missing, or lapsed, when the heartbeat's next attempt begins a lease or more
after the identity's last accepted renewal. None of these is a failure or
control. The heartbeat issues nothing further for that identity, publishes the
outcome for the registry to fence on, and keeps running for the next identity.
A lapse names where the lease went, from the identity's last accepted renewal
(#4300): that renewal took the lease or more, named with the phase it spent
longest in, or it finished on time and the gap came after it. What the
heartbeat knows of each identity (its newest accepted renewal, and
whether its lease is over) is kept on the heartbeat, not on its thread, so a
restarted thread keeps it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncContextManager, AsyncIterator, Awaitable, Callable

from kestrel_sovereign.execution_custody import is_execution_control_error

logger = logging.getLogger(__name__)

THREAD_NAME = "kestrel-stop-owner-heartbeat"

# How often ``stop()`` looks whether the thread has exited. It looks from the
# registry's loop rather than joining in that loop's default executor: a join
# queued there starts its timeout only once a worker is free, so blocking work
# occupying every worker held close past its budget.
_EXIT_POLL_SECONDS = 0.01

# The phases of one renewal attempt (#4081). The heartbeat enters ``open``
# when it opens its connection; a renewal names the phases it enters, ``open``
# included while it still has to acquire a connection.
PHASE_OPEN = "open"
PHASE_SLOT_WAIT = "slot_wait"
PHASE_WRITE = "write"
PHASE_INVENTORY = "inventory"
PHASE_COMMIT = "commit"
# The one read of the lease store's clock a renewal takes after its statement
# (#4300), so a read that hangs is not named as the commit before it.
PHASE_CLOCK = "clock"
RENEWAL_PHASES = frozenset(
    {
        PHASE_OPEN,
        PHASE_SLOT_WAIT,
        PHASE_WRITE,
        PHASE_INVENTORY,
        PHASE_COMMIT,
        PHASE_CLOCK,
    }
)

# A finished attempt that took this fraction of the lease or more logs a
# warning naming every phase's duration.
_SLOW_RENEWAL_LEASE_FRACTION = 0.25

# How an identity's lease can be over (#4280).
LEASE_ENDED = "ended"
LEASE_MISSING = "missing"
LEASE_LAPSED = "lapsed"
LEASE_OVER_OUTCOMES = frozenset({LEASE_ENDED, LEASE_MISSING, LEASE_LAPSED})

DatabaseOpener = Callable[[], AsyncContextManager[Any]]
Renewal = Callable[[Any, str], Awaitable[Any]]
PhaseReporter = Callable[[str], None]
# The clock the owner lease is judged by, in seconds (#4340).
MonotonicClock = Callable[[], float]
# One phase an attempt entered and when, by the heartbeat's clock.
_PhaseMark = tuple[str, float]


def monotonic_now(clock: MonotonicClock | None) -> float:
    """``clock()``, or ``time.monotonic()`` read now when ``clock`` is ``None``.

    The one place the Stop owner lease reads the time (#4340). The registry
    holds one optional clock and passes it to the heartbeat it builds and to
    every renewal's clock reading, so a lease age never compares instants
    taken from two clocks. Production passes none, and ``time.monotonic()``
    is looked up at each call, never bound when this module is imported. A
    test may inject a clock it advances itself, so the time a real database
    round trip takes adds no lease age.
    """

    return time.monotonic() if clock is None else clock()


async def _no_schema(_database: Any) -> None:
    """The server's own connection already created the Stop schema."""


def independent_database_opener(database: Any) -> DatabaseOpener:
    """Open the Stop database again, over a connection of its own.

    Returns a factory for an async context manager that yields a fresh
    ``AsyncDatabase`` on whichever event loop enters it, and closes it on
    exit. Raises when the Stop database cannot be reached a second time.
    """

    from kestrel_sovereign.storage.async_database import AsyncDatabase
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = getattr(database, "backend", None)
    if isinstance(backend, SQLiteBackend):
        path = backend.db_path
        if path == ":memory:":
            raise ValueError(
                "the Distributed Stop owner heartbeat needs a connection of "
                "its own, and an in-memory SQLite database has no second one"
            )

        @asynccontextmanager
        async def open_sqlite() -> AsyncIterator[AsyncDatabase]:
            opened = await AsyncDatabase.sqlite(path, schema_initializer=_no_schema)
            try:
                yield opened
            finally:
                await opened.close()

        return open_sqlite

    from kestrel_sovereign.storage.db.postgres import (
        NativeJournalPostgresConnection,
        PostgresBackend,
    )

    if isinstance(backend, PostgresBackend):
        import asyncpg

        args, kwargs = backend.independent_connection_recipe()
        kwargs["connection_class"] = NativeJournalPostgresConnection

        @asynccontextmanager
        async def open_postgres() -> AsyncIterator[AsyncDatabase]:
            pool = await asyncpg.create_pool(*args, min_size=0, max_size=1, **kwargs)
            try:
                opened = await AsyncDatabase.from_connected_backend(
                    PostgresBackend.from_pool(pool, advisory_max_pool_size=1),
                    schema_initializer=_no_schema,
                )
                try:
                    yield opened
                finally:
                    await opened.close()
            finally:
                await pool.close()

        return open_postgres
    raise TypeError(
        "the Distributed Stop owner heartbeat needs a SQLite file or PostgreSQL "
        f"Stop database, not {type(backend).__name__}"
    )


def heartbeat_database_opener(stop_database: Any, lease_database: Any) -> DatabaseOpener:
    """Open the heartbeat's own connections to the lease store and Stop database.

    Returns a factory for an async context manager that yields
    :class:`HeartbeatDatabases` on whichever event loop enters it, and closes
    every connection it opened on exit (#4280). When ``lease_database`` is
    ``stop_database`` (the lease table lives in the PostgreSQL Stop database)
    one connection serves both. Otherwise the lease file and the Stop database
    each get a connection of their own, and nothing else uses either.
    """

    open_stop = independent_database_opener(stop_database)
    if lease_database is stop_database:

        @asynccontextmanager
        async def open_shared() -> AsyncIterator[HeartbeatDatabases]:
            async with open_stop() as database:
                yield HeartbeatDatabases(lease=database, stop=database)

        return open_shared

    open_lease = independent_database_opener(lease_database)

    @asynccontextmanager
    async def open_both() -> AsyncIterator[HeartbeatDatabases]:
        async with open_lease() as lease, open_stop() as stop:
            yield HeartbeatDatabases(lease=lease, stop=stop)

    return open_both


@dataclass(frozen=True, slots=True)
class HeartbeatDatabases:
    """The heartbeat's own connections (#4280).

    ``lease`` holds ``stop_owner_leases``; ``stop`` is the Stop database the
    owner's generations are read from. They are one connection when the
    lease table is in the Stop database (PostgreSQL), two otherwise.
    """

    lease: Any
    stop: Any


@dataclass(frozen=True, slots=True)
class OwnerLeaseOver:
    """A renewal attempt that found its owner identity's lease over (#4280).

    ``outcome`` is :data:`LEASE_ENDED`, :data:`LEASE_MISSING` or
    :data:`LEASE_LAPSED`; ``reason`` is the fence reason it gives. ``clock``
    is the lease store's clock reading a renewal that changed no row took
    after its read-back (#4300), so the fence can name how far the clocks
    moved up to it; ``None`` when it took none, as a lapse never does.
    """

    outcome: str
    reason: str
    clock: Any = None

    def __post_init__(self) -> None:
        if self.outcome not in LEASE_OVER_OUTCOMES:
            raise ValueError(f"unknown owner lease outcome {self.outcome!r}")


@dataclass(frozen=True, slots=True)
class OwnerRenewal:
    """One finished renewal attempt for one owner identity.

    ``started`` is the heartbeat's clock (:func:`monotonic_now`) before the
    renewal issued its lease statement, so it is no later than the
    ``renewed_at`` that statement wrote; ``finished`` is the same clock once
    the attempt ended.
    ``poll`` is the owner's inventory, or ``None`` when the attempt failed
    with ``failure`` (the exception's type name). ``control`` is the original
    exception when it carried execution control; the heartbeat attempts no
    renewal after such an attempt. ``over`` is set when the attempt found the
    identity's lease over (#4280), and then neither ``poll`` nor ``failure``
    is. ``phases`` is each phase the attempt entered, in order, with the
    seconds it spent there.
    """

    owner_id: str
    started: float
    finished: float
    poll: Any | None
    failure: str | None
    control: BaseException | None = None
    phases: tuple[tuple[str, float], ...] = ()
    over: OwnerLeaseOver | None = None

    @property
    def accepted(self) -> bool:
        """Whether the renewal returned: its lease statement committed and the
        inventory was read after it (#4280, L4)."""

        return self.failure is None and self.control is None and self.over is None


class OwnerHeartbeat:
    """Renew one owner identity every interval from a dedicated thread.

    ``start``, ``retarget``, ``ensure_running`` and ``stop`` are called on
    the registry's loop; the rest of the work happens on the thread.

    ``lease_seconds`` is the owner lease the renewals keep. With it, an
    attempt that begins a lease or more after its identity's last accepted
    renewal issues nothing and publishes that identity's lease as lapsed
    (#4280, M2), and an attempt that takes a quarter of it or more logs a
    warning naming every phase's duration. Without it, neither happens: the
    registry always passes it.

    ``clock`` is the registry's clock, read through :func:`monotonic_now` for
    every instant the heartbeat records (#4340). ``None``, as production
    passes, reads ``time.monotonic()``.
    """

    def __init__(
        self,
        open_database: DatabaseOpener,
        renew: Renewal,
        *,
        interval_seconds: float,
        lease_seconds: float | None = None,
        clock: MonotonicClock | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("owner heartbeat interval must be positive")
        if lease_seconds is not None and lease_seconds <= 0:
            raise ValueError("owner heartbeat lease must be positive")
        self._open_database = open_database
        self._renew = renew
        self._interval = float(interval_seconds)
        self._lease_seconds = None if lease_seconds is None else float(lease_seconds)
        self._clock = clock
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._host: threading.Thread | None = None
        # Shared with the heartbeat thread.
        self._lock = threading.Lock()
        self._owner_id: str | None = None
        self._in_flight: tuple[str, float] | None = None
        # The phases the attempt in flight has entered, oldest first.
        self._phases: list[_PhaseMark] = []
        self._latest: OwnerRenewal | None = None
        self._latest_renewed: OwnerRenewal | None = None
        # Per owner identity, on the heartbeat rather than its thread, so a
        # restart keeps them (#4280): the newest accepted renewal, and the
        # attempt that found the identity's lease over.
        self._accepted: dict[str, OwnerRenewal] = {}
        self._over: dict[str, OwnerRenewal] = {}
        # The type name of an exception a heartbeat connection's close
        # raised: that connection may still be open, so it stays owned.
        self._connection_failure: str | None = None
        # How many threads were started, when the newest one was, and why
        # the newest one exited without being stopped, or could not start.
        self._launches = 0
        self._launched_at: float | None = None
        self._exit_cause: str | None = None
        self._start_failure: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self, owner_id: str) -> None:
        if self._thread is not None:
            raise RuntimeError("owner heartbeat was already started")
        self._host = threading.current_thread()
        self.retarget(owner_id)
        self._launch()

    def _launch(self) -> None:
        """Start a new thread; a start that raises still counts as a launch.

        The launch is counted, and timed, before ``Thread.start()``, so a
        thread that could not be started is a launch whose thread never ran:
        :meth:`describe` and :meth:`exit_cause` name why until the next
        launch. The exception is raised to the caller.
        """

        thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        with self._lock:
            # Anything the previous thread left in flight ended with it.
            self._in_flight = None
            self._phases = []
            self._exit_cause = None
            self._start_failure = None
            self._launches += 1
            self._launched_at = monotonic_now(self._clock)
        try:
            thread.start()
        except BaseException as error:
            with self._lock:
                self._start_failure = f"{type(error).__name__}: {error}"
            raise
        self._thread = thread

    @property
    def launches(self) -> int:
        """How many heartbeat threads were started: one, until a restart."""

        with self._lock:
            return self._launches

    @property
    def launched_at(self) -> float | None:
        """The heartbeat's clock just before the newest thread was started."""

        with self._lock:
            return self._launched_at

    def exit_cause(self) -> str | None:
        """Why the heartbeat thread exited without being stopped.

        ``None`` while it runs, before it was started, and once it was
        stopped.
        """

        if self._thread is None or self._stopping.is_set() or self.alive:
            return None
        with self._lock:
            cause = self._exit_cause
            start_failure = self._start_failure
        if start_failure is not None:
            return f"a new thread could not be started ({start_failure})"
        return cause or "it exited without recording why"

    def renewed_since_launch(self, owner_id: str) -> bool:
        """Whether the newest thread has renewed ``owner_id`` since it started."""

        with self._lock:
            renewed = self._latest_renewed
            launched_at = self._launched_at
        return (
            renewed is not None
            and launched_at is not None
            and renewed.owner_id == owner_id
            and renewed.started >= launched_at
        )

    def ensure_running(self) -> bool:
        """Start a new thread if the previous one exited without being stopped.

        Returns whether a new thread was started. ``False`` when there was
        nothing to restart (never started, stopped, or still running), and
        when ``Thread.start()`` raised ``RuntimeError`` (the runtime could not
        create a thread): that launch is logged and named by
        :meth:`describe` until the next one.
        """

        if self._thread is None or self._stopping.is_set() or self.alive:
            return False
        logger.warning(
            "Distributed Stop owner heartbeat thread had exited; starting a new one"
        )
        try:
            self._launch()
        except RuntimeError:
            logger.error(
                "Distributed Stop owner heartbeat thread could not be started; "
                "nothing renews the owner lease until one is",
                exc_info=True,
            )
            return False
        return True

    def retarget(self, owner_id: str) -> None:
        """Renew ``owner_id`` from the next renewal on; never the previous one."""

        with self._lock:
            self._owner_id = owner_id

    def enter_phase(self, phase: str) -> None:
        """Record that the renewal in flight has entered ``phase`` now.

        Called by the renewal, on the heartbeat thread, as it enters each of
        :data:`RENEWAL_PHASES`. A phase lasts until the next is entered, so
        naming the phase the attempt is already in changes nothing: a
        PostgreSQL renewal's ``open`` continues the ``open`` of the attempt
        that created its pool, which has not connected yet. Outside an
        attempt it records nothing. An unknown phase name is a programming
        error and raises ``ValueError``.
        """

        if phase not in RENEWAL_PHASES:
            raise ValueError(f"unknown owner renewal phase {phase!r}")
        with self._lock:
            if self._in_flight is None:
                return
            if self._phases and self._phases[-1][0] == phase:
                return
            self._phases.append((phase, monotonic_now(self._clock)))

    def latest(self) -> OwnerRenewal | None:
        """The most recent finished renewal attempt, of whichever owner.

        Once an attempt carries ``control``, it stays the most recent one.
        """

        with self._lock:
            return self._latest

    def latest_renewed(self) -> OwnerRenewal | None:
        """The most recent successful renewal, of whichever owner.

        A later failed attempt never replaces it, so the renewals made while
        the registry's loop was blocked still reach the lease once the loop
        runs again, whatever the attempt just before that was (#3889).
        """

        with self._lock:
            return self._latest_renewed

    def latest_accepted(self, owner_id: str) -> OwnerRenewal | None:
        """The newest accepted renewal of ``owner_id``, by any thread (#4280).

        ``None`` until that identity's first accepted renewal: its lease row
        statement committed and its inventory was read.
        """

        with self._lock:
            return self._accepted.get(owner_id)

    def lease_over(self, owner_id: str) -> OwnerRenewal | None:
        """The attempt that found ``owner_id``'s lease over, or ``None``."""

        with self._lock:
            return self._over.get(owner_id)

    def describe(self, now: float, lease_seconds: float) -> str:
        """Name what the heartbeat is doing, for a fence reason.

        A renewal in flight is named with the phase it is in and how long it
        has been there, for example ``its renewal has been in flight for
        2.0 s, 1.9 s of it in slot_wait``. A finished renewal that took the
        lease or more is named with the phase it spent longest in.
        """

        with self._lock:
            in_flight = self._in_flight
            phase = self._phases[-1] if self._phases else None
            latest = self._latest
            renewed = self._latest_renewed
            launched_at = self._launched_at
            start_failure = self._start_failure
        if self._thread is None:
            return "the heartbeat thread was never started"
        if not self.alive:
            if start_failure is not None and not self._stopping.is_set():
                return f"a new heartbeat thread could not be started ({start_failure})"
            cause = self.exit_cause()
            if cause is None:
                return "the heartbeat thread has exited"
            return f"the heartbeat thread has exited ({cause})"
        if in_flight is not None:
            flight = f"{now - in_flight[1]:.1f} s"
            if phase is not None:
                flight += f", {now - phase[1]:.1f} s of it in {phase[0]}"
            if (
                latest is not None
                and latest.failure is not None
                and (launched_at is None or latest.started >= launched_at)
            ):
                # A retry: name the failure it retries, which may recur.
                return (
                    f"its last renewal failed ({latest.failure}); its retry "
                    f"has been in flight for {flight}"
                )
            return f"its renewal has been in flight for {flight}"
        if latest is None:
            return "it has not finished a renewal"
        if latest.control is not None:
            return (
                f"its last renewal raised execution control ({latest.failure}), "
                "which is never retried"
            )
        if latest.over is not None:
            return (
                f"its last attempt found the owner lease {latest.over.outcome}, "
                "so it renews nothing more for that identity"
            )
        if launched_at is not None and latest.started < launched_at:
            return (
                f"it was restarted {now - launched_at:.1f} s ago and has not "
                "finished a renewal since"
            )
        if latest.failure is not None:
            if renewed is None:
                return f"its last renewal failed ({latest.failure})"
            return (
                f"its last renewal failed ({latest.failure}); its last "
                f"successful one started {now - renewed.started:.1f} s ago"
            )
        took = latest.finished - latest.started
        if took >= lease_seconds:
            if not latest.phases:
                return f"its last renewal took {took:.1f} s"
            name, seconds = max(latest.phases, key=lambda entry: entry[1])
            return f"its last renewal took {took:.1f} s, {seconds:.1f} s of it in {name}"
        return f"its last renewal finished {now - latest.finished:.1f} s ago"

    def unretired(self) -> str | None:
        """Why the heartbeat still holds a thread or connection, or ``None``."""

        if self.alive:
            return "its thread has not exited"
        with self._lock:
            failure = self._connection_failure
        if failure is not None:
            return f"its database connection did not close ({failure})"
        return None

    def retirement_error(self) -> TimeoutError | None:
        """Retirement debt for a heartbeat that has not released everything.

        ``None`` once its thread has exited and every connection it opened
        closed. Otherwise the error names this heartbeat and its thread as
        still owned, so its caller keeps them rather than reporting them
        closed.
        """

        reason = self.unretired()
        if reason is None:
            return None
        error = TimeoutError(
            f"Distributed Stop owner heartbeat has not retired: {reason}"
        )
        error._kestrel_native_retirement_debts = ((self, self._thread),)
        return error

    async def stop(self, *, timeout: float) -> bool:
        """Stop the thread and wait up to ``timeout`` for it to exit.

        A renewal in flight finishes, and the thread closes its connection,
        before it exits. Returns whether it retired: its thread exited in
        time and every connection it opened closed. When it did not, the
        caller still owns both; :meth:`retirement_error` names them, and a
        later ``stop`` waits again. The wait takes no worker from the loop's
        default executor, so blocking work occupying them cannot extend it.
        """

        thread = self._thread
        self._stopping.set()
        if thread is None:
            return True
        with self._lock:
            loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass  # its loop already closed: the thread is exiting
        await _wait_for_exit(thread, timeout)
        unretired = self.unretired()
        if unretired is not None:
            logger.warning(
                "Distributed Stop owner heartbeat did not retire within "
                "%.1f s: %s",
                timeout,
                unretired,
            )
            return False
        return True

    # -- heartbeat thread --------------------------------------------------

    def _run(self) -> None:
        try:
            asyncio.run(self._beat_until_stopped())
        except BaseException as error:
            if self._stopping.is_set():
                # stop() reports this through unretired().
                logger.error(
                    "Distributed Stop owner heartbeat failed while stopping",
                    exc_info=True,
                )
                return
            with self._lock:
                self._exit_cause = f"it raised {type(error).__name__}"
            # A thread's death is otherwise only printed to stderr. The
            # registry reports it too, and restarts it for new work.
            logger.critical(
                "Distributed Stop owner heartbeat thread died; nothing renews "
                "the owner lease until it is restarted",
                exc_info=True,
            )
        else:
            if not self._stopping.is_set():
                with self._lock:
                    self._exit_cause = "the thread that started it has ended"

    async def _beat_until_stopped(self) -> None:
        wake = asyncio.Event()
        with self._lock:
            self._loop = asyncio.get_running_loop()
            self._wake = wake
        failing = False
        host = self._host
        connection = AsyncExitStack()
        try:
            database = None
            while not self._stopping.is_set() and host.is_alive():
                with self._lock:
                    latest = self._latest
                    # A control-bearing failure is never retried, by this
                    # thread or one ensure_running() starts after it.
                    halted = latest is not None and latest.control is not None
                    owner_id = self._owner_id
                    # Read before any statement is issued (#4280, M1).
                    started = monotonic_now(self._clock)
                    # An identity whose lease is over gets nothing further;
                    # the thread waits for the next identity (#4280).
                    over = owner_id in self._over
                    accepted = self._accepted.get(owner_id)
                    lapsed = (
                        not halted
                        and not over
                        and accepted is not None
                        and self._lease_seconds is not None
                        and started - accepted.started >= self._lease_seconds
                    )
                    attempt = not halted and not over and not lapsed
                    if attempt:
                        self._in_flight = (owner_id, started)
                        self._phases = (
                            [(PHASE_OPEN, started)] if database is None else []
                        )
                    # This thread's own newest attempt at that identity, if
                    # it failed without control, is why it lapsed (#4280).
                    failed = (
                        latest.failure
                        if lapsed
                        and latest is not None
                        and latest.owner_id == owner_id
                        and latest.failure is not None
                        and latest.control is None
                        and self._launched_at is not None
                        and latest.started >= self._launched_at
                        else None
                    )
                if lapsed:
                    # M2: no statement once the identity's last accepted
                    # renewal began a lease or more before this attempt.
                    reason = (
                        f"owner lease not renewed for "
                        f"{started - accepted.started:.1f} s (lease is "
                        f"{self._lease_seconds:.1f} s): the heartbeat's next "
                        "attempt began a lease or more after its last "
                        "accepted renewal, so it renewed nothing; "
                        + _lapse_cause(accepted, started, self._lease_seconds)
                    )
                    if failed is not None:
                        reason += f"; its last renewal failed ({failed})"
                    self._publish_over(
                        owner_id, started, OwnerLeaseOver(LEASE_LAPSED, reason)
                    )
                elif attempt:
                    poll = failure = control = over_found = None
                    try:
                        if database is None:
                            # ``open`` lasts until the renewal names its
                            # next phase.
                            database = await connection.enter_async_context(
                                self._open_database()
                            )
                        poll = await self._renew(database, owner_id)
                        if isinstance(poll, OwnerLeaseOver):
                            over_found, poll = poll, None
                    except BaseException as error:
                        if is_execution_control_error(error):
                            control = error
                        elif not isinstance(error, Exception):
                            raise
                        failure = type(error).__name__
                        if control is not None:
                            logger.error(
                                "Distributed Stop owner heartbeat renewal raised "
                                "execution control (%s); it is never retried, and "
                                "the registry fences on it",
                                failure,
                                exc_info=(type(error), error, error.__traceback__),
                            )
                        elif not failing:
                            logger.warning(
                                "Distributed Stop owner heartbeat could not renew "
                                "the owner lease (%s); retrying every %.2f s",
                                failure,
                                self._interval,
                                exc_info=(type(error), error, error.__traceback__),
                            )
                        failing = True
                    else:
                        if failing and over_found is None:
                            logger.warning(
                                "Distributed Stop owner heartbeat renews the "
                                "owner lease again"
                            )
                        failing = False
                    finished = monotonic_now(self._clock)
                    with self._lock:
                        renewal = OwnerRenewal(
                            owner_id,
                            started,
                            finished,
                            poll,
                            failure,
                            control,
                            _phase_durations(self._phases, finished),
                            over_found,
                        )
                        self._in_flight = None
                        self._phases = []
                        self._latest = renewal
                        if renewal.accepted:
                            self._latest_renewed = renewal
                            self._accepted[owner_id] = renewal
                        elif over_found is not None:
                            self._over[owner_id] = renewal
                    if over_found is not None:
                        _log_over(renewal)
                    self._warn_if_slow(renewal)
                    if control is not None and not isinstance(control, Exception):
                        # Published first, so the registry still retains it.
                        raise control
                try:
                    await asyncio.wait_for(wake.wait(), timeout=self._interval)
                except TimeoutError:
                    pass
        finally:
            try:
                await connection.aclose()
            except BaseException as error:
                with self._lock:
                    self._connection_failure = type(error).__name__
                raise
            finally:
                with self._lock:
                    self._loop = None
                    self._wake = None

    def _publish_over(
        self, owner_id: str, started: float, over: OwnerLeaseOver
    ) -> None:
        """Record an attempt that issued nothing because the lease is over."""

        with self._lock:
            renewal = OwnerRenewal(
                owner_id, started, monotonic_now(self._clock), None, None, over=over
            )
            self._latest = renewal
            self._over[owner_id] = renewal
        _log_over(renewal)

    def _warn_if_slow(self, renewal: OwnerRenewal) -> None:
        """Log one warning for a finished attempt that took a quarter lease."""

        lease = self._lease_seconds
        took = renewal.finished - renewal.started
        if lease is None or took < lease * _SLOW_RENEWAL_LEASE_FRACTION:
            return
        phases = ", ".join(
            f"{name} {seconds:.2f} s" for name, seconds in renewal.phases
        )
        logger.warning(
            "Distributed Stop owner renewal was slow: it took %.2f s (lease is "
            "%.1f s) and %s. Its phases: %s",
            took,
            lease,
            _attempt_outcome(renewal),
            phases or "none named",
        )


def _attempt_outcome(renewal: OwnerRenewal) -> str:
    """How a finished attempt ended, as the slow-renewal warning names it.

    A declined attempt, one that found its identity's lease over (ended or
    missing), carries no failure but renewed nothing, so it is named from
    ``over`` (#4337).
    """

    if renewal.failure is not None:
        return f"failed ({renewal.failure})"
    if renewal.over is not None:
        return (
            f"declined: it found the lease {renewal.over.outcome}, so it "
            "renewed nothing"
        )
    return "renewed"


def _lapse_cause(accepted: OwnerRenewal, started: float, lease: float) -> str:
    """Where a lapsed identity's lease went, from its last accepted renewal.

    ``accepted`` is that renewal, kept per identity on the heartbeat with
    each phase it entered and the seconds it spent there; ``started`` is when
    the attempt that found the lapse began. A renewal that took the lease or more is named as slow, with the
    phase it spent longest in. Otherwise it finished on time and the gap came
    after it, which is named with its length. The longest phase is named too
    once the renewal took a quarter lease or more, as a slow renewal's
    warning does (#4300). Built from this record only, never from
    :meth:`OwnerHeartbeat.describe`, which reads the thread as it is now.
    """

    took = accepted.finished - accepted.started
    spent = ""
    if accepted.phases and took >= lease * _SLOW_RENEWAL_LEASE_FRACTION:
        name, seconds = max(accepted.phases, key=lambda entry: entry[1])
        spent = f", {seconds:.1f} s of it in {name}"
    if took >= lease:
        return (
            f"its last accepted renewal took {took:.1f} s{spent}, so the lease "
            "ran out inside it"
        )
    return (
        f"its last accepted renewal finished on time, taking {took:.1f} "
        f"s{spent}, and the gap came after it: the next attempt began "
        f"{started - accepted.finished:.1f} s after it finished"
    )


def _log_over(renewal: OwnerRenewal) -> None:
    """Log, once per identity, that its lease is over and why."""

    logger.warning(
        "Distributed Stop owner lease is %s (%s); the heartbeat renews nothing "
        "more for that identity and the registry fences on it",
        renewal.over.outcome,
        renewal.over.reason,
    )


def _phase_durations(
    marks: list[_PhaseMark], finished: float
) -> tuple[tuple[str, float], ...]:
    """Each phase in ``marks`` with the seconds until the next began."""

    ends = [began for _name, began in marks[1:]] + [finished]
    return tuple(
        (name, end - began) for (name, began), end in zip(marks, ends)
    )


async def _wait_for_exit(thread: threading.Thread, timeout: float) -> None:
    """Wait up to ``timeout`` seconds for ``thread`` to exit, on this loop."""

    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(timeout, 0.0)
    while thread.is_alive():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(_EXIT_POLL_SECONDS, remaining))


__all__ = [
    "LEASE_ENDED",
    "LEASE_LAPSED",
    "LEASE_MISSING",
    "PHASE_CLOCK",
    "PHASE_COMMIT",
    "PHASE_INVENTORY",
    "PHASE_OPEN",
    "PHASE_SLOT_WAIT",
    "PHASE_WRITE",
    "RENEWAL_PHASES",
    "HeartbeatDatabases",
    "MonotonicClock",
    "OwnerHeartbeat",
    "OwnerLeaseOver",
    "OwnerRenewal",
    "PhaseReporter",
    "heartbeat_database_opener",
    "independent_database_opener",
    "monotonic_now",
]
