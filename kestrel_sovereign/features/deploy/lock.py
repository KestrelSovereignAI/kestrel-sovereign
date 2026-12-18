"""The release lock that serialises stop-the-world deploys (#4412 L4).

Architect ruling rv-4412-1, item 5: one release runs per environment at a
time, under a lease kept in one object of an SDK ``ObjectStore``. There is one
implementation, built only on the store's conditional writes:
``save_if_absent`` creates the record the first time, and
``write_if_version_matches`` acquires, renews, releases and fails it. No
backend has lock code of its own, and a native lease (an Azure Blob lease)
is not used: one implementation tested on every store is preferred to one
that the server times on only one.

The record
----------
One JSON object holds the lock's whole state, in its bytes and never in
metadata, because S3 derives an object's version from its bytes:

* ``state``: ``held``, ``released`` or ``failed_hold``.
* ``holder`` and ``release_id``: who holds it, for which release.
* ``token``: the fencing token, an integer that grows by one at each
  acquisition and is never reset. Release keeps it: the record is marked
  released, never deleted, so the next acquisition counts on from it.
* ``nonce``: 128 random bits chosen at each acquisition, and ``seq``, which
  each later write of that acquisition increments. No two writes ever store
  the same bytes, so on a store whose versions are derived from content
  (``versions_unique_per_write`` false, S3) a stale holder's version never
  becomes current again: storing the bytes it last saw would take its nonce
  and its sequence number (the ABA case). The token alone would not do:
  it starts over if the object is ever deleted.
* ``acquired_at``, ``renewed_at`` and ``expires_at``: wall-clock times in
  UTC. ``expires_at`` is ``renewed_at`` plus the TTL.

Leases and clocks (Q6)
----------------------
The numbers are module constants, not profile settings: no profile has a
reason to differ, and :class:`LockTiming` refuses any set that breaks the
inequalities below.

* ``MAX_CLOCK_SKEW`` = 30 s is the stated bound on how far two hosts' wall
  clocks may disagree. NTP keeps cloud runners and laptops within a second;
  30 s also covers a laptop whose sync lapsed for a while.
* ``LOCK_SKEW_MARGIN`` = 60 s, at least ``MAX_CLOCK_SKEW``.
* ``MAX_MUTATING_CALL`` = 10 min is the longest a single mutating provider
  call may run: a revision create or traffic change completes in one to five
  minutes on Container Apps and Cloud Run. The strategy that holds the lock
  (L5) bounds each call it makes to this.
* ``LOCK_TTL`` = 15 min, longer than the longest mutating call plus the skew
  margin, as the ruling requires.
* ``LOCK_RENEWAL_INTERVAL`` = 30 s, a thirtieth of the TTL.
* ``LOCK_STORE_CALL_TIMEOUT`` = 20 s for each store call. A lock object is a
  few hundred bytes; a call that takes longer has failed.

A contender takes over a lease that was not released only once its own wall
clock is past ``expires_at`` plus the skew margin. The holder stops starting
mutations, and treats the lease as lost, once its hold window has passed
since the write that last confirmed the lease was issued::

    hold window = TTL - skew margin - longest mutating call   (4 min)

It measures that elapsed time on both its monotonic clock and its wall clock
and takes the larger, because a host that sleeps stops the monotonic clock
and not the wall clock. A mutation started inside the window therefore ends
before ``issued + TTL - skew margin``, while no contender can take over
before ``issued + TTL + skew margin - MAX_CLOCK_SKEW``, which is later. The
window must also outlast one renewal interval plus one store call, so a
healthy holder renews long before it closes. ``test_deploy_lock`` pins
these numbers and the inequalities.

The holder also stops at once when a renewal is refused, or when its outcome
cannot be confirmed (X3): such a renewal is never re-issued, and the lease
is lost. :meth:`DeployLock.assert_held` is what a strategy calls before each
mutation; it raises :class:`DeployLockLostError` from then on.

Ending a lease
--------------
A store call the lock gave up on can still land: the provider client keeps
sending, and may retry, after the lock has read the record back and found
the write missing. Every write names the version it replaces, so a late one
lands only if nothing else was written since, and then the record it leaves
is this acquisition's own (same holder, nonce and token, a higher ``seq``).
:meth:`DeployLock.release` and :meth:`DeployLock.fail_hold` therefore write
over a record that is their own acquisition's late renewal, once, instead
of reporting the lease lost to themselves.

``failed_hold`` is the one state that must not be left unrecorded: a lease
that simply expires lets the next release run against a schema a failed one
may have moved. So :meth:`DeployLock.fail_hold` tries again, every renewal
interval, while its outcome cannot be confirmed, until the lease's own
takeover point, and then raises. Each attempt is a new write conditional on
the version last confirmed, read back like any other: at most one can land,
and a later attempt recognises an earlier one that did. A release is not
retried: a lease that is not released expires, which is safe.

What this does not guarantee
----------------------------
Cloud provider APIs do not check fencing tokens. The lease stops a holder
from *starting* a mutation once it cannot prove it holds the lock, and the
numbers above make a call it did start end before anyone can take over, if
the call returns within ``MAX_MUTATING_CALL`` and the clocks are within
``MAX_CLOCK_SKEW``. A request the provider receives after its caller gave up
on it, or a host whose clock is wrong by more than the bound, can still
overlap another release. This is the strongest guarantee available without
fencing at the provider; the token records which acquisition did what.

Uncertain outcomes (X3) and reads (X4)
--------------------------------------
A conditional write that raises anything but a contract refusal, or times
out, has an unknown outcome: the record is read back and compared with the
exact bytes the write carried, never re-issued. A refusal is read back too,
because a provider client that retried after losing a response can report a
refusal of its own earlier, successful attempt. If the read-back fails, the
lock is reported as not held, with :class:`DeployLockUncertainError`. Every
read raises on failure: a record is absent only when the store said so.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional, TypeVar

from kestrel_sdk.objectstore import (
    ConditionalWriteRefusedError,
    ObjectNotFoundError,
    ObjectStore,
    ObjectStoreError,
)

from .models import DeployManagerError

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# ---------------------------------------------------------------------------
# Q6: the lease's numbers. The module docstring justifies each one.
# ---------------------------------------------------------------------------

#: The most two hosts' wall clocks are assumed to disagree by.
MAX_CLOCK_SKEW = timedelta(seconds=30)
#: Added to ``expires_at`` before a contender may take over, and taken off
#: the holder's own window. At least ``MAX_CLOCK_SKEW``.
LOCK_SKEW_MARGIN = timedelta(seconds=60)
#: The longest a single mutating provider call made under the lock may run.
MAX_MUTATING_CALL = timedelta(minutes=10)
#: How long one acquisition or renewal keeps the lease.
LOCK_TTL = timedelta(minutes=15)
#: How long the holder waits after one renewal before the next.
LOCK_RENEWAL_INTERVAL = timedelta(seconds=30)
#: How long a single store call may take before its outcome is unknown.
LOCK_STORE_CALL_TIMEOUT = timedelta(seconds=20)

#: How many times a read retries when the record changes between its calls.
READ_ATTEMPTS = 3
#: The record format. A record of any other schema is refused, never parsed.
RECORD_SCHEMA = 1
RECORD_CONTENT_TYPE = "application/json"
_NONCE_BYTES = 16
_MAX_LABEL = 256
_MAX_REASON = 1024
#: The longest ``reason`` a ``failed_hold`` records.
MAX_LOCK_REASON = _MAX_REASON
#: The longest ``note`` an operator's clear records.
MAX_CLEAR_NOTE = _MAX_REASON // 2


@dataclass(frozen=True)
class LockTiming:
    """The lease's numbers, checked against each other when built.

    Production uses :data:`DEFAULT_LOCK_TIMING`, built from the module
    constants. Tests build smaller ones; any set must satisfy the same
    inequalities.
    """

    ttl: timedelta = LOCK_TTL
    skew_margin: timedelta = LOCK_SKEW_MARGIN
    max_clock_skew: timedelta = MAX_CLOCK_SKEW
    max_mutating_call: timedelta = MAX_MUTATING_CALL
    renewal_interval: timedelta = LOCK_RENEWAL_INTERVAL
    store_call_timeout: timedelta = LOCK_STORE_CALL_TIMEOUT

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not timedelta:
                raise TypeError(f"LockTiming.{item.name} must be a timedelta")
            if value <= timedelta(0):
                raise ValueError(f"LockTiming.{item.name} must be positive")
        if self.skew_margin < self.max_clock_skew:
            raise ValueError(
                f"the skew margin {self.skew_margin} is smaller than the clock-skew "
                f"bound {self.max_clock_skew} it must cover"
            )
        needed = self.renewal_interval + self.store_call_timeout
        if self.hold_window <= needed:
            raise ValueError(
                f"the hold window (TTL {self.ttl} - skew margin {self.skew_margin} - "
                f"longest mutating call {self.max_mutating_call} = {self.hold_window}) "
                f"must outlast a renewal interval plus a store call ({needed})"
            )

    @property
    def hold_window(self) -> timedelta:
        """How long after its last confirmed write the holder may start a mutation."""
        return self.ttl - self.skew_margin - self.max_mutating_call


DEFAULT_LOCK_TIMING = LockTiming()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DeployLockError(DeployManagerError):
    """Base class of every deploy-lock refusal."""


class DeployLockLocationError(DeployLockError):
    """The profile names no usable lock location, or it does not exist."""


class DeployLockCorruptError(DeployLockError):
    """The lock record cannot be read as a lock record; it is never overwritten."""


class DeployLockUncertainError(DeployLockError):
    """A store call failed and its outcome could not be confirmed.

    The lock is not held by this caller, and nothing may be mutated.
    """


class DeployLockContendedError(DeployLockError):
    """Another writer changed the record while this write was being made."""


class DeployLockHeldError(DeployLockError):
    """Another release holds the lock and its lease has not expired."""

    def __init__(self, message: str, record: "LockRecord") -> None:
        super().__init__(message)
        self.record = record


class DeployLockFailedHoldError(DeployLockHeldError):
    """The lock is in ``failed_hold``: only an operator's clear releases it."""


class DeployLockNotHeldError(DeployLockError):
    """This ``DeployLock`` holds no lease: it was never acquired, or has ended."""


class DeployLockLostError(DeployLockNotHeldError):
    """The holder can no longer prove its lease, so no new mutation may start."""


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


class LockState(Enum):
    HELD = "held"
    RELEASED = "released"
    #: Left by a release that failed at or after its migration was submitted.
    #: It never expires; only :func:`clear_failed_hold` releases it.
    FAILED_HOLD = "failed_hold"


_RECORD_FIELDS = frozenset(
    {
        "schema",
        "state",
        "holder",
        "release_id",
        "token",
        "nonce",
        "seq",
        "acquired_at",
        "renewed_at",
        "expires_at",
        "reason",
    }
)


def _label(name: str, value: object, limit: int = _MAX_LABEL) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str")
    if not value or value != value.strip() or len(value) > limit or not value.isprintable():
        raise ValueError(
            f"{name} must be 1 to {limit} printable characters without surrounding spaces"
        )
    return value


def _utc(name: str, value: object) -> datetime:
    if type(value) is not datetime:
        raise TypeError(f"{name} must be a datetime")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a UTC datetime")
    return value


@dataclass(frozen=True)
class LockRecord:
    """One state of the lock object, exactly as stored."""

    state: LockState
    holder: str
    release_id: str
    token: int
    nonce: str
    seq: int
    acquired_at: datetime
    renewed_at: datetime
    expires_at: datetime
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.state) is not LockState:
            raise TypeError("LockRecord.state must be a LockState")
        _label("holder", self.holder)
        _label("release_id", self.release_id)
        if type(self.token) is not int or self.token < 1:
            raise ValueError("LockRecord.token must be a positive int")
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("LockRecord.seq must be a non-negative int")
        if (
            type(self.nonce) is not str
            or len(self.nonce) != 2 * _NONCE_BYTES
            or any(char not in "0123456789abcdef" for char in self.nonce)
        ):
            raise ValueError(f"LockRecord.nonce must be {2 * _NONCE_BYTES} lowercase hex digits")
        for name in ("acquired_at", "renewed_at", "expires_at"):
            _utc(f"LockRecord.{name}", getattr(self, name))
        if self.reason is not None:
            _label("reason", self.reason, _MAX_REASON)

    def to_dict(self) -> dict[str, Any]:
        """The record as stored, a JSON object."""
        return {
            "schema": RECORD_SCHEMA,
            "state": self.state.value,
            "holder": self.holder,
            "release_id": self.release_id,
            "token": self.token,
            "nonce": self.nonce,
            "seq": self.seq,
            "acquired_at": self.acquired_at.isoformat(timespec="microseconds"),
            "renewed_at": self.renewed_at.isoformat(timespec="microseconds"),
            "expires_at": self.expires_at.isoformat(timespec="microseconds"),
            "reason": self.reason,
        }

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes, *, where: str) -> "LockRecord":
        """Parse a stored record, refusing anything that is not exactly one."""
        try:
            document = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise DeployLockCorruptError(f"the deploy lock at {where} is not JSON") from error
        if type(document) is not dict or set(document) != _RECORD_FIELDS:
            raise DeployLockCorruptError(
                f"the deploy lock at {where} does not have exactly the record's fields"
            )
        if document["schema"] != RECORD_SCHEMA or type(document["schema"]) is not int:
            raise DeployLockCorruptError(
                f"the deploy lock at {where} has schema {document['schema']!r}; "
                f"this version reads only schema {RECORD_SCHEMA}"
            )
        try:
            return cls(
                state=LockState(document["state"]),
                holder=document["holder"],
                release_id=document["release_id"],
                token=document["token"],
                nonce=document["nonce"],
                seq=document["seq"],
                acquired_at=_parse_time(document["acquired_at"]),
                renewed_at=_parse_time(document["renewed_at"]),
                expires_at=_parse_time(document["expires_at"]),
                reason=document["reason"],
            )
        except (TypeError, ValueError) as error:
            raise DeployLockCorruptError(
                f"the deploy lock at {where} is not a valid record: {error}"
            ) from error

    def is_ours(self, other: "LockRecord") -> bool:
        """Whether ``other`` was written by the same acquisition as this record."""
        return (other.holder, other.nonce, other.token) == (self.holder, self.nonce, self.token)

    def free_after(self, timing: LockTiming) -> datetime:
        """When a contender's wall clock may treat an unreleased lease as expired."""
        return self.expires_at + timing.skew_margin


def _parse_time(value: object) -> datetime:
    if type(value) is not str:
        raise TypeError("a record time must be a string")
    return _utc("a record time", datetime.fromisoformat(value))


def _new_nonce() -> str:
    return secrets.token_hex(_NONCE_BYTES)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Where the record lives
# ---------------------------------------------------------------------------


#: Exceptions a transport class must not cover: a contract refusal, defects,
#: and cancellation.
_NEVER_TRANSPORT: tuple[type[BaseException], ...] = (
    ConditionalWriteRefusedError,
    TypeError,
    ValueError,
    asyncio.CancelledError,
)


def _declared_unique_versions(store: object) -> bool:
    declared = getattr(type(store), "versions_unique_per_write", None)
    if type(declared) is not bool:
        raise DeployLockLocationError(
            f"{type(store).__qualname__} does not declare versions_unique_per_write "
            "(kestrel-sovereign-sdk 0.59.0 or later); the deploy lock refuses a store "
            "that does not say whether its versions can repeat"
        )
    return declared


@dataclass(frozen=True)
class DeployLockTarget:
    """The object that holds one environment's lock record, and how to reach it.

    ``transport_errors`` names the provider client's own exception classes,
    which the ``ObjectStore`` contract lets propagate unchanged: a call that
    raises one of them, an ``ObjectStoreError`` other than a contract outcome,
    or an ``OSError`` (a timeout included) has an unknown outcome. Anything
    else is a defect and propagates. :mod:`.lock_store` builds targets from a
    profile; tests build them directly.
    """

    store: ObjectStore
    key: str
    where: str
    transport_errors: tuple[type[BaseException], ...] = ()

    def __post_init__(self) -> None:
        # The declaration first: the protocol check would refuse an undeclared
        # store too, but without saying why.
        _declared_unique_versions(self.store)
        if not isinstance(self.store, ObjectStore):
            raise TypeError("DeployLockTarget.store must implement the SDK ObjectStore protocol")
        _label("DeployLockTarget.key", self.key, 1024)
        _label("DeployLockTarget.where", self.where, 2048)
        if type(self.transport_errors) is not tuple:
            raise TypeError("DeployLockTarget.transport_errors must be a tuple of exception classes")
        for error in self.transport_errors:
            if not (isinstance(error, type) and issubclass(error, BaseException)):
                raise TypeError(f"{error!r} is not an exception class")
            if any(issubclass(caught, error) for caught in _NEVER_TRANSPORT):
                raise ValueError(
                    f"{error.__qualname__} is too broad to name a transport failure: it "
                    "would also catch contract refusals or defects"
                )

    @property
    def versions_unique_per_write(self) -> bool:
        return _declared_unique_versions(self.store)


@dataclass(frozen=True)
class StoredObject:
    """One object's bytes, with the version they were read at."""

    version: str
    raw: bytes


@dataclass(frozen=True)
class ConditionalWrite:
    """A conditional write's outcome: landed with ``version``, or did not.

    When it did not land, ``failure`` says why and ``observed`` is what the
    read-back found (``None`` if the object is absent).
    """

    version: Optional[str]
    failure: Optional[BaseException] = None
    observed: Optional[StoredObject] = None


class StoreObjectIO:
    """Reads and conditionally writes one object in a deploy lock's store.

    The one implementation of a timed store call, a consistent read and a
    conditional write read back when its outcome is unknown (X3). The lock
    record uses it, and so do the release records kept beside it
    (:mod:`.release_ledger`). ``noun`` names the object in errors,
    ``uncertain`` is the error raised for a call whose outcome is unknown,
    and ``unconfirmed`` says what a write that cannot be read back leaves.
    """

    def __init__(
        self,
        target: DeployLockTarget,
        timing: LockTiming,
        *,
        noun: str,
        uncertain: type[DeployManagerError],
        unconfirmed: str,
    ) -> None:
        self.target = target
        self._noun = noun
        self._uncertain_error = uncertain
        self._unconfirmed = unconfirmed
        self._timeout = timing.store_call_timeout.total_seconds()
        self._uncertain: tuple[type[BaseException], ...] = (
            ObjectStoreError,
            OSError,
            *target.transport_errors,
        )

    @property
    def describe(self) -> str:
        """``<noun> at <where>``, as errors name the object."""
        return f"{self._noun} at {self.target.where}"

    async def call(self, operation: str, function: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(function, *args, **kwargs), self._timeout
            )
        except (ConditionalWriteRefusedError, ObjectNotFoundError):
            raise
        except self._uncertain as error:
            raise self._uncertain_error(
                f"{operation} on {self.describe} failed with "
                f"{type(error).__name__}; its outcome is unknown"
            ) from error

    async def read_object(self) -> Optional[StoredObject]:
        """Return the bytes and their version, or ``None`` if the store says it is absent.

        The version is read before and after the bytes; the pair is returned
        only when both agree, so the bytes are the version's own.
        """
        store, key = self.target.store, self.target.key
        for _ in range(READ_ATTEMPTS):
            before = await self.call("head", store.head, key)
            if before is None:
                return None
            try:
                raw = await self.call("load", store.load, key)
            except ObjectNotFoundError:
                continue
            after = await self.call("head", store.head, key)
            if after is not None and after.version == before.version:
                return StoredObject(before.version, raw)
        raise self._uncertain_error(
            f"{self.describe} changed during each of {READ_ATTEMPTS} reads; its state "
            "is unknown"
        )

    async def write_object(self, data: bytes, *, expected_version: Optional[str]) -> ConditionalWrite:
        """Store ``data`` if the object is absent or at ``expected_version``.

        A write that did not report success is read back and compared with
        the bytes it carried (X3); it is never re-issued.

        Raises:
            ``uncertain``: the write's outcome is unknown and the read-back
                failed too.
        """
        store, key = self.target.store, self.target.key
        failure: BaseException
        try:
            if expected_version is None:
                stat = await self.call(
                    "save_if_absent",
                    store.save_if_absent,
                    key,
                    data,
                    content_type=RECORD_CONTENT_TYPE,
                )
            else:
                stat = await self.call(
                    "write_if_version_matches",
                    store.write_if_version_matches,
                    key,
                    data,
                    expected_version=expected_version,
                    content_type=RECORD_CONTENT_TYPE,
                )
            return ConditionalWrite(stat.version)
        except ConditionalWriteRefusedError as refused:
            failure = refused
        except self._uncertain_error as uncertain:
            failure = uncertain
        try:
            observed = await self.read_object()
        except self._uncertain_error as read_failure:
            raise self._uncertain_error(
                f"a write to {self.describe} did not confirm ({type(failure).__name__}) "
                f"and reading it back failed too; {self._unconfirmed}"
            ) from read_failure
        if observed is not None and observed.raw == data:
            logger.warning(
                "Write to %s reported %s, but the read-back found its own bytes stored: "
                "it landed",
                self.describe,
                type(failure).__name__,
            )
            return ConditionalWrite(observed.version)
        return ConditionalWrite(None, failure, observed)


@dataclass(frozen=True)
class _Observed:
    version: str
    raw: bytes
    record: LockRecord


@dataclass(frozen=True)
class _WriteResult:
    """A conditional write's outcome: landed with ``version``, or did not."""

    version: Optional[str]
    failure: Optional[BaseException] = None
    observed: Optional[_Observed] = None


class _RecordIO:
    """Reads and conditionally writes the lock record; every lock path uses this."""

    def __init__(self, target: DeployLockTarget, timing: LockTiming) -> None:
        self.target = target
        self._io = StoreObjectIO(
            target,
            timing,
            noun="the deploy lock",
            uncertain=DeployLockUncertainError,
            unconfirmed="the lock is not held",
        )

    async def call(self, operation: str, function: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        return await self._io.call(operation, function, *args, **kwargs)

    def _parse(self, found: StoredObject) -> _Observed:
        return _Observed(
            found.version, found.raw, LockRecord.from_bytes(found.raw, where=self.target.where)
        )

    async def read(self) -> Optional[_Observed]:
        """Return the record and its version, or ``None`` if the store says it is absent."""
        found = await self._io.read_object()
        return None if found is None else self._parse(found)

    async def write(self, record: LockRecord, *, expected_version: Optional[str]) -> _WriteResult:
        """Store ``record`` if the object is absent or at ``expected_version``.

        Raises:
            DeployLockUncertainError: the write's outcome is unknown and the
                read-back failed too.
            DeployLockCorruptError: the read-back found a record it cannot parse.
        """
        written = await self._io.write_object(record.to_bytes(), expected_version=expected_version)
        observed = None if written.observed is None else self._parse(written.observed)
        return _WriteResult(written.version, written.failure, observed)


# ---------------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------------


class _Phase(Enum):
    NEW = "not acquired"
    HELD = "held"
    LOST = "lost"
    RELEASED = "released"
    FAILED_HOLD = "in failed_hold"


@dataclass(frozen=True)
class _Lease:
    record: LockRecord
    version: str
    #: The monotonic clock when the write confirming ``record`` was issued;
    #: ``record.renewed_at`` is the wall clock at the same moment.
    issued: float


def _describe(record: LockRecord) -> str:
    return (
        f"{record.state.value} by {record.holder!r} for release {record.release_id!r} "
        f"(token {record.token}, expires {record.expires_at.isoformat()})"
    )


class DeployLock:
    """One acquisition of one environment's release lock.

    Use one instance per release: :meth:`acquire` once, then :meth:`renew`
    (or let :meth:`hold` renew), call :meth:`assert_held` before every
    mutation, and end with :meth:`release` or :meth:`fail_hold`.
    """

    def __init__(
        self,
        target: DeployLockTarget,
        *,
        holder: str,
        timing: LockTiming = DEFAULT_LOCK_TIMING,
        wall_clock: Callable[[], datetime] = _utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(target) is not DeployLockTarget:
            raise TypeError("target must be a DeployLockTarget")
        if type(timing) is not LockTiming:
            raise TypeError("timing must be a LockTiming")
        self._holder = _label("holder", holder)
        self._target = target
        self._timing = timing
        self._wall_clock = wall_clock
        self._monotonic = monotonic
        self._io = _RecordIO(target, timing)
        self._phase = _Phase.NEW
        self._lease: Optional[_Lease] = None
        self._lost_reason: Optional[str] = None
        self._write_lock = asyncio.Lock()

    @property
    def holder(self) -> str:
        return self._holder

    @property
    def target(self) -> DeployLockTarget:
        return self._target

    @property
    def timing(self) -> LockTiming:
        """The lease's numbers; a strategy bounds each mutating call by ``max_mutating_call``."""
        return self._timing

    @property
    def record(self) -> Optional[LockRecord]:
        """The record this lock last confirmed stored, if it has one."""
        return None if self._lease is None else self._lease.record

    def _now(self) -> datetime:
        return _utc("wall_clock()", self._wall_clock())

    def _elapsed(self, lease: _Lease) -> timedelta:
        """Time since ``lease`` was issued, by whichever clock says more."""
        monotonic = timedelta(seconds=self._monotonic() - lease.issued)
        wall = self._now() - lease.record.renewed_at
        return max(monotonic, wall)

    def _lose(self, reason: str) -> None:
        if self._phase is _Phase.HELD:
            self._phase = _Phase.LOST
            self._lost_reason = reason
            logger.error("Deploy lock at %s lost: %s", self._target.where, reason)

    def _require_live(self, action: str) -> _Lease:
        if self._phase is _Phase.HELD and self._lease is not None:
            elapsed = self._elapsed(self._lease)
            if elapsed > self._timing.hold_window:
                self._lose(
                    f"no write has confirmed the lease for {elapsed}, longer than its "
                    f"hold window of {self._timing.hold_window}"
                )
            else:
                return self._lease
        if self._phase is _Phase.LOST:
            raise DeployLockLostError(
                f"cannot {action}: the deploy lock at {self._target.where} was lost: "
                f"{self._lost_reason}"
            )
        raise DeployLockNotHeldError(
            f"cannot {action}: this deploy lock at {self._target.where} is {self._phase.value}"
        )

    def assert_held(self) -> int:
        """Return the fencing token if a mutation may start now; raise otherwise.

        A strategy calls this immediately before each mutating provider call
        and records the token it returns with what it did.

        Raises:
            DeployLockLostError: a renewal was refused or could not be
                confirmed, or the hold window passed without one.
            DeployLockNotHeldError: the lock was never acquired, or was
                released or failed.
        """
        return self._require_live("start a mutation").record.token

    def _refuse_unless_free(self, record: LockRecord, now: datetime) -> None:
        if record.state is LockState.FAILED_HOLD:
            raise DeployLockFailedHoldError(
                f"the deploy lock at {self._target.where} is {_describe(record)}; an "
                "operator must clear it before another release",
                record,
            )
        if record.state is LockState.HELD:
            free_after = record.free_after(self._timing)
            if now <= free_after:
                raise DeployLockHeldError(
                    f"the deploy lock at {self._target.where} is {_describe(record)}; it "
                    f"may be taken over after {free_after.isoformat()}",
                    record,
                )

    async def acquire(self, release_id: str) -> LockRecord:
        """Take the lock for ``release_id``, or refuse by name.

        Raises:
            DeployLockHeldError: another release holds an unexpired lease.
            DeployLockFailedHoldError: the lock is in ``failed_hold``.
            DeployLockContendedError: another writer changed the record
                while this acquisition was writing it.
            DeployLockUncertainError: a store call failed and the outcome
                could not be confirmed; the lock is not held.
            DeployLockCorruptError: the record is not a valid lock record.
        """
        release_id = _label("release_id", release_id)
        async with self._write_lock:
            if self._phase is not _Phase.NEW:
                raise DeployLockError(
                    f"this deploy lock is {self._phase.value}; a DeployLock acquires once, "
                    "so make a new one for another release"
                )
            observed = await self._io.read()
            if observed is None:
                token, expected = 1, None
            else:
                self._refuse_unless_free(observed.record, self._now())
                if observed.record.state is LockState.HELD:
                    logger.warning(
                        "Deploy lock at %s: taking over the expired lease %s",
                        self._target.where,
                        _describe(observed.record),
                    )
                token, expected = observed.record.token + 1, observed.version
            issued, now = self._monotonic(), self._now()
            record = LockRecord(
                state=LockState.HELD,
                holder=self._holder,
                release_id=release_id,
                token=token,
                nonce=_new_nonce(),
                seq=0,
                acquired_at=now,
                renewed_at=now,
                expires_at=now + self._timing.ttl,
            )
            result = await self._io.write(record, expected_version=expected)
            if result.version is None:
                raise self._acquire_refusal(record, result) from result.failure
            self._lease = _Lease(record, result.version, issued)
            self._phase = _Phase.HELD
            logger.info(
                "Deploy lock at %s acquired by %r for release %r with token %d",
                self._target.where,
                self._holder,
                release_id,
                token,
            )
            return record

    def _acquire_refusal(self, record: LockRecord, result: _WriteResult) -> DeployLockError:
        if result.observed is not None:
            self._refuse_unless_free(result.observed.record, self._now())
        if isinstance(result.failure, ConditionalWriteRefusedError):
            return DeployLockContendedError(
                f"another writer changed the deploy lock at {self._target.where} while "
                "this acquisition was writing it; nothing was acquired"
            )
        return DeployLockUncertainError(
            f"acquiring the deploy lock at {self._target.where} failed and the read-back "
            "does not show it; the lock is not held. The write may still land: if it does, "
            f"the lock stays held by {self._holder!r} until "
            f"{record.free_after(self._timing).isoformat()}"
        )

    async def renew(self) -> LockRecord:
        """Extend the lease by one TTL from now.

        A renewal that is refused, or whose outcome cannot be confirmed,
        loses the lease: it is not re-issued, and :meth:`assert_held` raises
        from then on.

        Raises:
            DeployLockLostError: the renewal did not land, the hold window had
                already passed, or the lease was already lost.
            DeployLockNotHeldError: the lock is not held.
        """
        async with self._write_lock:
            lease = self._require_live("renew")
            issued, now = self._monotonic(), self._now()
            record = replace(
                lease.record,
                seq=lease.record.seq + 1,
                renewed_at=now,
                expires_at=now + self._timing.ttl,
            )
            renewed = False
            try:
                try:
                    result = await self._io.write(record, expected_version=lease.version)
                except (DeployLockUncertainError, DeployLockCorruptError) as error:
                    self._lose(f"a renewal's outcome could not be confirmed: {error}")
                    raise DeployLockLostError(str(self._lost_reason)) from error
                if result.version is None:
                    found = (
                        "nothing" if result.observed is None else _describe(result.observed.record)
                    )
                    self._lose(
                        f"a renewal did not land ({type(result.failure).__name__}); the record "
                        f"is now {found}"
                    )
                    raise DeployLockLostError(str(self._lost_reason)) from result.failure
                self._lease = _Lease(record, result.version, issued)
                renewed = True
                return record
            finally:
                if not renewed:
                    # Cancelled or failed some other way: the outcome is unknown.
                    self._lose("a renewal did not complete")

    async def release(self) -> LockRecord:
        """Mark the record released, keeping its fencing token.

        Allowed after a lost lease too: the write is conditional on the
        version this lock last confirmed, so it lands only if no one else
        has written since.

        Raises:
            DeployLockLostError: someone else has written the record since.
            DeployLockUncertainError: the outcome could not be confirmed.
            DeployLockNotHeldError: there is no lease to release.
        """
        return await self._finish(LockState.RELEASED, None)

    async def fail_hold(self, reason: str) -> LockRecord:
        """Leave the lock in ``failed_hold``, which only an operator clears.

        For a release that failed at or after submitting its migration: the
        schema may have moved, so no release may follow until someone looks.
        An attempt whose outcome cannot be confirmed is tried again every
        renewal interval until the lease's takeover point (see the module
        docstring). Otherwise raises as :meth:`release` does.

        Raises:
            DeployLockUncertainError: no attempt could be confirmed before the
                lease's takeover point.
        """
        reason = _label("reason", reason, _MAX_REASON)
        while True:
            try:
                return await self._finish(LockState.FAILED_HOLD, reason)
            except DeployLockUncertainError as error:
                lease = self._lease
                if lease is None:
                    raise
                retry_at = self._now() + self._timing.renewal_interval
                takeover = lease.record.free_after(self._timing)
                if retry_at > takeover:
                    raise DeployLockUncertainError(
                        f"failed_hold of the deploy lock at {self._target.where} could not be "
                        f"confirmed before its lease may be taken over at "
                        f"{takeover.isoformat()}; read the record before another release"
                    ) from error
                logger.warning(
                    "Deploy lock at %s: failed_hold not confirmed (%s); trying again",
                    self._target.where,
                    error,
                )
            await asyncio.sleep(self._timing.renewal_interval.total_seconds())

    async def _finish(self, state: LockState, reason: Optional[str]) -> LockRecord:
        verb = "release" if state is LockState.RELEASED else "fail_hold"
        async with self._write_lock:
            if self._phase not in (_Phase.HELD, _Phase.LOST) or self._lease is None:
                raise DeployLockNotHeldError(
                    f"cannot {verb}: this deploy lock at {self._target.where} is "
                    f"{self._phase.value}"
                )
            lease = self._lease
            now = self._now()
            base, base_version, rebased = lease.record, lease.version, False
            while True:
                record = replace(
                    base,
                    state=state,
                    seq=base.seq + 1,
                    renewed_at=now,
                    expires_at=now,
                    reason=reason,
                )
                written = False
                try:
                    result = await self._io.write(record, expected_version=base_version)
                    written = True
                except (DeployLockUncertainError, DeployLockCorruptError) as error:
                    self._lose(f"{verb} could not be confirmed: {error}")
                    raise DeployLockUncertainError(
                        f"{verb} of the deploy lock at {self._target.where} could not be "
                        "confirmed; read the record before acting on it"
                    ) from error
                finally:
                    if not written:
                        # Cancelled or failed some other way: the outcome is unknown.
                        self._lose(f"{verb} did not complete")
                version = result.version
                if version is not None or result.observed is None:
                    break
                observed = result.observed
                found = observed.record
                if not lease.record.is_ours(found):
                    break
                if found.state is state:
                    # An earlier call of this acquisition already ended it.
                    version, record = observed.version, found
                    break
                if observed.version == base_version:
                    # The record is still the one this write was conditional
                    # on: the write has not landed, and may yet.
                    self._lose(f"{verb} has not landed")
                    raise DeployLockUncertainError(
                        f"{verb} of the deploy lock at {self._target.where} has not landed and "
                        f"may yet ({type(result.failure).__name__}); read the record before "
                        "acting on it"
                    ) from result.failure
                if rebased or found.state is not LockState.HELD or found.seq <= base.seq:
                    break
                # A renewal of this acquisition landed after it was read back
                # as missing. Nothing else has written since, so end the
                # lease over it. Only one renewal can be in flight when the
                # lease is lost, so this happens at most once.
                logger.warning(
                    "Deploy lock at %s: a renewal landed late (seq %d); writing %s over it",
                    self._target.where,
                    found.seq,
                    state.value,
                )
                base, base_version, rebased = found, result.observed.version, True
            if version is None:
                found_text = "nothing" if result.observed is None else _describe(result.observed.record)
                self._lose(f"{verb} did not land; the record is now {found_text}")
                raise DeployLockLostError(
                    f"{verb} of the deploy lock at {self._target.where} did not land: the "
                    f"record is now {found_text}"
                ) from result.failure
            self._lease = _Lease(record, version, lease.issued)
            self._phase = _Phase.RELEASED if state is LockState.RELEASED else _Phase.FAILED_HOLD
            logger.info(
                "Deploy lock at %s %s by %r (token %d)",
                self._target.where,
                "released" if state is LockState.RELEASED else "left in failed_hold",
                self._holder,
                record.token,
            )
            return record

    @asynccontextmanager
    async def hold(self, release_id: str) -> AsyncIterator["DeployLock"]:
        """Acquire, renew every renewal interval, and end the lease on exit.

        On a normal exit a lease still held is released. If the body raises
        while the lease is still held, it is left in ``failed_hold``: an
        unclassified failure is treated as one after the migration, which
        needs an operator. A body that knows its failure came before the
        migration calls :meth:`release` itself before raising.

        Ending the lease is not cut short by a cancellation: one that
        arrives meanwhile waits for it and then propagates. If the lease
        could not be ended, that lock error is raised instead, noting the
        cancellation.
        """
        await self.acquire(release_id)
        stop = asyncio.Event()
        renewer = asyncio.create_task(
            self._renew_until(stop), name=f"deploy-lock-renewer:{release_id}"
        )
        renewer.add_done_callback(self._renewer_ended)
        completed = False
        try:
            yield self
            completed = True
        finally:
            stop.set()
            await self._end_hold(renewer, completed)
        if not renewer.cancelled() and renewer.exception() is not None:
            raise renewer.exception()  # type: ignore[misc]

    async def _renew_until(self, stop: asyncio.Event) -> None:
        interval = self._timing.renewal_interval.total_seconds()
        while True:
            try:
                await asyncio.wait_for(stop.wait(), interval)
                return
            except TimeoutError:
                pass
            try:
                await self.renew()
            except DeployLockNotHeldError as error:
                logger.error("Deploy lock renewals at %s stopped: %s", self._target.where, error)
                return

    def _renewer_ended(self, task: "asyncio.Task[None]") -> None:
        if task.cancelled():
            self._lose("its renewer was cancelled")
        elif task.exception() is not None:
            logger.error(
                "Deploy lock renewer at %s failed",
                self._target.where,
                exc_info=task.exception(),
            )
            self._lose(f"its renewer failed with {type(task.exception()).__name__}")

    async def _end_hold(self, renewer: "asyncio.Task[None]", completed: bool) -> None:
        # Ending the lease runs in a task of its own, which cancelling this
        # one does not reach: cut short, a failed_hold would go unrecorded
        # and the lease would simply expire. The wait is bounded, because
        # fail_hold gives up at the lease's takeover point.
        ending = asyncio.create_task(
            self._stop_and_settle(renewer, completed),
            name=f"deploy-lock-end:{self._target.where}",
        )
        cancelled: Optional[asyncio.CancelledError] = None
        while not ending.done():
            try:
                await asyncio.wait([ending])
            except asyncio.CancelledError as error:
                cancelled = error
                logger.warning(
                    "Deploy lock at %s: a cancellation waits until the lease is ended",
                    self._target.where,
                )
        if ending.cancelled() and not completed and self._phase in (_Phase.HELD, _Phase.LOST):
            # Cancelled itself (the event loop shutting down, say) before
            # failed_hold was recorded: that, not the cancellation, is what
            # the caller must hear.
            raise DeployLockUncertainError(
                f"ending the deploy lock at {self._target.where} was cancelled before "
                "failed_hold was recorded; read the record before another release"
            )
        if cancelled is None:
            ending.result()
            return
        failure = None if ending.cancelled() else ending.exception()
        if failure is None:
            raise cancelled
        failure.add_note(
            "raised in place of a cancellation that arrived while the deploy lock at "
            f"{self._target.where} was being ended"
        )
        raise failure

    async def _stop_and_settle(self, renewer: "asyncio.Task[None]", completed: bool) -> None:
        await asyncio.wait([renewer])
        await self._settle(completed)

    async def _settle(self, completed: bool) -> None:
        if self._phase not in (_Phase.HELD, _Phase.LOST):
            return
        if completed:
            await self.release()
            return
        # Raised from here, a lock error replaces the body's error, which
        # stays in its exception chain: a failed_hold that was not recorded
        # must reach the caller, because the lock no longer holds the next
        # release back.
        await self.fail_hold("the release ended with an unhandled error")


# ---------------------------------------------------------------------------
# Operator reads and clears
# ---------------------------------------------------------------------------


async def read_deploy_lock(
    target: DeployLockTarget, *, timing: LockTiming = DEFAULT_LOCK_TIMING
) -> Optional[LockRecord]:
    """Return the lock record, or ``None`` if the store says none exists."""
    observed = await _RecordIO(target, timing).read()
    return None if observed is None else observed.record


def check_holder(holder: object) -> str:
    """Refuse a lock holder name the lock record could not store.

    Raises:
        TypeError: not a string.
        ValueError: empty, too long, padded with spaces or not printable.
    """
    return _label("holder", holder)


def check_clear_inputs(*, operator: object, note: object, token: object) -> tuple[str, str]:
    """Refuse a clear's operator, note or token before anything is read or written.

    Raises:
        TypeError: a value of the wrong type.
        ValueError: an operator or note that is empty, too long, padded
            with spaces or not printable.
    """
    operator = _label("operator", operator)
    note = _label("note", note, MAX_CLEAR_NOTE)
    if type(token) is not int:
        raise TypeError("token must be an int")
    return operator, note


async def clear_failed_hold(
    target: DeployLockTarget,
    *,
    token: int,
    operator: str,
    note: str,
    timing: LockTiming = DEFAULT_LOCK_TIMING,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> LockRecord:
    """Release a lock left in ``failed_hold``, after an operator has looked.

    ``token`` must be the failed release's token, as :func:`read_deploy_lock`
    reported it, so a clear names exactly the hold that was inspected. The
    token is kept; the next acquisition takes the one after it.

    Raises:
        DeployLockError: the lock is not in ``failed_hold`` at ``token``.
        DeployLockContendedError: the record changed during the clear.
        DeployLockUncertainError: the outcome could not be confirmed.
    """
    operator, note = check_clear_inputs(operator=operator, note=note, token=token)
    io = _RecordIO(target, timing)
    observed = await io.read()
    if observed is None or observed.record.state is not LockState.FAILED_HOLD:
        state = "absent" if observed is None else _describe(observed.record)
        raise DeployLockError(f"the deploy lock at {target.where} is not in failed_hold: {state}")
    if observed.record.token != token:
        raise DeployLockError(
            f"the deploy lock at {target.where} is in failed_hold at token "
            f"{observed.record.token}, not {token}; read it again before clearing"
        )
    now = _utc("wall_clock()", wall_clock())
    record = LockRecord(
        state=LockState.RELEASED,
        holder=operator,
        release_id=observed.record.release_id,
        token=observed.record.token,
        nonce=_new_nonce(),
        seq=0,
        acquired_at=now,
        renewed_at=now,
        expires_at=now,
        reason=f"failed_hold cleared: {note}",
    )
    result = await io.write(record, expected_version=observed.version)
    if result.version is not None:
        logger.warning(
            "Deploy lock at %s: failed_hold of release %r (token %d) cleared by %r",
            target.where,
            record.release_id,
            record.token,
            operator,
        )
        return record
    if isinstance(result.failure, ConditionalWriteRefusedError):
        raise DeployLockContendedError(
            f"the deploy lock at {target.where} changed while it was being cleared; "
            "read it again"
        ) from result.failure
    raise DeployLockUncertainError(
        f"clearing the deploy lock at {target.where} failed and the read-back does not "
        "show it; read the record before acting on it"
    ) from result.failure


__all__ = [
    "ConditionalWrite",
    "DEFAULT_LOCK_TIMING",
    "LOCK_RENEWAL_INTERVAL",
    "LOCK_SKEW_MARGIN",
    "LOCK_STORE_CALL_TIMEOUT",
    "LOCK_TTL",
    "MAX_CLEAR_NOTE",
    "MAX_CLOCK_SKEW",
    "MAX_LOCK_REASON",
    "MAX_MUTATING_CALL",
    "DeployLock",
    "DeployLockContendedError",
    "DeployLockCorruptError",
    "DeployLockError",
    "DeployLockFailedHoldError",
    "DeployLockHeldError",
    "DeployLockLocationError",
    "DeployLockLostError",
    "DeployLockNotHeldError",
    "DeployLockTarget",
    "DeployLockUncertainError",
    "LockRecord",
    "LockState",
    "LockTiming",
    "StoreObjectIO",
    "StoredObject",
    "check_clear_inputs",
    "check_holder",
    "clear_failed_hold",
    "read_deploy_lock",
]
