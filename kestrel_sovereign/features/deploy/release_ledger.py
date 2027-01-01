"""Release records, kept beside the deploy lock (#4412 L5, au-4412-1 C4).

A ``stop_the_world`` release writes one record of what it did, and what it
knows, into the same object store as the environment's deploy lock, next to
the lock's key::

    <lock key>                         the deploy lock (L4)
    <lock key>.last-release            {"release_id": ...}: the latest release
    <lock key>.releases/<release id>   that release's record

Every write is conditional (create-if-absent, or write-if-version-matches)
and is read back when its outcome is unknown, through the lock's own
:class:`~.lock.StoreObjectIO`. ``.last-release`` and ``.releases/`` are
suffixes, not subfolders of the lock key, so a store with a hierarchical
namespace never has to hold one object and a folder of the same name.

The record is also the release's durable :class:`~.contract.SubmitIntentRecorder`:
before its migration job is submitted, the release writes ``submit_intent_at``
into its record and waits for the write to be confirmed. A crash after that
leaves the intent in the record. The next release reads ``.last-release``,
and if that release recorded an intent but neither succeeded nor was cleared
by an operator, it refuses and leaves the lock in ``failed_hold``: an intent
with no execution id counts as submitted, and the job is never submitted a
second time.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional

from kestrel_sdk.objectstore import ConditionalWriteRefusedError

from .contract import JobLogLocator, require_release_id
from .lock import (
    DEFAULT_LOCK_TIMING,
    DeployLockTarget,
    LockTiming,
    StoreObjectIO,
)
from .models import DeployManagerError

logger = logging.getLogger(__name__)

#: The record format written. A record of any schema other than this one or
#: one of ``_EARLIER_SCHEMAS`` is refused, never parsed.
RELEASE_RECORD_SCHEMA = 2
#: Earlier record formats still read, each with the fields it lacks. Schema 1
#: predates the job log locator (#4549), read as ``None``: a record written by
#: an earlier release must not stop the next one at recovery.
_EARLIER_SCHEMAS = {1: frozenset({"log_locator"})}
#: The ``.last-release`` pointer's format; it did not change with the record's.
LAST_RELEASE_SCHEMA = 1
#: Appended to the lock key: the object naming the latest release.
LAST_RELEASE_SUFFIX = ".last-release"
#: Appended to the lock key: the prefix of every release's own record.
RELEASE_RECORDS_SUFFIX = ".releases/"


class ReleaseRecordError(DeployManagerError):
    """A release record could not be read or written as the release needs."""


class ReleaseRecordUncertainError(ReleaseRecordError):
    """A store call failed and its outcome could not be confirmed."""


class ReleaseRecordConflictError(ReleaseRecordError):
    """Another writer changed the record this write was conditional on."""


class ReleaseRecordCorruptError(ReleaseRecordError):
    """A stored release record cannot be read as one; it is never overwritten."""


class ReleasePhase(Enum):
    """How far a release got, in the order it runs."""

    CONFIG = "config"
    CAPABILITY_CHECK = "capability_check"
    RESOLVE = "resolve"
    LOCK = "lock"
    RECOVERY = "recovery"
    RECORD = "record"
    SNAPSHOT = "snapshot"
    JOB_CHECK = "job_check"
    RESTORE_POINT = "restore_point"
    QUIESCE = "quiesce"
    DRAIN = "drain"
    MIGRATE_SUBMIT = "migrate_submit"
    MIGRATE_WAIT = "migrate_wait"
    CREATE_REVISION = "create_revision"
    HEALTH_GATE = "health_gate"
    PROMOTE = "promote"
    CONFIRM = "confirm"
    RESTORE = "restore"
    DONE = "done"


class ReleaseOutcome(Enum):
    """How a release ended."""

    #: Still running, or stopped without recording an end (a crash).
    IN_PROGRESS = "in_progress"
    #: The new revision serves all traffic; the lock was released.
    SUCCEEDED = "succeeded"
    #: Stopped before changing the app; the lock was released.
    REFUSED = "refused"
    #: Failed before its migration was submitted, after changing the app.
    #: The prior serving revision was restored (on a first install, the
    #: holding revision kept serving) and the lock was released.
    ABORTED = "aborted"
    #: Failed at or after its migration was submitted, or could not restore
    #: the app: the lock is left in ``failed_hold`` for an operator.
    FAILED_HOLD = "failed_hold"
    #: Stopped because the lock was lost; nothing further was changed.
    LOCK_LOST = "lock_lost"


class ReleaseKind(Enum):
    """What a release found the app serving before it changed anything."""

    #: Every revision is the holding revision: nothing was ever released.
    FIRST_INSTALL = "first_install"
    #: Anything else that can be classified.
    UPGRADE = "upgrade"


def _time(value: datetime) -> str:
    return value.isoformat(timespec="microseconds")


def _parse_time(value: object, where: str) -> datetime:
    if type(value) is not str:
        raise ReleaseRecordCorruptError(f"the release record at {where} holds a time that is not text")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ReleaseRecordCorruptError(
            f"the release record at {where} holds the time {value!r}"
        ) from error
    if parsed.utcoffset() != timedelta(0):
        raise ReleaseRecordCorruptError(f"the release record at {where} holds a non-UTC time")
    return parsed


def _optional_time(value: object, where: str) -> Optional[datetime]:
    return None if value is None else _parse_time(value, where)


def _enum(kind: type[Enum], value: object, where: str) -> Any:
    try:
        return kind(value)
    except ValueError as error:
        raise ReleaseRecordCorruptError(
            f"the release record at {where} holds {value!r}, not a {kind.__name__}"
        ) from error


def _frozen(value: Any) -> Any:
    """JSON lists as tuples, so a parsed record equals the one written."""
    if isinstance(value, list):
        return tuple(_frozen(item) for item in value)
    if isinstance(value, dict):
        return {key: _frozen(item) for key, item in value.items()}
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return _time(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class ReleaseRecord:
    """Everything one release recorded, exactly as stored.

    ``restore_point`` is ``{"database": ..., "recorded_at": ...}`` (Q3),
    written before the app is changed. ``drained_at`` is when the release
    confirmed nothing served or held the database; the migration was
    submitted after it, no earlier than ``submit_intent_at``. ``snapshot``
    is every revision as listed before anything changed. ``mutations``
    lists each provider call that changed something, with the lock's
    fencing token it was made under. ``log_locator`` is where the
    migration job's logs are, as the backend declared it before the submit
    intent (``JobLogLocator.to_dict``, #4549); ``None`` when the backend
    declares none, or the release did not get that far.
    """

    release_id: str
    profile: str
    service: str
    holder: str
    token: int
    image: str
    secret_refs: Mapping[str, str]
    #: ``[secret_files]`` refs by mount path, mounted on the new revision
    #: only; the migration job gets ``secret_refs`` alone.
    secret_file_refs: Mapping[str, str]
    migrate_job: str
    revision_suffix: str
    started_at: datetime
    updated_at: datetime
    phase: ReleasePhase
    outcome: ReleaseOutcome = ReleaseOutcome.IN_PROGRESS
    kind: Optional[ReleaseKind] = None
    restore_point: Optional[Mapping[str, str]] = None
    snapshot: tuple[Mapping[str, Any], ...] = ()
    restore_target: Optional[str] = None
    migrate_command: tuple[str, ...] = ()
    migrate_command_field: Optional[str] = None
    holding_revision: Optional[str] = None
    drained_at: Optional[datetime] = None
    submit_intent_at: Optional[datetime] = None
    execution: Optional[str] = None
    job_outcome: Optional[str] = None
    revision: Optional[str] = None
    readiness: Optional[Mapping[str, Any]] = None
    mutations: tuple[Mapping[str, Any], ...] = ()
    failure: Optional[Mapping[str, str]] = None
    notes: tuple[str, ...] = ()
    operator_clear: Optional[Mapping[str, Any]] = None
    log_locator: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        require_release_id(self.release_id)
        if type(self.token) is not int or self.token < 1:
            raise ValueError("ReleaseRecord.token must be a positive int")
        if type(self.phase) is not ReleasePhase or type(self.outcome) is not ReleaseOutcome:
            raise TypeError("ReleaseRecord.phase and outcome must be their enums")
        if self.kind is not None and type(self.kind) is not ReleaseKind:
            raise TypeError("ReleaseRecord.kind must be a ReleaseKind")
        if self.log_locator is not None:
            locator = JobLogLocator.from_dict(self.log_locator)
            if locator.job != self.migrate_job:
                raise ValueError(
                    f"ReleaseRecord.log_locator is for job {locator.job}, not {self.migrate_job}"
                )

    @property
    def job_log_locator(self) -> Optional[JobLogLocator]:
        """The recorded locator, or ``None`` when none was recorded."""
        return None if self.log_locator is None else JobLogLocator.from_dict(self.log_locator)

    @property
    def requires_operator(self) -> bool:
        """Whether no release may follow until an operator has looked (C4).

        True when the release recorded a submit intent, so its migration
        may have run, and it neither succeeded nor was cleared. The intent
        alone decides: an intent with no execution id counts as submitted.
        """
        return (
            self.submit_intent_at is not None
            and self.outcome is not ReleaseOutcome.SUCCEEDED
            and self.operator_clear is None
        )

    def to_dict(self) -> dict[str, Any]:
        document = {item.name: _jsonable(getattr(self, item.name)) for item in fields(self)}
        document["schema"] = RELEASE_RECORD_SCHEMA
        return document

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes, *, where: str) -> "ReleaseRecord":
        """Parse a stored record, refusing anything that is not exactly one."""
        try:
            document = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ReleaseRecordCorruptError(f"the release record at {where} is not JSON") from error
        if type(document) is not dict or "schema" not in document:
            raise ReleaseRecordCorruptError(
                f"the release record at {where} does not have exactly the record's fields"
            )
        schema = document["schema"]
        readable = sorted({RELEASE_RECORD_SCHEMA, *_EARLIER_SCHEMAS})
        if type(schema) is not int or schema not in readable:
            raise ReleaseRecordCorruptError(
                f"the release record at {where} has schema {schema!r}; this version reads "
                f"only schema {', '.join(str(known) for known in readable)}"
            )
        absent = _EARLIER_SCHEMAS.get(schema, frozenset())
        expected = ({item.name for item in fields(cls)} - absent) | {"schema"}
        if set(document) != expected:
            raise ReleaseRecordCorruptError(
                f"the release record at {where} does not have exactly the fields of a "
                f"schema {schema} record"
            )
        values = {key: _frozen(value) for key, value in document.items() if key != "schema"}
        values["started_at"] = _parse_time(values["started_at"], where)
        values["updated_at"] = _parse_time(values["updated_at"], where)
        values["drained_at"] = _optional_time(values["drained_at"], where)
        values["submit_intent_at"] = _optional_time(values["submit_intent_at"], where)
        values["phase"] = _enum(ReleasePhase, values["phase"], where)
        values["outcome"] = _enum(ReleaseOutcome, values["outcome"], where)
        if values["kind"] is not None:
            values["kind"] = _enum(ReleaseKind, values["kind"], where)
        try:
            return cls(**values)
        except (TypeError, ValueError, DeployManagerError) as error:
            raise ReleaseRecordCorruptError(
                f"the release record at {where} is not a valid record: {error}"
            ) from error


@dataclass(frozen=True)
class RecordEntry:
    """A record, with the version the store holds it at."""

    version: str
    record: ReleaseRecord


@dataclass(frozen=True)
class LastRelease:
    """The latest release's id, with the version of the object naming it."""

    version: str
    release_id: str


def _sibling(target: DeployLockTarget, suffix: str) -> DeployLockTarget:
    key = f"{target.key}{suffix}"
    return DeployLockTarget(target.store, key, f"{target.where}{suffix}", target.transport_errors)


class ReleaseLedger:
    """The release records of one environment, beside its deploy lock."""

    def __init__(self, lock_target: DeployLockTarget, *, timing: LockTiming = DEFAULT_LOCK_TIMING) -> None:
        if type(lock_target) is not DeployLockTarget:
            raise TypeError("lock_target must be a DeployLockTarget")
        self._lock_target = lock_target
        self._timing = timing
        self._last = self._io(_sibling(lock_target, LAST_RELEASE_SUFFIX), "the last-release pointer")

    def _io(self, target: DeployLockTarget, noun: str) -> StoreObjectIO:
        return StoreObjectIO(
            target,
            self._timing,
            noun=noun,
            uncertain=ReleaseRecordUncertainError,
            unconfirmed="its state is unknown",
        )

    def where(self, release_id: str) -> str:
        """Where ``release_id``'s record lives."""
        return f"{self._lock_target.where}{RELEASE_RECORDS_SUFFIX}{release_id}"

    def _record_io(self, release_id: str) -> StoreObjectIO:
        require_release_id(release_id)
        return self._io(
            _sibling(self._lock_target, f"{RELEASE_RECORDS_SUFFIX}{release_id}"),
            f"the record of release {release_id}",
        )

    async def last_release(self) -> Optional[LastRelease]:
        """The latest release's id, or ``None`` if no release was ever recorded here."""
        found = await self._last.read_object()
        if found is None:
            return None
        where = self._last.target.where
        try:
            document = json.loads(found.raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise ReleaseRecordCorruptError(f"the pointer at {where} is not JSON") from error
        if (
            type(document) is not dict
            or set(document) != {"schema", "release_id"}
            or document["schema"] != LAST_RELEASE_SCHEMA
        ):
            raise ReleaseRecordCorruptError(f"the pointer at {where} is not a last-release pointer")
        try:
            return LastRelease(found.version, require_release_id(document["release_id"]))
        except (TypeError, DeployManagerError) as error:
            raise ReleaseRecordCorruptError(f"the pointer at {where} names no release id") from error

    async def read(self, release_id: str) -> Optional[RecordEntry]:
        """``release_id``'s record, or ``None`` if the store says it is absent."""
        found = await self._record_io(release_id).read_object()
        if found is None:
            return None
        return RecordEntry(found.version, ReleaseRecord.from_bytes(found.raw, where=self.where(release_id)))

    async def _write(
        self, io: StoreObjectIO, data: bytes, expected_version: Optional[str]
    ) -> str:
        written = await io.write_object(data, expected_version=expected_version)
        if written.version is not None:
            return written.version
        found = None if written.observed is None else written.observed.version
        if not isinstance(written.failure, ConditionalWriteRefusedError) and found == expected_version:
            # The object is still what this write was conditional on: the
            # write has not landed, and may yet.
            raise ReleaseRecordUncertainError(
                f"a write to {io.describe} has not landed and may yet "
                f"({type(written.failure).__name__})"
            ) from written.failure
        raise ReleaseRecordConflictError(
            f"{io.describe} was changed by another writer; this write did not land"
        ) from written.failure

    async def create(self, record: ReleaseRecord) -> RecordEntry:
        """Store a new release's first record; its release id is never reused."""
        version = await self._write(self._record_io(record.release_id), record.to_bytes(), None)
        return RecordEntry(version, record)

    async def update(self, entry: RecordEntry, record: ReleaseRecord) -> RecordEntry:
        """Replace ``entry`` with ``record``, only if the store still holds ``entry``."""
        if record.release_id != entry.record.release_id:
            raise ValueError("a release record keeps its release id")
        version = await self._write(
            self._record_io(record.release_id), record.to_bytes(), entry.version
        )
        return RecordEntry(version, record)

    async def point_to(self, release_id: str, *, replacing: Optional[LastRelease]) -> LastRelease:
        """Name ``release_id`` the latest release, only if ``replacing`` still is."""
        data = json.dumps(
            {"schema": LAST_RELEASE_SCHEMA, "release_id": require_release_id(release_id)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        version = await self._write(
            self._last, data, None if replacing is None else replacing.version
        )
        return LastRelease(version, release_id)

    async def latest(self) -> tuple[Optional[LastRelease], Optional[RecordEntry]]:
        """The latest release's pointer and its record.

        Raises:
            ReleaseRecordCorruptError: the pointer names a release whose
                record the store says does not exist.
        """
        last = await self.last_release()
        if last is None:
            return None, None
        entry = await self.read(last.release_id)
        if entry is None:
            raise ReleaseRecordCorruptError(
                f"the last-release pointer names release {last.release_id}, whose record "
                f"{self.where(last.release_id)} does not exist"
            )
        return last, entry


class ReleaseRecordWriter:
    """The running release's own record, advanced by conditional writes."""

    def __init__(self, ledger: ReleaseLedger, entry: RecordEntry, *, clock) -> None:
        self._ledger = ledger
        self._entry = entry
        self._clock = clock

    @property
    def record(self) -> ReleaseRecord:
        return self._entry.record

    async def advance(self, **changes: Any) -> ReleaseRecord:
        """Write the record with ``changes``; return it once the write is confirmed.

        Raises:
            ReleaseRecordError: the write did not land, or its outcome is
                unknown. The record kept here stays the last confirmed one.
        """
        record = replace(self._entry.record, updated_at=self._clock(), **changes)
        self._entry = await self._ledger.update(self._entry, record)
        return record


def describe_record(record: ReleaseRecord) -> str:
    """One line naming a release record's state, for refusals and reports."""
    intent = "no submit intent" if record.submit_intent_at is None else (
        f"submit intent for job {record.migrate_job} at {_time(record.submit_intent_at)}"
        + (f", execution {record.execution}" if record.execution else ", no execution id")
        + (f" ({record.job_outcome})" if record.job_outcome else "")
    )
    return (
        f"release {record.release_id} by {record.holder!r} (token {record.token}) "
        f"{record.outcome.value} at {record.phase.value}; {intent}"
    )


def operator_clear_value(*, operator: str, note: str, token: int, at: datetime) -> dict[str, Any]:
    """What an operator's clear of a ``failed_hold`` records on the release it acknowledges."""
    return {"operator": operator, "note": note, "token": token, "at": _time(at)}


__all__ = [
    "LAST_RELEASE_SCHEMA",
    "LAST_RELEASE_SUFFIX",
    "RELEASE_RECORDS_SUFFIX",
    "RELEASE_RECORD_SCHEMA",
    "LastRelease",
    "RecordEntry",
    "ReleaseKind",
    "ReleaseLedger",
    "ReleaseOutcome",
    "ReleasePhase",
    "ReleaseRecord",
    "ReleaseRecordConflictError",
    "ReleaseRecordCorruptError",
    "ReleaseRecordError",
    "ReleaseRecordUncertainError",
    "ReleaseRecordWriter",
    "describe_record",
    "operator_clear_value",
]
