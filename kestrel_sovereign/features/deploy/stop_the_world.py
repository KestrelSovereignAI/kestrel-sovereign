"""The ``stop_the_world`` release strategy (#4412 L5, rv-4412-1 item 6).

One release runs a profile's migration with nothing serving or holding the
database, then moves traffic to a new revision that passed a strict health
gate. Core owns all of it; a backend supplies only the contract operations
it declares (X1). The order:

1. **Capability check.** Every operation the release needs is declared by
   the backend, before the lock or any side effect. Cloud Run declares
   none of the revision or job operations, so it refuses here, by name.
2. **Exact identities** (the caller, :meth:`.core.DeployManagerCore.release_profile`):
   the image is the digest the registry reports for the tag, and each
   ``[secrets]`` and ``[secret_files]`` entry one pinned version (X2).
3. **Lock.** The environment's deploy lock (L4), renewed in the background.
   :meth:`~.lock.DeployLock.assert_held` is called immediately before every
   mutating provider call, and each call is bounded by the lock's
   ``max_mutating_call``.
4. **Recovery.** If the latest release recorded a submit intent and neither
   succeeded nor was cleared by an operator, this release refuses and
   leaves the lock in ``failed_hold``: its migration may have run, and it is
   never submitted again (au-4412-1 C4).
5. **Record.** This release's own record, beside the lock
   (:mod:`.release_ledger`), named as the latest release.
6. **Snapshot and classify.** ``list_revisions``. Every revision holding is
   a **first install**. Traffic wholly on application revisions is an
   **upgrade** from the one revision that serves. Traffic wholly on a
   holding revision, with application revisions present, is an upgrade
   from an app already held (an earlier release failed). No revision at
   all, a split, or a serving revision with no digest-pinned image is
   refused by name.
7. **Job check.** Every check ``run_job`` will make, made now, while the
   app still serves. Then the job's log locator, when the backend declares
   ``job_log_locator``, recorded before the submit intent (#4549).
8. **Restore point** (Q3): the profile's ``database`` and the time, recorded
   before anything changes. Nothing is ever restored automatically.
9. **Quiesce** (an upgrade only) and **confirm drained** by listing.
10. **Migrate**: ``run_job`` with this record as its durable submit-intent
    recorder, then ``job_outcome`` until terminal within the profile's
    migrate timeout. Only ``SUCCEEDED`` continues.
11. **New revision at 0%**, its suffix the release id, never reused.
12. **Strict health gate** on the revision's own URL: exactly 200, and the
    profile's required body fields.
13. **Promote**, then confirm by listing that the new revision carries all
    traffic and is ready.
14. **Succeeded** is recorded, then the lock is released.

Failure has two regimes, split at the migration submit:

* **Before it** (``run_job`` refused with ``NOT_SUBMITTED``, or anything
  earlier): an upgrade rolls back to the revision that served before, by
  its recorded digest; a first install, or an app that was already held,
  keeps its holding revision serving. Then the lock is released. If the
  restore fails, or a mutating call outlasted its bound so its outcome is
  unknown, the lock is left in ``failed_hold`` instead.
* **At or after it** (an uncertain submit, any exception from ``run_job``
  other than ``NOT_SUBMITTED``, a job that did not succeed, a failed
  revision, gate or promote): this release's new revision is deactivated
  if it carries no traffic, the app stays on its holding revision, and the
  lock is left in ``failed_hold``. The job is never run again.

A lost lock stops the release at once: no further provider call is made.
If the migration may have been submitted, ``failed_hold`` is still tried,
since that is a write to the lock alone.
"""

from __future__ import annotations

import asyncio
import logging
import secrets as _secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, FrozenSet, Optional, TypeVar

from .contract import (
    CapabilityDeclarationError,
    ContractOperation,
    ImageDigestRef,
    JobExecutionId,
    JobLogLocator,
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    MissingCapabilityError,
    Revision,
    RevisionId,
    SubmitIntent,
    VersionedSecretRef,
    declared_capabilities,
    drain_shortfalls,
    require_capabilities,
    require_revision_suffix,
)
from .lock import (
    MAX_LOCK_REASON,
    DeployLock,
    DeployLockError,
    DeployLockNotHeldError,
    DeployLockUncertainError,
    LockState,
)
from .models import DeployManagerError, DeploymentProfile
from .providers._health import Probe, probe_http_health, strict_readiness_gate
from .release_config import NO_RESTORE_POINT_FIRST_INSTALL, ReleaseSettings
from .release_ledger import (
    LastRelease,
    RecordEntry,
    ReleaseKind,
    ReleaseLedger,
    ReleaseOutcome,
    ReleasePhase,
    ReleaseRecord,
    ReleaseRecordError,
    ReleaseRecordWriter,
    describe_record,
)
from .secrets import secret_ref_text

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: The contract operations the strategy itself calls.
STOP_THE_WORLD_OPERATIONS: FrozenSet[ContractOperation] = frozenset(
    {
        ContractOperation.LIST_REVISIONS,
        ContractOperation.CHECK_JOB,
        ContractOperation.QUIESCE,
        ContractOperation.RUN_JOB,
        ContractOperation.JOB_OUTCOME,
        ContractOperation.FIND_JOB_EXECUTIONS,
        ContractOperation.CREATE_REVISION,
        ContractOperation.REVISION_URL,
        ContractOperation.PROMOTE,
        ContractOperation.DEACTIVATE,
        ContractOperation.ROLLBACK,
    }
)

#: A release id: ``rel-<UTC date>-<UTC time>-<random hex>``. It is also the
#: new revision's suffix, so it is lowercase and starts with a letter.
RELEASE_ID_PREFIX = "rel"
_RELEASE_ID_RANDOM_BYTES = 3


def required_operations(profile: DeploymentProfile) -> FrozenSet[ContractOperation]:
    """Everything a ``stop_the_world`` release of ``profile`` needs declared.

    The strategy's own calls, the registry read that pins the image, and
    secret resolution when the profile names secrets or secret files.
    """
    needed = set(STOP_THE_WORLD_OPERATIONS) | {ContractOperation.PUSH_IMAGE}
    if profile.secrets or profile.secret_files:
        needed.add(ContractOperation.RESOLVE_SECRET)
    return frozenset(needed)


def require_stop_the_world(backend: Any, profile_name: str, profile: DeploymentProfile) -> None:
    """Refuse by name unless ``backend`` declares all ``required_operations`` (X1).

    Raises:
        MissingCapabilityError: naming every operation the backend lacks.
        CapabilityDeclarationError: the backend's declaration is invalid.
    """
    require_capabilities(
        backend,
        required_operations(profile),
        needed_by=f"stop_the_world release of profile {profile_name!r}",
    )


def new_release_id(now: datetime) -> str:
    """A fresh release id; it names the release's revision, so it is never reused."""
    return (
        f"{RELEASE_ID_PREFIX}-{now.astimezone(timezone.utc):%Y%m%d-%H%M%S}-"
        f"{_secrets.token_hex(_RELEASE_ID_RANDOM_BYTES)}"
    )


def utc_now() -> datetime:
    """The UTC wall clock a release reads unless a test injects another."""
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="microseconds")


def _one_line(text: str, limit: int) -> str:
    """``text`` as one printable line of at most ``limit`` characters."""
    printable = "".join(char if char.isprintable() else " " for char in text)
    line = " ".join(printable.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# What a release returns
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReleaseFailure:
    """The phase a release stopped at, and why."""

    phase: ReleasePhase
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"phase": self.phase.value, "error": self.message}


@dataclass
class ReleaseResult:
    """What one release did. ``succeeded`` is the verdict; nothing else is."""

    release_id: str
    profile: str
    phase: ReleasePhase
    outcome: ReleaseOutcome
    image: Optional[str] = None
    kind: Optional[ReleaseKind] = None
    submitted: bool = False
    revision: Optional[str] = None
    execution: Optional[str] = None
    #: Where the migration job's logs are, as recorded before the submit
    #: (``JobLogLocator.to_dict``); ``None`` when the backend declares none.
    log_locator: Optional[dict[str, Any]] = None
    #: ``log_locator`` filled in for ``execution``, once there is one.
    execution_logs: Optional[dict[str, Any]] = None
    job_outcome: Optional[str] = None
    migrate_command_field: Optional[str] = None
    restore_point: Optional[dict[str, str]] = None
    drained_at: Optional[str] = None
    readiness: Optional[dict[str, Any]] = None
    failure: Optional[ReleaseFailure] = None
    notes: list[str] = field(default_factory=list)
    lock_token: Optional[int] = None
    lock_state: Optional[str] = None
    lock_error: Optional[str] = None
    record: Optional[str] = None
    record_error: Optional[str] = None

    @classmethod
    def refused(
        cls, release_id: str, profile: str, phase: ReleasePhase, message: str
    ) -> "ReleaseResult":
        """A release that stopped at ``phase`` before it changed anything."""
        return cls(
            release_id=release_id,
            profile=profile,
            phase=phase,
            outcome=ReleaseOutcome.REFUSED,
            failure=ReleaseFailure(phase, message),
        )

    @property
    def succeeded(self) -> bool:
        """True only when the release succeeded and its record and lock end were confirmed."""
        return (
            self.outcome is ReleaseOutcome.SUCCEEDED
            and self.record_error is None
            and self.lock_error is None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.succeeded,
            "release_id": self.release_id,
            "profile": self.profile,
            "image": self.image,
            "phase": self.phase.value,
            "outcome": self.outcome.value,
            "kind": None if self.kind is None else self.kind.value,
            "submitted": self.submitted,
            "revision": self.revision,
            "execution": self.execution,
            "log_locator": self.log_locator,
            "execution_logs": self.execution_logs,
            "job_outcome": self.job_outcome,
            "migrate_command_field": self.migrate_command_field,
            "restore_point": self.restore_point,
            "drained_at": self.drained_at,
            "readiness": self.readiness,
            "failure": None if self.failure is None else self.failure.to_dict(),
            "notes": list(self.notes),
            "lock_token": self.lock_token,
            "lock_state": self.lock_state,
            "lock_error": self.lock_error,
            "record": self.record,
            "record_error": self.record_error,
        }


# ---------------------------------------------------------------------------
# Internal control flow
# ---------------------------------------------------------------------------


class _Stop(Exception):
    """Ends the locked flow at ``phase``; the handler picks the regime."""

    def __init__(
        self,
        phase: ReleasePhase,
        message: str,
        *,
        uncertain: bool = False,
        lock_lost: bool = False,
        hold: bool = False,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.message = message
        #: A mutating call outlasted its bound: its outcome is unknown and
        #: it may still be running, so nothing further is sent.
        self.uncertain = uncertain
        self.lock_lost = lock_lost
        #: End in ``failed_hold`` whatever the phase (recovery refusals).
        self.hold = hold


class _FailedHoldUnrecorded(Exception):
    """``failed_hold`` could not be confirmed; leaving the lock's ``hold()``
    by raising makes it try again rather than release the lease."""


@dataclass(frozen=True)
class _Classified:
    kind: ReleaseKind
    #: The revision serving before the release, restored by a rollback if
    #: the release fails before its migration; ``None`` when the holding
    #: revision serves (a first install, or an app already held).
    restore_target: Optional[Revision]
    #: The holding revision serving now, on a first install.
    holding: Optional[Revision]


def _classify(revisions: Sequence[Revision]) -> _Classified:
    """Classify the app before anything changes, or raise ``_Stop`` naming why not."""
    if not revisions:
        raise _Stop(
            ReleasePhase.SNAPSHOT,
            "list_revisions confirmed the app has no revision at all. The infrastructure "
            "creates every app with at least its holding revision, so this is an "
            "infrastructure fault, not a first install; nothing was changed",
        )
    serving = [revision for revision in revisions if revision.traffic]
    total = sum(revision.traffic for revision in revisions)
    if total != 100:
        raise _Stop(
            ReleasePhase.SNAPSHOT,
            f"the app's traffic totals {total}%, not 100%; the release cannot tell what "
            "serves it, so nothing was changed",
        )
    if all(revision.holding for revision in revisions):
        if len(serving) != 1:
            raise _Stop(
                ReleasePhase.SNAPSHOT,
                f"a first install with traffic split across {len(serving)} holding revisions "
                f"({', '.join(str(r.id) for r in serving)}); nothing was changed",
            )
        return _Classified(ReleaseKind.FIRST_INSTALL, None, serving[0])
    held = [revision for revision in serving if revision.holding]
    application = [revision for revision in serving if not revision.holding]
    if held and application:
        raise _Stop(
            ReleasePhase.SNAPSHOT,
            "traffic is split between holding revisions "
            f"({', '.join(str(r.id) for r in held)}) and application revisions "
            f"({', '.join(str(r.id) for r in application)}); the release cannot classify "
            "the app, so nothing was changed",
        )
    if held:
        return _Classified(ReleaseKind.UPGRADE, None, None)
    if len(application) != 1:
        raise _Stop(
            ReleasePhase.SNAPSHOT,
            f"traffic is split across {len(application)} application revisions "
            f"({', '.join(f'{r.id} {r.traffic}%' for r in application)}); a stop_the_world "
            "release restores exactly one serving revision, so nothing was changed",
        )
    target = application[0]
    if target.image is None:
        raise _Stop(
            ReleasePhase.SNAPSHOT,
            f"serving revision {target.id} runs no digest-pinned image, so a failed release "
            "could not roll back to it by its recorded digest; nothing was changed",
        )
    return _Classified(ReleaseKind.UPGRADE, target, None)


def _logs_of(record: ReleaseRecord, execution: JobExecutionId) -> str:
    """Where ``execution``'s logs are, by ``record``'s locator, for a refusal."""
    locator = record.job_log_locator
    if locator is None:
        return f"; no log locator was recorded for {execution}"
    filled = locator.for_execution(execution)
    where = " ".join(
        f"{key}={filled[key]}" for key in ("system", "workspace", "query") if filled[key]
    )
    return f"; logs of {execution}: {where} ({filled['note']})"


def _snapshot_value(revisions: Sequence[Revision]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "revision": revision.id.name,
            "image": None if revision.image is None else str(revision.image),
            "traffic": revision.traffic,
            "active": revision.active,
            "ready": revision.ready,
            "replicas": revision.replicas,
            "holding": revision.holding,
        }
        for revision in revisions
    )


# ---------------------------------------------------------------------------
# The strategy
# ---------------------------------------------------------------------------


class StopTheWorldRelease:
    """One ``stop_the_world`` release of one profile. Run it once.

    ``backend`` is the profile's provider; ``image``, ``secret_refs`` (each
    ``[secrets]`` entry, by env var) and ``secret_file_refs`` (each
    ``[secret_files]`` entry, by mount path) are the exact identities the
    caller resolved before the lock. The migration job gets ``secret_refs``
    only: it mounts no files. The new revision gets both. ``lock`` is a
    :class:`~.lock.DeployLock` not yet acquired, and ``ledger`` the release
    records over the same store. ``probe`` and ``clock`` are seams for
    tests; production uses the shared HTTP probe and the UTC wall clock.
    """

    def __init__(
        self,
        *,
        backend: Any,
        profile_name: str,
        profile: DeploymentProfile,
        settings: ReleaseSettings,
        image: ImageDigestRef,
        secret_refs: Mapping[str, VersionedSecretRef],
        secret_file_refs: Mapping[str, VersionedSecretRef],
        lock: DeployLock,
        ledger: ReleaseLedger,
        release_id: str,
        probe: Probe = probe_http_health,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if type(image) is not ImageDigestRef:
            raise TypeError("image must be an ImageDigestRef")
        if type(settings) is not ReleaseSettings:
            raise TypeError("settings must be ReleaseSettings")
        self._backend = backend
        self._profile_name = profile_name
        self._profile = profile
        self._settings = settings
        self._image = image
        self._secret_refs = dict(secret_refs)
        self._secret_file_refs = dict(secret_file_refs)
        self._lock = lock
        self._ledger = ledger
        self._release_id = release_id
        self._suffix = require_revision_suffix(release_id)
        self._probe = probe
        self._clock = clock
        self._bound = lock.timing.max_mutating_call
        settings.check_bounds(self._bound)

        self._result = ReleaseResult(
            release_id=release_id,
            profile=profile_name,
            phase=ReleasePhase.CAPABILITY_CHECK,
            outcome=ReleaseOutcome.REFUSED,
            image=str(image),
        )
        self._writer: Optional[ReleaseRecordWriter] = None
        self._entered = False
        self._ran = False
        # What has happened, which decides the failure regime.
        self._mutated = False
        self._submitted = False
        self._create_attempted = False
        self._snapshot: tuple[Revision, ...] = ()
        self._classified: Optional[_Classified] = None
        self._mutations: list[dict[str, Any]] = []
        self._notes: list[str] = []

    # -- public ------------------------------------------------------------

    async def run(self) -> ReleaseResult:
        """Run the release; return what it did. Typed failures never raise.

        An exception that escapes is a defect. The lock's ``hold()`` then
        leaves the lock in ``failed_hold``, as for any failure it cannot
        classify, and the exception propagates.
        """
        if self._ran:
            raise DeployManagerError("a StopTheWorldRelease runs once; make another")
        self._ran = True
        try:
            require_stop_the_world(self._backend, self._profile_name, self._profile)
        except (MissingCapabilityError, CapabilityDeclarationError) as error:
            self._result.failure = ReleaseFailure(ReleasePhase.CAPABILITY_CHECK, str(error))
            return self._result
        self._result.phase = ReleasePhase.LOCK
        try:
            async with self._lock.hold(self._release_id):
                await self._locked()
        except _FailedHoldUnrecorded:
            # hold() tried failed_hold again, and this time it was confirmed.
            self._result.lock_error = None
            self._notes.append("failed_hold was confirmed on a later attempt")
        except DeployLockError as error:
            self._lock_error(error)
        self._finish_result()
        return self._result

    # -- the locked flow ---------------------------------------------------

    async def _locked(self) -> None:
        self._entered = True
        self._result.lock_token = self._lock.record.token
        try:
            last = await self._recover()
            await self._open_record(last)
            await self._classify_app()
            await self._check_job()
            await self._record_restore_point()
            holding = await self._quiesce()
            await self._confirm_drained(holding)
            execution = await self._submit_migration()
            await self._await_migration(execution)
            created = await self._create_revision()
            await self._gate(created)
            await self._promote(created)
            await self._succeed()
        except _Stop as stop:
            await self._handle(stop)

    async def _recover(self) -> Optional[LastRelease]:
        """Refuse, in ``failed_hold``, if the latest release may have migrated (C4)."""
        self._result.phase = ReleasePhase.RECOVERY
        try:
            last, entry = await self._ledger.latest()
        except ReleaseRecordError as error:
            # Nothing has changed, and the earlier release's record is left
            # as it is: the next release reads it again.
            raise _Stop(
                ReleasePhase.RECOVERY,
                f"the latest release's record could not be read, so whether its migration "
                f"may have run is unknown; nothing was changed: {error}",
            ) from error
        if entry is None or not entry.record.requires_operator:
            return last
        prior = entry.record
        found = await self._executions_of(prior)
        if prior.execution is not None:
            found += _logs_of(prior, JobExecutionId(prior.migrate_job, prior.execution))
        raise _Stop(
            ReleasePhase.RECOVERY,
            f"{describe_record(prior)}: its migration may have run, so this release refuses "
            f"and never submits it again{found}. Restore the database from its restore point "
            "if needed, then clear the hold (kestrel deploy lock clear-hold)",
            hold=True,
        )

    async def _executions_of(self, prior: ReleaseRecord) -> str:
        """What the backend lists for the earlier release's job, for the report only."""
        if prior.execution is not None:
            return ""
        try:
            found = await self._call(
                ReleasePhase.RECOVERY,
                "find_job_executions",
                lambda: self._backend.find_job_executions(prior.migrate_job, prior.release_id),
            )
        except _Stop as stop:
            return f"; its executions could not be listed ({stop.message})"
        if not found:
            return (
                "; no listed execution carries its release id, which does not prove the job "
                "never ran"
            )
        return f"; executions carrying its release id: {', '.join(str(e) for e in found)}" + "".join(
            _logs_of(prior, execution) for execution in found
        )

    async def _open_record(self, last: Optional[LastRelease]) -> None:
        self._result.phase = ReleasePhase.RECORD
        now = self._clock()
        record = ReleaseRecord(
            release_id=self._release_id,
            profile=self._profile_name,
            service=self._profile.service_name,
            holder=self._lock.holder,
            token=self._lock.record.token,
            image=str(self._image),
            secret_refs={key: secret_ref_text(ref) for key, ref in self._secret_refs.items()},
            secret_file_refs={
                path: secret_ref_text(ref) for path, ref in self._secret_file_refs.items()
            },
            migrate_job=self._settings.migrate_job,
            revision_suffix=self._suffix,
            started_at=now,
            updated_at=now,
            phase=ReleasePhase.RECORD,
        )
        try:
            entry: RecordEntry = await self._ledger.create(record)
            self._writer = ReleaseRecordWriter(self._ledger, entry, clock=self._clock)
            self._result.record = self._ledger.where(self._release_id)
            self._held(ReleasePhase.RECORD)
            await self._ledger.point_to(self._release_id, replacing=last)
        except ReleaseRecordError as error:
            raise _Stop(
                ReleasePhase.RECORD, f"this release's record could not be opened: {error}"
            ) from error

    async def _classify_app(self) -> None:
        self._result.phase = ReleasePhase.SNAPSHOT
        self._snapshot = tuple(
            await self._call(
                ReleasePhase.SNAPSHOT,
                "list_revisions",
                lambda: self._backend.list_revisions(self._profile),
            )
        )
        classified = _classify(self._snapshot)
        if (
            not self._settings.restore_point_declared
            and classified.kind is not ReleaseKind.FIRST_INSTALL
        ):
            raise _Stop(
                ReleasePhase.SNAPSHOT,
                f"the profile declares database = {NO_RESTORE_POINT_FIRST_INSTALL!r}, which "
                "only a first install may, and this app is not one; declare the database a "
                "failed release would be restored from",
            )
        self._classified = classified
        self._result.kind = classified.kind
        command_field = "migrate_command"
        if (
            classified.kind is ReleaseKind.FIRST_INSTALL
            and self._settings.first_install_migrate_command is not None
        ):
            command_field = "first_install_migrate_command"
        self._result.migrate_command_field = command_field
        await self._advance(
            ReleasePhase.SNAPSHOT,
            kind=classified.kind,
            snapshot=_snapshot_value(self._snapshot),
            restore_target=(
                None if classified.restore_target is None else classified.restore_target.id.name
            ),
            migrate_command=self._migrate_command,
            migrate_command_field=command_field,
        )

    @property
    def _migrate_command(self) -> tuple[str, ...]:
        if self._result.migrate_command_field == "first_install_migrate_command":
            return self._settings.first_install_migrate_command
        return self._settings.migrate_command

    async def _check_job(self) -> None:
        self._result.phase = ReleasePhase.JOB_CHECK
        await self._call(
            ReleasePhase.JOB_CHECK,
            "check_job",
            lambda: self._backend.check_job(
                self._image,
                self._settings.migrate_job,
                list(self._migrate_command),
                dict(self._settings.migrate_env),
                self._secret_refs,
                self._settings.migrate_timeout,
                profile=self._profile,
                release_id=self._release_id,
            ),
        )
        if self._profile.job_managed_identity is not None:
            # Record only a checked binding, before quiesce. Existing records
            # have a strict schema and notes already survive every phase.
            self._notes.append(f"job_managed_identity={self._profile.job_managed_identity}")
        await self._read_log_locator()

    async def _read_log_locator(self) -> None:
        """Where the migration's logs will be (#4549, rv-4549-1).

        Read at the job check, while the app still serves: a backend that
        declares ``job_log_locator`` and cannot answer refuses the release
        here. One that declares none gets no locator, and the release says
        so. The locator is recorded with the restore point, before quiesce
        and before the submit intent, so a release that ends in
        ``failed_hold`` with no execution id still names where to look.
        """
        job = self._settings.migrate_job
        if ContractOperation.JOB_LOG_LOCATOR not in declared_capabilities(self._backend):
            self._notes.append(
                f"{type(self._backend).__name__} declares no job_log_locator, so no log "
                f"locator is recorded for job {job}"
            )
            return
        locator = await self._call(
            ReleasePhase.JOB_CHECK,
            "job_log_locator",
            lambda: self._backend.job_log_locator(job, profile=self._profile),
        )
        if type(locator) is not JobLogLocator or locator.job != job:
            raise _Stop(
                ReleasePhase.JOB_CHECK,
                f"job_log_locator answered {locator!r}, not a JobLogLocator for job {job}",
            )
        self._result.log_locator = locator.to_dict()

    async def _record_restore_point(self) -> None:
        self._result.phase = ReleasePhase.RESTORE_POINT
        restore_point = {"database": self._settings.database, "recorded_at": _iso(self._clock())}
        await self._advance(
            ReleasePhase.RESTORE_POINT,
            restore_point=restore_point,
            log_locator=self._result.log_locator,
        )
        self._result.restore_point = restore_point

    async def _quiesce(self) -> RevisionId:
        """Quiesce an upgrade; a first install's holding revision already serves."""
        self._result.phase = ReleasePhase.QUIESCE
        classified = self._classified
        if classified.kind is ReleaseKind.FIRST_INSTALL:
            self._notes.append(
                f"first install: quiesce is a no-op; holding revision {classified.holding.id} "
                "serves"
            )
            return classified.holding.id
        record = await self._mutate(
            ReleasePhase.QUIESCE,
            "quiesce",
            lambda: self._backend.quiesce(
                self._profile,
                drain_timeout=self._settings.drain_timeout,
                poll_interval=self._settings.poll_interval,
            ),
        )
        return record.holding

    async def _confirm_drained(self, holding: RevisionId) -> None:
        """Read back, until the drain timeout, that only ``holding`` serves (item 4)."""
        self._result.phase = ReleasePhase.DRAIN
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.drain_timeout.total_seconds()
        while True:
            revisions = await self._call(
                ReleasePhase.DRAIN, "list_revisions", lambda: self._backend.list_revisions(self._profile)
            )
            shortfalls = drain_shortfalls(holding, revisions)
            if not shortfalls:
                break
            if loop.time() >= deadline:
                raise _Stop(
                    ReleasePhase.DRAIN,
                    f"the app did not read back drained onto {holding} within "
                    f"{self._settings.drain_timeout}: {'; '.join(shortfalls)}",
                )
            await asyncio.sleep(self._settings.poll_interval.total_seconds())
        drained_at = self._clock()
        await self._advance(ReleasePhase.DRAIN, holding_revision=holding.name, drained_at=drained_at)
        self._result.drained_at = _iso(drained_at)

    async def _submit_migration(self) -> JobExecutionId:
        """``run_job`` once; anything but ``NOT_SUBMITTED`` is at or after submit (C4)."""
        self._result.phase = ReleasePhase.MIGRATE_SUBMIT
        token = self._held(ReleasePhase.MIGRATE_SUBMIT)
        self._submitted = True
        self._result.submitted = True
        self._note_mutation(ReleasePhase.MIGRATE_SUBMIT, "run_job", token)
        recorder = _IntentRecorder(self)
        try:
            execution = await asyncio.wait_for(
                self._backend.run_job(
                    self._image,
                    self._settings.migrate_job,
                    list(self._migrate_command),
                    dict(self._settings.migrate_env),
                    self._secret_refs,
                    self._settings.migrate_timeout,
                    profile=self._profile,
                    release_id=self._release_id,
                    intents=recorder,
                ),
                self._bound.total_seconds(),
            )
        except JobSubmitError as error:
            if error.phase is JobSubmissionPhase.NOT_SUBMITTED and not recorder.called:
                self._submitted = False
                self._result.submitted = False
                raise _Stop(
                    ReleasePhase.MIGRATE_SUBMIT,
                    f"run_job refused before submitting; nothing was submitted: {error}",
                ) from error
            raise _Stop(
                ReleasePhase.MIGRATE_SUBMIT,
                f"the migration was submitted, or may have been: {error}",
            ) from error
        except TimeoutError as error:
            raise _Stop(
                ReleasePhase.MIGRATE_SUBMIT,
                f"run_job did not return within {self._bound}; the migration may have been "
                "submitted",
                uncertain=True,
            ) from error
        except DeployLockNotHeldError as error:
            # Raised by the intent recorder, which then recorded nothing; by
            # the recorder contract nothing was submitted, but the release
            # treats the submit as possible all the same (C4).
            raise _Stop(
                ReleasePhase.MIGRATE_SUBMIT,
                f"the deploy lock was lost as the submit intent was to be recorded: {error}",
                lock_lost=True,
            ) from error
        except DeployManagerError as error:
            # The intent recorder's own failures (a lost lock, an
            # unconfirmed record write) land here too: by the recorder
            # contract nothing was submitted after them, but the release
            # cannot prove it, so it is at or after the submit (C4).
            raise _Stop(
                ReleasePhase.MIGRATE_SUBMIT,
                f"run_job failed at or after recording the submit intent: {error}",
            ) from error
        self._result.execution = str(execution)
        if self._result.log_locator is not None:
            self._result.execution_logs = JobLogLocator.from_dict(
                self._result.log_locator
            ).for_execution(execution)
        await self._advance(ReleasePhase.MIGRATE_SUBMIT, execution=execution.name)
        return execution

    async def _await_migration(self, execution: JobExecutionId) -> None:
        """Read the execution until it ends, within the migrate timeout (X3)."""
        self._result.phase = ReleasePhase.MIGRATE_WAIT
        loop = asyncio.get_running_loop()
        timeout = self._settings.migrate_timeout
        deadline = loop.time() + timeout.total_seconds()
        outcome: Optional[JobOutcome] = None
        last_read = "no read completed"
        while True:
            self._held(ReleasePhase.MIGRATE_WAIT)
            try:
                outcome = await self._call(
                    ReleasePhase.MIGRATE_WAIT,
                    "job_outcome",
                    lambda: self._backend.job_outcome(execution),
                )
                last_read = outcome.value
            except _Stop as stop:
                # A read is idempotent: a failed one is read again until the
                # deadline, and never read as an outcome (X4).
                outcome = None
                last_read = stop.message
                logger.warning("Release %s: %s", self._release_id, stop.message)
            if outcome is not None and outcome.is_terminal:
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise _Stop(
                    ReleasePhase.MIGRATE_WAIT,
                    f"migration {execution} reached no terminal outcome within {timeout} "
                    f"(last read: {last_read}); it may still be running",
                )
            await asyncio.sleep(min(self._settings.poll_interval.total_seconds(), remaining))
        self._result.job_outcome = outcome.value
        await self._advance(ReleasePhase.MIGRATE_WAIT, job_outcome=outcome.value)
        if not outcome.succeeded:
            raise _Stop(ReleasePhase.MIGRATE_WAIT, f"migration {execution} ended {outcome.value}")

    async def _create_revision(self) -> RevisionId:
        self._result.phase = ReleasePhase.CREATE_REVISION
        self._create_attempted = True
        created = await self._mutate(
            ReleasePhase.CREATE_REVISION,
            "create_revision",
            lambda: self._backend.create_revision(
                self._image,
                self._profile,
                self._secret_refs,
                revision_suffix=self._suffix,
                secret_file_refs=self._secret_file_refs,
            ),
        )
        self._result.revision = created.name
        await self._advance(ReleasePhase.CREATE_REVISION, revision=created.name)
        return created

    async def _gate(self, created: RevisionId) -> None:
        self._result.phase = ReleasePhase.HEALTH_GATE
        url = await self._call(
            ReleasePhase.HEALTH_GATE, "revision_url", lambda: self._backend.revision_url(created)
        )
        readiness = await strict_readiness_gate(
            url,
            path=self._settings.health_path,
            attempts=self._settings.health_attempts,
            timeout=self._settings.health_timeout.total_seconds(),
            interval=self._settings.poll_interval.total_seconds(),
            expect_json=dict(self._settings.health_json) or None,
            probe=self._probe,
        )
        self._result.readiness = readiness.to_dict()
        await self._advance(ReleasePhase.HEALTH_GATE, readiness=readiness.to_dict())
        if not readiness.ready:
            raise _Stop(
                ReleasePhase.HEALTH_GATE,
                f"revision {created} failed the health gate ({readiness.gate}): "
                f"{readiness.failure}: {readiness.detail}",
            )

    async def _promote(self, created: RevisionId) -> None:
        self._result.phase = ReleasePhase.PROMOTE
        await self._mutate(
            ReleasePhase.PROMOTE, "promote", lambda: self._backend.promote(created)
        )
        self._result.phase = ReleasePhase.CONFIRM
        revisions = await self._call(
            ReleasePhase.CONFIRM, "list_revisions", lambda: self._backend.list_revisions(self._profile)
        )
        found = [revision for revision in revisions if revision.id == created]
        others = [f"{r.id} {r.traffic}%" for r in revisions if r.id != created and r.traffic]
        if (
            len(found) != 1
            or found[0].traffic != 100
            or not found[0].ready
            or found[0].holding
            or others
        ):
            state = (
                "not listed"
                if not found
                else f"traffic={found[0].traffic}% ready={found[0].ready} holding={found[0].holding}"
            )
            raise _Stop(
                ReleasePhase.CONFIRM,
                f"after promote, revision {created} reads {state}"
                + (f"; traffic also on {', '.join(others)}" if others else ""),
            )

    async def _succeed(self) -> None:
        """Record success while the lock is still held; ``hold()`` then releases it.

        Succeeded is written first: a release that unlocked and then failed
        to record success would leave an intent with no outcome, and the
        next release would refuse.
        """
        self._result.phase = ReleasePhase.DONE
        self._result.outcome = ReleaseOutcome.SUCCEEDED
        try:
            await self._advance_record(
                phase=ReleasePhase.DONE, outcome=ReleaseOutcome.SUCCEEDED
            )
        except ReleaseRecordError as error:
            self._result.record_error = (
                f"the release succeeded, but recording it did not confirm ({error}); the "
                "next release will refuse until an operator clears it"
            )

    # -- failure handling --------------------------------------------------

    async def _handle(self, stop: _Stop) -> None:
        self._result.failure = ReleaseFailure(stop.phase, stop.message)
        logger.error("Release %s stopped at %s: %s", self._release_id, stop.phase.value, stop.message)
        if stop.lock_lost:
            await self._stop_lock_lost(stop)
        elif stop.hold:
            await self._end_in_failed_hold(stop, regime="refused before changing anything")
        elif self._submitted:
            await self._fail_after_submit(stop)
        elif not self._mutated:
            self._result.outcome = ReleaseOutcome.REFUSED
            await self._record_end(ReleaseOutcome.REFUSED, stop)
        else:
            await self._restore(stop)

    async def _stop_lock_lost(self, stop: _Stop) -> None:
        self._result.outcome = ReleaseOutcome.LOCK_LOST
        self._notes.append("the deploy lock was lost: no further provider call was made")
        if self._submitted:
            await self._record_end(ReleaseOutcome.LOCK_LOST, stop)
            await self._try_failed_hold(stop, regime="lock lost after the migration was submitted")
            return
        if self._mutated and self._classified is not None and self._classified.restore_target:
            self._notes.append(
                f"the app was not restored to {self._classified.restore_target.id}; it may be "
                "on its holding revision"
            )
        await self._record_end(ReleaseOutcome.LOCK_LOST, stop)

    async def _restore(self, stop: _Stop) -> None:
        """Regime (a): put back what served, then let ``hold()`` release the lock."""
        classified = self._classified
        if stop.uncertain:
            await self._end_in_failed_hold(
                stop,
                regime=(
                    "a call outlasted its bound before the migration and may still be running, "
                    "so nothing was restored"
                ),
            )
            return
        if classified is None or classified.restore_target is None:
            self._result.outcome = ReleaseOutcome.ABORTED
            self._notes.append(
                "nothing to restore: the holding revision served before this release and still does"
            )
            await self._record_end(ReleaseOutcome.ABORTED, stop)
            return
        target = classified.restore_target
        self._result.phase = ReleasePhase.RESTORE
        try:
            await self._mutate(
                ReleasePhase.RESTORE,
                "rollback",
                lambda: self._backend.rollback(
                    target.id,
                    target.image,
                    activation_timeout=self._settings.drain_timeout,
                    poll_interval=self._settings.poll_interval,
                ),
            )
        except _Stop as restore_failed:
            if restore_failed.lock_lost:
                self._notes.append(f"the lock was lost before restoring {target.id}")
                await self._stop_lock_lost(stop)
                return
            self._notes.append(f"restoring {target.id} failed: {restore_failed.message}")
            await self._end_in_failed_hold(
                stop, regime=f"failed before the migration, and restoring {target.id} failed"
            )
            return
        self._result.outcome = ReleaseOutcome.ABORTED
        self._notes.append(f"restored all traffic to {target.id} ({target.image})")
        await self._record_end(ReleaseOutcome.ABORTED, stop)

    async def _fail_after_submit(self, stop: _Stop) -> None:
        """Regime (b): retire the new revision, keep the app held, ``failed_hold``."""
        if self._create_attempted:
            if stop.uncertain:
                # The call that outlasted its bound is the one the stop names:
                # create_revision, or promote after the revision was made.
                self._notes.append(
                    f"{stop.phase.value} outlasted its bound and may still apply; the new "
                    "revision was not deactivated"
                )
            else:
                await self._retire_new_revision()
        await self._end_in_failed_hold(stop, regime="failed at or after the migration submit")

    async def _retire_new_revision(self) -> None:
        """Deactivate this release's revision if it exists and carries no traffic."""
        snapshot_ids = {revision.id for revision in self._snapshot}
        try:
            revisions = await self._call(
                ReleasePhase.CREATE_REVISION,
                "list_revisions",
                lambda: self._backend.list_revisions(self._profile),
            )
        except _Stop as stop:
            self._notes.append(f"the new revision was not retired: {stop.message}")
            return
        mine = [r for r in revisions if r.id not in snapshot_ids and not r.holding]
        if not mine:
            self._notes.append("this release left no application revision to retire")
            return
        if len(mine) > 1:
            self._notes.append(
                f"{len(mine)} application revisions appeared during the release "
                f"({', '.join(str(r.id) for r in mine)}); none was deactivated"
            )
            return
        revision = mine[0]
        if revision.traffic:
            self._notes.append(
                f"new revision {revision.id} carries {revision.traffic}% of the traffic; it was "
                "left as it is"
            )
            return
        if not revision.active:
            self._notes.append(f"new revision {revision.id} is already inactive")
            return
        try:
            await self._mutate(
                ReleasePhase.CREATE_REVISION,
                "deactivate",
                lambda: self._backend.deactivate(revision.id),
            )
        except _Stop as stop:
            self._notes.append(f"new revision {revision.id} was not deactivated: {stop.message}")
            return
        self._notes.append(f"deactivated new revision {revision.id}")

    async def _end_in_failed_hold(self, stop: _Stop, *, regime: str) -> None:
        self._result.outcome = ReleaseOutcome.FAILED_HOLD
        await self._record_end(ReleaseOutcome.FAILED_HOLD, stop)
        await self._try_failed_hold(stop, regime=regime)

    async def _try_failed_hold(self, stop: _Stop, *, regime: str) -> None:
        """Leave the lock in ``failed_hold``; if unconfirmed, make ``hold()`` try again."""
        where = self._result.record or "no release record"
        reason = _one_line(
            f"release {self._release_id} {regime} at {stop.phase.value}: {stop.message} "
            f"(record: {where})",
            MAX_LOCK_REASON,
        )
        try:
            await self._lock.fail_hold(reason)
        except (DeployLockUncertainError, DeployLockNotHeldError) as error:
            self._lock_error(error)
            raise _FailedHoldUnrecorded(str(error)) from error

    async def _record_end(self, outcome: ReleaseOutcome, stop: _Stop) -> None:
        if self._writer is None:
            return
        try:
            await self._advance_record(
                phase=stop.phase, outcome=outcome, failure=ReleaseFailure(stop.phase, stop.message).to_dict()
            )
        except ReleaseRecordError as error:
            self._result.record_error = f"the release's end could not be recorded: {error}"

    # -- calls -------------------------------------------------------------

    def _held(self, phase: ReleasePhase) -> int:
        """The fencing token, or ``_Stop`` if the lock may no longer be relied on."""
        try:
            return self._lock.assert_held()
        except DeployLockNotHeldError as error:
            raise _Stop(phase, f"the deploy lock is no longer held: {error}", lock_lost=True) from error

    def _note_mutation(self, phase: ReleasePhase, operation: str, token: int) -> None:
        self._mutations.append(
            {"phase": phase.value, "operation": operation, "token": token, "at": _iso(self._clock())}
        )

    async def _call(
        self, phase: ReleasePhase, operation: str, call: Callable[[], Awaitable[_T]]
    ) -> _T:
        """A provider read, bounded like a mutation; a failure is ``_Stop`` at ``phase``."""
        try:
            return await asyncio.wait_for(call(), self._bound.total_seconds())
        except TimeoutError as error:
            raise _Stop(phase, f"{operation} did not return within {self._bound}") from error
        except DeployManagerError as error:
            raise _Stop(phase, f"{operation} failed: {error}") from error

    async def _mutate(
        self, phase: ReleasePhase, operation: str, call: Callable[[], Awaitable[_T]]
    ) -> _T:
        """``assert_held``, then one mutating call bounded by ``max_mutating_call``."""
        token = self._held(phase)
        self._mutated = True
        self._note_mutation(phase, operation, token)
        try:
            return await asyncio.wait_for(call(), self._bound.total_seconds())
        except TimeoutError as error:
            raise _Stop(
                phase,
                f"{operation} did not return within {self._bound}; its outcome is unknown and "
                "it may still be running",
                uncertain=True,
            ) from error
        except DeployManagerError as error:
            raise _Stop(phase, f"{operation} failed: {error}") from error

    async def _advance(self, phase: ReleasePhase, **changes: Any) -> None:
        """Record progress; a record that cannot be written stops the release at ``phase``."""
        try:
            await self._advance_record(phase=phase, **changes)
        except ReleaseRecordError as error:
            raise _Stop(phase, f"the release record could not be written: {error}") from error

    async def _advance_record(self, **changes: Any) -> ReleaseRecord:
        return await self._writer.advance(
            mutations=tuple(self._mutations), notes=tuple(self._notes), **changes
        )

    # -- results -----------------------------------------------------------

    def _lock_error(self, error: DeployLockError) -> None:
        if not self._entered:
            # The lock was never acquired: nothing was changed.
            self._result.phase = ReleasePhase.LOCK
            self._result.outcome = ReleaseOutcome.REFUSED
            self._result.failure = ReleaseFailure(ReleasePhase.LOCK, str(error))
            return
        self._result.lock_error = str(error)

    def _finish_result(self) -> None:
        self._result.notes = list(self._notes)
        record = self._lock.record
        if record is not None and self._entered:
            self._result.lock_state = record.state.value
            if (
                self._result.outcome is ReleaseOutcome.FAILED_HOLD
                and record.state is not LockState.FAILED_HOLD
                and self._result.lock_error is None
            ):
                self._result.lock_error = (
                    f"failed_hold was not confirmed; the lock last read {record.state.value}"
                )


class _IntentRecorder:
    """The release's durable :class:`~.contract.SubmitIntentRecorder` (C4).

    It writes ``submit_intent_at`` into the release record and returns only
    once the write is confirmed. It refuses, recording nothing, when the
    lock is no longer held or the intent is not this release's.
    """

    def __init__(self, release: StopTheWorldRelease) -> None:
        self._release = release
        self.called = False

    async def record_submit_intent(self, intent: SubmitIntent) -> None:
        self.called = True
        release = self._release
        expected = SubmitIntent(release._release_id, release._settings.migrate_job)
        if intent != expected:
            raise ReleaseRecordError(
                f"run_job asked to record {intent}, not this release's {expected}"
            )
        release._lock.assert_held()
        await release._advance_record(
            phase=ReleasePhase.MIGRATE_SUBMIT, submit_intent_at=release._clock()
        )


__all__ = [
    "RELEASE_ID_PREFIX",
    "STOP_THE_WORLD_OPERATIONS",
    "ReleaseFailure",
    "ReleaseResult",
    "StopTheWorldRelease",
    "new_release_id",
    "require_stop_the_world",
    "required_operations",
    "utc_now",
]
