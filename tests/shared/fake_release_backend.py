"""Stand-in deploy backends for manager-level and contract tests (#4412).

``DeployManagerCore.deploy_profile`` asks a backend for the digest its
registry reports and for one pinned version per ``[secrets]`` entry before
it deploys, and refuses a backend that does not declare those operations
(X1). ``FakeReleaseBackend`` declares and implements exactly them (L2).
``FakeRevisionBackend`` adds the revision and job operations (L3) in memory,
with the outcomes the conformance suite holds every backend to. Neither
touches a cloud, a registry or a secret store.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from kestrel_sovereign.features.deploy.contract import (
    ContractOperation,
    ImageDigestRef,
    JobExecutionId,
    JobLogLocator,
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    LogSystem,
    QuiesceError,
    QuiesceRecord,
    Revision,
    RevisionId,
    SecretStoreKind,
    SubmitIntent,
    SubmitIntentRecorder,
    VersionedSecretRef,
    require_image_digest,
    require_revision_suffix,
    require_secret_refs,
)
from kestrel_sovereign.features.deploy.models import DeployManagerError
from kestrel_sovereign.features.deploy.providers.base import require_declared_secret_refs
from kestrel_sovereign.features.deploy.secrets import parse_secret_reference

#: The digest every image of this fake resolves to.
FAKE_DIGEST = "sha256:" + "e" * 64
#: Where this fake says every job's logs are (#4549).
FAKE_LOG_WORKSPACE = "fake-workspace"


class FakeReleaseBackend:
    """Declares DEPLOY, PUSH_IMAGE and RESOLVE_SECRET; records each call."""

    contract_operations = frozenset(
        {
            ContractOperation.DEPLOY,
            ContractOperation.PUSH_IMAGE,
            ContractOperation.RESOLVE_SECRET,
        }
    )
    secret_store_kind = SecretStoreKind.SECRET_MANAGER
    registry = "gcr.io/test-project"

    def __init__(self) -> None:
        self.digest_reads: List[Tuple[str, str]] = []
        self.resolved: List[str] = []
        self.deploy_calls: List[Dict[str, Any]] = []

    def push_image(self, *args: Any, **kwargs: Any) -> ImageDigestRef:
        raise AssertionError("a deploy never pushes an image")

    def image_digest(
        self, profile: Any, image_name: str, tag: str, *, require_index: bool = False
    ) -> ImageDigestRef:
        self.digest_reads.append((image_name, tag))
        return ImageDigestRef(f"{self.registry}/{image_name}", FAKE_DIGEST)

    def resolve_secret(self, profile: Any, reference: str) -> VersionedSecretRef:
        """Pin ``<name>`` to version 1 and ``<name>:<n>`` to ``n``."""
        self.resolved.append(reference)
        name, version = parse_secret_reference(reference)
        return VersionedSecretRef(self.secret_store_kind, name, version or "1")

    async def deploy(
        self,
        *,
        image: ImageDigestRef,
        service_name: str,
        profile: Any,
        secrets: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> Dict[str, Any]:
        self.deploy_calls.append(
            {"image": image, "service_name": service_name, "profile": profile, "secrets": secrets}
        )
        return self.deploy_result(service_name)

    def deploy_result(self, service_name: str) -> Dict[str, Any]:
        return {"service_url": "https://stub", "revision": "stub-rev-1"}


# ---------------------------------------------------------------------------
# Revisions and jobs (#4412 L3)
# ---------------------------------------------------------------------------


@dataclass
class _FakeRevision:
    image: ImageDigestRef
    traffic: int = 0
    active: bool = True
    replicas: int = 1
    ready: bool = True
    holding: bool = False


@dataclass
class _FakeExecution:
    id: JobExecutionId
    release_id: str
    status: Optional[JobOutcome] = JobOutcome.RUNNING


class FakeRevisionBackend(FakeReleaseBackend):
    """The release contract's revision and job operations, in memory.

    The same signatures and outcomes as ``AzureContainerProvider``, with
    none of its platform: a revision is ``<service>-<suffix>``, quiesce
    routes traffic to ``<service>-hold``, and a job execution is
    ``<job>-<n>`` labelled with its release id. ``fail`` makes the next
    call of a named read or the submit fail, the way a cloud call fails.
    """

    contract_operations = FakeReleaseBackend.contract_operations | frozenset(
        {
            ContractOperation.RUN_JOB,
            ContractOperation.CHECK_JOB,
            ContractOperation.JOB_LOG_LOCATOR,
            ContractOperation.JOB_OUTCOME,
            ContractOperation.FIND_JOB_EXECUTIONS,
            ContractOperation.CREATE_REVISION,
            ContractOperation.LIST_REVISIONS,
            ContractOperation.REVISION_URL,
            ContractOperation.PROMOTE,
            ContractOperation.DEACTIVATE,
            ContractOperation.ROLLBACK,
            ContractOperation.QUIESCE,
        }
    )

    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service
        self.revisions: Dict[str, _FakeRevision] = {}
        self.jobs: Dict[str, timedelta] = {}
        self.executions: Dict[str, List[_FakeExecution]] = {}
        self.starts: List[str] = []
        self.job_checks: List[str] = []
        self.calls: List[str] = []
        self.created_with: List[Dict[str, Any]] = []
        #: What a new execution reads until a test changes it.
        self.new_execution_status: Optional[JobOutcome] = JobOutcome.RUNNING
        self._outcome_script: List[Optional[JobOutcome]] = []
        #: Everything run_job and check_job were asked to run, in order.
        self.job_runs: List[Dict[str, Any]] = []
        #: ``operation`` -> a callable run (and awaited, if it returns an
        #: awaitable) as each call of it starts, before any injected failure.
        self.before: Dict[str, Callable[[], Union[None, Awaitable[None]]]] = {}
        self._failing: Dict[str, Tuple[Exception, int]] = {}
        self._hanging: set = set()

    # -- controls ------------------------------------------------------------

    def seed_live(self, suffix: str, image: ImageDigestRef) -> RevisionId:
        revision = RevisionId(self.service, f"{self.service}-{suffix}")
        self.revisions[revision.name] = _FakeRevision(image=image, traffic=100)
        return revision

    def add_job(self, job: str, replica_timeout: timedelta) -> None:
        self.jobs[job] = replica_timeout

    def fail(self, operation: str, error: Exception, *, after: int = 0) -> None:
        """Fail the next ``operation``, or the one after ``after`` calls that succeed.

        ``operation`` is an operation's name (the call fails before it
        changes anything), ``<name>:after`` (the change is made and then the
        call fails, so its outcome is unknown to the caller), ``plan_job``
        (run_job's own checks), ``submit`` or ``quiesce:partial`` (traffic
        moves to the holding revision, then quiesce raises QuiesceError).
        """
        self._failing[operation] = (error, after)

    def script_outcomes(self, *outcomes: Optional[JobOutcome]) -> None:
        """Each later ``job_outcome`` read first moves its execution to the next of these."""
        self._outcome_script.extend(outcomes)

    def hang(self, operation: str) -> None:
        """Make the next ``operation`` call wait until it is cancelled."""
        self._hanging.add(operation)

    async def _gate(self, operation: str) -> None:
        self.calls.append(operation)
        hook = self.before.get(operation)
        if hook is not None:
            outcome = hook()
            if inspect.isawaitable(outcome):
                await outcome
        if operation in self._hanging:
            self._hanging.discard(operation)
            await asyncio.Event().wait()
        self._maybe_fail(operation)

    def _take_failure(self, operation: str) -> Optional[Exception]:
        found = self._failing.get(operation)
        if found is None:
            return None
        error, after = found
        if after:
            self._failing[operation] = (error, after - 1)
            return None
        del self._failing[operation]
        return error

    def _maybe_fail(self, operation: str) -> None:
        error = self._take_failure(operation)
        if error is not None:
            raise DeployManagerError(f"{operation} failed: {error}") from error

    def _revision(self, revision: RevisionId) -> _FakeRevision:
        if type(revision) is not RevisionId:
            raise TypeError(f"revision must be a RevisionId, not {type(revision).__name__}")
        found = self.revisions.get(revision.name)
        if revision.service != self.service or found is None:
            raise DeployManagerError(f"revision {revision} does not exist")
        return found

    def _route_all(self, name: str) -> None:
        for revision_name, revision in self.revisions.items():
            revision.traffic = 100 if revision_name == name else 0

    # -- revisions -----------------------------------------------------------

    def seed_holding_only(self) -> RevisionId:
        """A first install: the app exists with only its holding revision at 100%."""
        holding = RevisionId(self.service, f"{self.service}-hold")
        maintenance = ImageDigestRef(f"{self.registry}/maintenance", FAKE_DIGEST)
        self.revisions[holding.name] = _FakeRevision(
            image=maintenance, traffic=100, holding=True
        )
        return holding

    async def list_revisions(self, profile: Any) -> Tuple[Revision, ...]:
        await self._gate("list_revisions")
        return tuple(
            Revision(
                id=RevisionId(self.service, name),
                image=r.image,
                traffic=r.traffic,
                active=r.active,
                replicas=r.replicas,
                ready=r.active and r.ready,
                holding=r.holding,
            )
            for name, r in self.revisions.items()
        )

    async def create_revision(
        self,
        image: ImageDigestRef,
        profile: Any,
        secret_refs: Mapping[str, VersionedSecretRef],
        *,
        revision_suffix: str,
        env_vars: Optional[Mapping[str, str]] = None,
        secret_file_refs: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> RevisionId:
        await self._gate("create_revision")
        image = require_image_digest(image)
        require_declared_secret_refs(profile, secret_refs, self.secret_store_kind)
        require_declared_secret_refs(
            profile, secret_file_refs, self.secret_store_kind, field="secret_files"
        )
        suffix = require_revision_suffix(revision_suffix)
        revision = RevisionId(self.service, f"{self.service}-{suffix}")
        if revision.name in self.revisions:
            raise DeployManagerError(f"revision {revision} already exists")
        if sum(r.traffic for r in self.revisions.values()) != 100:
            raise DeployManagerError("no revision holds all traffic; nothing is created")
        self.revisions[revision.name] = _FakeRevision(image=image)
        self.created_with.append(
            {
                "secret_refs": dict(secret_refs),
                "secret_file_refs": None if secret_file_refs is None else dict(secret_file_refs),
                "env_vars": env_vars,
            }
        )
        self._maybe_fail("create_revision:after")
        return revision

    async def revision_url(self, revision: RevisionId) -> str:
        await self._gate("revision_url")
        if not self._revision(revision).active:
            raise DeployManagerError(f"revision {revision} is not active")
        return f"https://{revision.name}.fake.example"

    async def promote(self, revision: RevisionId) -> None:
        await self._gate("promote")
        found = self._revision(revision)
        if found.holding or not (found.active and found.ready):
            raise DeployManagerError(f"revision {revision} is not ready")
        self._route_all(revision.name)
        self._maybe_fail("promote:after")

    async def deactivate(self, revision: RevisionId) -> None:
        await self._gate("deactivate")
        found = self._revision(revision)
        if found.traffic:
            raise DeployManagerError(f"revision {revision} carries traffic")
        found.active = False
        found.replicas = 0

    async def rollback(
        self,
        revision: RevisionId,
        image: ImageDigestRef,
        *,
        activation_timeout: timedelta,
        poll_interval: timedelta,
    ) -> None:
        await self._gate("rollback")
        found = self._revision(revision)
        if found.holding or found.image != require_image_digest(image):
            raise DeployManagerError(f"revision {revision} does not run {image}")
        found.active = True
        found.replicas = 1
        self._route_all(revision.name)

    async def quiesce(
        self, profile: Any, *, drain_timeout: timedelta, poll_interval: timedelta
    ) -> QuiesceRecord:
        await self._gate("quiesce")
        holding = RevisionId(self.service, f"{self.service}-hold")
        prior = tuple(
            (RevisionId(self.service, name), r.traffic)
            for name, r in self.revisions.items()
            if r.traffic and not r.holding
        )
        maintenance = ImageDigestRef(f"{self.registry}/maintenance", FAKE_DIGEST)
        self.revisions.setdefault(
            holding.name, _FakeRevision(image=maintenance, holding=True)
        ).active = True
        self._route_all(holding.name)
        partial = self._take_failure("quiesce:partial")
        if partial is not None:
            raise QuiesceError(
                f"quiesce failed part-way: {partial}", holding=holding, prior_traffic=prior
            ) from partial
        quiesced = []
        for name, revision in self.revisions.items():
            if name != holding.name and revision.active:
                revision.active = False
                revision.replicas = 0
                quiesced.append(RevisionId(self.service, name))
        return QuiesceRecord(holding=holding, quiesced=tuple(quiesced), prior_traffic=prior)

    # -- jobs ----------------------------------------------------------------

    async def run_job(
        self,
        image: ImageDigestRef,
        job: str,
        command: Sequence[str],
        env: Mapping[str, str],
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
        *,
        profile: Any,
        release_id: str,
        intents: SubmitIntentRecorder,
    ) -> JobExecutionId:
        self.job_runs.append(
            {"call": "run_job", "job": job, "command": list(command), "env": dict(env),
             "secret_refs": dict(secret_refs), "timeout": timeout, "release_id": release_id}
        )
        await self._gate("run_job")
        try:
            intent = SubmitIntent(release_id, job)
            self._maybe_fail("plan_job")
            self._check_job(image, job, secret_refs, timeout)
        except (DeployManagerError, TypeError) as e:
            raise JobSubmitError(JobSubmissionPhase.NOT_SUBMITTED, str(e)) from e
        await intents.record_submit_intent(intent)
        self.starts.append(job)
        execution = JobExecutionId(job, f"{job}-{len(self.starts)}")
        self.executions.setdefault(job, []).append(
            _FakeExecution(execution, release_id, self.new_execution_status)
        )
        error = self._take_failure("submit")
        if error is not None:
            raise JobSubmitError(
                JobSubmissionPhase.AT_OR_AFTER_SUBMIT, f"submit unconfirmed: {error}", intent
            ) from error
        return execution

    def _check_job(
        self,
        image: ImageDigestRef,
        job: str,
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
    ) -> None:
        """What run_job and check_job both refuse; reads only."""
        require_image_digest(image)
        require_secret_refs(secret_refs, self.secret_store_kind)
        if job not in self.jobs:
            raise DeployManagerError(f"job {job} does not exist")
        if self.jobs[job] > timeout:
            raise DeployManagerError(f"job {job} may outlive the release's timeout")

    async def check_job(
        self,
        image: ImageDigestRef,
        job: str,
        command: Sequence[str],
        env: Mapping[str, str],
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
        *,
        profile: Any,
        release_id: str,
    ) -> None:
        self.job_checks.append(job)
        self.job_runs.append(
            {"call": "check_job", "job": job, "command": list(command), "env": dict(env),
             "secret_refs": dict(secret_refs), "timeout": timeout, "release_id": release_id}
        )
        await self._gate("check_job")
        try:
            SubmitIntent(release_id, job)
            self._check_job(image, job, secret_refs, timeout)
        except TypeError as e:
            raise DeployManagerError(f"check_job failed: {e}") from e

    async def job_log_locator(self, job: str, *, profile: Any) -> JobLogLocator:
        """Where ``job``'s logs are: one workspace, queried by execution id (#4549)."""
        await self._gate("job_log_locator")
        if job not in self.jobs:
            raise DeployManagerError(f"job {job} does not exist")
        return JobLogLocator(
            job,
            LogSystem.AZURE_LOG_ANALYTICS,
            f"fake workspace {FAKE_LOG_WORKSPACE}",
            workspace=FAKE_LOG_WORKSPACE,
            query=f"logs | where job == '{job}' and execution == '{{execution}}'",
        )

    def _execution(self, execution: JobExecutionId) -> Optional[_FakeExecution]:
        for found in self.executions.get(execution.job, []):
            if found.id == execution:
                return found
        return None

    def set_outcome(self, execution: JobExecutionId, outcome: Optional[JobOutcome]) -> None:
        self._execution(execution).status = outcome

    def forget(self, execution: JobExecutionId) -> None:
        self.executions[execution.job] = [
            e for e in self.executions.get(execution.job, []) if e.id != execution
        ]

    async def job_outcome(self, execution: JobExecutionId) -> JobOutcome:
        await self._gate("job_outcome")
        found = self._execution(execution)
        if found is not None and self._outcome_script:
            found.status = self._outcome_script.pop(0)
        if found is None or found.status is None:
            return JobOutcome.UNKNOWN
        return found.status

    async def find_job_executions(self, job: str, release_id: str) -> Tuple[JobExecutionId, ...]:
        await self._gate("find_job_executions")
        return tuple(e.id for e in self.executions.get(job, []) if e.release_id == release_id)
