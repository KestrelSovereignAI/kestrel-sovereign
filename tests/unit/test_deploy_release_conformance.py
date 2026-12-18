"""Release-contract conformance: revisions, quiesce and jobs (#4412 L3).

rv-4412-1 item 7: "A conformance suite runs against a fake backend plus each
real backend." Every test here runs against the in-memory
``FakeRevisionBackend`` and against ``AzureContainerProvider`` talking to a
stateful fake of the Container Apps SDK (no Azure call is made). A backend
conforms when, through the contract alone:

* a revision is created at 0% traffic, named by its exact id, and a suffix
  is never reused (item 4, X2);
* a revision mounts the profile's secret files only as the pinned refs the
  caller passes, and a declared file it was not given creates nothing
  (#4412 L3b);
* a revision listing that fails raises, and never reads as empty (X4);
* promote and rollback route all traffic to one exact revision;
* quiesce returns only once no application revision is active, holds a
  replica or carries traffic, and a rollback to the prior revision reverses
  it;
* run_job records the submit intent before it submits, submits once, and an
  unconfirmed submit is never resubmitted but is found by release id (C4);
* job_outcome reads UNKNOWN for anything it cannot confirm, and UNKNOWN is
  not success (X3).

Cloud Run declares none of these operations (the tracked follow-up), so a
strategy needing them is refused by name.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import List, Optional

import pytest

from kestrel_sovereign.features.deploy.contract import (
    ImageDigestRef,
    JobExecutionId,
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    MissingCapabilityError,
    RevisionId,
    SecretStoreKind,
    SubmitIntent,
    VersionedSecretRef,
    declared_capabilities,
    require_capabilities,
)
from kestrel_sovereign.features.deploy.models import (
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.providers import CloudRunProvider
from kestrel_sovereign.features.deploy.stop_the_world import STOP_THE_WORLD_OPERATIONS
from tests.shared.fake_release_backend import FakeRevisionBackend

#: What stop_the_world (L5) and its recovery require of a backend.
RELEASE_OPERATIONS = STOP_THE_WORLD_OPERATIONS
SERVICE = "frinz-api"
JOB = "frinz-migrate"
RELEASE = "rel-20261218-01"
WAIT = dict(drain_timeout=timedelta(seconds=5), poll_interval=timedelta(0))
ACTIVATE = dict(activation_timeout=timedelta(seconds=5), poll_interval=timedelta(0))
TIMEOUT = timedelta(hours=1)


class RecorderDown(Exception):
    """The intent store is unreachable."""


class Recorder:
    """A SubmitIntentRecorder that notes how many submits had happened by then."""

    def __init__(self, starts, *, fail: bool = False) -> None:
        self._starts = starts
        self._fail = fail
        self.intents: List[SubmitIntent] = []
        self.starts_when_recorded: List[int] = []

    async def record_submit_intent(self, intent: SubmitIntent) -> None:
        self.starts_when_recorded.append(self._starts())
        if self._fail:
            raise RecorderDown("intent store unreachable")
        self.intents.append(intent)


# ---------------------------------------------------------------------------
# Harnesses: the same controls over each backend
# ---------------------------------------------------------------------------


class FakeHarness:
    name = "fake"
    registry = "gcr.io/test-project"

    def __init__(self) -> None:
        self.backend = FakeRevisionBackend(SERVICE)
        self.live_image = ImageDigestRef(f"{self.registry}/app", "sha256:" + "1" * 64)
        self.new_image = ImageDigestRef(f"{self.registry}/app", "sha256:" + "2" * 64)
        self.profile = DeploymentProfile(
            provider=DeployProviderType.CLOUD_RUN,
            service_name=SERVICE,
            region="us-central1",
            secrets={"DATABASE_URL": "db-url"},
        )
        self.refs = {
            "DATABASE_URL": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "db-url", "1")
        }
        self.live = self.backend.seed_live("live", self.live_image)
        self.backend.add_job(JOB, timedelta(minutes=30))

    def starts(self) -> int:
        return len(self.backend.starts)

    def fail_revision_listing(self) -> None:
        self.backend.fail("list_revisions", ConnectionError("503"))

    fail_revision_listing_midway = fail_revision_listing

    def fail_execution_listing(self) -> None:
        self.backend.fail("find_job_executions", ConnectionError("503"))

    def fail_outcome_read(self) -> None:
        self.backend.fail("job_outcome", ConnectionError("503"))

    def lose_submit_answer(self) -> None:
        self.backend.fail("submit", TimeoutError("no answer"))

    def set_status(self, execution: JobExecutionId, status: Optional[str]) -> None:
        self.backend.set_outcome(
            execution,
            {
                "succeeded": JobOutcome.SUCCEEDED,
                "failed": JobOutcome.FAILED,
                "cancelled": JobOutcome.CANCELLED,
                "running": JobOutcome.RUNNING,
                "ambiguous": None,
            }[status],
        )

    def forget(self, execution: JobExecutionId) -> None:
        self.backend.forget(execution)

    def remove_job(self) -> None:
        del self.backend.jobs[JOB]

    def make_unready(self, revision: RevisionId) -> None:
        self.backend.revisions[revision.name].ready = False


class AzureHarness:
    name = "azure"

    def __init__(self) -> None:
        pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")
        from azure.core.exceptions import HttpResponseError, ServiceResponseError

        from tests.shared.fake_container_apps import SeededRelease

        self._http_error = HttpResponseError
        self._lost = ServiceResponseError
        seeded = SeededRelease(drain_reads=1)
        assert (seeded.service, seeded.job, seeded.release) == (SERVICE, JOB, RELEASE)
        self.fake = seeded.fake
        self.backend = seeded.provider
        self.profile = seeded.profile
        self.refs = seeded.refs
        self.live = seeded.live
        self.live_image = seeded.live_image
        self.new_image = seeded.new_image

    def starts(self) -> int:
        return len(self.fake.starts)

    def fail_revision_listing(self) -> None:
        self.fake.fail("container_apps_revisions.list_revisions", self._http_error("503"))

    def fail_revision_listing_midway(self) -> None:
        self.fake.fail("container_apps_revisions.list_revisions:page", self._http_error("503"))

    def fail_execution_listing(self) -> None:
        self.fake.fail("jobs_executions.list", self._http_error("503"))

    def fail_outcome_read(self) -> None:
        self.fake.fail("job_execution", self._http_error("503"))

    def lose_submit_answer(self) -> None:
        self.fake.fail("jobs.begin_start:after", self._lost("connection reset"))

    def set_status(self, execution: JobExecutionId, status: Optional[str]) -> None:
        self.fake.set_execution_status(
            JOB,
            execution.name,
            {
                "succeeded": "Succeeded",
                "failed": "Failed",
                "cancelled": "Stopped",
                "running": "Running",
                "ambiguous": "Degraded",
            }[status],
        )

    def forget(self, execution: JobExecutionId) -> None:
        self.fake.forget_execution(JOB, execution.name)

    def remove_job(self) -> None:
        del self.fake.jobs[JOB]

    def make_unready(self, revision: RevisionId) -> None:
        self.fake._revision(SERVICE, revision.name).running_state = "Failed"


@pytest.fixture(params=[FakeHarness, AzureHarness], ids=["fake", "azure"])
def harness(request):
    return request.param()


def _by_id(revisions) -> dict:
    return {revision.id: revision for revision in revisions}


async def _create(harness, suffix: str = "rel-1") -> RevisionId:
    return await harness.backend.create_revision(
        harness.new_image, harness.profile, harness.refs, revision_suffix=suffix
    )


async def _run(harness, recorder=None, *, release: str = RELEASE, timeout=TIMEOUT):
    recorder = recorder or Recorder(harness.starts)
    execution = await harness.backend.run_job(
        harness.new_image,
        JOB,
        ["python", "-m", "frinz.migrate"],
        {"MIGRATE_MODE": "upgrade"},
        harness.refs,
        timeout,
        profile=harness.profile,
        release_id=release,
        intents=recorder,
    )
    return execution, recorder


# ---------------------------------------------------------------------------
# Declarations (X1)
# ---------------------------------------------------------------------------


def test_the_backend_declares_every_release_operation(harness):
    assert RELEASE_OPERATIONS <= declared_capabilities(harness.backend)
    require_capabilities(harness.backend, RELEASE_OPERATIONS, needed_by="stop_the_world")


def test_cloud_run_refuses_every_release_operation_by_name():
    with pytest.raises(MissingCapabilityError) as refused:
        require_capabilities(CloudRunProvider, RELEASE_OPERATIONS, needed_by="stop_the_world")
    assert set(refused.value.missing) == RELEASE_OPERATIONS
    for operation in RELEASE_OPERATIONS:
        assert operation.value in str(refused.value)


# ---------------------------------------------------------------------------
# Revisions (item 4)
# ---------------------------------------------------------------------------


async def test_the_live_revision_is_listed_with_its_digest_and_all_traffic(harness):
    (live,) = await harness.backend.list_revisions(harness.profile)
    assert live.id == harness.live
    assert (live.image, live.traffic, live.active, live.holding) == (
        harness.live_image, 100, True, False
    )


async def test_a_new_revision_starts_at_zero_traffic_under_its_exact_id(harness):
    created = await _create(harness)

    assert type(created) is RevisionId
    assert created.service == SERVICE and created.name.endswith("-rel-1")
    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert (revisions[created].traffic, revisions[created].image) == (0, harness.new_image)
    assert revisions[harness.live].traffic == 100


async def test_a_revision_suffix_is_never_reused(harness):
    await _create(harness)
    with pytest.raises(DeployManagerError):
        await _create(harness)
    assert len(await harness.backend.list_revisions(harness.profile)) == 2


#: A secret file a profile declares, and the secret it names.
SECRET_FILE = "/var/run/app-governance/root.did.json"


def _pinned_like_the_profile(harness, name: str) -> VersionedSecretRef:
    """A pinned ref to ``name`` in the harness backend's own store."""
    [ref] = harness.refs.values()
    return VersionedSecretRef(ref.store, name, ref.version)


async def test_a_revision_mounts_the_secret_files_it_is_given_pinned(harness):
    harness.profile = replace(harness.profile, secret_files={SECRET_FILE: "app-root"})

    created = await harness.backend.create_revision(
        harness.new_image, harness.profile, harness.refs, revision_suffix="rel-1",
        secret_file_refs={SECRET_FILE: _pinned_like_the_profile(harness, "app-root")},
    )

    found = _by_id(await harness.backend.list_revisions(harness.profile))[created]
    assert (found.image, found.traffic) == (harness.new_image, 0)


async def test_a_declared_secret_file_not_given_pinned_creates_nothing(harness):
    harness.profile = replace(harness.profile, secret_files={SECRET_FILE: "app-root"})
    before = await harness.backend.list_revisions(harness.profile)

    with pytest.raises(DeployManagerError, match=f"declared secret_files {SECRET_FILE}"):
        await _create(harness)

    assert await harness.backend.list_revisions(harness.profile) == before


async def test_a_secret_file_named_by_a_string_is_refused(harness):
    harness.profile = replace(harness.profile, secret_files={SECRET_FILE: "app-root"})
    with pytest.raises(TypeError, match="must be a VersionedSecretRef"):
        await harness.backend.create_revision(
            harness.new_image, harness.profile, harness.refs, revision_suffix="rel-1",
            secret_file_refs={SECRET_FILE: "app-root"},
        )


@pytest.mark.parametrize("failure", ["fail_revision_listing", "fail_revision_listing_midway"])
async def test_a_failed_revision_listing_raises_and_never_reads_empty(harness, failure):
    getattr(harness, failure)()
    with pytest.raises(DeployManagerError):
        await harness.backend.list_revisions(harness.profile)


async def test_the_revision_url_is_the_revisions_own(harness):
    created = await _create(harness)
    url = await harness.backend.revision_url(created)
    assert url.startswith("https://") and created.name in url


async def test_promote_routes_all_traffic_to_the_exact_revision(harness):
    created = await _create(harness)
    await harness.backend.promote(created)
    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert revisions[created].traffic == 100
    assert revisions[harness.live].traffic == 0


async def test_a_revision_that_is_not_ready_is_not_promoted(harness):
    created = await _create(harness)
    harness.make_unready(created)
    with pytest.raises(DeployManagerError):
        await harness.backend.promote(created)
    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert revisions[harness.live].traffic == 100


async def test_a_revision_carrying_traffic_is_not_deactivated(harness):
    with pytest.raises(DeployManagerError):
        await harness.backend.deactivate(harness.live)
    assert _by_id(await harness.backend.list_revisions(harness.profile))[harness.live].active


async def test_a_revision_without_traffic_is_deactivated(harness):
    created = await _create(harness)
    await harness.backend.deactivate(created)
    assert not _by_id(await harness.backend.list_revisions(harness.profile))[created].active


# ---------------------------------------------------------------------------
# Quiesce: defined by outcome, and reversible
# ---------------------------------------------------------------------------


def _drained(revisions, holding: RevisionId) -> bool:
    return all(
        not r.active and r.replicas == 0 and r.traffic == 0
        for r in revisions
        if r.id != holding
    )


async def test_quiesce_returns_only_once_no_application_revision_runs(harness):
    record = await harness.backend.quiesce(harness.profile, **WAIT)

    revisions = await harness.backend.list_revisions(harness.profile)
    assert _drained(revisions, record.holding)
    holding = _by_id(revisions)[record.holding]
    assert (holding.holding, holding.traffic) == (True, 100)
    assert harness.live in record.quiesced
    assert record.prior_traffic == ((harness.live, 100),)


async def test_quiesce_is_reversed_by_a_rollback_to_the_prior_revision(harness):
    record = await harness.backend.quiesce(harness.profile, **WAIT)
    (prior, _), = record.prior_traffic

    await harness.backend.rollback(prior, harness.live_image, **ACTIVATE)

    live = _by_id(await harness.backend.list_revisions(harness.profile))[harness.live]
    assert (live.active, live.traffic) == (True, 100)


async def test_quiesce_again_has_no_application_split_to_restore(harness):
    """A holding revision is never in the prior split, so a rerun records none."""
    await harness.backend.quiesce(harness.profile, **WAIT)
    again = await harness.backend.quiesce(harness.profile, **WAIT)
    assert (again.prior_traffic, again.quiesced) == ((), ())


async def test_a_rollback_to_a_revision_running_other_bytes_is_refused(harness):
    await harness.backend.quiesce(harness.profile, **WAIT)
    with pytest.raises(DeployManagerError):
        await harness.backend.rollback(harness.live, harness.new_image, **ACTIVATE)
    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert revisions[harness.live].traffic == 0


async def test_the_stop_the_world_sequence_end_to_end(harness):
    """quiesce, drained, new revision at 0%, gate URL, promote (L5's order)."""
    record = await harness.backend.quiesce(harness.profile, **WAIT)
    created = await _create(harness)
    assert _by_id(await harness.backend.list_revisions(harness.profile))[created].traffic == 0
    assert created.name in await harness.backend.revision_url(created)

    await harness.backend.promote(created)

    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert revisions[created].traffic == 100
    assert revisions[record.holding].traffic == 0
    assert not revisions[harness.live].active


async def test_a_failure_after_the_migrate_deactivates_the_new_revision(harness):
    """Regime (b): the new revision goes, the old one stays quiesced."""
    record = await harness.backend.quiesce(harness.profile, **WAIT)
    created = await _create(harness)

    await harness.backend.deactivate(created)

    revisions = _by_id(await harness.backend.list_revisions(harness.profile))
    assert not revisions[created].active and not revisions[harness.live].active
    assert revisions[record.holding].traffic == 100


# ---------------------------------------------------------------------------
# Jobs (item 3, C4)
# ---------------------------------------------------------------------------


async def test_the_intent_is_recorded_before_the_one_submit(harness):
    execution, recorder = await _run(harness)

    assert recorder.intents == [SubmitIntent(RELEASE, JOB)]
    assert recorder.starts_when_recorded == [0]
    assert harness.starts() == 1
    assert type(execution) is JobExecutionId and execution.job == JOB
    assert await harness.backend.find_job_executions(JOB, RELEASE) == (execution,)


async def test_a_missing_job_is_refused_before_any_intent_or_submit(harness):
    harness.remove_job()
    recorder = Recorder(harness.starts)
    with pytest.raises(JobSubmitError) as refused:
        await _run(harness, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert recorder.starts_when_recorded == [] and harness.starts() == 0


async def test_a_job_that_may_outlive_the_release_timeout_is_refused(harness):
    with pytest.raises(JobSubmitError) as refused:
        await _run(harness, timeout=timedelta(minutes=5))
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert harness.starts() == 0


async def _check(harness, *, timeout=TIMEOUT, release: str = RELEASE) -> None:
    await harness.backend.check_job(
        harness.new_image,
        JOB,
        ["python", "-m", "frinz.migrate"],
        {"MIGRATE_MODE": "upgrade"},
        harness.refs,
        timeout,
        profile=harness.profile,
        release_id=release,
    )


async def test_check_job_accepts_what_run_job_would_and_submits_nothing(harness):
    await _check(harness)
    assert harness.starts() == 0
    assert await harness.backend.find_job_executions(JOB, RELEASE) == ()


async def test_check_job_refuses_a_missing_job_with_nothing_submitted(harness):
    harness.remove_job()
    with pytest.raises(DeployManagerError) as refused:
        await _check(harness)
    assert not isinstance(refused.value, JobSubmitError)
    assert JOB in str(refused.value)
    assert harness.starts() == 0


async def test_check_job_refuses_a_job_that_may_outlive_the_release_timeout(harness):
    with pytest.raises(DeployManagerError):
        await _check(harness, timeout=timedelta(minutes=5))
    assert harness.starts() == 0


async def test_check_job_refuses_an_inexact_release_id(harness):
    with pytest.raises(DeployManagerError):
        await _check(harness, release="Not A Release")
    assert harness.starts() == 0


async def test_an_intent_that_cannot_be_recorded_submits_nothing(harness):
    recorder = Recorder(harness.starts, fail=True)
    with pytest.raises(RecorderDown):
        await _run(harness, recorder)
    assert harness.starts() == 0


async def test_an_unconfirmed_submit_is_never_resubmitted_and_is_found_by_release(harness):
    harness.lose_submit_answer()
    recorder = Recorder(harness.starts)
    with pytest.raises(JobSubmitError) as unknown:
        await _run(harness, recorder)

    assert unknown.value.phase is JobSubmissionPhase.AT_OR_AFTER_SUBMIT
    assert unknown.value.intent == SubmitIntent(RELEASE, JOB)
    assert harness.starts() == 1
    (found,) = await harness.backend.find_job_executions(JOB, RELEASE)
    assert found.job == JOB
    assert harness.starts() == 1


async def test_executions_are_found_by_their_own_release_only(harness):
    first, _ = await _run(harness, release="rel-a")
    second, _ = await _run(harness, release="rel-b")
    assert await harness.backend.find_job_executions(JOB, "rel-a") == (first,)
    assert await harness.backend.find_job_executions(JOB, "rel-b") == (second,)
    assert await harness.backend.find_job_executions(JOB, "rel-c") == ()


async def test_a_failed_execution_listing_raises(harness):
    await _run(harness)
    harness.fail_execution_listing()
    with pytest.raises(DeployManagerError):
        await harness.backend.find_job_executions(JOB, RELEASE)


@pytest.mark.parametrize(
    ("status", "outcome", "terminal"),
    [
        ("running", JobOutcome.RUNNING, False),
        ("succeeded", JobOutcome.SUCCEEDED, True),
        ("failed", JobOutcome.FAILED, True),
        ("cancelled", JobOutcome.CANCELLED, True),
        ("ambiguous", JobOutcome.UNKNOWN, False),
    ],
)
async def test_job_outcome_reads_the_execution_by_its_exact_id(harness, status, outcome, terminal):
    execution, _ = await _run(harness)
    harness.set_status(execution, status)
    found = await harness.backend.job_outcome(execution)
    assert found is outcome
    assert found.is_terminal is terminal
    assert found.succeeded is (outcome is JobOutcome.SUCCEEDED)


async def test_an_execution_that_is_not_found_is_unknown_and_not_success(harness):
    execution, _ = await _run(harness)
    harness.forget(execution)
    found = await harness.backend.job_outcome(execution)
    assert found is JobOutcome.UNKNOWN and not found.succeeded


async def test_a_failed_outcome_read_raises(harness):
    execution, _ = await _run(harness)
    harness.fail_outcome_read()
    with pytest.raises(DeployManagerError):
        await harness.backend.job_outcome(execution)
