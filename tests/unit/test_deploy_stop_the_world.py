"""The ``stop_the_world`` release strategy (#4412 L5, rv-4412-1 item 6, C4).

Every test drives one whole release through ``StopTheWorldRelease.run``
against the in-memory revision backend, a real ``DeployLock`` and real
release records over an in-memory ``ObjectStore``, and a stand-in health
probe. Faults are injected at each phase boundary, and each test asserts
what the ruling makes the release leave behind: the lock's state, the
release record, where traffic goes, and whether the migration job was
submitted (and how many times).
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pytest

from kestrel_sovereign.features.deploy.contract import (
    ContractOperation,
    ImageDigestRef,
    JobOutcome,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.lock import (
    DeployLock,
    DeployLockNotHeldError,
    DeployLockTarget,
    LockRecord,
    LockState,
    LockTiming,
    read_deploy_lock,
)
from kestrel_sovereign.features.deploy.models import (
    DeployManagerError,
    DeploymentProfile,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.release_config import ReleaseSettings
from kestrel_sovereign.features.deploy.secrets import secret_ref_text
from kestrel_sovereign.features.deploy.release_ledger import (
    LAST_RELEASE_SUFFIX,
    RELEASE_RECORDS_SUFFIX,
    ReleaseKind,
    ReleaseLedger,
    ReleaseOutcome,
    ReleasePhase,
    ReleaseRecord,
)
from kestrel_sovereign.features.deploy.stop_the_world import (
    STOP_THE_WORLD_OPERATIONS,
    ReleaseResult,
    StopTheWorldRelease,
    new_release_id,
    required_operations,
)
from tests.shared.fake_object_store import (
    KEY,
    ContentVersionStore,
    FakeTransportError,
    UniqueVersionStore,
)
from tests.shared.fake_release_backend import FakeRevisionBackend

PROFILE = "frinz-test"
SERVICE = "frinz-api"
JOB = "frinz-migrate"
REGISTRY = "gcr.io/test-project"
LIVE = ImageDigestRef(f"{REGISTRY}/app", "sha256:" + "1" * 64)
NEW = ImageDigestRef(f"{REGISTRY}/app", "sha256:" + "2" * 64)
REFS = {"DATABASE_URL": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "db-url", "3")}
CERT_PATH = "/run/secrets/frinz/cert.pem"
FILE_REFS = {CERT_PATH: VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "frinz-cert", "2")}
DATABASE = (
    "/subscriptions/sub-1/resourceGroups/data-rg/providers/"
    "Microsoft.DBforPostgreSQL/flexibleServers/frinz"
)
MIGRATE = ["python", "-m", "frinz.container_entrypoint", "--migrate"]
FRESH = MIGRATE + ["--fresh-install"]
RELEASE_ID = "rel-20261218-120000-abcdef"
LIVE_NAME = f"{SERVICE}-live"
HOLD_NAME = f"{SERVICE}-hold"
NEW_NAME = f"{SERVICE}-{RELEASE_ID}"
RECORD_KEY = f"{KEY}{RELEASE_RECORDS_SUFFIX}{RELEASE_ID}"
MUTATING = ("quiesce", "run_job", "create_revision", "promote", "deactivate", "rollback")

#: Lock numbers small enough for a test, keeping L4's inequalities.
TIMING = LockTiming(
    ttl=timedelta(seconds=10),
    skew_margin=timedelta(seconds=1),
    max_clock_skew=timedelta(milliseconds=500),
    max_mutating_call=timedelta(milliseconds=500),
    renewal_interval=timedelta(milliseconds=20),
    store_call_timeout=timedelta(milliseconds=500),
)

RELEASE_TABLE: dict[str, Any] = {
    "database": DATABASE,
    "migrate_job": JOB,
    "migrate_command": MIGRATE,
    "migrate_env": {"FRINZ_ENV": "test"},
    "migrate_timeout_seconds": 0.5,
    "health_path": "/health",
    "health_json": {"status": "ok"},
    "health_attempts": 2,
    "health_timeout_seconds": 0.2,
    "drain_timeout_seconds": 0.2,
    "poll_interval_seconds": 0.01,
}


def _answer(status: Optional[int], *, healthy: Optional[bool] = None, **extra: Any) -> dict:
    if healthy is None:
        healthy = status is not None and 200 <= status < 400
    return {"healthy": healthy, "status_code": status, "response_time": 0.01, **extra}


class FakeProbe:
    """The health probe: the holding revision answers 503, any other revision 200.

    ``answers`` scripts the next answers, whatever the URL.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Optional[dict]]] = []
        self.answers: list[dict] = []

    async def __call__(self, service_url: str, *, path: str, timeout: float, expect_json=None):
        self.calls.append((service_url, path, None if expect_json is None else dict(expect_json)))
        if self.answers:
            return self.answers.pop(0)
        if "-hold" in service_url:
            return _answer(503)
        return _answer(200)


class Harness:
    """One profile's app, lock store and release, wired as production wires them."""

    def __init__(
        self,
        *,
        first_install: bool = False,
        table: Optional[dict[str, Any]] = None,
        store: Any = None,
        timing: LockTiming = TIMING,
        secret_files: bool = False,
    ) -> None:
        self.backend = FakeRevisionBackend(SERVICE)
        self.backend.add_job(JOB, timedelta(milliseconds=400))
        self.backend.new_execution_status = JobOutcome.SUCCEEDED
        if first_install:
            self.backend.seed_holding_only()
        else:
            self.backend.seed_live("live", LIVE)
        self.store = store if store is not None else UniqueVersionStore()
        self.target = DeployLockTarget(self.store, KEY, f"fake://{KEY}", (FakeTransportError,))
        self.timing = timing
        self.probe = FakeProbe()
        self.table = dict(RELEASE_TABLE, **(table or {}))
        self.table = {key: value for key, value in self.table.items() if value is not None}
        self.profile = DeploymentProfile(
            provider=DeployProviderType.AZURE_CONTAINER_APPS,
            service_name=SERVICE,
            region="westus3",
            secrets={"DATABASE_URL": "db-url"},
            secret_files={CERT_PATH: "frinz-cert"} if secret_files else {},
            strategy="stop_the_world",
            release=self.table,
        )
        self.file_refs = dict(FILE_REFS) if secret_files else {}
        self.lock: Optional[DeployLock] = None

    def release(self, *, release_id: str = RELEASE_ID, backend: Any = None) -> StopTheWorldRelease:
        self.lock = DeployLock(self.target, holder="operator@host", timing=self.timing)
        return StopTheWorldRelease(
            backend=backend or self.backend,
            profile_name=PROFILE,
            profile=self.profile,
            settings=ReleaseSettings.from_profile(PROFILE, self.profile),
            image=NEW,
            secret_refs=REFS,
            secret_file_refs=self.file_refs,
            lock=self.lock,
            ledger=self.ledger(),
            release_id=release_id,
            probe=self.probe,
        )

    async def run(self, **kwargs: Any) -> ReleaseResult:
        return await self.release(**kwargs).run()

    def ledger(self) -> ReleaseLedger:
        return ReleaseLedger(self.target, timing=self.timing)

    async def lock_record(self) -> Optional[LockRecord]:
        return await read_deploy_lock(self.target, timing=self.timing)

    async def record(self, release_id: str = RELEASE_ID) -> Optional[ReleaseRecord]:
        entry = await self.ledger().read(release_id)
        return None if entry is None else entry.record

    def traffic(self) -> dict[str, int]:
        return {name: r.traffic for name, r in self.backend.revisions.items() if r.traffic}

    def submits(self) -> int:
        return len(self.backend.starts)

    def mutating_calls(self) -> list[str]:
        return [call for call in self.backend.calls if call in MUTATING]

    async def steal_lock(self) -> None:
        """Another holder takes the lease; wait until this release's lock notices."""
        record = self.store.record()
        self.store.put_raw(
            replace(record, holder="thief@elsewhere", nonce="f" * len(record.nonce)).to_bytes()
        )
        for _ in range(200):
            try:
                self.lock.assert_held()
            except DeployLockNotHeldError:
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the release's lock never noticed it was taken")


async def _assert_failed_hold(h: Harness, result: ReleaseResult, phase: ReleasePhase) -> ReleaseRecord:
    assert not result.succeeded
    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert result.failure.phase is phase
    assert result.lock_state == "failed_hold" and result.lock_error is None
    lock = await h.lock_record()
    assert lock.state is LockState.FAILED_HOLD and lock.token == result.lock_token
    assert RELEASE_ID in lock.reason and phase.value in lock.reason
    record = await h.record()
    assert record.outcome is ReleaseOutcome.FAILED_HOLD and record.phase is phase
    return record


async def _assert_released(h: Harness) -> None:
    lock = await h.lock_record()
    assert lock.state is LockState.RELEASED


# ---------------------------------------------------------------------------
# What the strategy requires (X1)
# ---------------------------------------------------------------------------


def test_the_strategy_requires_every_operation_it_calls():
    assert STOP_THE_WORLD_OPERATIONS == {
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
    profile = Harness().profile
    assert required_operations(profile) == STOP_THE_WORLD_OPERATIONS | {
        ContractOperation.PUSH_IMAGE,
        ContractOperation.RESOLVE_SECRET,
    }
    assert ContractOperation.RESOLVE_SECRET not in required_operations(replace(profile, secrets={}))


def test_a_release_id_is_a_revision_suffix_and_never_repeats():
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    first, second = new_release_id(now), new_release_id(now)
    assert first != second
    assert first.startswith("rel-20261218-120000-")
    Harness().release(release_id=first)  # accepted as a revision suffix


async def test_cloud_run_is_refused_by_name_before_the_lock():
    from kestrel_sovereign.features.deploy.providers import CloudRunProvider

    h = Harness()
    # Built without __init__: the refusal must come from the declaration
    # alone, before any credential, client or store is touched.
    result = await h.run(backend=CloudRunProvider.__new__(CloudRunProvider))

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.phase is ReleasePhase.CAPABILITY_CHECK
    assert result.failure.phase is ReleasePhase.CAPABILITY_CHECK
    for operation in ("quiesce", "run_job", "create_revision", "promote", "check_job"):
        assert operation in result.failure.message
    assert h.store.calls == []
    assert not result.succeeded


async def test_a_backend_missing_one_operation_is_refused_before_the_lock():
    class NoCheckJob(FakeRevisionBackend):
        contract_operations = FakeRevisionBackend.contract_operations - {ContractOperation.CHECK_JOB}

    h = Harness()
    backend = NoCheckJob(SERVICE)
    backend.seed_live("live", LIVE)
    result = await h.run(backend=backend)

    assert result.phase is ReleasePhase.CAPABILITY_CHECK
    assert "check_job" in result.failure.message
    assert h.store.calls == [] and backend.calls == []


async def test_a_release_runs_once():
    h = Harness()
    release = h.release()
    await release.run()
    with pytest.raises(DeployManagerError):
        await release.run()


# ---------------------------------------------------------------------------
# A release that succeeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("store", [UniqueVersionStore, ContentVersionStore], ids=["unique", "content"])
async def test_an_upgrade_runs_every_step_in_order_and_promotes(store):
    h = Harness(store=store())
    result = await h.run()

    assert result.succeeded, result.to_dict()
    assert result.outcome is ReleaseOutcome.SUCCEEDED and result.phase is ReleasePhase.DONE
    assert result.kind is ReleaseKind.UPGRADE
    assert result.revision == NEW_NAME and result.image == str(NEW)
    assert h.traffic() == {NEW_NAME: 100}
    assert not h.backend.revisions[LIVE_NAME].active
    assert h.submits() == 1
    assert h.backend.calls == [
        "list_revisions",  # snapshot
        "check_job",
        "job_log_locator",
        "quiesce",
        "list_revisions",  # drained
        "run_job",
        "job_outcome",
        "create_revision",
        "revision_url",
        "promote",
        "list_revisions",  # confirmed
    ]
    await _assert_released(h)

    record = await h.record()
    assert record.outcome is ReleaseOutcome.SUCCEEDED and record.phase is ReleasePhase.DONE
    assert record.kind is ReleaseKind.UPGRADE
    assert record.restore_target == LIVE_NAME
    assert record.restore_point["database"] == DATABASE
    recorded_at = datetime.fromisoformat(record.restore_point["recorded_at"])
    quiesced_at = datetime.fromisoformat(record.mutations[0]["at"])
    assert record.mutations[0]["operation"] == "quiesce"
    assert recorded_at <= quiesced_at <= record.drained_at <= record.submit_intent_at
    assert record.execution == f"{JOB}-1" and record.job_outcome == "succeeded"
    assert record.migrate_command == tuple(MIGRATE)
    assert record.migrate_command_field == "migrate_command"
    assert record.revision == NEW_NAME and record.revision_suffix == RELEASE_ID
    assert record.holding_revision == HOLD_NAME
    assert record.image == str(NEW)
    assert record.secret_refs == {"DATABASE_URL": secret_ref_text(REFS["DATABASE_URL"])}
    assert {m["token"] for m in record.mutations} == {result.lock_token}
    assert [m["operation"] for m in record.mutations] == ["quiesce", "run_job", "create_revision", "promote"]
    assert result.record == f"fake://{RECORD_KEY}"
    last, entry = await h.ledger().latest()
    assert last.release_id == RELEASE_ID and entry.record == record


async def test_the_job_and_the_revision_get_the_release_digest_and_pinned_secrets():
    h = Harness()
    await h.run()

    check, run = h.backend.job_runs
    assert check["call"] == "check_job" and run["call"] == "run_job"
    for call in (check, run):
        assert call["job"] == JOB and call["command"] == MIGRATE
        assert call["env"] == {"FRINZ_ENV": "test"}
        assert call["secret_refs"] == REFS
        assert call["timeout"] == timedelta(seconds=0.5)
        assert call["release_id"] == RELEASE_ID
    assert h.backend.created_with == [{"secret_refs": REFS, "secret_file_refs": {}, "env_vars": None}]
    assert h.backend.revisions[NEW_NAME].image == NEW


async def test_secret_files_reach_the_revision_and_the_record_but_never_the_job():
    h = Harness(secret_files=True)
    result = await h.run()

    assert result.succeeded, result.to_dict()
    (created,) = h.backend.created_with
    assert created["secret_refs"] == REFS and created["secret_file_refs"] == FILE_REFS
    for call in h.backend.job_runs:
        assert call["secret_refs"] == REFS
    record = await h.record()
    assert record.secret_file_refs == {CERT_PATH: secret_ref_text(FILE_REFS[CERT_PATH])}
    assert record.secret_refs == {"DATABASE_URL": secret_ref_text(REFS["DATABASE_URL"])}


async def test_a_profile_with_secret_files_needs_the_secret_store_declared():
    profile = Harness(secret_files=True).profile
    assert ContractOperation.RESOLVE_SECRET in required_operations(replace(profile, secrets={}))


async def test_the_gate_probes_only_the_new_revision_for_exactly_the_required_body():
    h = Harness()
    await h.run()

    assert h.probe.calls == [(f"https://{NEW_NAME}.fake.example", "/health", {"status": "ok"})]


async def test_job_outcome_is_read_until_terminal_and_a_failed_read_is_read_again():
    h = Harness()
    h.backend.new_execution_status = JobOutcome.RUNNING
    h.backend.script_outcomes(JobOutcome.RUNNING, JobOutcome.UNKNOWN, JobOutcome.SUCCEEDED)
    h.backend.fail("job_outcome", ConnectionError("503"), after=1)
    result = await h.run()

    assert result.succeeded, result.to_dict()
    assert h.backend.calls.count("job_outcome") == 4
    assert h.submits() == 1


async def test_the_submit_intent_is_recorded_before_the_one_submit(monkeypatch):
    h = Harness()
    seen: list[tuple[bool, int]] = []
    update = ReleaseLedger.update

    async def spy(self, entry, record):
        seen.append((record.submit_intent_at is not None, h.submits()))
        return await update(self, entry, record)

    monkeypatch.setattr(ReleaseLedger, "update", spy)
    await h.run()

    first_with_intent = next(index for index, (intent, _) in enumerate(seen) if intent)
    assert seen[first_with_intent] == (True, 0)
    assert h.submits() == 1


async def test_assert_held_comes_before_every_mutating_call(monkeypatch):
    h = Harness()
    release = h.release()
    log = h.backend.calls
    assert_held = DeployLock.assert_held

    def spy(self):
        log.append("assert_held")
        return assert_held(self)

    monkeypatch.setattr(DeployLock, "assert_held", spy)
    result = await release.run()
    assert result.succeeded

    _assert_held_before_each_mutation(log)


def _assert_held_before_each_mutation(log: list[str]) -> None:
    checked = False
    mutations = 0
    for call in log:
        if call == "assert_held":
            checked = True
        elif call in MUTATING:
            assert checked, f"{call} was called without assert_held since the last mutation: {log}"
            checked = False
            mutations += 1
    assert mutations


async def test_a_first_install_skips_quiesce_and_runs_the_first_install_command():
    h = Harness(first_install=True, table={"first_install_migrate_command": FRESH})
    result = await h.run()

    assert result.succeeded, result.to_dict()
    assert result.kind is ReleaseKind.FIRST_INSTALL
    assert result.migrate_command_field == "first_install_migrate_command"
    assert "quiesce" not in h.backend.calls
    assert [run["command"] for run in h.backend.job_runs] == [FRESH, FRESH]
    assert h.traffic() == {NEW_NAME: 100}
    record = await h.record()
    assert record.kind is ReleaseKind.FIRST_INSTALL and record.restore_target is None
    assert record.migrate_command == tuple(FRESH)
    assert record.migrate_command_field == "first_install_migrate_command"
    assert record.holding_revision == HOLD_NAME and record.drained_at is not None
    assert any("first install" in note for note in record.notes)


async def test_a_first_install_without_its_own_command_runs_migrate_command():
    h = Harness(first_install=True)
    result = await h.run()

    assert result.succeeded and result.migrate_command_field == "migrate_command"
    assert [run["command"] for run in h.backend.job_runs] == [MIGRATE, MIGRATE]


async def test_an_upgrade_never_runs_the_first_install_command():
    h = Harness(table={"first_install_migrate_command": FRESH})
    result = await h.run()

    assert result.succeeded and result.migrate_command_field == "migrate_command"
    assert [run["command"] for run in h.backend.job_runs] == [MIGRATE, MIGRATE]


async def test_a_first_install_still_confirms_the_holding_revision_alone_serves():
    h = Harness(first_install=True)
    h.backend.revisions[HOLD_NAME].ready = False
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.failure.phase is ReleasePhase.DRAIN
    assert h.mutating_calls() == []
    assert h.submits() == 0
    await _assert_released(h)


async def test_a_first_install_may_declare_no_restore_point():
    h = Harness(first_install=True, table={"database": "none:first_install"})
    result = await h.run()

    assert result.succeeded
    assert result.restore_point["database"] == "none:first_install"


async def test_an_upgrade_refuses_none_first_install_before_changing_anything():
    h = Harness(table={"database": "none:first_install"})
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.SNAPSHOT
    assert "none:first_install" in result.failure.message
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    await _assert_released(h)
    assert (await h.record()).outcome is ReleaseOutcome.REFUSED


async def test_an_app_already_held_is_an_upgrade_with_nothing_to_roll_back():
    h = Harness()
    live = h.backend.revisions[LIVE_NAME]
    h.backend.seed_holding_only()
    live.traffic, live.active, live.replicas = 0, False, 0
    result = await h.run()

    assert result.succeeded, result.to_dict()
    assert result.kind is ReleaseKind.UPGRADE
    assert result.migrate_command_field == "migrate_command"
    assert (await h.record()).restore_target is None
    assert h.traffic() == {NEW_NAME: 100}


# ---------------------------------------------------------------------------
# Classification refusals: nothing changes
# ---------------------------------------------------------------------------


def _no_revisions(h: Harness) -> None:
    h.backend.revisions.clear()


def _split_application(h: Harness) -> None:
    h.backend.seed_live("other", LIVE)
    h.backend.revisions[LIVE_NAME].traffic = 50
    h.backend.revisions[f"{SERVICE}-other"].traffic = 50


def _split_holding_and_application(h: Harness) -> None:
    h.backend.seed_holding_only()
    h.backend.revisions[HOLD_NAME].traffic = 40
    h.backend.revisions[LIVE_NAME].traffic = 60


def _no_traffic(h: Harness) -> None:
    h.backend.revisions[LIVE_NAME].traffic = 0


def _unpinned(h: Harness) -> None:
    h.backend.revisions[LIVE_NAME].image = None


@pytest.mark.parametrize(
    "setup, words",
    [
        (_no_revisions, "infrastructure fault"),
        (_split_application, "split across 2 application revisions"),
        (_split_holding_and_application, "split between holding revisions"),
        (_no_traffic, "totals 0%"),
        (_unpinned, "no digest-pinned image"),
    ],
    ids=["no-revision", "app-split", "holding-split", "no-traffic", "unpinned"],
)
async def test_an_app_that_cannot_be_classified_is_refused_by_name(setup, words):
    h = Harness()
    setup(h)
    before = {name: (r.traffic, r.active) for name, r in h.backend.revisions.items()}
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.failure.phase is ReleasePhase.SNAPSHOT
    assert words in result.failure.message
    assert h.mutating_calls() == [] and h.submits() == 0
    assert {name: (r.traffic, r.active) for name, r in h.backend.revisions.items()} == before
    await _assert_released(h)


# ---------------------------------------------------------------------------
# Faults before the migration submit: roll back (or keep holding), release
# ---------------------------------------------------------------------------


async def test_a_failed_snapshot_is_refused_with_nothing_changed():
    h = Harness()
    h.backend.fail("list_revisions", ConnectionError("503"))
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.SNAPSHOT
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    await _assert_released(h)


async def test_a_job_that_would_refuse_is_refused_while_the_app_still_serves():
    h = Harness()
    del h.backend.jobs[JOB]
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.JOB_CHECK
    assert JOB in result.failure.message
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    await _assert_released(h)
    record = await h.record()
    assert record.outcome is ReleaseOutcome.REFUSED and record.restore_point is None


@pytest.mark.parametrize(
    "fault, phase",
    [
        (("quiesce", None), ReleasePhase.QUIESCE),
        (("quiesce:partial", None), ReleasePhase.QUIESCE),
        (("list_revisions", 1), ReleasePhase.DRAIN),
        (("plan_job", None), ReleasePhase.MIGRATE_SUBMIT),
    ],
    ids=["quiesce", "quiesce-partial", "drain-read", "run-job-refused"],
)
async def test_an_upgrade_failing_before_the_submit_rolls_back_and_releases(fault, phase):
    h = Harness()
    operation, after = fault
    h.backend.fail(operation, ConnectionError("503"), after=after or 0)
    result = await h.run()

    assert result.outcome is ReleaseOutcome.ABORTED, result.to_dict()
    assert result.failure.phase is phase
    assert not result.submitted and h.submits() == 0
    assert h.backend.calls[-1] == "rollback"
    assert h.traffic() == {LIVE_NAME: 100} and h.backend.revisions[LIVE_NAME].active
    await _assert_released(h)
    record = await h.record()
    assert record.outcome is ReleaseOutcome.ABORTED and record.submit_intent_at is None
    assert "rollback" in [m["operation"] for m in record.mutations]


async def test_rollback_restores_the_snapshot_revision_by_its_recorded_digest(monkeypatch):
    h = Harness()
    h.backend.fail("plan_job", ConnectionError("503"))
    seen = []
    rollback = FakeRevisionBackend.rollback

    async def spy(self, revision, image, **kwargs):
        seen.append((revision.name, image))
        return await rollback(self, revision, image, **kwargs)

    monkeypatch.setattr(FakeRevisionBackend, "rollback", spy)
    await h.run()
    assert seen == [(LIVE_NAME, LIVE)]


async def test_the_drain_is_confirmed_by_listing_and_never_assumed():
    class LeavesReplicas(FakeRevisionBackend):
        async def quiesce(self, profile, **kwargs):
            record = await super().quiesce(profile, **kwargs)
            self.revisions[LIVE_NAME].replicas = 1
            return record

    h = Harness()
    backend = LeavesReplicas(SERVICE)
    backend.seed_live("live", LIVE)
    backend.add_job(JOB, timedelta(milliseconds=400))
    h.backend = backend
    result = await h.run()

    assert result.outcome is ReleaseOutcome.ABORTED and result.failure.phase is ReleasePhase.DRAIN
    assert "did not read back drained" in result.failure.message
    assert backend.starts == [] and backend.calls[-1] == "rollback"
    await _assert_released(h)


async def test_a_held_app_failing_before_the_submit_keeps_holding_and_releases():
    h = Harness()
    live = h.backend.revisions[LIVE_NAME]
    h.backend.seed_holding_only()
    live.traffic, live.active, live.replicas = 0, False, 0
    h.backend.fail("plan_job", ConnectionError("503"))
    result = await h.run()

    assert result.outcome is ReleaseOutcome.ABORTED and h.submits() == 0
    assert "rollback" not in h.backend.calls
    assert h.traffic() == {HOLD_NAME: 100}
    await _assert_released(h)


async def test_a_first_install_failing_before_the_submit_keeps_holding_and_releases():
    h = Harness(first_install=True)
    h.backend.fail("plan_job", ConnectionError("503"))
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and not result.submitted
    assert result.failure.phase is ReleasePhase.MIGRATE_SUBMIT
    assert h.mutating_calls() == ["run_job"] and h.submits() == 0
    assert h.traffic() == {HOLD_NAME: 100}
    await _assert_released(h)


async def test_a_failed_rollback_leaves_failed_hold():
    h = Harness()
    h.backend.fail("plan_job", ConnectionError("503"))
    h.backend.fail("rollback", ConnectionError("503"))
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_SUBMIT)
    assert any("restoring" in note for note in record.notes)
    assert h.submits() == 0


async def test_a_mutation_that_outlasts_its_bound_before_the_submit_leaves_failed_hold():
    h = Harness()
    h.backend.hang("quiesce")
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.QUIESCE)
    assert "rollback" not in h.backend.calls and h.submits() == 0
    assert "outcome is unknown" in result.failure.message


async def test_a_read_that_outlasts_its_bound_is_a_plain_refusal():
    h = Harness()
    h.backend.hang("list_revisions")
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.SNAPSHOT
    await _assert_released(h)


# ---------------------------------------------------------------------------
# Faults at or after the migration submit: failed_hold, never run again
# ---------------------------------------------------------------------------


async def test_an_unconfirmed_submit_leaves_failed_hold_and_is_never_resubmitted():
    h = Harness()
    h.backend.fail("submit", TimeoutError("no answer"))
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_SUBMIT)
    assert result.submitted and h.submits() == 1
    assert record.submit_intent_at is not None and record.execution is None
    assert h.traffic() == {HOLD_NAME: 100}
    assert "rollback" not in h.backend.calls and "create_revision" not in h.backend.calls


async def test_a_submit_that_outlasts_its_bound_leaves_failed_hold():
    h = Harness()
    h.backend.hang("run_job")
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_SUBMIT)
    assert result.submitted
    assert "rollback" not in h.backend.calls


async def test_an_intent_whose_write_cannot_be_confirmed_submits_nothing_and_holds():
    h = Harness()

    def break_the_intent_write() -> None:
        h.store.inject("write_if_version_matches", FakeTransportError("reset"), key=RECORD_KEY)

    h.backend.before["run_job"] = break_the_intent_write
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert result.failure.phase is ReleasePhase.MIGRATE_SUBMIT
    assert h.submits() == 0
    assert (await h.lock_record()).state is LockState.FAILED_HOLD
    assert h.traffic() == {HOLD_NAME: 100} and "rollback" not in h.backend.calls


@pytest.mark.parametrize(
    "status, words",
    [
        (JobOutcome.FAILED, "ended failed"),
        (JobOutcome.CANCELLED, "ended cancelled"),
        (JobOutcome.RUNNING, "no terminal outcome"),
        (JobOutcome.UNKNOWN, "no terminal outcome"),
    ],
)
async def test_a_migration_that_does_not_succeed_leaves_failed_hold(status, words):
    h = Harness()
    h.backend.new_execution_status = status
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_WAIT)
    assert words in result.failure.message
    assert h.submits() == 1 and "create_revision" not in h.backend.calls
    assert h.traffic() == {HOLD_NAME: 100}
    assert record.restore_point["database"] == DATABASE
    assert f"fake://{RECORD_KEY}" in (await h.lock_record()).reason


async def test_a_failed_create_leaves_failed_hold_with_the_app_held():
    h = Harness()
    h.backend.fail("create_revision", ConnectionError("503"))
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.CREATE_REVISION)
    assert h.traffic() == {HOLD_NAME: 100} and NEW_NAME not in h.backend.revisions
    assert h.submits() == 1


async def test_a_create_whose_answer_is_lost_retires_the_new_revision():
    h = Harness()
    h.backend.fail("create_revision:after", ConnectionError("reset"))
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.CREATE_REVISION)
    assert not h.backend.revisions[NEW_NAME].active
    assert h.traffic() == {HOLD_NAME: 100}
    assert any("deactivated new revision" in note for note in record.notes)


async def test_a_create_that_outlasts_its_bound_is_not_retired():
    h = Harness()
    h.backend.hang("create_revision")
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.CREATE_REVISION)
    assert h.backend.calls[-1] == "create_revision"
    assert any("create_revision outlasted its bound" in note for note in result.notes)


async def test_a_promote_that_outlasts_its_bound_is_named_and_not_retired():
    h = Harness()
    h.backend.hang("promote")
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.PROMOTE)
    assert h.backend.calls[-1] == "promote"
    assert h.backend.revisions[NEW_NAME].active
    assert any("promote outlasted its bound" in note for note in record.notes)
    assert not any("create_revision outlasted" in note for note in record.notes)


@pytest.mark.parametrize(
    "answer",
    [
        _answer(204),
        _answer(301),
        _answer(503),
        _answer(None, error="refused", error_type="ConnectError"),
        _answer(200, healthy=False, body_mismatch=["status"]),
        _answer(200, healthy=False, agent_initialized=False),
    ],
    ids=["204", "301", "503", "no-answer", "body-mismatch", "no-agent"],
)
async def test_a_gate_that_does_not_see_exactly_200_and_the_body_leaves_failed_hold(answer):
    h = Harness()
    h.probe.answers = [answer, answer]
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.HEALTH_GATE)
    assert len(h.probe.calls) == RELEASE_TABLE["health_attempts"]
    assert "promote" not in h.backend.calls
    assert not h.backend.revisions[NEW_NAME].active
    assert h.traffic() == {HOLD_NAME: 100}
    assert record.readiness["status"] != "ready"


async def test_a_gate_that_passes_on_a_later_attempt_promotes():
    h = Harness()
    h.probe.answers = [_answer(503)]
    result = await h.run()

    assert result.succeeded and len(h.probe.calls) == 2


async def test_a_failed_revision_url_read_leaves_failed_hold():
    h = Harness()
    h.backend.fail("revision_url", ConnectionError("503"))
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.HEALTH_GATE)
    assert h.probe.calls == [] and not h.backend.revisions[NEW_NAME].active


async def test_a_failed_promote_leaves_failed_hold_with_the_app_held():
    h = Harness()
    h.backend.fail("promote", ConnectionError("503"))
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.PROMOTE)
    assert h.traffic() == {HOLD_NAME: 100} and not h.backend.revisions[NEW_NAME].active


async def test_a_promote_whose_answer_is_lost_leaves_failed_hold_and_the_revision_serving():
    h = Harness()
    h.backend.fail("promote:after", ConnectionError("reset"))
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.PROMOTE)
    assert h.traffic() == {NEW_NAME: 100} and "deactivate" not in h.backend.calls
    assert any("carries 100%" in note for note in record.notes)


async def test_a_promote_that_does_not_read_back_leaves_failed_hold():
    class PromotesNothing(FakeRevisionBackend):
        async def promote(self, revision):
            await self._gate("promote")

    h = Harness()
    backend = PromotesNothing(SERVICE)
    backend.seed_live("live", LIVE)
    backend.add_job(JOB, timedelta(milliseconds=400))
    backend.new_execution_status = JobOutcome.SUCCEEDED
    h.backend = backend
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.CONFIRM)
    assert "after promote" in result.failure.message
    assert backend.starts == [JOB]


async def test_the_retire_path_also_asserts_the_lock_before_deactivating(monkeypatch):
    h = Harness()
    h.backend.fail("revision_url", ConnectionError("503"))
    log = h.backend.calls
    assert_held = DeployLock.assert_held

    def spy(self):
        log.append("assert_held")
        return assert_held(self)

    monkeypatch.setattr(DeployLock, "assert_held", spy)
    result = await h.run()
    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert "deactivate" in log
    _assert_held_before_each_mutation(log)


async def test_the_rollback_path_also_asserts_the_lock_before_restoring(monkeypatch):
    h = Harness()
    h.backend.fail("plan_job", ConnectionError("503"))
    log = h.backend.calls
    assert_held = DeployLock.assert_held

    def spy(self):
        log.append("assert_held")
        return assert_held(self)

    monkeypatch.setattr(DeployLock, "assert_held", spy)
    result = await h.run()
    assert result.outcome is ReleaseOutcome.ABORTED
    assert "rollback" in log
    _assert_held_before_each_mutation(log)


# ---------------------------------------------------------------------------
# The lock is lost mid-flow: stop at once
# ---------------------------------------------------------------------------


async def test_a_lock_lost_before_any_change_stops_with_nothing_changed():
    h = Harness()
    h.backend.before["check_job"] = h.steal_lock
    result = await h.run()

    assert result.outcome is ReleaseOutcome.LOCK_LOST and not result.succeeded
    assert result.failure.phase is ReleasePhase.QUIESCE
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    assert result.lock_error is not None
    assert (await h.lock_record()).holder == "thief@elsewhere"
    assert (await h.record()).outcome is ReleaseOutcome.LOCK_LOST


async def test_a_lock_lost_after_quiesce_makes_no_further_provider_call():
    h = Harness()
    reads = 0

    async def steal_on_the_drain_read() -> None:
        nonlocal reads
        reads += 1
        if reads == 2:
            await h.steal_lock()

    h.backend.before["list_revisions"] = steal_on_the_drain_read
    result = await h.run()

    assert result.outcome is ReleaseOutcome.LOCK_LOST
    assert result.failure.phase is ReleasePhase.MIGRATE_SUBMIT and not result.submitted
    assert h.mutating_calls() == ["quiesce"]
    assert h.backend.calls[-1] == "list_revisions"
    assert h.submits() == 0 and h.traffic() == {HOLD_NAME: 100}
    record = await h.record()
    assert record.outcome is ReleaseOutcome.LOCK_LOST
    assert any("was not restored" in note for note in record.notes)


async def test_a_lock_lost_after_the_submit_makes_no_further_provider_call():
    h = Harness()
    h.backend.before["job_outcome"] = h.steal_lock
    result = await h.run()

    assert result.outcome is ReleaseOutcome.LOCK_LOST and result.submitted
    assert result.failure.phase is ReleasePhase.CREATE_REVISION
    assert h.backend.calls[-1] == "job_outcome"
    assert h.submits() == 1
    assert result.lock_error is not None
    assert (await h.lock_record()).holder == "thief@elsewhere"
    record = await h.record()
    assert record.outcome is ReleaseOutcome.LOCK_LOST and record.submit_intent_at is not None


# ---------------------------------------------------------------------------
# Recovery (C4): an earlier release that may have migrated
# ---------------------------------------------------------------------------


def _prior(release_id: str, **changes: Any) -> ReleaseRecord:
    at = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    record = ReleaseRecord(
        release_id=release_id,
        profile=PROFILE,
        service=SERVICE,
        holder="crashed@host",
        token=1,
        image=str(LIVE),
        secret_refs={},
        secret_file_refs={},
        migrate_job=JOB,
        revision_suffix=release_id,
        started_at=at,
        updated_at=at,
        phase=ReleasePhase.MIGRATE_SUBMIT,
        submit_intent_at=at,
    )
    return replace(record, **changes)


async def _seed_prior(h: Harness, record: ReleaseRecord) -> None:
    ledger = h.ledger()
    await ledger.create(record)
    await ledger.point_to(record.release_id, replacing=None)


PRIOR = "rel-20261218-110000-000001"


async def test_a_crash_after_the_intent_with_no_execution_id_refuses_into_failed_hold():
    h = Harness()
    await _seed_prior(h, _prior(PRIOR))
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert result.failure.phase is ReleasePhase.RECOVERY
    assert PRIOR in result.failure.message and "never submits it again" in result.failure.message
    assert "does not prove the job never ran" in result.failure.message
    assert h.backend.calls == ["find_job_executions"]
    assert h.submits() == 0 and h.traffic() == {LIVE_NAME: 100}
    lock = await h.lock_record()
    assert lock.state is LockState.FAILED_HOLD and PRIOR in lock.reason
    assert await h.record() is None
    last, _entry = await h.ledger().latest()
    assert last.release_id == PRIOR


async def test_recovery_reports_the_executions_the_backend_lists_for_the_prior_release():
    h = Harness()
    await _seed_prior(h, _prior(PRIOR))
    h.backend.starts.append(JOB)
    from tests.shared.fake_release_backend import _FakeExecution
    from kestrel_sovereign.features.deploy.contract import JobExecutionId

    h.backend.executions[JOB] = [_FakeExecution(JobExecutionId(JOB, f"{JOB}-7"), PRIOR)]
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert f"{JOB}-7" in result.failure.message
    assert h.backend.calls == ["find_job_executions"]


async def test_a_prior_failed_hold_with_an_execution_id_is_refused_without_listing():
    h = Harness()
    await _seed_prior(
        h,
        _prior(PRIOR, execution=f"{JOB}-1", outcome=ReleaseOutcome.FAILED_HOLD, job_outcome="failed"),
    )
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert h.backend.calls == []


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": ReleaseOutcome.SUCCEEDED, "execution": f"{JOB}-1"},
        {"submit_intent_at": None, "outcome": ReleaseOutcome.ABORTED},
        {"operator_clear": {"operator": "op@host", "note": "checked", "token": 1, "at": "2026-12-18T11:30:00+00:00"}},
    ],
    ids=["succeeded", "never-submitted", "cleared"],
)
async def test_a_prior_release_that_needs_no_operator_lets_the_next_through(changes):
    h = Harness()
    await _seed_prior(h, _prior(PRIOR, **changes))
    result = await h.run()

    assert result.succeeded, result.to_dict()
    last, _entry = await h.ledger().latest()
    assert last.release_id == RELEASE_ID


async def test_a_release_record_that_cannot_be_read_refuses_without_holding():
    h = Harness()
    await _seed_prior(h, _prior(PRIOR))
    h.store.inject("load", FakeTransportError("reset"), key=f"{KEY}{LAST_RELEASE_SUFFIX}")
    h.store.inject("load", FakeTransportError("reset"), key=f"{KEY}{LAST_RELEASE_SUFFIX}")
    h.store.inject("load", FakeTransportError("reset"), key=f"{KEY}{LAST_RELEASE_SUFFIX}")
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.RECOVERY
    assert h.backend.calls == []
    await _assert_released(h)


async def test_a_pointer_naming_a_missing_record_refuses():
    h = Harness()
    await h.ledger().point_to(PRIOR, replacing=None)
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.RECOVERY
    assert "does not exist" in result.failure.message
    await _assert_released(h)


async def test_a_lock_in_failed_hold_refuses_before_anything_runs():
    h = Harness()
    h.backend.new_execution_status = JobOutcome.FAILED
    first = await h.run()
    assert first.outcome is ReleaseOutcome.FAILED_HOLD
    calls = list(h.backend.calls)

    second = await h.run(release_id="rel-20261218-130000-abcdef")
    assert second.outcome is ReleaseOutcome.REFUSED and second.failure.phase is ReleasePhase.LOCK
    assert "failed_hold" in second.failure.message
    assert h.backend.calls == calls and h.submits() == 1


async def test_a_release_after_a_cleared_hold_runs_as_an_upgrade_from_held():
    from kestrel_sovereign.features.deploy.lock import clear_failed_hold
    from kestrel_sovereign.features.deploy.release_ledger import operator_clear_value

    h = Harness()
    h.backend.new_execution_status = JobOutcome.FAILED
    first = await h.run()
    assert first.outcome is ReleaseOutcome.FAILED_HOLD

    ledger = h.ledger()
    _last, entry = await ledger.latest()
    now = datetime.now(timezone.utc)
    await ledger.update(
        entry,
        replace(
            entry.record,
            operator_clear=operator_clear_value(operator="op@host", note="restored", token=first.lock_token, at=now),
        ),
    )
    await clear_failed_hold(h.target, token=first.lock_token, operator="op@host", note="restored", timing=h.timing)

    h.backend.new_execution_status = JobOutcome.SUCCEEDED
    second_id = "rel-20261218-130000-abcdef"
    second = await h.run(release_id=second_id)
    assert second.succeeded, second.to_dict()
    assert second.kind is ReleaseKind.UPGRADE
    assert (await h.record(second_id)).restore_target is None
    assert h.traffic() == {f"{SERVICE}-{second_id}": 100}
    assert h.submits() == 2


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


async def test_a_record_that_cannot_be_opened_refuses_with_nothing_changed():
    h = Harness()
    h.store.inject("save_if_absent", FakeTransportError("reset"), key=RECORD_KEY)
    h.store.inject("load", FakeTransportError("reset"), key=RECORD_KEY)
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED and result.failure.phase is ReleasePhase.RECORD
    assert h.backend.calls == []
    await _assert_released(h)


async def test_a_restore_point_that_cannot_be_recorded_refuses_before_quiesce():
    h = Harness()

    def break_the_next_record_write() -> None:
        h.store.inject("write_if_version_matches", FakeTransportError("reset"), key=RECORD_KEY)
        h.store.inject("load", FakeTransportError("reset"), key=RECORD_KEY)

    h.backend.before["check_job"] = break_the_next_record_write
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.failure.phase is ReleasePhase.RESTORE_POINT
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    await _assert_released(h)


async def test_success_that_cannot_be_recorded_is_not_success():
    h = Harness()
    confirms = 0

    def break_the_success_write() -> None:
        nonlocal confirms
        confirms += 1
        if confirms == 3:  # snapshot, drain, confirm
            h.store.inject("write_if_version_matches", FakeTransportError("reset"), key=RECORD_KEY)
            h.store.inject("load", FakeTransportError("reset"), key=RECORD_KEY)

    h.backend.before["list_revisions"] = break_the_success_write
    result = await h.run()

    assert result.outcome is ReleaseOutcome.SUCCEEDED
    assert result.record_error is not None and not result.succeeded
    assert result.to_dict()["success"] is False
    assert h.traffic() == {NEW_NAME: 100}


# ---------------------------------------------------------------------------
# The same release through AzureContainerProvider, over the Container Apps
# fake (no Azure call is made)
# ---------------------------------------------------------------------------

AZURE_TIMING = LockTiming(
    ttl=timedelta(seconds=30),
    skew_margin=timedelta(seconds=1),
    max_clock_skew=timedelta(milliseconds=500),
    max_mutating_call=timedelta(seconds=5),
    renewal_interval=timedelta(milliseconds=50),
    store_call_timeout=timedelta(seconds=1),
)


class AzureRelease:
    """A ``SeededRelease`` app released by the strategy, its jobs finishing as told."""

    def __init__(self, *, first_install: bool = False, job_status: str = "Succeeded") -> None:
        pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")
        from tests.shared.fake_container_apps import SeededRelease

        self.seeded = SeededRelease(drain_reads=1)
        self.fake = self.seeded.fake
        self.provider = self.seeded.provider
        if first_install:
            # Bicep's bootstrap: the app holds only its holding revision.
            del self.fake.apps[self.seeded.service]
            del self.fake.revisions[self.seeded.service]
            digest = self.seeded.maintenance_image.digest.split(":", 1)[1]
            self.fake.add_app(
                self.seeded.service,
                environment=self.seeded.environment,
                identity=self.seeded.identity,
                registry=self.seeded.registry,
                live_image=str(self.seeded.maintenance_image),
                live_suffix=f"hold-{digest[:12]}",
            )
        outcome = self.provider.job_outcome

        async def job_outcome(execution):
            self.fake.set_execution_status(self.seeded.job, execution.name, job_status)
            return await outcome(execution)

        self.provider.job_outcome = job_outcome
        self.store = UniqueVersionStore()
        self.target = DeployLockTarget(self.store, KEY, f"fake://{KEY}", (FakeTransportError,))
        self.probe = FakeProbe()
        self.profile = replace(
            self.seeded.profile,
            strategy="stop_the_world",
            release=dict(
                RELEASE_TABLE,
                migrate_job=self.seeded.job,
                migrate_timeout_seconds=1800,
                drain_timeout_seconds=2,
                first_install_migrate_command=FRESH,
            ),
        )

    async def run(self) -> ReleaseResult:
        return await StopTheWorldRelease(
            backend=self.provider,
            profile_name=PROFILE,
            profile=self.profile,
            settings=ReleaseSettings.from_profile(PROFILE, self.profile),
            image=self.seeded.new_image,
            secret_refs=self.seeded.refs,
            secret_file_refs={},
            lock=DeployLock(self.target, holder="operator@host", timing=AZURE_TIMING),
            ledger=ReleaseLedger(self.target, timing=AZURE_TIMING),
            release_id=RELEASE_ID,
            probe=self.probe,
        ).run()

    def weights(self) -> dict[str, int]:
        app = self.fake.apps[self.seeded.service]
        return {t.revision_name: t.weight for t in app.configuration.ingress.traffic if t.weight}

    def job_commands(self) -> list[list[str]]:
        return [template.containers[0].command for _job, template, _kw in self.fake.starts]


async def test_an_azure_upgrade_releases_end_to_end():
    azure = AzureRelease()
    result = await azure.run()

    assert result.succeeded, result.to_dict()
    assert result.kind is ReleaseKind.UPGRADE
    new = f"{azure.seeded.service}--{RELEASE_ID}"
    assert result.revision == new and azure.weights() == {new: 100}
    assert len(azure.fake.starts) == 1 and azure.job_commands() == [MIGRATE]
    record = ReleaseLedger(azure.target, timing=AZURE_TIMING)
    _last, entry = await record.latest()
    assert entry.record.restore_target == azure.seeded.live.name
    assert entry.record.holding_revision.startswith(f"{azure.seeded.service}--hold-")


async def test_an_azure_first_install_releases_end_to_end():
    azure = AzureRelease(first_install=True)
    result = await azure.run()

    assert result.succeeded, result.to_dict()
    assert result.kind is ReleaseKind.FIRST_INSTALL
    assert azure.job_commands() == [FRESH]
    assert azure.weights() == {f"{azure.seeded.service}--{RELEASE_ID}": 100}


async def test_an_azure_migration_that_fails_leaves_failed_hold_on_the_holding_revision():
    azure = AzureRelease(job_status="Failed")
    result = await azure.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert result.failure.phase is ReleasePhase.MIGRATE_WAIT
    assert len(azure.fake.starts) == 1
    (holding,) = azure.weights()
    assert holding.startswith(f"{azure.seeded.service}--hold-")
    lock = await read_deploy_lock(azure.target, timing=AZURE_TIMING)
    assert lock.state is LockState.FAILED_HOLD


# ---------------------------------------------------------------------------
# Defence in depth
# ---------------------------------------------------------------------------


async def test_not_submitted_after_the_intent_was_recorded_is_still_at_or_after_submit():
    """A backend that recorded the intent cannot then claim nothing was submitted (C4)."""
    from kestrel_sovereign.features.deploy.contract import (
        JobSubmissionPhase,
        JobSubmitError,
        SubmitIntent,
    )

    class RecordsThenRefuses(FakeRevisionBackend):
        async def run_job(self, image, job, command, env, secret_refs, timeout, *, profile, release_id, intents):
            self.calls.append("run_job")
            await intents.record_submit_intent(SubmitIntent(release_id, job))
            raise JobSubmitError(JobSubmissionPhase.NOT_SUBMITTED, "changed its mind")

    h = Harness()
    backend = RecordsThenRefuses(SERVICE)
    backend.seed_live("live", LIVE)
    backend.add_job(JOB, timedelta(milliseconds=400))
    h.backend = backend
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_SUBMIT)
    assert result.submitted and "rollback" not in backend.calls


async def test_an_unconfirmed_failed_hold_is_retried_and_never_released(monkeypatch):
    from kestrel_sovereign.features.deploy.lock import DeployLockUncertainError

    h = Harness()
    h.backend.new_execution_status = JobOutcome.FAILED
    fail_hold = DeployLock.fail_hold
    attempts: list[str] = []

    async def flaky(self, reason):
        attempts.append(reason)
        if len(attempts) == 1:
            raise DeployLockUncertainError("store down")
        return await fail_hold(self, reason)

    monkeypatch.setattr(DeployLock, "fail_hold", flaky)
    result = await h.run()

    assert len(attempts) == 2
    assert result.outcome is ReleaseOutcome.FAILED_HOLD and result.lock_error is None
    assert (await h.lock_record()).state is LockState.FAILED_HOLD
    assert "failed_hold was confirmed on a later attempt" in result.notes


async def test_a_promoted_revision_that_does_not_read_ready_leaves_failed_hold():
    class UnreadyAfterPromote(FakeRevisionBackend):
        async def promote(self, revision):
            await super().promote(revision)
            self.revisions[revision.name].ready = False

    h = Harness()
    backend = UnreadyAfterPromote(SERVICE)
    backend.seed_live("live", LIVE)
    backend.add_job(JOB, timedelta(milliseconds=400))
    backend.new_execution_status = JobOutcome.SUCCEEDED
    h.backend = backend
    result = await h.run()

    await _assert_failed_hold(h, result, ReleasePhase.CONFIRM)
    assert "ready=False" in result.failure.message


async def _lose_the_lease_without_a_takeover(h: Harness) -> None:
    """Renewals stop confirming, so the lease is lost; nobody else takes the lock."""
    h.store.inject("write_if_version_matches", FakeTransportError("reset"), key=KEY)
    h.store.inject("head", FakeTransportError("reset"), key=KEY)
    for _ in range(200):
        try:
            h.lock.assert_held()
        except DeployLockNotHeldError:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the release's lock never noticed")


async def test_a_lease_lost_after_the_submit_still_ends_in_failed_hold():
    h = Harness()

    async def lose() -> None:
        await _lose_the_lease_without_a_takeover(h)

    h.backend.before["job_outcome"] = lose
    result = await h.run()

    assert result.outcome is ReleaseOutcome.LOCK_LOST and result.submitted
    assert h.backend.calls[-1] == "job_outcome"
    lock = await h.lock_record()
    assert lock.state is LockState.FAILED_HOLD and lock.holder == "operator@host"
    assert "lock lost after the migration was submitted" in lock.reason


async def test_a_lease_lost_before_the_submit_stops_and_releases():
    h = Harness()

    async def lose() -> None:
        await _lose_the_lease_without_a_takeover(h)

    h.backend.before["check_job"] = lose
    result = await h.run()

    assert result.outcome is ReleaseOutcome.LOCK_LOST and not result.submitted
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    assert (await h.lock_record()).state is LockState.RELEASED


# ---------------------------------------------------------------------------
# The job log locator (#4549, rv-4549-1)
# ---------------------------------------------------------------------------


def _locator(job: str = JOB) -> dict[str, Any]:
    from tests.shared.fake_release_backend import FAKE_LOG_WORKSPACE

    return {
        "job": job,
        "system": "azure_log_analytics",
        "note": f"fake workspace {FAKE_LOG_WORKSPACE}",
        "workspace": FAKE_LOG_WORKSPACE,
        "query": f"logs | where job == '{job}' and execution == '{{execution}}'",
    }


class _NoLocatorBackend(FakeRevisionBackend):
    """The same backend, declaring every operation but the log locator."""

    contract_operations = FakeRevisionBackend.contract_operations - {
        ContractOperation.JOB_LOG_LOCATOR
    }


async def test_the_locator_is_recorded_before_quiesce_and_filled_for_the_execution():
    h = Harness()
    recorded_before_quiesce: list[Any] = []

    async def read_the_record() -> None:
        recorded_before_quiesce.append((await h.record()).log_locator)

    h.backend.before["quiesce"] = read_the_record
    result = await h.run()

    assert result.succeeded, result.to_dict()
    assert recorded_before_quiesce == [_locator()]
    execution = f"{JOB}-1"
    assert result.execution == execution
    assert result.log_locator == _locator()
    assert result.execution_logs == dict(
        _locator(),
        execution=execution,
        query=f"logs | where job == '{JOB}' and execution == '{execution}'",
    )
    record = await h.record()
    assert record.log_locator == _locator() and record.execution == execution
    assert result.to_dict()["execution_logs"]["query"].endswith(f"'{execution}'")


async def test_an_unconfirmed_submit_still_records_where_the_logs_are():
    h = Harness()
    h.backend.fail("submit", TimeoutError("no answer"))
    result = await h.run()

    record = await _assert_failed_hold(h, result, ReleasePhase.MIGRATE_SUBMIT)
    assert record.execution is None and record.log_locator == _locator()
    assert result.execution_logs is None


async def test_a_backend_that_declares_no_locator_records_none_and_says_so():
    h = Harness()
    backend = _NoLocatorBackend(SERVICE)
    backend.add_job(JOB, timedelta(milliseconds=400))
    backend.new_execution_status = JobOutcome.SUCCEEDED
    backend.seed_live("live", LIVE)
    h.backend = backend
    result = await h.run(backend=backend)

    assert result.succeeded, result.to_dict()
    assert "job_log_locator" not in backend.calls
    assert result.log_locator is None and result.execution_logs is None
    record = await h.record()
    assert record.log_locator is None
    assert any("declares no job_log_locator" in note for note in record.notes)


async def test_a_locator_that_cannot_be_read_refuses_before_anything_changes():
    h = Harness()
    h.backend.fail("job_log_locator", DeployManagerError("workspace unreadable"))
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.failure.phase is ReleasePhase.JOB_CHECK
    assert "job_log_locator failed: workspace unreadable" in result.failure.message
    assert h.mutating_calls() == [] and h.traffic() == {LIVE_NAME: 100}
    await _assert_released(h)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"not": "a locator"}, id="not-a-locator"),
        pytest.param("other-job", id="another-jobs-locator"),
    ],
)
async def test_a_locator_that_is_not_for_the_job_refuses_before_anything_changes(answer):
    from kestrel_sovereign.features.deploy.contract import JobLogLocator

    h = Harness()

    async def wrong(job: str, *, profile: Any) -> Any:
        if answer == "other-job":
            return JobLogLocator.from_dict(_locator("other-job"))
        return answer

    h.backend.job_log_locator = wrong
    result = await h.run()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.failure.phase is ReleasePhase.JOB_CHECK
    assert "not a JobLogLocator for job" in result.failure.message
    assert h.mutating_calls() == []


async def test_recovery_names_where_the_listed_executions_logs_are():
    from tests.shared.fake_release_backend import _FakeExecution
    from kestrel_sovereign.features.deploy.contract import JobExecutionId

    h = Harness()
    await _seed_prior(h, _prior(PRIOR, log_locator=_locator()))
    h.backend.executions[JOB] = [_FakeExecution(JobExecutionId(JOB, f"{JOB}-7"), PRIOR)]
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert (
        f"logs of {JOB}-7: system=azure_log_analytics workspace=fake-workspace "
        f"query=logs | where job == '{JOB}' and execution == '{JOB}-7'"
    ) in result.failure.message


async def test_recovery_names_where_the_recorded_executions_logs_are():
    h = Harness()
    await _seed_prior(
        h,
        _prior(PRIOR, execution=f"{JOB}-1", outcome=ReleaseOutcome.FAILED_HOLD,
               log_locator=_locator()),
    )
    result = await h.run()

    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    assert f"execution == '{JOB}-1'" in result.failure.message
    assert h.backend.calls == []


async def test_recovery_says_when_no_locator_was_recorded():
    h = Harness()
    await _seed_prior(
        h, _prior(PRIOR, execution=f"{JOB}-1", outcome=ReleaseOutcome.FAILED_HOLD)
    )
    result = await h.run()

    assert f"no log locator was recorded for {JOB}-1" in result.failure.message
