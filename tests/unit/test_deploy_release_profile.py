"""``DeployManagerCore.release_profile`` and the lock verbs (#4412 L5).

What a release needs before its lock is checked in order (config, the
backend's declared capabilities, exact identities, the lock's store), and a
refusal at any of them is a result naming its phase with nothing changed.
The backend is :class:`FakeRevisionBackend`; the lock and the release
records live in an in-memory ``ObjectStore``; the health probe is stubbed.
"""

from __future__ import annotations

import copy
from datetime import timedelta
from typing import Any, Dict, Optional

import pytest

from kestrel_sovereign.features.deploy.contract import ContractOperation, JobOutcome
from kestrel_sovereign.features.deploy.lock import (
    DeployLockLocationError,
    DeployLockTarget,
    LockState,
    LockTiming,
    read_deploy_lock,
)
from kestrel_sovereign.features.deploy.manager import DeployManager
from kestrel_sovereign.features.deploy.registry import RegistryError
from kestrel_sovereign.features.deploy.release_ledger import (
    ReleaseLedger,
    ReleaseOutcome,
    ReleasePhase,
)
from tests.shared.fake_object_store import KEY, FakeTransportError, UniqueVersionStore
from tests.shared.fake_release_backend import FAKE_DIGEST, FakeRevisionBackend

SERVICE = "frinz-api"
JOB = "frinz-migrate"
TIMING = LockTiming(
    ttl=timedelta(seconds=10),
    skew_margin=timedelta(seconds=1),
    max_clock_skew=timedelta(milliseconds=500),
    max_mutating_call=timedelta(milliseconds=500),
    renewal_interval=timedelta(milliseconds=20),
    store_call_timeout=timedelta(milliseconds=500),
)
RELEASE_TABLE: Dict[str, Any] = {
    "database": "/subscriptions/s/resourceGroups/rg/providers/Microsoft.DBforPostgreSQL/flexibleServers/db",
    "migrate_job": JOB,
    "migrate_command": ["python", "-m", "frinz.container_entrypoint", "--migrate"],
    "migrate_env": {"FRINZ_ENV": "test"},
    "migrate_timeout_seconds": 0.5,
    "health_path": "/health",
    "health_attempts": 1,
    "health_timeout_seconds": 0.2,
    "drain_timeout_seconds": 0.2,
    "poll_interval_seconds": 0.01,
}


def _config(**changes: Any) -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "provider": "azure_container_apps",
        "service_name": SERVICE,
        "region": "westus3",
        "secrets": {"DATABASE_URL": "db-url"},
        "strategy": "stop_the_world",
        "release": copy.deepcopy(RELEASE_TABLE),
        "deploy_lock": {
            "store": "azure_blob",
            "account_url": "https://locks.blob.core.windows.net",
            "bucket": "deploy-locks",
            "key": KEY,
        },
    }
    profile.update(changes)
    profile = {key: value for key, value in profile.items() if value is not None}
    return {"manager": {}, "profiles": {"prod": profile}}


async def _healthy(service_url, *, path, timeout, expect_json=None):
    return {"healthy": True, "status_code": 200, "response_time": 0.01}


class Setup:
    def __init__(self, monkeypatch, config: Optional[Dict[str, Any]] = None, backend: Any = None) -> None:
        self.manager = DeployManager(config=config or _config())
        if backend is None:
            backend = FakeRevisionBackend(SERVICE)
            backend.seed_live("live", backend.image_digest(None, "kestrel", "v0"))
            backend.add_job(JOB, timedelta(milliseconds=400))
            backend.new_execution_status = JobOutcome.SUCCEEDED
            backend.digest_reads.clear()
        self.backend = backend
        self.store = UniqueVersionStore()
        self.target = DeployLockTarget(self.store, KEY, f"fake://{KEY}", (FakeTransportError,))
        self.opened: list = []
        monkeypatch.setattr(self.manager, "_get_provider", lambda *a, **kw: backend)

        async def open_target(location, timing):
            self.opened.append(location)
            return self.target

        monkeypatch.setattr(self.manager, "_open_release_target", open_target)

    async def release(self, tag: str = "v2.0.0", **kwargs: Any):
        kwargs.setdefault("holder", "op@host")
        return await self.manager.release_profile(
            "prod", tag, timing=TIMING, probe=_healthy, **kwargs
        )

    async def lock(self):
        return await read_deploy_lock(self.target, timing=TIMING)


async def test_a_release_resolves_exact_identities_then_runs_under_the_lock(monkeypatch):
    s = Setup(monkeypatch)
    result = await s.release()

    assert result.succeeded, result.to_dict()
    assert result.image == f"{s.backend.registry}/kestrel@{FAKE_DIGEST}"
    assert s.backend.digest_reads == [("kestrel", "v2.0.0")]
    assert s.backend.resolved == ["db-url"]
    assert s.backend.job_runs[-1]["secret_refs"]["DATABASE_URL"].version == "1"
    assert [location.key for location in s.opened] == [KEY]
    assert (await s.lock()).state is LockState.RELEASED
    last, entry = await ReleaseLedger(s.target, timing=TIMING).latest()
    assert last.release_id == result.release_id and entry.record.outcome is ReleaseOutcome.SUCCEEDED
    assert entry.record.notes == ()
    assert result.release_id.startswith("rel-")


@pytest.mark.parametrize("setting", [{"job_secret_keys": []}, {"job_managed_identity": "azure-id"}])
def test_dedicated_job_configuration_rejected_on_cloud_run(monkeypatch, setting):
    from kestrel_sovereign.features.deploy.models import DeployManagerError

    with pytest.raises(DeployManagerError, match="require Azure"):
        Setup(monkeypatch, _config(provider="cloudrun", **setting))


@pytest.mark.parametrize("job", [JOB, "sample-catalog-migrate"])
async def test_profile_keeps_the_app_identity_and_records_the_dedicated_job(monkeypatch, job):
    prefix = "/subscriptions/s/resourceGroups/rg/providers/Microsoft.ManagedIdentity/userAssignedIdentities/"
    app_identity, job_identity = prefix + SERVICE, prefix + job
    s = Setup(monkeypatch, _config(
        managed_identity=app_identity,
        job_managed_identity=job_identity,
        job_secret_keys=["DATABASE_URL"],
        release={**RELEASE_TABLE, "migrate_job": job},
    ))
    s.backend.add_job(job, timedelta(milliseconds=400))
    result = await s.release()
    assert result.succeeded, result.to_dict()
    assert s.manager.get_profile("prod").managed_identity == app_identity
    assert s.manager.get_profile("prod").job_secret_keys == ["DATABASE_URL"]
    assert result.notes == [f"job_managed_identity={job_identity}"]
    _, entry = await ReleaseLedger(s.target, timing=TIMING).latest()
    assert entry.record.migrate_job == job
    assert entry.record.notes == tuple(result.notes)


@pytest.mark.parametrize("mode, image", [("agent", "frinz"), ("multi_agent", "frinz-multi_agent")])
async def test_a_release_reads_back_the_image_its_profile_build_produces(monkeypatch, mode, image):
    """One source (#4412 L2c): the digest a release reads back is the image
    ``kestrel deploy build --profile`` builds for that profile."""
    config = _config(dockerfile="Dockerfile", deployment_mode=mode)
    config["manager"]["image_name"] = "frinz"
    s = Setup(monkeypatch, config)
    result = await s.release()

    assert result.succeeded, result.to_dict()
    target = s.manager.build_target_for("prod")
    assert target.image_name == image
    assert s.backend.digest_reads == [(target.image_name, "v2.0.0")]
    assert result.image == f"{s.backend.registry}/{image}@{FAKE_DIGEST}"


async def test_secret_files_are_pinned_before_the_lock_and_mounted_on_the_revision(monkeypatch):
    s = Setup(monkeypatch, _config(secret_files={"/run/secrets/cert.pem": "frinz-cert:4"}))
    result = await s.release()

    assert result.succeeded, result.to_dict()
    assert s.backend.resolved == ["db-url", "frinz-cert:4"]
    (created,) = s.backend.created_with
    assert created["secret_file_refs"]["/run/secrets/cert.pem"].version == "4"
    assert all(set(run["secret_refs"]) == {"DATABASE_URL"} for run in s.backend.job_runs)
    _last, entry = await ReleaseLedger(s.target, timing=TIMING).latest()
    assert set(entry.record.secret_file_refs) == {"/run/secrets/cert.pem"}


async def test_a_secret_file_that_cannot_be_pinned_is_refused_at_resolve(monkeypatch):
    from kestrel_sovereign.features.deploy.models import DeployManagerError

    s = Setup(monkeypatch, _config(secret_files={"/run/secrets/cert.pem": "frinz-cert"}))
    resolve = s.backend.resolve_secret

    def no_cert(profile, reference):
        if reference == "frinz-cert":
            raise DeployManagerError("secret frinz-cert does not exist")
        return resolve(profile, reference)

    monkeypatch.setattr(s.backend, "resolve_secret", no_cert)
    result = await s.release()

    assert result.phase is ReleasePhase.RESOLVE
    assert "secret_files./run/secrets/cert.pem" in result.failure.message
    assert s.opened == [] and s.backend.calls == []


def _drop_release_field(field: str):
    table = {k: v for k, v in RELEASE_TABLE.items() if k != field}
    return _config(release=table)


@pytest.mark.parametrize(
    "config, tag, words",
    [
        (_config(strategy=None), "v2.0.0", "sets no strategy"),
        (_config(strategy="rolling"), "v2.0.0", "'rolling'"),
        (_drop_release_field("migrate_job"), "v2.0.0", "migrate_job"),
        (_drop_release_field("database"), "v2.0.0", "database"),
        (_config(deploy_lock=None), "v2.0.0", "deploy lock"),
        (_config(env_vars={"X": "${KESTREL_TEST_UNSET_FOR_RELEASE}"}), "v2.0.0", "KESTREL_TEST_UNSET_FOR_RELEASE"),
        (_config(), "latest", "latest"),
    ],
    ids=["no-strategy", "unknown-strategy", "no-job", "no-database", "no-lock", "unset-env", "latest"],
)
async def test_a_config_refusal_names_the_field_and_touches_nothing(monkeypatch, config, tag, words):
    monkeypatch.delenv("KESTREL_TEST_UNSET_FOR_RELEASE", raising=False)
    s = Setup(monkeypatch, config)
    result = await s.release(tag)

    assert result.outcome is ReleaseOutcome.REFUSED and result.phase is ReleasePhase.CONFIG
    assert words in result.failure.message
    assert s.backend.digest_reads == [] and s.backend.calls == []
    assert s.opened == [] and s.store.calls == []


async def test_an_unknown_profile_is_refused_at_config(monkeypatch):
    s = Setup(monkeypatch)
    result = await s.manager.release_profile("nope", "v1", holder="op@host", timing=TIMING)
    assert result.phase is ReleasePhase.CONFIG and "Unknown profile" in result.failure.message


async def test_a_holder_the_lock_cannot_record_is_refused_at_config(monkeypatch):
    s = Setup(monkeypatch)
    result = await s.release(holder="op\nhost")
    assert result.phase is ReleasePhase.CONFIG and "holder" in result.failure.message
    assert s.store.calls == []


async def test_cloud_run_is_refused_by_name_before_any_provider_call(monkeypatch):
    from kestrel_sovereign.features.deploy.providers import CloudRunProvider

    class Spy(CloudRunProvider):
        def image_digest(self, *args, **kwargs):
            raise AssertionError("a refused release reads no digest")

    s = Setup(monkeypatch, _config(provider="cloudrun", region="us-central1"), backend=Spy.__new__(Spy))
    result = await s.release()

    assert result.outcome is ReleaseOutcome.REFUSED
    assert result.phase is ReleasePhase.CAPABILITY_CHECK
    for operation in ("quiesce", "run_job", "create_revision", "promote", "rollback"):
        assert operation in result.failure.message
    assert s.opened == [] and s.store.calls == []


async def test_a_backend_lacking_one_operation_is_refused_before_resolving(monkeypatch):
    class NoRollback(FakeRevisionBackend):
        contract_operations = FakeRevisionBackend.contract_operations - {ContractOperation.ROLLBACK}

    backend = NoRollback(SERVICE)
    s = Setup(monkeypatch, backend=backend)
    result = await s.release()

    assert result.phase is ReleasePhase.CAPABILITY_CHECK and "rollback" in result.failure.message
    assert backend.digest_reads == [] and backend.resolved == []


async def test_a_registry_that_cannot_pin_the_tag_is_refused_at_resolve(monkeypatch):
    s = Setup(monkeypatch)

    def no_digest(*args, **kwargs):
        raise RegistryError("tag v2.0.0 not found")

    monkeypatch.setattr(s.backend, "image_digest", no_digest)
    result = await s.release()

    assert result.phase is ReleasePhase.RESOLVE and "not found" in result.failure.message
    assert s.opened == [] and s.backend.calls == []


async def test_a_secret_that_cannot_be_pinned_is_refused_at_resolve(monkeypatch):
    s = Setup(monkeypatch, _config(secrets={"DATABASE_URL": "${DB}"}))
    result = await s.release()

    assert result.phase is ReleasePhase.RESOLVE and "secrets.DATABASE_URL" in result.failure.message
    assert s.opened == []


async def test_a_lock_store_that_cannot_be_reached_is_refused_at_lock(monkeypatch):
    s = Setup(monkeypatch)

    async def missing(location, timing):
        raise DeployLockLocationError("container deploy-locks does not exist")

    monkeypatch.setattr(s.manager, "_open_release_target", missing)
    result = await s.release()

    assert result.phase is ReleasePhase.LOCK and "does not exist" in result.failure.message
    assert s.backend.calls == []


async def test_a_plain_deploy_of_a_strategy_profile_is_refused(monkeypatch):
    s = Setup(monkeypatch)
    result = await s.manager.deploy_profile("prod", "v2.0.0")

    assert result["success"] is False
    assert "kestrel deploy release prod --tag" in result["error"]
    assert s.backend.calls == [] and s.backend.digest_reads == []


# ---------------------------------------------------------------------------
# lock status and clear-hold
# ---------------------------------------------------------------------------


async def test_status_with_no_lock_and_no_release(monkeypatch):
    s = Setup(monkeypatch)
    status = await s.manager.deploy_lock_status("prod", timing=TIMING)

    assert status["success"] is True
    assert status["lock"] is None and status["latest_release"] is None
    assert status["requires_operator"] is False and status["where"] == f"fake://{KEY}"


async def _fail_into_hold(s: Setup):
    s.backend.new_execution_status = JobOutcome.FAILED
    result = await s.release()
    assert result.outcome is ReleaseOutcome.FAILED_HOLD
    s.backend.new_execution_status = JobOutcome.SUCCEEDED
    return result


async def test_status_reports_a_failed_hold_and_the_release_that_needs_an_operator(monkeypatch):
    s = Setup(monkeypatch)
    failed = await _fail_into_hold(s)
    status = await s.manager.deploy_lock_status("prod", timing=TIMING)

    assert status["lock"]["state"] == "failed_hold"
    assert status["lock"]["token"] == failed.lock_token
    assert status["latest_release"]["release_id"] == failed.release_id
    assert status["latest_release"]["restore_point"]["database"] == RELEASE_TABLE["database"]
    assert status["requires_operator"] is True
    assert status["latest_release_where"] == failed.record


async def test_clear_hold_acknowledges_the_release_then_lets_the_next_one_run(monkeypatch):
    s = Setup(monkeypatch)
    failed = await _fail_into_hold(s)
    starts = len(s.backend.starts)

    cleared = await s.manager.clear_deploy_hold(
        "prod", token=failed.lock_token, operator="op@host", note="restored to drained_at", timing=TIMING
    )
    assert cleared["success"] is True, cleared
    assert failed.release_id in cleared["acknowledged_release"]
    assert cleared["lock"]["state"] == "released"
    _last, entry = await ReleaseLedger(s.target, timing=TIMING).latest()
    assert entry.record.operator_clear["note"] == "restored to drained_at"
    assert entry.record.operator_clear["token"] == failed.lock_token
    assert not entry.record.requires_operator

    result = await s.release()
    assert result.succeeded, result.to_dict()
    assert len(s.backend.starts) == starts + 1


async def test_clear_hold_after_a_recovery_refusal_acknowledges_the_earlier_release(monkeypatch):
    s = Setup(monkeypatch)
    failed = await _fail_into_hold(s)
    await s.manager.clear_deploy_hold(
        "prod", token=failed.lock_token, operator="op@host", note="checked", timing=TIMING
    )
    # Undo the acknowledgement: a crash left the intent unacknowledged.
    ledger = ReleaseLedger(s.target, timing=TIMING)
    _last, entry = await ledger.latest()
    from dataclasses import replace

    await ledger.update(entry, replace(entry.record, operator_clear=None))
    refused = await s.release()
    assert refused.outcome is ReleaseOutcome.FAILED_HOLD and refused.failure.phase is ReleasePhase.RECOVERY

    cleared = await s.manager.clear_deploy_hold(
        "prod", token=refused.lock_token, operator="op@host", note="checked again", timing=TIMING
    )
    assert cleared["success"] is True and failed.release_id in cleared["acknowledged_release"]
    assert (await s.release()).succeeded


@pytest.mark.parametrize(
    "token_offset, note, words",
    [(1, "checked", "not in failed_hold at token"), (0, "", "note"), (0, "x" * 600, "note")],
    ids=["wrong-token", "empty-note", "long-note"],
)
async def test_clear_hold_refuses_without_changing_anything(monkeypatch, token_offset, note, words):
    s = Setup(monkeypatch)
    failed = await _fail_into_hold(s)
    cleared = await s.manager.clear_deploy_hold(
        "prod", token=failed.lock_token + token_offset, operator="op@host", note=note, timing=TIMING
    )

    assert cleared["success"] is False and words in cleared["error"]
    assert (await s.lock()).state is LockState.FAILED_HOLD
    _last, entry = await ReleaseLedger(s.target, timing=TIMING).latest()
    assert entry.record.operator_clear is None


async def test_clear_hold_refuses_a_lock_that_is_not_held(monkeypatch):
    s = Setup(monkeypatch)
    result = await s.release()
    cleared = await s.manager.clear_deploy_hold(
        "prod", token=result.lock_token, operator="op@host", note="checked", timing=TIMING
    )
    assert cleared["success"] is False and "released" in cleared["error"]


async def test_clear_hold_leaves_the_lock_held_when_the_acknowledgement_is_not_confirmed(monkeypatch):
    s = Setup(monkeypatch)
    failed = await _fail_into_hold(s)
    record_key = f"{KEY}.releases/{failed.release_id}"
    s.store.inject("write_if_version_matches", FakeTransportError("reset"), key=record_key)
    s.store.inject("load", FakeTransportError("reset"), key=record_key)
    cleared = await s.manager.clear_deploy_hold(
        "prod", token=failed.lock_token, operator="op@host", note="checked", timing=TIMING
    )

    assert cleared["success"] is False
    assert (await s.lock()).state is LockState.FAILED_HOLD
