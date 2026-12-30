"""Azure Container Apps jobs, as the provider starts and reads them (#4412 L3).

The conformance suite shows the contract: the intent is recorded before
the one submit, an unconfirmed submit is never resubmitted, and an outcome
that cannot be confirmed is UNKNOWN. These tests pin what only Azure has to
get right: the job is read and checked, never created or changed (X5); it
runs one task with no retry and a replica timeout within the release's; it
already references each pinned Key Vault version (its secrets are
verified, never updated); and the execution carries the release id as its
label, which is how an unconfirmed start is found again (C4).

Every Azure call goes to ``tests.shared.fake_container_apps``.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Callable, List

import pytest

pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")

from azure.core.exceptions import (  # noqa: E402
    DeserializationError,
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.mgmt.appcontainers.models import RegistryCredentials  # noqa: E402

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    JobExecutionId,
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    SecretStoreKind,
    SubmitIntent,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.models import DeployManagerError  # noqa: E402
from kestrel_sovereign.features.deploy.providers.azure_container import (  # noqa: E402
    RELEASE_ID_ENV,
)
from tests.shared.fake_container_apps import SeededRelease  # noqa: E402

TIMEOUT = timedelta(hours=1)
COMMAND = ["python", "-m", "frinz.migrate"]


class Recorder:
    def __init__(self) -> None:
        self.intents: List[SubmitIntent] = []

    async def record_submit_intent(self, intent: SubmitIntent) -> None:
        self.intents.append(intent)


@pytest.fixture
def seeded() -> SeededRelease:
    return SeededRelease()


async def _run(seeded: SeededRelease, recorder: Recorder = None, **overrides: Any):
    arguments = dict(
        image=seeded.new_image,
        job=seeded.job,
        command=COMMAND,
        env={"MIGRATE_MODE": "upgrade"},
        secret_refs=seeded.refs,
        timeout=TIMEOUT,
        profile=seeded.profile,
        release_id=seeded.release,
        intents=recorder or Recorder(),
    )
    arguments.update(overrides)
    return await seeded.provider.run_job(**arguments)


async def _check(seeded):
    await seeded.provider.check_job(
        seeded.new_image, seeded.job, COMMAND, {}, seeded.refs, TIMEOUT,
        profile=seeded.profile, release_id=seeded.release,
    )


@pytest.fixture
def separate(seeded):
    """The two ARM reads agree on the job identity and its principal."""
    from azure.mgmt.appcontainers.models import UserAssignedIdentity

    identity = f"{seeded.identity.rsplit('/', 1)[0]}/{seeded.job}"
    seeded.profile.job_managed_identity = identity
    seeded.profile.job_secret_keys = ["DATABASE_URL"]
    found = seeded.provider._get_identity_client.return_value.user_assigned_identities.get.return_value
    found.id = identity
    found.principal_id = "a1111111-2222-3333-4444-555555555555"
    binding = UserAssignedIdentity()
    binding.principal_id = found.principal_id.upper()
    job = seeded.job_resource()
    job.identity.user_assigned_identities = {identity.upper(): binding}
    job.configuration.registries[0].identity = identity
    job.configuration.secrets = [seeded.job_secret(identity=identity)]
    return seeded


async def test_dedicated_job_rechecks_arm_and_pins_aliases_without_touching_app(separate):
    s = separate
    s.profile.secrets["CATALOG_URL"] = "db-url"
    s.refs["CATALOG_URL"] = s.refs["DATABASE_URL"]
    s.profile.job_secret_keys.append("CATALOG_URL")
    await _check(s)
    assert not s.fake.starts
    await _run(s)
    reads = s.provider._get_identity_client.return_value.user_assigned_identities.get.call_args_list
    assert [read.kwargs["resource_name"] for read in reads].count(s.job) == 2
    assert s.provider.preflight(s.profile, s.new_image, s.refs) == s.identity
    assert list(s.app().identity.user_assigned_identities) == [s.identity]
    [(_, template, _)] = s.fake.starts
    assert [v.name for v in template.containers[0].env if v.secret_ref] == [
        "DATABASE_URL", "CATALOG_URL"
    ]


async def test_dedicated_job_gets_only_selected_keys_even_when_versions_are_shared(separate):
    s = separate
    s.profile.secrets["APP_ALIAS"] = "db-url"
    s.refs["APP_ALIAS"] = s.refs["DATABASE_URL"]
    s.profile.secrets["APP_TOKEN"] = "app-token"
    s.refs["APP_TOKEN"] = VersionedSecretRef(SecretStoreKind.KEY_VAULT, "app-token", "b" * 32)
    before = dict(s.refs)
    await _check(s)
    await _run(s)
    [(_, template, _)] = s.fake.starts
    assert [v.name for v in template.containers[0].env if v.secret_ref] == ["DATABASE_URL"]
    assert s.refs == before
    assert s.provider.preflight(s.profile, s.new_image, s.refs) == s.identity


@pytest.mark.parametrize("keys", [
    None, False, "DATABASE_URL", {"DATABASE_URL": True}, ["DATABASE_URL", "DATABASE_URL"],
    ["UNKNOWN"], ["DATABASE_URL "], [None], [[]], [""],
])
async def test_dedicated_job_rejects_invalid_selection_before_intent(separate, keys):
    separate.profile.job_secret_keys = keys
    with pytest.raises(DeployManagerError, match="job_secret_keys"):
        await _check(separate)
    recorder = Recorder()
    with pytest.raises(JobSubmitError) as refused:
        await _run(separate, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert not recorder.intents and not separate.fake.starts and not _job_writes(separate)


async def test_dedicated_selection_cannot_be_ignored_by_shared_job(seeded):
    seeded.profile.job_secret_keys = []
    with pytest.raises(DeployManagerError, match="job_secret_keys"):
        await _check(seeded)


@pytest.mark.parametrize("value", [
    "", False, 123, "wrong-shape", "${JOB_ID}", SeededRelease.identity.upper(),
    SeededRelease.identity + "/suffix", SeededRelease.identity + "-${JOB_ID}",
])
async def test_invalid_dedicated_binding_never_uses_the_shared_identity(seeded, value):
    seeded.profile.job_managed_identity = value
    with pytest.raises(DeployManagerError, match="job_managed_identity must name"):
        await _check(seeded)
    assert not any(call.startswith("jobs.") for call, _ in seeded.fake.calls)


@pytest.mark.parametrize("declared", [
    {}, {"DATABASE_URL": "another-name"}, {"DATABASE_URL": "db-url:" + "b" * 32},
])
async def test_dedicated_job_cannot_substitute_pins_from_another_profile(separate, declared):
    separate.profile.secrets = declared
    with pytest.raises(DeployManagerError, match=r"\[secrets\]"):
        await _check(separate)


async def test_dedicated_job_with_no_secrets_still_rejects_surplus_references(separate):
    separate.profile.secrets = {}
    separate.refs = {}
    separate.profile.job_secret_keys = []
    with pytest.raises(DeployManagerError, match="exactly its pinned"):
        await _check(separate)
    separate.job_resource().configuration.secrets.clear()
    await _check(separate)


async def test_dedicated_job_rejects_one_secret_name_bound_to_two_pins(separate):
    separate.profile.job_secret_keys.append("SECOND")
    separate.profile.secrets["SECOND"] = "db-url:" + "b" * 32
    separate.refs["SECOND"] = VersionedSecretRef(SecretStoreKind.KEY_VAULT, "db-url", "b" * 32)
    secrets = separate.job_resource().configuration.secrets
    another = separate.job_secret(version="b" * 32, identity=separate.profile.job_managed_identity)
    secrets.append(another)
    await _check(separate)
    another.name = secrets[0].name
    with pytest.raises(DeployManagerError, match="exactly its pinned"):
        await _check(separate)


@pytest.mark.parametrize("drift", [
    "second-identity", "wrong-identity", "system-assigned", "system-principal",
    "missing-principal", "stale-principal", "invalid-principal", "zero-principal",
    "false-principal", "wrong-resource", "wrong-job",
    "pull-as-app", "extra-pull", "username", "password", "read-as-app", "different-version",
    "extra-secret", "inline-secret", "missing-secret", "duplicate-secret", "unnamed-secret",
])
async def test_dedicated_job_rejects_drift_before_check_and_intent(separate, drift):
    s = separate
    await _check(s)
    job = s.job_resource()
    bindings = job.identity.user_assigned_identities
    [binding] = bindings.values()
    [registry] = job.configuration.registries
    secrets = job.configuration.secrets
    [secret] = secrets
    authority = s.provider._get_identity_client.return_value.user_assigned_identities.get.return_value
    match drift:
        case "second-identity":
            bindings[s.identity] = binding
        case "wrong-identity":
            job.identity.user_assigned_identities = {s.identity: binding}
        case "system-assigned":
            job.identity.type = "SystemAssigned, UserAssigned"
        case "system-principal":
            job.identity.principal_id = authority.principal_id
        case "missing-principal":
            binding.principal_id = None
        case "stale-principal":
            authority.principal_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        case "invalid-principal":
            binding.principal_id = authority.principal_id = "invalid"
        case "zero-principal":
            binding.principal_id = authority.principal_id = "00000000-0000-0000-0000-000000000000"
        case "false-principal":
            binding.principal_id = authority.principal_id = False
        case "wrong-resource":
            authority.id = s.identity
        case "wrong-job":
            job.name = "sample-other-migrate"
        case "pull-as-app":
            registry.identity = s.identity
        case "extra-pull":
            job.configuration.registries.append(RegistryCredentials(server=s.registry, identity=s.identity))
        case "username":
            registry.username = "unexpected"
        case "password":
            registry.password_secret_ref = "password"
        case "read-as-app":
            secret.identity = s.identity
        case "different-version":
            secret.key_vault_url = secret.key_vault_url.replace(s.version, "b" * 32)
        case "extra-secret":
            secrets.append(s.job_secret(version="b" * 32, identity=s.profile.job_managed_identity))
        case "inline-secret":
            secret.value = "test-only"
        case "missing-secret":
            secrets.clear()
        case "duplicate-secret":
            secrets.append(secret)
        case "unnamed-secret":
            secret.name = None
        case _:
            raise AssertionError(drift)
    recorder = Recorder()
    with pytest.raises(DeployManagerError):
        await _check(s)
    with pytest.raises(JobSubmitError) as refused:
        await _run(s, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert not recorder.intents and not s.fake.starts and not _job_writes(s)


def _job_writes(seeded: SeededRelease) -> List[str]:
    return [call for call, _ in seeded.fake.calls
            if call.startswith("jobs.") and call != "jobs.get"]


# ---------------------------------------------------------------------------
# The execution it starts
# ---------------------------------------------------------------------------


async def test_the_execution_runs_the_image_command_pinned_secrets_and_release_label(seeded):
    execution = await _run(seeded)

    assert execution == JobExecutionId(seeded.job, "frinz-migrate-00001")
    [(job, template, kwargs)] = seeded.fake.starts
    assert job == seeded.job
    assert kwargs["polling"] is False
    assert template.init_containers == []
    [container] = template.containers
    assert container.name == seeded.job
    assert container.image == str(seeded.new_image)
    assert (container.command, container.args) == (COMMAND, [])
    assert [(v.name, v.value, v.secret_ref) for v in container.env] == [
        ("MIGRATE_MODE", "upgrade", None),
        ("DATABASE_URL", None, f"db-url-{seeded.version}"),
        (RELEASE_ID_ENV, seeded.release, None),
    ]
    assert container.resources.cpu == 0.5 and container.resources.memory == "1Gi"
    # The job resource itself is never created or changed.
    assert _job_writes(seeded) == ["jobs.begin_start"]


async def test_a_start_answered_without_a_name_is_read_back_by_its_label(seeded):
    seeded.fake.answer_start_without_name = True
    recorder = Recorder()
    execution = await _run(seeded, recorder)
    assert execution == JobExecutionId(seeded.job, "frinz-migrate-00001")
    assert len(seeded.fake.starts) == 1


async def test_a_nameless_start_whose_execution_is_not_listed_is_at_or_after_submit(seeded):
    seeded.fake.answer_start_without_name = True
    seeded.fake.jobs_executions.list = lambda **kwargs: iter([])
    with pytest.raises(JobSubmitError, match="0 execution\\(s\\) carry the release id") as raised:
        await _run(seeded)
    assert raised.value.phase is JobSubmissionPhase.AT_OR_AFTER_SUBMIT
    assert len(seeded.fake.starts) == 1


async def test_a_nameless_start_whose_listing_fails_is_at_or_after_submit(seeded):
    seeded.fake.answer_start_without_name = True
    seeded.fake.fail("jobs_executions.list", HttpResponseError("503"))
    with pytest.raises(JobSubmitError) as raised:
        await _run(seeded)
    assert raised.value.phase is JobSubmissionPhase.AT_OR_AFTER_SUBMIT
    assert raised.value.intent == SubmitIntent(seeded.release, seeded.job)
    assert len(seeded.fake.starts) == 1


@pytest.mark.parametrize(
    "error",
    [
        HttpResponseError("409 conflict"),
        ServiceRequestError("could not connect"),
        ServiceResponseError("connection reset"),
        DeserializationError("unreadable answer"),
    ],
    ids=["rejected", "unsent", "unanswered", "unreadable"],
)
async def test_any_start_failure_is_at_or_after_submit_and_never_retried(seeded, error):
    """The start was sent, or may have been: only a read-back can tell."""
    seeded.fake.fail("jobs.begin_start:after", error)
    with pytest.raises(JobSubmitError) as raised:
        await _run(seeded)
    assert raised.value.phase is JobSubmissionPhase.AT_OR_AFTER_SUBMIT
    assert raised.value.__cause__ is error
    assert len(seeded.fake.starts) == 1


async def test_a_start_naming_no_exact_execution_is_at_or_after_submit(seeded):
    from azure.mgmt.appcontainers.models import JobExecutionBase

    from tests.shared.fake_container_apps import _Poller

    seeded.fake.jobs_operations.begin_start = lambda **kwargs: _Poller(
        JobExecutionBase(name="latest")
    )
    with pytest.raises(JobSubmitError, match="named the execution 'latest'") as raised:
        await _run(seeded)
    assert raised.value.phase is JobSubmissionPhase.AT_OR_AFTER_SUBMIT


# ---------------------------------------------------------------------------
# The job is checked, never created or changed (X5)
# ---------------------------------------------------------------------------


def _shape(**configuration: Any) -> Callable[[SeededRelease], None]:
    def change(seeded: SeededRelease) -> None:
        job = seeded.job_resource()
        for name, value in configuration.items():
            if name in ("parallelism", "replica_completion_count"):
                setattr(job.configuration.manual_trigger_config, name, value)
            else:
                setattr(job.configuration, name, value)

    return change


def _other_environment(seeded: SeededRelease) -> None:
    seeded.job_resource().environment_id = seeded.environment.replace("frinz-env", "other")


def _no_identity(seeded: SeededRelease) -> None:
    seeded.job_resource().identity.user_assigned_identities = {}


def _pulls_with_a_password(seeded: SeededRelease) -> None:
    seeded.job_resource().configuration.registries = [
        RegistryCredentials(server=seeded.registry, username="u", password_secret_ref="p")
    ]


def _two_containers(seeded: SeededRelease) -> None:
    job = seeded.job_resource()
    job.template.containers = job.template.containers * 2


def _an_init_container(seeded: SeededRelease) -> None:
    job = seeded.job_resource()
    job.template.init_containers = list(job.template.containers)


def _other_secret_version(seeded: SeededRelease) -> None:
    seeded.job_resource().configuration.secrets = [seeded.job_secret(version="b" * 32)]


def _secret_read_as_another_identity(seeded: SeededRelease) -> None:
    seeded.job_resource().configuration.secrets = [
        seeded.job_secret(identity=seeded.identity.replace("frinz-runtime", "other"))
    ]


def _no_configuration(seeded: SeededRelease) -> None:
    seeded.job_resource().configuration = None


def _no_template(seeded: SeededRelease) -> None:
    seeded.job_resource().template = None


def _missing(seeded: SeededRelease) -> None:
    del seeded.fake.jobs[seeded.job]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_missing, "does not exist .* never created"),
        (_no_configuration, "reports no configuration"),
        (_no_template, "reports no template"),
        (_other_environment, "is not in managed_environment"),
        (_shape(trigger_type="Schedule"), "triggered by Schedule, not manually"),
        (_shape(trigger_type=None), "triggered by None, not manually"),
        (_shape(parallelism=2), "parallelism=2"),
        (_shape(replica_completion_count=2), "replica completion count 2"),
        (_shape(manual_trigger_config=None), "parallelism=None"),
        (_shape(replica_retry_limit=1), "retries a failed replica 1 time"),
        (_shape(replica_retry_limit=None), "retries a failed replica None time"),
        (_shape(replica_timeout=None), "replicaTimeout=None"),
        (_shape(replica_timeout=0), "replicaTimeout=0"),
        (_shape(replica_timeout=3601), "replicaTimeout=3601s"),
        (_no_identity, "is not assigned managed identity"),
        (_pulls_with_a_password, "does not pull from frinzacr.azurecr.io as"),
        (_two_containers, "defines 2 container"),
        (_an_init_container, "1 init container"),
        (_other_secret_version, "has no secret referencing .*/db-url/a{32}"),
        (_secret_read_as_another_identity, "has no secret referencing"),
    ],
    ids=lambda value: getattr(value, "__name__", None) if callable(value) else None,
)
async def test_a_job_unfit_for_a_release_is_refused_before_the_intent(seeded, change, message):
    change(seeded)
    recorder = Recorder()
    with pytest.raises(JobSubmitError, match=message) as refused:
        await _run(seeded, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert refused.value.intent is None
    assert recorder.intents == []
    assert seeded.fake.starts == []
    assert _job_writes(seeded) == []


async def test_a_replica_timeout_equal_to_the_release_timeout_is_accepted(seeded):
    seeded.job_resource().configuration.replica_timeout = 3600
    await _run(seeded)
    assert len(seeded.fake.starts) == 1


async def test_an_unreadable_job_is_refused_before_the_intent(seeded):
    seeded.fake.fail("jobs.get", HttpResponseError("403 forbidden"))
    recorder = Recorder()
    with pytest.raises(JobSubmitError, match="could not read Container Apps job") as refused:
        await _run(seeded, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert recorder.intents == [] and seeded.fake.starts == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (dict(env={RELEASE_ID_ENV: "x"}), "is set by run_job"),
        (dict(env={"DATABASE_URL": "postgres://inline"}), "DATABASE_URL is set both"),
        (dict(command="python -m frinz.migrate"), "command must be a non-empty sequence"),
        (dict(command=[]), "command must be a non-empty sequence"),
        (dict(env={"N": 1}), "env must map str to str"),
        (dict(timeout=3600), "timeout must be a positive timedelta"),
        (dict(timeout=timedelta(0)), "timeout must be a positive timedelta"),
        (dict(release_id="rel 1"), "release"),
        (dict(job="Frinz_Migrate"), ""),
        (
            dict(secret_refs={
                "DATABASE_URL": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "db-url", "3")
            }),
            "",
        ),
    ],
)
async def test_a_request_it_cannot_run_is_refused_before_azure(seeded, overrides, message):
    recorder = Recorder()
    with pytest.raises(JobSubmitError, match=message or None) as refused:
        await _run(seeded, recorder, **overrides)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert recorder.intents == [] and seeded.fake.starts == []


async def test_without_the_sdk_nothing_is_submitted(seeded, monkeypatch):
    seeded.provider._client = None
    monkeypatch.setitem(__import__("sys").modules, "azure.mgmt.appcontainers", None)
    recorder = Recorder()
    with pytest.raises(JobSubmitError) as refused:
        await _run(seeded, recorder)
    assert refused.value.phase is JobSubmissionPhase.NOT_SUBMITTED
    assert recorder.intents == []


# ---------------------------------------------------------------------------
# find_job_executions and job_outcome
# ---------------------------------------------------------------------------


async def test_executions_listed_without_a_template_are_read_by_id(seeded):
    execution = await _run(seeded)
    seeded.fake.list_executions_without_template = True
    assert await seeded.provider.find_job_executions(seeded.job, seeded.release) == (execution,)
    assert ("job_execution", {"job_execution_name": execution.name}) in seeded.fake.calls


async def test_an_execution_whose_label_cannot_be_read_raises(seeded):
    await _run(seeded)
    seeded.fake.list_executions_without_template = True
    seeded.fake.fail("job_execution", HttpResponseError("503"))
    with pytest.raises(DeployManagerError, match="^find_job_executions failed: could not read"):
        await seeded.provider.find_job_executions(seeded.job, seeded.release)


async def test_an_execution_gone_before_its_label_was_read_raises(seeded):
    execution = await _run(seeded)
    seeded.fake.list_executions_without_template = True
    executions = seeded.fake.jobs_executions
    listing = executions.list

    def list_then_prune(**kwargs: Any):
        listed = list(listing(**kwargs))
        seeded.fake.forget_execution(seeded.job, execution.name)
        return iter(listed)

    executions.list = list_then_prune
    with pytest.raises(DeployManagerError, match="reports no template"):
        await seeded.provider.find_job_executions(seeded.job, seeded.release)


@pytest.mark.parametrize("release_id", ["", "rel 1", None, "x" * 129])
async def test_find_refuses_a_release_id_that_could_match_loosely(seeded, release_id):
    with pytest.raises((DeployManagerError, TypeError)):
        await seeded.provider.find_job_executions(seeded.job, release_id)
    assert seeded.fake.calls == []


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        ("Succeeded", JobOutcome.SUCCEEDED),
        ("succeeded", JobOutcome.SUCCEEDED),
        ("Failed", JobOutcome.FAILED),
        ("Stopped", JobOutcome.CANCELLED),
        ("Running", JobOutcome.RUNNING),
        ("Processing", JobOutcome.RUNNING),
        ("Degraded", JobOutcome.UNKNOWN),
        ("Unknown", JobOutcome.UNKNOWN),
        ("", JobOutcome.UNKNOWN),
        (None, JobOutcome.UNKNOWN),
    ],
)
async def test_outcomes_map_and_anything_unrecognised_is_unknown(seeded, status, outcome):
    execution = await _run(seeded)
    seeded.fake.set_execution_status(seeded.job, execution.name, status)
    found = await seeded.provider.job_outcome(execution)
    assert found is outcome
    assert found.succeeded is (outcome is JobOutcome.SUCCEEDED)


async def test_an_answer_for_another_execution_raises(seeded):
    execution = await _run(seeded)
    seeded.fake.add_execution(seeded.job, "frinz-migrate-99999", release_id=None)
    job_execution = seeded.fake.job_execution
    seeded.provider._client.job_execution = lambda **kwargs: job_execution(
        **{**kwargs, "job_execution_name": "frinz-migrate-99999"}
    )
    with pytest.raises(DeployManagerError, match="answered a read of job execution"):
        await seeded.provider.job_outcome(execution)


async def test_an_outcome_is_read_by_exact_id_only(seeded):
    with pytest.raises(TypeError, match="must be a JobExecutionId"):
        await seeded.provider.job_outcome("frinz-migrate-00001")
