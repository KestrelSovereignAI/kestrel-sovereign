"""Golden tests: what the Cloud Run deploy provider returns and raises today.

#4474 is part L1(a) of #4412. The provider-neutral refactor (#4475, L1(b))
and the shared result/exception policy (#4476, L1(c)) must keep every test
here passing. A later PR that changes one of these values must say so and
justify it.

#4412 L2 changed the deploy call's inputs, on purpose: ``image`` is an
``ImageDigestRef`` (a tag is refused at the type boundary, X2) and
``secrets`` carries one pinned ``VersionedSecretRef`` per ``[secrets]``
entry (refs only, never values; rv-4412-1 item 2). The container image is
the digest reference, each secret selector names one numeric version, and
a string reference or an undeclared secret is refused before any client
call. Every result, warning and error message below is unchanged.

Each test pins a full result: the complete dict, list or string returned,
or the exception type and its complete message. Key-presence checks are not
enough, because an added, dropped or renamed key is exactly the change a
refactor can make without noticing.

The Google Cloud client classes are replaced where the provider imports them
from (``google.cloud.run_v2.ServicesClient``, ``google.cloud.logging.Client``),
with autospecs, so a call the real SDK would reject fails here too. Requests
and responses are real SDK types. No test reaches the network, gcloud or
Cloud Run, and credential discovery is pointed at an empty temp path.
"""

from __future__ import annotations

import importlib.abc
import sys
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import create_autospec, patch

import httpx
import pytest

pytest.importorskip("google.cloud.run_v2", reason="google-cloud-run not installed (cloud extras)")

from google.api_core.exceptions import (
    FailedPrecondition,
    InvalidArgument,
    NotFound,
    PermissionDenied,
    ServiceUnavailable,
)
from google.api_core.operation import Operation
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.logging_v2.entries import StructEntry, TextEntry
from google.cloud.run_v2 import Service
from google.cloud.run_v2.types import (
    Condition,
    Container,
    ContainerPort,
    EnvVar,
    EnvVarSource,
    ResourceRequirements,
    RevisionScaling,
    RevisionTemplate,
    SecretKeySelector,
    TrafficTarget,
    TrafficTargetAllocationType,
    TrafficTargetStatus,
)
from google.iam.v1 import iam_policy_pb2, policy_pb2

from kestrel_sovereign.features.deploy.contract import (
    ImageDigestRef,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.models import (
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider
from tests.shared.environment_guard import unset_environment

PROJECT = "test-project"
REGION = "us-central1"
SERVICE = "kestrel-dev"
PARENT = f"projects/{PROJECT}/locations/{REGION}"
SERVICE_PATH = f"{PARENT}/services/{SERVICE}"
EVERY_LOCATION = f"projects/{PROJECT}/locations/-"
IMAGE = ImageDigestRef("gcr.io/test-project/kestrel", "sha256:" + "a" * 64)
IMAGE_TEXT = f"gcr.io/test-project/kestrel@sha256:{'a' * 64}"
REFS = {
    "OPENAI_API_KEY": VersionedSecretRef(
        SecretStoreKind.SECRET_MANAGER, "kestrel-openai-key", "5"
    ),
    "KESTREL_API_KEY": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "kestrel-api-key", "3"),
}
SERVICE_URL = "https://kestrel-dev-abc123-uc.a.run.app"
READY_REVISION = f"{SERVICE_PATH}/revisions/kestrel-dev-00001-abc"
CREATED_REVISION = f"{SERVICE_PATH}/revisions/kestrel-dev-00002-xyz"

NO_RUN_SDK = "google-cloud-run not installed. Run: pip install google-cloud-run"
NO_LOGGING_SDK = "google-cloud-logging not installed. Run: pip install google-cloud-logging"
NO_CREDENTIALS = "Your default credentials were not found."
LAZY_IMPORT = "No module named 'grpc'"
IAM_FAILED = (
    "allUsers/run.invoker could not be granted ({}); the service may reject "
    "public traffic until you run `gcloud run services add-iam-policy-binding`"
)
IAM_NOT_INSTALLED = (
    "allUsers/run.invoker was not granted (google.iam.v1 is not installed); "
    "the service may reject public traffic"
)
LOG_FILTER = (
    'resource.type="cloud_run_revision" '
    f'resource.labels.service_name="{SERVICE}"'
)


# ---------------------------------------------------------------------------
# Fixtures and builders
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolate_credential_discovery(monkeypatch, tmp_path):
    """Construct providers without reading the operator's GCP credentials."""
    unset_environment(
        monkeypatch,
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GCP_SERVICE_ACCOUNT_KEY",
        "GCP_PROJECT_ID",
    )
    monkeypatch.setattr(
        "kestrel_sovereign.features.deploy._gcp_auth._project_local_creds_path",
        lambda: tmp_path / "absent-service-account.json",
    )


@pytest.fixture
def services_client_class():
    with patch("google.cloud.run_v2.ServicesClient", autospec=True) as client_class:
        yield client_class


@pytest.fixture
def services(services_client_class):
    """The Cloud Run services client the provider constructs."""
    return services_client_class.return_value


@pytest.fixture
def logging_client_class():
    with patch("google.cloud.logging.Client", autospec=True) as client_class:
        yield client_class


@pytest.fixture
def cloud_logging(logging_client_class):
    """The Cloud Logging client the provider constructs."""
    return logging_client_class.return_value


class _NotInstalled(importlib.abc.MetaPathFinder):
    """Finds nothing for a distribution's packages, as when it is not installed.

    The import system raises exactly this when no finder has a spec, so
    ``import pkg``, ``from pkg import X`` and ``from parent import pkg`` fail
    with the same error and message an uninstalled package produces.
    """

    def __init__(self, packages: tuple[str, ...]) -> None:
        self._packages = packages

    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(f"{p}.") for p in self._packages):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


def _uninstall(monkeypatch, *packages: str) -> None:
    """Make the provider see ``packages`` as not installed, for one test.

    ``sys.modules`` and the parent package still hold what this module
    imported, and either would satisfy an import a missing package cannot.
    Both are removed, and the finder refuses every fresh import; monkeypatch
    puts the original module objects back, so nothing is re-imported.
    """
    for package in packages:
        for name in [n for n in sys.modules if n == package or n.startswith(f"{package}.")]:
            monkeypatch.delitem(sys.modules, name)
        parent, _, child = package.rpartition(".")
        monkeypatch.delattr(sys.modules[parent], child, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NotInstalled(packages), *sys.meta_path])


@pytest.fixture
def run_sdk_not_importable(monkeypatch, services_client_class):
    """google-cloud-run is not installed, as when the cloud extra is absent."""
    _uninstall(monkeypatch, "google.cloud.run", "google.cloud.run_v2")


@pytest.fixture
def logging_sdk_not_importable(monkeypatch, logging_client_class):
    """google-cloud-logging is not installed."""
    _uninstall(monkeypatch, "google.cloud.logging", "google.cloud.logging_v2")


@pytest.fixture
def provider():
    return CloudRunProvider(project_id=PROJECT)


def _profile(**overrides) -> DeploymentProfile:
    return replace(
        DeploymentProfile(
            provider=DeployProviderType.CLOUD_RUN,
            service_name=SERVICE,
            region=REGION,
            min_instances=0,
            max_instances=1,
            memory="2Gi",
            cpu=2,
            port=8080,
            timeout=300,
            concurrency=80,
            persistence_mode="ephemeral_demo",
            env_vars={
                "KESTREL_ENV": "development",
                "KESTREL_DB_BACKEND": "sqlite",
                "KESTREL_DEPLOYMENT_PERSISTENCE": "ephemeral_demo",
            },
            secrets={
                "OPENAI_API_KEY": "kestrel-openai-key",
                "KESTREL_API_KEY": "kestrel-api-key:3",
            },
        ),
        **overrides,
    )


def _secret_env(name: str, secret: str, version: str) -> EnvVar:
    return EnvVar(
        name=name,
        value_source=EnvVarSource(
            secret_key_ref=SecretKeySelector(secret=secret, version=version)
        ),
    )


PROFILE_ENV = [
    EnvVar(name="KESTREL_ENV", value="development"),
    EnvVar(name="KESTREL_DB_BACKEND", value="sqlite"),
    EnvVar(name="KESTREL_DEPLOYMENT_PERSISTENCE", value="ephemeral_demo"),
    _secret_env("OPENAI_API_KEY", "kestrel-openai-key", "5"),
    _secret_env("KESTREL_API_KEY", "kestrel-api-key", "3"),
]


def _managed_template(env, **template) -> RevisionTemplate:
    """The revision template a fresh create sends for ``_profile()``."""
    return RevisionTemplate(
        containers=[
            Container(
                image=IMAGE_TEXT,
                ports=[ContainerPort(container_port=8080)],
                env=env,
                resources=ResourceRequirements(limits={"memory": "2Gi", "cpu": "2"}),
            )
        ],
        scaling=RevisionScaling(min_instance_count=0, max_instance_count=1),
        timeout="300s",
        max_instance_request_concurrency=80,
        **template,
    )


def _operation(result: Service | None = None, error: BaseException | None = None):
    operation = create_autospec(Operation, instance=True)
    if error is not None:
        operation.result.side_effect = error
    else:
        operation.result.return_value = result
    return operation


def _deployed(**fields) -> Service:
    """The service a completed create/update operation returns."""
    return Service(
        **{
            "name": SERVICE_PATH,
            "uri": SERVICE_URL,
            "latest_ready_revision": READY_REVISION,
            "latest_created_revision": READY_REVISION,
            **fields,
        }
    )


def _listed(
    name: str = SERVICE,
    region: str = REGION,
    *,
    ready: Condition.State | None = Condition.State.CONDITION_SUCCEEDED,
    **fields,
) -> Service:
    """A service as ``list_services`` returns it."""
    conditions = [] if ready is None else [Condition(type_="Ready", state=ready)]
    return Service(
        name=f"projects/{PROJECT}/locations/{region}/services/{name}",
        conditions=conditions,
        **fields,
    )


def _invoker_binding() -> policy_pb2.Binding:
    return policy_pb2.Binding(role="roles/run.invoker", members=["allUsers"])


def _raising_pager(*items, error: BaseException):
    """A factory for a ``list_*`` result whose next page fails after ``items``."""

    def pages():
        yield from items
        raise error

    return pages


def _serve_listing(method, listing) -> None:
    """Make ``method`` raise ``listing`` if it is an error, else return its pages."""
    if isinstance(listing, BaseException):
        method.side_effect = listing
    else:
        method.return_value = listing()


# ---------------------------------------------------------------------------
# deploy
# ---------------------------------------------------------------------------


class TestDeploy:
    async def test_create_sends_the_managed_spec_and_grants_public_invoke(
        self, provider, services_client_class, services
    ):
        services.get_service.side_effect = NotFound("service absent")
        operation = _operation(_deployed())
        services.create_service.return_value = operation
        services.get_iam_policy.return_value = policy_pb2.Policy()

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
        )

        assert result == {
            "service_url": SERVICE_URL,
            "revision": READY_REVISION,
            "status": "active",
            "operation": "create",
            "warnings": [],
        }
        services_client_class.assert_called_once_with()
        services.get_service.assert_called_once_with(name=SERVICE_PATH)
        services.create_service.assert_called_once_with(
            parent=PARENT,
            service=Service(name=SERVICE, template=_managed_template(PROFILE_ENV)),
            service_id=SERVICE,
        )
        services.update_service.assert_not_called()
        operation.result.assert_called_once_with(timeout=600)
        services.get_iam_policy.assert_called_once_with(
            request=iam_policy_pb2.GetIamPolicyRequest(resource=SERVICE_PATH)
        )
        services.set_iam_policy.assert_called_once_with(
            request=iam_policy_pb2.SetIamPolicyRequest(
                resource=SERVICE_PATH,
                policy=policy_pb2.Policy(bindings=[_invoker_binding()]),
            )
        )

    async def test_update_rewrites_only_managed_fields_of_the_fetched_service(
        self, provider, services
    ):
        unmanaged = dict(
            name=SERVICE_PATH,
            uri=SERVICE_URL,
            labels={"team": "platform"},
            traffic=[
                TrafficTarget(
                    type_=TrafficTargetAllocationType.TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST,
                    percent=100,
                )
            ],
        )
        existing = Service(
            template=RevisionTemplate(
                revision="kestrel-dev-00001-abc",
                service_account="runtime@test-project.iam.gserviceaccount.com",
                containers=[
                    Container(
                        name="ingress",
                        image="gcr.io/test-project/kestrel:v1.2.2",
                        ports=[ContainerPort(name="http1", container_port=8080)],
                        env=[EnvVar(name="STALE", value="dropped")],
                        resources=ResourceRequirements(
                            limits={"cpu": "1", "memory": "1Gi", "nvidia.com/gpu": "1"},
                            cpu_idle=True,
                        ),
                    )
                ],
                scaling=RevisionScaling(min_instance_count=1, max_instance_count=5),
                timeout="60s",
                max_instance_request_concurrency=10,
            ),
            **unmanaged,
        )
        services.get_service.return_value = existing
        operation = _operation(_deployed(latest_ready_revision=CREATED_REVISION))
        services.update_service.return_value = operation
        services.get_iam_policy.return_value = policy_pb2.Policy(bindings=[_invoker_binding()])

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
        )

        assert result == {
            "service_url": SERVICE_URL,
            "revision": CREATED_REVISION,
            "status": "active",
            "operation": "update",
            "warnings": [],
        }
        services.get_service.assert_called_once_with(name=SERVICE_PATH)
        services.update_service.assert_called_once_with(
            service=Service(
                template=RevisionTemplate(
                    service_account="runtime@test-project.iam.gserviceaccount.com",
                    containers=[
                        Container(
                            name="ingress",
                            image=IMAGE_TEXT,
                            ports=[ContainerPort(name="http1", container_port=8080)],
                            env=PROFILE_ENV,
                            resources=ResourceRequirements(
                                limits={"cpu": "2", "memory": "2Gi", "nvidia.com/gpu": "1"},
                                cpu_idle=True,
                            ),
                        )
                    ],
                    scaling=RevisionScaling(min_instance_count=0, max_instance_count=1),
                    timeout="300s",
                    max_instance_request_concurrency=80,
                ),
                **unmanaged,
            )
        )
        services.create_service.assert_not_called()
        operation.result.assert_called_once_with(timeout=600)
        services.set_iam_policy.assert_not_called()

    async def test_call_overrides_merge_over_the_profile_and_refs_mount_pinned_versions(
        self, provider, services
    ):
        """Env overrides keep the profile's key order; each ref mounts its exact version."""
        services.get_service.side_effect = NotFound("service absent")
        services.create_service.return_value = _operation(_deployed())
        services.get_iam_policy.return_value = policy_pb2.Policy(bindings=[_invoker_binding()])
        extra = VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "bare-secret", "2")

        await provider.deploy(
            image=IMAGE,
            service_name=SERVICE,
            profile=_profile(),
            env_vars={"KESTREL_ENV": "staging", "EXTRA_FLAG": "1"},
            secrets={**REFS, "BARE_REF": extra},
        )

        sent = services.create_service.call_args.kwargs["service"]
        assert list(sent.template.containers[0].env) == [
            EnvVar(name="KESTREL_ENV", value="staging"),
            EnvVar(name="KESTREL_DB_BACKEND", value="sqlite"),
            EnvVar(name="KESTREL_DEPLOYMENT_PERSISTENCE", value="ephemeral_demo"),
            EnvVar(name="EXTRA_FLAG", value="1"),
            _secret_env("OPENAI_API_KEY", "kestrel-openai-key", "5"),
            _secret_env("KESTREL_API_KEY", "kestrel-api-key", "3"),
            _secret_env("BARE_REF", "bare-secret", "2"),
        ]

    @pytest.mark.parametrize(
        ("image", "secrets", "error", "message"),
        [
            pytest.param(
                IMAGE_TEXT,
                REFS,
                TypeError,
                "image must be an ImageDigestRef (repository@sha256:<64 lowercase hex>), not str",
                id="image-string",
            ),
            pytest.param(
                IMAGE,
                {**REFS, "OPENAI_API_KEY": "kestrel-openai-key:5"},
                TypeError,
                "secret 'OPENAI_API_KEY' must be a VersionedSecretRef, not str; "
                "a deploy takes references, never values",
                id="secret-string",
            ),
            pytest.param(
                IMAGE,
                {"KESTREL_API_KEY": REFS["KESTREL_API_KEY"]},
                DeployManagerError,
                "no pinned reference was passed for declared secrets OPENAI_API_KEY; "
                "resolve them through the backend's secret store before deploying",
                id="declared-secret-missing",
            ),
            pytest.param(
                IMAGE,
                None,
                DeployManagerError,
                "no pinned reference was passed for declared secrets KESTREL_API_KEY, "
                "OPENAI_API_KEY; resolve them through the backend's secret store before "
                "deploying",
                id="no-refs",
            ),
        ],
    )
    async def test_non_refs_are_refused_before_any_client_call(
        self, provider, services_client_class, image, secrets, error, message
    ):
        with pytest.raises(error) as raised:
            await provider.deploy(
                image=image, service_name=SERVICE, profile=_profile(), secrets=secrets
            )

        assert type(raised.value) is error
        assert str(raised.value) == message
        services_client_class.assert_not_called()

    @pytest.mark.parametrize(
        ("latest_created", "traffic", "revision", "serves_created"),
        [
            pytest.param(
                CREATED_REVISION,
                [TrafficTargetStatus(revision="kestrel-dev-00002-xyz", percent=100)],
                "kestrel-dev-00002-xyz",
                True,
                id="all-traffic-on-created",
            ),
            pytest.param(
                CREATED_REVISION,
                [
                    TrafficTargetStatus(revision="kestrel-dev-00002-xyz", percent=100),
                    TrafficTargetStatus(revision="kestrel-dev-00001-abc", percent=0, tag="old"),
                ],
                "kestrel-dev-00002-xyz",
                True,
                id="zero-percent-tag-ignored",
            ),
            pytest.param(
                CREATED_REVISION,
                [TrafficTargetStatus(revision="kestrel-dev-00001-abc", percent=100)],
                "kestrel-dev-00002-xyz",
                False,
                id="traffic-pinned-to-older",
            ),
            pytest.param(
                CREATED_REVISION,
                [
                    TrafficTargetStatus(revision="kestrel-dev-00002-xyz", percent=50),
                    TrafficTargetStatus(revision="kestrel-dev-00001-abc", percent=50),
                ],
                "kestrel-dev-00002-xyz",
                False,
                id="split-traffic",
            ),
            pytest.param(
                CREATED_REVISION,
                [TrafficTargetStatus(revision="kestrel-dev-00002-xyz", percent=90)],
                "kestrel-dev-00002-xyz",
                False,
                id="sole-target-below-100-percent",
            ),
            pytest.param(
                "",
                [TrafficTargetStatus(revision="kestrel-dev-00001-abc", percent=100)],
                "",
                False,
                id="no-created-revision",
            ),
        ],
    )
    async def test_seeded_demo_reports_whether_the_created_revision_serves(
        self, provider, services, latest_created, traffic, revision, serves_created
    ):
        services.get_service.side_effect = NotFound("service absent")
        services.create_service.return_value = _operation(
            _deployed(latest_created_revision=latest_created, traffic_statuses=traffic)
        )
        services.get_iam_policy.return_value = policy_pb2.Policy(bindings=[_invoker_binding()])
        profile = _profile(
            env_vars={
                **_profile().env_vars,
                "KESTREL_DEMO_SEED_DATA_KEY_FILE": "/var/run/demo/key",
            }
        )

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=profile, secrets=REFS
        )

        assert result == {
            "service_url": SERVICE_URL,
            "revision": revision,
            "status": "active",
            "operation": "create",
            "warnings": [],
            "serves_created_revision": serves_created,
        }

    async def test_invoker_grant_keeps_existing_bindings_and_adds_a_new_one(
        self, provider, services
    ):
        """A run.invoker binding without allUsers is not reused: a second one is added."""
        services.get_service.side_effect = NotFound("service absent")
        services.create_service.return_value = _operation(_deployed())
        admin = policy_pb2.Binding(role="roles/run.admin", members=["user:ops@example.com"])
        private_invoker = policy_pb2.Binding(
            role="roles/run.invoker",
            members=["serviceAccount:caller@test-project.iam.gserviceaccount.com"],
        )
        services.get_iam_policy.return_value = policy_pb2.Policy(
            bindings=[admin, private_invoker], etag=b"policy-etag"
        )

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
        )

        assert result["warnings"] == []
        services.set_iam_policy.assert_called_once_with(
            request=iam_policy_pb2.SetIamPolicyRequest(
                resource=SERVICE_PATH,
                policy=policy_pb2.Policy(
                    bindings=[admin, private_invoker, _invoker_binding()],
                    etag=b"policy-etag",
                ),
            )
        )

    @pytest.mark.parametrize(
        ("failing_call", "error", "warning"),
        [
            pytest.param(
                "set_iam_policy",
                PermissionDenied("caller lacks run.services.setIamPolicy token=SECRET"),
                IAM_FAILED.format("PermissionDenied"),
                id="set-policy-denied",
            ),
            pytest.param(
                "get_iam_policy",
                ServiceUnavailable("iam backend down token=SECRET"),
                IAM_FAILED.format("ServiceUnavailable"),
                id="get-policy-unavailable",
            ),
        ],
    )
    async def test_invoker_grant_failure_is_a_warning_on_an_active_result(
        self, provider, services, failing_call, error, warning
    ):
        services.get_service.side_effect = NotFound("service absent")
        services.create_service.return_value = _operation(_deployed())
        services.get_iam_policy.return_value = policy_pb2.Policy()
        getattr(services, failing_call).side_effect = error

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
        )

        assert result == {
            "service_url": SERVICE_URL,
            "revision": READY_REVISION,
            "status": "active",
            "operation": "create",
            "warnings": [warning],
        }

    async def test_invoker_grant_without_the_iam_module_is_a_warning(
        self, provider, services, monkeypatch
    ):
        services.get_service.side_effect = NotFound("service absent")
        services.create_service.return_value = _operation(_deployed())
        monkeypatch.setitem(sys.modules, "google.iam.v1", None)

        result = await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
        )

        assert result == {
            "service_url": SERVICE_URL,
            "revision": READY_REVISION,
            "status": "active",
            "operation": "create",
            "warnings": [IAM_NOT_INSTALLED],
        }
        services.get_iam_policy.assert_not_called()
        services.set_iam_policy.assert_not_called()

    async def test_run_sdk_import_failure(
        self, provider, services_client_class, run_sdk_not_importable
    ):
        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(
                image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
            )

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Missing dependency: No module named 'google.cloud.run_v2'"
        services_client_class.assert_not_called()

    async def test_client_construction_failure(self, provider, services_client_class):
        services_client_class.side_effect = DefaultCredentialsError(NO_CREDENTIALS)

        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(
                image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
            )

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Deployment failed: {NO_CREDENTIALS}"

    @pytest.mark.parametrize(
        ("service_exists", "failing_call", "error", "message"),
        [
            pytest.param(
                None,
                "get_service",
                PermissionDenied("caller lacks run.services.get"),
                "Deployment failed: 403 caller lacks run.services.get",
                id="lookup-denied",
            ),
            pytest.param(
                False,
                "create_service",
                InvalidArgument("image not found"),
                "Deployment failed: 400 image not found",
                id="create-rejected",
            ),
            pytest.param(
                True,
                "update_service",
                ServiceUnavailable("Cloud Run API unavailable"),
                "Deployment failed: 503 Cloud Run API unavailable",
                id="update-unavailable",
            ),
            pytest.param(
                False,
                "operation.result",
                FailedPrecondition("revision kestrel-dev-00002-xyz is not ready"),
                "Deployment failed: 400 revision kestrel-dev-00002-xyz is not ready",
                id="operation-failed",
            ),
            pytest.param(
                True,
                "operation.result",
                TimeoutError("Operation did not complete within the designated timeout."),
                "Deployment failed: Operation did not complete within the designated timeout.",
                id="operation-timed-out",
            ),
            pytest.param(
                False,
                "create_service",
                ImportError(LAZY_IMPORT),
                f"Missing dependency: {LAZY_IMPORT}",
                id="lazy-sdk-import",
            ),
        ],
    )
    async def test_sdk_call_failure(
        self, provider, services, service_exists, failing_call, error, message
    ):
        if service_exists is None:
            services.get_service.side_effect = error
        elif service_exists:
            services.get_service.return_value = Service(
                name=SERVICE_PATH,
                template=RevisionTemplate(
                    containers=[Container(ports=[ContainerPort(container_port=8080)])]
                ),
            )
        else:
            services.get_service.side_effect = NotFound("service absent")
        mutation = "update_service" if service_exists else "create_service"
        if failing_call == "operation.result":
            getattr(services, mutation).return_value = _operation(error=error)
        elif failing_call != "get_service":
            getattr(services, failing_call).side_effect = error

        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(
                image=IMAGE, service_name=SERVICE, profile=_profile(), secrets=REFS
            )

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == message
        services.get_iam_policy.assert_not_called()
        services.set_iam_policy.assert_not_called()

    async def test_profile_refusal_happens_before_any_client_call(
        self, provider, services_client_class
    ):
        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(
                image=IMAGE,
                service_name=SERVICE,
                profile=_profile(persistence_mode="unspecified"),
                secrets=REFS,
            )

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == (
            "Deployment failed: Cloud Run profile must explicitly set "
            "persistence_mode to 'ephemeral_demo' or 'durable_sovereign'; "
            "local container identity/state is disposable"
        )
        services_client_class.assert_not_called()


# ---------------------------------------------------------------------------
# get_status
# ---------------------------------------------------------------------------


class TestGetStatus:
    async def test_active_service(self, provider, services_client_class, services):
        services.list_services.return_value = [
            _listed("other-app"),
            _listed("kestrel-dev-canary"),
            _listed(uri=SERVICE_URL, latest_ready_revision=READY_REVISION),
        ]

        assert await provider.get_status(SERVICE) == {
            "status": "active",
            "service_url": SERVICE_URL,
            "revision": READY_REVISION,
            "health": "healthy",
        }
        services_client_class.assert_called_once_with()
        services.list_services.assert_called_once_with(parent=EVERY_LOCATION)

    @pytest.mark.parametrize(
        "ready",
        [
            Condition.State.CONDITION_PENDING,
            Condition.State.CONDITION_RECONCILING,
            Condition.State.CONDITION_FAILED,
            Condition.State.STATE_UNSPECIFIED,
        ],
    )
    async def test_service_whose_ready_condition_has_not_succeeded(
        self, provider, services, ready
    ):
        services.list_services.return_value = [_listed(ready=ready, uri=SERVICE_URL)]

        assert await provider.get_status(SERVICE) == {
            "status": "deploying",
            "service_url": SERVICE_URL,
            "revision": "",
            "health": "unknown",
        }

    @pytest.mark.parametrize(
        "conditions",
        [
            pytest.param([], id="no-conditions"),
            pytest.param(
                [Condition(type_="RoutesReady", state=Condition.State.CONDITION_FAILED)],
                id="only-a-non-ready-condition-failed",
            ),
        ],
    )
    async def test_only_the_ready_condition_decides_status(
        self, provider, services, conditions
    ):
        listed = _listed(ready=None, uri=SERVICE_URL, latest_ready_revision=READY_REVISION)
        listed.conditions = conditions
        services.list_services.return_value = [listed]

        assert await provider.get_status(SERVICE) == {
            "status": "active",
            "service_url": SERVICE_URL,
            "revision": READY_REVISION,
            "health": "healthy",
        }

    async def test_first_match_in_any_region_wins(self, provider, services):
        services.list_services.return_value = [
            _listed(
                region="europe-west1", uri="https://eu.example", latest_ready_revision="eu-rev"
            ),
            _listed(region=REGION, uri=SERVICE_URL, latest_ready_revision=READY_REVISION),
        ]

        assert await provider.get_status(SERVICE) == {
            "status": "active",
            "service_url": "https://eu.example",
            "revision": "eu-rev",
            "health": "healthy",
        }

    @pytest.mark.parametrize(
        "listing",
        [
            pytest.param([], id="empty-listing"),
            pytest.param(
                [_listed("other-app"), _listed("kestrel-dev-canary"), _listed("my-kestrel-dev")],
                id="no-name-match",
            ),
        ],
    )
    async def test_offline_when_no_service_matches(self, provider, services, listing):
        services.list_services.return_value = listing

        assert await provider.get_status(SERVICE) == {
            "status": "offline",
            "service_url": None,
            "revision": None,
            "health": "unknown",
        }

    @pytest.mark.parametrize(
        ("listing", "message"),
        [
            pytest.param(
                ServiceUnavailable("Cloud Run API unavailable"),
                "Failed to get status: 503 Cloud Run API unavailable",
                id="list-unavailable",
            ),
            pytest.param(
                _raising_pager(
                    _listed("other-app"),
                    error=PermissionDenied("caller lacks run.services.list"),
                ),
                "Failed to get status: 403 caller lacks run.services.list",
                id="next-page-denied",
            ),
            pytest.param(
                ImportError(LAZY_IMPORT),
                f"Missing dependency: {LAZY_IMPORT}",
                id="lazy-sdk-import",
            ),
        ],
    )
    async def test_sdk_call_failure(self, provider, services, listing, message):
        _serve_listing(services.list_services, listing)

        with pytest.raises(DeployManagerError) as raised:
            await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == message

    async def test_run_sdk_import_failure(self, provider, run_sdk_not_importable):
        with pytest.raises(DeployManagerError) as raised:
            await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Failed to get status: {NO_RUN_SDK}"

    async def test_client_construction_failure(self, provider, services_client_class):
        services_client_class.side_effect = DefaultCredentialsError(NO_CREDENTIALS)

        with pytest.raises(DeployManagerError) as raised:
            await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Failed to get status: {NO_CREDENTIALS}"


# ---------------------------------------------------------------------------
# teardown
# ---------------------------------------------------------------------------


class TestTeardown:
    async def test_deletes_the_first_matching_service(
        self, provider, services_client_class, services
    ):
        operation = _operation(None)
        services.list_services.return_value = [
            _listed("kestrel-dev-canary"),
            _listed(region="europe-west1"),
            _listed(region=REGION),
        ]
        services.delete_service.return_value = operation

        assert await provider.teardown(SERVICE) == {
            "status": "deleted",
            "message": "Service kestrel-dev deleted successfully",
        }
        services_client_class.assert_called_once_with()
        services.list_services.assert_called_once_with(parent=EVERY_LOCATION)
        services.delete_service.assert_called_once_with(
            name=f"projects/{PROJECT}/locations/europe-west1/services/{SERVICE}"
        )
        operation.result.assert_called_once_with(timeout=300)

    @pytest.mark.parametrize(
        "listing",
        [
            pytest.param([], id="empty-listing"),
            pytest.param([_listed("other-app"), _listed("kestrel-dev-canary")], id="no-name-match"),
        ],
    )
    async def test_not_found(self, provider, services, listing):
        services.list_services.return_value = listing

        assert await provider.teardown(SERVICE) == {
            "status": "not_found",
            "message": "Service kestrel-dev not found",
        }
        services.delete_service.assert_not_called()

    @pytest.mark.parametrize(
        ("failing_call", "error", "message"),
        [
            pytest.param(
                "list_services",
                ServiceUnavailable("Cloud Run API unavailable"),
                "Teardown failed: 503 Cloud Run API unavailable",
                id="list-unavailable",
            ),
            pytest.param(
                "delete_service",
                PermissionDenied("caller lacks run.services.delete"),
                "Teardown failed: 403 caller lacks run.services.delete",
                id="delete-denied",
            ),
            pytest.param(
                "operation.result",
                FailedPrecondition("service is being modified"),
                "Teardown failed: 400 service is being modified",
                id="operation-failed",
            ),
            pytest.param(
                "delete_service",
                ImportError(LAZY_IMPORT),
                f"Missing dependency: {LAZY_IMPORT}",
                id="lazy-sdk-import",
            ),
        ],
    )
    async def test_sdk_call_failure(self, provider, services, failing_call, error, message):
        services.list_services.return_value = [_listed()]
        if failing_call == "operation.result":
            services.delete_service.return_value = _operation(error=error)
        else:
            getattr(services, failing_call).side_effect = error

        with pytest.raises(DeployManagerError) as raised:
            await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == message

    async def test_run_sdk_import_failure(self, provider, run_sdk_not_importable):
        with pytest.raises(DeployManagerError) as raised:
            await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Teardown failed: {NO_RUN_SDK}"

    async def test_client_construction_failure(self, provider, services_client_class):
        services_client_class.side_effect = DefaultCredentialsError(NO_CREDENTIALS)

        with pytest.raises(DeployManagerError) as raised:
            await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Teardown failed: {NO_CREDENTIALS}"


# ---------------------------------------------------------------------------
# get_logs
# ---------------------------------------------------------------------------


def _at(second: int) -> datetime:
    return datetime(2026, 12, 1, 9, 30, second, tzinfo=timezone.utc)


class TestGetLogs:
    async def test_formats_newest_first_entries_oldest_first(
        self, provider, logging_client_class, cloud_logging
    ):
        cloud_logging.list_entries.return_value = iter(
            [
                StructEntry(payload={"message": "ready", "severity": "INFO"}, timestamp=_at(2)),
                StructEntry(payload={"event": "boot"}, timestamp=_at(1)),
                TextEntry(payload="starting", timestamp=_at(0)),
                TextEntry(payload="no timestamp"),
            ]
        )

        assert await provider.get_logs(SERVICE) == (
            "[unknown] no timestamp\n"
            "[2026-12-01T09:30:00+00:00] starting\n"
            "[2026-12-01T09:30:01+00:00] {'event': 'boot'}\n"
            "[2026-12-01T09:30:02+00:00] ready"
        )
        logging_client_class.assert_called_once_with(project=PROJECT)
        cloud_logging.list_entries.assert_called_once_with(
            filter_=LOG_FILTER, order_by="timestamp desc", max_results=100
        )

    async def test_no_entries(self, provider, cloud_logging):
        cloud_logging.list_entries.return_value = iter([])

        assert await provider.get_logs(SERVICE, lines=25) == "No logs found for service kestrel-dev"
        cloud_logging.list_entries.assert_called_once_with(
            filter_=LOG_FILTER, order_by="timestamp desc", max_results=25
        )

    @pytest.mark.parametrize(
        ("entries", "expected"),
        [
            pytest.param(
                PermissionDenied("caller lacks logging.logEntries.list"),
                "Error fetching logs: 403 caller lacks logging.logEntries.list",
                id="list-denied",
            ),
            pytest.param(
                _raising_pager(
                    TextEntry(payload="partial", timestamp=_at(0)),
                    error=ServiceUnavailable("Logging API unavailable"),
                ),
                "Error fetching logs: 503 Logging API unavailable",
                id="next-page-unavailable",
            ),
        ],
    )
    async def test_log_fetch_failure_is_returned_as_text(
        self, provider, cloud_logging, entries, expected
    ):
        _serve_listing(cloud_logging.list_entries, entries)

        assert await provider.get_logs(SERVICE) == expected

    async def test_lazy_sdk_import_failure_during_fetch_raises(self, provider, cloud_logging):
        cloud_logging.list_entries.side_effect = ImportError(LAZY_IMPORT)

        with pytest.raises(DeployManagerError) as raised:
            await provider.get_logs(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == NO_LOGGING_SDK

    async def test_logging_sdk_import_failure_is_returned_as_text(
        self, provider, logging_client_class, logging_sdk_not_importable
    ):
        assert await provider.get_logs(SERVICE) == f"Error fetching logs: {NO_LOGGING_SDK}"
        logging_client_class.assert_not_called()

    async def test_client_construction_failure_is_returned_as_text(
        self, provider, logging_client_class
    ):
        logging_client_class.side_effect = DefaultCredentialsError(NO_CREDENTIALS)

        assert await provider.get_logs(SERVICE) == f"Error fetching logs: {NO_CREDENTIALS}"


# ---------------------------------------------------------------------------
# list_deployments
# ---------------------------------------------------------------------------


class TestListDeployments:
    async def test_lists_kestrel_services_in_listing_order(
        self, provider, services_client_class, services
    ):
        services.list_services.return_value = [
            _listed(
                uri=SERVICE_URL,
                create_time=datetime(2026, 2, 15, 12, 0, 0, tzinfo=timezone.utc),
            ),
            _listed("other-app"),
            _listed("kestrel"),
            _listed("my-kestrel-dev"),
            _listed(
                "kestrel-prod",
                "us-west1",
                ready=Condition.State.CONDITION_RECONCILING,
                uri="https://kestrel-prod-xyz789-uw.a.run.app",
            ),
        ]

        assert await provider.list_deployments() == [
            {
                "name": "kestrel-dev",
                "status": "active",
                "url": SERVICE_URL,
                "created": "2026-02-15T12:00:00+00:00",
            },
            {
                "name": "kestrel-prod",
                "status": "deploying",
                "url": "https://kestrel-prod-xyz789-uw.a.run.app",
                "created": None,
            },
        ]
        services_client_class.assert_called_once_with()
        services.list_services.assert_called_once_with(parent=EVERY_LOCATION)

    @pytest.mark.parametrize(
        "listing",
        [
            pytest.param([], id="empty-listing"),
            pytest.param([_listed("other-app"), _listed("kestrel")], id="no-kestrel-service"),
        ],
    )
    async def test_empty_listing(self, provider, services, listing):
        services.list_services.return_value = listing

        assert await provider.list_deployments() == []

    @pytest.mark.parametrize(
        "listing",
        [
            pytest.param(ServiceUnavailable("Cloud Run API unavailable"), id="list-unavailable"),
            pytest.param(
                _raising_pager(
                    _listed(uri=SERVICE_URL),
                    error=PermissionDenied("caller lacks run.services.list"),
                ),
                id="next-page-denied-drops-earlier-rows",
            ),
        ],
    )
    async def test_sdk_call_failure_returns_an_empty_list(self, provider, services, listing):
        _serve_listing(services.list_services, listing)

        assert await provider.list_deployments() == []

    async def test_lazy_sdk_import_failure_raises(self, provider, services):
        services.list_services.side_effect = ImportError(LAZY_IMPORT)

        with pytest.raises(DeployManagerError) as raised:
            await provider.list_deployments()

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Missing dependency: {LAZY_IMPORT}"

    async def test_run_sdk_import_failure_returns_an_empty_list(
        self, provider, run_sdk_not_importable
    ):
        assert await provider.list_deployments() == []

    async def test_client_construction_failure_returns_an_empty_list(
        self, provider, services_client_class
    ):
        services_client_class.side_effect = DefaultCredentialsError(NO_CREDENTIALS)

        assert await provider.list_deployments() == []


# ---------------------------------------------------------------------------
# health_check
# ---------------------------------------------------------------------------


class _HealthEndpoint:
    """A real ``httpx.AsyncClient`` whose transport answers in-process."""

    def __init__(self, respond):
        self.respond = respond
        self.client_kwargs: list[dict] = []
        self.requests: list[httpx.Request] = []
        self.responses: list[httpx.Response] = []

    def client(self, real_client_class):
        def build(*args, **kwargs):
            self.client_kwargs.append(dict(kwargs))
            return real_client_class(
                *args,
                transport=httpx.MockTransport(self._handle),
                trust_env=False,
                **kwargs,
            )

        return build

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.respond(request)
        self.responses.append(response)
        return response


@pytest.fixture
def health_endpoint(monkeypatch):
    def serve(respond) -> _HealthEndpoint:
        endpoint = _HealthEndpoint(respond)
        monkeypatch.setattr(httpx, "AsyncClient", endpoint.client(httpx.AsyncClient))
        return endpoint

    return serve


def _timed(result: dict) -> float:
    """The probe's measured elapsed time; the only field a test cannot fix."""
    elapsed = result["response_time"]
    assert type(elapsed) is float and elapsed >= 0
    return elapsed


class TestHealthCheck:
    async def test_initialized_agent_on_a_known_revision(self, provider, health_endpoint):
        endpoint = health_endpoint(
            lambda request: httpx.Response(
                200,
                json={"status": "ok", "agent_initialized": True},
                headers={"X-Kestrel-Revision": "kestrel-dev-00002-xyz"},
            )
        )

        result = await provider.health_check(f"{SERVICE_URL}/")

        assert result == {
            "healthy": True,
            "status_code": 200,
            "response_time": _timed(result),
            "agent_initialized": True,
            "serving_revision": "kestrel-dev-00002-xyz",
        }
        assert type(result) is dict
        assert endpoint.client_kwargs == [{"timeout": 10.0}]
        assert [(r.method, str(r.url)) for r in endpoint.requests] == [
            ("GET", f"{SERVICE_URL}/health")
        ]

    @pytest.mark.parametrize(
        ("response", "healthy"),
        [
            pytest.param(lambda: httpx.Response(200, text="ok"), True, id="200-plain-text"),
            pytest.param(
                lambda: httpx.Response(302, headers={"Location": "/login"}),
                True,
                id="302-not-followed",
            ),
            pytest.param(lambda: httpx.Response(404, text="missing"), False, id="404"),
            pytest.param(
                lambda: httpx.Response(503, json={"status": "starting"}), False, id="503-json"
            ),
        ],
    )
    async def test_status_code_decides_without_an_agent_flag(
        self, provider, health_endpoint, response, healthy
    ):
        endpoint = health_endpoint(lambda request: response())

        result = await provider.health_check(SERVICE_URL)

        assert result == {
            "healthy": healthy,
            "status_code": endpoint.responses[0].status_code,
            "response_time": _timed(result),
        }

    async def test_uninitialized_agent_is_unhealthy_despite_200(self, provider, health_endpoint):
        health_endpoint(lambda request: httpx.Response(200, json={"agent_initialized": False}))

        result = await provider.health_check(SERVICE_URL)

        assert result == {
            "healthy": False,
            "status_code": 200,
            "response_time": _timed(result),
            "agent_initialized": False,
        }

    @pytest.mark.parametrize(
        ("error", "error_type"),
        [
            pytest.param(httpx.ConnectError, "ConnectError", id="connect"),
            pytest.param(httpx.ReadTimeout, "ReadTimeout", id="read-timeout"),
        ],
    )
    async def test_transport_failure(self, provider, health_endpoint, error, error_type):
        def fail(request):
            raise error("connection refused", request=request)

        health_endpoint(fail)

        assert await provider.health_check(SERVICE_URL) == {
            "healthy": False,
            "status_code": None,
            "response_time": None,
            "error": "connection refused",
            "error_type": error_type,
        }
