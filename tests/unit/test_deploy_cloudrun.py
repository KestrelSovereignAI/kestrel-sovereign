"""
Unit tests for Cloud Run deployment provider.

Tests the Cloud Run provider with mocked google-cloud-run SDK.
"""

import asyncio
import logging
import os
from dataclasses import replace
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("google.cloud.run_v2", reason="google-cloud-run not installed (cloud extras)")

from google.api_core.exceptions import NotFound, ServiceUnavailable
from google.cloud.run_v2.types import Condition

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
from kestrel_sovereign.features.deploy.providers.cloudrun import (
    CloudRunProvider,
    _apply_managed_template,
)
from kestrel_sovereign.features.deploy.secrets import (
    parse_secret_reference,
    secret_file_volume_name,
)
from tests.shared.environment_guard import unset_environment
from tests.shared.failure_log_records import failure_records

IMAGE = ImageDigestRef("gcr.io/test-project/kestrel", "sha256:" + "b" * 64)


def _refs(profile):
    """The pinned refs a release resolves for ``profile``: version 1 when unpinned."""
    refs = {}
    for key, reference in profile.secrets.items():
        name, version = parse_secret_reference(reference)
        refs[key] = VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, name, version or "1")
    return refs


def test_pinned_secret_files_are_created_and_reconciled(deployment_profile):
    from google.cloud.run_v2 import Service
    from google.cloud.run_v2.types import Container, ContainerPort, Volume, VolumeMount

    mount_path = "/var/run/demo/seed"
    profile = replace(deployment_profile, secret_files={mount_path: "demo-seed:2"})
    service = Service()
    container = Container(image="demo", ports=[ContainerPort(container_port=8080)])
    _apply_managed_template(service, container, profile)
    volume, = service.template.volumes
    mount, = service.template.containers[0].volume_mounts
    assert volume.name == mount.name
    assert mount.mount_path == "/var/run/demo"
    assert volume.secret.secret == "demo-seed"
    item, = volume.secret.items
    assert (item.version, item.path) == ("2", "seed")
    service.template.volumes[0].secret.default_mode = 0o440
    service.template.volumes[0].secret.items[0].mode = 0o400
    updated = replace(profile, secret_files={mount_path: "demo-seed:3"})
    _apply_managed_template(service, container, updated)
    assert service.template.volumes[0].secret.default_mode == 0o440
    item, = service.template.volumes[0].secret.items
    assert (item.version, item.mode) == ("3", 0o400)
    service.template.containers[0].volume_mounts.append(
        VolumeMount(name=volume.name, mount_path="/operator-alias")
    )
    operator_volume = "kestrel-secret-file-operator"
    service.template.volumes.append(Volume(name=operator_volume))
    service.template.containers[0].volume_mounts.append(
        VolumeMount(name=operator_volume, mount_path="/separate")
    )

    _apply_managed_template(service, container, deployment_profile)
    assert [item.name for item in service.template.volumes] == [volume.name, operator_volume]
    assert [item.mount_path for item in service.template.containers[0].volume_mounts] == [
        "/operator-alias", "/separate",
    ]
    with pytest.raises(DeployManagerError, match="pinned version"):
        _apply_managed_template(
            service, container, replace(profile, secret_files={mount_path: "demo-seed:latest"}),
        )


def test_secret_file_cannot_overlap_implicit_cloud_sql_mount(deployment_profile):
    from google.cloud.run_v2 import Service
    from google.cloud.run_v2.types import Container, ContainerPort

    service = Service(template={
        "containers": [{"image": "demo", "volume_mounts": [{"name": "database"}]}],
        "volumes": [{"name": "database", "cloud_sql_instance": {"instances": ["project:region:db"]}}],
    })
    profile = replace(deployment_profile, secret_files={"/cloudsql/demo/key": "demo-seed:2"})
    with pytest.raises(DeployManagerError, match="overlaps another volume"):
        _apply_managed_template(
            service, Container(image="demo", ports=[ContainerPort(container_port=8080)]), profile,
        )


@pytest.fixture
def manual_secret_file(deployment_profile):
    from google.cloud.run_v2 import Service
    from google.cloud.run_v2.types import Container, ContainerPort

    path = "/var/run/governance/source/constitution.md"
    service = Service(template={
        "revision": "test-previous",
        "containers": [{
            "image": "old",
            "env": [{"name": "OLD", "value": "retained-on-refusal"}],
            "volume_mounts": [
                {"name": "manual-source", "mount_path": "/var/run/governance/source"},
                {"name": "database"},
            ],
        }],
        "volumes": [
            {"name": "manual-source", "secret": {"secret": "signed-source", "default_mode": 0o440,
              "items": [{"path": "constitution.md", "version": "2", "mode": 0o400}]}},
            {"name": "database", "cloud_sql_instance": {"instances": ["project:region:db"]}},
        ],
    })
    profile = replace(
        deployment_profile, secret_files={path: "signed-source:2"},
        secret_file_adoptions={path: "manual-source"},
    )
    return service, Container(image="new", ports=[ContainerPort(container_port=8080)]), profile, path


def test_declared_manual_secret_file_is_adopted_and_then_managed(manual_secret_file):
    from google.cloud.run_v2 import Service

    service, container, profile, filename = manual_secret_file
    _apply_managed_template(service, container, profile)
    database, managed = service.template.volumes
    database_mount, mount = service.template.containers[0].volume_mounts
    assert database_mount.name == database.name == "database"
    assert managed.name == mount.name and managed.name.startswith("kestrel-secret-file-")
    assert mount.mount_path == "/var/run/governance/source"
    assert managed.secret.secret == "signed-source"
    assert managed.secret.default_mode == 0o440
    item, = managed.secret.items
    assert (item.path, item.version, item.mode) == ("constitution.md", "2", 0o400)
    before = Service.serialize(service)
    _apply_managed_template(service, container, profile)
    assert Service.serialize(service) == before
    _apply_managed_template(service, container, replace(profile, secret_files={filename: "signed-source:3"}))
    assert service.template.volumes[-1].secret.items[0].version == "3"

    fresh = Service()
    _apply_managed_template(fresh, container, profile)
    assert fresh.template.volumes[0].name == managed.name


@pytest.mark.parametrize("drift", [
    "missing-opt-in", "undeclared-file", "wrong-name", "wrong-mount-path",
    "wrong-volume-type", "wrong-secret", "wrong-version", "wrong-file", "extra-file",
    "subpath", "alias", "later-file", "managed-name-collision",
])
def test_manual_secret_file_adoption_refuses_drift_atomically(manual_secret_file, drift):
    from google.cloud.run_v2 import Service
    from google.cloud.run_v2.types import VersionToPath, Volume, VolumeMount

    service, container, profile, filename = manual_secret_file
    mount = service.template.containers[0].volume_mounts[0]
    source = service.template.volumes[0].secret
    if drift == "missing-opt-in":
        profile = replace(profile, secret_file_adoptions={})
    elif drift == "undeclared-file":
        profile = replace(profile, secret_files={})
    elif drift == "wrong-name":
        profile = replace(profile, secret_file_adoptions={filename: "different-mount"})
    elif drift == "wrong-mount-path":
        mount.mount_path = "/other-directory"
    elif drift == "wrong-volume-type":
        service.template.volumes[0] = Volume(name=mount.name, empty_dir={})
    elif drift == "wrong-secret":
        source.secret = "different-secret"
    elif drift == "wrong-version":
        source.items[0].version = "1"
    elif drift == "wrong-file":
        source.items[0].path = "different.md"
    elif drift == "extra-file":
        source.items.append(VersionToPath(version="2", path="other"))
    elif drift == "subpath":
        mount.sub_path = "source"
    elif drift == "alias":
        service.template.containers[0].volume_mounts.append(
            VolumeMount(name=mount.name, mount_path="/operator-alias")
        )
    elif drift == "later-file":
        second = "/var/run/governance/z/other.md"
        service.template.containers[0].volume_mounts.append(
            VolumeMount(name="manual-other", mount_path="/var/run/governance/z")
        )
        service.template.volumes.append(Volume(
            name="manual-other",
            secret={"secret": "other-source", "items": [{"path": "other.md", "version": "1"}]},
        ))
        profile = replace(
            profile, secret_files=profile.secret_files | {second: "other-source:2"},
            secret_file_adoptions=profile.secret_file_adoptions | {second: "manual-other"},
        )
    elif drift == "managed-name-collision":
        service.template.volumes.append(Volume(
            name=secret_file_volume_name(mount.mount_path), secret=source,
        ))
    before = Service.serialize(service)
    with pytest.raises(DeployManagerError, match="adoption|overlaps another volume"):
        _apply_managed_template(service, container, profile)
    assert Service.serialize(service) == before


@pytest.mark.parametrize(
    "max_instances, percentages, manual_count, key_source",
    [(2, [100], None, "env_vars"), (1, [50, 50], None, "env_vars"),
     (1, [100], 2, "env_vars"), (1, [50, 50], None, "secrets")],
)
def test_seeded_demo_deployment_refuses_multiple_serving_targets(
    deployment_profile, max_instances, percentages, manual_count, key_source,
):
    from google.cloud.run_v2 import Service
    from google.cloud.run_v2.types import Container, ContainerPort, ServiceScaling

    service = Service(traffic=[{"percent": percent} for percent in percentages])
    if manual_count is not None:
        service.scaling = ServiceScaling(scaling_mode="MANUAL", manual_instance_count=manual_count)
    profile = replace(
        deployment_profile,
        max_instances=max_instances,
        **{key_source: {"KESTREL_DEMO_SEED_DATA_KEY_FILE": "mounted-key:1"}},
    )
    with pytest.raises(DeployManagerError, match="one instance and an unsplit traffic target"):
        _apply_managed_template(
            service, Container(image="demo", ports=[ContainerPort(container_port=8080)]), profile,
        )


@pytest.fixture
def mock_services_client():
    """Mock google-cloud-run ServicesClient."""
    with patch("google.cloud.run_v2.ServicesClient") as mock:
        yield mock


@pytest.fixture
def mock_logging_client():
    """Mock google-cloud-logging Client."""
    with patch("google.cloud.logging.Client") as mock:
        yield mock


@pytest.fixture
def deployment_profile():
    """Create a test deployment profile."""
    return DeploymentProfile(
        provider=DeployProviderType.CLOUD_RUN,
        service_name="kestrel-dev",
        region="us-central1",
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
    )


class TestCloudRunProviderInit:
    """Test CloudRunProvider initialization."""

    def test_init_with_project_id(self):
        """Test initialization with explicit project ID."""
        provider = CloudRunProvider(project_id="my-project-123")
        assert provider.project_id == "my-project-123"

    def test_init_with_env_var(self):
        """Test initialization with GCP_PROJECT_ID env var."""
        with patch.dict(os.environ, {"GCP_PROJECT_ID": "env-project-456"}):
            provider = CloudRunProvider()
            assert provider.project_id == "env-project-456"

    def test_init_without_project_id(self):
        """Test initialization fails without project ID."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(DeployManagerError) as exc_info:
                CloudRunProvider()
            assert "GCP_PROJECT_ID is required" in str(exc_info.value)


@pytest.mark.parametrize(
    "previous_revision",
    ("", "kestrel-dev-00001-abc", "kestrel-dev-operator-canary"),
)
def test_managed_template_omits_previous_revision_without_resetting_custody(
    deployment_profile, previous_revision
):
    """A fetched immutable name is not the next revision's requested identity."""
    from google.cloud.run_v2 import Container, Service

    existing = Service(
        name="projects/test-project/locations/us-central1/services/kestrel-dev",
        labels={"team": "platform"},
        annotations={"operator.example/owner": "existing"},
        template={
            "revision": previous_revision,
            "labels": {"custody": "original"},
            "annotations": {"operator.example/policy": "preserve"},
            "service_account": "runtime@test-project.iam.gserviceaccount.com",
            "vpc_access": {
                "connector": "projects/test-project/locations/us-central1/connectors/original"
            },
            "volumes": [{
                "name": "cloudsql",
                "cloud_sql_instance": {"instances": ["test-project:us-central1:primary"]},
            }],
            "containers": [{
                "name": "ingress",
                "image": "gcr.io/test-project/kestrel:previous",
                "command": ["/app/start"],
                "args": ["--serve"],
                "ports": [{"container_port": 8080, "name": "h2c"}],
                "volume_mounts": [{"name": "cloudsql", "mount_path": "/cloudsql"}],
                "startup_probe": {"tcp_socket": {"port": 8080}},
                "liveness_probe": {"http_get": {"path": "/health", "port": 8080}},
                "readiness_probe": {"grpc": {"port": 8080}},
                "resources": {
                    "limits": {"cpu": "1", "memory": "1Gi", "nvidia.com/gpu": "1"},
                    "cpu_idle": False,
                    "startup_cpu_boost": True,
                },
            }],
        },
        traffic=[{
            "type_": "TRAFFIC_TARGET_ALLOCATION_TYPE_REVISION",
            "revision": "kestrel-dev-00001-abc",
            "percent": 100,
            "tag": "current",
        }],
    )
    original = Service(existing)
    container = Container(
        image="gcr.io/test-project/kestrel:v0.66.5",
        ports=[{"container_port": deployment_profile.port}],
        env=[{"name": "KESTREL_ENV", "value": "development"}],
        resources={"limits": {"cpu": "2", "memory": "2Gi"}},
    )

    _apply_managed_template(existing, container, deployment_profile)

    assert existing.template.revision == "", "must not reuse an immutable revision name"
    assert "revision" not in {
        descriptor.name for descriptor, _ in existing.template._pb.ListFields()
    }, "Cloud Run must receive an omitted revision identity"
    assert existing.name == original.name
    assert existing.labels == original.labels
    assert existing.annotations == original.annotations
    assert existing.traffic == original.traffic
    assert existing.template.labels == original.template.labels
    assert existing.template.annotations == original.template.annotations
    assert existing.template.service_account == original.template.service_account
    assert existing.template.vpc_access == original.template.vpc_access
    assert existing.template.volumes == original.template.volumes
    actual = existing.template.containers[0]
    previous = original.template.containers[0]
    assert actual.image == container.image
    assert actual.env == container.env
    assert actual.ports[0].container_port == deployment_profile.port
    assert actual.ports[0].name == previous.ports[0].name
    assert actual.name == previous.name
    assert actual.command == previous.command
    assert actual.args == previous.args
    assert actual.volume_mounts == previous.volume_mounts
    assert actual.startup_probe == previous.startup_probe
    assert actual.liveness_probe == previous.liveness_probe
    assert actual.readiness_probe == previous.readiness_probe
    assert actual.resources.cpu_idle is False
    assert actual.resources.startup_cpu_boost is True
    assert dict(actual.resources.limits) == {
        "cpu": "2", "memory": "2Gi", "nvidia.com/gpu": "1"}
    assert existing.template.scaling.min_instance_count == deployment_profile.min_instances
    assert existing.template.scaling.max_instance_count == deployment_profile.max_instances
    assert existing.template.timeout.total_seconds() == deployment_profile.timeout
    assert existing.template.max_instance_request_concurrency == deployment_profile.concurrency


@pytest.mark.parametrize('kind', ['startup_probe', 'liveness_probe', 'readiness_probe'])
@pytest.mark.parametrize('action', ['http_get', 'tcp_socket', 'grpc'])
def test_managed_port_conflict_with_existing_probe_refuses_without_mutation(
    deployment_profile, kind, action
):
    from google.cloud.run_v2 import Container, Service

    service = Service(template={
        'revision': 'kestrel-dev-original',
        'containers': [{
            'image': 'example/original',
            'ports': [{'container_port': 8080}],
            kind: {action: {'port': 8080}},
        }],
    })
    before = Service.serialize(service)
    incoming = Container(image='example/replacement', ports=[{'container_port': 9090}])
    with pytest.raises(DeployManagerError, match='probe port conflicts'):
        _apply_managed_template(service, incoming, replace(deployment_profile, port=9090))
    assert Service.serialize(service) == before


class TestCloudRunProviderDeploy:
    """Test CloudRunProvider.deploy() method."""

    @pytest.mark.asyncio
    async def test_deploy_new_service(self, mock_services_client, deployment_profile):
        """Test deploying a new service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock get_service to report that the service doesn't exist.
        mock_client.get_service.side_effect = NotFound("service absent")

        # Mock create_service operation
        mock_operation = MagicMock()
        mock_result = MagicMock()
        mock_result.uri = "https://kestrel-dev-abc123.run.app"
        mock_result.latest_ready_revision = "kestrel-dev-00001-abc"
        mock_operation.result.return_value = mock_result
        mock_client.create_service.return_value = mock_operation

        # get_iam_policy must return a real Policy so the follow-up
        # SetIamPolicyRequest(policy=...) proto can be constructed.
        from google.iam.v1 import policy_pb2

        mock_client.get_iam_policy.return_value = policy_pb2.Policy()

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile, secrets=_refs(deployment_profile),
        )

        assert result["service_url"] == "https://kestrel-dev-abc123.run.app"
        assert result["revision"] == "kestrel-dev-00001-abc"
        assert result["status"] == "active"
        assert result["operation"] == "create"
        assert result["warnings"] == []

        # Verify create_service was called
        assert mock_client.create_service.called

        # Codex review on PR #1064 caught that the bash deploy_*.sh
        # scripts always passed ``--allow-unauthenticated`` but the
        # Python deploy() didn't grant ``allUsers/run.invoker``. We
        # now call get_iam_policy + set_iam_policy after the deploy.
        assert mock_client.get_iam_policy.called, (
            "deploy() must fetch the IAM policy to grant "
            "allUsers/run.invoker (--allow-unauthenticated equivalent)"
        )
        assert mock_client.set_iam_policy.called, (
            "deploy() must set the IAM policy to grant "
            "allUsers/run.invoker so public traffic can reach the service"
        )
        # The new binding must include allUsers / roles/run.invoker.
        set_call = mock_client.set_iam_policy.call_args
        policy = set_call.kwargs.get("request").policy
        assert any(
            b.role == "roles/run.invoker" and "allUsers" in b.members
            for b in policy.bindings
        )

    @pytest.mark.asyncio
    async def test_rejects_unspecified_disposable_persistence(
        self, deployment_profile
    ):
        """Direct provider callers cannot bypass the persistence contract."""
        unsafe = replace(
            deployment_profile,
            persistence_mode="unspecified",
            env_vars={"KESTREL_ENV": "development", "KESTREL_DB_BACKEND": "sqlite"},
        )
        provider = CloudRunProvider(project_id="test-project")

        with pytest.raises(DeployManagerError, match="explicitly set persistence_mode"):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-dev",
                profile=unsafe, secrets=_refs(unsafe),
            )

    @pytest.mark.asyncio
    async def test_declared_probes_are_refused_by_name_before_any_call(
        self, mock_services_client, deployment_profile
    ):
        """Cloud Run keeps the service's own probes, so a declared one is never ignored (#4535)."""
        declared = replace(
            deployment_profile,
            probes={"startup": {"path": "/live"}, "liveness": {"path": "/live"}},
        )
        provider = CloudRunProvider(project_id="test-project")

        with pytest.raises(
            DeployManagerError, match=r"declares probes \(startup, liveness\).*\(#4535\)"
        ):
            await provider.deploy(
                image=IMAGE, service_name="kestrel-dev", profile=declared, secrets=_refs(declared),
            )
        mock_services_client.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_malformed_probes_table_is_refused_by_name(self, deployment_profile):
        provider = CloudRunProvider(project_id="test-project")
        malformed = replace(deployment_profile, probes={"health": {"path": "/live"}})

        with pytest.raises(DeployManagerError, match=r"\[probes\] has unknown keys health"):
            await provider.deploy(
                image=IMAGE, service_name="kestrel-dev", profile=malformed, secrets=_refs(malformed),
            )

    @pytest.mark.asyncio
    async def test_rejects_override_that_downgrades_durable_postgres(
        self, deployment_profile
    ):
        durable = replace(
            deployment_profile,
            persistence_mode="durable_sovereign",
            max_instances=100,
            env_vars={
                "KESTREL_ENV": "production",
                "KESTREL_DB_BACKEND": "postgres",
                "KESTREL_DEPLOYMENT_PERSISTENCE": "durable_sovereign",
                "KESTREL_EXPECTED_DID": "did:web:agents.example.com:kestrel",
            },
            secrets={
                "KESTREL_DATABASE_URL": "database-url:4",
                "KESTREL_HOLD_EVIDENCE_DATABASE_URL": "hold-evidence-url:2",
                "KESTREL_DATA_KEY": "data-key:7",
                "KESTREL_IDENTITY_BUNDLE": "identity-bundle:9",
            },
        )
        provider = CloudRunProvider(project_id="test-project")

        with pytest.raises(DeployManagerError, match="requires KESTREL_DB_BACKEND=postgres"):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-prod",
                profile=durable, secrets=_refs(durable),
                env_vars={"KESTREL_DB_BACKEND": "sqlite"},
            )

    @pytest.mark.asyncio
    async def test_deploy_update_existing(self, mock_services_client, deployment_profile):
        """Test updating an existing service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock get_service to return existing service
        mock_existing = MagicMock()
        mock_client.get_service.return_value = mock_existing

        # Mock update_service operation
        mock_operation = MagicMock()
        mock_result = MagicMock()
        mock_result.uri = "https://kestrel-dev-xyz789.run.app"
        mock_result.latest_ready_revision = "kestrel-dev-00002-xyz"
        mock_operation.result.return_value = mock_result
        mock_client.update_service.return_value = mock_operation

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile, secrets=_refs(deployment_profile),
        )

        assert result["service_url"] == "https://kestrel-dev-xyz789.run.app"
        assert result["revision"] == "kestrel-dev-00002-xyz"
        assert result["status"] == "active"
        assert result["operation"] == "update"

        # Verify update_service was called instead of create
        assert mock_client.update_service.called
        assert not mock_client.create_service.called

    @pytest.mark.asyncio
    async def test_update_refuses_sidecars_before_dispatch(self, deployment_profile):
        from google.cloud.run_v2 import Service

        client = MagicMock()
        existing = Service(name="projects/test-project/locations/us-central1/services/kestrel-dev",
                           template={"revision": "kestrel-dev-original", "containers": [
            {"name": "ingress", "image": "example/app", "ports": [{"container_port": 8080}]},
            {"name": "sidecar", "image": "example/sidecar"},
        ]})
        before = Service.serialize(existing)
        client.get_service.return_value = existing
        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = client

        with pytest.raises(DeployManagerError, match="single-container"):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-dev", profile=deployment_profile, secrets=_refs(deployment_profile))

        client.update_service.assert_not_called()
        client.create_service.assert_not_called()
        assert Service.serialize(existing) == before

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kind', ['startup_probe', 'liveness_probe', 'readiness_probe'])
    @pytest.mark.parametrize('action', ['http_get', 'tcp_socket', 'grpc'])
    async def test_update_refuses_probe_port_conflict_before_dispatch(
        self, deployment_profile, kind, action
    ):
        from google.cloud.run_v2 import Service

        client = MagicMock()
        existing = Service(
            name="projects/test-project/locations/us-central1/services/kestrel-dev",
            template={
                "revision": "kestrel-dev-original",
                "containers": [{
                    "image": "example/original",
                    "ports": [{"container_port": 8080}],
                    kind: {action: {"port": 8080}},
                }],
            },
        )
        before = Service.serialize(existing)
        client.get_service.return_value = existing
        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = client

        with pytest.raises(DeployManagerError, match="probe port conflicts"):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-dev",
                profile=replace(deployment_profile, port=9090), secrets=_refs(replace(deployment_profile, port=9090)),
            )

        client.update_service.assert_not_called()
        client.create_service.assert_not_called()
        assert Service.serialize(existing) == before

    @pytest.mark.asyncio
    async def test_deploy_surfaces_iam_grant_failure_as_warning(
        self, mock_services_client, deployment_profile
    ):
        """#2473: the IAM grant stays warning-only, but the warning is part
        of the result instead of only a log line, and carries no exception
        text."""
        from google.iam.v1 import policy_pb2

        mock_client = MagicMock()
        mock_client.get_service.side_effect = NotFound("service absent")
        mock_result = MagicMock()
        mock_result.uri = "https://kestrel-dev-abc123.run.app"
        mock_result.latest_ready_revision = "kestrel-dev-00001-abc"
        mock_client.create_service.return_value.result.return_value = mock_result
        mock_client.get_iam_policy.return_value = policy_pb2.Policy()
        mock_client.set_iam_policy.side_effect = ServiceUnavailable(
            "iam backend down token=SECRET"
        )

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile, secrets=_refs(deployment_profile),
        )

        assert result["status"] == "active"
        assert len(result["warnings"]) == 1
        warning = result["warnings"][0]
        assert "run.invoker" in warning
        assert "ServiceUnavailable" in warning
        assert "SECRET" not in warning

    @pytest.mark.asyncio
    async def test_deploy_does_not_misclassify_lookup_failure_as_absent(
        self, mock_services_client, deployment_profile
    ):
        """Only the provider's explicit not-found error selects create."""
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client
        mock_client.get_service.side_effect = ServiceUnavailable(
            "lookup unavailable"
        )

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        with pytest.raises(DeployManagerError, match="lookup unavailable"):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-dev",
                profile=deployment_profile, secrets=_refs(deployment_profile),
            )

        mock_client.create_service.assert_not_called()
        mock_client.update_service.assert_not_called()

    @pytest.mark.asyncio
    async def test_deploy_lookup_preserves_caller_cancellation(
        self, mock_services_client, deployment_profile
    ):
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client
        mock_client.get_service.side_effect = asyncio.CancelledError()

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        with pytest.raises(asyncio.CancelledError):
            await provider.deploy(
                image=IMAGE,
                service_name="kestrel-dev",
                profile=deployment_profile, secrets=_refs(deployment_profile),
            )

        mock_client.create_service.assert_not_called()
        mock_client.update_service.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "previous_revision",
        ("", "kestrel-dev-00001-abc", "kestrel-dev-operator-canary"),
    )
    async def test_deploy_update_preserves_out_of_band_settings(
        self, mock_services_client, deployment_profile, previous_revision
    ):
        """F174: updating an existing service must read-modify-write the FETCHED
        service so fields Kestrel doesn't manage (service_account, labels, …)
        aren't reset by a full-spec replace."""
        from google.cloud.run_v2 import Service
        from google.iam.v1 import policy_pb2

        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        existing = Service()
        existing.template.revision = previous_revision
        existing.template.containers = [{
            "image": "gcr.io/test-project/kestrel:previous",
            "ports": [{"container_port": 8080, "name": "h2c"}],
            "volume_mounts": [{"name": "cloudsql", "mount_path": "/cloudsql"}],
            "startup_probe": {"tcp_socket": {"port": 8080}},
            "resources": {"cpu_idle": False, "startup_cpu_boost": True},
        }]
        existing.template.volumes = [{
            "name": "cloudsql",
            "cloud_sql_instance": {"instances": ["test-project:us-central1:primary"]},
        }]
        existing.template.service_account = (
            "custom-sa@test-project.iam.gserviceaccount.com"
        )
        existing.labels["team"] = "platform"
        mock_client.get_service.return_value = existing

        mock_operation = MagicMock()
        mock_result = MagicMock()
        mock_result.uri = "https://kestrel-dev-xyz789.run.app"
        mock_result.latest_ready_revision = "kestrel-dev-00002-xyz"
        mock_operation.result.return_value = mock_result
        mock_client.update_service.return_value = mock_operation
        mock_client.get_iam_policy.return_value = policy_pb2.Policy()

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile, secrets=_refs(deployment_profile),
        )

        sent = mock_client.update_service.call_args.kwargs["service"]
        # Mutated the fetched service in place (read-modify-write), preserving
        # out-of-band settings.
        assert sent is existing
        assert sent.template.revision == "", "provider must not submit a stale revision identity"
        assert sent.template.service_account == (
            "custom-sa@test-project.iam.gserviceaccount.com"
        )
        assert sent.labels["team"] == "platform"
        # And the fields Kestrel manages were (re)applied.
        assert sent.template.containers[0].image == str(IMAGE)
        assert list(sent.template.containers[0].volume_mounts), "provider update lost the Cloud SQL socket mount"
        assert sent.template.containers[0].volume_mounts[0].mount_path == "/cloudsql"
        assert sent.template.containers[0].startup_probe.tcp_socket.port == 8080
        assert sent.template.containers[0].ports[0].name == "h2c"
        assert sent.template.containers[0].resources.cpu_idle is False
        assert sent.template.containers[0].resources.startup_cpu_boost is True

    @pytest.mark.asyncio
    async def test_deploy_with_custom_env_vars(self, mock_services_client, deployment_profile):
        """Test deployment with additional environment variables."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client
        mock_client.get_service.side_effect = NotFound("service absent")

        mock_operation = MagicMock()
        mock_result = MagicMock()
        mock_result.uri = "https://kestrel-dev-abc123.run.app"
        mock_result.latest_ready_revision = "kestrel-dev-00001-abc"
        mock_operation.result.return_value = mock_result
        mock_client.create_service.return_value = mock_operation

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        # Deploy with additional env vars
        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile, secrets=_refs(deployment_profile),
            env_vars={"CUSTOM_VAR": "custom_value"},
        )

        assert result["status"] == "active"


class TestCloudRunProviderStatus:
    """Test CloudRunProvider.get_status() method."""

    @pytest.mark.asyncio
    async def test_get_status_active(self, mock_services_client):
        """Test getting status of active service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock service with ready condition
        mock_service = MagicMock()
        mock_service.name = "projects/test-project/locations/us-central1/services/kestrel-dev"
        mock_service.uri = "https://kestrel-dev-abc123.run.app"
        mock_service.latest_ready_revision = "kestrel-dev-00001-abc"

        mock_condition = Condition(
            type_="Ready", state=Condition.State.CONDITION_SUCCEEDED
        )
        mock_service.conditions = [mock_condition]

        mock_client.list_services.return_value = [mock_service]

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.get_status("kestrel-dev")

        assert result["status"] == "active"
        assert result["service_url"] == "https://kestrel-dev-abc123.run.app"
        assert result["revision"] == "kestrel-dev-00001-abc"
        assert result["health"] == "healthy"

    @pytest.mark.asyncio
    async def test_get_status_deploying(self, mock_services_client):
        """Test getting status of deploying service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock service with non-ready condition
        mock_service = MagicMock()
        mock_service.name = "projects/test-project/locations/us-central1/services/kestrel-dev"
        mock_service.uri = "https://kestrel-dev-abc123.run.app"
        mock_service.latest_ready_revision = None

        mock_condition = Condition(
            type_="Ready", state=Condition.State.CONDITION_PENDING
        )
        mock_service.conditions = [mock_condition]

        mock_client.list_services.return_value = [mock_service]

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.get_status("kestrel-dev")

        assert result["status"] == "deploying"
        assert result["health"] == "unknown"

    @pytest.mark.asyncio
    async def test_get_status_not_found(self, mock_services_client):
        """Test getting status of non-existent service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client
        mock_client.list_services.return_value = []

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.get_status("kestrel-nonexistent")

        assert result["status"] == "offline"
        assert result["service_url"] is None
        assert result["revision"] is None


class TestCloudRunProviderTeardown:
    """Test CloudRunProvider.teardown() method."""

    @pytest.mark.asyncio
    async def test_teardown_success(self, mock_services_client):
        """Test successful service teardown."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock list_services to find the service
        mock_service = MagicMock()
        mock_service.name = "projects/test-project/locations/us-central1/services/kestrel-dev"
        mock_client.list_services.return_value = [mock_service]

        # Mock delete operation
        mock_operation = MagicMock()
        mock_operation.result.return_value = None
        mock_client.delete_service.return_value = mock_operation

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.teardown("kestrel-dev")

        assert result["status"] == "deleted"
        assert "successfully" in result["message"]
        assert mock_client.delete_service.called

    @pytest.mark.asyncio
    async def test_teardown_not_found(self, mock_services_client):
        """Test teardown of non-existent service."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client
        mock_client.list_services.return_value = []

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.teardown("kestrel-nonexistent")

        assert result["status"] == "not_found"
        assert "not found" in result["message"]
        assert not mock_client.delete_service.called


class TestCloudRunProviderList:
    """Test CloudRunProvider.list_deployments() method."""

    @pytest.mark.asyncio
    async def test_list_deployments(self, mock_services_client):
        """Test listing Kestrel deployments."""
        # Setup mocks
        mock_client = MagicMock()
        mock_services_client.return_value = mock_client

        # Mock services
        mock_service1 = MagicMock()
        mock_service1.name = "projects/test-project/locations/us-central1/services/kestrel-dev"
        mock_service1.uri = "https://kestrel-dev-abc123.run.app"
        mock_service1.create_time = datetime(2026, 2, 15, 12, 0, 0)

        mock_condition1 = Condition(
            type_="Ready", state=Condition.State.CONDITION_SUCCEEDED
        )
        mock_service1.conditions = [mock_condition1]

        mock_service2 = MagicMock()
        mock_service2.name = "projects/test-project/locations/us-west1/services/kestrel-prod"
        mock_service2.uri = "https://kestrel-prod-xyz789.run.app"
        mock_service2.create_time = datetime(2026, 2, 14, 12, 0, 0)

        mock_condition2 = Condition(
            type_="Ready", state=Condition.State.CONDITION_SUCCEEDED
        )
        mock_service2.conditions = [mock_condition2]

        # Non-kestrel service should be filtered out
        mock_service3 = MagicMock()
        mock_service3.name = "projects/test-project/locations/us-central1/services/other-app"

        mock_client.list_services.return_value = [mock_service1, mock_service2, mock_service3]

        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = mock_client

        result = await provider.list_deployments()

        assert len(result) == 2
        assert result[0]["name"] == "kestrel-dev"
        assert result[0]["status"] == "active"
        assert result[0]["url"] == "https://kestrel-dev-abc123.run.app"
        assert result[1]["name"] == "kestrel-prod"


CLOUD_RUN_LOGGER = "kestrel_sovereign.features.deploy.providers.cloudrun"


class TestFailureLogRecords:
    """What each operation logs when its SDK call fails (#2540).

    The golden tests pin the returned and raised values; these pin the log
    record each failure leaves, which the shared policy must keep on the
    provider's own logger, at ERROR, with the traceback attached.
    """

    @pytest.fixture
    def provider(self, monkeypatch, tmp_path, mock_services_client, mock_logging_client):
        unset_environment(monkeypatch, "GOOGLE_APPLICATION_CREDENTIALS", "GCP_SERVICE_ACCOUNT_KEY")
        monkeypatch.setattr(
            "kestrel_sovereign.features.deploy._gcp_auth._project_local_creds_path",
            lambda: tmp_path / "absent-service-account.json",
        )
        provider = CloudRunProvider(project_id="test-project")
        provider._services_client = MagicMock()
        provider._logging_client = MagicMock()
        return provider

    async def test_deploy(self, provider, deployment_profile, caplog):
        error = ServiceUnavailable("API down")
        provider._services_client.get_service.side_effect = error

        with caplog.at_level(logging.INFO, logger=CLOUD_RUN_LOGGER):
            with pytest.raises(DeployManagerError, match="^Deployment failed: 503 API down$"):
                await provider.deploy(IMAGE, "kestrel-dev", deployment_profile, None, _refs(deployment_profile))

        assert failure_records(caplog) == [
            (CLOUD_RUN_LOGGER, logging.ERROR, "Deployment failed: 503 API down", error)
        ]

    @pytest.mark.parametrize(
        ("operation", "message"),
        [
            pytest.param("get_status", "Failed to get status: 503 API down", id="get_status"),
            pytest.param("teardown", "Teardown failed: 503 API down", id="teardown"),
        ],
    )
    async def test_raising_operations(self, provider, caplog, operation, message):
        error = ServiceUnavailable("API down")
        provider._services_client.list_services.side_effect = error

        with caplog.at_level(logging.INFO, logger=CLOUD_RUN_LOGGER):
            with pytest.raises(DeployManagerError, match=f"^{message}$"):
                await getattr(provider, operation)("kestrel-dev")

        assert failure_records(caplog) == [(CLOUD_RUN_LOGGER, logging.ERROR, message, error)]

    async def test_get_logs(self, provider, caplog):
        error = ServiceUnavailable("API down")
        provider._logging_client.list_entries.side_effect = error

        with caplog.at_level(logging.INFO, logger=CLOUD_RUN_LOGGER):
            assert await provider.get_logs("kestrel-dev") == "Error fetching logs: 503 API down"

        assert failure_records(caplog) == [
            (CLOUD_RUN_LOGGER, logging.ERROR, "Failed to get logs: 503 API down", error)
        ]

    async def test_list_deployments(self, provider, caplog):
        error = ServiceUnavailable("API down")
        provider._services_client.list_services.side_effect = error

        with caplog.at_level(logging.INFO, logger=CLOUD_RUN_LOGGER):
            assert await provider.list_deployments() == []

        assert failure_records(caplog) == [
            (CLOUD_RUN_LOGGER, logging.ERROR, "Failed to list deployments: 503 API down", error)
        ]

    @pytest.mark.parametrize("operation", ["get_status", "teardown", "list_deployments"])
    async def test_missing_dependency_is_not_logged(self, provider, caplog, operation):
        provider._services_client.list_services.side_effect = ImportError("No module named 'grpc'")
        args = () if operation == "list_deployments" else ("kestrel-dev",)

        with caplog.at_level(logging.INFO, logger=CLOUD_RUN_LOGGER):
            with pytest.raises(
                DeployManagerError, match="^Missing dependency: No module named 'grpc'$"
            ):
                await getattr(provider, operation)(*args)

        assert failure_records(caplog) == []
