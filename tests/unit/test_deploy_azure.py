"""Unit tests for Azure Container Apps deployment provider."""

import asyncio
import logging
import sys
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip(
    "azure.mgmt.appcontainers",
    reason="azure-mgmt-appcontainers not installed (cloud extras)",
)

from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
)

from kestrel_sovereign.features.deploy.contract import ImageDigestRef
from kestrel_sovereign.features.deploy.models import (
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.providers.azure_container import (
    AzureContainerProvider,
)
from tests.shared.failure_log_records import failure_records

REGISTRY = "kestrelacr.azurecr.io"
MANAGED_IDENTITY = (
    "/subscriptions/test-subscription/resourceGroups/test-resource-group/providers/"
    "Microsoft.ManagedIdentity/userAssignedIdentities/kestrel-runtime"
)
MANAGED_ENVIRONMENT = (
    "/subscriptions/test-subscription/resourceGroups/test-resource-group/providers/"
    "Microsoft.App/managedEnvironments/kestrel-env"
)


@pytest.fixture
def deployment_profile() -> DeploymentProfile:
    return DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="kestrel-dev",
        region="westus3",
        registry=REGISTRY,
        managed_identity=MANAGED_IDENTITY,
        managed_environment=MANAGED_ENVIRONMENT,
    )


@pytest.fixture
def provider_and_client() -> tuple[AzureContainerProvider, MagicMock]:
    provider = AzureContainerProvider(
        subscription_id="test-subscription",
        resource_group="test-resource-group",
    )
    client = MagicMock()
    provider._client = client
    # The identity exists: preflight reads it through this client; the
    # environment exists: preflight reads it through ``client``.
    provider._get_identity_client = MagicMock()

    result = MagicMock()
    result.configuration.ingress.fqdn = "kestrel-dev.example"
    result.latest_revision_name = "kestrel-dev--rev-1"
    poller = MagicMock()
    poller.result.return_value = result
    client.container_apps.begin_create_or_update.return_value = poller
    return provider, client


async def test_deploy_logs_create_only_for_resource_not_found(
    deployment_profile: DeploymentProfile,
    provider_and_client: tuple[AzureContainerProvider, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, client = provider_and_client
    client.container_apps.get.side_effect = ResourceNotFoundError("app absent")

    with caplog.at_level(
        "INFO",
        logger="kestrel_sovereign.features.deploy.providers.azure_container",
    ):
        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile,
        )

    assert result["status"] == "active"
    client.container_apps.get.assert_called_once_with(
        resource_group_name="test-resource-group",
        container_app_name="kestrel-dev",
    )
    client.container_apps.begin_create_or_update.assert_called_once()
    assert "Creating new Container App: kestrel-dev" in caplog.text


async def test_deploy_logs_update_when_resource_exists(
    deployment_profile: DeploymentProfile,
    provider_and_client: tuple[AzureContainerProvider, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, client = provider_and_client
    client.container_apps.get.return_value = MagicMock()

    with caplog.at_level(
        "INFO",
        logger="kestrel_sovereign.features.deploy.providers.azure_container",
    ):
        result = await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile,
        )

    assert result["status"] == "active"
    client.container_apps.get.assert_called_once()
    client.container_apps.begin_create_or_update.assert_called_once()
    assert "Updating existing Container App: kestrel-dev" in caplog.text


async def test_deploy_does_not_misclassify_lookup_failure_as_absent(
    deployment_profile: DeploymentProfile,
    provider_and_client: tuple[AzureContainerProvider, MagicMock],
) -> None:
    provider, client = provider_and_client
    client.container_apps.get.side_effect = ClientAuthenticationError("GET forbidden")

    with pytest.raises(DeployManagerError, match="GET forbidden"):
        await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile,
        )

    client.container_apps.begin_create_or_update.assert_not_called()


async def test_deploy_lookup_preserves_caller_cancellation(
    deployment_profile: DeploymentProfile,
    provider_and_client: tuple[AzureContainerProvider, MagicMock],
) -> None:
    provider, client = provider_and_client
    client.container_apps.get.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await provider.deploy(
            image=IMAGE,
            service_name="kestrel-dev",
            profile=deployment_profile,
        )

    client.container_apps.begin_create_or_update.assert_not_called()


# ---------------------------------------------------------------------------
# Public results, pinned before the shared result/exception policy (#2540)
#
# Each test pins a full result: the complete dict, list or string returned,
# or the exception type and its complete message. #2540 requires Azure and
# Cloud Run to keep byte-for-byte-equivalent public success and failure
# results; Cloud Run's are pinned in test_deploy_cloudrun_golden.py.
# ---------------------------------------------------------------------------

SERVICE = "kestrel-dev"
RESOURCE_GROUP = "test-resource-group"
IMAGE = ImageDigestRef(f"{REGISTRY}/kestrel", "sha256:" + "c" * 64)
FQDN = "kestrel-dev.example"
MISSING_MGMT_SDK = (
    "azure-mgmt-appcontainers not installed. Run: pip install azure-mgmt-appcontainers"
)
MISSING_IDENTITY_SDK = "azure-identity not installed. Run: pip install azure-identity"
LAZY_IMPORT = "No module named 'azure.mgmt.appcontainers.aio'"


def _app(
    name: str = SERVICE,
    *,
    provisioning_state: str | None = "Succeeded",
    fqdn: str | None = FQDN,
    revision: str | None = "kestrel-dev--rev-1",
    created_at: datetime | None = None,
) -> SimpleNamespace:
    ingress = SimpleNamespace(fqdn=fqdn)
    return SimpleNamespace(
        name=name,
        provisioning_state=provisioning_state,
        configuration=SimpleNamespace(ingress=ingress),
        latest_revision_name=revision,
        system_data=SimpleNamespace(created_at=created_at),
    )


@pytest.fixture
def provider() -> AzureContainerProvider:
    return AzureContainerProvider(
        subscription_id="test-subscription", resource_group=RESOURCE_GROUP
    )


@pytest.fixture
def client(provider: AzureContainerProvider) -> MagicMock:
    client = MagicMock()
    provider._client = client
    return client


@pytest.fixture
def mgmt_sdk_not_installed(monkeypatch: pytest.MonkeyPatch, provider) -> None:
    """The client cannot be built: azure-mgmt-appcontainers is not importable."""
    provider._client = None
    monkeypatch.setitem(sys.modules, "azure.mgmt.appcontainers", None)


AZURE_LOGGER = "kestrel_sovereign.features.deploy.providers.azure_container"


def _assert_client_failure_logged(
    caplog: pytest.LogCaptureFixture, message: str, sdk: str
) -> None:
    """One ERROR naming the client that could not be built, with its own error attached."""
    [(name, level, text, error)] = failure_records(caplog)
    assert (name, level, text) == (AZURE_LOGGER, logging.ERROR, f"{message}: {sdk}")
    assert type(error) is DeployManagerError and str(error) == sdk
    assert isinstance(error.__cause__, ImportError)


class TestDeployResults:
    async def test_create_result(self, deployment_profile, provider_and_client):
        provider, client = provider_and_client
        client.container_apps.get.side_effect = ResourceNotFoundError("app absent")

        assert await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=deployment_profile
        ) == {
            "service_url": f"https://{FQDN}",
            "revision": "kestrel-dev--rev-1",
            "status": "active",
        }
        client.container_apps.get.assert_called_once_with(
            resource_group_name=RESOURCE_GROUP, container_app_name=SERVICE
        )
        client.container_apps.begin_create_or_update.assert_called_once()

    async def test_result_without_an_ingress_fqdn(self, deployment_profile, provider_and_client):
        provider, client = provider_and_client
        client.container_apps.get.return_value = MagicMock()
        poller = client.container_apps.begin_create_or_update.return_value
        poller.result.return_value.configuration.ingress.fqdn = None

        assert await provider.deploy(
            image=IMAGE, service_name=SERVICE, profile=deployment_profile
        ) == {"service_url": None, "revision": "kestrel-dev--rev-1", "status": "active"}

    @pytest.mark.parametrize(
        "field, message",
        [
            ("secret_files", "secret_files on Azure are mounted only by the release operations"),
            ("secret_file_adoptions", "secret_file_adoptions is supported only on Cloud Run"),
        ],
    )
    async def test_secret_file_refusal(self, deployment_profile, provider_and_client, field, message):
        provider, client = provider_and_client
        profile = replace(deployment_profile, **{field: {"/secrets/app/key": "secret:1"}})

        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(image=IMAGE, service_name=SERVICE, profile=profile)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value).startswith(message)
        client.container_apps.get.assert_not_called()
        client.container_apps.begin_create_or_update.assert_not_called()

    async def test_sdk_call_failure(self, deployment_profile, provider_and_client, caplog):
        provider, client = provider_and_client
        client.container_apps.get.side_effect = ResourceNotFoundError("app absent")
        error = HttpResponseError("quota exceeded")
        client.container_apps.begin_create_or_update.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.deploy(image=IMAGE, service_name=SERVICE, profile=deployment_profile)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Deployment failed: quota exceeded"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == [
            (AZURE_LOGGER, logging.ERROR, "Deployment failed: quota exceeded", error)
        ]

    async def test_lazy_sdk_import_failure(self, deployment_profile, provider_and_client, caplog):
        provider, client = provider_and_client
        client.container_apps.get.side_effect = ResourceNotFoundError("app absent")
        error = ImportError(LAZY_IMPORT)
        client.container_apps.begin_create_or_update.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.deploy(image=IMAGE, service_name=SERVICE, profile=deployment_profile)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Missing dependency: {LAZY_IMPORT}"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == []

    async def test_models_import_failure(self, deployment_profile, provider_and_client, monkeypatch):
        provider, client = provider_and_client
        monkeypatch.setitem(sys.modules, "azure.mgmt.appcontainers.models", None)

        with pytest.raises(DeployManagerError) as raised:
            await provider.deploy(image=IMAGE, service_name=SERVICE, profile=deployment_profile)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == (
            "Missing dependency: import of azure.mgmt.appcontainers.models halted; "
            "None in sys.modules"
        )
        assert isinstance(raised.value.__cause__, ImportError)
        client.container_apps.begin_create_or_update.assert_not_called()

    async def test_credential_sdk_not_installed(
        self, deployment_profile, provider, monkeypatch, caplog
    ):
        monkeypatch.setitem(sys.modules, "azure.identity", None)

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.deploy(image=IMAGE, service_name=SERVICE, profile=deployment_profile)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Deployment failed: {MISSING_IDENTITY_SDK}"
        _assert_client_failure_logged(caplog, "Deployment failed", MISSING_IDENTITY_SDK)
        assert raised.value.__cause__ is failure_records(caplog)[0][3]


class TestGetStatusResults:
    @pytest.mark.parametrize(
        ("provisioning_state", "status", "health"),
        [
            pytest.param("Succeeded", "active", "healthy", id="succeeded"),
            pytest.param("InProgress", "deploying", "unknown", id="in-progress"),
            pytest.param("Updating", "deploying", "unknown", id="updating"),
            pytest.param("Failed", "failed", "unknown", id="failed"),
            pytest.param("Canceled", "unknown", "unknown", id="other-state"),
            pytest.param(None, "unknown", "unknown", id="no-state"),
        ],
    )
    async def test_status(self, provider, client, provisioning_state, status, health):
        client.container_apps.get.return_value = _app(provisioning_state=provisioning_state)

        assert await provider.get_status(SERVICE) == {
            "status": status,
            "service_url": f"https://{FQDN}",
            "revision": "kestrel-dev--rev-1",
            "health": health,
        }
        client.container_apps.get.assert_called_once_with(
            resource_group_name=RESOURCE_GROUP, container_app_name=SERVICE
        )

    async def test_status_without_an_ingress_fqdn(self, provider, client):
        client.container_apps.get.return_value = _app(fqdn=None, revision=None)

        assert await provider.get_status(SERVICE) == {
            "status": "active",
            "service_url": None,
            "revision": None,
            "health": "healthy",
        }

    @pytest.mark.parametrize(
        ("error_type", "message"),
        [
            pytest.param(ResourceNotFoundError, "app absent", id="resource-not-found"),
            pytest.param(HttpResponseError, "Container App Not Found", id="not-found-message"),
        ],
    )
    async def test_offline(self, provider, client, error_type, message, caplog):
        client.container_apps.get.side_effect = error_type(message)

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            assert await provider.get_status(SERVICE) == {
                "status": "offline",
                "service_url": None,
                "revision": None,
                "health": "unknown",
            }
        assert failure_records(caplog) == []

    async def test_offline_results_are_independent(self, provider, client):
        client.container_apps.get.side_effect = ResourceNotFoundError("app absent")

        first = await provider.get_status(SERVICE)
        first["status"] = "mutated"

        assert (await provider.get_status(SERVICE))["status"] == "offline"

    async def test_sdk_call_failure(self, provider, client, caplog):
        error = ClientAuthenticationError("GET forbidden")
        client.container_apps.get.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Failed to get status: GET forbidden"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == [
            (AZURE_LOGGER, logging.ERROR, "Failed to get status: GET forbidden", error)
        ]

    async def test_lazy_sdk_import_failure_is_not_read_as_offline(self, provider, client, caplog):
        error = ImportError("module not found")
        client.container_apps.get.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Missing dependency: module not found"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == []

    async def test_client_sdk_not_installed(self, provider, mgmt_sdk_not_installed, caplog):
        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.get_status(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Failed to get status: {MISSING_MGMT_SDK}"
        _assert_client_failure_logged(caplog, "Failed to get status", MISSING_MGMT_SDK)
        assert raised.value.__cause__ is failure_records(caplog)[0][3]


class TestTeardownResults:
    async def test_deletes_the_app(self, provider, client):
        client.container_apps.get.return_value = _app()
        poller = client.container_apps.begin_delete.return_value

        assert await provider.teardown(SERVICE) == {
            "status": "deleted",
            "message": "Container App kestrel-dev deleted successfully",
        }
        client.container_apps.begin_delete.assert_called_once_with(
            resource_group_name=RESOURCE_GROUP, container_app_name=SERVICE
        )
        poller.result.assert_called_once_with(timeout=300)

    async def test_any_lookup_failure_reads_as_not_found(self, provider, client):
        client.container_apps.get.side_effect = ClientAuthenticationError("GET forbidden")

        assert await provider.teardown(SERVICE) == {
            "status": "not_found",
            "message": "Container App kestrel-dev not found",
        }
        client.container_apps.begin_delete.assert_not_called()

    async def test_sdk_call_failure(self, provider, client, caplog):
        client.container_apps.get.return_value = _app()
        error = HttpResponseError("delete conflict")
        client.container_apps.begin_delete.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == "Teardown failed: delete conflict"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == [
            (AZURE_LOGGER, logging.ERROR, "Teardown failed: delete conflict", error)
        ]

    async def test_lazy_sdk_import_failure(self, provider, client, caplog):
        client.container_apps.get.return_value = _app()
        error = ImportError(LAZY_IMPORT)
        client.container_apps.begin_delete.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Missing dependency: {LAZY_IMPORT}"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == []

    async def test_client_sdk_not_installed(self, provider, mgmt_sdk_not_installed, caplog):
        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.teardown(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Teardown failed: {MISSING_MGMT_SDK}"
        _assert_client_failure_logged(caplog, "Teardown failed", MISSING_MGMT_SDK)
        assert raised.value.__cause__ is failure_records(caplog)[0][3]


class TestGetLogsResults:
    async def test_replicas_of_the_first_revision(self, provider, client):
        client.container_apps_revisions.list_revisions.return_value = [
            SimpleNamespace(name="kestrel-dev--rev-2"),
            SimpleNamespace(name="kestrel-dev--rev-1"),
        ]
        client.container_apps_revision_replicas.list_replicas.return_value = [
            SimpleNamespace(name="replica-a", created_time="2026-12-01T09:30:00Z", running_state="Running"),
            SimpleNamespace(name="replica-b", created_time=None, running_state="NotRunning"),
        ]

        assert await provider.get_logs(SERVICE) == (
            "Replica: replica-a, Created: 2026-12-01T09:30:00Z, Running: Running\n"
            "Replica: replica-b, Created: None, Running: NotRunning"
        )
        client.container_apps_revision_replicas.list_replicas.assert_called_once_with(
            resource_group_name=RESOURCE_GROUP,
            container_app_name=SERVICE,
            revision_name="kestrel-dev--rev-2",
        )

    async def test_no_revisions(self, provider, client):
        client.container_apps_revisions.list_revisions.return_value = []

        assert await provider.get_logs(SERVICE) == (
            "No revisions found for Container App kestrel-dev"
        )

    @pytest.mark.parametrize(
        "replicas_fail", [False, True], ids=["no-replicas", "replica-listing-failed"]
    )
    async def test_revision_summary(self, provider, client, replicas_fail):
        client.container_apps_revisions.list_revisions.return_value = [
            SimpleNamespace(name="kestrel-dev--rev-2"),
            SimpleNamespace(name="kestrel-dev--rev-1"),
        ]
        listing = client.container_apps_revision_replicas.list_replicas
        if replicas_fail:
            listing.side_effect = HttpResponseError("replicas unavailable")
        else:
            listing.return_value = []

        assert await provider.get_logs(SERVICE) == (
            "Container App kestrel-dev has 2 revision(s). Latest: kestrel-dev--rev-2. "
            "For detailed logs, configure Azure Monitor Log Analytics workspace."
        )

    async def test_log_fetch_failure_is_returned_as_text(self, provider, client, caplog):
        error = HttpResponseError("revisions unavailable")
        client.container_apps_revisions.list_revisions.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            assert await provider.get_logs(SERVICE) == "Error fetching logs: revisions unavailable"
        assert failure_records(caplog) == [
            (AZURE_LOGGER, logging.ERROR, "Failed to get logs: revisions unavailable", error)
        ]

    async def test_lazy_sdk_import_failure_raises(self, provider, client, caplog):
        error = ImportError(LAZY_IMPORT)
        client.container_apps_revisions.list_revisions.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.get_logs(SERVICE)

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == MISSING_MGMT_SDK
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == []

    async def test_client_sdk_not_installed_is_returned_as_text(
        self, provider, mgmt_sdk_not_installed, caplog
    ):
        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            assert await provider.get_logs(SERVICE) == f"Error fetching logs: {MISSING_MGMT_SDK}"
        _assert_client_failure_logged(caplog, "Failed to get logs", MISSING_MGMT_SDK)


class TestListDeploymentsResults:
    async def test_lists_kestrel_apps_in_listing_order(self, provider, client):
        client.container_apps.list_by_resource_group.return_value = [
            _app(created_at=datetime(2026, 2, 15, 12, 0, 0, tzinfo=timezone.utc)),
            _app("other-app"),
            _app("my-kestrel-dev"),
            _app("kestrel-prod", provisioning_state="InProgress", fqdn=None),
            _app("kestrel-canary", provisioning_state="Failed"),
            _app("kestrel-old", provisioning_state=None),
        ]

        assert await provider.list_deployments() == [
            {
                "name": "kestrel-dev",
                "status": "active",
                "url": f"https://{FQDN}",
                "created": "2026-02-15T12:00:00+00:00",
            },
            {"name": "kestrel-prod", "status": "deploying", "url": None, "created": None},
            {
                "name": "kestrel-canary",
                "status": "failed",
                "url": f"https://{FQDN}",
                "created": None,
            },
            {"name": "kestrel-old", "status": "", "url": f"https://{FQDN}", "created": None},
        ]
        client.container_apps.list_by_resource_group.assert_called_once_with(
            resource_group_name=RESOURCE_GROUP
        )

    @pytest.mark.parametrize(
        "listing",
        [pytest.param([], id="empty"), pytest.param([_app("other-app")], id="no-kestrel-app")],
    )
    async def test_empty_listing(self, provider, client, listing):
        client.container_apps.list_by_resource_group.return_value = listing

        assert await provider.list_deployments() == []

    async def test_sdk_call_failure_returns_an_empty_list(self, provider, client, caplog):
        error = HttpResponseError("listing denied")
        client.container_apps.list_by_resource_group.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            assert await provider.list_deployments() == []
        assert failure_records(caplog) == [
            (AZURE_LOGGER, logging.ERROR, "Failed to list deployments: listing denied", error)
        ]

    async def test_lazy_sdk_import_failure_raises(self, provider, client, caplog):
        error = ImportError(LAZY_IMPORT)
        client.container_apps.list_by_resource_group.side_effect = error

        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            with pytest.raises(DeployManagerError) as raised:
                await provider.list_deployments()

        assert type(raised.value) is DeployManagerError
        assert str(raised.value) == f"Missing dependency: {LAZY_IMPORT}"
        assert raised.value.__cause__ is error
        assert failure_records(caplog) == []

    async def test_client_sdk_not_installed_returns_an_empty_list(
        self, provider, mgmt_sdk_not_installed, caplog
    ):
        with caplog.at_level(logging.INFO, logger=AZURE_LOGGER):
            assert await provider.list_deployments() == []
        _assert_client_failure_logged(caplog, "Failed to list deployments", MISSING_MGMT_SDK)
