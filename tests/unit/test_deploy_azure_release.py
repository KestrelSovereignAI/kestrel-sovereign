"""Azure Container Apps under the release contract (#4412 L2).

rv-4412-1 items 1, 2 and 7, au-4412-1 C1: images come from the profile's
Azure Container Registry by digest; secrets reach the app as Key Vault
references read by a user-assigned managed identity, never as values;
the region, registry, vault and identity are set explicitly and checked,
never defaulted and never provisioned (X5). Every Azure SDK client is a
fake: nothing here reaches Azure.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock

import httpx
import pytest

pytest.importorskip(
    "azure.mgmt.appcontainers",
    reason="azure-mgmt-appcontainers not installed (cloud extras)",
)

from azure.core.exceptions import (  # noqa: E402
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
)

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    ContractOperation,
    ImageDigestRef,
    InexactIdentityError,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.models import (  # noqa: E402
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.providers import azure_container  # noqa: E402
from kestrel_sovereign.features.deploy.providers.azure_container import (  # noqa: E402
    AzureContainerProvider,
    require_key_vault_url,
    require_managed_identity,
    require_region,
    require_registry,
)
from kestrel_sovereign.features.deploy.registry import RegistryError  # noqa: E402

REGISTRY = "kestrelacr.azurecr.io"
VAULT = "https://kestrel-kv.vault.azure.net"
IDENTITY = (
    "/subscriptions/sub-1/resourceGroups/identity-rg/providers/"
    "Microsoft.ManagedIdentity/userAssignedIdentities/kestrel-runtime"
)
ENVIRONMENT = (
    "/subscriptions/sub-1/resourceGroups/app-rg/providers/"
    "Microsoft.App/managedEnvironments/kestrel-env"
)
IMAGE = ImageDigestRef(f"{REGISTRY}/kestrel", "sha256:" + "d" * 64)
V_OLD = "0" * 31 + "1"
V_NEW = "f" * 32


def _profile(**overrides) -> DeploymentProfile:
    values = dict(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="kestrel-az",
        region="westus3",
        registry=REGISTRY,
        managed_identity=IDENTITY,
        managed_environment=ENVIRONMENT,
        key_vault_url=VAULT,
    )
    values.update(overrides)
    return DeploymentProfile(**values)


def _kv(name: str, version: str) -> VersionedSecretRef:
    return VersionedSecretRef(SecretStoreKind.KEY_VAULT, name, version)


@pytest.fixture
def provider() -> AzureContainerProvider:
    provider = AzureContainerProvider(subscription_id="sub-1", resource_group="app-rg")
    provider._get_identity_client = MagicMock()
    provider._credential = MagicMock()
    # Every Container Apps call is a fake: nothing here reaches Azure.
    provider._client = MagicMock()
    return provider


# ---------------------------------------------------------------------------
# Declarations and removed defaults
# ---------------------------------------------------------------------------


def test_declares_push_and_resolve_but_not_sync():
    ops = AzureContainerProvider.contract_operations
    assert ContractOperation.PUSH_IMAGE in ops
    assert ContractOperation.RESOLVE_SECRET in ops
    # Key Vault values are set provider-natively; this backend does not sync.
    assert ContractOperation.SYNC_SECRETS not in ops
    assert AzureContainerProvider.secret_store_kind is SecretStoreKind.KEY_VAULT


def test_there_is_no_default_region(provider):
    assert not hasattr(provider, "location")
    assert "eastus2" not in inspect.getsource(azure_container)


# ---------------------------------------------------------------------------
# Profile requirements, refused by name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region", [None, "", "  "])
def test_unset_region_is_refused(region):
    with pytest.raises(DeployManagerError, match="sets no region"):
        require_region(_profile(region=region))


def test_region_is_returned():
    assert require_region(_profile(region="westus3")) == "westus3"


@pytest.mark.parametrize("identity", [None, ""])
def test_unset_managed_identity_is_refused(identity):
    with pytest.raises(DeployManagerError, match="sets no managed_identity"):
        require_managed_identity(_profile(managed_identity=identity))


@pytest.mark.parametrize(
    "identity",
    [
        "kestrel-runtime",
        "/subscriptions/s/resourceGroups/g/providers/Microsoft.Web/sites/x",
        IDENTITY + "/extra",
    ],
)
def test_malformed_managed_identity_is_refused(identity):
    with pytest.raises(DeployManagerError, match="is not a user-assigned identity resource id"):
        require_managed_identity(_profile(managed_identity=identity))


def test_managed_identity_is_returned():
    assert require_managed_identity(_profile()) == IDENTITY


def test_unset_key_vault_is_refused():
    with pytest.raises(DeployManagerError, match="sets no key_vault_url"):
        require_key_vault_url(_profile(key_vault_url=None))


@pytest.mark.parametrize(
    "url",
    [
        "http://kestrel-kv.vault.azure.net",
        "https://kestrel-kv.vault.azure.net/secrets/x",
        "https://kestrel-kv.vault.azure.net?x=1",
        "https://user:pw@kestrel-kv.vault.azure.net",
        "https://kestrel-kv.vault.azure.net:8443",
        "kestrel-kv",
    ],
)
def test_malformed_key_vault_url_is_refused(url):
    with pytest.raises(DeployManagerError, match="is not a Key Vault URL"):
        require_key_vault_url(_profile(key_vault_url=url))


@pytest.mark.parametrize("url", [VAULT, VAULT + "/"])
def test_key_vault_url_is_normalised(url):
    assert require_key_vault_url(_profile(key_vault_url=url)) == VAULT


def test_unscoped_build_has_no_azure_registry():
    with pytest.raises(DeployManagerError, match="an unscoped build names no registry"):
        require_registry(None)


def test_unset_registry_is_refused():
    with pytest.raises(DeployManagerError, match="names no registry"):
        require_registry(_profile(registry=None))


def test_registry_and_repository(provider):
    assert require_registry(_profile(registry=REGISTRY + "/")) == REGISTRY
    assert provider.image_repository(_profile(), "kestrel") == f"{REGISTRY}/kestrel"


# ---------------------------------------------------------------------------
# ImageRegistry: ACR token exchange and docker login
# ---------------------------------------------------------------------------


def _exchange(monkeypatch, handler):
    seen: List[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        azure_container,
        "new_registry_client",
        lambda: httpx.Client(transport=httpx.MockTransport(record)),
    )
    return seen


def test_registry_credentials_exchange_the_entra_token(provider, monkeypatch):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")
    seen = _exchange(monkeypatch, lambda r: httpx.Response(200, json={"refresh_token": "acr-rt"}))

    credentials = provider.registry_credentials(_profile(), f"{REGISTRY}/kestrel")

    provider._credential.get_token.assert_called_once_with(
        "https://containerregistry.azure.net/.default"
    )
    (request,) = seen
    assert str(request.url) == f"https://{REGISTRY}/oauth2/exchange"
    assert request.method == "POST"
    form = dict(httpx.QueryParams(request.content.decode()))
    assert form == {"grant_type": "access_token", "service": REGISTRY, "access_token": "aad-token"}
    assert credentials.username == "00000000-0000-0000-0000-000000000000"
    assert credentials.password == "acr-rt"


def test_no_azure_credential_is_refused(provider, monkeypatch):
    provider._credential.get_token.side_effect = ClientAuthenticationError("az login")
    seen = _exchange(monkeypatch, lambda r: httpx.Response(200))
    with pytest.raises(DeployManagerError, match="no Azure credential to authenticate"):
        provider.registry_credentials(_profile(), f"{REGISTRY}/kestrel")
    assert seen == []


@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(401), "refused the Entra ID token exchange .*AcrPush"),
        (httpx.Response(200, content=b"<html>"), "non-JSON"),
        (httpx.Response(200, json={}), "without a token"),
        (httpx.Response(200, json={"refresh_token": ""}), "without a token"),
    ],
)
def test_bad_exchange_answer_is_a_registry_error(provider, monkeypatch, response, message):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")
    _exchange(monkeypatch, lambda r: response)
    with pytest.raises(RegistryError, match=message):
        provider.registry_credentials(_profile(), f"{REGISTRY}/kestrel")


def test_unreachable_registry_is_a_registry_error(provider, monkeypatch):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")

    def handler(request):
        raise httpx.ConnectError("down", request=request)

    _exchange(monkeypatch, handler)
    with pytest.raises(RegistryError, match=f"could not reach registry {REGISTRY}"):
        provider.registry_credentials(_profile(), f"{REGISTRY}/kestrel")


def test_docker_login_takes_the_token_on_stdin(provider, monkeypatch):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")
    _exchange(monkeypatch, lambda r: httpx.Response(200, json={"refresh_token": "acr-rt"}))
    calls = []

    def runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    provider.authenticate_push(_profile(), f"{REGISTRY}/kestrel", runner)

    ((cmd, kwargs),) = calls
    assert cmd == [
        "docker", "login", REGISTRY,
        "--username", "00000000-0000-0000-0000-000000000000",
        "--password-stdin",
    ]
    assert kwargs == {"input": "acr-rt"}
    assert not any("acr-rt" in part for part in cmd)


def test_failed_docker_login_is_refused(provider, monkeypatch):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")
    _exchange(monkeypatch, lambda r: httpx.Response(200, json={"refresh_token": "acr-rt"}))
    with pytest.raises(RegistryError, match="docker login to registry .* failed"):
        provider.authenticate_push(
            _profile(), f"{REGISTRY}/kestrel", lambda cmd, **kw: SimpleNamespace(returncode=1)
        )


# ---------------------------------------------------------------------------
# SecretStore: pinning Key Vault versions, metadata only
# ---------------------------------------------------------------------------


def _version(version, *, created, enabled=True, expires=None, not_before=None):
    return SimpleNamespace(
        version=version, created_on=created, enabled=enabled,
        expires_on=expires, not_before=not_before,
    )


NOW = datetime.now(timezone.utc)


def _vault(provider, versions=None, error=None):
    # The spec makes any value read (get_secret) an AttributeError.
    client = MagicMock(spec=["list_properties_of_secret_versions"])
    if error is not None:
        client.list_properties_of_secret_versions.side_effect = error
    else:
        client.list_properties_of_secret_versions.return_value = versions or []
    provider._secret_clients[VAULT] = client
    return client


def test_bare_name_pins_the_newest_version(provider):
    client = _vault(provider, [
        _version(V_NEW, created=NOW - timedelta(days=1)),
        _version(V_OLD, created=NOW - timedelta(days=9)),
    ])
    assert provider.resolve_secret(_profile(), "kestrel-openai-key") == _kv("kestrel-openai-key", V_NEW)
    client.list_properties_of_secret_versions.assert_called_once_with("kestrel-openai-key")


def test_pinned_version_is_kept(provider):
    _vault(provider, [
        _version(V_NEW, created=NOW - timedelta(days=1)),
        _version(V_OLD, created=NOW - timedelta(days=9)),
    ])
    assert provider.resolve_secret(_profile(), f"k:{V_OLD}") == _kv("k", V_OLD)


def test_pinned_version_that_does_not_exist_is_refused(provider):
    _vault(provider, [_version(V_NEW, created=NOW)])
    with pytest.raises(DeployManagerError, match=f"has no version {V_OLD}"):
        provider.resolve_secret(_profile(), f"k:{V_OLD}")


@pytest.mark.parametrize("reference", ["k:latest", "k:current"])
def test_alias_version_is_refused_before_the_vault(provider, reference):
    client = _vault(provider, [_version(V_NEW, created=NOW)])
    with pytest.raises(InexactIdentityError, match="pins the moving alias"):
        provider.resolve_secret(_profile(), reference)
    client.list_properties_of_secret_versions.assert_not_called()


def test_version_in_another_stores_form_is_refused_before_the_vault(provider):
    client = _vault(provider, [_version(V_NEW, created=NOW)])
    with pytest.raises(InexactIdentityError):
        provider.resolve_secret(_profile(), "k:4")
    client.list_properties_of_secret_versions.assert_not_called()


@pytest.mark.parametrize(
    "found, message",
    [
        (_version(V_NEW, created=NOW, enabled=False), "is disabled"),
        (_version(V_NEW, created=NOW, enabled=None), "is disabled"),
        (_version(V_NEW, created=NOW, expires=NOW - timedelta(minutes=1)), "expired at"),
        (_version(V_NEW, created=NOW, not_before=NOW + timedelta(days=1)), "is not active until"),
    ],
)
def test_unusable_current_version_is_refused(provider, found, message):
    _vault(provider, [found])
    with pytest.raises(DeployManagerError, match=message):
        provider.resolve_secret(_profile(), "k")


def test_undated_version_makes_current_ambiguous(provider):
    _vault(provider, [_version(V_NEW, created=NOW), _version(V_OLD, created=None)])
    with pytest.raises(DeployManagerError, match="without a creation time"):
        provider.resolve_secret(_profile(), "k")


def test_secret_without_versions_is_refused(provider):
    _vault(provider, [])
    with pytest.raises(DeployManagerError, match="has no versions"):
        provider.resolve_secret(_profile(), "k")


def test_missing_secret_is_refused(provider):
    _vault(provider, error=ResourceNotFoundError("nope"))
    with pytest.raises(DeployManagerError, match="has no secret by the name this entry gives"):
        provider.resolve_secret(_profile(), "k")


def test_unreadable_vault_is_refused(provider):
    _vault(provider, error=HttpResponseError("forbidden"))
    with pytest.raises(DeployManagerError, match="could not list the versions"):
        provider.resolve_secret(_profile(), "k")


def test_profile_without_a_vault_cannot_resolve(provider):
    with pytest.raises(DeployManagerError, match="sets no key_vault_url"):
        provider.resolve_secret(_profile(key_vault_url=None), "k")


def test_secret_client_is_bound_to_the_profiles_vault(provider, monkeypatch):
    pytest.importorskip("azure.keyvault.secrets")
    import azure.keyvault.secrets as kv

    made = []

    class FakeSecretClient:
        def __init__(self, vault_url, credential):
            made.append(vault_url)

    monkeypatch.setattr(kv, "SecretClient", FakeSecretClient)
    first = provider._get_secret_client(VAULT)
    assert provider._get_secret_client(VAULT) is first
    assert made == [VAULT]


# ---------------------------------------------------------------------------
# Preflight: what must exist (and is never created)
# ---------------------------------------------------------------------------


def test_preflight_reads_the_identity_and_returns_it(provider):
    refs = {"OPENAI_API_KEY": _kv("kestrel-openai-key", V_NEW)}
    assert provider.preflight(_profile(), IMAGE, refs) == IDENTITY
    provider._get_identity_client.assert_called_once_with("sub-1")
    provider._get_identity_client.return_value.user_assigned_identities.get.assert_called_once_with(
        resource_group_name="identity-rg", resource_name="kestrel-runtime"
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"region": None}, "sets no region"),
        ({"managed_identity": None}, "sets no managed_identity"),
        ({"registry": None}, "names no registry"),
    ],
)
def test_preflight_refuses_an_incomplete_profile_before_reading_azure(provider, overrides, message):
    with pytest.raises(DeployManagerError, match=message):
        provider.preflight(_profile(**overrides), IMAGE, {})
    provider._get_identity_client.assert_not_called()


@pytest.mark.parametrize(
    "repository",
    ["otheracr.azurecr.io/kestrel", "kestrelacr.azurecr.io.attacker.example/kestrel"],
)
def test_image_outside_the_profiles_registry_is_refused(provider, repository):
    image = ImageDigestRef(repository, IMAGE.digest)
    with pytest.raises(DeployManagerError, match="is not in the profile's registry"):
        provider.preflight(_profile(), image, {})
    provider._get_identity_client.assert_not_called()


def test_secrets_without_a_vault_are_refused(provider):
    with pytest.raises(DeployManagerError, match="sets no key_vault_url"):
        provider.preflight(_profile(key_vault_url=None), IMAGE, {"K": _kv("k", V_NEW)})


def test_profile_without_secrets_needs_no_vault(provider):
    assert provider.preflight(_profile(key_vault_url=None), IMAGE, {}) == IDENTITY


def test_missing_identity_is_refused_not_created(provider):
    identities = provider._get_identity_client.return_value.user_assigned_identities
    identities.get.side_effect = ResourceNotFoundError("absent")
    with pytest.raises(DeployManagerError, match="does not exist; provision it"):
        provider.preflight(_profile(), IMAGE, {})
    # Only the read: nothing was created.
    assert [name for name, _, _ in identities.mock_calls] == ["get"]


def test_unreadable_identity_is_refused(provider):
    identities = provider._get_identity_client.return_value.user_assigned_identities
    identities.get.side_effect = HttpResponseError("forbidden")
    with pytest.raises(DeployManagerError, match="could not read managed identity"):
        provider.preflight(_profile(), IMAGE, {})


# ---------------------------------------------------------------------------
# deploy: Key Vault references and the identity, never values
# ---------------------------------------------------------------------------


@pytest.fixture
def deploying(provider):
    client = provider._client
    client.container_apps.get.side_effect = ResourceNotFoundError("absent")
    result = MagicMock()
    result.configuration.ingress.fqdn = "kestrel-az.example"
    result.latest_revision_name = "kestrel-az--rev1"
    client.container_apps.begin_create_or_update.return_value.result.return_value = result
    return provider, client


def _sent_app(client):
    return client.container_apps.begin_create_or_update.call_args.kwargs["container_app_envelope"]


async def test_deploy_sends_key_vault_references_and_the_identity(deploying):
    provider, client = deploying
    profile = _profile(secrets={"OPENAI_API_KEY": "kestrel-openai-key"})
    refs = {"OPENAI_API_KEY": _kv("kestrel-openai-key", V_NEW)}

    result = await provider.deploy(IMAGE, "kestrel-az", profile, secrets=refs)

    assert result["revision"] == "kestrel-az--rev1"
    app = _sent_app(client)
    (secret,) = app.configuration.secrets
    assert secret.name == "openai-api-key"
    assert secret.key_vault_url == f"{VAULT}/secrets/kestrel-openai-key/{V_NEW}"
    assert secret.identity == IDENTITY
    assert secret.value is None
    (container,) = app.template.containers
    assert container.image == str(IMAGE)
    env = {e.name: e for e in container.env}
    assert env["OPENAI_API_KEY"].secret_ref == "openai-api-key"
    assert env["OPENAI_API_KEY"].value is None
    assert app.identity.type == "UserAssigned"
    assert list(app.identity.user_assigned_identities) == [IDENTITY]
    (pull,) = app.configuration.registries
    assert (pull.server, pull.identity) == (REGISTRY, IDENTITY)
    assert pull.password_secret_ref is None and pull.username is None
    assert app.location == "westus3"


async def test_deploy_without_secrets_still_pulls_as_the_identity(deploying):
    provider, client = deploying
    await provider.deploy(IMAGE, "kestrel-az", _profile(key_vault_url=None))
    app = _sent_app(client)
    assert app.configuration.secrets is None
    assert app.configuration.registries[0].identity == IDENTITY


async def test_failed_preflight_creates_nothing(deploying):
    provider, client = deploying
    identities = provider._get_identity_client.return_value.user_assigned_identities
    identities.get.side_effect = ResourceNotFoundError("absent")
    with pytest.raises(DeployManagerError, match="Deployment failed: .*does not exist"):
        await provider.deploy(IMAGE, "kestrel-az", _profile())
    client.managed_environments.get.assert_not_called()
    client.managed_environments.begin_create_or_update.assert_not_called()
    client.container_apps.begin_create_or_update.assert_not_called()


@pytest.mark.parametrize("mode", ["Multiple", "multiple"])
async def test_deploy_refuses_an_app_the_release_operations_manage(deploying, mode):
    """deploy's whole-app write would switch it to single-revision mode (#4412 L3)."""
    provider, client = deploying
    client.container_apps.get.side_effect = None
    client.container_apps.get.return_value.configuration.active_revisions_mode = mode
    with pytest.raises(DeployManagerError, match="Deployment failed: .*multiple-revision mode"):
        await provider.deploy(IMAGE, "kestrel-az", _profile())
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_deploy_updates_an_existing_single_revision_app(deploying):
    provider, client = deploying
    client.container_apps.get.side_effect = None
    client.container_apps.get.return_value.configuration.active_revisions_mode = "Single"
    await provider.deploy(IMAGE, "kestrel-az", _profile())
    client.container_apps.begin_create_or_update.assert_called_once()


async def test_deploy_never_creates_the_environment(deploying):
    provider, client = deploying
    client.managed_environments.get.side_effect = ResourceNotFoundError("absent")
    with pytest.raises(DeployManagerError, match="Deployment failed: .*does not exist; provision"):
        await provider.deploy(IMAGE, "kestrel-az", _profile())
    client.managed_environments.begin_create_or_update.assert_not_called()
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_colliding_app_secret_names_are_refused(deploying):
    provider, client = deploying
    profile = _profile(secrets={"API_KEY": "a", "api-key": "b"})
    refs = {"API_KEY": _kv("a", V_NEW), "api-key": _kv("b", V_NEW)}
    with pytest.raises(DeployManagerError, match="both map to the app secret name 'api-key'"):
        await provider.deploy(IMAGE, "kestrel-az", profile, secrets=refs)
    provider._get_identity_client.assert_not_called()
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_a_value_in_place_of_a_reference_is_refused_without_echo(deploying):
    provider, client = deploying
    profile = _profile(secrets={"OPENAI_API_KEY": "kestrel-openai-key"})
    with pytest.raises(TypeError) as exc:
        await provider.deploy(IMAGE, "kestrel-az", profile,
                              secrets={"OPENAI_API_KEY": "sk-live-value"})
    assert "sk-live-value" not in str(exc.value)
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_a_secret_manager_reference_is_refused(deploying):
    provider, client = deploying
    profile = _profile(secrets={"K": "k"})
    with pytest.raises(InexactIdentityError, match="resolves key_vault references only"):
        await provider.deploy(
            IMAGE, "kestrel-az", profile,
            secrets={"K": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "k", "3")},
        )
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_a_declared_secret_without_a_reference_is_refused(deploying):
    provider, client = deploying
    profile = _profile(secrets={"K": "k"})
    with pytest.raises(DeployManagerError, match="no pinned reference was passed for declared secrets K"):
        await provider.deploy(IMAGE, "kestrel-az", profile)
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_a_tag_in_place_of_a_digest_is_refused(deploying):
    provider, client = deploying
    with pytest.raises(TypeError, match="must be an ImageDigestRef"):
        await provider.deploy(f"{REGISTRY}/kestrel:v1", "kestrel-az", _profile())
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_deploy_writes_the_declared_probes_through_the_shared_builder(deploying):
    provider, client = deploying
    profile = _profile(probes={"liveness": {"path": "/live", "period_seconds": 30}})

    await provider.deploy(IMAGE, "kestrel-az", profile)

    [container] = _sent_app(client).template.containers
    [probe] = container.probes
    assert (probe.type, probe.http_get.path, probe.http_get.port, probe.http_get.scheme) == (
        "Liveness", "/live", 8080, "HTTP",
    )
    assert probe.period_seconds == 30
    # Undeclared timings are not sent: the platform's defaults apply.
    assert probe.initial_delay_seconds is None and probe.failure_threshold is None


async def test_deploy_without_probes_sends_none(deploying):
    provider, client = deploying
    await provider.deploy(IMAGE, "kestrel-az", _profile())
    [container] = _sent_app(client).template.containers
    assert container.probes is None


async def test_deploy_refuses_a_probe_timing_outside_the_range_before_azure(deploying):
    provider, client = deploying
    profile = _profile(probes={"startup": {"path": "/live", "failure_threshold": 241}})
    with pytest.raises(DeployManagerError, match=r"failure_threshold = 241 is outside 1-240"):
        await provider.deploy(IMAGE, "kestrel-az", profile)
    client.container_apps.get.assert_not_called()
    client.container_apps.begin_create_or_update.assert_not_called()


async def test_deploy_refuses_secret_files_which_only_create_revision_mounts(deploying):
    provider, client = deploying
    profile = replace(_profile(), secret_files={"/x": "y"})
    with pytest.raises(DeployManagerError, match=r"mounted only by the release operations \(create_revision\)"):
        await provider.deploy(IMAGE, "kestrel-az", profile)
    client.container_apps.begin_create_or_update.assert_not_called()


# ---------------------------------------------------------------------------
# A missing SDK is refused by name on every release path
# ---------------------------------------------------------------------------


def test_registry_credentials_without_the_sdk_are_refused_by_name(monkeypatch):
    provider = AzureContainerProvider(subscription_id="sub-1", resource_group="app-rg")
    monkeypatch.setitem(sys.modules, "azure.identity", None)
    monkeypatch.setitem(sys.modules, "azure.core.exceptions", None)
    with pytest.raises(DeployManagerError, match="azure-identity not installed"):
        provider.registry_credentials(_profile(), f"{REGISTRY}/kestrel")


def test_resolve_without_the_sdk_is_refused_by_name(monkeypatch):
    provider = AzureContainerProvider(subscription_id="sub-1", resource_group="app-rg")
    provider._credential = MagicMock()
    monkeypatch.setitem(sys.modules, "azure.keyvault.secrets", None)
    monkeypatch.setitem(sys.modules, "azure.core.exceptions", None)
    with pytest.raises(DeployManagerError, match="azure-keyvault-secrets not installed"):
        provider.resolve_secret(_profile(), "k")


def test_identity_check_without_the_sdk_is_refused_by_name(monkeypatch):
    provider = AzureContainerProvider(subscription_id="sub-1", resource_group="app-rg")
    provider._credential = MagicMock()
    monkeypatch.setitem(sys.modules, "azure.mgmt.msi", None)
    monkeypatch.setitem(sys.modules, "azure.core.exceptions", None)
    with pytest.raises(DeployManagerError, match="azure-mgmt-msi not installed"):
        provider.preflight(_profile(), IMAGE, {})


# ---------------------------------------------------------------------------
# An Entra token goes to Azure Container Registry hosts only (review P2-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "registry",
    ["ghcr.io/org", "kestrelacr.azurecr.io.attacker.example", "gcr.io/p", "attacker.example"],
)
def test_non_acr_registry_is_refused(registry):
    with pytest.raises(DeployManagerError, match="is not an Azure Container Registry"):
        require_registry(_profile(registry=registry))


@pytest.mark.parametrize("registry", [REGISTRY, "kestrelacr.azurecr.io/team", "kestrel-a1b2c3.azurecr.io"])
def test_acr_registries_are_accepted(registry):
    assert require_registry(_profile(registry=registry)) == registry


def test_no_token_is_exchanged_with_another_host(provider, monkeypatch):
    provider._credential.get_token.return_value = SimpleNamespace(token="aad-token")
    seen = _exchange(monkeypatch, lambda r: httpx.Response(200, json={"refresh_token": "rt"}))
    with pytest.raises(DeployManagerError, match="is not an Azure Container Registry"):
        provider.registry_credentials(None, "ghcr.io/org/kestrel")
    provider._credential.get_token.assert_not_called()
    assert seen == []


# ---------------------------------------------------------------------------
# A value-shaped entry is never echoed (review P2-4)
# ---------------------------------------------------------------------------


VALUE_SHAPED = "sk-proj-abc123def456"


def test_missing_secret_does_not_echo_the_entry(provider):
    _vault(provider, error=ResourceNotFoundError(f"Secret not found: {VALUE_SHAPED}"))
    with pytest.raises(DeployManagerError) as exc:
        provider.resolve_secret(_profile(), VALUE_SHAPED)
    assert VALUE_SHAPED not in str(exc.value)


def test_unreadable_vault_does_not_echo_the_entry(provider):
    _vault(provider, error=HttpResponseError(f"Forbidden: /secrets/{VALUE_SHAPED}/versions"))
    with pytest.raises(DeployManagerError) as exc:
        provider.resolve_secret(_profile(), VALUE_SHAPED)
    assert VALUE_SHAPED not in str(exc.value)
    assert "HttpResponseError" in str(exc.value)
