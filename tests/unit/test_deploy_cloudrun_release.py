"""Cloud Run under the release contract (#4412 L2).

rv-4412-1 items 1 and 2, au-4412-1 C1: Cloud Run's registry is the
profile's ``registry`` or ``gcr.io/<project>``, read back with a Google
access token; its secret store is Secret Manager, and every ``[secrets]``
entry is pinned to one enabled version number, never ``latest``. The
Secret Manager client and the Google credential chain are fakes.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("google.cloud.secretmanager", reason="google-cloud-secret-manager not installed")

from google.api_core import exceptions as gcp_exc  # noqa: E402
from google.auth.exceptions import DefaultCredentialsError  # noqa: E402
from google.cloud.secretmanager import SecretVersion  # noqa: E402

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    ContractOperation,
    InexactIdentityError,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.models import (  # noqa: E402
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider  # noqa: E402

PROJECT = "test-project"
ENABLED = SecretVersion.State.ENABLED


def _profile(**overrides) -> DeploymentProfile:
    values = dict(
        provider=DeployProviderType.CLOUD_RUN,
        service_name="kestrel-dev",
        region="us-central1",
        gcp_project_id=PROJECT,
    )
    values.update(overrides)
    return DeploymentProfile(**values)


def _sm(name: str, version: str) -> VersionedSecretRef:
    return VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, name, version)


@pytest.fixture
def provider() -> CloudRunProvider:
    provider = CloudRunProvider(project_id=PROJECT)
    provider._secret_client = MagicMock(spec=["get_secret_version", "get_secret",
                                              "create_secret", "add_secret_version"])
    return provider


def _answer(provider, name: str, state=ENABLED):
    provider._secret_client.get_secret_version.return_value = SimpleNamespace(
        name=name, state=state
    )


def test_declares_push_sync_and_resolve():
    ops = CloudRunProvider.contract_operations
    assert {ContractOperation.PUSH_IMAGE, ContractOperation.SYNC_SECRETS,
            ContractOperation.RESOLVE_SECRET} <= ops
    assert CloudRunProvider.secret_store_kind is SecretStoreKind.SECRET_MANAGER


# ---------------------------------------------------------------------------
# ImageRegistry
# ---------------------------------------------------------------------------


def test_repository_defaults_to_the_projects_gcr(provider):
    assert provider.image_repository(None, "kestrel") == "gcr.io/test-project/kestrel"
    assert provider.image_repository(_profile(), "kestrel") == "gcr.io/test-project/kestrel"


def test_profile_registry_wins(provider):
    profile = _profile(registry="us-docker.pkg.dev/test-project/kestrel")
    assert provider.image_repository(profile, "kestrel") == (
        "us-docker.pkg.dev/test-project/kestrel/kestrel"
    )


def test_registry_credentials_are_a_fresh_access_token(provider, monkeypatch):
    creds = MagicMock()
    creds.token = "ya29.short-lived"
    calls = []

    def default(scopes):
        calls.append(scopes)
        return creds, PROJECT

    monkeypatch.setattr("google.auth.default", default)
    credentials = provider.registry_credentials(None, "gcr.io/test-project/kestrel")
    assert calls == [["https://www.googleapis.com/auth/cloud-platform"]]
    creds.refresh.assert_called_once()
    assert (credentials.username, credentials.password) == ("oauth2accesstoken", "ya29.short-lived")


def test_no_google_credentials_is_refused_by_name(provider, monkeypatch):
    def default(scopes):
        raise DefaultCredentialsError("no ADC")

    monkeypatch.setattr("google.auth.default", default)
    with pytest.raises(DeployManagerError, match="no Google credentials to read gcr.io/test-project/kestrel"):
        provider.registry_credentials(None, "gcr.io/test-project/kestrel")


def test_push_authentication_runs_nothing(provider):
    """docker's gcloud credential helper authenticates the push."""
    def runner(*args, **kwargs):
        raise AssertionError("no command should run")

    provider.authenticate_push(None, "gcr.io/test-project/kestrel", runner)


# ---------------------------------------------------------------------------
# SecretStore: resolve pins a version number
# ---------------------------------------------------------------------------


def test_bare_name_pins_the_current_version_number(provider):
    _answer(provider, "projects/123456/secrets/kestrel-openai-key/versions/7")
    assert provider.resolve_secret(_profile(), "kestrel-openai-key") == _sm("kestrel-openai-key", "7")
    provider._secret_client.get_secret_version.assert_called_once_with(
        request={"name": "projects/test-project/secrets/kestrel-openai-key/versions/latest"}
    )
    # Metadata only: no payload is read.
    assert not hasattr(provider._secret_client, "access_secret_version")


def test_pinned_version_is_checked_and_kept(provider):
    _answer(provider, "projects/123456/secrets/k/versions/3")
    assert provider.resolve_secret(_profile(), "k:3") == _sm("k", "3")
    provider._secret_client.get_secret_version.assert_called_once_with(
        request={"name": "projects/test-project/secrets/k/versions/3"}
    )


@pytest.mark.parametrize("reference", ["k:latest", "k:LATEST", "k:current"])
def test_alias_is_refused_before_the_api(provider, reference):
    with pytest.raises(InexactIdentityError, match="pins the moving alias"):
        provider.resolve_secret(_profile(), reference)
    provider._secret_client.get_secret_version.assert_not_called()


@pytest.mark.parametrize(
    "reference",
    ["projects/p/secrets/k/versions/1", "${OPENAI_KEY}", "k:1:2", "", "k:" + "f" * 32],
)
def test_non_reference_is_refused_before_the_api(provider, reference):
    with pytest.raises(InexactIdentityError):
        provider.resolve_secret(_profile(), reference)
    provider._secret_client.get_secret_version.assert_not_called()


def test_missing_version_is_refused(provider):
    provider._secret_client.get_secret_version.side_effect = gcp_exc.NotFound("absent")
    with pytest.raises(DeployManagerError, match="project 'test-project' has no version 4 of the secret this entry names"):
        provider.resolve_secret(_profile(), "k:4")


def test_failed_lookup_is_refused(provider):
    provider._secret_client.get_secret_version.side_effect = gcp_exc.PermissionDenied("no")
    with pytest.raises(DeployManagerError, match=r"lookup of the current version of the secret this entry names .*failed \(PermissionDenied, HTTP 403\)"):
        provider.resolve_secret(_profile(), "k")


@pytest.mark.parametrize("state", [SecretVersion.State.DISABLED, SecretVersion.State.DESTROYED])
def test_version_that_is_not_enabled_is_refused(provider, state):
    _answer(provider, "projects/123456/secrets/k/versions/2", state=state)
    with pytest.raises(DeployManagerError, match=f"is {state.name}, not ENABLED"):
        provider.resolve_secret(_profile(), "k")


def test_answer_for_another_secret_is_refused(provider):
    _answer(provider, "projects/123456/secrets/other/versions/2")
    with pytest.raises(DeployManagerError, match="not a version of 'k'"):
        provider.resolve_secret(_profile(), "k")


def test_answer_for_another_version_is_refused(provider):
    _answer(provider, "projects/123456/secrets/k/versions/5")
    with pytest.raises(DeployManagerError, match="answered version 5 .* asked for version 4"):
        provider.resolve_secret(_profile(), "k:4")


def test_answer_that_is_still_an_alias_is_refused(provider):
    _answer(provider, "projects/123456/secrets/k/versions/latest")
    with pytest.raises(InexactIdentityError, match="version 'latest' is a moving alias"):
        provider.resolve_secret(_profile(), "k")


# ---------------------------------------------------------------------------
# SecretStore: sync adds versions and reports the pinned ref
# ---------------------------------------------------------------------------


@pytest.fixture
def sync_client(provider):
    client = MagicMock()
    client.common_project_path.side_effect = lambda project: f"projects/{project}"
    client.secret_path.side_effect = lambda project, name: f"projects/{project}/secrets/{name}"
    provider._secret_client = client
    return client


def test_sync_secrets_adds_a_version_per_value_and_pins_it(provider, sync_client):
    client = sync_client
    client.add_secret_version.side_effect = [
        SimpleNamespace(name="projects/123456/secrets/a/versions/4"),
        SimpleNamespace(name="projects/123456/secrets/b/versions/1"),
    ]
    results = provider.sync_secrets(None, {"a": "value-a", "b": "value-b"})
    assert [r.ref for r in results] == [_sm("a", "4"), _sm("b", "1")]
    assert client.add_secret_version.call_count == 2


def test_sync_secrets_dry_run_adds_nothing(provider, sync_client):
    results = provider.sync_secrets(None, {"a": "value-a"}, dry_run=True)
    sync_client.add_secret_version.assert_not_called()
    sync_client.create_secret.assert_not_called()
    assert [r.ref for r in results] == [None]


def test_registry_credentials_without_google_auth_are_refused_by_name(provider, monkeypatch):
    monkeypatch.setitem(sys.modules, "google.auth", None)
    with pytest.raises(DeployManagerError, match="google-auth not installed"):
        provider.registry_credentials(None, "gcr.io/test-project/kestrel")


# ---------------------------------------------------------------------------
# A Google access token goes to Google registries only (review P2-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "registry",
    ["ghcr.io/org", "gcr.io.attacker.example/p", "docker.io/library", "kestrelacr.azurecr.io"],
)
def test_non_google_registry_is_refused(provider, registry):
    with pytest.raises(DeployManagerError, match="is not a Google registry"):
        provider.image_repository(_profile(registry=registry), "kestrel")


@pytest.mark.parametrize(
    "registry",
    ["gcr.io/p", "us.gcr.io/p", "eu.gcr.io/p", "us-docker.pkg.dev/p/repo",
     "europe-west4-docker.pkg.dev/p/repo"],
)
def test_google_registries_are_accepted(provider, registry):
    assert provider.image_repository(_profile(registry=registry), "kestrel") == f"{registry}/kestrel"


def test_no_token_is_minted_for_another_host(provider, monkeypatch):
    def default(scopes):
        raise AssertionError("a token was minted for a non-Google registry")

    monkeypatch.setattr("google.auth.default", default)
    with pytest.raises(DeployManagerError, match="is not a Google registry"):
        provider.registry_credentials(None, "ghcr.io/org/kestrel")


# ---------------------------------------------------------------------------
# A value-shaped entry is never echoed (review P2-4)
# ---------------------------------------------------------------------------


VALUE_SHAPED = "sk-proj-abc123def456"


def test_missing_secret_does_not_echo_the_entry(provider):
    provider._secret_client.get_secret_version.side_effect = gcp_exc.NotFound(
        f"Secret [projects/p/secrets/{VALUE_SHAPED}] not found"
    )
    with pytest.raises(DeployManagerError) as exc:
        provider.resolve_secret(_profile(), VALUE_SHAPED)
    assert VALUE_SHAPED not in str(exc.value)


def test_failed_lookup_does_not_echo_the_entry(provider):
    provider._secret_client.get_secret_version.side_effect = gcp_exc.PermissionDenied(
        f"Permission denied on resource 'projects/p/secrets/{VALUE_SHAPED}/versions/latest'"
    )
    with pytest.raises(DeployManagerError) as exc:
        provider.resolve_secret(_profile(), VALUE_SHAPED)
    assert VALUE_SHAPED not in str(exc.value)
    assert "PermissionDenied" in str(exc.value)


def test_alias_refusal_does_not_echo_the_entry(provider):
    with pytest.raises(InexactIdentityError) as exc:
        provider.resolve_secret(_profile(), f"{VALUE_SHAPED}:latest")
    assert VALUE_SHAPED not in str(exc.value)
