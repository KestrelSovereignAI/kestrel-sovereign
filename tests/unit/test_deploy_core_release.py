"""``DeployManager.deploy_profile`` under the release contract (#4412 L2).

The secret-file resolver a release uses (#4412 L3b) is tested at the end.

The manager refuses a moving tag, asks the backend's registry for the
digest of the concrete tag, pins every ``[secrets]`` entry through the
backend's store, and only then creates a session and deploys, passing
the digest and the refs, never the profile's strings (rv-4412-1 items 1
and 2, X1, X2). The backend is :class:`FakeReleaseBackend`; the readiness
probe is stubbed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from kestrel_sovereign.features.deploy.contract import (
    ContractOperation,
    ImageDigestRef,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.manager import DeployManager
from kestrel_sovereign.features.deploy.models import (
    DeployManagerError,
    ReadinessCheck,
    ReadinessStatus,
)
from kestrel_sovereign.features.deploy.registry import RegistryError
from tests.shared.fake_release_backend import FAKE_DIGEST, FakeReleaseBackend


def _config(secrets: Dict[str, Any] | None = None) -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "provider": "cloudrun",
        "service_name": "kestrel-rel",
        "region": "us-central1",
        "gcp_project_id": "test-project",
        "persistence_mode": "ephemeral_demo",
        "max_instances": 1,
        "env_vars": {"KESTREL_DEPLOYMENT_PERSISTENCE": "ephemeral_demo"},
    }
    if secrets is not None:
        profile["secrets"] = secrets
    return {"manager": {"gcp_project_id": "test-project"}, "profiles": {"rel": profile}}


def _manager(config, monkeypatch, backend=None):
    manager = DeployManager(config=config)
    backend = backend or FakeReleaseBackend()
    monkeypatch.setattr(manager, "_get_provider", lambda *a, **kw: backend)
    # Every session the deploy creates, even one a failure later removes.
    manager.sessions_created = []
    add_session = manager.add_session

    async def recording_add_session(session):
        manager.sessions_created.append(session.service_name)
        await add_session(session)

    monkeypatch.setattr(manager, "add_session", recording_add_session)

    async def ready(*_args, **_kwargs):
        return ReadinessCheck(status=ReadinessStatus.READY, gate="stubbed")

    monkeypatch.setattr(manager, "_verify_health", ready)
    return manager, backend


async def test_deploy_pins_the_digest_and_every_secret(monkeypatch):
    manager, backend = _manager(
        _config({"OPENAI_API_KEY": "kestrel-openai-key", "STRIPE_KEY": "kestrel-stripe:4"}),
        monkeypatch,
    )

    result = await manager.deploy_profile("rel", tag="v2.0.0")

    assert result["success"] is True, result
    assert manager.sessions_created == ["kestrel-rel"]
    assert backend.digest_reads == [("kestrel", "v2.0.0")]
    assert backend.resolved == ["kestrel-openai-key", "kestrel-stripe:4"]
    (call,) = backend.deploy_calls
    assert call["image"] == ImageDigestRef("gcr.io/test-project/kestrel", FAKE_DIGEST)
    assert call["secrets"] == {
        "OPENAI_API_KEY": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "kestrel-openai-key", "1"),
        "STRIPE_KEY": VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "kestrel-stripe", "4"),
    }
    assert result["image"] == f"gcr.io/test-project/kestrel@{FAKE_DIGEST}"
    assert result["secret_refs"] == {
        "OPENAI_API_KEY": "kestrel-openai-key:1",
        "STRIPE_KEY": "kestrel-stripe:4",
    }


async def test_secret_substitution_is_refused_without_echoing_it(monkeypatch):
    monkeypatch.setenv("LEAKED_VALUE", "sk-live-should-not-appear")
    manager, backend = _manager(_config({"OPENAI_API_KEY": "${LEAKED_VALUE}"}), monkeypatch)

    result = await manager.deploy_profile("rel", tag="v2.0.0")

    assert result["success"] is False
    assert "secrets.OPENAI_API_KEY uses ${...} substitution" in result["error"]
    assert "sk-live-should-not-appear" not in result["error"]
    assert "LEAKED_VALUE" not in result["error"]
    assert backend.resolved == [] and backend.deploy_calls == []
    assert manager.sessions_created == []


async def test_non_string_secret_entry_is_refused(monkeypatch):
    manager, backend = _manager(_config({"OPENAI_API_KEY": 42}), monkeypatch)
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is False
    assert "secrets.OPENAI_API_KEY must be a string naming a secret" in result["error"]
    assert backend.deploy_calls == []


async def test_store_refusal_names_the_profile_key(monkeypatch):
    manager, backend = _manager(_config({"OPENAI_API_KEY": "k:latest"}), monkeypatch)
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is False
    assert result["error"].startswith("profile 'rel' secrets.OPENAI_API_KEY: ")
    assert "moving alias" in result["error"]
    assert backend.deploy_calls == []


@pytest.mark.parametrize("tag", ["latest", "current", ""])
async def test_moving_tag_is_refused_before_the_backend(monkeypatch, tag):
    manager, backend = _manager(_config(), monkeypatch)
    result = await manager.deploy_profile("rel", tag=tag)
    assert result["success"] is False
    assert result["error"].startswith("Refusing to deploy 'rel': image tag")
    assert backend.digest_reads == [] and backend.deploy_calls == []


async def test_digest_failure_leaves_no_session(monkeypatch):
    class NoManifest(FakeReleaseBackend):
        def image_digest(self, profile, image_name, tag, *, require_index=False):
            raise RegistryError(f"registry gcr.io has no manifest for {image_name}:{tag}")

    manager, backend = _manager(_config({"K": "k"}), monkeypatch, NoManifest())
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is False
    assert "has no manifest for kestrel:v2.0.0" in result["error"]
    assert backend.resolved == [] and backend.deploy_calls == []
    # Refused before a session exists, not created and then cleaned up.
    assert manager.sessions_created == []


async def test_secret_failure_leaves_no_session(monkeypatch):
    class NoSecret(FakeReleaseBackend):
        def resolve_secret(self, profile, reference):
            from kestrel_sovereign.features.deploy.models import DeployManagerError

            raise DeployManagerError(f"Secret Manager has no current version of secret {reference!r}")

    manager, backend = _manager(_config({"K": "k"}), monkeypatch, NoSecret())
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is False
    assert "secrets.K: Secret Manager has no current version" in result["error"]
    assert backend.deploy_calls == []
    assert manager.sessions_created == []


@pytest.mark.parametrize(
    "missing, secrets",
    [
        (ContractOperation.PUSH_IMAGE, None),
        (ContractOperation.RESOLVE_SECRET, {"K": "k"}),
        (ContractOperation.DEPLOY, None),
    ],
)
async def test_backend_that_does_not_declare_an_operation_is_refused(monkeypatch, missing, secrets):
    class Undeclared(FakeReleaseBackend):
        contract_operations = FakeReleaseBackend.contract_operations - {missing}

    manager, backend = _manager(_config(secrets), monkeypatch, Undeclared())
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is False
    assert f"does not declare {missing.value}" in result["error"]
    assert backend.digest_reads == [] and backend.deploy_calls == []


async def test_profile_without_secrets_does_not_need_resolve(monkeypatch):
    class NoResolve(FakeReleaseBackend):
        contract_operations = FakeReleaseBackend.contract_operations - {
            ContractOperation.RESOLVE_SECRET
        }

    manager, backend = _manager(_config(), monkeypatch, NoResolve())
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is True, result
    assert backend.deploy_calls[0]["secrets"] == {}
    assert result["secret_refs"] == {}


@pytest.mark.parametrize("mode, image", [("agent", "frinz"), ("multi_agent", "frinz-multi_agent")])
async def test_deploy_reads_back_the_image_its_profile_build_produces(monkeypatch, mode, image):
    """One source (#4412 L2c): the digest a deploy reads back is the image
    ``kestrel deploy build --profile`` builds for that profile."""
    config = _config()
    config["manager"]["image_name"] = "frinz"
    config["profiles"]["rel"].update(deployment_mode=mode, dockerfile="Dockerfile")
    manager, backend = _manager(config, monkeypatch)
    result = await manager.deploy_profile("rel", tag="v2.0.0")
    assert result["success"] is True, result
    target = manager.build_target_for("rel")
    assert (target.image_name, target.dockerfile) == (image, Path("Dockerfile"))
    assert backend.digest_reads == [(target.image_name, "v2.0.0")]


# ---------------------------------------------------------------------------
# Secret files are pinned by the release, never by the backend (#4412 L3b)
# ---------------------------------------------------------------------------

ROOT_FILE = "/var/run/app-governance/root.did.json"
KEY_FILE = "/var/run/app-governance/key.pem"


def _file_config(secret_files: Dict[str, Any], secrets: Dict[str, Any] | None = None):
    config = _config(secrets)
    config["profiles"]["rel"]["secret_files"] = secret_files
    return config


def _resolve_files(manager, backend):
    return manager._resolve_secret_file_refs(backend, "rel", manager.get_profile("rel"))


def test_each_secret_file_is_pinned_through_the_backend_store(monkeypatch):
    manager, backend = _manager(
        _file_config({ROOT_FILE: "app-root", KEY_FILE: "app-key:7"}), monkeypatch
    )

    refs = _resolve_files(manager, backend)

    assert refs == {
        ROOT_FILE: VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "app-root", "1"),
        KEY_FILE: VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, "app-key", "7"),
    }
    assert backend.resolved == ["app-root", "app-key:7"]


def test_secret_refs_cover_secrets_only_and_file_refs_cover_files_only(monkeypatch):
    manager, backend = _manager(
        _file_config({ROOT_FILE: "app-root"}, {"OPENAI_API_KEY": "kestrel-openai-key"}), monkeypatch
    )
    profile = manager.get_profile("rel")

    assert set(manager._resolve_secret_refs(backend, "rel", profile)) == {"OPENAI_API_KEY"}
    assert set(manager._resolve_secret_file_refs(backend, "rel", profile)) == {ROOT_FILE}


@pytest.mark.parametrize("exported", [True, False])
def test_a_substituted_secret_file_entry_is_refused_without_echoing_it(monkeypatch, exported):
    # secret_files are ${VAR}-expanded when the config loads, so the
    # configured entry is what shows the substitution.
    if exported:
        monkeypatch.setenv("APP_ROOT_SECRET", "sk-live-should-not-appear")
    else:
        monkeypatch.delenv("APP_ROOT_SECRET", raising=False)
    manager, backend = _manager(_file_config({ROOT_FILE: "${APP_ROOT_SECRET}"}), monkeypatch)

    with pytest.raises(DeployManagerError, match=r"secret_files\./var/run/app-governance/root\.did\.json uses \$\{\.\.\.\} substitution") as refused:
        _resolve_files(manager, backend)

    assert "sk-live-should-not-appear" not in str(refused.value)
    assert "APP_ROOT_SECRET" not in str(refused.value)
    assert backend.resolved == []


def test_a_non_string_secret_file_entry_is_refused(monkeypatch):
    manager, backend = _manager(_file_config({ROOT_FILE: 7}), monkeypatch)
    with pytest.raises(DeployManagerError, match="secret_files./var/run/app-governance/root.did.json must be a string"):
        _resolve_files(manager, backend)


def test_a_store_refusal_names_the_file(monkeypatch):
    manager, backend = _manager(_file_config({ROOT_FILE: "app-root:latest"}), monkeypatch)
    with pytest.raises(DeployManagerError) as refused:
        _resolve_files(manager, backend)
    assert str(refused.value).startswith(f"profile 'rel' secret_files.{ROOT_FILE}: ")
    assert "moving alias" in str(refused.value)
