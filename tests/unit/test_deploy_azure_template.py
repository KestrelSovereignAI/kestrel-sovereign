"""What an Azure release revision carries besides its image (#4412 L3b).

``create_revision`` mounts the profile's ``secret_files`` and writes its
declared ``probes``:

* each secret file is a pinned Key Vault version (X2), read as the profile's
  managed identity through an app secret named for that version, and
  projected by a Secret volume into the file's directory, one volume per
  directory;
* the caller pins every file (``secret_file_refs``); the backend resolves
  nothing, refuses a declared file it was not given, and refuses
  ``secret_file_adoptions``, which only Cloud Run has;
* each declared probe is an HTTP GET probe with the declared timings, and a
  timing outside Container Apps' range is refused before Azure is called;
* the holding revision quiesce creates mounts nothing and declares no probe,
  even after a release revision did.

Every Azure call goes to ``tests.shared.fake_container_apps``, which applies
a template as a JSON merge patch and rejects a mount or Secret volume that
names nothing.
"""

from __future__ import annotations

import dataclasses
from datetime import timedelta
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("azure.mgmt.appcontainers", reason="cloud extra not installed")

from azure.mgmt.appcontainers.models import Secret  # noqa: E402

from kestrel_sovereign.features.deploy.contract import (  # noqa: E402
    RevisionId,
    SecretStoreKind,
    VersionedSecretRef,
)
from kestrel_sovereign.features.deploy.models import DeployManagerError  # noqa: E402
from kestrel_sovereign.features.deploy.probes import ProbeDeclarationError  # noqa: E402
from kestrel_sovereign.features.deploy.secrets import secret_file_volume_name  # noqa: E402
from tests.shared.fake_container_apps import SeededRelease  # noqa: E402

WAIT = dict(drain_timeout=timedelta(seconds=5), poll_interval=timedelta(0))
#: Frinz's sovereign trust root: a DID document in Key Vault, read as a file.
ROOT_DIRECTORY = "/var/run/frinz-governance"
ROOT_PATH = f"{ROOT_DIRECTORY}/sovereign-root.did.json"
ROOT_SECRET = "frinz-sovereign-root"
ROOT_VERSION = "c" * 32
ROOT_APP_SECRET = f"{ROOT_SECRET}-{ROOT_VERSION}"
#: Frinz's probes: startup on /live with up to 10 minutes to pass, then liveness.
FRINZ_PROBES = {
    "startup": {"path": "/live", "period_seconds": 10, "timeout_seconds": 5, "failure_threshold": 60},
    "liveness": {
        "path": "/live",
        "initial_delay_seconds": 45,
        "period_seconds": 30,
        "timeout_seconds": 5,
        "failure_threshold": 3,
    },
}


def _kv(name: str, version: str) -> VersionedSecretRef:
    return VersionedSecretRef(SecretStoreKind.KEY_VAULT, name, version)


ROOT_REF = _kv(ROOT_SECRET, ROOT_VERSION)


@pytest.fixture
def seeded() -> SeededRelease:
    return SeededRelease()


@pytest.fixture
def frinz(seeded: SeededRelease) -> SeededRelease:
    """The seeded app released with Frinz's trust-root file and probes."""
    seeded.profile = dataclasses.replace(
        seeded.profile,
        env_vars={"KESTREL_SOVEREIGN_TRUST_ROOT_PATH": ROOT_PATH},
        secret_files={ROOT_PATH: ROOT_SECRET},
        probes=FRINZ_PROBES,
    )
    return seeded


async def _create(
    seeded: SeededRelease,
    files: Optional[Dict[str, VersionedSecretRef]],
    suffix: str = "rel-1",
    **kwargs: Any,
) -> RevisionId:
    return await seeded.provider.create_revision(
        seeded.new_image, seeded.profile, seeded.refs,
        revision_suffix=suffix, secret_file_refs=files, **kwargs,
    )


def _updates(seeded: SeededRelease) -> List[Dict[str, Any]]:
    """The body of every container app update the provider sent, in order."""
    return [kwargs["body"] for call, kwargs in seeded.fake.calls
            if call == "container_apps.begin_update"]


def _container(body: Dict[str, Any]) -> Dict[str, Any]:
    [container] = body["properties"]["template"]["containers"]
    return container


# ---------------------------------------------------------------------------
# secret_files: pinned app secrets in Secret volumes
# ---------------------------------------------------------------------------


async def test_a_secret_file_is_its_pinned_version_mounted_at_its_directory(frinz):
    created = await _create(frinz, {ROOT_PATH: ROOT_REF})

    [body] = _updates(frinz)
    configuration = body["properties"]["configuration"]
    # Read as the profile's identity, from exactly the pinned version (X2).
    assert {
        "name": ROOT_APP_SECRET,
        "keyVaultUrl": f"{frinz.vault}/secrets/{ROOT_SECRET}/{ROOT_VERSION}",
        "identity": frinz.identity,
    } in configuration["secrets"]
    volume = secret_file_volume_name(ROOT_DIRECTORY)
    template = body["properties"]["template"]
    assert template["volumes"] == [
        {
            "name": volume,
            "storageType": "Secret",
            "secrets": [{"secretRef": ROOT_APP_SECRET, "path": "sovereign-root.did.json"}],
        }
    ]
    container = _container(body)
    assert container["volumeMounts"] == [{"volumeName": volume, "mountPath": ROOT_DIRECTORY}]
    assert {"name": "KESTREL_SOVEREIGN_TRUST_ROOT_PATH", "value": ROOT_PATH} in container["env"]
    # Container Apps accepted the template: the mount and the secret it names exist.
    revision = frinz.fake._revision(frinz.service, created.name)
    assert [v.name for v in revision.template.volumes] == [volume]


async def test_files_in_one_directory_share_one_volume_and_each_directory_has_its_own(frinz):
    files = {
        ROOT_PATH: ROOT_REF,
        f"{ROOT_DIRECTORY}/audit.pem": _kv("frinz-audit-cert", "d" * 32),
        "/etc/frinz/tls/key.pem": _kv("frinz-tls-key", "e" * 32),
    }
    frinz.profile = dataclasses.replace(
        frinz.profile,
        secret_files={ROOT_PATH: ROOT_SECRET, f"{ROOT_DIRECTORY}/audit.pem": "frinz-audit-cert",
                      "/etc/frinz/tls/key.pem": "frinz-tls-key"},
    )

    await _create(frinz, files)

    [body] = _updates(frinz)
    volumes = {v["name"]: v for v in body["properties"]["template"]["volumes"]}
    governance = volumes.pop(secret_file_volume_name(ROOT_DIRECTORY))
    assert governance["secrets"] == [
        {"secretRef": f"frinz-audit-cert-{'d' * 32}", "path": "audit.pem"},
        {"secretRef": ROOT_APP_SECRET, "path": "sovereign-root.did.json"},
    ]
    [tls] = volumes.values()
    assert tls["name"] == secret_file_volume_name("/etc/frinz/tls")
    assert tls["secrets"] == [{"secretRef": f"frinz-tls-key-{'e' * 32}", "path": "key.pem"}]
    assert sorted(m["mountPath"] for m in _container(body)["volumeMounts"]) == [
        "/etc/frinz/tls", ROOT_DIRECTORY,
    ]


async def test_an_earlier_release_keeps_the_file_version_it_mounted(frinz):
    earlier = Secret(
        name=f"{ROOT_SECRET}-{'b' * 32}",
        key_vault_url=f"{frinz.vault}/secrets/{ROOT_SECRET}/{'b' * 32}",
        identity=frinz.identity,
    )
    frinz.app().configuration.secrets = [earlier]

    await _create(frinz, {ROOT_PATH: ROOT_REF})

    [body] = _updates(frinz)
    names = [s["name"] for s in body["properties"]["configuration"]["secrets"]]
    assert names[0] == earlier.name
    assert ROOT_APP_SECRET in names


async def test_a_file_and_an_env_var_pinning_one_version_share_its_app_secret(frinz):
    # FRINZ_SOVEREIGN_ROOT -> frinz-sovereign-root-<v>: the file's app secret name.
    frinz.profile = dataclasses.replace(
        frinz.profile, secrets={**frinz.profile.secrets, "FRINZ_SOVEREIGN_ROOT": ROOT_SECRET}
    )
    frinz.refs = {**frinz.refs, "FRINZ_SOVEREIGN_ROOT": ROOT_REF}

    await _create(frinz, {ROOT_PATH: ROOT_REF})

    [body] = _updates(frinz)
    names = [s["name"] for s in body["properties"]["configuration"]["secrets"]]
    assert names.count(ROOT_APP_SECRET) == 1
    assert {"name": "FRINZ_SOVEREIGN_ROOT", "secretRef": ROOT_APP_SECRET} in _container(body)["env"]


async def test_a_file_and_an_env_var_naming_one_app_secret_for_two_versions_are_refused(frinz):
    frinz.profile = dataclasses.replace(
        frinz.profile, secrets={**frinz.profile.secrets, "FRINZ_SOVEREIGN_ROOT": "other-secret"}
    )
    frinz.refs = {**frinz.refs, "FRINZ_SOVEREIGN_ROOT": _kv("other-secret", ROOT_VERSION)}

    with pytest.raises(DeployManagerError, match=f"map to the app secret name '{ROOT_APP_SECRET}'"):
        await _create(frinz, {ROOT_PATH: ROOT_REF})
    assert _updates(frinz) == []


async def test_a_declared_file_that_was_not_pinned_is_refused_before_azure(frinz):
    with pytest.raises(
        DeployManagerError, match=f"no pinned reference was passed for declared secret_files {ROOT_PATH}"
    ):
        await _create(frinz, None)
    assert frinz.fake.calls == []


async def test_a_profile_with_only_secret_files_and_no_vault_is_refused_before_azure(frinz):
    """The preflight counts the files as secrets: the vault is required up front."""
    frinz.profile = dataclasses.replace(frinz.profile, secrets={}, key_vault_url=None)
    frinz.refs = {}
    with pytest.raises(DeployManagerError, match="names secrets but sets no key_vault_url"):
        await _create(frinz, {ROOT_PATH: ROOT_REF})
    assert frinz.fake.calls == []


async def test_a_file_named_by_a_string_not_a_pinned_ref_is_refused_before_azure(frinz):
    with pytest.raises(TypeError, match="must be a VersionedSecretRef"):
        await _create(frinz, {ROOT_PATH: f"{ROOT_SECRET}:{ROOT_VERSION}"})
    assert frinz.fake.calls == []


async def test_secret_file_adoptions_are_refused_by_name(frinz):
    frinz.profile = dataclasses.replace(
        frinz.profile, secret_file_adoptions={ROOT_PATH: "manual-volume"}
    )
    with pytest.raises(DeployManagerError, match="secret_file_adoptions is supported only on Cloud Run"):
        await _create(frinz, {ROOT_PATH: ROOT_REF})
    assert frinz.fake.calls == []


@pytest.mark.parametrize(
    "path",
    [
        "var/run/frinz/root.json",  # relative
        "/var/run/frinz/",  # a directory
        "/var/run/../frinz/root.json",  # not normalised
        "/var/run/./root.json",
        "/var//run/root.json",
        "//var/run/root.json",
        "/root.json",  # its directory would be /
        "/var/run/a:b/root.json",  # a mount path holds no ':'
        "/var/run/frinz/root\n.json",
    ],
)
async def test_a_path_that_is_not_absolute_and_normalised_is_refused_by_name(frinz, path):
    frinz.profile = dataclasses.replace(frinz.profile, secret_files={path: ROOT_SECRET})
    with pytest.raises(DeployManagerError, match="is not an absolute, normalised path") as refused:
        await _create(frinz, {path: ROOT_REF})
    assert repr(path) in str(refused.value)
    assert frinz.fake.calls == []


async def test_a_path_that_is_not_a_string_is_refused_before_azure(frinz):
    with pytest.raises(TypeError, match="secret ref key must be a str, not int"):
        await _create(frinz, {ROOT_PATH: ROOT_REF, 7: ROOT_REF})
    assert frinz.fake.calls == []


async def test_directories_inside_each_other_are_refused(frinz):
    files = {f"{ROOT_DIRECTORY}/root.json": ROOT_REF, f"{ROOT_DIRECTORY}/keys/key.pem": ROOT_REF}
    frinz.profile = dataclasses.replace(frinz.profile, secret_files=dict.fromkeys(files, ROOT_SECRET))
    with pytest.raises(DeployManagerError, match=f"mount {ROOT_DIRECTORY} and {ROOT_DIRECTORY}/keys"):
        await _create(frinz, files)
    assert frinz.fake.calls == []


async def test_a_revision_without_files_sends_no_mounts_and_an_empty_volume_list(seeded):
    await _create(seeded, None)

    [body] = _updates(seeded)
    # Sent empty, not left out: a merge patch would keep the previous volumes.
    assert body["properties"]["template"]["volumes"] == []
    container = _container(body)
    assert "volumeMounts" not in container
    assert "probes" not in container


# ---------------------------------------------------------------------------
# probes: declared HTTP probes, timings as declared
# ---------------------------------------------------------------------------


async def test_the_declared_probes_are_written_as_http_probes(frinz):
    await _create(frinz, {ROOT_PATH: ROOT_REF})

    [body] = _updates(frinz)
    http_get = {"path": "/live", "port": 8080, "scheme": "HTTP"}
    assert _container(body)["probes"] == [
        # No initial delay was declared, so none is sent: the platform's applies.
        {"type": "Startup", "httpGet": http_get, "periodSeconds": 10, "timeoutSeconds": 5,
         "failureThreshold": 60},
        {"type": "Liveness", "httpGet": http_get, "initialDelaySeconds": 45, "periodSeconds": 30,
         "timeoutSeconds": 5, "failureThreshold": 3},
    ]


async def test_a_probe_port_is_written_as_declared(seeded):
    seeded.profile = dataclasses.replace(
        seeded.profile, probes={"readiness": {"path": "/ready", "port": 9090}}
    )
    await _create(seeded, None)
    [body] = _updates(seeded)
    assert _container(body)["probes"] == [
        {"type": "Readiness", "httpGet": {"path": "/ready", "port": 9090, "scheme": "HTTP"}}
    ]


@pytest.mark.parametrize(
    "timing, value",
    [
        ("initial_delay_seconds", 0), ("initial_delay_seconds", 61),
        ("period_seconds", 0), ("period_seconds", 241),
        ("timeout_seconds", 0), ("timeout_seconds", 241),
        ("failure_threshold", 0), ("failure_threshold", 241),
    ],
)
async def test_a_timing_outside_the_container_apps_range_is_refused_before_azure(seeded, timing, value):
    seeded.profile = dataclasses.replace(
        seeded.profile, probes={"liveness": {"path": "/live", timing: value}}
    )
    with pytest.raises(DeployManagerError, match=rf"\[probes.liveness\] {timing} = {value} is outside"):
        await _create(seeded, None)
    assert seeded.fake.calls == []


@pytest.mark.parametrize(
    "timing, value, key",
    [
        ("initial_delay_seconds", 1, "initialDelaySeconds"),
        ("initial_delay_seconds", 60, "initialDelaySeconds"),
        ("period_seconds", 240, "periodSeconds"),
        ("timeout_seconds", 240, "timeoutSeconds"),
        ("failure_threshold", 240, "failureThreshold"),
    ],
)
async def test_a_timing_at_the_edge_of_the_range_is_written(seeded, timing, value, key):
    seeded.profile = dataclasses.replace(
        seeded.profile, probes={"liveness": {"path": "/live", timing: value}}
    )
    await _create(seeded, None)
    [body] = _updates(seeded)
    [probe] = _container(body)["probes"]
    assert probe[key] == value


async def test_an_unknown_probe_key_is_refused_before_azure(seeded):
    seeded.profile = dataclasses.replace(
        seeded.profile, probes={"startup": {"path": "/live", "failureThreshold": 60}}
    )
    with pytest.raises(ProbeDeclarationError, match="unknown keys failureThreshold"):
        await _create(seeded, None)
    assert seeded.fake.calls == []


# ---------------------------------------------------------------------------
# The holding revision mounts nothing and declares no probe
# ---------------------------------------------------------------------------


async def test_the_holding_revision_mounts_no_file_and_has_no_probe_after_a_release_did(frinz):
    released = await _create(frinz, {ROOT_PATH: ROOT_REF})
    await frinz.provider.promote(released)
    assert frinz.app().template.volumes, "the release revision's volumes are on the app"

    record = await frinz.provider.quiesce(frinz.profile, **WAIT)

    create = _updates(frinz)[-2]
    template = create["properties"]["template"]
    assert template["revisionSuffix"].startswith("hold-")
    assert template["volumes"] == []
    container = _container(create)
    assert "volumeMounts" not in container
    assert "probes" not in container
    # As Container Apps applies the merge patch: nothing carried over.
    holding = frinz.fake._revision(frinz.service, record.holding.name)
    assert holding.template.volumes == []
    [running] = holding.template.containers
    assert not running.volume_mounts and not running.probes
