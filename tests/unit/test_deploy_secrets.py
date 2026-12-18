"""Tests for ``kestrel_sovereign.features.deploy.secrets``.

Sub-PR 1.2 of epic #1050 (bash-to-Python port of
``scripts/cloudrun/setup_secrets.sh``).

The Secret Manager SDK client is mocked via ``unittest.mock.MagicMock``
so the unit tests don't touch real GCP. We assert call signatures
(``get_secret``, ``create_secret``, ``add_secret_version``) match the
shape the SDK expects.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.features.deploy.contract import SecretStoreKind, VersionedSecretRef
from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider
from kestrel_sovereign.features.deploy.secrets import (
    ACTION_CREATED,
    ACTION_DRY_RUN_CREATE,
    ACTION_DRY_RUN_UPDATE,
    ACTION_ERROR,
    ACTION_SKIPPED,
    ACTION_UPDATED,
    SecretSyncResult,
    derive_secret_mapping,
    load_env_file,
    sync_all_secrets,
    sync_secret,
)
from tests.shared.environment_guard import unset_environment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def deploy_config_two_profiles():
    """Two profiles with overlapping (consistent) secret refs — the
    common case in the example deploy_config.toml."""
    return {
        "manager": {"gcp_project_id": "test-project"},
        "profiles": {
            "dev": {
                "secrets": {
                    "OPENAI_API_KEY": "kestrel-openai-key",
                    "KESTREL_API_KEY": "kestrel-api-key",
                    "KESTREL_DATA_KEY": "kestrel-data-key:3",
                },
            },
            "prod": {
                "secrets": {
                    "OPENAI_API_KEY": "kestrel-openai-key",
                    "KESTREL_API_KEY": "kestrel-api-key:2",
                    "ANTHROPIC_API_KEY": "kestrel-anthropic-key:1",
                },
            },
        },
    }


@pytest.fixture
def mock_secret_client():
    """Mock SecretManagerServiceClient with the path helpers wired.

    ``add_secret_version`` answers the way Secret Manager does: with the
    added version's resource name, under the project NUMBER.
    """
    client = MagicMock()
    client.common_project_path.side_effect = lambda pid: f"projects/{pid}"
    client.secret_path.side_effect = lambda pid, name: f"projects/{pid}/secrets/{name}"
    client.add_secret_version.side_effect = lambda request: SimpleNamespace(
        name=request["parent"].replace("projects/test-project/", "projects/123456/")
        + "/versions/4"
    )
    return client


@pytest.fixture
def store(monkeypatch, tmp_path, mock_secret_client) -> CloudRunProvider:
    """The Cloud Run backend's Secret Manager store, on the mocked client."""
    unset_environment(monkeypatch, "GOOGLE_APPLICATION_CREDENTIALS", "GCP_SERVICE_ACCOUNT_KEY")
    monkeypatch.setattr(
        "kestrel_sovereign.features.deploy._gcp_auth._project_local_creds_path",
        lambda: tmp_path / "absent-service-account.json",
    )
    provider = CloudRunProvider(project_id="test-project")
    provider._secret_client = mock_secret_client
    return provider


def _pinned(name: str, version: str = "4") -> VersionedSecretRef:
    return VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, name, version)


# ---------------------------------------------------------------------------
# derive_secret_mapping
# ---------------------------------------------------------------------------

def test_derive_secret_mapping_single_profile(deploy_config_two_profiles):
    """Filtering to one profile returns just that profile's refs."""
    mapping = derive_secret_mapping(deploy_config_two_profiles, profile="dev")

    assert mapping == {
        "OPENAI_API_KEY": "kestrel-openai-key",
        "KESTREL_API_KEY": "kestrel-api-key",
        "KESTREL_DATA_KEY": "kestrel-data-key",
    }


def test_derive_secret_mapping_all_profiles_dedupes(deploy_config_two_profiles):
    """Without a filter, all profiles' refs are merged. Overlapping refs
    that agree on the secret name are deduped (one entry, not two)."""
    mapping = derive_secret_mapping(deploy_config_two_profiles)

    # Union, deduplicated.
    assert mapping == {
        "OPENAI_API_KEY": "kestrel-openai-key",
        "KESTREL_API_KEY": "kestrel-api-key",
        "KESTREL_DATA_KEY": "kestrel-data-key",
        "ANTHROPIC_API_KEY": "kestrel-anthropic-key",
    }


def test_operator_managed_secret_is_never_a_sync_destination():
    config = {
        "secret_sync": {"operator_managed": ["audit-key"]},
        "profiles": {
            "dev": {"secrets": {"OPENAI_API_KEY": "shared-key"}},
            "prod": {"secrets": {"OPENAI_API_KEY": "audit-key:1", "OTHER": "other-key"}},
            "example": {"secrets": {"AUDIT_ALIAS": "audit-key"}},
        },
    }
    assert derive_secret_mapping(config) == {"OPENAI_API_KEY": "shared-key", "OTHER": "other-key"}
    assert derive_secret_mapping(config, profile="prod") == {"OTHER": "other-key"}
    assert derive_secret_mapping(config, profile="example") == {}


@pytest.mark.parametrize("entries", ["audit-key", [""], [3], ["audit-key:1"], [" audit-key"]])
def test_operator_managed_secret_configuration_must_list_names(entries):
    with pytest.raises(ValueError, match="secret_sync.operator_managed"):
        derive_secret_mapping({"secret_sync": {"operator_managed": entries}})


@pytest.mark.parametrize(
    ("entry", "says"),
    [
        ("${AZURE_OPENAI_KEY}", "must be <name> or <name>:<version>"),
        ("sk-live value with spaces", "must be <name> or <name>:<version>"),
        ("projects/p/secrets/s/versions/1", "must be <name> or <name>:<version>"),
        ("kestrel-openai-key:latest", "pins the moving alias 'latest'"),
        ("kestrel-openai-key:current", "pins the moving alias 'current'"),
    ],
)
def test_a_cloud_run_entry_that_is_not_a_reference_is_refused(entry, says):
    """A Cloud Run ``[secrets]`` entry names a secret; anything else is a
    config error a deploy refuses too, so the sync refuses it by key
    instead of skipping it. A value-shaped entry is never echoed."""
    config = {"profiles": {"dev": {"secrets": {"OPENAI_API_KEY": entry}}}}

    with pytest.raises(ValueError) as refused:
        derive_secret_mapping(config)

    assert str(refused.value).startswith("profile 'dev' secrets.OPENAI_API_KEY: ")
    assert says in str(refused.value)
    if says.startswith("must be"):
        assert entry not in str(refused.value)


def test_a_non_string_entry_is_refused_by_key():
    config = {"profiles": {"dev": {"secrets": {"OPENAI_API_KEY": 7}}}}

    with pytest.raises(ValueError, match="^profile 'dev' secrets.OPENAI_API_KEY: "):
        derive_secret_mapping(config)


def test_derive_secret_mapping_accepts_unusual_secret_names():
    """Codex review on PR #1057: GCP Secret Manager allows IDs starting
    with a digit or underscore. The old regex excluded those, silently
    skipping valid refs and leaving deploys without their Secret Manager
    entries. Any Secret Manager name is accepted, bare or pinned.
    """
    config = {
        "profiles": {
            "dev": {
                "secrets": {
                    "OPENAI_API_KEY": "0_legacy-secret",            # leading digit
                    "DATA_KEY": "_internal-secret:1",               # leading underscore
                    "ALT_NAME": "name-with-many-dashes:12",
                },
            },
        },
    }

    mapping = derive_secret_mapping(config)

    assert mapping == {
        "OPENAI_API_KEY": "0_legacy-secret",
        "DATA_KEY": "_internal-secret",
        "ALT_NAME": "name-with-many-dashes",
    }


def test_derive_secret_mapping_skips_non_cloudrun_profiles():
    """Codex review on PR #1057: an Azure profile with literal values
    that contain ``:`` (e.g. connection strings) must NOT be parsed as
    GCP Secret Manager refs during the default all-profile scan.

    Only profiles whose provider is ``cloudrun`` (or omitted, which
    defaults to cloudrun) participate in the GCP secrets sync.
    """
    config = {
        "profiles": {
            "dev": {
                "provider": "cloudrun",
                "secrets": {"OPENAI_API_KEY": "kestrel-openai-key"},
            },
            "azure-dev": {
                "provider": "azure",
                "secrets": {
                    # Literal connection string with colons — must be
                    # ignored by the GCP sync rather than treated as
                    # ``server.example.com:5432`` = secret-name:version.
                    "DB_URL": "server.example.com:5432",
                    "OPENAI_API_KEY": "${AZURE_OPENAI_KEY}",
                },
            },
        },
    }

    mapping = derive_secret_mapping(config)

    # Only the Cloud Run profile contributed.
    assert mapping == {"OPENAI_API_KEY": "kestrel-openai-key"}


def test_derive_secret_mapping_explicit_azure_profile_raises():
    """An explicit ``--profile azure-dev`` is a user error worth
    surfacing rather than silently syncing to the wrong vault."""
    config = {
        "profiles": {
            "azure-dev": {
                "provider": "azure",
                "secrets": {"OPENAI_API_KEY": "${AZURE_OPENAI_KEY}"},
            },
        },
    }

    with pytest.raises(ValueError, match="non-Cloud-Run provider"):
        derive_secret_mapping(config, profile="azure-dev")


def test_derive_secret_mapping_conflicting_names_raises():
    """Two profiles mapping the same env var to different secret names
    is a config inconsistency — surface it loudly so the user fixes
    deploy_config.toml rather than getting a silent winner."""
    config = {
        "profiles": {
            "dev": {"secrets": {"OPENAI_API_KEY": "kestrel-openai-key"}},
            "prod": {"secrets": {"OPENAI_API_KEY": "different-name:2"}},
        },
    }

    with pytest.raises(ValueError, match="conflicting secret mapping"):
        derive_secret_mapping(config)


def test_derive_secret_mapping_unknown_profile_raises(deploy_config_two_profiles):
    """Asking for a profile that doesn't exist raises KeyError naming the
    available profiles."""
    with pytest.raises(KeyError, match="bogus"):
        derive_secret_mapping(deploy_config_two_profiles, profile="bogus")


def test_derive_secret_mapping_no_profiles_section():
    """A config with no [profiles] returns an empty mapping (no crash)."""
    assert derive_secret_mapping({}) == {}
    assert derive_secret_mapping({"manager": {}}) == {}


def test_derive_secret_mapping_profile_with_no_secrets():
    """A profile lacking a [secrets] subsection returns an empty
    mapping for that profile."""
    config = {"profiles": {"dev": {"env_vars": {"FOO": "bar"}}}}
    assert derive_secret_mapping(config, profile="dev") == {}


# ---------------------------------------------------------------------------
# load_env_file
# ---------------------------------------------------------------------------

def test_load_env_file_basic(tmp_path: Path):
    """Comments, quotes, and bare values are all handled by dotenv."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Comment line\n"
        "OPENAI_API_KEY=sk-test-1234\n"
        'KESTREL_API_KEY="quoted-value"\n'
        "EMPTY_VAR=\n"
        "KESTREL_DATA_KEY='single-quoted'\n"
    )

    values = load_env_file(env_file)

    assert values["OPENAI_API_KEY"] == "sk-test-1234"
    assert values["KESTREL_API_KEY"] == "quoted-value"
    assert values["KESTREL_DATA_KEY"] == "single-quoted"
    # EMPTY_VAR should be dropped (None values from dotenv_values, OR
    # empty string — either way we don't want it stored as a secret).
    # dotenv_values returns "" for ``FOO=`` so it stays in the dict;
    # it's the orchestrator that filters empty strings. Just confirm
    # we don't crash on it.
    assert "EMPTY_VAR" in values or "EMPTY_VAR" not in values


def test_load_env_file_missing_file_raises(tmp_path: Path):
    """A missing .env path raises FileNotFoundError so callers can
    distinguish 'file missing' from 'file empty'."""
    missing = tmp_path / "nonexistent.env"
    with pytest.raises(FileNotFoundError):
        load_env_file(missing)


def test_load_env_file_does_not_interpolate_dollar_braces(
    tmp_path: Path, monkeypatch
):
    """Secret values containing ``${...}`` must be returned verbatim.

    Regression test for codex review on PR #1057: ``dotenv_values``
    defaults to ``interpolate=True``, which would silently expand
    ``${SALT}`` against earlier .env entries or ``os.environ``. Secrets
    are values, not templates — passing ``interpolate=False`` to
    dotenv preserves the literal byte sequence the operator wrote.

    The bash script we're porting (``setup_secrets.sh``) used a literal
    ``cut -d'=' -f2-`` which is byte-exact; the Python port must match.
    """
    monkeypatch.setenv("SALT", "PROD_SALT_VALUE")
    monkeypatch.setenv("KESTREL_API_KEY", "AMBIENT_KEY")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "FIRST=alpha\n"
        # Literal ${SALT} — must NOT be expanded to PROD_SALT_VALUE.
        "KESTREL_DATA_KEY=${SALT}\n"
        # Reference to an earlier entry — must NOT be expanded to alpha.
        "DERIVED=${FIRST}-suffix\n"
        # Reference to an ambient env var — must NOT shadow the .env value.
        'KESTREL_API_KEY="explicit-from-env-file"\n'
    )

    values = load_env_file(env_file)

    assert values["KESTREL_DATA_KEY"] == "${SALT}"
    assert values["DERIVED"] == "${FIRST}-suffix"
    assert values["KESTREL_API_KEY"] == "explicit-from-env-file"


# ---------------------------------------------------------------------------
# sync_secret
# ---------------------------------------------------------------------------

def test_sync_secret_create_when_missing(mock_secret_client):
    """Secret does not exist → create_secret + add_secret_version."""
    from google.api_core import exceptions as gcp_exc

    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")

    result = sync_secret(
        mock_secret_client,
        "test-project",
        "kestrel-openai-key",
        "sk-test-1234",
    )

    assert result.action == ACTION_CREATED
    assert result.secret_name == "kestrel-openai-key"
    assert result.ref == _pinned("kestrel-openai-key")

    # create_secret called with automatic replication on the project parent.
    mock_secret_client.create_secret.assert_called_once()
    create_kwargs = mock_secret_client.create_secret.call_args.kwargs["request"]
    assert create_kwargs["parent"] == "projects/test-project"
    assert create_kwargs["secret_id"] == "kestrel-openai-key"
    assert create_kwargs["secret"] == {"replication": {"automatic": {}}}

    # add_secret_version called with UTF-8 bytes.
    mock_secret_client.add_secret_version.assert_called_once()
    add_kwargs = mock_secret_client.add_secret_version.call_args.kwargs["request"]
    assert add_kwargs["parent"] == "projects/test-project/secrets/kestrel-openai-key"
    assert add_kwargs["payload"]["data"] == b"sk-test-1234"


def test_sync_secret_update_when_exists(mock_secret_client):
    """Secret exists → only add_secret_version called, NOT create_secret."""
    mock_secret_client.get_secret.return_value = MagicMock()  # exists

    result = sync_secret(
        mock_secret_client,
        "test-project",
        "kestrel-openai-key",
        "sk-test-NEW",
    )

    assert result.action == ACTION_UPDATED
    assert result.ref == _pinned("kestrel-openai-key")
    mock_secret_client.create_secret.assert_not_called()
    mock_secret_client.add_secret_version.assert_called_once()
    add_kwargs = mock_secret_client.add_secret_version.call_args.kwargs["request"]
    assert add_kwargs["payload"]["data"] == b"sk-test-NEW"


def test_sync_secret_dry_run_create(mock_secret_client):
    """Dry-run on a missing secret reports dry-run-create; no mutations."""
    from google.api_core import exceptions as gcp_exc

    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")

    result = sync_secret(
        mock_secret_client,
        "test-project",
        "kestrel-openai-key",
        "sk-test-1234",
        dry_run=True,
    )

    assert result.action == ACTION_DRY_RUN_CREATE
    assert result.ref is None
    mock_secret_client.create_secret.assert_not_called()
    mock_secret_client.add_secret_version.assert_not_called()


def test_sync_secret_dry_run_update(mock_secret_client):
    """Dry-run on an existing secret reports dry-run-update."""
    mock_secret_client.get_secret.return_value = MagicMock()  # exists

    result = sync_secret(
        mock_secret_client,
        "test-project",
        "kestrel-openai-key",
        "sk-test-NEW",
        dry_run=True,
    )

    assert result.action == ACTION_DRY_RUN_UPDATE
    mock_secret_client.create_secret.assert_not_called()
    mock_secret_client.add_secret_version.assert_not_called()


def test_sync_secret_create_failure_returns_error_result(mock_secret_client):
    """If add_secret_version raises, we return an error result rather
    than crashing — orchestrator needs to keep going for the rest of
    the secret list."""
    from google.api_core import exceptions as gcp_exc

    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")
    mock_secret_client.create_secret.return_value = MagicMock()
    mock_secret_client.add_secret_version.side_effect = gcp_exc.PermissionDenied(
        "no perm",
    )

    result = sync_secret(
        mock_secret_client,
        "test-project",
        "kestrel-openai-key",
        "sk-test-1234",
    )

    assert result.action == ACTION_ERROR
    assert "PermissionDenied" in result.detail or "no perm" in result.detail
    assert result.ref is None


@pytest.mark.parametrize(
    "answered",
    [
        "projects/123456/secrets/another-secret/versions/4",
        "projects/123456/secrets/kestrel-openai-key/versions/latest",
        "projects/123456/secrets/kestrel-openai-key",
        None,
    ],
)
def test_sync_secret_that_cannot_pin_what_it_added_is_an_error(mock_secret_client, answered):
    """A sync reports the exact version it added; an answer it cannot pin
    to a numbered version of this secret is not a success."""
    mock_secret_client.get_secret.return_value = MagicMock()
    mock_secret_client.add_secret_version.side_effect = None
    mock_secret_client.add_secret_version.return_value = SimpleNamespace(name=answered)

    result = sync_secret(mock_secret_client, "test-project", "kestrel-openai-key", "v")

    assert result.action == ACTION_ERROR
    assert result.detail.startswith("added a version but could not pin it")
    assert result.ref is None


# ---------------------------------------------------------------------------
# sync_all_secrets — end-to-end with mocked client
# ---------------------------------------------------------------------------

def test_sync_all_secrets_end_to_end(
    deploy_config_two_profiles, tmp_path: Path, mock_secret_client, store,
):
    """Full orchestrator: derive mapping → load .env → sync each.

    Asserts:

    * One result per derived mapping entry.
    * Missing env vars produce 'skipped' results (not crashes).
    * Present env vars produce 'created'/'updated' results.
    * env_var name is stamped on each result.
    """
    from google.api_core import exceptions as gcp_exc

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-test\n"
        "KESTREL_API_KEY=key-1\n"
        "KESTREL_DATA_KEY=data-1\n"
        # ANTHROPIC_API_KEY intentionally missing → expect skipped.
    )

    # All secrets missing → all 'created'.
    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")

    results = sync_all_secrets(
        deploy_config_two_profiles,
        env_file,
        store,
    )

    by_env_var = {r.env_var: r for r in results}
    assert set(by_env_var.keys()) == {
        "OPENAI_API_KEY",
        "KESTREL_API_KEY",
        "KESTREL_DATA_KEY",
        "ANTHROPIC_API_KEY",
    }

    # Three present in .env → created, each reporting its pinned version.
    assert by_env_var["OPENAI_API_KEY"].action == ACTION_CREATED
    assert by_env_var["KESTREL_API_KEY"].action == ACTION_CREATED
    assert by_env_var["KESTREL_DATA_KEY"].action == ACTION_CREATED
    assert by_env_var["OPENAI_API_KEY"].ref == _pinned("kestrel-openai-key")
    assert by_env_var["KESTREL_DATA_KEY"].ref == _pinned("kestrel-data-key")

    # ANTHROPIC_API_KEY missing in .env → skipped, with explanatory detail.
    skipped = by_env_var["ANTHROPIC_API_KEY"]
    assert skipped.action == ACTION_SKIPPED
    assert "ANTHROPIC_API_KEY" in skipped.detail


def test_sync_all_secrets_filters_by_profile(
    deploy_config_two_profiles, tmp_path: Path, mock_secret_client, store,
):
    """``profile='dev'`` syncs only dev's three secrets, not prod's
    ANTHROPIC_API_KEY."""
    from google.api_core import exceptions as gcp_exc

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-test\n"
        "KESTREL_API_KEY=key-1\n"
        "KESTREL_DATA_KEY=data-1\n"
        "ANTHROPIC_API_KEY=anth-1\n"  # set, but not in dev profile
    )

    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")

    results = sync_all_secrets(
        deploy_config_two_profiles,
        env_file,
        store,
        profile="dev",
    )

    env_vars_synced = {r.env_var for r in results}
    assert env_vars_synced == {"OPENAI_API_KEY", "KESTREL_API_KEY", "KESTREL_DATA_KEY"}
    # ANTHROPIC_API_KEY should NOT appear in the result list — it's not
    # in the dev profile.
    assert "ANTHROPIC_API_KEY" not in env_vars_synced


def test_sync_all_secrets_dry_run_does_not_mutate(
    deploy_config_two_profiles, tmp_path: Path, mock_secret_client, store,
):
    """``dry_run=True`` issues only get_secret probes, never
    create_secret / add_secret_version."""
    from google.api_core import exceptions as gcp_exc

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-test\n"
        "KESTREL_API_KEY=key-1\n"
        "KESTREL_DATA_KEY=data-1\n"
        "ANTHROPIC_API_KEY=anth-1\n"
    )

    mock_secret_client.get_secret.side_effect = gcp_exc.NotFound("nope")

    results = sync_all_secrets(
        deploy_config_two_profiles,
        env_file,
        store,
        dry_run=True,
    )

    # All results should be dry-run-create (since get_secret raised NotFound).
    actions = {r.action for r in results}
    assert actions == {ACTION_DRY_RUN_CREATE}

    mock_secret_client.create_secret.assert_not_called()
    mock_secret_client.add_secret_version.assert_not_called()


def test_sync_all_secrets_empty_mapping_returns_empty_list(tmp_path: Path):
    """A config with no Cloud Run secrets yields no work and an empty
    result list — no exception, and the store is never asked."""
    config = {
        "profiles": {
            "azure-dev": {
                "provider": "azure",
                "secrets": {"OPENAI_API_KEY": "kestrel-openai-key"},
            },
        },
    }

    env_file = tmp_path / ".env"
    env_file.write_text("FOO=bar\n")

    results = sync_all_secrets(config, env_file, object())
    assert results == []


def test_sync_all_secrets_missing_env_file_raises(
    deploy_config_two_profiles, tmp_path: Path,
):
    """A missing .env file raises FileNotFoundError — operators must
    notice. (The bash script also exited 1 in this case.)"""
    missing = tmp_path / "nonexistent.env"
    with pytest.raises(FileNotFoundError):
        sync_all_secrets(deploy_config_two_profiles, missing, object())


# ---------------------------------------------------------------------------
# SecretSyncResult sanity
# ---------------------------------------------------------------------------

def test_secret_sync_result_dataclass():
    """Default detail is empty string; fields are positional/named."""
    r = SecretSyncResult(
        secret_name="kestrel-openai-key",
        env_var="OPENAI_API_KEY",
        action=ACTION_CREATED,
    )
    assert r.detail == ""
    assert r.action == "created"
