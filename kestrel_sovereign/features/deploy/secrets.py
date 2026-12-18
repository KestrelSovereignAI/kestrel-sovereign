"""The secret-store half of the release contract, and Secret Manager sync.

``SecretStore`` (#4412 item 2, rv-4412-1) is how a release names secrets:
by pinned reference, never by value. A profile's ``[secrets]`` entry names
a secret in the profile's own store, ``<name>`` or ``<name>:<version>``; a
store resolves it to one :class:`~.contract.VersionedSecretRef` when the
release is made, and the provider's deploy call takes only those refs.
A sync only ever adds a version, and reports the version it added.

Secret Manager sync is the Python port of ``scripts/cloudrun/setup_secrets.sh``
(sub-PR 1.2 of epic #1050). It derives the (env-var → secret-name) mapping
from ``deploy_config.toml``'s ``[profiles.*.secrets]`` sections.
``[secret_sync].operator_managed`` reserves named credentials for explicit
operator provisioning outside the local .env sync.

Public surface
--------------

* :class:`SecretStore` — the interface a backend implements.
* :func:`parse_secret_reference` — the profile entry grammar.
* :func:`secret_file_volume_name` — the volume Kestrel mounts a
  ``secret_files`` directory from, on every backend.
* :func:`derive_secret_mapping` — extract the ``{env_var: secret_name}``
  dict from a parsed deploy config (single profile or all, deduped).
* :func:`load_env_file` — thin wrapper around ``dotenv.dotenv_values``.
* :func:`sync_secret` — add a version to a single secret in GCP Secret
  Manager (creating the secret if absent) and report the pinned ref.
* :func:`resolve_secret_manager_version` — pin a Secret Manager reference.
* :func:`sync_all_secrets` — orchestrator used by the CLI; iterates the
  derived mapping, reads values from .env, and syncs each through a
  :class:`SecretStore`.

Independence from :class:`DeployManager`
----------------------------------------

The agent-tool surface (``DeployFeature.deploy_agent``) intentionally
does NOT expose secrets sync — agents shouldn't be syncing developer
secrets — so this module is standalone. ``DeployManager`` is not
involved; the only thing we need from the deploy package is the
``deploy_config.toml`` schema, which we receive as a plain dict.

Secret Manager API enablement
-----------------------------

The bash script ran ``gcloud services enable secretmanager.googleapis.com``
as a best-effort step. We deliberately do NOT replicate that here — the
whole point of the bash-to-Python port is to eliminate the ``gcloud`` CLI
dependency so Kestrel works on Windows without WSL. The Python SDK will
surface a clear ``PermissionDenied`` / ``FailedPrecondition`` if the API
isn't enabled, and the operator enables it once via the GCP console (or
``gcloud services enable secretmanager.googleapis.com`` on a *nix box) at
project setup time.
"""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .contract import (
    InexactIdentityError,
    SecretStoreKind,
    VersionedSecretRef,
)
from .models import DeployManagerError

if TYPE_CHECKING:
    from .models import DeploymentProfile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The profile reference grammar and the store interface
# ---------------------------------------------------------------------------

# ``<name>`` or ``<name>:<version>``, in the characters secret names and
# versions of every supported store use. No ``/``, ``$`` or whitespace: an
# entry names a secret in the profile's own store and cannot name another
# project, vault or URI, or carry a ``${VAR}`` value.
_SECRET_REFERENCE = re.compile(r"(?P<name>[A-Za-z0-9_-]+)(?::(?P<version>[A-Za-z0-9]+))?")
_MOVING_VERSIONS = frozenset({"latest", "current"})


def parse_secret_reference(reference: object) -> Tuple[str, Optional[str]]:
    """Split a profile ``[secrets]`` entry into ``(name, version or None)``.

    ``None`` means "pin the store's current version when the release is
    made". The name and version are checked against the store's own rules
    when the store builds the :class:`~.contract.VersionedSecretRef`.

    Raises:
        InexactIdentityError: the entry is not ``<name>`` or
            ``<name>:<version>``, or its version is ``latest``/``current``.
            The message never repeats an entry that could be a value.
        TypeError: ``reference`` is not a ``str``.
    """
    if type(reference) is not str:
        raise TypeError(f"a secret reference must be a str, not {type(reference).__name__}")
    match = _SECRET_REFERENCE.fullmatch(reference)
    if match is None:
        raise InexactIdentityError(
            "a [secrets] entry must be <name> or <name>:<version>, naming a secret "
            "in the profile's own store; it is never a value, a URI or another store"
        )
    name, version = match["name"], match["version"]
    if version is not None and version.lower() in _MOVING_VERSIONS:
        raise InexactIdentityError(
            f"a [secrets] entry pins the moving alias {version!r}; write the "
            "secret's name alone to pin the current version when the release is "
            "made, or <name>:<version>"
        )
    return name, version


def secret_ref_text(ref: VersionedSecretRef) -> str:
    """``<name>:<version>``: how a pinned ref is written back into a profile."""
    return f"{ref.name}:{ref.version}"


def secret_file_volume_name(directory: str) -> str:
    """The volume a backend mounts at ``directory`` for the profile's ``secret_files``.

    Named by the directory alone, so every release mounts a directory from
    the volume of the same name, and Cloud Run recognises the volumes
    Kestrel manages by it.
    """
    return "kestrel-secret-file-" + hashlib.sha256(directory.encode()).hexdigest()[:16]


class SecretStore(ABC):
    """A backend's secret store (#4412 item 2): refs in, refs out.

    :meth:`resolve_secret` is the RESOLVE_SECRET operation. A store that can
    also add versions defines ``sync_secrets(profile, values, *, dry_run)``,
    returning one :class:`SecretSyncResult` per entry of ``values`` (secret
    name -> value) in order, and declares SYNC_SECRETS. Having the method is
    not the declaration (X1); a store that cannot sync does not define it.
    """

    #: The kind of reference this store resolves.
    secret_store_kind: SecretStoreKind

    @abstractmethod
    def resolve_secret(
        self, profile: "DeploymentProfile", reference: str
    ) -> VersionedSecretRef:
        """Pin ``reference`` (a profile ``[secrets]`` entry) to one version.

        The version must exist and be enabled. Only metadata is read: the
        secret's value never enters this process.
        """


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

# Recognized actions on a SecretSyncResult. The dry-run variants exist so
# callers can render a preview ("would create...") without ambiguity vs a
# real create that already happened.
ACTION_CREATED = "created"
ACTION_UPDATED = "updated"
ACTION_SKIPPED = "skipped"
ACTION_ERROR = "error"
ACTION_DRY_RUN_CREATE = "dry-run-create"
ACTION_DRY_RUN_UPDATE = "dry-run-update"


@dataclass
class SecretSyncResult:
    """Outcome of one (env-var → secret-name) mapping entry.

    ``action`` is one of:

    * ``"created"`` — secret didn't exist; created with one initial version.
    * ``"updated"`` — secret existed; new version added.
    * ``"skipped"`` — env var not present in .env (warn, don't fail).
    * ``"error"`` — GCP API call raised. Detail carries the message.
    * ``"dry-run-create"`` / ``"dry-run-update"`` — would-be action under
      ``--dry-run``; nothing was actually mutated.

    ``ref`` is the version a ``created``/``updated`` sync added, pinned,
    exactly as the store reported it; ``None`` for every other action.
    """

    secret_name: str
    env_var: str
    action: str
    detail: str = ""
    ref: Optional[VersionedSecretRef] = None


# ---------------------------------------------------------------------------
# Config-driven mapping
# ---------------------------------------------------------------------------

# A Cloud Run profile's ``[secrets]`` entry is a reference in the grammar of
# :func:`parse_secret_reference`: ``<secret-name>`` or
# ``<secret-name>:<version>``. The sync adds a version to the named secret,
# so the version an entry pins does not matter to it. An entry that is not
# a reference is refused rather than skipped: a deploy refuses it too.


def _is_gcp_profile(profile_data: Optional[Dict[str, Any]]) -> bool:
    """Return True if ``profile_data`` targets Cloud Run (the only
    provider whose ``[profiles.X.secrets]`` entries are GCP Secret
    Manager refs). The default provider in deploy_config.toml is
    ``cloudrun`` — both ``cloudrun`` and ``cloud_run`` spellings are
    accepted to mirror DeployManagerCore._load_profiles.
    """
    provider = ((profile_data or {}).get("provider") or "cloudrun").lower()
    return provider in {"cloudrun", "cloud_run"}


def derive_secret_mapping(
    deploy_config: Dict[str, Any],
    profile: Optional[str] = None,
) -> Dict[str, str]:
    """Return ``{env_var: secret_name}`` derived from a parsed deploy config.

    Args:
        deploy_config: Parsed ``deploy_config.toml`` as a dict (the result
            of ``toml.load``). ``[secret_sync].operator_managed`` names
            destinations excluded from every sync, including a single profile.
        profile: If given, only that profile's ``[profiles.<name>.secrets]``
            section is scanned. If None, all profiles are merged.

    Returns:
        Mapping from environment-variable name to GCP Secret Manager
        secret name (without the ``:version`` suffix).

    Raises:
        ValueError: If two profiles map the same env var to different
            synchronized secret names, an entry is not a secret reference
            (a ``${VAR}`` value, a URI, a ``:latest`` pin), or the
            operator-managed list is malformed.
        KeyError: If ``profile`` is given but doesn't exist in the config.
    """
    profiles = deploy_config.get("profiles", {}) or {}
    sync_settings = deploy_config.get("secret_sync", {})
    if not isinstance(sync_settings, dict):
        raise ValueError("secret_sync must be a table")
    operator_managed = sync_settings.get("operator_managed", [])
    if not isinstance(operator_managed, list) or any(
        not isinstance(name, str) or not name or name != name.strip() or ":" in name
        for name in operator_managed
    ):
        raise ValueError("secret_sync.operator_managed must list Secret Manager names without versions")
    operator_managed_names = set(operator_managed)

    if profile is not None:
        if profile not in profiles:
            raise KeyError(
                f"profile '{profile}' not found in deploy_config "
                f"(available: {sorted(profiles.keys())})"
            )
        # Explicit single-profile call: respect the user's choice but
        # refuse if the named profile targets a non-GCP provider —
        # `kestrel deploy secrets sync` is GCP Secret Manager only and
        # silently routing Azure-vault refs to GCP would create garbage
        # entries.
        if not _is_gcp_profile(profiles[profile]):
            raise ValueError(
                f"profile '{profile}' targets a non-Cloud-Run provider "
                f"({(profiles[profile] or {}).get('provider', '?')}); "
                f"`kestrel deploy secrets sync` only syncs to GCP Secret "
                f"Manager. Use a Cloud Run profile (or omit --profile to "
                f"scan only Cloud Run profiles)."
            )
        profile_iter = [(profile, profiles[profile])]
    else:
        # Default all-profile scan: only consider Cloud Run profiles.
        # An Azure profile with a literal connection string containing
        # ``:`` would otherwise be parsed as ``secret-name:version`` by
        # the all-profile heuristic — codex caught this on PR #1057.
        profile_iter = [
            (name, data) for name, data in profiles.items()
            if _is_gcp_profile(data)
        ]

    # We track first-seen ``(env_var → (secret_name, profile))`` so we can
    # emit a helpful conflict message naming both offending profiles.
    mapping: Dict[str, str] = {}
    origins: Dict[str, str] = {}

    for prof_name, prof_data in profile_iter:
        secrets_section = (prof_data or {}).get("secrets", {}) or {}
        for env_var, raw_value in secrets_section.items():
            try:
                secret_name, _ = parse_secret_reference(raw_value)
            except TypeError as e:
                raise ValueError(f"profile '{prof_name}' secrets.{env_var}: {e}") from e
            except InexactIdentityError as e:
                # The message never repeats the entry: it may be a value.
                raise ValueError(f"profile '{prof_name}' secrets.{env_var}: {e}") from e
            if secret_name in operator_managed_names:
                continue
            existing = mapping.get(env_var)
            if existing is not None and existing != secret_name:
                raise ValueError(
                    f"conflicting secret mapping for env var '{env_var}': "
                    f"profile '{origins[env_var]}' uses '{existing}', "
                    f"profile '{prof_name}' uses '{secret_name}'"
                )
            mapping[env_var] = secret_name
            origins[env_var] = prof_name

    return mapping


# ---------------------------------------------------------------------------
# .env loading
# ---------------------------------------------------------------------------

def load_env_file(path: Path) -> Dict[str, str]:
    """Read a ``.env`` file via :func:`dotenv.dotenv_values`.

    Returns a flat ``{var: value}`` dict. ``dotenv_values`` handles
    comments, quoting, and multi-line values; we use it so the bash port
    matches the bash ``grep | cut | tr`` behaviour for any well-formed
    .env that worked under the script.

    No env-var expansion is performed — we want to store the raw value
    in Secret Manager, not the expanded form. Entries with ``None`` values
    (lines like ``FOO=`` with no RHS) are dropped.

    Raises:
        FileNotFoundError: If ``path`` doesn't exist. Operators care about
            the difference between "file missing" and "file empty"; bash's
            ``[ ! -f .env ] && exit 1`` had the same intent.
    """
    if not path.exists():
        raise FileNotFoundError(f".env file not found: {path}")

    # Imported lazily so that pure config-loading code (e.g. tests of
    # derive_secret_mapping) doesn't require dotenv to be importable.
    from dotenv import dotenv_values

    # ``interpolate=False`` is critical — secrets are values, not templates.
    # The bash script we're porting (`scripts/cloudrun/setup_secrets.sh`)
    # used ``cut -d'=' -f2-`` which is a literal byte slice, so a secret
    # like ``KESTREL_DATA_KEY=${SALT}`` would have been uploaded verbatim.
    # ``dotenv_values`` defaults to ``interpolate=True``, which would
    # silently expand ``${SALT}`` against earlier entries / ``os.environ``
    # — corrupting any password/key that happens to contain ``${...}``.
    raw = dotenv_values(str(path), interpolate=False)
    # dotenv_values returns Dict[str, Optional[str]]; drop None values.
    return {k: v for k, v in raw.items() if v is not None}


# ---------------------------------------------------------------------------
# Single-secret sync
# ---------------------------------------------------------------------------

def _project_path(client: Any, project_id: str) -> str:
    """``"projects/<id>"`` — used as the parent for ``create_secret``."""
    return client.common_project_path(project_id)


def _secret_path(client: Any, project_id: str, secret_name: str) -> str:
    """``"projects/<id>/secrets/<name>"`` — used as the name for
    ``get_secret`` and the parent for ``add_secret_version``."""
    return client.secret_path(project_id, secret_name)


# What Secret Manager names a version: ``projects/<id or number>/secrets/
# <name>/versions/<n>``. The project segment is often the project NUMBER,
# so only the secret and version are read from it.
_SECRET_MANAGER_VERSION = re.compile(
    r"projects/[^/]+/secrets/(?P<secret>[^/]+)/versions/(?P<version>[^/]+)"
)


def _secret_manager_ref(resource_name: object, secret_name: str) -> VersionedSecretRef:
    """The pinned ref for a version resource name Secret Manager returned.

    Raises:
        DeployManagerError: the name is not a version of ``secret_name``.
        InexactIdentityError: its version is not a pinned version number.
    """
    match = (
        _SECRET_MANAGER_VERSION.fullmatch(resource_name)
        if isinstance(resource_name, str)
        else None
    )
    if match is None or match["secret"] != secret_name:
        raise DeployManagerError(
            f"Secret Manager returned {resource_name!r}, not a version of {secret_name!r}"
        )
    return VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, secret_name, match["version"])


def resolve_secret_manager_version(
    client: Any, project_id: str, reference: str
) -> VersionedSecretRef:
    """Pin a ``[secrets]`` entry to one enabled Secret Manager version.

    ``<name>`` pins the version that is current now; ``<name>:<n>`` must
    name an existing version. Either way the version's state must be
    ``ENABLED``. Only version metadata is read (``versions.get``), never a
    payload.

    Raises:
        InexactIdentityError: the entry is not a valid reference.
        DeployManagerError: the version does not exist, is not enabled, or
            the lookup failed. The message names the secret and project.
    """
    from google.api_core import exceptions as gcp_exc
    from google.cloud.secretmanager import SecretVersion

    name, version = parse_secret_reference(reference)
    if version is not None:
        # Validates the pinned form before the API is asked.
        VersionedSecretRef(SecretStoreKind.SECRET_MANAGER, name, version)
    path = f"projects/{project_id}/secrets/{name}/versions/{version or 'latest'}"
    which = f"version {version}" if version else "the current version"
    # Until the lookup succeeds the entry may not name a secret at all (a
    # pasted value fits the name grammar), so these messages, and the API
    # error text that quotes the request path, never repeat it.
    try:
        found = client.get_secret_version(request={"name": path})
    except gcp_exc.NotFound as error:
        raise DeployManagerError(
            f"Secret Manager in project {project_id!r} has no {which} of the "
            "secret this entry names"
        ) from error
    except gcp_exc.GoogleAPICallError as error:
        raise DeployManagerError(
            f"Secret Manager lookup of {which} of the secret this entry names in "
            f"project {project_id!r} failed ({type(error).__name__}, HTTP {error.code})"
        ) from error
    if found.state != SecretVersion.State.ENABLED:
        state = getattr(found.state, "name", found.state)
        raise DeployManagerError(
            f"{which} of secret {name!r} in project {project_id!r} is {state}, not ENABLED"
        )
    ref = _secret_manager_ref(found.name, name)
    if version is not None and ref.version != version:
        raise DeployManagerError(
            f"Secret Manager answered version {ref.version} of secret {name!r} "
            f"when asked for version {version}"
        )
    return ref


def sync_secret(
    client: Any,
    project_id: str,
    secret_name: str,
    value: str,
    *,
    dry_run: bool = False,
) -> SecretSyncResult:
    """Add a version to a single secret in GCP Secret Manager.

    Behaviour mirrors ``setup_secrets.sh``: if ``get_secret`` returns the
    secret exists, we add a new version; otherwise we ``create_secret``
    (replication policy ``automatic``) and then add the initial version.
    A sync never changes an existing version. The result's ``ref`` is the
    version Secret Manager reports it added.

    Args:
        client: A constructed
            :class:`google.cloud.secretmanager.SecretManagerServiceClient`.
            Passed in (rather than constructed inside) so tests can mock
            without monkeypatching the import.
        project_id: GCP project ID (no ``"projects/"`` prefix).
        secret_name: Name of the secret in Secret Manager.
        value: Secret payload, stored as UTF-8 bytes.
        dry_run: If True, no API mutation calls are made; a probe
            ``get_secret`` is still issued to determine
            create-vs-update so the dry-run preview reflects reality.

    Returns:
        :class:`SecretSyncResult` describing what happened.
    """
    # Lazy import — see module docstring. We want operators who never run
    # ``kestrel deploy secrets sync`` to not pay the import cost just for
    # having ``deploy/secrets.py`` on disk.
    from google.api_core import exceptions as gcp_exc

    parent = _project_path(client, project_id)
    secret_full_path = _secret_path(client, project_id, secret_name)

    # Probe — does the secret exist? get_secret raises NotFound if not.
    secret_exists = False
    try:
        client.get_secret(request={"name": secret_full_path})
        secret_exists = True
    except gcp_exc.NotFound:
        secret_exists = False
    except Exception as e:  # noqa: BLE001 — surface as result, not crash
        return SecretSyncResult(
            secret_name=secret_name,
            env_var="",  # caller fills in
            action=ACTION_ERROR,
            detail=f"get_secret failed: {e}",
        )

    if dry_run:
        return SecretSyncResult(
            secret_name=secret_name,
            env_var="",
            action=ACTION_DRY_RUN_UPDATE if secret_exists else ACTION_DRY_RUN_CREATE,
            detail=("would add new version" if secret_exists else "would create with automatic replication"),
        )

    try:
        if not secret_exists:
            # Create the secret container with automatic replication —
            # matches the bash script's ``--replication-policy="automatic"``.
            client.create_secret(
                request={
                    "parent": parent,
                    "secret_id": secret_name,
                    "secret": {
                        "replication": {"automatic": {}},
                    },
                }
            )

        # Add the version — this is the same call for both create and
        # update; Secret Manager versions are independent of the secret
        # container.
        added = client.add_secret_version(
            request={
                "parent": secret_full_path,
                "payload": {"data": value.encode("utf-8")},
            }
        )
    except Exception as e:  # noqa: BLE001 — surface as result, not crash
        return SecretSyncResult(
            secret_name=secret_name,
            env_var="",
            action=ACTION_ERROR,
            detail=f"{type(e).__name__}: {e}",
        )

    try:
        ref = _secret_manager_ref(added.name, secret_name)
    except DeployManagerError as e:
        # The version was added but cannot be pinned from the answer; a
        # sync that cannot say which version it added has not succeeded.
        return SecretSyncResult(
            secret_name=secret_name,
            env_var="",
            action=ACTION_ERROR,
            detail=f"added a version but could not pin it: {e}",
        )

    return SecretSyncResult(
        secret_name=secret_name,
        env_var="",
        action=ACTION_CREATED if not secret_exists else ACTION_UPDATED,
        detail="",
        ref=ref,
    )


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def sync_all_secrets(
    deploy_config: Dict[str, Any],
    env_path: Path,
    store: Any,
    *,
    profile: Optional[str] = None,
    dry_run: bool = False,
) -> List[SecretSyncResult]:
    """Sync every secret in ``deploy_config`` through ``store``.

    ``store`` is a backend that declares SYNC_SECRETS; the caller checks
    the declaration before calling (X1). Today that is the Cloud Run
    backend's Secret Manager, whose API must be enabled on the project
    first. We deliberately do NOT call ``gcloud services enable
    secretmanager.googleapis.com`` (that would defeat the
    Windows-friendly point of the bash-to-Python port).

    Args:
        deploy_config: Parsed ``deploy_config.toml`` dict.
        env_path: Path to the ``.env`` file with secret values.
        store: The backend that adds the versions.
        profile: If given, only that profile's secrets are synced.
        dry_run: If True, the store mutates nothing; it may still read
            which secrets exist so the preview reflects reality.

    Returns:
        One :class:`SecretSyncResult` per secret-mapping entry. Missing
        env-var values produce a ``"skipped"`` result; no exception is
        raised so a partial sync (e.g. only OPENAI_API_KEY set in .env)
        succeeds for the present keys. A synced entry carries the pinned
        ref of the version it added.
    """
    mapping = derive_secret_mapping(deploy_config, profile=profile)

    if not mapping:
        logger.info(
            "no Secret Manager refs found in deploy_config "
            "(profile=%s) — nothing to sync",
            profile,
        )
        return []

    env_values = load_env_file(env_path)

    results: List[SecretSyncResult] = []
    for env_var, secret_name in mapping.items():
        value = env_values.get(env_var)

        if value is None or value == "":
            results.append(SecretSyncResult(
                secret_name=secret_name,
                env_var=env_var,
                action=ACTION_SKIPPED,
                detail=f"env var {env_var} not set in {env_path}",
            ))
            continue

        # One entry per call keeps one result per env var, in order, even
        # when two env vars name the same secret.
        (result,) = store.sync_secrets(None, {secret_name: value}, dry_run=dry_run)
        # The store doesn't know the env var name; stamp it here so the
        # CLI can render "created kestrel-openai-key <- OPENAI_API_KEY".
        result.env_var = env_var
        results.append(result)

    return results


__all__ = [
    "SecretStore",
    "SecretSyncResult",
    "parse_secret_reference",
    "resolve_secret_manager_version",
    "secret_ref_text",
    "ACTION_CREATED",
    "ACTION_UPDATED",
    "ACTION_SKIPPED",
    "ACTION_ERROR",
    "ACTION_DRY_RUN_CREATE",
    "ACTION_DRY_RUN_UPDATE",
    "derive_secret_mapping",
    "load_env_file",
    "sync_secret",
    "sync_all_secrets",
]
