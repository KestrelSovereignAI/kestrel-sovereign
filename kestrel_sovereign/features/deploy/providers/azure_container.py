"""
Azure Container Apps Deployment Provider.

Implements deployment to Azure Container Apps using the azure-mgmt-appcontainers SDK.
Supports both single-agent and multi_agent (multi-agent) deployment modes.

Release contract (#4412 L2): images live in an Azure Container Registry and
are deployed by digest; secrets live in one Key Vault and reach the app as
Key Vault references read by a user-assigned managed identity, never as
values. The registry, vault, identity and Container Apps environment are
provisioned out of band (X5, au-4412-1 C2): this backend checks them and
refuses by name, and never creates them.

Revision and job operations (#4412 L3, rv-4412-1 items 3 and 4) work on an
app that already exists in multiple-revision mode with ingress, and on a
Container Apps job that already exists. Three Container Apps facts shape
them:

* Whenever ingress is enabled, the traffic weights of the active revisions
  must total 100, and a revision that carries traffic cannot be
  deactivated. So ``quiesce`` routes all traffic to a *holding revision*
  (the profile's ``maintenance_image``, answering 503, holding no app
  connection) before it deactivates every application revision. A new
  revision is then created at 0% next to it, gated on its own URL, and
  promoted with explicit weights. Traffic is never left to
  ``latestRevision``, which would hand it to the newest ready revision.
* Secrets are application-scoped and shared by every revision, so a
  revision's secrets are app secrets named by their pinned version
  (``<env-name>-<version>``): a later release adds its own names and never
  changes what an earlier revision reads. A secret file is the same kind of
  app secret, projected by a Secret volume into its directory (#4412 L3b).
* A model built from the SDK carries defaults (``Configuration`` says
  ``Single``, ``Ingress`` says ``external=False``), so an update is always
  the app as read, changed in the fields the operation owns, and its
  outcome is decided by reading the result back by exact id.
"""

import asyncio
import logging
import os
import posixpath
import re
from datetime import timedelta
from pathlib import PurePosixPath
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)
from urllib.parse import urlsplit

import httpx

from ..contract import (
    LOG_QUERY_EXECUTION,
    SERVICE_OPERATIONS,
    ContractOperation,
    ImageDigestRef,
    InexactIdentityError,
    JobExecutionId,
    JobLogLocator,
    LogSystem,
    JobOutcome,
    JobSubmissionPhase,
    JobSubmitError,
    QuiesceError,
    QuiesceRecord,
    Revision,
    RevisionId,
    SecretStoreKind,
    SubmitIntent,
    SubmitIntentRecorder,
    VersionedSecretRef,
    drain_shortfalls,
    require_image_digest,
    require_revision_suffix,
    require_secret_refs,
)
from ..models import DeployManagerError, DeploymentProfile
from ..probes import HttpProbe, ProbeKind, declared_probes
from ..registry import (
    ImageRegistry,
    RegistryCredentials,
    RegistryError,
    Runner,
    new_registry_client,
)
from ..secrets import SecretStore, parse_secret_reference, secret_file_volume_name
from .base import DeployProvider, require_declared_secret_refs
from .policy import (
    failed_listing,
    failed_log_fetch,
    missing_sdk,
    offline_status,
    operation_error,
)

logger = logging.getLogger(__name__)

#: The Entra ID audience an ACR refresh-token exchange accepts.
_ACR_TOKEN_SCOPE = "https://containerregistry.azure.net/.default"
#: The fixed user name ACR takes a refresh token under (documented by ACR).
_ACR_REFRESH_TOKEN_USER = "00000000-0000-0000-0000-000000000000"
#: An Azure Container Registry login server in the public cloud, the one
#: audience ``_ACR_TOKEN_SCOPE`` names. An Entra ID token is exchanged with
#: no other host.
_ACR_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.azurecr\.io")
_MANAGED_IDENTITY_ID = re.compile(
    r"/subscriptions/(?P<subscription>[^/]+)/resourceGroups/(?P<group>[^/]+)"
    r"/providers/Microsoft\.ManagedIdentity/userAssignedIdentities/(?P<name>[^/]+)",
    re.IGNORECASE,
)
_MANAGED_ENVIRONMENT_ID = re.compile(
    r"/subscriptions/(?P<subscription>[^/]+)/resourceGroups/(?P<group>[^/]+)"
    r"/providers/Microsoft\.App/managedEnvironments/(?P<name>[^/]+)",
    re.IGNORECASE,
)

#: How long a control-plane write (an ARM long-running operation) is waited
#: on. ``LROPoller.result(timeout)`` returns, without raising, whatever it
#: has when the wait ends, so a release operation never reads success from
#: it: it reads the outcome back by exact id after the wait.
CONTROL_PLANE_WAIT_SECONDS = 600
#: The revision mode release operations require (``configuration.
#: activeRevisionsMode``); it is checked, never switched.
_MULTIPLE_REVISION_MODE = "multiple"
#: Revision suffixes reserved for the holding revision quiesce routes
#: traffic to: ``hold-`` and the first characters of the maintenance image's
#: digest, so one maintenance image is one holding revision, reused.
HOLDING_SUFFIX_PREFIX = "hold-"
_HOLDING_DIGEST_CHARACTERS = 12
#: The holding revision answers while the app is quiesced and scales to zero
#: otherwise; one replica is enough to answer 503.
_HOLDING_MIN_REPLICAS = 0
_HOLDING_MAX_REPLICAS = 1
#: ``appLogsConfiguration.destination`` values (compared casefolded).
_LOGS_TO_LOG_ANALYTICS = "log-analytics"
_LOGS_TO_AZURE_MONITOR = "azure-monitor"
_LOGS_NOT_STORED = "none"
#: One job execution's console output in the environment's Log Analytics
#: workspace: the replicas the system log names for the execution, then
#: their console lines. ``{job}`` is filled when the locator is made;
#: ``{execution}`` (``LOG_QUERY_EXECUTION``) when it is filled for one
#: execution. Checked against a Kestrel environment on 2027-01-01: each
#: execution selected exactly its own replica (#4549, rv-4549-1 item 3).
_LOG_ANALYTICS_EXECUTION_QUERY = (
    "let replicas = ContainerAppSystemLogs_CL"
    " | where JobName_s == '{job}' and ExecutionName_s == '" + LOG_QUERY_EXECUTION + "'"
    " and isnotempty(ReplicaName_s) | distinct ReplicaName_s;"
    " ContainerAppConsoleLogs_CL"
    " | where ContainerJobName_s == '{job}' and ContainerGroupName_s in (replicas)"
    " | order by TimeGenerated asc"
)
#: The environment variable that labels a job execution with the release
#: that submitted it (au-4412-1 C4). An execution template can carry no
#: other per-execution label, and recovery finds executions by it.
RELEASE_ID_ENV = "KESTREL_RELEASE_ID"
#: Revision states in which a provisioned, active revision can take traffic.
#: ``RunningAtMaxScale`` is ``Running`` with every replica its scale rule
#: allows, which is always the case when ``minReplicas == maxReplicas``. Like
#: ``ScaledToZero`` (below) it is absent from the published API spec and the
#: SDK enum (Azure/azure-rest-api-specs#29102) but is what the service reports.
_PROVISIONED = "provisioned"
_READY_RUNNING_STATES = frozenset({"running", "runningatmaxscale", "processing"})
#: What Container Apps reports for a revision whose scale rule lets it idle at
#: no replicas, while it has no requests. Newer than the SDK's
#: ``RevisionRunningState`` enum, so it arrives as a plain string.
_SCALED_TO_ZERO = "scaledtozero"
_UNHEALTHY = "unhealthy"
#: App provisioning states in which its last operation has finished, one way
#: or another. Container Apps shows an update's requested configuration while
#: it is ``InProgress`` (and after it ``Failed``), so a release writes only to
#: a settled app, and a write is done only once the app reads ``Succeeded``.
_APP_SETTLED = frozenset({"succeeded", "failed", "canceled"})
_APP_SUCCEEDED = "succeeded"
#: Execution states read as an outcome; every other state is UNKNOWN (X3).
#: Container Apps reports no separate timeout state: a replica killed at
#: ``replicaTimeout`` reads ``Failed``. ``Stopped`` is a stopped execution.
_EXECUTION_OUTCOMES: Mapping[str, JobOutcome] = {
    "succeeded": JobOutcome.SUCCEEDED,
    "failed": JobOutcome.FAILED,
    "stopped": JobOutcome.CANCELLED,
    "running": JobOutcome.RUNNING,
    "processing": JobOutcome.RUNNING,
}
#: An app secret name: lowercase letters, digits and hyphens.
_APP_SECRET_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
#: A job name, as Container Apps accepts it and a JobExecutionId requires.
_JOB_NAME = re.compile(r"[a-z](?:[a-z0-9-]{0,30}[a-z0-9])?")
#: The volume type that projects app secrets into files. A Secret volume
#: that lists no secrets mounts every app secret, so one is never sent empty.
_SECRET_VOLUME = "Secret"
#: Container Apps' name for each declared probe kind, and the scheme every
#: declared probe uses: a profile declares HTTP GET probes only.
_ACA_PROBE_TYPES: Mapping[ProbeKind, str] = {
    ProbeKind.STARTUP: "Startup",
    ProbeKind.LIVENESS: "Liveness",
    ProbeKind.READINESS: "Readiness",
}
_ACA_PROBE_SCHEME = "HTTP"
#: The inclusive range of each probe timing Container Apps accepts. The
#: delay, period and timeout ranges are the REST spec's (``ContainerAppProbe``,
#: 2025-07-01). For ``failureThreshold`` the spec's text says 1-10, but the
#: platform's own default probes use 240 (startup) and 48 (readiness), and
#: Microsoft reports both accepted (microsoft/azure-container-apps#1100), so
#: the bound here is the platform's own 240. A lower limit Container Apps
#: enforces for one probe type refuses the write
#: (``ContainerAppProbeFailureThresholdOutOfRange``), and ``create_revision``
#: then reads the revision back as not created, with Azure's error.
_ACA_PROBE_RANGES: Mapping[str, Tuple[int, int]] = {
    "initial_delay_seconds": (1, 60),
    "period_seconds": (1, 240),
    "timeout_seconds": (1, 240),
    "failure_threshold": (1, 240),
}
#: A ``secret_files`` path has the file's directory and name below ``/``.
_MIN_SECRET_FILE_PARTS = 3

_T = TypeVar("_T")


class _WriteStillRunning(DeployManagerError):
    """A control-plane write outlasted its wait; it may still apply."""


def _profile_label(profile: DeploymentProfile) -> str:
    return f"Azure Container Apps profile for service {profile.service_name!r}"


def require_region(profile: DeploymentProfile) -> str:
    """The profile's region; unset is refused, there is no default (rv-4412-1 item 7)."""
    region = (profile.region or "").strip()
    if not region:
        raise DeployManagerError(
            f"{_profile_label(profile)} sets no region; set region explicitly "
            "(there is no default region)"
        )
    return region


def require_managed_identity(profile: DeploymentProfile) -> str:
    """The resource id of the user-assigned identity the app runs as."""
    identity = (profile.managed_identity or "").strip()
    if not identity:
        raise DeployManagerError(
            f"{_profile_label(profile)} sets no managed_identity; set it to the "
            "resource id of the provisioned user-assigned managed identity that "
            "reads the Key Vault and pulls from the registry (it is never created)"
        )
    if _MANAGED_IDENTITY_ID.fullmatch(identity) is None:
        raise DeployManagerError(
            f"managed_identity {identity!r} is not a user-assigned identity resource id "
            "(/subscriptions/<id>/resourceGroups/<group>/providers/"
            "Microsoft.ManagedIdentity/userAssignedIdentities/<name>)"
        )
    return identity


def require_key_vault_url(profile: DeploymentProfile) -> str:
    """The one Key Vault every ``[secrets]`` entry of the profile names."""
    url = (profile.key_vault_url or "").strip()
    if not url:
        raise DeployManagerError(
            f"{_profile_label(profile)} names secrets but sets no key_vault_url; "
            "set it to the provisioned Key Vault (https://<vault>.vault.azure.net). "
            "Secrets are Key Vault references only, and the vault is never created"
        )
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or parts.username
        or parts.password
        or parts.port is not None
    ):
        raise DeployManagerError(
            f"key_vault_url {url!r} is not a Key Vault URL: expected "
            "https://<vault>.<cloud suffix> with no path"
        )
    return f"https://{parts.hostname}"


def require_managed_environment(profile: DeploymentProfile) -> str:
    """The resource id of the Container Apps environment (au-4412-1 C2).

    There is no default environment, and it is never created: an unset or
    malformed id is refused by name.
    """
    environment = (profile.managed_environment or "").strip()
    if not environment:
        raise DeployManagerError(
            f"{_profile_label(profile)} sets no managed_environment; set it to the "
            "resource id of the provisioned Container Apps environment the app and "
            "its jobs run in (it is never created)"
        )
    if _MANAGED_ENVIRONMENT_ID.fullmatch(environment) is None:
        raise DeployManagerError(
            f"managed_environment {environment!r} is not a Container Apps environment "
            "resource id (/subscriptions/<id>/resourceGroups/<group>/providers/"
            "Microsoft.App/managedEnvironments/<name>)"
        )
    return environment


def require_maintenance_image(profile: DeploymentProfile) -> ImageDigestRef:
    """The digest-pinned image of the holding revision quiesce routes traffic to."""
    reference = (profile.maintenance_image or "").strip()
    if not reference:
        raise DeployManagerError(
            f"{_profile_label(profile)} sets no maintenance_image; quiesce routes the "
            "app's traffic to a holding revision of that image (<registry>/<repo>@"
            "sha256:<digest>, answering 503) before it deactivates the app's revisions"
        )
    return ImageDigestRef.parse(reference)


def _same_resource(left: Optional[str], right: str) -> bool:
    """Whether two ARM resource ids name the same resource (ids ignore case)."""
    return isinstance(left, str) and left.rstrip("/").casefold() == right.rstrip("/").casefold()


def _job_identity(profile: DeploymentProfile, app_identity: str) -> str:
    """An omitted binding shares the app identity. A supplied one must be distinct."""
    identity = profile.job_managed_identity
    if identity is None:
        if profile.job_secret_keys is not None:
            raise DeployManagerError("job_secret_keys requires job_managed_identity")
        return app_identity
    if (
        not isinstance(identity, str)
        or not _MANAGED_IDENTITY_ID.fullmatch(identity)
        or not re.fullmatch(r"[\w.()/-]+", identity, re.ASCII)
        or _same_resource(identity, app_identity)
    ):
        raise DeployManagerError(
            "job_managed_identity must name a user-assigned identity by resource id "
            "distinct from managed_identity"
        )
    return identity


def _holding_suffix(image: ImageDigestRef) -> str:
    return f"{HOLDING_SUFFIX_PREFIX}{image.digest.split(':', 1)[1][:_HOLDING_DIGEST_CHARACTERS]}"


def _revision_name(service: str, suffix: str) -> str:
    return f"{service}--{suffix}"


def _is_holding(revision: RevisionId) -> bool:
    return revision.name.startswith(_revision_name(revision.service, HOLDING_SUFFIX_PREFIX))


def _pinned_image(template: Any) -> Optional[ImageDigestRef]:
    """The one digest-pinned image a revision template runs, else ``None``."""
    containers = list(getattr(template, "containers", None) or [])
    if len(containers) != 1 or type(containers[0].image) is not str:
        return None
    try:
        return ImageDigestRef.parse(containers[0].image)
    except InexactIdentityError:
        return None


def _is_activated(found: Any) -> bool:
    """Active and provisioned: the platform will route traffic it is given."""
    return found.active is True and (found.provisioning_state or "").casefold() == _PROVISIONED


def _declares_scale_to_zero(found: Any) -> bool:
    """The revision's own template sets ``minReplicas`` to exactly 0."""
    scale = getattr(getattr(found, "template", None), "scale", None)
    minimum = getattr(scale, "min_replicas", None)
    return type(minimum) is int and minimum == 0


def _is_ready(found: Any) -> bool:
    """Activated, not reported unhealthy, and running or idle by design.

    Running means running replicas. A revision whose template sets
    ``minReplicas`` to 0 (every holding revision does) reads ``ScaledToZero``
    whenever it has no requests, including while it holds all of the traffic,
    and Container Apps starts a replica on the next request. That is its
    ready state. A revision that declares no such minimum, or any other
    minimum, is not ready at zero.
    """
    running = (found.running_state or "").casefold()
    return (
        _is_activated(found)
        and (found.health_state or "").casefold() != _UNHEALTHY
        and (
            running in _READY_RUNNING_STATES
            or (running == _SCALED_TO_ZERO and _declares_scale_to_zero(found))
        )
    )


def _app_secret_name(label: str, ref: VersionedSecretRef) -> str:
    """The app secret a revision reads ``ref`` through: one per pinned version.

    ``label`` is the env var that reads it, or, for a secret file, the
    secret's own name in the vault.
    """
    name = f"{label.lower().replace('_', '-')}-{ref.version}"
    if _APP_SECRET_NAME.fullmatch(name) is None:
        raise DeployManagerError(
            f"secret {label} cannot name a Container Apps secret ({name!r}); "
            "use letters, digits, hyphens and underscores, starting with a letter or digit"
        )
    return name


def _key_vault_secret_url(vault_url: str, ref: VersionedSecretRef) -> str:
    return f"{vault_url}/secrets/{ref.name}/{ref.version}"


def _want_app_secret(
    wanted: Dict[str, str], label: str, ref: VersionedSecretRef, vault_url: str
) -> str:
    """Add the app secret that reads ``ref`` to ``wanted`` (name -> Key Vault URL).

    The name is ``<label>-<version>`` (:func:`_app_secret_name`) and the URL
    names that exact version (X2). Entries that pin the same version under
    one name share its app secret; one name for two references is refused.
    Returns the name.
    """
    name = _app_secret_name(label, ref)
    url = _key_vault_secret_url(vault_url, ref)
    if wanted.setdefault(name, url) != url:
        raise DeployManagerError(
            f"two secrets map to the app secret name {name!r} with different Key Vault "
            "references; rename one"
        )
    return name


def _refuse_secret_file_adoptions(profile: DeploymentProfile) -> None:
    """``secret_file_adoptions`` adopts a manual Cloud Run volume; Azure has none."""
    if profile.secret_file_adoptions:
        raise DeployManagerError(
            "secret_file_adoptions is supported only on Cloud Run, where it adopts an "
            "existing manual volume; remove it from this Azure profile"
        )


def _secret_file_layout(paths: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """Group ``secret_files`` paths by directory: ``{directory: {file name: path}}``.

    Each path must be absolute and normalised (as ``posixpath.normpath``
    writes it, one leading ``/``), name a file below a directory other than
    ``/``, be printable, and hold no ``:``, which a Container Apps mount path
    cannot. Each directory is one read-only volume mount, holding every
    file declared in it, so a directory inside another one is refused.
    """
    layout: Dict[str, Dict[str, str]] = {}
    for path in sorted(paths):
        pure = PurePosixPath(path)
        if (
            not path.startswith("/")
            or path.startswith("//")
            or posixpath.normpath(path) != path
            or len(pure.parts) < _MIN_SECRET_FILE_PARTS
            or ":" in path
            or not path.isprintable()
        ):
            raise DeployManagerError(
                f"secret_files path {path!r} is not an absolute, normalised path to a file "
                "below a directory (for example /var/run/app/key.json), without ':'"
            )
        layout.setdefault(str(pure.parent), {})[pure.name] = path
    directories = sorted(layout)
    for outer in directories:
        for inner in directories:
            if inner != outer and PurePosixPath(inner).is_relative_to(outer):
                raise DeployManagerError(
                    f"secret_files mount {outer} and {inner}, one inside the other; each "
                    "directory is one read-only secret volume, so put the files in "
                    "directories that do not contain each other"
                )
    return {directory: dict(sorted(layout[directory].items())) for directory in directories}


def _secret_file_volumes(
    layout: Mapping[str, Mapping[str, str]], app_secrets: Mapping[str, str]
) -> Tuple[List[Any], List[Any]]:
    """One Secret volume per directory, and the container's mount of each.

    ``layout`` is :func:`_secret_file_layout`'s; ``app_secrets`` maps each
    path to the app secret it reads. Each volume lists exactly its own
    files, each projected at its file name.
    """
    from azure.mgmt.appcontainers.models import SecretVolumeItem, Volume, VolumeMount

    volumes: List[Any] = []
    mounts: List[Any] = []
    for directory, files in layout.items():
        name = secret_file_volume_name(directory)
        volumes.append(
            Volume(
                name=name,
                storage_type=_SECRET_VOLUME,
                secrets=[
                    SecretVolumeItem(secret_ref=app_secrets[path], path=file_name)
                    for file_name, path in files.items()
                ],
            )
        )
        mounts.append(VolumeMount(volume_name=name, mount_path=directory))
    return volumes, mounts


def require_aca_probes(profile: DeploymentProfile) -> Tuple[HttpProbe, ...]:
    """The profile's declared probes, refused by name outside Container Apps' ranges."""
    probes = declared_probes(profile)
    for probe in probes:
        for timing, value in probe.timings().items():
            low, high = _ACA_PROBE_RANGES[timing]
            if not low <= value <= high:
                raise DeployManagerError(
                    f"{_profile_label(profile)}: [probes.{probe.kind.value}] {timing} = "
                    f"{value} is outside {low}-{high}, the range Container Apps accepts; "
                    "leave it unset for the platform's default"
                )
    return probes


def _container_probes(probes: Sequence[HttpProbe]) -> List[Any]:
    """The declared probes as Container Apps HTTP GET probes, timings as declared."""
    from azure.mgmt.appcontainers.models import ContainerAppProbe, ContainerAppProbeHttpGet

    return [
        ContainerAppProbe(
            type=_ACA_PROBE_TYPES[probe.kind],
            http_get=ContainerAppProbeHttpGet(
                path=probe.path, port=probe.port, scheme=_ACA_PROBE_SCHEME
            ),
            **probe.timings(),
        )
        for probe in probes
    ]


def _revision_mode(app: Any) -> str:
    configuration = getattr(app, "configuration", None)
    mode = getattr(configuration, "active_revisions_mode", None)
    return mode if isinstance(mode, str) else ""


def _refuse_release_managed_app(service: str, app: Any) -> None:
    """Refuse ``deploy`` on an app the release operations manage.

    ``deploy`` replaces the whole app, and its ``Configuration`` says
    single-revision mode with traffic to the latest revision: on an app in
    multiple-revision mode it would switch the mode and move all traffic to
    an ungated revision.
    """
    if _revision_mode(app).casefold() == _MULTIPLE_REVISION_MODE:
        raise DeployManagerError(
            f"container app {service} is in multiple-revision mode, so release "
            "operations manage its revisions and traffic; deploy would switch it to "
            "single-revision mode and route all traffic to the new revision"
        )


def require_acr_host(repository: str) -> str:
    """The login server of ``repository``, refused unless it is an ACR.

    The push and the read-back present an Entra ID token exchanged with
    this host, so any other host is refused before a token is requested.
    """
    host = repository.split("/", 1)[0]
    if _ACR_HOST.fullmatch(host) is None:
        raise DeployManagerError(
            f"registry host {host!r} is not an Azure Container Registry "
            "(<name>.azurecr.io); an Azure profile's registry must be one"
        )
    return host


def require_registry(profile: Optional[DeploymentProfile]) -> str:
    """The profile's Azure Container Registry (login server[/namespace])."""
    registry = ((profile.registry if profile is not None else None) or "").strip().rstrip("/")
    if not registry:
        where = _profile_label(profile) if profile is not None else "an unscoped build"
        raise DeployManagerError(
            f"{where} names no registry; Azure images push to the provisioned "
            "Azure Container Registry the profile sets (registry = "
            "'<name>.azurecr.io'), which is never created. Build with --profile"
        )
    require_acr_host(registry)
    return registry


class AzureContainerProvider(DeployProvider, ImageRegistry, SecretStore):
    """
    Provider that deploys to Azure Container Apps.

    Azure Container Apps is a serverless container platform that supports:
    - Scale to zero with min_replicas=0
    - Automatic HTTPS with managed certificates
    - Container revision management
    - Integrated monitoring via Azure Monitor

    Authentication chain:
    1. DefaultAzureCredential (Azure CLI, Managed Identity, env vars)
    2. AZURE_CLIENT_ID + AZURE_CLIENT_SECRET + AZURE_TENANT_ID env vars

    Required environment variables:
    - AZURE_SUBSCRIPTION_ID: Azure subscription ID
    - AZURE_RESOURCE_GROUP: Resource group for container apps

    The profile sets ``region`` (no default), ``registry`` (an ACR),
    ``managed_identity``, ``managed_environment`` and, when it names
    secrets, ``key_vault_url``; ``quiesce`` also needs ``maintenance_image``.
    """

    # The service surface, the image registry, secret resolution, jobs and
    # revision operations. Key Vault values are set provider-natively, so
    # this store does not sync (#4507); a strategy that needs SYNC_SECRETS
    # refuses by name.
    contract_operations = SERVICE_OPERATIONS | frozenset(
        {
            ContractOperation.PUSH_IMAGE,
            ContractOperation.RESOLVE_SECRET,
            ContractOperation.RUN_JOB,
            ContractOperation.CHECK_JOB,
            ContractOperation.JOB_LOG_LOCATOR,
            ContractOperation.JOB_OUTCOME,
            ContractOperation.FIND_JOB_EXECUTIONS,
            ContractOperation.CREATE_REVISION,
            ContractOperation.LIST_REVISIONS,
            ContractOperation.REVISION_URL,
            ContractOperation.PROMOTE,
            ContractOperation.DEACTIVATE,
            ContractOperation.ROLLBACK,
            ContractOperation.QUIESCE,
        }
    )
    secret_store_kind = SecretStoreKind.KEY_VAULT

    def __init__(
        self,
        subscription_id: Optional[str] = None,
        resource_group: Optional[str] = None,
    ):
        self.subscription_id = subscription_id or os.getenv("AZURE_SUBSCRIPTION_ID")
        self.resource_group = resource_group or os.getenv("AZURE_RESOURCE_GROUP")

        if not self.subscription_id:
            raise DeployManagerError(
                "AZURE_SUBSCRIPTION_ID is required for Azure Container Apps deployments"
            )
        if not self.resource_group:
            raise DeployManagerError(
                "AZURE_RESOURCE_GROUP is required for Azure Container Apps deployments"
            )

        self._client = None
        self._credential = None
        self._secret_clients: Dict[str, Any] = {}

    def _get_credential(self):
        """Get Azure credential using DefaultAzureCredential."""
        if self._credential is None:
            try:
                from azure.identity import DefaultAzureCredential

                self._credential = DefaultAzureCredential()
            except ImportError as e:
                raise missing_sdk("azure-identity") from e
        return self._credential

    def _get_client(self):
        """Lazy-load the Container Apps management client."""
        if self._client is None:
            try:
                from azure.mgmt.appcontainers import ContainerAppsAPIClient

                self._client = ContainerAppsAPIClient(
                    credential=self._get_credential(),
                    subscription_id=self.subscription_id,
                )
            except ImportError as e:
                raise missing_sdk("azure-mgmt-appcontainers") from e
        return self._client

    def _get_secret_client(self, vault_url: str):
        """The Key Vault secrets client for ``vault_url``, one per vault."""
        client = self._secret_clients.get(vault_url)
        if client is None:
            try:
                from azure.keyvault.secrets import SecretClient
            except ImportError as e:
                raise missing_sdk("azure-keyvault-secrets") from e
            client = SecretClient(vault_url=vault_url, credential=self._get_credential())
            self._secret_clients[vault_url] = client
        return client

    def _get_identity_client(self, subscription_id: str):
        """The managed-identity management client for ``subscription_id``."""
        try:
            from azure.mgmt.msi import ManagedServiceIdentityClient
        except ImportError as e:
            raise missing_sdk("azure-mgmt-msi") from e
        return ManagedServiceIdentityClient(
            credential=self._get_credential(), subscription_id=subscription_id
        )

    # ------------------------------------------------------------------
    # ImageRegistry: the profile's Azure Container Registry
    # ------------------------------------------------------------------

    def image_repository(self, profile: Optional[DeploymentProfile], image_name: str) -> str:
        """``<profile.registry>/<image_name>``; a profile without one refuses."""
        return f"{require_registry(profile)}/{image_name}"

    def registry_credentials(
        self, profile: Optional[DeploymentProfile], repository: str
    ) -> RegistryCredentials:
        """An ACR refresh token, exchanged for this process's Entra ID token.

        The Entra ID token comes from ``DefaultAzureCredential`` (the az
        login, a workload identity, a managed identity). No password or
        admin key is read from the environment.
        """
        host = require_acr_host(repository)
        # The credential first: it refuses by name when the SDK is missing,
        # and azure-core (the exceptions below) ships with it.
        credential = self._get_credential()
        from azure.core.exceptions import AzureError

        try:
            aad_token = credential.get_token(_ACR_TOKEN_SCOPE).token
        except AzureError as e:
            raise DeployManagerError(
                f"no Azure credential to authenticate to registry {host}: {e}"
            ) from e
        try:
            with new_registry_client() as http:
                response = http.post(
                    f"https://{host}/oauth2/exchange",
                    data={
                        "grant_type": "access_token",
                        "service": host,
                        "access_token": aad_token,
                    },
                )
        except httpx.HTTPError as e:
            raise RegistryError(f"could not reach registry {host}: {e}") from e
        if response.status_code != 200:
            raise RegistryError(
                f"registry {host} refused the Entra ID token exchange "
                f"(HTTP {response.status_code}); does the deploying identity hold "
                "AcrPush on it?"
            )
        try:
            refresh_token = response.json().get("refresh_token")
        except ValueError as e:
            raise RegistryError(f"registry {host} answered its token exchange with non-JSON") from e
        if not isinstance(refresh_token, str) or not refresh_token:
            raise RegistryError(f"registry {host} answered its token exchange without a token")
        return RegistryCredentials(_ACR_REFRESH_TOKEN_USER, refresh_token)

    def authenticate_push(
        self, profile: Optional[DeploymentProfile], repository: str, runner: Runner
    ) -> None:
        """``docker login`` to the ACR with an exchanged refresh token.

        The token goes to docker on stdin, never on the command line or in
        the environment, and never into the build.
        """
        credentials = self.registry_credentials(profile, repository)
        host = require_acr_host(repository)
        result = runner(
            ["docker", "login", host, "--username", credentials.username, "--password-stdin"],
            input=credentials.password,
        )
        if result.returncode != 0:
            raise RegistryError(
                f"docker login to registry {host} failed (exit {result.returncode})"
            )

    # ------------------------------------------------------------------
    # SecretStore: the profile's Key Vault, references only
    # ------------------------------------------------------------------

    def resolve_secret(self, profile: DeploymentProfile, reference: str) -> VersionedSecretRef:
        """Pin a ``[secrets]`` entry to one enabled version in the profile's vault.

        ``<name>`` pins the current version (the newest one created);
        ``<name>:<version>`` must name an existing version. The version
        must be enabled and inside its activation window. Only version
        properties are listed: no secret value is read.

        Raises:
            InexactIdentityError: the entry is not a Key Vault reference.
            DeployManagerError: the profile names no vault, the secret or
                version does not exist, is disabled, expired or not yet
                active, or the vault could not be read.
        """
        from datetime import datetime, timezone

        vault_url = require_key_vault_url(profile)
        name, version = parse_secret_reference(reference)
        if version is not None:
            # Validates the pinned form before the vault is asked.
            VersionedSecretRef(self.secret_store_kind, name, version)
        # The client first: it refuses by name when the SDK is missing, and
        # azure-core (the exceptions below) ships with it.
        client = self._get_secret_client(vault_url)
        from azure.core.exceptions import AzureError, ResourceNotFoundError

        # Until the vault answers, the entry may not name a secret at all (a
        # pasted value fits the name grammar), so these two messages, and the
        # SDK error text that quotes the request URL, never repeat it.
        try:
            versions = list(client.list_properties_of_secret_versions(name))
        except ResourceNotFoundError as e:
            raise DeployManagerError(
                f"Key Vault {vault_url} has no secret by the name this entry gives"
            ) from e
        except AzureError as e:
            status = getattr(e, "status_code", None)
            detail = f"{type(e).__name__}, HTTP {status}" if status else type(e).__name__
            raise DeployManagerError(
                f"could not list the versions of the secret this entry names in "
                f"Key Vault {vault_url} ({detail})"
            ) from e
        where = f"secret {name!r} in Key Vault {vault_url}"
        if not versions:
            raise DeployManagerError(f"{where} has no versions")
        if version is None:
            undated = [found for found in versions if found.created_on is None]
            if undated:
                raise DeployManagerError(
                    f"Key Vault reported a version of {where} without a creation time; "
                    "the current version cannot be told apart"
                )
            chosen = max(versions, key=lambda found: found.created_on)
            which = "the current version"
        else:
            matches = [found for found in versions if found.version == version]
            if not matches:
                raise DeployManagerError(f"{where} has no version {version}")
            chosen = matches[0]
            which = f"version {version}"
        if chosen.enabled is not True:
            raise DeployManagerError(f"{which} of {where} is disabled")
        now = datetime.now(timezone.utc)
        if chosen.expires_on is not None and chosen.expires_on <= now:
            raise DeployManagerError(f"{which} of {where} expired at {chosen.expires_on}")
        if chosen.not_before is not None and chosen.not_before > now:
            raise DeployManagerError(
                f"{which} of {where} is not active until {chosen.not_before}"
            )
        return VersionedSecretRef(self.secret_store_kind, name, chosen.version)

    # ------------------------------------------------------------------
    # Preflight: what must already exist (X5: never provisioned here)
    # ------------------------------------------------------------------

    def _require_identity_exists(self, identity: str) -> Any:
        """Read the user-assigned identity, refusing by name if it does not exist."""
        parts = _MANAGED_IDENTITY_ID.fullmatch(identity)
        # The client first: it refuses by name when the SDK is missing, and
        # azure-core (the exceptions below) ships with it.
        identities = self._get_identity_client(parts["subscription"]).user_assigned_identities
        from azure.core.exceptions import AzureError, ResourceNotFoundError

        try:
            return identities.get(resource_group_name=parts["group"], resource_name=parts["name"])
        except ResourceNotFoundError as e:
            raise DeployManagerError(
                f"managed identity {identity} does not exist; provision it before "
                "deploying (it is never created here)"
            ) from e
        except AzureError as e:
            raise DeployManagerError(f"could not read managed identity {identity}: {e}") from e

    def _require_environment_exists(self, environment: str) -> None:
        """Refuse by name unless the Container Apps environment exists (C2).

        The environment is read, never created: a missing one is a
        precondition the operator provisions (X5).
        """
        self._read_environment(environment)

    def _read_environment(self, environment: str) -> Any:
        """The Container Apps environment, read by id; absent or unreadable raises."""
        parts = _MANAGED_ENVIRONMENT_ID.fullmatch(environment)
        if parts["subscription"].casefold() != self.subscription_id.casefold():
            raise DeployManagerError(
                f"managed_environment {environment} is not in subscription "
                f"{self.subscription_id}, where the app and its jobs are managed"
            )
        azure_error, not_found = self._azure_errors()
        try:
            return self._get_client().managed_environments.get(
                resource_group_name=parts["group"], environment_name=parts["name"]
            )
        except not_found as e:
            raise DeployManagerError(
                f"Container Apps environment {environment} does not exist; provision it "
                "before deploying (it is never created here)"
            ) from e
        except azure_error as e:
            raise DeployManagerError(
                f"could not read Container Apps environment {environment}: {e}"
            ) from e

    def preflight(
        self,
        profile: DeploymentProfile,
        image: ImageDigestRef,
        refs: Mapping[str, VersionedSecretRef],
    ) -> str:
        """Check what the deploy relies on, and return the identity it runs as.

        The region, registry, identity and Container Apps environment must
        be set; the image must come from the profile's registry (the
        identity is its pull credential); the vault must be set when the
        profile names secrets; and the identity and the environment must
        exist. The preflight creates nothing (X5, au-4412-1 C2).
        """
        require_region(profile)
        identity = require_managed_identity(profile)
        environment = require_managed_environment(profile)
        registry = require_registry(profile)
        if not image.repository.startswith(f"{registry}/"):
            raise DeployManagerError(
                f"image {image} is not in the profile's registry {registry}; "
                "the app pulls only from that registry, as its managed identity"
            )
        if refs:
            require_key_vault_url(profile)
        self._require_identity_exists(identity)
        self._require_environment_exists(environment)
        return identity

    async def deploy(
        self,
        image: ImageDigestRef,
        service_name: str,
        profile: DeploymentProfile,
        env_vars: Optional[Dict[str, str]] = None,
        secrets: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> Dict[str, Any]:
        """Deploy to Azure Container Apps.

        ``image`` is digest-pinned and must come from the profile's registry.
        ``secrets`` holds a pinned Key Vault reference for every
        ``profile.secrets`` entry: each becomes an app secret that ACA reads
        from the vault as the profile's managed identity (rv-4412-1 item 2).
        No secret value is sent, and the profile's own strings are not.
        The profile's declared ``probes`` are written on the container.
        ``secret_files`` is refused: only ``create_revision`` mounts them,
        from the versions a release pins and records.
        """
        _refuse_secret_file_adoptions(profile)
        if profile.secret_files:
            raise DeployManagerError(
                "secret_files on Azure are mounted only by the release operations "
                "(create_revision), which mount the Key Vault versions a release pins; "
                "deploy does not mount secret files"
            )
        probes = require_aca_probes(profile)
        image = require_image_digest(image)
        refs = require_declared_secret_refs(profile, secrets, self.secret_store_kind)
        aca_names: Dict[str, str] = {}
        for key in refs:
            # ACA secret names are lowercase alphanumerics and hyphens.
            aca_name = key.lower().replace("_", "-")
            if aca_name in aca_names:
                raise DeployManagerError(
                    f"secrets {aca_names[aca_name]} and {key} both map to the app "
                    f"secret name {aca_name!r}; rename one"
                )
            aca_names[aca_name] = key
        try:
            # What must already exist is checked before the app write.
            identity = await asyncio.to_thread(self.preflight, profile, image, refs)
            from azure.core.exceptions import ResourceNotFoundError
            from azure.mgmt.appcontainers.models import (
                Configuration,
                Container,
                ContainerApp,
                EnvironmentVar,
                Ingress,
                ManagedServiceIdentity,
                Scale,
                Secret,
                Template,
                UserAssignedIdentity,
            )
            from azure.mgmt.appcontainers.models import (
                RegistryCredentials as RegistryPullCredentials,
            )

            client = self._get_client()
            # Preflight confirmed it exists; it is never created (C2).
            env_id = require_managed_environment(profile)

            # Build environment variables
            env_list = []
            all_env_vars = {**profile.env_vars, **(env_vars or {})}
            for key, value in all_env_vars.items():
                env_list.append(EnvironmentVar(name=key, value=value))

            # Key Vault references, each pinned to one version (X2) and read
            # by the user-assigned identity. No value leaves this process.
            vault_url = require_key_vault_url(profile) if refs else None
            secret_list = []
            for aca_name, key in aca_names.items():
                ref = refs[key]
                secret_list.append(
                    Secret(
                        name=aca_name,
                        key_vault_url=f"{vault_url}/secrets/{ref.name}/{ref.version}",
                        identity=identity,
                    )
                )
                env_list.append(EnvironmentVar(name=key, secret_ref=aca_name))

            # Build container spec
            container = Container(
                name=service_name,
                image=str(image),
                env=env_list,
                resources={
                    "cpu": float(profile.cpu),
                    "memory": profile.memory,
                },
                probes=_container_probes(probes) or None,
            )

            # Build scale rules
            scale = Scale(
                min_replicas=profile.min_instances,
                max_replicas=profile.max_instances,
            )

            # Build ingress (external, HTTPS)
            ingress = Ingress(
                external=True,
                target_port=profile.port,
                transport="auto",
            )

            # Build the container app
            container_app = ContainerApp(
                location=profile.region,
                identity=ManagedServiceIdentity(
                    type="UserAssigned",
                    user_assigned_identities={identity: UserAssignedIdentity()},
                ),
                managed_environment_id=env_id,
                configuration=Configuration(
                    ingress=ingress,
                    secrets=secret_list if secret_list else None,
                    registries=[
                        RegistryPullCredentials(server=image.registry, identity=identity)
                    ],
                ),
                template=Template(
                    containers=[container],
                    scale=scale,
                ),
            )

            # Check if app exists (update vs create)
            try:
                existing = await asyncio.to_thread(
                    client.container_apps.get,
                    resource_group_name=self.resource_group,
                    container_app_name=service_name,
                )
                logger.info(f"Updating existing Container App: {service_name}")
                _refuse_release_managed_app(service_name, existing)
            except ResourceNotFoundError:
                logger.info(f"Creating new Container App: {service_name}")

            # Create or update
            poller = await asyncio.to_thread(
                client.container_apps.begin_create_or_update,
                resource_group_name=self.resource_group,
                container_app_name=service_name,
                container_app_envelope=container_app,
            )

            # Wait for completion
            logger.info("Waiting for Container App deployment to complete...")
            result = await asyncio.to_thread(poller.result, timeout=CONTROL_PLANE_WAIT_SECONDS)

            # Get the FQDN
            service_url = None
            if result.configuration and result.configuration.ingress:
                fqdn = result.configuration.ingress.fqdn
                if fqdn:
                    service_url = f"https://{fqdn}"

            logger.info(f"Deployment complete: {service_url}")

            return {
                "service_url": service_url,
                "revision": result.latest_revision_name,
                "status": "active",
            }

        except Exception as e:
            raise operation_error(ContractOperation.DEPLOY, e, logger) from e

    async def get_status(self, service_name: str) -> Dict[str, Any]:
        """Get Azure Container App status."""
        try:
            client = self._get_client()

            app = await asyncio.to_thread(
                client.container_apps.get,
                resource_group_name=self.resource_group,
                container_app_name=service_name,
            )

            # Determine status from provisioning state
            provisioning_state = (app.provisioning_state or "").lower()
            if provisioning_state == "succeeded":
                status = "active"
            elif provisioning_state in ("inprogress", "updating"):
                status = "deploying"
            elif provisioning_state == "failed":
                status = "failed"
            else:
                status = "unknown"

            # Get URL
            service_url = None
            if app.configuration and app.configuration.ingress:
                fqdn = app.configuration.ingress.fqdn
                if fqdn:
                    service_url = f"https://{fqdn}"

            return {
                "status": status,
                "service_url": service_url,
                "revision": app.latest_revision_name,
                "health": "healthy" if status == "active" else "unknown",
            }

        except ImportError as e:
            raise operation_error(ContractOperation.GET_STATUS, e, logger) from e
        except Exception as e:
            # App not found
            if "ResourceNotFound" in str(type(e).__name__) or "not found" in str(e).lower():
                return offline_status()
            raise operation_error(ContractOperation.GET_STATUS, e, logger) from e

    async def teardown(self, service_name: str) -> Dict[str, Any]:
        """Delete an Azure Container App."""
        try:
            client = self._get_client()

            # Check if app exists
            try:
                await asyncio.to_thread(
                    client.container_apps.get,
                    resource_group_name=self.resource_group,
                    container_app_name=service_name,
                )
            except Exception:
                return {
                    "status": "not_found",
                    "message": f"Container App {service_name} not found",
                }

            logger.info(f"Deleting Container App: {service_name}")
            poller = await asyncio.to_thread(
                client.container_apps.begin_delete,
                resource_group_name=self.resource_group,
                container_app_name=service_name,
            )

            # Wait for deletion
            await asyncio.to_thread(poller.result, timeout=300)

            logger.info(f"Container App {service_name} deleted")

            return {
                "status": "deleted",
                "message": f"Container App {service_name} deleted successfully",
            }

        except Exception as e:
            raise operation_error(ContractOperation.TEARDOWN, e, logger) from e

    async def get_logs(self, service_name: str, lines: int = 100) -> str:
        """Get recent logs from Azure Container App via system logs.

        Uses the Container Apps system log stream. For richer queries,
        Azure Monitor / Log Analytics workspace integration is recommended.
        """
        try:
            client = self._get_client()

            # List recent revisions to get log sources
            revisions = await asyncio.to_thread(
                client.container_apps_revisions.list_revisions,
                resource_group_name=self.resource_group,
                container_app_name=service_name,
            )

            revision_names = []
            for rev in revisions:
                revision_names.append(rev.name)

            if not revision_names:
                return f"No revisions found for Container App {service_name}"

            # Get replica logs from the latest revision
            # Note: Full log retrieval requires Log Analytics workspace
            # This returns basic info about the revision state
            latest_rev = revision_names[0]
            try:
                replicas = await asyncio.to_thread(
                    client.container_apps_revision_replicas.list_replicas,
                    resource_group_name=self.resource_group,
                    container_app_name=service_name,
                    revision_name=latest_rev,
                )
                replica_info = []
                for replica in replicas:
                    replica_info.append(
                        f"Replica: {replica.name}, Created: {replica.created_time}, "
                        f"Running: {replica.running_state}"
                    )
                if replica_info:
                    return "\n".join(replica_info)
            except Exception as e:
                logger.debug(f"Could not list replicas: {e}")

            return (
                f"Container App {service_name} has {len(revision_names)} revision(s). "
                f"Latest: {latest_rev}. "
                f"For detailed logs, configure Azure Monitor Log Analytics workspace."
            )

        except Exception as e:
            return failed_log_fetch(e, logger, sdk="azure-mgmt-appcontainers")

    async def list_deployments(self) -> List[Dict[str, Any]]:
        """List all Kestrel Container App deployments in the resource group."""
        try:
            client = self._get_client()

            apps = await asyncio.to_thread(
                client.container_apps.list_by_resource_group,
                resource_group_name=self.resource_group,
            )

            deployments = []
            for app in apps:
                # Only include apps matching kestrel-* pattern
                if not app.name.startswith("kestrel-"):
                    continue

                provisioning_state = (app.provisioning_state or "").lower()
                if provisioning_state == "succeeded":
                    status = "active"
                elif provisioning_state in ("inprogress", "updating"):
                    status = "deploying"
                else:
                    status = provisioning_state

                service_url = None
                if app.configuration and app.configuration.ingress:
                    fqdn = app.configuration.ingress.fqdn
                    if fqdn:
                        service_url = f"https://{fqdn}"

                deployments.append({
                    "name": app.name,
                    "status": status,
                    "url": service_url,
                    "created": (
                        app.system_data.created_at.isoformat()
                        if app.system_data and app.system_data.created_at
                        else None
                    ),
                })

            return deployments

        except Exception as e:
            return failed_listing(ContractOperation.LIST_DEPLOYMENTS, e, logger)

    # ------------------------------------------------------------------
    # Revision operations (#4412 L3, rv-4412-1 item 4)
    #
    # Each runs on an app that exists in multiple-revision mode with ingress
    # (checked, never switched or created). A write is the app as read,
    # changed only in what the operation owns; its outcome is read back by
    # exact id, never assumed from the write's return (X3).
    # ------------------------------------------------------------------

    def _azure_errors(self) -> Tuple[Tuple[type, ...], type]:
        """``(failures, ResourceNotFoundError)``, once the SDK is known present.

        ``failures`` is every error a call to Azure raises: ``AzureError``
        and ``DeserializationError``, which azure-core derives from
        ``ValueError``, not ``AzureError``. An answer Azure sent that the
        SDK cannot read is a failed call, and after a job start it means
        the job may have been submitted.
        """
        # The client first: it refuses by name when the SDK is missing, and
        # azure-core (the exceptions below) ships with it.
        self._get_client()
        from azure.core.exceptions import AzureError, DeserializationError, ResourceNotFoundError

        return (AzureError, DeserializationError), ResourceNotFoundError

    def _release_app(self, service: str) -> Any:
        """Read the app a release operation acts on; refuse by name if unfit."""
        azure_error, not_found = self._azure_errors()
        try:
            app = self._get_client().container_apps.get(
                resource_group_name=self.resource_group, container_app_name=service
            )
        except not_found as e:
            raise DeployManagerError(
                f"container app {service} does not exist in resource group "
                f"{self.resource_group}; provision it in multiple-revision mode with "
                "ingress before releasing (it is never created here)"
            ) from e
        except azure_error as e:
            raise DeployManagerError(f"could not read container app {service}: {e}") from e
        mode = _revision_mode(app)
        if mode.casefold() != _MULTIPLE_REVISION_MODE:
            raise DeployManagerError(
                f"container app {service} is in {mode or 'an unreported'} revision mode; "
                "release operations need multiple-revision mode, and the mode is never "
                "switched here (az containerapp revision set-mode --mode multiple)"
            )
        if app.configuration.ingress is None:
            raise DeployManagerError(
                f"container app {service} has no ingress; a release gates each revision "
                "on its own URL before it routes traffic to it"
            )
        return app

    def _settled_app(self, service: str) -> Any:
        """The release app, refused while an earlier operation on it is running.

        A write sent then would be refused (409) or queued behind one whose
        outcome is unknown, and either read-back would describe the other
        write.
        """
        app = self._release_app(service)
        state = app.provisioning_state or ""
        if state.casefold() not in _APP_SETTLED:
            raise DeployManagerError(
                f"container app {service} reads provisioningState={state or 'unreported'}: "
                "an earlier operation has not finished and may yet apply, so nothing is "
                "written until it has"
            )
        return app

    def _require_traffic(self, service: str, wanted: Mapping[str, int],
                         write_error: Optional[BaseException], after: str) -> None:
        """Done means applied: the app reads Succeeded, and the split is ``wanted``.

        The app's configured split shows a requested update before it has
        applied, so the split is confirmed twice: as configured (explicit
        revision weights only) and as each revision's effective weight.
        """
        note = f": {write_error}" if write_error else ""
        app = self._release_app(service)
        state = app.provisioning_state or ""
        if state.casefold() != _APP_SUCCEEDED:
            raise DeployManagerError(
                f"container app {service} reads provisioningState={state or 'unreported'} "
                f"after {after}, so its traffic is not confirmed{note}"
            ) from write_error
        configured = self._configured_split(app)
        effective = {r.id.name: r.traffic for r in self._revisions(service) if r.traffic}
        if configured != dict(wanted) or effective != dict(wanted):
            raise DeployManagerError(
                f"traffic of container app {service} reads {effective or 'nothing'} "
                f"(configured {configured or 'nothing'}) after {after}, not "
                f"{dict(wanted)}{note}"
            ) from write_error

    def _read_revisions(self, service: str) -> List[Any]:
        """Every revision of ``service``; a failed or partial listing raises (X4)."""
        azure_error, _ = self._azure_errors()
        try:
            # Paging happens while iterating, so the listing is consumed here.
            return list(
                self._get_client().container_apps_revisions.list_revisions(
                    resource_group_name=self.resource_group, container_app_name=service
                )
            )
        except azure_error as e:
            raise DeployManagerError(f"could not list the revisions of {service}: {e}") from e

    def _read_revision(self, revision: RevisionId) -> Optional[Any]:
        """One revision by exact id; ``None`` only when Azure confirms it is absent."""
        azure_error, not_found = self._azure_errors()
        try:
            return self._get_client().container_apps_revisions.get_revision(
                resource_group_name=self.resource_group,
                container_app_name=revision.service,
                revision_name=revision.name,
            )
        except not_found:
            return None
        except azure_error as e:
            raise DeployManagerError(f"could not read revision {revision}: {e}") from e

    def _require_revision(self, revision: RevisionId) -> Any:
        found = self._read_revision(revision)
        if found is None:
            raise DeployManagerError(f"revision {revision} does not exist")
        return found

    def _as_revision(self, service: str, found: Any) -> Revision:
        revision = RevisionId(service, found.name)
        replicas = found.replicas
        return Revision(
            id=revision,
            image=_pinned_image(found.template),
            traffic=found.traffic_weight or 0,
            # Only an explicit False reads as inactive; a count is only a count.
            active=found.active is not False,
            replicas=replicas if type(replicas) is int else None,
            ready=_is_ready(found),
            holding=_is_holding(revision),
        )

    def _revisions(self, service: str) -> Tuple[Revision, ...]:
        return tuple(self._as_revision(service, found) for found in self._read_revisions(service))

    @staticmethod
    def _serving_weights(service: str, revisions: Sequence[Revision]) -> Dict[str, int]:
        """The traffic split now, by exact revision name; it must total 100."""
        weights = {r.id.name: r.traffic for r in revisions if r.traffic}
        total = sum(weights.values())
        if total != 100:
            raise DeployManagerError(
                f"the traffic of container app {service} totals {total}%, not 100%; "
                "with no revision holding its traffic explicitly, Container Apps would "
                "route it to the next revision created, so nothing is created or moved"
            )
        return weights

    @staticmethod
    def _configured_split(app: Any) -> Dict[str, int]:
        """The app's configured traffic, by exact revision name.

        An entry that follows ``latestRevision`` or names no revision is
        refused: a release writes, and reads back, explicit weights only.
        """
        split: Dict[str, int] = {}
        for entry in app.configuration.ingress.traffic or []:
            if entry.latest_revision or not entry.revision_name:
                raise DeployManagerError(
                    f"container app {app.name} routes traffic by "
                    f"{'latestRevision' if entry.latest_revision else 'label only'}; a release "
                    "reads and writes explicit revision weights only"
                )
            split[entry.revision_name] = split.get(entry.revision_name, 0) + (entry.weight or 0)
        return {name: weight for name, weight in split.items() if weight}

    def _wait(self, poller: Any) -> None:
        """Wait on a control-plane write; its outcome is read back afterwards.

        ``LROPoller.result(timeout)`` returns, without raising, when the
        timeout passes first; a write still running then raises
        :class:`_WriteStillRunning`, so the read-back that follows names it
        as a write that may yet apply.
        """
        poller.result(timeout=CONTROL_PLANE_WAIT_SECONDS)
        if not poller.done():
            raise _WriteStillRunning(
                f"the write was still running after {CONTROL_PLANE_WAIT_SECONDS} s "
                "and may yet apply"
            )

    def _require_app_bindings(self, app: Any, profile: DeploymentProfile, identity: str,
                              image: ImageDigestRef) -> None:
        """The app runs as the identity, in the environment, pulling the image's registry."""
        service = profile.service_name
        environment = require_managed_environment(profile)
        if not (
            _same_resource(app.managed_environment_id, environment)
            or _same_resource(app.environment_id, environment)
        ):
            raise DeployManagerError(
                f"container app {service} is not in managed_environment {environment}"
            )
        identities = getattr(app.identity, "user_assigned_identities", None) or {}
        if not any(_same_resource(key, identity) for key in identities):
            raise DeployManagerError(
                f"container app {service} is not assigned managed identity {identity}; "
                "assign it to the app (it is never assigned here)"
            )
        registries = app.configuration.registries or []
        if not any(
            (entry.server or "").casefold() == image.registry.casefold()
            and _same_resource(entry.identity, identity)
            for entry in registries
        ):
            raise DeployManagerError(
                f"container app {service} does not pull from {image.registry} as "
                f"{identity}; configure that registry on the app (it is never set here)"
            )

    def _merged_app_secrets(self, app: Any, service: str, identity: str,
                            wanted: Mapping[str, str]) -> List[Any]:
        """The app's secrets plus ``wanted`` (name -> Key Vault URL), none changed.

        A release adds the versioned secrets its revision reads and never
        rewrites one an earlier revision reads. A secret holding a value is
        refused: the read model carries no value to send back.
        """
        from azure.mgmt.appcontainers.models import Secret

        existing = list(app.configuration.secrets or [])
        by_name = {}
        for secret in existing:
            if not secret.key_vault_url:
                raise DeployManagerError(
                    f"container app {service} secret {secret.name} holds a value; release "
                    "operations manage Key Vault references only (rv-4412-1 item 2)"
                )
            by_name[secret.name] = secret
        merged = list(existing)
        for name, url in wanted.items():
            present = by_name.get(name)
            if present is None:
                merged.append(Secret(name=name, key_vault_url=url, identity=identity))
            elif present.key_vault_url != url or not _same_resource(present.identity, identity):
                raise DeployManagerError(
                    f"container app {service} secret {name} already references "
                    f"{present.key_vault_url}, not {url}"
                )
        return merged

    def _write_revision(
        self,
        app: Any,
        revision: RevisionId,
        image: ImageDigestRef,
        container: Any,
        scale: Any,
        weights: Mapping[str, int],
        secrets: Optional[List[Any]],
        *,
        volumes: Sequence[Any] = (),
    ) -> RevisionId:
        """Create ``revision`` at 0% traffic, keeping ``weights`` exactly.

        The traffic split is written as explicit revision names, so the new
        revision is not in it. Created means read back by its exact id,
        running ``image``, with no traffic; a write that failed or ran past
        its wait is read back the same way and never re-issued.

        ``volumes`` is the new revision's whole volume list, and it is sent
        even when empty: the update is a merge patch, so a template that
        left volumes out would keep the previous revision's. The holding
        revision passes none and so mounts nothing.
        """
        from azure.mgmt.appcontainers.models import (
            Configuration,
            ContainerApp,
            Template,
            TrafficWeight,
        )

        azure_error, _ = self._azure_errors()
        ingress = app.configuration.ingress
        ingress.traffic = [
            TrafficWeight(revision_name=name, weight=weight) for name, weight in weights.items()
        ]
        configuration = Configuration(
            active_revisions_mode=app.configuration.active_revisions_mode,
            ingress=ingress,
            secrets=secrets,
        )
        template = Template(
            revision_suffix=revision.name[len(revision.service) + 2:],
            containers=[container],
            init_containers=[],
            scale=scale,
            volumes=list(volumes),
        )
        write_error: Optional[BaseException] = None
        try:
            self._wait(
                self._get_client().container_apps.begin_update(
                    resource_group_name=self.resource_group,
                    container_app_name=revision.service,
                    container_app_envelope=ContainerApp(
                        location=app.location, configuration=configuration, template=template
                    ),
                )
            )
        except (*azure_error, _WriteStillRunning) as e:
            write_error = e
        found = self._read_revision(revision)
        if found is None:
            raise DeployManagerError(
                f"revision {revision} was not created"
                + (f": {write_error}" if write_error else "")
            ) from write_error
        if _pinned_image(found.template) != image:
            raise DeployManagerError(
                f"revision {revision} exists but does not run {image}; it was not "
                "created by this release"
            )
        if found.traffic_weight:
            raise DeployManagerError(
                f"revision {revision} was created with {found.traffic_weight}% of the "
                "traffic; a new revision must start at 0%"
            )
        self._require_traffic(
            revision.service, weights, write_error,
            f"creating {revision.name}; a new revision must start at 0%",
        )
        return revision

    def _route_all_traffic(self, revision: RevisionId) -> None:
        """Send 100% of the app's traffic to ``revision`` by explicit weight.

        Every other revision leaves the split. The write carries only the
        revision mode and ingress, so secrets and registries are untouched.
        It is sent only to a settled app, and done means the app reads
        Succeeded with 100% on ``revision`` and nothing anywhere else, both
        as configured and as each revision's effective weight.
        """
        from azure.mgmt.appcontainers.models import Configuration, ContainerApp, TrafficWeight

        azure_error, _ = self._azure_errors()
        app = self._settled_app(revision.service)
        ingress = app.configuration.ingress
        ingress.traffic = [TrafficWeight(revision_name=revision.name, weight=100)]
        write_error: Optional[BaseException] = None
        try:
            self._wait(
                self._get_client().container_apps.begin_update(
                    resource_group_name=self.resource_group,
                    container_app_name=revision.service,
                    container_app_envelope=ContainerApp(
                        location=app.location,
                        configuration=Configuration(
                            active_revisions_mode=app.configuration.active_revisions_mode,
                            ingress=ingress,
                        ),
                    ),
                )
            )
        except (*azure_error, _WriteStillRunning) as e:
            write_error = e
        self._require_traffic(
            revision.service, {revision.name: 100}, write_error,
            f"routing it all to {revision.name}",
        )

    def _set_active(self, revision: RevisionId, active: bool) -> Any:
        """Activate or deactivate ``revision``; done means it reads back so."""
        azure_error, _ = self._azure_errors()
        revisions = self._get_client().container_apps_revisions
        change = revisions.activate_revision if active else revisions.deactivate_revision
        write_error: Optional[BaseException] = None
        try:
            change(
                resource_group_name=self.resource_group,
                container_app_name=revision.service,
                revision_name=revision.name,
            )
        except azure_error as e:
            write_error = e
        found = self._require_revision(revision)
        if found.active is not active:
            verb = "activate" if active else "deactivate"
            raise DeployManagerError(
                f"could not {verb} revision {revision}: it reads active={found.active}"
                + (f" ({write_error})" if write_error else "")
            ) from write_error
        return found

    @staticmethod
    def _require_wait(timeout: object, interval: object) -> None:
        """Refuse a wait that cannot end, before the operation changes anything."""
        if type(timeout) is not timedelta or timeout <= timedelta(0):
            raise TypeError("the timeout must be a positive timedelta")
        if type(interval) is not timedelta or interval < timedelta(0):
            raise TypeError("the poll interval must be a non-negative timedelta")

    async def _poll(
        self,
        read: Callable[[], _T],
        done: Callable[[_T], bool],
        *,
        timeout: timedelta,
        interval: timedelta,
        unconfirmed: Callable[[_T], str],
    ) -> _T:
        """Read until ``done`` or the deadline; at the deadline, refuse by name."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout.total_seconds()
        while True:
            state = await asyncio.to_thread(read)
            if done(state):
                return state
            if loop.time() >= deadline:
                raise DeployManagerError(unconfirmed(state))
            await asyncio.sleep(interval.total_seconds())

    async def list_revisions(self, profile: DeploymentProfile) -> Tuple[Revision, ...]:
        """Every revision of the profile's app, as Azure reports it now.

        A listing that fails, part-way included, raises (X4): an empty
        result means Azure confirmed the app has no revisions. An app that
        does not exist, or is not in multiple-revision mode with ingress, is
        refused by name rather than read as empty.
        """
        service = profile.service_name
        try:
            return await asyncio.to_thread(self._list_release_revisions, service)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.LIST_REVISIONS, e, logger) from e

    def _list_release_revisions(self, service: str) -> Tuple[Revision, ...]:
        self._release_app(service)
        return self._revisions(service)

    async def create_revision(
        self,
        image: ImageDigestRef,
        profile: DeploymentProfile,
        secret_refs: Mapping[str, VersionedSecretRef],
        *,
        revision_suffix: str,
        env_vars: Optional[Mapping[str, str]] = None,
        secret_file_refs: Optional[Mapping[str, VersionedSecretRef]] = None,
    ) -> RevisionId:
        """Create ``<app>--<revision_suffix>`` running ``image``, at 0% traffic.

        The app must exist in multiple-revision mode with ingress, run as
        the profile's identity, in its environment, pulling from its
        registry; and some revision must hold all of its traffic, which is
        kept exactly. A suffix that already names a revision is refused:
        one suffix, one release. The result is the revision's exact id,
        read back.

        **The caller pins every secret; nothing is resolved here.**
        ``secret_refs`` maps each env var to its pinned ref and must cover
        ``profile.secrets``. ``secret_file_refs`` maps each absolute file
        path to its pinned ref and must cover ``profile.secret_files``. As
        with ``secret_refs``, an entry the profile does not declare is sent
        too, so the caller passes exactly what it records. The release that
        calls this must resolve both through this backend's ``SecretStore``
        (``DeployManagerCore._resolve_secret_refs`` and
        ``_resolve_secret_file_refs``) and record both, so the versions it
        records are the versions the revision reads; no caller in core does
        yet (the release strategies are later #4412 layers). Each pinned version is
        read through an app secret named for it (``<env var>-<version>`` or
        ``<secret name>-<version>``) that references exactly that Key Vault
        version as the profile's identity. Each file's directory is one
        Secret volume holding the files declared in it, mounted read-only
        there; ``secret_file_adoptions`` is refused.

        The profile's declared ``probes`` are written on the container as
        HTTP GET probes, timings as declared; a kind it does not declare
        keeps the platform's default probe.
        """
        image = require_image_digest(image)
        refs = require_declared_secret_refs(profile, secret_refs, self.secret_store_kind)
        file_refs = require_declared_secret_refs(
            profile, secret_file_refs, self.secret_store_kind, field="secret_files"
        )
        _refuse_secret_file_adoptions(profile)
        layout = _secret_file_layout(file_refs)
        probes = require_aca_probes(profile)
        suffix = require_revision_suffix(revision_suffix)
        if suffix.startswith(HOLDING_SUFFIX_PREFIX):
            raise InexactIdentityError(
                f"revision suffix {suffix!r} is reserved: {HOLDING_SUFFIX_PREFIX}* names "
                "the holding revision quiesce routes traffic to"
            )
        revision = RevisionId(profile.service_name, _revision_name(profile.service_name, suffix))
        try:
            return await asyncio.to_thread(
                self._create_revision,
                profile, image, refs, file_refs, layout, probes, revision, dict(env_vars or {}),
            )
        except DeployManagerError as e:
            raise operation_error(ContractOperation.CREATE_REVISION, e, logger) from e

    def _create_revision(
        self,
        profile: DeploymentProfile,
        image: ImageDigestRef,
        refs: Mapping[str, VersionedSecretRef],
        file_refs: Mapping[str, VersionedSecretRef],
        layout: Mapping[str, Mapping[str, str]],
        probes: Sequence[HttpProbe],
        revision: RevisionId,
        env_vars: Mapping[str, str],
    ) -> RevisionId:
        from azure.mgmt.appcontainers.models import (
            Container,
            ContainerResources,
            EnvironmentVar,
            Scale,
        )

        identity = self.preflight(profile, image, {**refs, **file_refs})
        service = profile.service_name
        app = self._settled_app(service)
        self._require_app_bindings(app, profile, identity, image)
        revisions = self._revisions(service)
        if any(r.id == revision for r in revisions):
            raise DeployManagerError(
                f"revision {revision} already exists; a revision suffix names one release "
                "and is never reused"
            )
        weights = self._serving_weights(service, revisions)

        plain = {**profile.env_vars, **env_vars}
        clash = sorted(set(plain) & set(refs))
        if clash:
            raise DeployManagerError(
                f"{', '.join(clash)} is set both as a value and as a secret; set it once"
            )
        env = [EnvironmentVar(name=key, value=value) for key, value in plain.items()]
        wanted: Dict[str, str] = {}
        file_secrets: Dict[str, str] = {}
        if refs or file_refs:
            vault_url = require_key_vault_url(profile)
            for key, ref in refs.items():
                env.append(
                    EnvironmentVar(
                        name=key, secret_ref=_want_app_secret(wanted, key, ref, vault_url)
                    )
                )
            for path, ref in file_refs.items():
                file_secrets[path] = _want_app_secret(wanted, ref.name, ref, vault_url)
        secrets = self._merged_app_secrets(app, service, identity, wanted) if wanted else None
        volumes, mounts = _secret_file_volumes(layout, file_secrets)
        container = Container(
            name=service,
            image=str(image),
            env=env,
            resources=ContainerResources(cpu=float(profile.cpu), memory=profile.memory),
            probes=_container_probes(probes) or None,
            volume_mounts=mounts or None,
        )
        scale = Scale(min_replicas=profile.min_instances, max_replicas=profile.max_instances)
        return self._write_revision(
            app, revision, image, container, scale, weights, secrets, volumes=volumes
        )

    async def revision_url(self, revision: RevisionId) -> str:
        """``https://`` and the revision's own FQDN, for the 0%-traffic health gate.

        The revision must exist and be active: an inactive revision has an
        FQDN that nothing answers.
        """
        if type(revision) is not RevisionId:
            raise TypeError(f"revision must be a RevisionId, not {type(revision).__name__}")
        try:
            return await asyncio.to_thread(self._revision_url, revision)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.REVISION_URL, e, logger) from e

    def _revision_url(self, revision: RevisionId) -> str:
        self._release_app(revision.service)
        found = self._require_revision(revision)
        if found.active is not True:
            raise DeployManagerError(f"revision {revision} is not active; it has no URL to gate")
        if not found.fqdn:
            raise DeployManagerError(f"Azure reported no FQDN for revision {revision}")
        return f"https://{found.fqdn}"

    async def promote(self, revision: RevisionId) -> None:
        """Route 100% of the app's traffic to ``revision`` by explicit weight.

        The revision must be ready (active, provisioned, running, not
        unhealthy) and not the holding revision. Done means the traffic
        reads back 100% on it and 0% everywhere else.
        """
        if type(revision) is not RevisionId:
            raise TypeError(f"revision must be a RevisionId, not {type(revision).__name__}")
        try:
            await asyncio.to_thread(self._promote, revision)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.PROMOTE, e, logger) from e

    def _promote(self, revision: RevisionId) -> None:
        if _is_holding(revision):
            raise DeployManagerError(
                f"revision {revision} is the holding revision; it is never promoted"
            )
        self._release_app(revision.service)
        found = self._require_revision(revision)
        if not _is_ready(found):
            raise DeployManagerError(
                f"revision {revision} is not ready (active={found.active}, "
                f"provisioning={found.provisioning_state}, running={found.running_state}, "
                f"health={found.health_state}); it is not given traffic"
            )
        self._route_all_traffic(revision)

    async def deactivate(self, revision: RevisionId) -> None:
        """Deactivate ``revision``, which stops its replicas.

        A revision that carries traffic is refused: route its traffic away
        first. Done means it reads back inactive.
        """
        if type(revision) is not RevisionId:
            raise TypeError(f"revision must be a RevisionId, not {type(revision).__name__}")
        try:
            await asyncio.to_thread(self._deactivate, revision)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.DEACTIVATE, e, logger) from e

    def _deactivate(self, revision: RevisionId) -> None:
        self._settled_app(revision.service)
        found = self._require_revision(revision)
        if found.traffic_weight:
            raise DeployManagerError(
                f"revision {revision} carries {found.traffic_weight}% of the traffic; route "
                "it elsewhere before deactivating it"
            )
        if found.active is False:
            return
        self._set_active(revision, False)

    async def rollback(
        self,
        revision: RevisionId,
        image: ImageDigestRef,
        *,
        activation_timeout: timedelta,
        poll_interval: timedelta,
    ) -> None:
        """Restore all traffic to ``revision``, a release recorded running ``image``.

        The revision must still run exactly ``image``; one that does not, or
        runs no digest-pinned image, is refused. An inactive revision is
        activated, and traffic moves once it reads back active and
        provisioned (within ``activation_timeout``; its replicas may scale
        from zero on the first request). This is how a quiesce is reversed.
        """
        if type(revision) is not RevisionId:
            raise TypeError(f"revision must be a RevisionId, not {type(revision).__name__}")
        image = require_image_digest(image)
        self._require_wait(activation_timeout, poll_interval)
        try:
            await asyncio.to_thread(self._prepare_rollback, revision, image)
            await self._poll(
                lambda: self._require_revision(revision),
                _is_activated,
                timeout=activation_timeout,
                interval=poll_interval,
                unconfirmed=lambda found: (
                    f"revision {revision} did not read back active and provisioned within "
                    f"{activation_timeout} (provisioning={found.provisioning_state})"
                ),
            )
            await asyncio.to_thread(self._route_all_traffic, revision)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.ROLLBACK, e, logger) from e

    def _prepare_rollback(self, revision: RevisionId, image: ImageDigestRef) -> None:
        if _is_holding(revision):
            raise DeployManagerError(
                f"revision {revision} is the holding revision; it is never rolled back to"
            )
        self._settled_app(revision.service)
        found = self._require_revision(revision)
        running = _pinned_image(found.template)
        if running != image:
            raise DeployManagerError(
                f"revision {revision} runs {running or 'no digest-pinned image'}, not the "
                f"recorded {image}; it is not rolled back to"
            )
        if found.active is not True:
            self._set_active(revision, True)

    async def quiesce(
        self,
        profile: DeploymentProfile,
        *,
        drain_timeout: timedelta,
        poll_interval: timedelta,
    ) -> QuiesceRecord:
        """Stop every application revision serving or holding replicas.

        Container Apps routes 100% of an app's traffic to its active
        revisions while ingress is on, and will not deactivate a revision
        that carries traffic. So quiesce first readies the holding revision
        (``hold-<digest>`` of the profile's ``maintenance_image``, created at
        0% if absent, reactivated if inactive) and waits until it reads
        ready; then routes all traffic to it and deactivates every other
        active revision. It returns only once drained reads back: every
        revision but the holding one inactive with zero replicas and no
        traffic, and the holding one ready with 100%. Both waits share
        ``drain_timeout``.

        A failure after the split was read raises :class:`QuiesceError`
        carrying that split. Running quiesce again resumes where it stopped;
        a ``rollback`` to a revision in the prior split reverses it.
        """
        self._require_wait(drain_timeout, poll_interval)
        service = profile.service_name
        loop = asyncio.get_running_loop()
        deadline = loop.time() + drain_timeout.total_seconds()

        def remaining() -> timedelta:
            return timedelta(seconds=max(deadline - loop.time(), 0.0))

        holding: Optional[RevisionId] = None
        prior: Optional[Tuple[Tuple[RevisionId, int], ...]] = None
        try:
            holding, prior = await asyncio.to_thread(self._quiesce_plan, profile)
            await asyncio.to_thread(self._prepare_holding, profile, holding)
            await self._poll(
                lambda: self._require_revision(holding),
                _is_ready,
                timeout=remaining(),
                interval=poll_interval,
                unconfirmed=lambda found: (
                    f"holding revision {holding} did not read back ready within "
                    f"{drain_timeout} (active={found.active}, provisioning="
                    f"{found.provisioning_state}, running={found.running_state}, "
                    f"health={found.health_state}); no traffic was moved"
                ),
            )
            quiesced = await asyncio.to_thread(self._hold_and_deactivate, service, holding)
            await self._poll(
                lambda: self._revisions(service),
                lambda revisions: not drain_shortfalls(holding, revisions),
                timeout=remaining(),
                interval=poll_interval,
                unconfirmed=lambda revisions: (
                    f"container app {service} did not read back drained within "
                    f"{drain_timeout}: {'; '.join(drain_shortfalls(holding, revisions))}"
                ),
            )
        except DeployManagerError as e:
            failure = operation_error(ContractOperation.QUIESCE, e, logger)
            if holding is None or prior is None:
                raise failure from e
            raise QuiesceError(str(failure), holding=holding, prior_traffic=prior) from e
        return QuiesceRecord(holding=holding, quiesced=quiesced, prior_traffic=prior)

    def _quiesce_plan(
        self, profile: DeploymentProfile
    ) -> Tuple[RevisionId, Tuple[Tuple[RevisionId, int], ...]]:
        """Read only: the holding revision's id and the application split to restore."""
        service = profile.service_name
        maintenance = require_maintenance_image(profile)
        identity = self.preflight(profile, maintenance, {})
        app = self._settled_app(service)
        self._require_app_bindings(app, profile, identity, maintenance)
        revisions = self._revisions(service)
        holding = RevisionId(service, _revision_name(service, _holding_suffix(maintenance)))
        prior = tuple((r.id, r.traffic) for r in revisions if r.traffic and not r.holding)
        return holding, prior

    def _prepare_holding(self, profile: DeploymentProfile, holding: RevisionId) -> None:
        """Create the holding revision at 0% if absent; reactivate it if inactive."""
        from azure.mgmt.appcontainers.models import Container, ContainerResources, Scale

        service = profile.service_name
        maintenance = require_maintenance_image(profile)
        app = self._settled_app(service)
        revisions = self._revisions(service)
        listed = {r.id: r for r in revisions}
        if holding not in listed:
            container = Container(
                name=service,
                image=str(maintenance),
                resources=ContainerResources(cpu=float(profile.cpu), memory=profile.memory),
            )
            scale = Scale(min_replicas=_HOLDING_MIN_REPLICAS, max_replicas=_HOLDING_MAX_REPLICAS)
            self._write_revision(
                app, holding, maintenance, container, scale,
                self._serving_weights(service, revisions), None,
            )
        elif listed[holding].image != maintenance:
            raise DeployManagerError(
                f"revision {holding} runs {listed[holding].image}, not maintenance_image "
                f"{maintenance}; it is not used as the holding revision"
            )
        elif not listed[holding].active:
            self._set_active(holding, True)

    def _hold_and_deactivate(self, service: str, holding: RevisionId) -> Tuple[RevisionId, ...]:
        """All traffic to the ready holding revision, then every other revision off."""
        self._route_all_traffic(holding)
        quiesced = []
        for revision in self._revisions(service):
            if revision.id != holding and revision.active:
                self._set_active(revision.id, False)
                quiesced.append(revision.id)
        return tuple(quiesced)

    # ------------------------------------------------------------------
    # Jobs (#4412 L3, rv-4412-1 item 3, au-4412-1 C4)
    #
    # The Container Apps job exists already (X5): it is read and checked,
    # never created or changed. Its secrets live on the job resource, so a
    # run checks that the job already references each pinned Key Vault
    # version rather than rewriting the job's configuration.
    # ------------------------------------------------------------------

    async def run_job(
        self,
        image: ImageDigestRef,
        job: str,
        command: Sequence[str],
        env: Mapping[str, str],
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
        *,
        profile: DeploymentProfile,
        release_id: str,
        intents: SubmitIntentRecorder,
    ) -> JobExecutionId:
        """Run ``job`` once, as ``image`` and ``command``, and return its execution id.

        Before anything is sent, the job is read and checked: it exists in
        the profile's environment, is manually triggered with one task
        (parallelism 1, completion count 1) and 0 retries, runs as the
        profile's job identity pulling from the image's registry, has one
        container and no init container, stops a replica at a
        ``replicaTimeout`` no longer than ``timeout`` (the server-side
        bound; the caller's wait is the other), and references every pinned
        secret as its exact Key Vault version. Any refusal raises
        :class:`JobSubmitError` at ``NOT_SUBMITTED``.

        Then the intent (``release_id`` + ``job``) is recorded through
        ``intents``; if that raises, nothing is submitted. Then the job is
        started once, with the execution labelled ``KESTREL_RELEASE_ID=
        <release_id>``. A start whose outcome is unknown is never retried:
        it raises :class:`JobSubmitError` at ``AT_OR_AFTER_SUBMIT``, and
        :meth:`find_job_executions` finds the execution if it exists.
        """
        try:
            intent = SubmitIntent(release_id, job)
            execution = await asyncio.to_thread(
                self._plan_job_execution,
                profile, image, job, command, env, secret_refs, timeout, release_id,
            )
        except (DeployManagerError, TypeError) as e:
            raise JobSubmitError(
                JobSubmissionPhase.NOT_SUBMITTED,
                f"run_job refused before submitting job {job!r}; nothing was submitted: {e}",
            ) from e
        await intents.record_submit_intent(intent)
        return await asyncio.to_thread(self._submit_job_execution, intent, execution)

    def _read_release_job(self, job: str, environment: str) -> Any:
        """The release job, read by name; it must exist, in ``environment`` (X5)."""
        azure_error, not_found = self._azure_errors()
        try:
            found = self._get_client().jobs.get(
                resource_group_name=self.resource_group, job_name=job
            )
        except not_found as e:
            raise DeployManagerError(
                f"Container Apps job {job} does not exist in resource group "
                f"{self.resource_group}; provision it before releasing (it is never "
                "created here)"
            ) from e
        except azure_error as e:
            raise DeployManagerError(f"could not read Container Apps job {job}: {e}") from e
        if not _same_resource(found.environment_id, environment):
            raise DeployManagerError(
                f"Container Apps job {job} is not in managed_environment {environment}"
            )
        return found

    async def job_log_locator(self, job: str, *, profile: DeploymentProfile) -> JobLogLocator:
        """Where ``job``'s execution logs are: its environment's log destination (#4549).

        Reads only: the job, then its environment's ``appLogsConfiguration``.
        A Log Analytics destination gives its workspace (``customerId``) and
        a query for one execution; the shared key is never read into the
        locator. A destination that stores nothing, or one the environment
        does not name a workspace for (``azure-monitor`` routes logs by
        diagnostic settings), is declared as such, not guessed (rv-4549-1).

        Raises:
            DeployManagerError: the job or its environment could not be read.
        """
        try:
            return await asyncio.to_thread(self._job_log_locator, job, profile)
        except (DeployManagerError, TypeError) as e:
            raise operation_error(ContractOperation.JOB_LOG_LOCATOR, e, logger) from e

    def _job_log_locator(self, job: str, profile: DeploymentProfile) -> JobLogLocator:
        environment = require_managed_environment(profile)
        self._read_release_job(job, environment)
        logs = getattr(self._read_environment(environment), "app_logs_configuration", None)
        destination = getattr(logs, "destination", None)
        where = f"Container Apps environment {environment}"
        if destination is None:
            return JobLogLocator(
                job, LogSystem.UNKNOWN,
                f"{where} reports no appLogsConfiguration.destination, so where its logs go "
                "is unknown",
            )
        kind = destination.casefold()
        if kind == _LOGS_NOT_STORED:
            return JobLogLocator(
                job, LogSystem.NOT_STORED,
                f"{where} stores no logs (appLogsConfiguration.destination=none); only "
                "`az containerapp job logs show` streams them while an execution runs",
            )
        if kind == _LOGS_TO_LOG_ANALYTICS:
            analytics = getattr(logs, "log_analytics_configuration", None)
            workspace = getattr(analytics, "customer_id", None)
            if type(workspace) is not str or not workspace.strip():
                return JobLogLocator(
                    job, LogSystem.UNKNOWN,
                    f"{where} sends its logs to Log Analytics but names no workspace "
                    "(logAnalyticsConfiguration.customerId)",
                )
            return JobLogLocator(
                job, LogSystem.AZURE_LOG_ANALYTICS,
                f"Log Analytics workspace {workspace} of {where}: run the query there "
                "(az monitor log-analytics query --workspace <workspace> "
                "--analytics-query <query>)",
                workspace=workspace,
                query=_LOG_ANALYTICS_EXECUTION_QUERY.replace("{job}", job),
            )
        return JobLogLocator(
            job, LogSystem.UNKNOWN,
            f"locator unknown: {where} sends its logs to {destination}"
            + (" by diagnostic settings, which the environment does not name"
               if kind == _LOGS_TO_AZURE_MONITOR else ""),
        )

    async def check_job(
        self,
        image: ImageDigestRef,
        job: str,
        command: Sequence[str],
        env: Mapping[str, str],
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
        *,
        profile: DeploymentProfile,
        release_id: str,
    ) -> None:
        """Make every check :meth:`run_job` makes before its intent, and nothing else.

        The same read of the job and the same refusals, with no intent
        recorded and nothing submitted (#4412 L5). A release calls this
        before it quiesces the app, so a job that would refuse at submit
        time refuses while the app still serves. ``run_job`` checks again:
        the job can change in between.

        Raises:
            DeployManagerError: the job, the image, the secrets or the
                timeout would be refused by ``run_job``.
        """
        try:
            SubmitIntent(release_id, job)
            await asyncio.to_thread(
                self._plan_job_execution,
                profile, image, job, command, env, secret_refs, timeout, release_id,
            )
        except (DeployManagerError, TypeError) as e:
            raise operation_error(ContractOperation.CHECK_JOB, e, logger) from e

    def _plan_job_execution(
        self,
        profile: DeploymentProfile,
        image: ImageDigestRef,
        job: str,
        command: Sequence[str],
        env: Mapping[str, str],
        secret_refs: Mapping[str, VersionedSecretRef],
        timeout: timedelta,
        release_id: str,
    ) -> Any:
        """Read and check the job; return the execution template to start. Reads only."""
        from azure.mgmt.appcontainers.models import (
            EnvironmentVar,
            JobExecutionContainer,
            JobExecutionTemplate,
        )

        image = require_image_digest(image)
        refs = require_secret_refs(secret_refs, self.secret_store_kind)
        if isinstance(command, str) or not command or any(type(part) is not str for part in command):
            raise TypeError("command must be a non-empty sequence of str")
        if not isinstance(env, Mapping) or any(
            type(key) is not str or type(value) is not str for key, value in env.items()
        ):
            raise TypeError("env must map str to str")
        if type(timeout) is not timedelta or timeout <= timedelta(0):
            raise TypeError("timeout must be a positive timedelta")
        if RELEASE_ID_ENV in env or RELEASE_ID_ENV in refs:
            raise DeployManagerError(f"{RELEASE_ID_ENV} is set by run_job, not by the caller")
        clash = sorted(set(env) & set(refs))
        if clash:
            raise DeployManagerError(
                f"{', '.join(clash)} is set both as a value and as a secret; set it once"
            )

        identity = _job_identity(profile, self.preflight(profile, image, refs))
        environment = require_managed_environment(profile)
        found = self._read_release_job(job, environment)
        where = f"Container Apps job {job}"
        configuration = found.configuration
        if configuration is None or found.template is None:
            raise DeployManagerError(
                f"{where} reports no {'configuration' if configuration is None else 'template'}; "
                "it cannot be checked, so it is not started"
            )
        if (configuration.trigger_type or "").casefold() != "manual":
            raise DeployManagerError(
                f"{where} is triggered by {configuration.trigger_type}, not manually"
            )
        manual = configuration.manual_trigger_config
        parallelism = getattr(manual, "parallelism", None)
        completions = getattr(manual, "replica_completion_count", None)
        if parallelism != 1 or completions != 1:
            raise DeployManagerError(
                f"{where} runs parallelism={parallelism} with replica completion count "
                f"{completions}; a release job runs exactly one task (both must be 1)"
            )
        if configuration.replica_retry_limit != 0:
            raise DeployManagerError(
                f"{where} retries a failed replica {configuration.replica_retry_limit} "
                "time(s); a release job runs once (replicaRetryLimit must be 0)"
            )
        limit = configuration.replica_timeout
        if type(limit) is not int or limit <= 0 or limit > timeout.total_seconds():
            raise DeployManagerError(
                f"{where} stops a replica after replicaTimeout={limit}s; it must be set and "
                f"no longer than the release's timeout of {int(timeout.total_seconds())}s"
            )
        identities = getattr(found.identity, "user_assigned_identities", None) or {}
        if not isinstance(identities, Mapping) or not any(
            _same_resource(key, identity) for key in identities
        ):
            raise DeployManagerError(f"{where} is not assigned managed identity {identity}")
        if profile.job_managed_identity is not None:
            self._require_dedicated_job(job, found, identity)
        if not any(
            (entry.server or "").casefold() == image.registry.casefold()
            and _same_resource(entry.identity, identity)
            for entry in configuration.registries or []
        ):
            raise DeployManagerError(
                f"{where} does not pull from {image.registry} as {identity}"
            )
        containers = list(found.template.containers or [])
        if len(containers) != 1 or found.template.init_containers:
            raise DeployManagerError(
                f"{where} defines {len(containers)} container(s) and "
                f"{len(found.template.init_containers or [])} init container(s); a release "
                "job runs exactly one container and no init container"
            )

        secret_env = []
        vault_url = require_key_vault_url(profile) if refs else ""
        pinned = {key: _key_vault_secret_url(vault_url, ref) for key, ref in refs.items()}
        job_secrets = list(configuration.secrets or [])
        if profile.job_managed_identity is not None:
            keys = self._job_secret_keys(where, profile, refs)
            pinned = {key: pinned[key] for key in keys}
            self._require_job_pins(where, job_secrets, set(pinned.values()))
        for key, url in pinned.items():
            names = [
                secret.name
                for secret in job_secrets
                if secret.key_vault_url == url and _same_resource(secret.identity, identity)
            ]
            if not names:
                raise DeployManagerError(
                    f"{where} has no secret referencing {url} as {identity}, which the "
                    f"release pins for {key}; reference that version on the job (its "
                    "secrets are never changed here)"
                )
            secret_env.append(EnvironmentVar(name=key, secret_ref=names[0]))

        container = containers[0]
        return JobExecutionTemplate(
            containers=[
                JobExecutionContainer(
                    name=container.name,
                    image=str(image),
                    command=list(command),
                    args=[],
                    env=[EnvironmentVar(name=key, value=value) for key, value in env.items()]
                    + secret_env
                    + [EnvironmentVar(name=RELEASE_ID_ENV, value=release_id)],
                    resources=container.resources,
                )
            ],
            init_containers=[],
        )

    def _require_dedicated_job(self, job: str, found: Any, identity: str) -> None:
        """Check the job's sole principal against its current ARM identity on both reads."""
        where = f"Container Apps job {job}"
        assigned = found.identity
        bindings = assigned.user_assigned_identities
        if (
            found.name != job
            or assigned.type != "UserAssigned"
            or assigned.principal_id is not None
            or len(bindings) != 1
        ):
            raise DeployManagerError(f"{where} must use only job_managed_identity")
        authority = self._require_identity_exists(identity)
        binding = next(iter(bindings.values()))
        principal = getattr(authority, "principal_id", None)
        registered = getattr(binding, "principal_id", None)
        if (
            not _same_resource(getattr(authority, "id", None), identity)
            or not isinstance(principal, str)
            or principal == "00000000-0000-0000-0000-000000000000"
            or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", principal, re.IGNORECASE)
            or not isinstance(registered, str)
            or registered.casefold() != principal.casefold()
        ):
            raise DeployManagerError(f"{where} does not match the current job_managed_identity principal")
        registries = found.configuration.registries or []
        if len(registries) != 1 or registries[0].username or registries[0].password_secret_ref:
            raise DeployManagerError(f"{where} must pull only with job_managed_identity")

    @staticmethod
    def _job_secret_keys(
        where: str, profile: DeploymentProfile, refs: Mapping[str, VersionedSecretRef],
    ) -> list[str]:
        """Validate the full release, then select the job inputs by environment name."""
        if set(refs) != set(profile.secrets):
            raise DeployManagerError(f"{where} pins must cover exactly the [secrets] entries")
        for key, ref in refs.items():
            name, version = parse_secret_reference(profile.secrets[key])
            if name != ref.name or (version is not None and version != ref.version):
                raise DeployManagerError(f"{where} has a pin inconsistent with [secrets].{key}")
        keys = profile.job_secret_keys
        if (
            not isinstance(keys, list)
            or any(not isinstance(key, str) or not key or key not in refs for key in keys)
            or len(set(keys)) != len(keys)
        ):
            raise DeployManagerError(
                f"{where} job_secret_keys must list distinct [secrets] environment names"
            )
        return keys

    @staticmethod
    def _require_job_pins(where: str, secrets: list[Any], urls: set[str]) -> None:
        # Multiple environment names can reference the same Key Vault version.
        # The common lookup below checks every URL and identity.
        if (
            len(secrets) != len(urls)
            or len({item.name for item in secrets}) != len(secrets)
            or any(not item.name or item.value is not None for item in secrets)
        ):
            raise DeployManagerError(f"{where} must have exactly its pinned Key Vault secrets")

    def _submit_job_execution(self, intent: SubmitIntent, template: Any) -> JobExecutionId:
        """Start the job once; never again, whatever the outcome (X3, C4)."""
        azure_error, _ = self._azure_errors()
        unknown = (
            f"job {intent.job} was submitted for release {intent.release_id}, or may have "
            "been, and it is never submitted again; find its execution by release id"
        )
        try:
            started = (
                self._get_client()
                .jobs.begin_start(
                    resource_group_name=self.resource_group,
                    job_name=intent.job,
                    template=template,
                    # The start's own answer carries the execution id; waiting
                    # on the operation could last as long as the job.
                    polling=False,
                )
                .result()
            )
        except azure_error as e:
            raise JobSubmitError(
                JobSubmissionPhase.AT_OR_AFTER_SUBMIT, f"{unknown}: {e}", intent
            ) from e
        name = getattr(started, "name", None)
        if name:
            try:
                return JobExecutionId(intent.job, name)
            except InexactIdentityError as e:
                raise JobSubmitError(
                    JobSubmissionPhase.AT_OR_AFTER_SUBMIT,
                    f"{unknown}: Azure named the execution {name!r}",
                    intent,
                ) from e
        # Accepted without an execution name (HTTP 202): read it back by label.
        try:
            found = self._find_job_executions(intent.job, intent.release_id)
        except DeployManagerError as e:
            raise JobSubmitError(
                JobSubmissionPhase.AT_OR_AFTER_SUBMIT, f"{unknown}: {e}", intent
            ) from e
        if len(found) != 1:
            raise JobSubmitError(
                JobSubmissionPhase.AT_OR_AFTER_SUBMIT,
                f"{unknown}: the start answered no execution name and {len(found)} "
                f"execution(s) carry the release id",
                intent,
            )
        return found[0]

    async def job_outcome(self, execution: JobExecutionId) -> JobOutcome:
        """The outcome of ``execution``, read by its exact id.

        An execution Azure does not find (yet) is ``UNKNOWN``, as is any
        state other than Succeeded, Failed, Stopped (``CANCELLED``),
        Running and Processing (``RUNNING``). A failed read raises (X4).
        """
        if type(execution) is not JobExecutionId:
            raise TypeError(f"execution must be a JobExecutionId, not {type(execution).__name__}")
        try:
            return await asyncio.to_thread(self._job_outcome, execution)
        except DeployManagerError as e:
            raise operation_error(ContractOperation.JOB_OUTCOME, e, logger) from e

    def _read_execution(self, execution: JobExecutionId) -> Optional[Any]:
        azure_error, not_found = self._azure_errors()
        try:
            found = self._get_client().job_execution(
                resource_group_name=self.resource_group,
                job_name=execution.job,
                job_execution_name=execution.name,
            )
        except not_found:
            return None
        except azure_error as e:
            raise DeployManagerError(f"could not read job execution {execution}: {e}") from e
        if found.name != execution.name:
            raise DeployManagerError(
                f"Azure answered a read of job execution {execution} with {found.name!r}"
            )
        return found

    def _job_outcome(self, execution: JobExecutionId) -> JobOutcome:
        found = self._read_execution(execution)
        if found is None:
            logger.warning("Job execution %s is not found; its outcome is unknown", execution)
            return JobOutcome.UNKNOWN
        return _EXECUTION_OUTCOMES.get((found.status or "").casefold(), JobOutcome.UNKNOWN)

    async def find_job_executions(
        self, job: str, release_id: str
    ) -> Tuple[JobExecutionId, ...]:
        """The executions of ``job`` labelled with ``release_id``, for recovery.

        Every execution Azure lists is classified by its label; one listed
        without its template is read by exact id. A listing or read that
        fails, or an execution that cannot be classified, raises (X4): an
        empty result means no listed execution carries the release id. It
        never means the job was not submitted, because Azure keeps a bounded
        execution history.
        """
        intent = SubmitIntent(release_id, job)
        try:
            return await asyncio.to_thread(
                self._find_job_executions, intent.job, intent.release_id
            )
        except DeployManagerError as e:
            raise operation_error(ContractOperation.FIND_JOB_EXECUTIONS, e, logger) from e

    def _find_job_executions(self, job: str, release_id: str) -> Tuple[JobExecutionId, ...]:
        azure_error, _ = self._azure_errors()
        try:
            listed = list(
                self._get_client().jobs_executions.list(
                    resource_group_name=self.resource_group, job_name=job
                )
            )
        except azure_error as e:
            raise DeployManagerError(f"could not list the executions of job {job}: {e}") from e
        found = []
        for listed_execution in listed:
            execution = JobExecutionId(job, listed_execution.name)
            label = _release_label(listed_execution)
            if label is _UNLABELLED_UNKNOWN:
                read = self._read_execution(execution)
                label = _UNLABELLED_UNKNOWN if read is None else _release_label(read)
            if label is _UNLABELLED_UNKNOWN:
                raise DeployManagerError(
                    f"job execution {execution} reports no template, so whether it belongs "
                    f"to release {release_id} cannot be told"
                )
            if label == release_id:
                found.append(execution)
        return tuple(found)


#: What ``_release_label`` returns for an execution whose template it cannot read.
_UNLABELLED_UNKNOWN = object()


def _release_label(execution: Any) -> Any:
    """The release id an execution carries; ``None`` if none, the sentinel if unreadable."""
    containers = getattr(getattr(execution, "template", None), "containers", None)
    if not containers:
        return _UNLABELLED_UNKNOWN
    for container in containers:
        for variable in container.env or []:
            if variable.name == RELEASE_ID_ENV:
                return variable.value
    return None
