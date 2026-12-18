"""
Azure Container Apps Deployment Provider.

Implements deployment to Azure Container Apps using the azure-mgmt-appcontainers SDK.
Supports both single-agent and multi_agent (multi-agent) deployment modes.

Release contract (#4412 L2): images live in an Azure Container Registry and
are deployed by digest; secrets live in one Key Vault and reach the app as
Key Vault references read by a user-assigned managed identity, never as
values. The registry, vault and identity are provisioned out of band (X5):
this backend checks them and refuses by name, and never creates them.

One provisioning step remains: ``deploy`` still gets or creates the
Container Apps environment (``_get_or_create_environment``). Removing it,
so the environment is a declared, checked precondition too, is #4412 L3
(au-4412-1 C2).
"""

import asyncio
import logging
import os
import re
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlsplit

import httpx

from ..contract import (
    SERVICE_OPERATIONS,
    ContractOperation,
    ImageDigestRef,
    SecretStoreKind,
    VersionedSecretRef,
    require_image_digest,
)
from ..models import DeployManagerError, DeploymentProfile
from ..registry import (
    ImageRegistry,
    RegistryCredentials,
    RegistryError,
    Runner,
    new_registry_client,
)
from ..secrets import SecretStore, parse_secret_reference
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
    ``managed_identity`` and, when it names secrets, ``key_vault_url``.
    """

    # The service surface, the image registry, and secret resolution. Key
    # Vault values are set provider-natively, so this store does not sync;
    # jobs and revision operations arrive in L3. A strategy that needs any
    # undeclared operation refuses by name.
    contract_operations = SERVICE_OPERATIONS | frozenset(
        {ContractOperation.PUSH_IMAGE, ContractOperation.RESOLVE_SECRET}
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

    def _require_identity_exists(self, identity: str) -> None:
        """Refuse by name unless the user-assigned identity exists."""
        parts = _MANAGED_IDENTITY_ID.fullmatch(identity)
        # The client first: it refuses by name when the SDK is missing, and
        # azure-core (the exceptions below) ships with it.
        identities = self._get_identity_client(parts["subscription"]).user_assigned_identities
        from azure.core.exceptions import AzureError, ResourceNotFoundError

        try:
            identities.get(resource_group_name=parts["group"], resource_name=parts["name"])
        except ResourceNotFoundError as e:
            raise DeployManagerError(
                f"managed identity {identity} does not exist; provision it before "
                "deploying (it is never created here)"
            ) from e
        except AzureError as e:
            raise DeployManagerError(f"could not read managed identity {identity}: {e}") from e

    def preflight(
        self,
        profile: DeploymentProfile,
        image: ImageDigestRef,
        refs: Mapping[str, VersionedSecretRef],
    ) -> str:
        """Check what the deploy relies on, and return the identity it runs as.

        The region, registry and identity must be set; the image must come
        from the profile's registry (the identity is its pull credential);
        the vault must be set when the profile names secrets; and the
        identity must exist. The preflight creates nothing. (``deploy``
        still gets or creates the Container Apps environment after it; that
        goes in #4412 L3.)
        """
        require_region(profile)
        identity = require_managed_identity(profile)
        registry = require_registry(profile)
        if not image.repository.startswith(f"{registry}/"):
            raise DeployManagerError(
                f"image {image} is not in the profile's registry {registry}; "
                "the app pulls only from that registry, as its managed identity"
            )
        if refs:
            require_key_vault_url(profile)
        self._require_identity_exists(identity)
        return identity

    def _get_or_create_environment(self, region: str) -> str:
        """Get existing Container Apps Environment or create one.

        Returns the environment resource ID.
        """
        client = self._get_client()
        env_name = "kestrel-env"

        # Check if environment exists
        try:
            env = client.managed_environments.get(
                resource_group_name=self.resource_group,
                environment_name=env_name,
            )
            return env.id
        except Exception:
            pass

        # Create new environment
        logger.info(f"Creating Container Apps Environment '{env_name}' in {region}...")
        from azure.mgmt.appcontainers.models import ManagedEnvironment

        env_params = ManagedEnvironment(location=region)
        poller = client.managed_environments.begin_create_or_update(
            resource_group_name=self.resource_group,
            environment_name=env_name,
            environment_envelope=env_params,
        )
        env = poller.result()
        logger.info(f"Environment created: {env.id}")
        return env.id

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
        """
        if profile.secret_files or profile.secret_file_adoptions:
            field = "secret_files" if profile.secret_files else "secret_file_adoptions"
            raise DeployManagerError(f"{field} is supported only on Cloud Run")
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
            # What must already exist is checked before the environment
            # get-or-create below (removed in #4412 L3) and the app write.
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

            # Get or create the managed environment
            env_id = await asyncio.to_thread(
                self._get_or_create_environment, profile.region
            )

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
                await asyncio.to_thread(
                    client.container_apps.get,
                    resource_group_name=self.resource_group,
                    container_app_name=service_name,
                )
                logger.info(f"Updating existing Container App: {service_name}")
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
            result = await asyncio.to_thread(poller.result, timeout=600)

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
