"""Where a profile's deploy lock lives, and the store that reaches it (#4412 L4).

A profile names its release lock's location in a ``deploy_lock`` table::

    [profiles.frinz-prod.deploy_lock]
    store = "azure_blob"                                   # or "gcs"
    account_url = "https://<account>.blob.core.windows.net"  # azure_blob only
    bucket = "deploy-locks"            # the GCS bucket, or the Azure container
    key = "frinz/prod"                 # the lock object's key in it

Nothing defaults, so an unset field is refused by name (X5). The location is
a dedicated bucket or container provisioned out of band, never an app's data
container: nothing here creates it, and :func:`open_deploy_lock_target`
refuses by name when it does not exist.

The store is built from the SDK's own backends, with the same ambient
credentials the deploy providers use: ``DefaultAzureCredential`` for Azure
(which includes the ``az`` CLI login) and the deploy package's GCP chain
(:func:`~kestrel_sovereign.features.deploy._gcp_auth.setup_gcp_auth`) for
GCS. This module is the only backend-specific part of the lock, and it only
builds the store and names its client library's exceptions.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from .lock import (
    DEFAULT_LOCK_TIMING,
    DeployLock,
    DeployLockLocationError,
    DeployLockTarget,
    DeployLockUncertainError,
    LockTiming,
)
from .models import DeploymentProfile
from .providers.policy import missing_sdk


class LockStoreKind(Enum):
    """The object stores a deploy lock can live in."""

    GCS = "gcs"
    AZURE_BLOB = "azure_blob"


_FIELDS = ("store", "bucket", "key", "account_url")
_AZURE_CONTAINER_NOT_FOUND = "ContainerNotFound"


def _required(raw: Mapping[Any, Any], field: str, table: str) -> str:
    value = raw.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise DeployLockLocationError(f"{table} {field} is not set, and nothing defaults")
    if not isinstance(value, str) or value != value.strip():
        raise DeployLockLocationError(
            f"{table} {field} must be a string without surrounding spaces"
        )
    return value


def _account_url(value: str, table: str) -> str:
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise DeployLockLocationError(
            f"{table} account_url must be the storage account's https endpoint with no "
            "path, query or credentials, such as https://<account>.blob.core.windows.net"
        )
    return value.rstrip("/")


@dataclass(frozen=True)
class DeployLockLocation:
    """The store, bucket and key a profile names for its release lock."""

    profile: str
    store: LockStoreKind
    bucket: str
    key: str
    account_url: Optional[str] = None

    @property
    def where(self) -> str:
        if self.store is LockStoreKind.AZURE_BLOB:
            return f"{self.account_url}/{self.bucket}/{self.key}"
        return f"gs://{self.bucket}/{self.key}"

    @classmethod
    def from_profile(cls, name: str, profile: DeploymentProfile) -> "DeployLockLocation":
        """Read the profile's ``deploy_lock`` table, refusing a missing field by name."""
        table = f"[profiles.{name}.deploy_lock]"
        raw = profile.deploy_lock
        if not isinstance(raw, Mapping):
            raise DeployLockLocationError(f"{table} must be a table, not {type(raw).__name__}")
        if not raw:
            raise DeployLockLocationError(
                f"profile {name!r} names no deploy lock location: set {table} with "
                "store, bucket and key"
            )
        unknown = sorted(str(field) for field in raw if field not in _FIELDS)
        if unknown:
            raise DeployLockLocationError(
                f"{table} has unknown keys {', '.join(unknown)}; it takes "
                f"{', '.join(_FIELDS)}"
            )
        kind = _required(raw, "store", table)
        try:
            store = LockStoreKind(kind)
        except ValueError:
            known = ", ".join(item.value for item in LockStoreKind)
            raise DeployLockLocationError(
                f"{table} store = {kind!r} is not one of {known}"
            ) from None
        bucket = _required(raw, "bucket", table)
        key = _required(raw, "key", table)
        account_url: Optional[str] = None
        if store is LockStoreKind.AZURE_BLOB:
            account_url = _account_url(_required(raw, "account_url", table), table)
        elif "account_url" in raw:
            raise DeployLockLocationError(
                f"{table} account_url applies only to store = \"azure_blob\""
            )
        return cls(name, store, bucket, key, account_url)


def _open_azure(location: DeployLockLocation, client: Any) -> DeployLockTarget:
    from kestrel_sdk.objectstore.azure_blob import AzureBlobObjectStore

    if client is None:
        try:
            from azure.identity import DefaultAzureCredential
        except ImportError as error:
            raise missing_sdk("azure-identity") from error
        try:
            from azure.storage.blob import BlobServiceClient
        except ImportError as error:
            raise missing_sdk("azure-storage-blob") from error
        client = BlobServiceClient(
            account_url=location.account_url, credential=DefaultAzureCredential()
        )
    # Raises MissingExtraError naming the SDK's [azure] extra if it is absent.
    store = AzureBlobObjectStore(location.bucket, service_client=client)
    import azure.core.exceptions as azure_errors

    container = client.get_container_client(location.bucket)
    try:
        next(
            iter(container.list_blob_names(name_starts_with=location.key, results_per_page=1)),
            None,
        )
    except azure_errors.ResourceNotFoundError as error:
        if getattr(error, "error_code", None) == _AZURE_CONTAINER_NOT_FOUND:
            raise DeployLockLocationError(
                f"the deploy lock container {location.bucket!r} does not exist in "
                f"{location.account_url}; provision it out of band, nothing creates it"
            ) from error
        raise DeployLockUncertainError(
            f"could not confirm the deploy lock container {location.bucket!r} exists: "
            f"{type(error).__name__}"
        ) from error
    except (azure_errors.AzureError, OSError) as error:
        raise DeployLockUncertainError(
            f"could not confirm the deploy lock container {location.bucket!r} exists: "
            f"{type(error).__name__}"
        ) from error
    return DeployLockTarget(store, location.key, location.where, (azure_errors.AzureError,))


def _open_gcs(location: DeployLockLocation, client: Any) -> DeployLockTarget:
    from kestrel_sdk.objectstore.gcs import GCSObjectStore

    if client is None:
        from ._gcp_auth import setup_gcp_auth

        try:
            import google.cloud.storage as gcs
        except ImportError as error:
            raise missing_sdk("google-cloud-storage") from error
        setup_gcp_auth()
        client = gcs.Client()
    # Raises MissingExtraError naming the SDK's [gcs] extra if it is absent.
    store = GCSObjectStore(location.bucket, client=client)
    import google.api_core.exceptions as api_errors
    import google.auth.exceptions as auth_errors
    import google.cloud.storage.exceptions as storage_errors

    transport: tuple[type[BaseException], ...] = (
        api_errors.GoogleAPIError,
        auth_errors.GoogleAuthError,
        # A download that failed its checksum or got a malformed response:
        # plain Exception subclasses, but transport failures all the same.
        storage_errors.DataCorruption,
        storage_errors.InvalidResponse,
    )
    # GCS reads cannot tell a missing bucket from a missing object, so a
    # missing bucket would read as an absent lock. A listing can tell.
    try:
        next(iter(client.list_blobs(location.bucket, prefix=location.key, max_results=1)), None)
    except api_errors.NotFound as error:
        raise DeployLockLocationError(
            f"the deploy lock bucket {location.bucket!r} does not exist; provision it "
            "out of band, nothing creates it"
        ) from error
    except (*transport, OSError) as error:
        raise DeployLockUncertainError(
            f"could not confirm the deploy lock bucket {location.bucket!r} exists: "
            f"{type(error).__name__}"
        ) from error
    return DeployLockTarget(store, location.key, location.where, transport)


_OPENERS: dict[LockStoreKind, Callable[[DeployLockLocation, Any], DeployLockTarget]] = {
    LockStoreKind.AZURE_BLOB: _open_azure,
    LockStoreKind.GCS: _open_gcs,
}


async def open_deploy_lock_target(
    location: DeployLockLocation,
    *,
    client: Any = None,
    timing: LockTiming = DEFAULT_LOCK_TIMING,
) -> DeployLockTarget:
    """Build the store for ``location`` and confirm its bucket or container exists.

    ``client`` is a provider client to use instead of one built from the
    ambient credentials: a ``BlobServiceClient`` for ``azure_blob``, a
    ``google.cloud.storage.Client`` for ``gcs``.

    Raises:
        DeployLockLocationError: the bucket or container does not exist.
        DeployLockUncertainError: its existence could not be confirmed.
    """
    opener = _OPENERS[location.store]
    timeout = timing.store_call_timeout.total_seconds()
    try:
        return await asyncio.wait_for(asyncio.to_thread(opener, location, client), timeout)
    except TimeoutError as error:
        raise DeployLockUncertainError(
            f"could not confirm the deploy lock location {location.where} exists within "
            f"{timeout:g} s"
        ) from error


async def open_deploy_lock(
    profile_name: str,
    profile: DeploymentProfile,
    *,
    holder: str,
    timing: LockTiming = DEFAULT_LOCK_TIMING,
) -> DeployLock:
    """The release lock a profile names, ready to acquire."""
    location = DeployLockLocation.from_profile(profile_name, profile)
    target = await open_deploy_lock_target(location, timing=timing)
    return DeployLock(target, holder=holder, timing=timing)


__all__ = [
    "DeployLockLocation",
    "LockStoreKind",
    "open_deploy_lock",
    "open_deploy_lock_target",
]
