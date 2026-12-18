"""Where a profile's deploy lock lives, and how its store is reached (#4412 L4, X4, X5).

The provider clients are stubs: nothing here touches a cloud account.
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any, Optional

import pytest

pytest.importorskip("azure.storage.blob", reason="azure-storage-blob not installed (cloud extras)")
pytest.importorskip("google.cloud.storage", reason="google-cloud-storage not installed (cloud extras)")

from azure.core.exceptions import AzureError, ResourceNotFoundError, ServiceRequestError
from google.api_core.exceptions import Forbidden, GoogleAPIError, NotFound
from google.auth.exceptions import GoogleAuthError
from google.cloud.storage.exceptions import DataCorruption, InvalidResponse
from kestrel_sdk.objectstore.azure_blob import AzureBlobObjectStore
from kestrel_sdk.objectstore.gcs import GCSObjectStore

from kestrel_sovereign.features.deploy.core import DeployManagerCore
from kestrel_sovereign.features.deploy.lock import (
    DeployLock,
    DeployLockLocationError,
    DeployLockUncertainError,
    LockTiming,
)
from kestrel_sovereign.features.deploy.lock_store import (
    DeployLockLocation,
    LockStoreKind,
    open_deploy_lock,
    open_deploy_lock_target,
)
from kestrel_sovereign.features.deploy.models import DeployProviderType, DeploymentProfile

ACCOUNT = "https://kestrelops.blob.core.windows.net"
AZURE_LOCK = {"store": "azure_blob", "account_url": ACCOUNT, "bucket": "deploy-locks", "key": "frinz/prod"}
GCS_LOCK = {"store": "gcs", "bucket": "kestrel-deploy-locks", "key": "kestrel/prod"}


def profile_with(deploy_lock: Any) -> DeploymentProfile:
    return DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="frinz",
        region="eastus2",
        deploy_lock=deploy_lock,
    )


# ---------------------------------------------------------------------------
# The profile's deploy_lock table
# ---------------------------------------------------------------------------


def test_an_azure_location_is_read_from_the_profile():
    location = DeployLockLocation.from_profile("frinz-prod", profile_with(dict(AZURE_LOCK)))

    assert location == DeployLockLocation(
        "frinz-prod", LockStoreKind.AZURE_BLOB, "deploy-locks", "frinz/prod", ACCOUNT
    )
    assert location.where == f"{ACCOUNT}/deploy-locks/frinz/prod"


def test_a_gcs_location_is_read_from_the_profile():
    location = DeployLockLocation.from_profile("prod", profile_with(dict(GCS_LOCK)))

    assert (location.store, location.bucket, location.key, location.account_url) == (
        LockStoreKind.GCS,
        "kestrel-deploy-locks",
        "kestrel/prod",
        None,
    )
    assert location.where == "gs://kestrel-deploy-locks/kestrel/prod"


def test_a_profile_without_a_lock_location_is_refused_by_name():
    with pytest.raises(DeployLockLocationError, match=r"\[profiles\.prod\.deploy_lock\]"):
        DeployLockLocation.from_profile("prod", profile_with({}))


@pytest.mark.parametrize("field", ["store", "bucket", "key", "account_url"])
@pytest.mark.parametrize("unset", [None, "", "  "])
def test_each_unset_field_is_refused_by_name(field, unset):
    raw = dict(AZURE_LOCK)
    if unset is None:
        del raw[field]
    else:
        raw[field] = unset

    with pytest.raises(DeployLockLocationError, match=rf"deploy_lock\] {field} is not set"):
        DeployLockLocation.from_profile("prod", profile_with(raw))


@pytest.mark.parametrize(
    "raw, message",
    [
        ({**GCS_LOCK, "container": "x"}, "unknown keys container"),
        ({**GCS_LOCK, "store": "s3"}, "not one of gcs, azure_blob"),
        ({**GCS_LOCK, "account_url": ACCOUNT}, "only to store"),
        ({**GCS_LOCK, "bucket": 7}, "must be a string"),
        ({**GCS_LOCK, "key": " padded"}, "must be a string"),
    ],
)
def test_a_malformed_location_is_refused_by_name(raw, message):
    with pytest.raises(DeployLockLocationError, match=message):
        DeployLockLocation.from_profile("prod", profile_with(raw))


@pytest.mark.parametrize(
    "url",
    [
        "http://kestrelops.blob.core.windows.net",
        "https://kestrelops.blob.core.windows.net/deploy-locks",
        "https://kestrelops.blob.core.windows.net?sv=2024&sig=SECRET",
        "https://user:SECRET@kestrelops.blob.core.windows.net",
        "kestrelops",
    ],
)
def test_an_account_url_that_is_not_a_bare_https_endpoint_is_refused_without_echoing_it(url):
    with pytest.raises(DeployLockLocationError, match="account_url") as refused:
        DeployLockLocation.from_profile("prod", profile_with({**AZURE_LOCK, "account_url": url}))

    assert "SECRET" not in str(refused.value)


def test_a_deploy_lock_that_is_not_a_table_is_refused():
    with pytest.raises(DeployLockLocationError, match="must be a table"):
        DeployLockLocation.from_profile("prod", profile_with("gs://bucket/key"))


def test_profiles_carry_their_deploy_lock_table_from_config():
    core = DeployManagerCore(
        config={
            "manager": {},
            "profiles": {
                "prod": {
                    "provider": "azure",
                    "service_name": "frinz",
                    "region": "eastus2",
                    "deploy_lock": dict(AZURE_LOCK),
                },
                "dev": {"provider": "cloudrun", "service_name": "kestrel-dev", "region": "us-central1"},
            },
        }
    )

    assert core.profiles["prod"].deploy_lock == AZURE_LOCK
    assert core.profiles["dev"].deploy_lock == {}
    with pytest.raises(DeployLockLocationError):
        DeployLockLocation.from_profile("dev", core.profiles["dev"])


# ---------------------------------------------------------------------------
# Opening the store: SDK backends, and a bucket or container that must exist
# ---------------------------------------------------------------------------


class StubContainer:
    def __init__(self, error: Optional[BaseException], delay: float) -> None:
        self.error = error
        self.delay = delay
        self.listings: list[dict[str, Any]] = []

    def list_blob_names(self, **kwargs: Any):
        self.listings.append(kwargs)
        time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return iter(["frinz/prod"])


class StubBlobService:
    def __init__(self, error: Optional[BaseException] = None, delay: float = 0.0) -> None:
        self.container = StubContainer(error, delay)
        self.containers: list[str] = []

    def get_container_client(self, name: str) -> StubContainer:
        self.containers.append(name)
        return self.container


class StubGCSClient:
    def __init__(self, error: Optional[BaseException] = None) -> None:
        self.error = error
        self.listings: list[tuple[str, dict[str, Any]]] = []

    def bucket(self, name: str) -> object:
        return object()

    def list_blobs(self, bucket: str, **kwargs: Any):
        self.listings.append((bucket, kwargs))
        if self.error is not None:
            raise self.error
        return iter([])


def azure_location() -> DeployLockLocation:
    return DeployLockLocation.from_profile("frinz-prod", profile_with(dict(AZURE_LOCK)))


def gcs_location() -> DeployLockLocation:
    return DeployLockLocation.from_profile("prod", profile_with(dict(GCS_LOCK)))


def _azure_error(error_type: type[AzureError], code: str) -> AzureError:
    error = error_type(message=code)
    error.error_code = code
    return error


async def test_azure_opens_the_sdk_backend_after_confirming_the_container():
    client = StubBlobService()

    target = await open_deploy_lock_target(azure_location(), client=client)

    assert type(target.store) is AzureBlobObjectStore
    assert target.versions_unique_per_write is True
    assert (target.key, target.where) == ("frinz/prod", f"{ACCOUNT}/deploy-locks/frinz/prod")
    assert target.transport_errors == (AzureError,)
    assert "deploy-locks" in client.containers
    assert client.container.listings == [{"name_starts_with": "frinz/prod", "results_per_page": 1}]


async def test_a_missing_azure_container_is_refused_by_name_and_not_created():
    client = StubBlobService(_azure_error(ResourceNotFoundError, "ContainerNotFound"))

    with pytest.raises(DeployLockLocationError, match="'deploy-locks' does not exist"):
        await open_deploy_lock_target(azure_location(), client=client)


@pytest.mark.parametrize(
    "error",
    [
        _azure_error(ResourceNotFoundError, "AuthorizationPermissionMismatch"),
        ServiceRequestError("connection reset"),
        ConnectionResetError("reset"),
    ],
)
async def test_an_azure_container_that_cannot_be_confirmed_is_uncertain_not_missing(error):
    with pytest.raises(DeployLockUncertainError, match="could not confirm"):
        await open_deploy_lock_target(azure_location(), client=StubBlobService(error))


async def test_gcs_opens_the_sdk_backend_after_confirming_the_bucket():
    client = StubGCSClient()

    target = await open_deploy_lock_target(gcs_location(), client=client)

    assert type(target.store) is GCSObjectStore
    assert target.versions_unique_per_write is True
    assert target.transport_errors == (GoogleAPIError, GoogleAuthError, DataCorruption, InvalidResponse)
    assert client.listings == [("kestrel-deploy-locks", {"prefix": "kestrel/prod", "max_results": 1})]


async def test_a_missing_gcs_bucket_is_refused_by_name_and_not_created():
    with pytest.raises(DeployLockLocationError, match="'kestrel-deploy-locks' does not exist"):
        await open_deploy_lock_target(gcs_location(), client=StubGCSClient(NotFound("no bucket")))


@pytest.mark.parametrize(
    "error",
    [Forbidden("denied"), OSError("unreachable"), InvalidResponse(None, "malformed listing")],
)
async def test_a_gcs_bucket_that_cannot_be_confirmed_is_uncertain_not_missing(error):
    with pytest.raises(DeployLockUncertainError, match="could not confirm"):
        await open_deploy_lock_target(gcs_location(), client=StubGCSClient(error))


async def test_a_location_check_that_hangs_is_uncertain():
    timing = LockTiming(
        ttl=timedelta(seconds=10),
        skew_margin=timedelta(seconds=1),
        max_clock_skew=timedelta(milliseconds=500),
        max_mutating_call=timedelta(seconds=5),
        renewal_interval=timedelta(milliseconds=20),
        store_call_timeout=timedelta(milliseconds=50),
    )

    with pytest.raises(DeployLockUncertainError, match="within"):
        await open_deploy_lock_target(azure_location(), client=StubBlobService(delay=0.5), timing=timing)


async def test_open_deploy_lock_refuses_a_profile_without_a_location_before_any_client():
    with pytest.raises(DeployLockLocationError, match="names no deploy lock location"):
        await open_deploy_lock("prod", profile_with({}), holder="runner-a")


async def test_open_deploy_lock_returns_an_unacquired_lock(monkeypatch):
    import kestrel_sovereign.features.deploy.lock_store as lock_store

    client = StubGCSClient()
    monkeypatch.setitem(
        lock_store._OPENERS, LockStoreKind.GCS, lambda location, _: lock_store._open_gcs(location, client)
    )

    lock = await open_deploy_lock("prod", profile_with(dict(GCS_LOCK)), holder="runner-a")

    assert type(lock) is DeployLock and lock.holder == "runner-a"
    assert lock.record is None
    assert lock.target.where == "gs://kestrel-deploy-locks/kestrel/prod"
