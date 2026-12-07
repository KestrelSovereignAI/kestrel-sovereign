"""
GCS Sync Target

Google Cloud Storage sync target with content-hash deduplication.
"""

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from kestrel_sovereign.storage.sync.gcs_transfer import (
    make_session_abortable,
    run_gcs_transfer,
)
from kestrel_sovereign.storage.sync.manifest_manager import ManifestManagerMixin
from kestrel_sovereign.storage.sync.retention import (
    RetentionItem,
    RetentionPolicy,
    classify,
    parse_timestamp,
)
from kestrel_sovereign.storage.sync.snapshot_crypto import (
    SNAPSHOT_ENCRYPTION,
    SnapshotCryptoError,
)
from kestrel_sovereign.storage.sync.targets import (
    SyncTarget,
    SyncResult,
    TrustTier,
    _offloaded_snapshot_bytes,
    already_uploaded,
    manifest_records_sealed,
    restore_downloaded_snapshot,
)
from kestrel_sovereign.storage.transfer_budget import (
    SNAPSHOT_DOWNLOAD_STALL_SECONDS,
    transfer_budget_seconds,
)

logger = logging.getLogger(__name__)

SNAPSHOT_CONTENT_TYPE = "application/octet-stream"

# A snapshot is 2+ GB, uploaded in resumable chunks. The library defaults
# (100 MiB chunks, 60 s per request, a 120 s retry deadline) failed a backup
# whenever the uplink was shared and slow (#3944). Smaller chunks with longer
# limits make a slow link slow the backup rather than fail it.
GCS_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # a multiple of 256 KiB, as GCS requires
GCS_REQUEST_TIMEOUT_SECONDS = 300.0
GCS_RETRY_DEADLINE_SECONDS = 600.0


def _gcs_retry():
    """The library's retry predicate, with a deadline that covers one chunk on
    a slow link."""
    from google.cloud.storage.retry import DEFAULT_RETRY

    return DEFAULT_RETRY.with_timeout(GCS_RETRY_DEADLINE_SECONDS)


class GCSTarget(ManifestManagerMixin, SyncTarget):
    """
    Google Cloud Storage sync target.

    Stores consistent, encrypted SQLite snapshots in GCS with content-hash
    dedup.
    Uses Application Default Credentials (ADC) for auth.

    The library is synchronous: every call runs on a thread of its own
    through ``run_gcs_transfer``, so cancelling a snapshot pass interrupts
    its upload and the thread ends with it (#4028).
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "kestrel/",
        agent_id: str = "default",
        state_dir: Optional[Path] = None,
        project: Optional[str] = None,
        credentials_path: Optional[str] = None,
    ):
        self.bucket_name = bucket
        self.prefix = prefix.rstrip("/") + "/"
        self.agent_id = agent_id
        self._state_dir = state_dir
        self._project = project
        self._credentials_path = credentials_path
        self._manifest_filename = f".gcs_manifest_{self.agent_id}.json"
        self._last_content_hash: Optional[str] = None
        self._bucket = None

    kind = "gcs"

    @property
    def name(self) -> str:
        return f"gs://{self.bucket_name}/{self.prefix}{self.agent_id}"

    @property
    def trust_tier(self) -> TrustTier:
        return TrustTier.EXPEDIENT

    def _get_bucket(self):
        if self._bucket is None:
            from google.cloud import storage as gcs_storage
            kwargs = {}
            if self._project:
                kwargs["project"] = self._project
            if self._credentials_path:
                from google.oauth2 import service_account
                credentials = service_account.Credentials.from_service_account_file(
                    self._credentials_path
                )
                kwargs["credentials"] = credentials
                if not self._project:
                    kwargs["project"] = credentials.project_id
            client = gcs_storage.Client(**kwargs)
            # ``client._http`` is the transport every blob request uses
            # (``Blob._get_transport``); its requests must be interruptible.
            make_session_abortable(client._http)
            self._bucket = client.bucket(self.bucket_name)
        return self._bucket

    async def sync_snapshot(self, db_path: Path) -> SyncResult:
        """Upload an encrypted, consistent snapshot with content-hash dedup."""
        timestamp = datetime.now(timezone.utc)

        try:
            content, content_hash = await _offloaded_snapshot_bytes(
                db_path, self.agent_id
            )

            # Check local manifest for dedup
            manifest = self._load_local_manifest()
            if already_uploaded(manifest, content_hash):
                logger.debug(f"GCS snapshot unchanged (hash={content_hash[:12]}), skipping")
                return SyncResult(
                    success=True,
                    target_name=self.name,
                    bytes_synced=0,
                    frames_synced=0,
                    timestamp=timestamp,
                    metadata={"skipped": True, "blob": manifest.get("blob_name")},
                )

            # Upload on a thread of its own (google-cloud-storage is
            # synchronous); cancelling this task interrupts it.
            blob_name = (
                f"{self.prefix}{self.agent_id}/snapshots/"
                f"{timestamp.strftime('%Y%m%d_%H%M%S')}.db"
            )

            def _upload():
                bucket = self._get_bucket()
                retry = _gcs_retry()
                blob = bucket.blob(blob_name, chunk_size=GCS_UPLOAD_CHUNK_BYTES)
                blob.upload_from_string(
                    content,
                    content_type=SNAPSHOT_CONTENT_TYPE,
                    timeout=GCS_REQUEST_TIMEOUT_SECONDS,
                    retry=retry,
                )
                # The "latest" pointer is a server-side copy of the blob just
                # uploaded: the bytes are sent once.
                latest = bucket.blob(f"{self.prefix}{self.agent_id}/latest.db")
                latest.content_type = SNAPSHOT_CONTENT_TYPE
                token = None
                while True:
                    token, _rewritten, _total = latest.rewrite(
                        blob,
                        token=token,
                        timeout=GCS_REQUEST_TIMEOUT_SECONDS,
                        retry=retry,
                    )
                    if token is None:
                        break
                return blob_name

            result_name = await run_gcs_transfer(_upload, label=self.name)

            logger.info(f"Uploaded snapshot to gs://{self.bucket_name}/{result_name} ({len(content)} bytes)")

            new_manifest = {
                "agent_id": self.agent_id,
                "blob_name": result_name,
                "content_hash": content_hash,
                "snapshot_encryption": SNAPSHOT_ENCRYPTION,
                "size": len(content),
                "uploaded_at": timestamp.isoformat(),
            }
            self._save_local_manifest(new_manifest)

            return SyncResult(
                success=True,
                target_name=self.name,
                bytes_synced=len(content),
                frames_synced=0,
                timestamp=timestamp,
                metadata={"blob": result_name},
            )

        except Exception as e:
            # ``str(e)`` is empty for an httpx timeout; the type is the
            # diagnosis, so it travels with the message (#3189).
            logger.error(
                "Failed to sync snapshot to GCS: %s: %s", type(e).__name__, e
            )
            return SyncResult(
                success=False,
                target_name=self.name,
                bytes_synced=0,
                frames_synced=0,
                timestamp=timestamp,
                error=f"{type(e).__name__}: {e}",
            )

    async def sync_wal(self, wal_path: Path, position: int) -> SyncResult:
        """No-op. GCS uses full consistent snapshots only."""
        return SyncResult(
            success=True,
            target_name=self.name,
            bytes_synced=0,
            frames_synced=0,
            timestamp=datetime.now(timezone.utc),
        )

    async def get_latest_position(self) -> Optional[int]:
        """Return max int to prevent WAL sync."""
        return 2**63

    async def prune(self, policy: RetentionPolicy) -> Dict[str, Any]:
        """Prune timestamped GCS snapshots while preserving latest.db."""

        snapshots_prefix = f"{self.prefix}{self.agent_id}/snapshots/"
        latest_name = f"{self.prefix}{self.agent_id}/latest.db"

        def _list_and_delete() -> Dict[str, Any]:
            bucket = self._get_bucket()
            items: list[RetentionItem] = []
            blobs_by_name: Dict[str, Any] = {}
            for blob in bucket.list_blobs(prefix=snapshots_prefix):
                if blob.name == latest_name or not blob.name.endswith(".db"):
                    continue
                ts = parse_timestamp(blob.name) or parse_timestamp(
                    getattr(blob, "time_created", None)
                )
                if ts is None:
                    logger.debug("GCS retention skipped object without timestamp: %s", blob.name)
                    continue
                items.append(
                    RetentionItem(
                        key=blob.name,
                        name=Path(blob.name).name,
                        timestamp=ts,
                        data_class=classify({"key": blob.name, "role": "snapshot"}),
                    )
                )
                blobs_by_name[blob.name] = blob

            deleted = []
            for item in policy.deletions(items):
                blob = blobs_by_name[item.key]
                blob.delete()
                deleted.append(item.key)
            return {"deleted": len(deleted), "keys": deleted, "scanned": len(items)}

        return await run_gcs_transfer(_list_and_delete, label=self.name)

    async def restore_snapshot(self, dest_path: Path) -> Optional[SyncResult]:
        """Download the latest snapshot from GCS.

        Returns ``None`` only when the bucket holds no ``latest.db`` for this
        agent. The download is held to the budget its size buys
        (``transfer_budget_seconds``, #3189) and abandoned once it goes
        ``SNAPSHOT_DOWNLOAD_STALL_SECONDS`` without a byte (#4368); either,
        like any other failure, is a failed result, not "no snapshot".
        """
        timestamp = datetime.now(timezone.utc)
        blob_name = f"{self.prefix}{self.agent_id}/latest.db"

        try:
            def _stat():
                # The blob with its size, or None when there is none.
                return self._get_bucket().get_blob(
                    blob_name, timeout=SNAPSHOT_DOWNLOAD_STALL_SECONDS
                )

            blob = await run_gcs_transfer(_stat, label=self.name)
            if blob is None:
                logger.info("No GCS snapshot found to restore")
                return None
            size = int(blob.size or 0)
            budget = transfer_budget_seconds(size, GCS_REQUEST_TIMEOUT_SECONDS)

            def _download():
                # requests applies the read timeout to every wait for bytes,
                # so it is the stall interval, not a bound on the whole body.
                return blob.download_as_bytes(timeout=SNAPSHOT_DOWNLOAD_STALL_SECONDS)

            deadline = asyncio.timeout(budget)
            try:
                # Cancelling the transfer aborts its sockets (#4028).
                async with deadline:
                    content = await run_gcs_transfer(_download, label=self.name)
            except TimeoutError:
                if not deadline.expired():
                    raise
                raise TimeoutError(
                    f"GCS download of {blob_name} did not finish within "
                    f"{budget:.0f}s, the budget for {size} bytes"
                ) from None
            if not content:
                # The blob exists; "no snapshot" would start the agent empty.
                raise ValueError(f"GCS returned no bytes for {blob_name}")

            # The local manifest describes ``latest.db``, the blob read here.
            written = await restore_downloaded_snapshot(
                self.agent_id,
                content,
                dest_path,
                self.name,
                recorded_sealed=manifest_records_sealed(self._load_local_manifest()),
            )

            logger.info(f"Restored {written} bytes from GCS to {dest_path}")
            return SyncResult(
                success=True,
                target_name=self.name,
                bytes_synced=written,
                frames_synced=0,
                timestamp=timestamp,
                metadata={"action": "restore"},
            )

        except SnapshotCryptoError as e:
            logger.error("Cannot open the GCS snapshot: %s: %s", type(e).__name__, e)
            raise
        except Exception as e:
            logger.error(f"Failed to restore from GCS: {e}")
            return SyncResult(
                success=False,
                target_name=self.name,
                bytes_synced=0,
                frames_synced=0,
                timestamp=timestamp,
                error=str(e),
            )

    async def health_check(self) -> bool:
        """Check GCS bucket access."""
        try:
            def _check():
                bucket = self._get_bucket()
                return bucket.exists()
            return await run_gcs_transfer(_check, label=self.name)
        except Exception as e:
            logger.warning(f"GCS health check failed: {e}")
            return False
