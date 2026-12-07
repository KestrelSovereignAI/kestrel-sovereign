"""
Sovereign IPFS Sync Target

Self-hosted IPFS (Kubo) sync target for the sovereign-operated tier.
The historical managed node is decommissioned; construct this target only
after a reachable replacement node has been configured.
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from kestrel_sovereign.storage.sync.manifest_manager import ManifestManagerMixin
from kestrel_sovereign.storage.sync.retention import RetentionPolicy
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

logger = logging.getLogger(__name__)


class SovereignIPFSTarget(ManifestManagerMixin, SyncTarget):
    """
    Self-hosted IPFS (Kubo) sync target.

    Stores SQLite snapshots on a configured Kubo API endpoint. Requires
    reachability before registration; no third-party credentials.

    Trust tier: SOVEREIGN / sovereign-operated
    """

    def __init__(
        self,
        api_url: str,
        agent_id: str,
        state_dir: Optional[Path] = None,
    ):
        self.api_url = api_url.rstrip("/")
        self.agent_id = agent_id
        self._state_dir = state_dir
        self._manifest_filename = f".sovereign_ipfs_manifest_{self.agent_id}.json"
        self._client = None

    kind = "sovereign_ipfs"

    @property
    def name(self) -> str:
        return f"ipfs://{self.agent_id}"

    @property
    def trust_tier(self) -> TrustTier:
        return TrustTier.SOVEREIGN

    async def _get_client(self):
        """Get or create httpx async client."""
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def sync_snapshot(self, db_path: Path) -> SyncResult:
        """Upload an encrypted, consistent snapshot via Kubo /api/v0/add?pin=true."""
        timestamp = datetime.now(timezone.utc)

        try:
            content, content_hash = await _offloaded_snapshot_bytes(
                db_path, self.agent_id
            )

            # Content-hash dedup
            manifest = self._load_local_manifest()
            if already_uploaded(manifest, content_hash):
                logger.debug(f"Sovereign IPFS snapshot unchanged (hash={content_hash[:12]}), skipping")
                return SyncResult(
                    success=True,
                    target_name=self.name,
                    bytes_synced=0,
                    frames_synced=0,
                    timestamp=timestamp,
                    metadata={"skipped": True, "cid": manifest.get("cid")},
                )

            client = await self._get_client()

            # Kubo API: POST /api/v0/add?pin=true
            filename = f"{self.agent_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}.db"
            response = await client.post(
                f"{self.api_url}/api/v0/add",
                params={"pin": "true", "quieter": "true"},
                files={"file": (filename, content, "application/octet-stream")},
            )
            response.raise_for_status()
            result_data = response.json()
            cid = result_data["Hash"]

            logger.info(
                f"Uploaded snapshot to sovereign IPFS: {cid} ({len(content)} bytes)"
            )

            new_manifest = {
                "agent_id": self.agent_id,
                "cid": cid,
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
                metadata={"cid": cid},
            )

        except Exception as e:
            # ``str(e)`` is empty for an httpx timeout; the type is the
            # diagnosis, so it travels with the message (#3189).
            logger.error(
                "Failed to sync snapshot to sovereign IPFS: %s: %s", type(e).__name__, e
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
        """No-op. Sovereign IPFS uses full snapshots only."""
        return SyncResult(
            success=True,
            target_name=self.name,
            bytes_synced=0,
            frames_synced=0,
            timestamp=datetime.now(timezone.utc),
        )

    async def get_latest_position(self) -> Optional[int]:
        """Signal that WAL sync is not needed."""
        return 2**63

    async def prune(self, policy: RetentionPolicy) -> Dict[str, Any]:
        """No-op: decommissioned IPFS tier cannot enumerate safe upload records."""
        logger.info(
            "Sovereign IPFS retention prune skipped for %s: enumeration/delete "
            "is not supported by this sync target",
            self.agent_id,
        )
        return {"deleted": 0, "skipped": True, "reason": "enumeration_not_supported"}

    async def restore_snapshot(self, dest_path: Path) -> Optional[SyncResult]:
        """Download latest snapshot from sovereign IPFS via /api/v0/cat."""
        timestamp = datetime.now(timezone.utc)

        # Resolve CID: env var -> local manifest
        manifest = self._load_local_manifest()
        cid = os.environ.get("SOVEREIGN_IPFS_CID")
        if not cid and manifest:
            cid = manifest.get("cid")

        if not cid:
            logger.debug("No sovereign IPFS CID available for restore")
            return None

        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.api_url}/api/v0/cat",
                params={"arg": cid},
                timeout=120.0,
            )
            response.raise_for_status()
            content = response.content

            # The local manifest speaks for the CID it names, which is not
            # the one restored when SOVEREIGN_IPFS_CID points elsewhere.
            written = await restore_downloaded_snapshot(
                self.agent_id,
                content,
                dest_path,
                self.name,
                recorded_sealed=bool(manifest)
                and manifest.get("cid") == cid
                and manifest_records_sealed(manifest),
            )

            logger.info(
                f"Restored snapshot from sovereign IPFS: {cid} ({written} bytes)"
            )

            return SyncResult(
                success=True,
                target_name=self.name,
                bytes_synced=written,
                frames_synced=0,
                timestamp=timestamp,
                metadata={"cid": cid},
            )

        except SnapshotCryptoError as e:
            logger.error("Cannot open the sovereign IPFS snapshot: %s: %s", type(e).__name__, e)
            raise
        except Exception as e:
            logger.warning(f"Sovereign IPFS restore failed: {e}")
            return None

    async def health_check(self) -> bool:
        """Check Kubo connectivity via /api/v0/id."""
        try:
            client = await self._get_client()
            response = await client.post(
                f"{self.api_url}/api/v0/id",
                timeout=10.0,
            )
            response.raise_for_status()
            peer_info = response.json()
            logger.debug(f"Sovereign IPFS node: {peer_info.get('ID', 'unknown')}")
            return True
        except Exception as e:
            logger.warning(f"Sovereign IPFS health check failed: {e}")
            return False
