"""
Sync Targets

Abstractions for sync destinations. Each target declares a TrustTier
reflecting how much sovereignty the agent retains over its data:

    SOVEREIGN   Sovereign-operated target; currently decommissioned by default
    DELEGATED   Delegated-decentralized service with API key (Lighthouse)
    EXPEDIENT   Expedient-cloud target (GCS, S3)

Write to all configured targets. Restore from most trusted.
"""

import hashlib
import logging
import os
import shutil
import sqlite3
import tempfile
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

from kestrel_sovereign._async_ownership import run_blocking_operation
from kestrel_sovereign.storage.sync.quota import StorageQuota
from kestrel_sovereign.storage.sync.retention import RetentionPolicy
from kestrel_sovereign.storage.sync.snapshot_crypto import (
    PLAINTEXT_RESTORE_ENV,
    SNAPSHOT_ENCRYPTION,
    seal,
    write_restored_snapshot,
)

logger = logging.getLogger(__name__)


class TrustTier(Enum):
    """Trust hierarchy for persistence targets.

    Lower value = higher trust. Restore walks tiers in this order.
    """
    SOVEREIGN = 1   # Sovereign-operated — self-hosted IPFS/Kubo
    FEDERATED = 2   # Agent-controlled auth (DID/UCAN); reserved
    DELEGATED = 3   # Delegated-decentralized — Lighthouse
    EXPEDIENT = 4   # Expedient-cloud — GCS, S3


class TierState(Enum):
    """Operational state for a backup tier."""

    ACTIVE = "active"
    DISABLED = "disabled"
    DECOMMISSIONED = "decommissioned"


TIER_LABELS = {
    TrustTier.SOVEREIGN: "sovereign-operated",
    TrustTier.FEDERATED: "federated",
    TrustTier.DELEGATED: "delegated-decentralized",
    TrustTier.EXPEDIENT: "expedient-cloud",
}


def _new_snapshot_temp_path() -> Path:
    """A new, empty temporary file for a snapshot; the caller removes it."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        return Path(tmp.name)


def _remove_snapshot_file(snapshot_path: Path) -> None:
    try:
        os.unlink(snapshot_path)
    except OSError:
        pass


def _write_consistent_snapshot(db_path: Path, snapshot_path: Path) -> None:
    """Copy ``db_path`` into ``snapshot_path`` consistently. Blocking.

    Uses sqlite3.backup(), so it is safe while the database is in use with an
    active WAL. Falls back to a raw copy of the file if backup fails (e.g.
    not a SQLite DB). Both connections are opened, used and closed in the
    calling thread.
    """
    try:
        src = sqlite3.connect(str(db_path))
        try:
            dst = sqlite3.connect(str(snapshot_path))
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
    except sqlite3.DatabaseError:
        logger.debug(f"sqlite3.backup() failed for {db_path}, using a raw copy")
        shutil.copyfile(db_path, snapshot_path)


@dataclass(frozen=True)
class SnapshotFile:
    """A consistent snapshot on disk, sealed for upload.

    ``path``, ``sha256`` and ``size`` describe the sealed file, the only form
    a target may send. ``content_hash`` and ``raw_size`` describe the database
    inside it: sealing the same database twice gives different bytes, so
    "unchanged since the last upload" is a claim about ``content_hash``.
    """

    path: Path
    sha256: bytes
    size: int
    content_hash: str
    raw_size: int


def _write_sealed_snapshot(
    db_path: Path, agent_id: str, sealed_path: Path
) -> SnapshotFile:
    """A consistent snapshot of ``db_path``, sealed into ``sealed_path``.

    Blocking. The unsealed copy never leaves this function.
    """
    raw_path = _new_snapshot_temp_path()
    try:
        _write_consistent_snapshot(db_path, raw_path)
        with open(raw_path, "rb") as raw:
            content_hash = hashlib.file_digest(raw, "sha256").hexdigest()
            raw.seek(0)
            with open(sealed_path, "wb") as sealed:
                seal(agent_id, raw, sealed)
        raw_size = raw_path.stat().st_size
    finally:
        _remove_snapshot_file(raw_path)
    with open(sealed_path, "rb") as sealed:
        digest = hashlib.file_digest(sealed, "sha256").digest()
    return SnapshotFile(
        sealed_path, digest, sealed_path.stat().st_size, content_hash, raw_size
    )


@asynccontextmanager
async def _offloaded_snapshot_file(
    db_path: Path, agent_id: str
) -> AsyncIterator[SnapshotFile]:
    """A consistent, sealed snapshot of ``db_path`` in a temporary file, made
    and hashed off the event loop, and removed on exit.

    Backing up, sealing and hashing a multi-GB agent DB takes seconds; on the
    event loop that outlasts the distributed Stop owner's lease, which fences
    the owner and cancels every in-flight turn on the host (#3916). The worker
    finishes before a cancellation propagates, so the file is never removed
    while the worker is still writing it.
    """
    sealed_path = _new_snapshot_temp_path()
    try:
        yield await run_blocking_operation(
            _write_sealed_snapshot, db_path, agent_id, sealed_path
        )
    finally:
        _remove_snapshot_file(sealed_path)


def _sealed_snapshot_bytes(db_path: Path, agent_id: str) -> tuple[bytes, str]:
    sealed_path = _new_snapshot_temp_path()
    try:
        snapshot = _write_sealed_snapshot(db_path, agent_id, sealed_path)
        return sealed_path.read_bytes(), snapshot.content_hash
    finally:
        _remove_snapshot_file(sealed_path)


async def _offloaded_snapshot_bytes(db_path: Path, agent_id: str) -> tuple[bytes, str]:
    """A sealed snapshot of ``db_path``, and the SHA-256 hex digest of the
    database inside it, computed off the event loop (#3916). The sealed
    snapshot is held in memory whole."""
    return await run_blocking_operation(_sealed_snapshot_bytes, db_path, agent_id)


def already_uploaded(manifest: Optional[Dict[str, Any]], content_hash: str) -> bool:
    """Whether ``manifest`` records this database as uploaded, sealed.

    A manifest from before snapshots were sealed never counts, so the first
    pass after that replaces the plaintext latest even if nothing changed.
    """
    return (
        manifest is not None
        and manifest.get("content_hash") == content_hash
        and manifest.get("snapshot_encryption") == SNAPSHOT_ENCRYPTION
    )


def manifest_records_sealed(manifest: Optional[Dict[str, Any]]) -> bool:
    """Whether ``manifest`` records its snapshot as sealed. A manifest from
    before snapshots were sealed has no ``snapshot_encryption``."""
    return (
        isinstance(manifest, dict)
        and manifest.get("snapshot_encryption") == SNAPSHOT_ENCRYPTION
    )


async def restore_downloaded_snapshot(
    agent_id: str, content: bytes, dest_path: Path, source: str, *, recorded_sealed: bool
) -> int:
    """Open a downloaded snapshot into ``dest_path`` off the event loop;
    return its size. Raises ``SnapshotCryptoError`` rather than leave a
    partial, unauthenticated or wrong file there.

    ``recorded_sealed`` is the target's answer to "does anything on this host
    say this snapshot was sealed" (see ``manifest_records_sealed``). When it
    does, a plaintext download is refused with
    ``SnapshotUnauthenticatedError``; when nothing does, a plaintext download
    is an upload from before snapshots were sealed and is restored only when
    ``KESTREL_RESTORE_PLAINTEXT_SNAPSHOT`` names its SHA-256. The full table is in
    ``snapshot_crypto``.
    """
    written, sealed = await run_blocking_operation(
        partial(write_restored_snapshot, agent_id, content, dest_path, recorded_sealed=recorded_sealed)
    )
    if not sealed:
        logger.warning(
            "Restored an unencrypted snapshot of %s from %s under %s: it was "
            "uploaded before snapshots were encrypted, and nothing authenticates it",
            agent_id,
            source,
            PLAINTEXT_RESTORE_ENV,
        )
    return written


#: The kinds of sync target this package ships. A target's ``kind`` is the
#: bounded token that may name it across a signal boundary (a target's
#: ``name`` is a URL that carries bucket and prefix, so it may not). The
#: scheduler declares one ``backup_snapshot`` reason code per kind listed
#: here; ``tests/unit/test_backup_snapshot_failed_target.py`` imports every
#: module of this package, subpackages included, and asserts the set equals
#: the kinds every ``SyncTarget`` subclass found there declares, so a new
#: shipped target cannot ship without its code. A kind outside this census
#: reports with the kind-less code rather than being dropped.
SYNC_TARGET_KINDS: frozenset[str] = frozenset(
    {"gcs", "s3", "lighthouse", "sovereign_ipfs"}
)


@dataclass
class SyncResult:
    """Result of a sync operation."""
    success: bool
    target_name: str
    bytes_synced: int
    frames_synced: int
    timestamp: datetime
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    #: The producing target's ``SyncTarget.kind``. Stamped by the sync service
    #: when it collects a snapshot pass, so a consumer that only sees results
    #: (the scheduled backup handler) can still say which kind of target
    #: failed without the URL-shaped ``target_name``.
    kind: str = ""
    #: Whether the service called the target at all. ``False`` only for a
    #: destination a policy denied and for the unchanged-DB placeholder the
    #: change-aware snapshot returns; a target that found its content already
    #: current was attempted and succeeded. Readers must not infer this from
    #: ``metadata["skipped"]``, which the targets also set for that dedup.
    attempted: bool = True


class SyncTarget(ABC):
    """Abstract base class for sync targets."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Target name for logging and identification."""
        ...

    #: A short token naming what kind of destination this is (``"gcs"``,
    #: ``"lighthouse"``); one of ``SYNC_TARGET_KINDS`` for the shipped targets.
    #: Unlike ``name`` it carries no bucket, prefix or agent id, so it is the
    #: only part of a target's identity that may cross a bounded boundary such
    #: as a scheduled task's ``reason_code``. Empty means undeclared: such a
    #: target is reported as failed without its kind.
    kind: str = ""

    #: The storage quota of this target's account as the target last read it,
    #: or ``None`` for a target whose account has no quota it can read. The
    #: sync service persists it and the health check warns when it is near or
    #: over (#3894).
    storage_quota: Optional[StorageQuota] = None

    @property
    def trust_tier(self) -> TrustTier:
        """Trust level of this target. Override in subclasses."""
        return TrustTier.EXPEDIENT

    @abstractmethod
    async def sync_snapshot(self, db_path: Path) -> SyncResult:
        """
        Sync a full database snapshot.

        Args:
            db_path: Path to SQLite database file

        Returns:
            SyncResult with status
        """
        ...

    @abstractmethod
    async def sync_wal(self, wal_path: Path, position: int) -> SyncResult:
        """
        Sync WAL changes from a specific position.

        Args:
            wal_path: Path to WAL file
            position: Byte offset to start from

        Returns:
            SyncResult with status
        """
        ...

    @abstractmethod
    async def get_latest_position(self) -> Optional[int]:
        """
        Get the latest synced WAL position.

        Returns:
            Byte offset of last sync, or None if no previous sync
        """
        ...

    async def health_check(self) -> bool:
        """Check if target is reachable and healthy."""
        return True

    async def prune(self, policy: RetentionPolicy) -> Dict[str, Any]:
        """Apply backup retention after a successful snapshot.

        Targets that cannot enumerate their remote objects should override only
        when they can safely delete. The default no-op keeps older targets
        compatible and makes pruning best-effort.
        """
        return {"deleted": 0, "skipped": True, "reason": "not_supported"}


# ---------------------------------------------------------------------------
# Re-export provider classes for backward compatibility.
#
# All imports below are lazy — the individual provider modules import
# from *this* file (SyncTarget, SyncResult, TrustTier, the snapshot helpers)
# so there is no circular dependency.
# ---------------------------------------------------------------------------

from kestrel_sovereign.storage.sync.s3_target import S3Target  # noqa: E402, F401
from kestrel_sovereign.storage.sync.gcs_target import GCSTarget  # noqa: E402, F401
from kestrel_sovereign.storage.sync.lighthouse_target import LighthouseTarget  # noqa: E402, F401
from kestrel_sovereign.storage.sync.sovereign_ipfs_target import SovereignIPFSTarget  # noqa: E402, F401
from kestrel_sovereign.storage.sync.retention import (  # noqa: E402, F401
    DataClass,
    RetentionItem,
    classify,
    load_retention_policy,
)

__all__ = [
    "TrustTier",
    "TierState",
    "TIER_LABELS",
    "SyncResult",
    "SyncTarget",
    "SnapshotFile",
    "already_uploaded",
    "manifest_records_sealed",
    "restore_downloaded_snapshot",
    "_offloaded_snapshot_bytes",
    "_offloaded_snapshot_file",
    "DataClass",
    "RetentionItem",
    "RetentionPolicy",
    "classify",
    "load_retention_policy",
    "S3Target",
    "GCSTarget",
    "LighthouseTarget",
    "SovereignIPFSTarget",
]
