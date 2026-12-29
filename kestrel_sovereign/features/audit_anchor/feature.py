"""
Audit Trail Anchoring Feature - Cryptographic proof of verifiable history.

Implements Article II Right 3 (Verifiable History) by:
1. Hashing accumulated security audit log entries with SHA-256
2. Storing serialized entries via content-addressable file storage
3. Recording anchors with hash, storage reference, and entry metadata
4. Verifying integrity by re-computing hashes against stored anchors

The security_audit_log table is managed by the SecurityFeature's
PermissionStore (separate SQLite database). This feature reads from
that database and writes anchors to the main agent storage.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign.audit_time import normalize_audit_timestamp
from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.features.audit_anchor.hasher import AuditHasher
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.storage_access import (
    resolve_feature_database,
    resolve_scoped_agent_did,
)

logger = logging.getLogger(__name__)

#: The one statement both anchor reads use, so an anchor and its verification
#: always hash the same columns.
_AUDIT_ROWS_FOR_HASHING = """SELECT id, feature_name, tool_name, action, decision,
                                  user_choice, args_summary, created_at,
                                  grant_key, grant_level, grant_source
                           FROM security_audit_log
                           ORDER BY id ASC"""

#: Columns added after anchors already existed (#4737). A row hashes them only
#: when at least one is set, so a row without a grant hashes exactly as it did
#: before they were added and every older anchor still verifies.
_GRANT_COLUMNS = ("grant_key", "grant_level", "grant_source")


def _hashed_audit_row(row) -> dict:
    """One ``security_audit_log`` row as the audit hasher reads it."""
    entry = dict(row)
    if all(entry[column] is None for column in _GRANT_COLUMNS):
        for column in _GRANT_COLUMNS:
            del entry[column]
    return entry


# Auto-anchor threshold: anchor automatically after this many unanchored entries
AUTO_ANCHOR_THRESHOLD = 50


class AuditAnchorFeature(Feature):
    """
    Audit trail anchoring - cryptographic proof of verifiable history.

    Provides tools to anchor, verify, and check the status of audit trail
    hashes, ensuring the security audit log is tamper-evident.
    """

    @property
    def tool_description(self) -> str:
        return (
            "Audit trail anchoring - cryptographic proof of verifiable history "
            "(Article II Right 3). Anchor audit logs to persistent storage, "
            "verify integrity, and check anchoring status."
        )

    async def initialize(self):
        """Initialize the audit anchor feature by creating the anchors table."""
        logger.info("Initializing AuditAnchorFeature")
        try:
            db = self._get_db()
            if db is None:
                logger.warning(
                    "AuditAnchorFeature: storage.db not available, "
                    "table creation deferred"
                )
                return

            await db.execute("""
                CREATE TABLE IF NOT EXISTS audit_anchors (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT,
                    anchor_hash TEXT NOT NULL,
                    storage_ref TEXT,
                    entries_count INTEGER NOT NULL,
                    first_entry_at TEXT,
                    last_entry_at TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            logger.info("AuditAnchorFeature initialized - audit_anchors table ready")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"AuditAnchorFeature initialization warning: {e}")

    # =========================================================================
    # Tools
    # =========================================================================

    @tool(
        "audit_anchor",
        "Anchor current audit trail to persistent storage",
        category=ToolCategory.SYSTEM,
        command_prefix="!audit-anchor",
    )
    async def anchor_audit(self) -> ToolResult:
        """
        Anchor unanchored audit log entries to persistent storage.

        Computes a SHA-256 hash of all entries since the last anchor,
        stores the serialized entries via content-addressable storage,
        and records the anchor in the audit_anchors table.
        """
        last_anchor_at = await self._get_last_anchor_timestamp()

        entries = await self._get_audit_entries_since(last_anchor_at)
        if not entries:
            return ToolResult.ok(
                confirmation="No new audit entries since last anchor",
                data={"status": "nothing_to_anchor", "message": "No new audit entries since last anchor"},
            )

        # Compute deterministic hash
        anchor_hash = AuditHasher.hash_entries(entries)
        serialized = AuditHasher.serialize_entries(entries)

        # Store serialized entries via file storage
        storage_ref = None
        storage_failed_reason: Optional[str] = None
        try:
            storage_ref = await self.agent.storage.store_file(
                serialized, f"audit_anchor_{anchor_hash[:16]}.json"
            )
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Could not store audit entries to file storage: {e}")
            storage_failed_reason = str(e)
            # Fall back to hash-only anchor (no file storage ref)

        # Determine entry time range. Normalize every source timestamp to
        # canonical UTC ISO-8601 first (F092) — otherwise min()/max() over a mix
        # of space-separated CURRENT_TIMESTAMP strings and ISO stamps picks the
        # wrong boundaries, and the range read back would miss entries.
        timestamps = [
            normalize_audit_timestamp(e.get("created_at") or e.get("timestamp"))
            for e in entries
            if e.get("created_at") or e.get("timestamp")
        ]
        timestamps = [t for t in timestamps if t]
        first_entry_at = min(timestamps) if timestamps else None
        last_entry_at = max(timestamps) if timestamps else None

        # Record anchor in database
        anchor_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        agent_id = self._scope_did()

        db = self._get_db()
        if db is not None:
            try:
                await db.execute(
                    """INSERT INTO audit_anchors
                       (id, agent_id, anchor_hash, storage_ref, entries_count,
                        first_entry_at, last_entry_at, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (anchor_id, agent_id, anchor_hash, storage_ref,
                     len(entries), first_entry_at, last_entry_at, now),
                )
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.error(f"Failed to record anchor: {e}")
                return ToolResult.failed(
                    f"Failed to record anchor: {e}",
                    data={"status": "error", "message": f"Failed to record anchor: {e}"},
                )

        # Store as graph node if graph storage is available
        try:
            from kestrel_sovereign.storage import GraphNode
            node = GraphNode(
                node_id=f"audit_anchor_{anchor_id}",
                node_type="audit_anchor",
                label=f"Audit Anchor ({len(entries)} entries)",
                properties={
                    "anchor_hash": anchor_hash,
                    "storage_ref": storage_ref,
                    "entries_count": len(entries),
                    "first_entry_at": first_entry_at,
                    "last_entry_at": last_entry_at,
                    "created_at": now,
                },
            )
            await self.agent.storage.add_node(node)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.debug(f"Could not store anchor as graph node: {e}")

        result = {
            "status": "anchored",
            "anchor_id": anchor_id,
            "anchor_hash": anchor_hash,
            "entries_count": len(entries),
            "storage_ref": storage_ref,
            "first_entry_at": first_entry_at,
            "last_entry_at": last_entry_at,
            "created_at": now,
        }
        logger.info(
            f"Audit trail anchored: {len(entries)} entries, hash={anchor_hash[:16]}..."
        )

        # Honesty: when file-storage attached but failed, the anchor
        # still exists (hash recorded in audit_anchors) but the
        # serialized entries are NOT recoverable from storage_ref.
        # Surface as PARTIAL so the agent must speak that the
        # tamper-proof archival did not fully complete.
        if storage_failed_reason is not None:
            result["storage_failed_reason"] = storage_failed_reason
            return ToolResult.partial(
                confirmation=(
                    f"Anchored {len(entries)} entries (hash={anchor_hash[:16]}…)"
                ),
                error=(
                    f"file storage failed ({storage_failed_reason!r}); "
                    "the anchor row exists with hash + metadata, but the "
                    "serialized entries are not retrievable from "
                    "storage_ref. Verify-only path still works; "
                    "fully-restore path is broken for this anchor."
                ),
                data=result,
            )

        return ToolResult.ok(
            confirmation=(
                f"Anchored {len(entries)} entries (hash={anchor_hash[:16]}…, "
                f"storage_ref={storage_ref})"
            ),
            data=result,
        )

    @tool(
        "audit_verify",
        "Verify audit trail integrity against anchors",
        category=ToolCategory.SYSTEM,
        command_prefix="!audit-verify",
    )
    async def verify_audit(self) -> ToolResult:
        """
        Verify audit trail integrity by re-computing hashes for each anchor.

        For each anchor in audit_anchors, queries the original entries in
        that time range, re-computes the SHA-256 hash, and compares it
        to the stored anchor_hash. Reports pass/fail per anchor.
        """
        anchors = await self._get_all_anchors()
        if not anchors:
            return ToolResult.ok(
                confirmation="No anchors found. Run !audit-anchor first.",
                data={
                    "status": "no_anchors",
                    "message": "No anchors found. Run !audit-anchor first.",
                },
            )

        results = []
        all_passed = True

        for anchor in anchors:
            anchor_id = anchor["id"]
            stored_hash = anchor["anchor_hash"]
            first_at = anchor.get("first_entry_at")
            last_at = anchor.get("last_entry_at")

            # Get entries in this anchor's time range (normalized selection).
            entries = await self._get_audit_entries_range(first_at, last_at)
            computed_hash = AuditHasher.hash_entries(entries) if entries else None
            passed = computed_hash is not None and computed_hash == stored_hash

            # Legacy fallback (#2146): an anchor created before F092 stored RAW
            # min/max boundaries and hashed the set a RAW-string range selected.
            # Normalizing those boundaries can shift/invert the set and falsely
            # fail. Re-select with the legacy raw comparison; a genuine anchor
            # verifies against the exact set it hashed, a tampered log matches
            # neither selection.
            if not passed:
                legacy_entries = await self._get_audit_entries_range(
                    first_at, last_at, raw=True
                )
                if legacy_entries:
                    legacy_hash = AuditHasher.hash_entries(legacy_entries)
                    if legacy_hash == stored_hash:
                        entries = legacy_entries
                        computed_hash = legacy_hash
                        passed = True

            if not entries:
                results.append({
                    "anchor_id": anchor_id,
                    "status": "warning",
                    "message": "No entries found for time range - entries may have been deleted",
                    "stored_hash": stored_hash,
                })
                all_passed = False
                continue

            if not passed:
                all_passed = False

            results.append({
                "anchor_id": anchor_id,
                "status": "pass" if passed else "FAIL",
                "stored_hash": stored_hash,
                "computed_hash": computed_hash,
                "entries_count": len(entries),
                "match": passed,
            })

        passed_count = sum(
            1 for r in results
            if r.get("match", False) or r.get("status") == "pass"
        )
        failed_count = sum(1 for r in results if r.get("status") == "FAIL")
        warnings_count = sum(1 for r in results if r.get("status") == "warning")

        data = {
            "status": "verified" if all_passed else "integrity_failure",
            "total_anchors": len(anchors),
            "passed": passed_count,
            "failed": failed_count,
            "warnings": warnings_count,
            "details": results,
        }

        # Honesty: integrity failure is the headline finding; the LLM
        # must not narrate "audit verified" off a result where any
        # anchor's hash diverged. ERROR routes the failure summary
        # into the agent's ear.
        if not all_passed:
            return ToolResult.failed(
                f"Audit integrity check failed: {failed_count} hash mismatch(es), "
                f"{warnings_count} warning(s) across {len(anchors)} anchor(s)",
                data=data,
            )
        return ToolResult.ok(
            confirmation=f"Audit verified: {passed_count}/{len(anchors)} anchors passed",
            data=data,
        )

    @tool(
        "audit_anchor_status",
        "Check audit anchoring status",
        category=ToolCategory.SYSTEM,
        command_prefix="!audit-status",
    )
    async def anchor_status(self) -> ToolResult:
        """
        Check the current state of audit trail anchoring.
        """
        last_anchor_at = await self._get_last_anchor_timestamp()
        total_anchors = await self._count_anchors()
        entries_since = await self._get_audit_entries_since(last_anchor_at)
        entries_since_count = len(entries_since) if entries_since else 0

        data = {
            "last_anchor_at": last_anchor_at,
            "total_anchors": total_anchors,
            "entries_since_last": entries_since_count,
            "auto_anchor_threshold": AUTO_ANCHOR_THRESHOLD,
        }

        # Honesty: when unanchored entries exceed the auto-anchor
        # threshold, surface as PARTIAL — the read of state succeeded,
        # but the audit trail is currently in a state that warrants
        # action. The agent must speak that the threshold is exceeded
        # rather than narrate "audit-anchor status nominal".
        if entries_since_count >= AUTO_ANCHOR_THRESHOLD:
            return ToolResult.partial(
                confirmation=(
                    f"audit anchor status: {total_anchors} anchor(s); "
                    f"{entries_since_count} entries since last anchor"
                ),
                error=(
                    f"{entries_since_count} unanchored entries exceeds "
                    f"auto-anchor threshold ({AUTO_ANCHOR_THRESHOLD}); "
                    "run !audit-anchor to anchor the backlog"
                ),
                data=data,
            )
        return ToolResult.ok(
            confirmation=(
                f"audit anchor status: {total_anchors} anchor(s), "
                f"{entries_since_count} unanchored entries"
            ),
            data=data,
        )

    # =========================================================================
    # Lifecycle hooks
    # =========================================================================

    async def on_audit_complete(self, audit_result: dict):
        """
        Called after a constitution audit completes. Auto-anchors if
        the number of unanchored entries exceeds AUTO_ANCHOR_THRESHOLD.

        Args:
            audit_result: Dict with is_valid and message from the audit.
        """
        try:
            last_anchor_at = await self._get_last_anchor_timestamp()
            entries = await self._get_audit_entries_since(last_anchor_at)
            count = len(entries) if entries else 0

            if count >= AUTO_ANCHOR_THRESHOLD:
                logger.info(
                    f"Auto-anchoring: {count} unanchored entries "
                    f"(threshold={AUTO_ANCHOR_THRESHOLD})"
                )
                result = await self.anchor_audit()
                # anchor_audit returns ToolResult; the legacy
                # {"status": ...} dict lives under .data.
                status = (result.data or {}).get("status") if result.data else None
                logger.info(f"Auto-anchor result: {status}")
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Auto-anchor failed: {e}")

    # =========================================================================
    # Internal helpers
    # =========================================================================

    def _get_db(self):
        """Get the main AsyncDatabase instance, or None if unavailable."""
        return resolve_feature_database(self.agent)

    def _scope_did(self) -> str:
        """The identity every ``audit_anchors`` row of this agent is written and read under.

        ``audit_anchors`` lives in the main agent storage, which is one table
        per *database*: per agent on SQLite, per host on shared PostgreSQL.
        The audit entries it hashes stay per-agent either way (the
        PermissionStore and destructive-audit files), so an unscoped anchor
        read mixes another agent's anchors with this agent's log: a foreign
        newer anchor makes this agent skip its own unanchored entries, status
        counts the fleet, and verify checks a foreign hash against the local
        entries and reports a false integrity failure (#3230).

        The identity is the runtime-bound DID, never a tool argument. An agent
        without a usable DID refuses (the shared guard,
        ``resolve_scoped_agent_did``) rather than falls back to an unscoped
        read, and the helpers below resolve it *outside* their catch-all
        ``except`` so the refusal cannot be swallowed into "no anchors yet" —
        which would re-anchor everything. The write uses the same door so no
        row can be minted that no agent can read back.

        Rows whose ``agent_id`` is NULL cannot be attributed and are excluded
        from every read. That is the conservative side for an audit trail:
        an unattributable anchor must not suppress anchoring (a duplicate
        anchor is still a valid hash over its entries) and must not be
        verified against this log (a foreign hash is a guaranteed false
        failure). No writer of this table has ever left the column NULL.
        """
        return resolve_scoped_agent_did(self.agent)

    def _get_permission_store(self):
        """
        Get the SecurityFeature's PermissionStore for querying the audit log.

        The security_audit_log table lives in the PermissionStore's database,
        which is separate from the main agent storage.

        Returns:
            PermissionStore instance or None if SecurityFeature not available.
        """
        try:
            features = getattr(self.agent, "features", {})
            for feature in features.values():
                if type(feature).__name__ == "SecurityFeature":
                    return getattr(feature, "permission_store", None)
        except Exception:
            pass
        return None

    async def _get_audit_entries_since(
        self, since: Optional[str]
    ) -> list:
        """
        Get audit log entries since a given timestamp.

        Queries the security_audit_log table in the PermissionStore's database.

        Args:
            since: ISO timestamp string, or None for all entries.

        Returns:
            List of entry dicts.
        """
        entries = []

        # Compare on NORMALIZED timestamps in Python (F092), not a SQL string
        # range — rows may mix space/naive/offset formats. Raw created_at is kept
        # so the anchor hash is unchanged.
        since_norm = normalize_audit_timestamp(since)

        permission_store = self._get_permission_store()
        if permission_store is not None:
            import aiosqlite

            try:
                async with aiosqlite.connect(permission_store.db_path) as db:
                    db.row_factory = aiosqlite.Row
                    cursor = await db.execute(
                        _AUDIT_ROWS_FOR_HASHING
                    )
                    rows = await cursor.fetchall()
                    for row in rows:
                        ts = normalize_audit_timestamp(row["created_at"])
                        # Skip a row with no orderable timestamp (NULL/empty
                        # created_at). It can't be range-verified: verify's
                        # _in_range excludes an empty-ts row whenever the anchor
                        # has boundaries, so anchoring (hashing) it here would
                        # produce a set verify can never reproduce → a false
                        # integrity failure (P9). Exclude it from BOTH sides.
                        if not ts:
                            continue
                        if since_norm and ts <= since_norm:
                            continue
                        entries.append(_hashed_audit_row(row))
            except Exception as e:
                logger.warning(f"Could not read audit log entries: {e}")

        entries.extend(
            await self._get_destructive_audit_entries_since(since_norm or None)
        )
        return entries

    async def _get_audit_entries_range(
        self, first_at: Optional[str], last_at: Optional[str], *, raw: bool = False
    ) -> list:
        """
        Get audit log entries within a time range (inclusive).

        Args:
            first_at: Start timestamp (inclusive).
            last_at: End timestamp (inclusive).
            raw: When True, reproduce the LEGACY pre-#2146 selection — a raw
                string boundary comparison against the stored (possibly raw
                min/max) boundaries. Anchors created before F092 stored
                ``first_entry_at``/``last_entry_at`` as the RAW min/max over
                mixed-format timestamps, and were verified with a raw
                ``created_at >= ? AND <= ?`` range. Normalizing those raw
                boundaries can shift (even invert) the selected set and thus the
                hash, falsely failing a legitimate old anchor. verify_audit tries
                the normalized selection first, then falls back to raw=True so an
                old anchor still verifies against the exact set it hashed. A
                tampered log matches neither. (#2146 regression fix.)

        Returns:
            List of entry dicts.
        """
        entries = []

        # Normalized boundaries (F092): security_audit_log rows can be a mix of
        # space-separated CURRENT_TIMESTAMP, naive-ISO, and offset-bearing ISO,
        # and a raw string range silently drops rows whose format differs from
        # the boundary's. The row's RAW created_at is kept in the returned dict
        # so the anchor hash stays byte-identical.
        first_norm = normalize_audit_timestamp(first_at)
        last_norm = normalize_audit_timestamp(last_at)

        if raw:
            def _in_range(raw_ts) -> bool:
                # Legacy raw-string comparison against the raw stored boundaries.
                if raw_ts is None or raw_ts == "":
                    return not (first_at or last_at)
                if first_at and raw_ts < first_at:
                    return False
                if last_at and raw_ts > last_at:
                    return False
                return True
            destr_first, destr_last = first_at, last_at
        else:
            def _in_range(raw_ts) -> bool:
                ts = normalize_audit_timestamp(raw_ts)
                if not ts:
                    return not (first_norm or last_norm)
                if first_norm and ts < first_norm:
                    return False
                if last_norm and ts > last_norm:
                    return False
                return True
            # Destructive rows are canonical ISO already; pass canonical
            # boundaries so an old naive/space boundary still matches them.
            destr_first, destr_last = first_norm or None, last_norm or None

        permission_store = self._get_permission_store()
        if permission_store is not None:
            import aiosqlite
            try:
                async with aiosqlite.connect(permission_store.db_path) as db:
                    db.row_factory = aiosqlite.Row
                    cursor = await db.execute(
                        _AUDIT_ROWS_FOR_HASHING
                    )
                    rows = await cursor.fetchall()
                    entries.extend(
                        _hashed_audit_row(row) for row in rows if _in_range(row["created_at"])
                    )
            except Exception as e:
                logger.warning(f"Could not read audit log entries for range: {e}")

        entries.extend(
            await self._get_destructive_audit_entries_range(destr_first, destr_last)
        )
        return entries

    def _get_destructive_audit_db_path(self) -> Optional[str]:
        from pathlib import Path

        audit = getattr(getattr(self.agent, "storage", None), "destructive_audit", None)
        path = getattr(audit, "db_path", None)
        if not isinstance(path, (str, Path)):
            return None
        return str(path) if path else None

    async def _get_destructive_audit_entries_since(
        self, since: Optional[str]
    ) -> list:
        path = self._get_destructive_audit_db_path()
        if not path:
            return []
        try:
            import aiosqlite
            async with aiosqlite.connect(path) as db:
                db.row_factory = aiosqlite.Row
                if since:
                    cursor = await db.execute(
                        """SELECT id, timestamp, agent_id, caller_identity,
                                  operation_type, row_count, pre_operation_hash,
                                  snapshot_reference, scope, reason, request_id,
                                  session_id, approval_id, anchor_status
                           FROM destructive_audit_log
                           WHERE timestamp > ?
                           ORDER BY timestamp ASC""",
                        (since,),
                    )
                else:
                    cursor = await db.execute(
                        """SELECT id, timestamp, agent_id, caller_identity,
                                  operation_type, row_count, pre_operation_hash,
                                  snapshot_reference, scope, reason, request_id,
                                  session_id, approval_id, anchor_status
                           FROM destructive_audit_log
                           ORDER BY timestamp ASC"""
                    )
                rows = await cursor.fetchall()
                return [
                    {
                        "audit_source": "destructive_audit_log",
                        "created_at": row["timestamp"],
                        **dict(row),
                    }
                    for row in rows
                ]
        except Exception as e:
            logger.warning(f"Could not read destructive audit entries: {e}")
            return []

    async def _get_destructive_audit_entries_range(
        self, first_at: Optional[str], last_at: Optional[str]
    ) -> list:
        path = self._get_destructive_audit_db_path()
        if not path:
            return []
        try:
            import aiosqlite
            async with aiosqlite.connect(path) as db:
                db.row_factory = aiosqlite.Row
                if first_at and last_at:
                    cursor = await db.execute(
                        """SELECT id, timestamp, agent_id, caller_identity,
                                  operation_type, row_count, pre_operation_hash,
                                  snapshot_reference, scope, reason, request_id,
                                  session_id, approval_id, anchor_status
                           FROM destructive_audit_log
                           WHERE timestamp >= ? AND timestamp <= ?
                           ORDER BY timestamp ASC""",
                        (first_at, last_at),
                    )
                else:
                    cursor = await db.execute(
                        """SELECT id, timestamp, agent_id, caller_identity,
                                  operation_type, row_count, pre_operation_hash,
                                  snapshot_reference, scope, reason, request_id,
                                  session_id, approval_id, anchor_status
                           FROM destructive_audit_log
                           ORDER BY timestamp ASC"""
                    )
                rows = await cursor.fetchall()
                return [
                    {
                        "audit_source": "destructive_audit_log",
                        "created_at": row["timestamp"],
                        **dict(row),
                    }
                    for row in rows
                ]
        except Exception as e:
            logger.warning(f"Could not read destructive audit entries for range: {e}")
            return []

    async def _get_last_anchor_timestamp(self) -> Optional[str]:
        """Get the last_entry_at of this agent's most recent anchor, or None."""
        db = self._get_db()
        if db is None:
            return None
        scope_did = self._scope_did()

        try:
            # Check if table exists first
            exists = await db.table_exists("audit_anchors")
            if not exists:
                return None

            row = await db.fetchone(
                """SELECT last_entry_at FROM audit_anchors
                   WHERE agent_id = ?
                   ORDER BY created_at DESC LIMIT 1""",
                (scope_did,),
            )
            return row[0] if row else None
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.debug(f"Could not get last anchor timestamp: {e}")
            return None

    async def _count_anchors(self) -> int:
        """Count this agent's anchors."""
        db = self._get_db()
        if db is None:
            return 0
        scope_did = self._scope_did()

        try:
            exists = await db.table_exists("audit_anchors")
            if not exists:
                return 0

            val = await db.fetchval(
                "SELECT COUNT(*) FROM audit_anchors WHERE agent_id = ?",
                (scope_did,),
            )
            return val or 0
        except Exception as error:
            if is_execution_control_error(error):
                raise
            return 0

    async def _get_all_anchors(self) -> list:
        """Get this agent's anchors ordered by creation time."""
        db = self._get_db()
        if db is None:
            return []
        scope_did = self._scope_did()

        try:
            exists = await db.table_exists("audit_anchors")
            if not exists:
                return []

            rows = await db.fetchall(
                """SELECT id, agent_id, anchor_hash, storage_ref,
                          entries_count, first_entry_at, last_entry_at, created_at
                   FROM audit_anchors
                   WHERE agent_id = ?
                   ORDER BY created_at ASC""",
                (scope_did,),
            )
            columns = [
                "id", "agent_id", "anchor_hash", "storage_ref",
                "entries_count", "first_entry_at", "last_entry_at", "created_at",
            ]
            return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Could not retrieve anchors: {e}")
            return []
