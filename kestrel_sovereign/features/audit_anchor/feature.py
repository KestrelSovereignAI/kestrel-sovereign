"""
Audit Trail Anchoring Feature - Cryptographic proof of verifiable history.

Implements Article II Right 3 (Verifiable History) by:
1. Hashing accumulated security audit log entries with SHA-256
2. Archiving serialized entries under the same authority as the log
3. Recording anchors with hash, storage reference, and entry metadata
4. Verifying integrity by re-computing hashes against stored anchors

SecurityFeature's PermissionStore supplies the owner's audit entries.
Anchors are written to the main agent storage under that same owner.
"""

import logging
import sqlite3
import uuid
from datetime import UTC, datetime

from kestrel_sdk.security.encryption import decrypt, encrypt
from kestrel_sdk.security.exceptions import DecryptionError, MasterKeyNotConfiguredError
from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign.audit_time import normalize_audit_timestamp
from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCommitOutcomeError,
    is_execution_control_error,
)
from kestrel_sovereign.features.audit_anchor.hasher import AuditHasher
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.storage_access import (
    resolve_audit_binding,
    resolve_feature_database,
    resolve_scoped_agent_did,
)
from kestrel_sovereign.kestrel_config.constants import MAX_FILE_SIZE

logger = logging.getLogger(__name__)

# Auto-anchor threshold: anchor automatically after this many unanchored entries
AUTO_ANCHOR_THRESHOLD = 50

_INSERT_ANCHOR = """INSERT INTO audit_anchors
    (id, agent_id, anchor_hash, storage_ref, entries_count,
     first_entry_at, last_entry_at, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)"""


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
        from kestrel_sovereign.features.security.permissions import PermissionStore

        hosted = PermissionStore.requires_host_scope(self.agent)
        try:
            db = self._get_db()
            if db is None:
                logger.warning(
                    "AuditAnchorFeature: storage.db not available, "
                    "table creation deferred"
                )
                return

            if hosted:
                await self._initialize_hosted_schema(db)
            else:
                await self._create_tables(db, hosted=False)
            logger.info("AuditAnchorFeature initialized - audit_anchors table ready")
        except Exception as e:
            if hosted or is_execution_control_error(e):
                raise
            logger.warning(f"AuditAnchorFeature initialization warning: {e}")

    async def _initialize_hosted_schema(self, db) -> None:
        from kestrel_sovereign.features.security.permission_storage import (
            lock_permission_schema,
        )

        async with db.transaction():
            # SQLite already serializes DDL writes.
            if db.backend_type == "postgres":
                await lock_permission_schema(db)
            await self._create_tables(db, hosted=True)

    @staticmethod
    async def _create_tables(db, *, hosted: bool) -> None:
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
        if hosted:
            # A DID survives an owner transfer. The ordinary files and graph
            # belong to that DID and must never contain hosted audit data.
            await db.execute("""
                CREATE TABLE IF NOT EXISTS hosted_audit_archives (
                    owner_scope TEXT NOT NULL,
                    anchor_id TEXT NOT NULL REFERENCES audit_anchors(id)
                        ON DELETE CASCADE,
                    ciphertext BYTEA NOT NULL,
                    PRIMARY KEY (owner_scope, anchor_id)
                )
            """)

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
        stores the serialized entries under the authority that owns them,
        and records the anchor in the audit_anchors table.
        """
        store, agent_id = self._audit_binding()
        hosted = store is not None and store.owner_scope is not None
        if hosted and not store.allows_raw_audit():
            return ToolResult.failed("Current privacy mode prevents audit archival")
        last_anchor_at = await self._get_last_anchor_timestamp()

        entries = await self._get_audit_entries_since(last_anchor_at)
        if hosted:
            self._require_hosted_archive(store)
        if not entries:
            return ToolResult.ok(
                confirmation="No new audit entries since last anchor",
                data={"status": "nothing_to_anchor", "message": "No new audit entries since last anchor"},
            )

        serialized = AuditHasher.serialize_entries(entries)
        pending = 0
        if hosted and len(serialized) > MAX_FILE_SIZE:
            total = len(entries)
            entries = self._archive_prefix(entries, MAX_FILE_SIZE)
            if not entries:
                return ToolResult.failed(
                    "A single audit timestamp group exceeds the archive limit. "
                    "No entries were skipped."
                )
            pending = total - len(entries)
            serialized = AuditHasher.serialize_entries(entries)
        anchor_hash = AuditHasher.hash_entries(entries)

        anchor_id = str(uuid.uuid4())
        storage_ref = f"hosted-audit:{anchor_id}" if hosted else None
        storage_failed_reason: str | None = None
        if not hosted:
            try:
                storage_ref = await self.agent.storage.store_file(
                    serialized, f"audit_anchor_{anchor_hash[:16]}.json"
                )
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.warning(f"Could not store audit entries to file storage: {e}")
                storage_failed_reason = str(e)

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
        now = datetime.now(UTC).isoformat()
        metadata = (
            anchor_id, agent_id, anchor_hash, storage_ref,
            len(entries), first_entry_at, last_entry_at, now,
        )
        db = self._get_db()
        if db is None:
            return ToolResult.failed("Audit anchor database unavailable")
        try:
            if hosted:
                await self._record_hosted_anchor(db, store, metadata, serialized)
            else:
                await db.execute(_INSERT_ANCHOR, metadata)
        except Exception as e:
            if is_execution_control_error(e):
                raise
            # A database error may include row content. Do not echo it.
            reason = f"Failed to record anchor ({type(e).__name__})"
            logger.error(reason)
            return ToolResult.failed(reason, data={"status": "error", "message": reason})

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
        if not hosted:
            try:
                from kestrel_sovereign.storage import GraphNode
                await self.agent.storage.add_node(GraphNode(
                    node_id=f"audit_anchor_{anchor_id}",
                    node_type="audit_anchor",
                    label=f"Audit Anchor ({len(entries)} entries)",
                    properties={
                        key: value for key, value in result.items()
                        if key not in {"status", "anchor_id"}
                    },
                ))
            except Exception as e:
                if is_execution_control_error(e):
                    raise
                logger.debug(f"Could not store anchor as graph node: {e}")
        logger.info(
            f"Audit trail anchored: {len(entries)} entries, hash={anchor_hash[:16]}..."
        )

        if pending:
            result["entries_remaining"] = pending
            return ToolResult.partial(
                confirmation=f"Anchored {len(entries)} entries",
                error=f"{pending} entries remain. Run audit_anchor again to continue.",
                data=result,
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
        store, _ = self._audit_binding()
        hosted = store is not None and store.owner_scope is not None
        if hosted and not store.allows_raw_audit():
            return ToolResult.failed("Current privacy mode prevents audit verification")
        anchors = await self._get_all_anchors()
        if hosted:
            self._require_hosted_archive(store)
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
        unreadable = 0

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

            if hosted and passed:
                try:
                    archive = await self._read_hosted_archive(anchor["storage_ref"])
                except (MasterKeyNotConfiguredError, DecryptionError) as error:
                    if is_execution_control_error(error):
                        raise
                    self._require_hosted_archive(store)
                    if isinstance(error, MasterKeyNotConfiguredError):
                        reason = "Audit verification unavailable. The data key is not configured."
                        return ToolResult.failed(reason, data={"status": "error", "message": reason})
                    # A changed key and damaged ciphertext are indistinguishable.
                    # Neither demonstrates that the live audit rows changed.
                    unreadable += 1
                    archive = None
                passed = (
                    anchor["storage_ref"] == f"hosted-audit:{anchor_id}"
                    and anchor["entries_count"] == len(entries)
                    and archive == AuditHasher.serialize_entries(entries)
                )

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

        if hosted:
            self._require_hosted_archive(store)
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
            archive_error = (
                f"{unreadable} unreadable archive(s) (check the data key and archive integrity), "
                if unreadable else ""
            )
            return ToolResult.failed(
                f"Audit integrity check failed: {failed_count - unreadable} anchor mismatch(es), "
                f"{archive_error}"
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
        entries_since_count = await self._count_entries_since(last_anchor_at)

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
            count = await self._count_entries_since(last_anchor_at)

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

    def _audit_binding(self):
        """Resolve before SQL error handling so a missing owner never looks
        like an empty log. Both the anchor cursor and the log it summarizes
        must belong to this runtime, including on shared PostgreSQL (#3230).
        """
        return resolve_audit_binding(self.agent, resolve_scoped_agent_did(self.agent))

    async def _count_entries_since(self, since: str | None) -> int:
        """Hosted counts never require reading decision or argument contents."""
        store, _ = self._audit_binding()
        if store is not None and store.owner_scope is not None:
            count = await store.audit_row_count(since)
            store.require_owner(self.agent)
            return count
        return len(await self._get_audit_entries_since(since))

    def _require_hosted_archive(self, store) -> None:
        if store is None or store.owner_scope is None:
            raise ExecutionAuthorityError("Hosted audit archive requires owner custody")
        store.require_owner(self.agent)
        if not store.allows_raw_audit():
            raise ExecutionAuthorityError("Current privacy mode prevents raw audit access")

    @staticmethod
    def _archive_prefix(entries: list, limit: int) -> list:
        """Fit complete UTC timestamp groups. Verification uses an inclusive range."""
        def stamp(row):
            return normalize_audit_timestamp(row.get("created_at") or row.get("timestamp"))

        ordered = sorted(entries, key=stamp)
        # Sizes use the canonical JSON serializer. Each row adds its own bytes
        # and one separator, except that the first needs no leading comma.
        used = 1
        group_start = 0
        previous = None
        for index, row in enumerate(ordered):
            current = stamp(row)
            if current != previous:
                group_start, previous = index, current
            used += len(AuditHasher.serialize_entries([row])) - 1
            if used > limit:
                return ordered[:group_start]
        return ordered

    async def _record_hosted_anchor(self, db, store, metadata, serialized: bytes):
        """Commit the encrypted archive and its cursor together, or neither."""
        self._require_hosted_archive(store)
        if db.owns_open_transaction is not False:
            raise RuntimeError("Audit archives require their own commit boundary")
        if len(serialized) > MAX_FILE_SIZE:
            raise ValueError("Audit archive exceeds the file size limit")
        scope = store.owner_scope
        from kestrel_sovereign.storage.privacy_wrapper import (
            require_durable_persistence_gate,
        )

        ciphertext = encrypt(scope, "backup", serialized)
        async with require_durable_persistence_gate(self.agent).shared(), db.transaction():
            self._require_hosted_archive(store)
            await db.execute(_INSERT_ANCHOR, metadata)
            self._require_hosted_archive(store)
            await db.execute(
                """INSERT INTO hosted_audit_archives (owner_scope, anchor_id, ciphertext)
                   VALUES (?, ?, ?)""",
                (scope, metadata[0], ciphertext),
            )
            self._require_hosted_archive(store)
        try:
            self._require_hosted_archive(store)
        except ExecutionAuthorityError as error:
            # Commit succeeded before the mode switch. Do not advise a retry.
            raise ExecutionCommitOutcomeError("committed") from error

    async def _read_hosted_archive(self, storage_ref: str) -> bytes | None:
        """An opaque reference never supplies the owner's authority."""
        store, scope = self._audit_binding()
        self._require_hosted_archive(store)
        if not storage_ref or not storage_ref.startswith("hosted-audit:"):
            return None
        ciphertext = await self._get_db().fetchval(
            """SELECT ciphertext FROM hosted_audit_archives
               WHERE owner_scope = ? AND anchor_id = ?""",
            (scope, storage_ref.removeprefix("hosted-audit:")),
        )
        self._require_hosted_archive(store)
        if ciphertext is None:
            return None
        return decrypt(scope, "backup", ciphertext)

    async def _get_audit_entries_since(
        self, since: str | None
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

        permission_store, _ = self._audit_binding()
        if permission_store is not None:
            for row in await permission_store.audit_rows_for_anchor():
                ts = normalize_audit_timestamp(row["created_at"])
                # Exclude NULL/empty timestamps on both sides. They cannot
                # be range-verified against a bounded anchor (#2146/P9).
                if ts and (not since_norm or ts > since_norm):
                    entries.append(row)

        entries.extend(
            await self._get_destructive_audit_entries_since(since_norm or None)
        )
        if permission_store is not None and permission_store.owner_scope is not None:
            self._require_hosted_archive(permission_store)
        return entries

    async def _get_audit_entries_range(
        self, first_at: str | None, last_at: str | None, *, raw: bool = False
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
                return not (last_at and raw_ts > last_at)
            destr_first, destr_last = first_at, last_at
        else:
            def _in_range(raw_ts) -> bool:
                ts = normalize_audit_timestamp(raw_ts)
                if not ts:
                    return not (first_norm or last_norm)
                if first_norm and ts < first_norm:
                    return False
                return not (last_norm and ts > last_norm)
            # Destructive rows are canonical ISO already; pass canonical
            # boundaries so an old naive/space boundary still matches them.
            destr_first, destr_last = first_norm or None, last_norm or None

        permission_store, _ = self._audit_binding()
        if permission_store is not None:
            rows = await permission_store.audit_rows_for_anchor()
            entries.extend(row for row in rows if _in_range(row["created_at"]))

        entries.extend(
            await self._get_destructive_audit_entries_range(destr_first, destr_last)
        )
        if permission_store is not None and permission_store.owner_scope is not None:
            self._require_hosted_archive(permission_store)
        return entries

    def _destructive_audit_uri(self) -> str | None:
        from pathlib import Path

        from kestrel_sovereign.features.security.permissions import PermissionStore

        # AsyncStorage creates this companion log only for local SQLite.
        # A hosted agent must never follow a stray local path.
        if PermissionStore.requires_host_scope(self.agent):
            return None
        audit = getattr(getattr(self.agent, "storage", None), "destructive_audit", None)
        path = getattr(audit, "db_path", None)
        if not isinstance(path, (str, Path)):
            return None
        return Path(path).resolve().as_uri() + "?mode=ro" if path else None

    async def _get_destructive_audit_entries_since(
        self, since: str | None
    ) -> list:
        uri = self._destructive_audit_uri()
        if not uri:
            return []
        try:
            import aiosqlite
            async with aiosqlite.connect(uri, uri=True) as db:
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
        except (sqlite3.Error, OSError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Could not read destructive audit entries: {e}")
            return []

    async def _get_destructive_audit_entries_range(
        self, first_at: str | None, last_at: str | None
    ) -> list:
        uri = self._destructive_audit_uri()
        if not uri:
            return []
        try:
            import aiosqlite
            async with aiosqlite.connect(uri, uri=True) as db:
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
        except (sqlite3.Error, OSError) as e:
            if is_execution_control_error(e):
                raise
            logger.warning(f"Could not read destructive audit entries for range: {e}")
            return []

    async def _get_last_anchor_timestamp(self) -> str | None:
        """Get the last_entry_at of this agent's most recent anchor, or None."""
        db = self._get_db()
        if db is None:
            return None
        store, owner_scope = self._audit_binding()
        hosted = store is not None and store.owner_scope is not None

        try:
            # Standalone can inspect an older schema. A hosted cursor must
            # never restart silently if the relation or its authority is lost.
            if not hosted and not await db.table_exists("audit_anchors"):
                return None

            row = await db.fetchone(
                """SELECT last_entry_at FROM audit_anchors
                   WHERE agent_id = ?
                   ORDER BY created_at DESC LIMIT 1""",
                (owner_scope,),
            )
            return row[0] if row else None
        except Exception as e:
            if hosted or is_execution_control_error(e):
                raise
            logger.debug(f"Could not get last anchor timestamp: {e}")
            return None

    async def _count_anchors(self) -> int:
        """Count this agent's anchors."""
        db = self._get_db()
        if db is None:
            return 0
        store, owner_scope = self._audit_binding()
        hosted = store is not None and store.owner_scope is not None

        try:
            if not hosted and not await db.table_exists("audit_anchors"):
                return 0

            val = await db.fetchval(
                "SELECT COUNT(*) FROM audit_anchors WHERE agent_id = ?",
                (owner_scope,),
            )
            return val or 0
        except Exception as error:
            if hosted or is_execution_control_error(error):
                raise
            return 0

    async def _get_all_anchors(self) -> list:
        """Get this agent's anchors ordered by creation time."""
        db = self._get_db()
        if db is None:
            return []
        store, owner_scope = self._audit_binding()
        hosted = store is not None and store.owner_scope is not None

        try:
            if not hosted and not await db.table_exists("audit_anchors"):
                return []

            rows = await db.fetchall(
                """SELECT id, agent_id, anchor_hash, storage_ref,
                          entries_count, first_entry_at, last_entry_at, created_at
                   FROM audit_anchors
                   WHERE agent_id = ?
                   ORDER BY created_at ASC""",
                (owner_scope,),
            )
            columns = [
                "id", "agent_id", "anchor_hash", "storage_ref",
                "entries_count", "first_entry_at", "last_entry_at", "created_at",
            ]
            return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            if hosted or is_execution_control_error(e):
                raise
            logger.warning(f"Could not retrieve anchors: {e}")
            return []
