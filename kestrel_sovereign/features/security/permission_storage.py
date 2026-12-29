"""Storage boundary for the security feature.

A hosted store borrows the agent's fenced database. All DML, including
maintenance and audit reads, goes through owner-bound relations. Standalone
agents keep the original SQLite relations and raw timestamp bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite
from kestrel_sdk.storage.database import TransactionError

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCustody,
    ProcessRuntimeExecutionFence,
    execution_commit_outcome,
    is_execution_control_error,
)
from kestrel_sovereign.features.storage_access import (
    resolve_feature_database,
    resolve_scoped_agent_did,
)
from kestrel_sovereign.security.host_authority import HostAuthorityError


async def lock_permission_schema(db: Any) -> None:
    """Serialize first-use DDL for hosted policy and audit tables in a transaction."""
    await db.fetchone(
        "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
        ("kestrel.permission.schema",),
    )


class AuditPrivacyError(PermissionError):
    """Current storage policy does not authorize access to raw audit content."""


class PermissionChangeRefused(ValueError):
    """A named permission edit cannot be reviewed or no longer matches."""


class PeerFeatureChangeRefused(ValueError):
    """A peer edit diagnostic safe to share in the requesting chat."""


def requires_host_scope(agent: Any) -> bool:
    db = resolve_feature_database(agent)
    custody = getattr(agent, "_execution_custody", None)
    backend_owner = getattr(getattr(db, "backend", None), "_execution_custody", None)
    if isinstance(custody, ExecutionCustody) or isinstance(
        backend_owner, ExecutionCustody
    ):
        if custody is not backend_owner or not isinstance(custody, ExecutionCustody):
            raise ExecutionAuthorityError(
                "Permission store requires matching original execution custody"
            )
        if isinstance(custody.fence, ProcessRuntimeExecutionFence):
            # AgentManager also isolates feature runtimes for standalone PG.
            # This fence has no tenant generation and names an explicit local profile.
            custody.require_work()
            if (
                getattr(db, "backend_type", None) != "postgres"
                or resolve_scoped_agent_did(agent) != custody.fence.agent_id
            ):
                raise ExecutionAuthorityError(
                    "Standalone permission store identity changed"
                )
            return False
        return True
    return (
        getattr(agent, "isolated_runtime_hosted", False) is True
        or getattr(db, "backend_type", None) == "postgres"
        and not getattr(agent, "storage_path", None)
    )


def _owner_key(custody: ExecutionCustody, did: str) -> str:
    custody.require_work()
    authority = getattr(custody.fence, "authority", None)
    owner = getattr(authority, "user_id", None)
    companion = getattr(authority, "companion_id", None)
    generation = getattr(authority, "runtime_generation", None)
    if (
        getattr(custody.fence, "backend_type", None) != "postgres"
        or getattr(authority, "agent_id", None) != did
        or not all(
            isinstance(value, str) and value.strip() for value in (owner, companion)
        )
        or type(generation) is not int
        or generation < 1
    ):
        raise ExecutionAuthorityError(
            "Hosted permissions require the original active agent authority"
        )
    identity = json.dumps([did, owner, companion, generation], separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PermissionDatabase:
    path: str | None
    native: Any = None
    custody: ExecutionCustody | None = None
    did: str | None = None
    scope: str | None = None
    agent: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.native is None:
            if (
                not isinstance(self.path, (str, Path))
                or not str(self.path).strip()
                or str(self.path).strip() == "None"
                or self.scope is not None
            ):
                raise RuntimeError(
                    "A standalone permission store needs an explicit database path"
                )
        else:
            self.validate()

    @classmethod
    def for_agent(cls, agent: Any) -> PermissionDatabase:
        custody = getattr(agent, "_execution_custody", None)
        if not requires_host_scope(agent):
            path = getattr(agent, "storage_path", None)
            if isinstance(custody, ExecutionCustody):
                return cls(path, custody=custody, did=resolve_scoped_agent_did(agent))
            return cls(path)
        db = resolve_feature_database(agent)
        if not isinstance(custody, ExecutionCustody) or db is None:
            raise ExecutionAuthorityError(
                "Hosted permissions require original database and execution custody"
            )
        did = resolve_scoped_agent_did(agent)
        return cls(None, db, custody, did, _owner_key(custody, did), agent)

    def allows_raw_audit(self) -> bool:
        if self.native is None:
            return True
        self.require_owner(self.agent)
        # Only the live agent may authorize raw content. A wrapper can still
        # carry the previous policy during startup and retirement.
        config = getattr(self.agent, "privacy_config", None)
        return getattr(config, "storage", None) == "full"

    @asynccontextmanager
    async def audit_gate(self) -> AsyncIterator[None]:
        """Hold the agent's existing privacy guard through durable commit."""
        if self.native is None:
            yield
            return
        from kestrel_sovereign.storage.privacy_wrapper import (
            require_durable_persistence_gate,
        )

        async with require_durable_persistence_gate(self.agent).shared():
            yield

    def require_raw_audit(self) -> None:
        if not self.allows_raw_audit():
            raise AuditPrivacyError("Current privacy mode prevents raw audit access")

    def validate(self) -> None:
        if self.native is None:
            if self.custody is not None:
                self.custody.require_work()
                if (
                    not isinstance(self.custody.fence, ProcessRuntimeExecutionFence)
                    or self.custody.fence.agent_id != self.did
                ):
                    raise ExecutionAuthorityError(
                        "Standalone profile authority changed"
                    )
            return
        from kestrel_sovereign.storage.async_database import AsyncDatabase
        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        if (
            self.path is not None
            or not self.did
            or self.agent is None
            or not isinstance(self.custody, ExecutionCustody)
            or not isinstance(self.native, AsyncDatabase)
            or not isinstance(self.native.backend, PostgresBackend)
            or self.native.backend._execution_custody is not self.custody
            or _owner_key(self.custody, self.did) != self.scope
        ):
            raise ExecutionAuthorityError(
                "Hosted permission database is not bound to the original authority"
            )

    def require_owner(self, agent: Any) -> None:
        current = self.for_agent(agent)
        if (
            self.native is not current.native
            or self.custody is not current.custody
            or self.agent is not current.agent
            or self.scope != current.scope
            or self.path != current.path
        ):
            raise ExecutionAuthorityError("Permission store owner changed")

    @asynccontextmanager
    async def transaction(
        self, *, write: bool = False, schema: bool = False, readonly: bool = False
    ) -> AsyncIterator[PermissionTransaction]:
        self.validate()
        if self.native is None:
            path = (
                Path(self.path).resolve().as_uri() + "?mode=ro"
                if readonly
                else self.path
            )
            async with aiosqlite.connect(path, uri=readonly) as conn:
                if write:
                    await conn.execute("BEGIN IMMEDIATE")
                yield PermissionTransaction(conn, None)
                self.validate()
                if write:
                    await conn.commit()
            return
        db = self.native
        if write and db.owns_open_transaction is not False:
            # Never publish an in-memory grant before the owning commit.
            raise RuntimeError("Permission updates require their own commit boundary")
        refusal = None
        try:
            async with db.transaction():
                if write:
                    # Serialize compare-and-apply with every writer in this owner,
                    # and serialize concurrent CREATE IF NOT EXISTS on first boot.
                    if schema:
                        await lock_permission_schema(db)
                    else:
                        await db.fetchone(
                            "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (self.scope,)
                        )
                tx = PermissionTransaction(db, self.scope)
                try:
                    yield tx
                except (PeerFeatureChangeRefused, HostAuthorityError) as denied:
                    refusal = denied
                    raise
                self.validate()
                if tx.raw_audit:
                    self.require_raw_audit()
        except TransactionError as error:
            # Only the original body refusal under the plain rollback wrapper
            # proves the edit was not applied. Keep control and ACK evidence.
            if (type(error) is TransactionError and refusal is not None
                    and error.__cause__ is refusal and not is_execution_control_error(error)
                    and execution_commit_outcome(error) is None):
                raise refusal from None
            if type(error) is TransactionError and isinstance(
                error.__cause__,
                (PermissionChangeRefused, ExecutionAuthorityError, AuditPrivacyError),
            ):
                raise error.__cause__ from None
            raise


class _RetiredProcessAudit:
    """One fixed shutdown decision on an existing standalone profile.

    No general transaction, reader, callback or new file is available after
    retirement. Missing audit storage must not prevent the purge itself.
    """

    def __init__(self, agent: Any):
        self.agent = agent
        self.store = self._store()
        self.binding = getattr(self.store, "_database", None)
        self.started = False
        self.audited = False

    def _store(self):
        features = getattr(self.agent, "features", None) or {}
        feature = features.get("SecurityFeature") or features.get("Security")
        return getattr(feature, "permission_store", None)

    def _validate(self):
        from kestrel_sovereign.features.security.permissions import PermissionStore
        from kestrel_sovereign.privacy import PrivacyMode

        agent, binding = self.agent, self.binding
        custody = getattr(agent, "_execution_custody", None)
        db = resolve_feature_database(agent)
        if not isinstance(custody, ExecutionCustody):
            raise ExecutionAuthorityError("missing original process custody")
        if custody._uncertain_commit is not None:
            custody.require_work()
        if (
            type(custody.fence) is not ProcessRuntimeExecutionFence
            or not custody.fence._retired
            or getattr(db, "backend_type", None) != "postgres"
            or db.backend._execution_custody is not custody
            or agent._privacy_mode is not PrivacyMode.EPHEMERAL
            or agent.storage._storage is not agent._raw_storage
            or agent.storage.agent_id != custody.fence.agent_id
            or resolve_scoped_agent_did(agent) != custody.fence.agent_id
            or type(self.store) is not PermissionStore
            or self._store() is not self.store or not self.store._initialized
            or self.store._database is not binding or type(binding) is not PermissionDatabase
            or binding.custody is not custody or binding.did != custody.fence.agent_id
            or binding.native is not None or binding.scope is not None
            or binding.path != agent.storage_path
        ):
            raise ExecutionAuthorityError("original process privacy binding changed")

    async def audit(self, *, failed: bool) -> None:
        if not self.started or self.audited:
            raise ExecutionAuthorityError("unavailable process privacy retirement audit")
        self.audited = True
        if self.store is None:
            raise RuntimeError("process retirement audit store unavailable")
        self._validate()
        uri = Path(self.binding.path).resolve().as_uri() + "?mode=rw"
        # Do not allow SQLite's default lock wait to outlive the shutdown tail.
        async with aiosqlite.connect(uri, uri=True, timeout=0) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            await PermissionTransaction(conn, None).record_retired_purge(failed=failed)
            self._validate()
            await conn.commit()


#: Columns added to tables a database may have been created without. Applied
#: on every ``initialize``, guarded by what each table actually has, so a new
#: database and a migrated one end with the same schema.
_ADDITIVE_COLUMNS = {
    "security_permissions": ("origin",),
    "security_audit_log": ("grant_key", "grant_level", "grant_source"),
}


class PermissionTransaction:
    """Only constant schema identifiers and built-in predicates come from callers.

    All data, including the scope, is bound. The caller cannot forget an owner
    in a WHERE, conflict target, or INSERT. No raw connection is handed out.
    """

    def __init__(self, db: Any, scope: str | None):
        self._db = db
        self._owner = () if scope is None else (scope,)
        self.hosted = scope is not None
        self.raw_audit = False

    def _name(self, table: str) -> str:
        return "hosted_" + table if self.hosted else table

    def _filter(self, condition: str) -> str:
        if self.hosted:
            return " WHERE owner_scope = ?" + (
                f" AND ({condition})" if condition else ""
            )
        return f" WHERE {condition}" if condition else ""

    async def select(
        self,
        table: str,
        columns: str,
        where: str = "",
        params: tuple = (),
        *,
        tail: str = "",
    ) -> list[tuple]:
        query = f"SELECT {columns} FROM {self._name(table)}{self._filter(where)} {tail}"
        if self.hosted:
            return await self._db.fetchall(query, self._owner + params)
        async with self._db.execute(query, params) as cursor:
            return await cursor.fetchall()

    async def records(
        self,
        table: str,
        columns: str,
        where: str = "",
        params: tuple = (),
        *,
        tail: str = "",
    ) -> list[dict]:
        keys = [name.strip() for name in columns.split(",")]
        rows = await self.select(table, columns, where, params, tail=tail)
        return [dict(zip(keys, row, strict=True)) for row in rows]

    async def _change(self, query: str, values: tuple) -> int:
        if self.hosted:
            return await self._db.execute(query, values)
        async with self._db.execute(query, values) as cursor:
            return cursor.rowcount

    async def update(
        self, table: str, assignments: str, values: tuple, where: str, params: tuple
    ) -> int:
        query = f"UPDATE {self._name(table)} SET {assignments}{self._filter(where)}"
        return await self._change(query, values + self._owner + params)

    async def delete(self, table: str, where: str, params: tuple) -> int:
        return await self._change(
            f"DELETE FROM {self._name(table)}{self._filter(where)}",
            self._owner + params,
        )

    async def insert(
        self,
        table: str,
        columns: str,
        values: tuple,
        *,
        ignore: bool = False,
        conflict: str = "",
        assignments: str = "",
        returning: bool = False,
    ) -> int:
        fields = "owner_scope, " if self.hosted else ""
        params = self._owner + values
        query = f"INSERT INTO {self._name(table)} ({fields}{columns}) VALUES ({','.join('?' for _ in params)})"
        if ignore:
            query += " ON CONFLICT DO NOTHING"
        elif conflict:
            query += f" ON CONFLICT ({fields}{conflict}) DO UPDATE SET {assignments}"
        if not returning:
            return await self._change(query, params)
        if self.hosted:
            return int(await self._db.fetchval(query + " RETURNING id", params))
        async with self._db.execute(query, params) as cursor:
            return int(cursor.lastrowid)

    async def record_retired_purge(self, *, failed: bool) -> None:
        """Content-free terminal evidence. No ordinary audit payload is accepted."""
        from kestrel_sovereign.audit_time import utc_now_iso

        columns = "feature_name, tool_name, action, decision, created_at"
        values = (
            "ephemeral_purge", "hard_purge_guard", "ephemeral_session_close",
            "purge_failed" if failed else "leak_purged", utc_now_iso(),
        )
        if self.hosted:
            columns += ", folded_args, folded_tool"
            values += ("", "hard_purge_guard")
        await self.insert("security_audit_log", columns, values)

    async def register_dispatch_entries(self, names: list[str]) -> None:
        if not names:
            return
        table = self._name("security_dispatch_entries")
        fields = "owner_scope, tool_name" if self.hosted else "tool_name"
        slots = "?, ?" if self.hosted else "?"
        query = (
            f"INSERT INTO {table} ({fields}) VALUES ({slots}) ON CONFLICT DO NOTHING"
        )
        rows = [self._owner + (name,) for name in names]
        if self.hosted:
            await self._db.execute_many(query, rows)
        else:
            await self._db.executemany(query, rows)

    async def enable_search(self, fold: Callable) -> None:
        if not self.hosted:
            await self._db.create_function("py_fold", 1, fold, deterministic=True)

    async def create_schema(self) -> None:
        db = self._db
        prefix = "hosted_" if self.hosted else ""
        scope = "owner_scope TEXT NOT NULL," if self.hosted else ""
        owner = "owner_scope, " if self.hosted else ""
        identity = (
            "BIGSERIAL PRIMARY KEY"
            if self.hosted
            else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
        timestamp = (
            "TEXT DEFAULT (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::text"
            if self.hosted
            else "TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
        )
        optional_time = "TEXT" if self.hosted else "TIMESTAMP"
        search = (
            "folded_args TEXT NOT NULL, folded_tool TEXT NOT NULL,"
            if self.hosted
            else ""
        )
        unique = "UNIQUE NULLS NOT DISTINCT" if self.hosted else "UNIQUE"
        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}security_permissions (
                {scope}
                id {identity},
                feature_name TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'ask',
                reason TEXT,
                created_at {timestamp},
                updated_at {timestamp},
                UNIQUE({owner}feature_name, tool_name)
            )
        """)

        # Names that have ever denoted a feature-as-subagent DISPATCH
        # entry (#3107). Durable and append-only on purpose: the in-memory
        # set is rebuilt from CURRENTLY LOADED features, so a feature that
        # is removed or renamed takes its name out of the exclusion while
        # its historical envelope rows stay in the table — and text from an
        # old subagent REQUEST then reads as a prior attempt. The audit log
        # outlives the feature list, so the filter has to as well.
        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}security_dispatch_entries (
                {scope}
                tool_name TEXT NOT NULL,
                first_seen_at {timestamp},
                PRIMARY KEY ({owner}tool_name)
            )
        """)

        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}security_global_settings (
                {scope}
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at {timestamp},
                PRIMARY KEY ({owner}key)
            )
        """)

        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}security_proxy_permission_reconciliations (
                {scope}
                feature_name TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                legacy_feature_name TEXT NOT NULL,
                legacy_level TEXT NOT NULL,
                legacy_updated_at TEXT,
                PRIMARY KEY ({owner}feature_name, tool_name, legacy_feature_name)
            )
        """)

        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}security_audit_log (
                {scope}
                id {identity},
                feature_name TEXT,
                tool_name TEXT,
                action TEXT,
                decision TEXT,
                user_choice TEXT,
                args_summary TEXT,
                {search}
                created_at {timestamp}
            )
        """)

        # Schema setup holds the global schema lock (SQLite BEGIN IMMEDIATE
        # or PostgreSQL transaction lock). Avoid ALTER locks on ordinary boots.
        for table, columns in _ADDITIVE_COLUMNS.items():
            name = self._name(table)
            if self.hosted:
                existing = {row[0] for row in await db.fetchall(
                    "SELECT attname FROM pg_catalog.pg_attribute "
                    "WHERE attrelid = to_regclass(?) AND attnum > 0 AND NOT attisdropped",
                    (name,),
                )}
            else:
                async with db.execute(f"PRAGMA table_info({name})") as cursor:
                    existing = {row[1] for row in await cursor.fetchall()}
            for column in columns:
                if column not in existing:
                    await db.execute(f"ALTER TABLE {name} ADD COLUMN {column} TEXT")

        # Index for faster permission lookups
        await db.execute(f"""
            CREATE INDEX IF NOT EXISTS {prefix}idx_security_permissions_lookup
            ON {prefix}security_permissions({owner}feature_name, tool_name)
        """)

        # Index for audit log queries
        await db.execute(f"""
            CREATE INDEX IF NOT EXISTS {prefix}idx_security_audit_created
            ON {prefix}security_audit_log({owner}created_at DESC)
        """)
        # NOTE (F092): legacy rows written by the old CURRENT_TIMESTAMP
        # default are deliberately NOT rewritten. AuditHasher hashes each
        # row's RAW created_at, so mutating those bytes would make every
        # pre-existing cryptographic anchor covering them fail verification.
        # Correctness is instead achieved without mutation: new rows are
        # written canonical (log_decision), and the audit_anchor reader
        # normalizes timestamps for comparison while preserving raw bytes.

        # Sovereign-curated auto-approve allowlist (the "Approve-and-
        # remember" store). Operator-seeded rules live in kestrel.toml;
        # these are the rows the Sovereign added via the Mews approval
        # panel and can revoke by deleting the row. See
        # kestrel_sovereign/security/auto_approve.py.
        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}auto_approve_rules (
                {scope}
                id {identity},
                agent TEXT,
                pattern TEXT NOT NULL,
                repo_scope TEXT NOT NULL DEFAULT '',
                added_by TEXT,
                created_at {timestamp},
                {unique}({owner}agent, pattern, repo_scope)
            )
        """)

        # Full, immutable audit row for every auto-approved invocation.
        # security_audit_log lacks agent_did/command/exit_code columns;
        # this is the "no silent runs" record the constitution requires.
        # Two-phase: a row is inserted at approve-time (exit_code NULL)
        # and finalized with the real exit code once the tool returns.
        await db.execute(f"""
            CREATE TABLE IF NOT EXISTS {prefix}auto_approve_audit (
                {scope}
                id {identity},
                agent_did TEXT,
                agent_name TEXT,
                feature_name TEXT,
                tool_name TEXT,
                command TEXT,
                pattern TEXT,
                repo_scope TEXT,
                rule_source TEXT,
                decision TEXT NOT NULL DEFAULT 'auto_approved',
                exit_code INTEGER,
                created_at {timestamp},
                completed_at {optional_time}
            )
        """)
        await db.execute(f"""
            CREATE INDEX IF NOT EXISTS {prefix}idx_auto_approve_audit_created
            ON {prefix}auto_approve_audit({owner}created_at DESC)
        """)
