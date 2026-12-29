"""Fixed privacy destruction on the original retired runtime's native pool.

No cleanup executor is returned or installed on live storage. Only canonical
purge primitives receive this private connection-bound adapter; ordinary work
retains its denying original custody throughout and after the sweep.
"""

from contextlib import asynccontextmanager
from copy import copy
from datetime import datetime
from functools import partial

from kestrel_sovereign.execution_custody import ExecutionAuthorityError, ExecutionCustody
from kestrel_sovereign.storage.async_database import AsyncDatabase
from .placeholder import sqlite_to_postgres


class _HostedEphemeralRetirement:
    """A single fixed sweep and its content-free audit, never ordinary work."""

    def __init__(self, agent, scope: ExecutionCustody, *, reason: str):
        try:
            self._capture(agent, scope)
        finally:
            # No usable handoff exists before irreversible owner retirement.
            scope.revoke(reason)

    def _capture(self, agent, scope):
        from kestrel_sovereign.a2a.stores.unified.observability_store import ObservabilityStore
        from kestrel_sovereign.features.security.permission_storage import PermissionDatabase
        from kestrel_sovereign.storage.async_storage import AsyncStorage
        from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage

        scope.require_work()
        binding = PermissionDatabase.for_agent(agent)
        self.scope = scope
        self.agent = agent
        self.wrapper = agent.storage
        self.raw = agent._raw_storage
        self.observability = getattr(agent, "observability_store", None)
        if (binding.custody is not scope or not binding.scope or not binding.did
                or type(self.wrapper) is not PrivacyEnforcingStorage
                or type(self.raw) is not AsyncStorage or binding.native is not self.raw.db
                or type(self.observability) is not ObservabilityStore):
            raise ExecutionAuthorityError("hosted privacy cleanup requires original tenant stores")
        self.backend = binding.native.backend
        self.pool = self.backend.operational_pool
        self.authority = scope.fence.authority
        self.did = binding.did
        self.since = self.wrapper._entered_ephemeral_at
        if self.since:
            try:
                datetime.strptime(self.since, "%Y-%m-%d %H:%M:%S.%f")
            except (ValueError, TypeError) as exc:
                raise ExecutionAuthorityError("invalid original privacy cutoff") from exc
        self.audit_scope = binding.scope
        self.started = False
        self.audited = False
        self.validate()

    def validate(self, *, check_cutoff=True):
        from kestrel_sovereign.privacy import PrivacyMode

        if self.scope._uncertain_commit is not None:
            self.scope.require_work()  # preserve the original native outcome
        if (self.scope.fence.authority is not self.authority
                or self.agent._privacy_mode is not PrivacyMode.EPHEMERAL
                or (check_cutoff and self.wrapper._entered_ephemeral_at != self.since)
                or self.agent._execution_custody is not self.scope
                or self.backend._execution_custody is not self.scope
                or self.agent.did != self.did or self.wrapper.agent_id != self.did
                or self.agent.storage is not self.wrapper or self.wrapper._storage is not self.raw
                or self.agent._raw_storage is not self.raw or not self.raw._initialized
                or self.raw._backend is not self.backend or self.backend._pool is not self.pool
                or self.pool is None or not self.wrapper.privacy_config.is_ephemeral()
                or self.agent.observability_store is not self.observability
                or self.observability.backend is not self.backend or self.observability._owns_backend):
            raise ExecutionAuthorityError("original hosted privacy binding changed")
        self.scope.fence.require_work()

    def claim(self, backend, wrapper):
        self.validate()
        if (self.started or self.scope._denial is None or backend is not self.backend
                or wrapper is not self.wrapper):
            raise ExecutionAuthorityError("invalid or spent hosted privacy retirement")
        self.started = True

    async def audit(self, *, failed: bool):
        """Separate bounded audit after a leak or failed sweep, with no payload."""
        from kestrel_sovereign.audit_time import utc_now_iso
        from kestrel_sovereign.features.security.permission_storage import PermissionTransaction

        if not self.started or self.audited:
            raise ExecutionAuthorityError("unavailable hosted privacy retirement audit")
        self.audited = True
        self.validate(check_cutoff=False)
        async with self.backend._tracked_pool_checkout(self.pool, admit_work=False) as (connection, state):
            async with self.backend._tracked_native_transaction(connection, state.scopes, state):
                await self.scope.fence.lock_and_validate(connection)
                db = _EphemeralCleanupDatabase(self.backend, connection)
                await db.fetchone("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (self.audit_scope,))
                await PermissionTransaction(db, self.audit_scope).insert(
                    "security_audit_log",
                    "feature_name, tool_name, action, decision, created_at, folded_args, folded_tool",
                    ("ephemeral_purge", "hard_purge_guard", "ephemeral_session_close",
                     "purge_failed" if failed else "leak_purged", utc_now_iso(), "", "hard_purge_guard"),
                )
                self.validate(check_cutoff=False)


class _EphemeralCleanupDatabase(AsyncDatabase):
    def __init__(self, backend, connection):
        super().__init__(backend)
        self._connection = connection
        self._initialized = True

    def _query(self, sql, params):
        query, _ = sqlite_to_postgres(sql)
        return query, self._backend._strip_tz(params)

    async def execute(self, sql, params=()):
        query, params = self._query(sql, params)
        result = await self._connection.execute(query, *params)
        return int(result.rsplit(" ", 1)[-1]) if result.rsplit(" ", 1)[-1].isdigit() else 0

    async def execute_commit(self, sql, params=()):
        return await self.execute(sql, params)

    async def fetchall(self, sql, params=()):
        query, params = self._query(sql, params)
        return await self._connection.fetch(query, *params)

    async def fetchone(self, sql, params=()):
        query, params = self._query(sql, params)
        return await self._connection.fetchrow(query, *params)

    async def fetchval(self, sql, params=()):
        query, params = self._query(sql, params)
        return await self._connection.fetchval(query, *params)

    async def table_exists(self, table_name):
        return await self._connection.fetchval("SELECT to_regclass($1) IS NOT NULL", table_name)

    @asynccontextmanager
    async def transaction(self, *, immediate=False, savepoint=False):
        async with self._connection.transaction():
            yield


async def _purge_original_ephemeral_session(
    backend, connection, wrapper, *, reason, agent_id, since, hosted=False,
):
    # Shallow copies preserve the canonical purge algorithms and destructive
    # audit sink without mutating a backend or replacing any runtime authority.
    # Neither files, providers, migrations nor ordinary reads are initialized.
    db = _EphemeralCleanupDatabase(backend, connection)
    storage = copy(wrapper._storage)
    storage.db = db
    storage.agent_id = agent_id
    storage.conversation = copy(storage.conversation)
    storage.conversation.db = db
    storage.conversation.agent_id = agent_id
    storage.conversation._lexical_index = copy(storage.conversation._lexical_index)
    storage.conversation._lexical_index.db = db
    storage.graph = copy(storage.graph)
    storage.graph.db = db
    storage.graph.agent_id = agent_id
    cleanup = copy(wrapper)
    cleanup._storage = storage
    cleanup._entered_ephemeral_at = since
    if hosted:
        # Never pass the private adapter to a callback on the live instance.
        from kestrel_sovereign.a2a.stores.unified.observability_store import ObservabilityStore
        cleanup.set_observability_purge(partial(
            ObservabilityStore(db, owns_backend=False).purge_observability_since,
            agent_did=agent_id, agent_name=agent_id,
        ))
    report = await cleanup.purge_ephemeral_session(reason=reason)
    # The outer original-pool owner publishes these only after physical commit
    # and checkout release. A failed acknowledgement must retain the original
    # cutoff and session inventory for reconciliation.
    return report, cleanup._entered_ephemeral_at
