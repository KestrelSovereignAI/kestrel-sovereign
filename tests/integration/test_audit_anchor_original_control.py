"""Native audit anchoring boundaries, not Agent/LLM readiness acceptance."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from uuid import uuid4

import asyncpg
import pytest
from cryptography.fernet import Fernet
from kestrel_sdk.storage.database import DatabaseError
from kestrel_sdk.tools.result import ToolResultStatus

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCustody,
    ProcessRuntimeExecutionFence,
    _explicit_control_chain,
    execution_commit_outcome,
    is_execution_control_error,
)
from kestrel_sovereign.features.audit_anchor.feature import (
    AUTO_ANCHOR_THRESHOLD,
    AuditAnchorFeature,
)
from kestrel_sovereign.features.audit_anchor.hasher import AuditHasher
from kestrel_sovereign.features.response_audit.hook import ResponseAuditHook
from kestrel_sovereign.features.security.permissions import PermissionStore
from kestrel_sovereign.privacy import PrivacyConfig, get_privacy_preset
from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.db.postgres import PostgresBackend
from kestrel_sovereign.storage.privacy_wrapper import DurablePersistenceGate
from tests.integration.test_execution_authority_postgres import (
    native_pg as native_pg,  # noqa: PLC0414 - pytest fixture re-export
)
from tests.integration.test_hosted_permission_store import _Fence
from tests.integration.test_hosted_permission_store import (
    hosted as hosted,  # noqa: PLC0414 - pytest fixture re-export
)


@dataclass
class SecurityFeature:
    permission_store: PermissionStore


@dataclass
class NativeAuditInput:
    did: str
    storage: AsyncStorage
    _raw_storage: AsyncStorage
    _execution_custody: ExecutionCustody
    features: dict = field(default_factory=dict)
    gate: DurablePersistenceGate = field(default_factory=DurablePersistenceGate)
    storage_path: str | None = None
    privacy_config: PrivacyConfig | None = field(
        default_factory=lambda: get_privacy_preset("normal")
    )


    def _get_durable_persistence_gate(self):
        return self.gate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    [
        "initialize",
        "timestamp",
        "count",
        "enumerate",
        "file",
        "record",
        "archive",
        "graph",
        "auto",
        "notify",
    ],
)
async def test_native_audit_control_is_not_fallback_or_anchor_success(
    hosted, monkeypatch, tmp_path, route
):
    backend, owner, _ = hosted
    # A fresh disposable data key, never the user's keys/configuration.
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    did = owner.agent_id
    storage = AsyncStorage.from_backend(backend, agent_id=did)
    await storage.initialize()
    # Only a standalone runtime writes DID files and graph records. Exercise
    # those controls under its actual process fence and explicit local profile.
    standalone = route in {"file", "graph"}
    custody = ExecutionCustody(
        ProcessRuntimeExecutionFence(did) if standalone else _Fence(owner)
    )
    backend._execution_custody = custody
    runtime = NativeAuditInput(did, storage, storage, custody)
    if standalone:
        runtime.storage_path = str(tmp_path / "profile.db")
    permissions = PermissionStore.for_agent(runtime)
    await permissions.initialize()
    for _ in range(AUTO_ANCHOR_THRESHOLD if route in {"auto", "notify"} else 1):
        await permissions.log_decision(
            "NativeAuditInput", "native_audit", "tool_execution", "allowed"
        )
    runtime.features["SecurityFeature"] = SecurityFeature(permissions)
    feature = AuditAnchorFeature(runtime)
    runtime.features["AuditAnchorFeature"] = feature
    if route != "initialize":
        await feature.initialize()
    original = OSError("actual audit native physical release acknowledgement lost")
    native_exit = asyncpg.pool.PoolAcquireContext.__aexit__
    select_insert = {
        "file": "INTO FILES",
        "record": "INTO AUDIT_ANCHORS",
        "archive": "INTO HOSTED_AUDIT_ARCHIVES",
        "graph": "INTO GRAPH_NODES",
    }.get(route)
    selected = select_insert is None
    faulted = []
    source_errors = []

    async def lose_actual_ack(checkout, typ, error, tb):
        result = await native_exit(checkout, typ, error, tb)
        if selected and not faulted and typ is None:
            faulted.append(checkout)
            raise original
        return result

    def track(name, operation):
        async def actual(*args, **kwargs):
            nonlocal selected
            if name == "execute" and select_insert and select_insert in args[0].upper():
                selected = True
            try:
                return await operation(*args, **kwargs)
            except BaseException as error:
                source_errors.append(error)
                raise

        return actual

    for name in ("execute", "fetch_one", "fetch_val", "fetch_all"):
        monkeypatch.setattr(backend, name, track(name, getattr(backend, name)))
    for name in ("store_file", "add_node"):
        monkeypatch.setattr(storage, name, track(name, getattr(storage, name)))
    # Hosted schema creation and archival release the checkout at transaction exit.
    for name in ("_initialize_hosted_schema", "_record_hosted_anchor"):
        monkeypatch.setattr(feature, name, track(name, getattr(feature, name)))
    monkeypatch.setattr(asyncpg.pool.PoolAcquireContext, "__aexit__", lose_actual_ack)
    failure, result = None, None
    try:
        try:
            if route == "initialize":
                result = await feature.initialize()
            elif route == "timestamp":
                result = await feature._get_last_anchor_timestamp()
            elif route == "count":
                result = await feature._count_anchors()
            elif route == "enumerate":
                result = await feature._get_all_anchors()
            elif route == "auto":
                result = await feature.on_audit_complete(
                    {"is_valid": False, "message": "native audit input"}
                )
            elif route == "notify":
                result = await ResponseAuditHook(
                    runtime, mode="strict"
                )._notify_audit_anchor(3, "native audit input")
            else:
                result = await feature.anchor_audit()
        except (DatabaseError, ExecutionAuthorityError) as error:
            failure = error
        assert faulted and source_errors, (
            "test did not reach an actual guarded native failure"
        )
        assert any(
            is_execution_control_error(error)
            and original in tuple(_explicit_control_chain(error))
            for error in source_errors
        )
        assert failure is not None and original in tuple(
            _explicit_control_chain(failure)
        ), f"native audit control became an ordinary fallback/anchor result: {result!r}"
        assert execution_commit_outcome(failure) == "committed"
    finally:
        backend._execution_custody = None
        await storage.close()


@asynccontextmanager
async def _hosted_anchor(host, owner, *, before_initialize=None):
    custody = ExecutionCustody(_Fence(owner))
    backend = PostgresBackend.from_pool(
        host.operational_pool, execution_custody=custody
    )
    async with AsyncStorage.from_backend(backend, agent_id=owner.agent_id) as storage:
        runtime = NativeAuditInput(owner.agent_id, storage, storage, custody)
        permissions = PermissionStore.for_agent(runtime)
        await permissions.initialize()
        runtime.features["SecurityFeature"] = SecurityFeature(permissions)
        feature = AuditAnchorFeature(runtime)
        if before_initialize is not None:
            await before_initialize.wait()
        await feature.initialize()
        yield feature, permissions


async def _seed(permissions):
    await permissions.log_decision(
        "PhotoFeature",
        "share",
        "tool_execution",
        "blocked",
        args_summary='{"title":"only the original owner"}',
    )
    return AuditHasher.serialize_entries(await permissions.audit_rows_for_anchor())


@pytest.mark.asyncio
async def test_hosted_archive_survives_reopen_but_never_follows_transferred_did(
    hosted, monkeypatch
):
    host, owner, _ = hosted
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    async with _hosted_anchor(host, owner) as (feature, permissions):
        expected = await _seed(permissions)
        result = await feature.anchor_audit()
        assert result.status == ToolResultStatus.OK
        anchor_id = result.data["anchor_id"]
        digest = result.data["anchor_hash"]
        ref = result.data["storage_ref"]
        ciphertext = await host.fetch_val(
            """SELECT ciphertext FROM hosted_audit_archives h JOIN audit_anchors a
               ON a.id=h.anchor_id AND a.agent_id=h.owner_scope
               WHERE h.owner_scope=? AND a.id=?""",
            (permissions.owner_scope, anchor_id),
        )
        assert ciphertext and b"only the original owner" not in ciphertext
        assert await feature._read_hosted_archive(ref) == expected
        assert await feature.agent.storage.retrieve_file(digest) is None
        assert await feature.agent.storage.get_node(f"audit_anchor_{anchor_id}") is None

    successor = replace(owner, user_id=str(uuid4()))
    async with _hosted_anchor(host, owner) as (feature, _):
        assert (await feature.verify_audit()).data["status"] == "verified"
        assert await feature._read_hosted_archive(ref) == expected
        await host.execute(
            "UPDATE hosted_agents SET owner_id=? WHERE did=?",
            (successor.user_id, owner.agent_id),
        )
        with pytest.raises((DatabaseError, ExecutionAuthorityError)) as refused:
            await feature._read_hosted_archive(ref)
        assert is_execution_control_error(refused.value)

    async with _hosted_anchor(host, successor) as (feature, _):
        assert (await feature.verify_audit()).data["status"] == "no_anchors"
        assert (await feature.anchor_status()).data["total_anchors"] == 0
        assert await feature._read_hosted_archive(ref) is None
        assert await feature.agent.storage.retrieve_file(ref) is None
        assert await feature.agent.storage.retrieve_file(digest) is None
        assert await feature.agent.storage.get_node(f"audit_anchor_{anchor_id}") is None


@pytest.mark.asyncio
async def test_hosted_archive_failure_preserves_cursor_and_verification_checks_both(
    hosted, monkeypatch
):
    host, owner, _ = hosted
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    async with _hosted_anchor(host, owner) as (feature, permissions):
        expected = await _seed(permissions)
        # A real failure on the second insert must roll back the first.
        await host.execute(
            "ALTER TABLE hosted_audit_archives ADD CONSTRAINT refuse CHECK (false)"
        )
        failed = await feature.anchor_audit()
        assert failed.status == ToolResultStatus.ERROR
        assert (await feature.anchor_status()).data["entries_since_last"] == 1
        assert await feature._count_anchors() == 0
        await host.execute("ALTER TABLE hosted_audit_archives DROP CONSTRAINT refuse")

        async with feature.agent.storage.db.transaction():
            assert (await feature.anchor_audit()).status == ToolResultStatus.ERROR
        assert await feature._count_anchors() == 0
        result = await feature.anchor_audit()
        assert result.status == ToolResultStatus.OK
        assert (await feature.verify_audit()).data["passed"] == 1
        ref = result.data["storage_ref"]

        # An intact archive cannot hide a change to the live audit row.
        await host.execute(
            "UPDATE hosted_security_audit_log SET decision='allowed' WHERE owner_scope=?",
            (permissions.owner_scope,),
        )
        assert (await feature.verify_audit()).data["failed"] == 1
        assert await feature._read_hosted_archive(ref) == expected
        await host.execute(
            "UPDATE hosted_security_audit_log SET decision='blocked' WHERE owner_scope=?",
            (permissions.owner_scope,),
        )
        assert (await feature.verify_audit()).data["passed"] == 1

        # An intact audit row cannot hide a missing or corrupt archive either.
        await host.execute(
            "UPDATE hosted_audit_archives SET ciphertext=? WHERE owner_scope=?",
            (b"invalid", permissions.owner_scope),
        )
        assert (await feature.verify_audit()).data["failed"] == 1
        await host.execute(
            "DELETE FROM hosted_audit_archives WHERE owner_scope=?",
            (permissions.owner_scope,),
        )
        assert (await feature.verify_audit()).status == ToolResultStatus.ERROR
        await host.execute("DROP TABLE audit_anchors CASCADE")
        for read in (
            feature._count_anchors,
            feature.anchor_status,
            feature.verify_audit,
            feature.anchor_audit,
        ):
            with pytest.raises(DatabaseError):
                await read()


@pytest.mark.asyncio
async def test_hosted_verification_distinguishes_missing_key_from_unreadable_archive(
    hosted, monkeypatch
):
    host, owner, _ = hosted
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("KESTREL_DATA_KEY", key)
    async with _hosted_anchor(host, owner) as (feature, permissions):
        await _seed(permissions)
        assert (await feature.anchor_audit()).status == ToolResultStatus.OK
        monkeypatch.delenv("KESTREL_DATA_KEY")
        missing = await feature.verify_audit()
        assert missing.status == ToolResultStatus.ERROR
        assert missing.data["status"] == "error"
        assert "data key is not configured" in missing.error
        assert "mismatch" not in missing.error

        monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
        unreadable = await feature.verify_audit()
        assert unreadable.status == ToolResultStatus.ERROR
        assert unreadable.data["failed"] == 1
        assert "1 unreadable archive" in unreadable.error
        assert "0 anchor mismatch" in unreadable.error

        monkeypatch.setenv("KESTREL_DATA_KEY", key)
        assert (await feature.verify_audit()).data["status"] == "verified"
        assert await feature._count_anchors() == 1


@pytest.mark.asyncio
async def test_hosted_archive_needs_encryption_and_full_persistence(
    hosted, monkeypatch
):
    host, owner, _ = hosted
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("KESTREL_DATA_KEY", key)
    async with _hosted_anchor(host, owner) as (feature, permissions):
        await _seed(permissions)
        monkeypatch.delenv("KESTREL_DATA_KEY")
        assert (await feature.anchor_audit()).status == ToolResultStatus.ERROR
        monkeypatch.setenv("KESTREL_DATA_KEY", key)
        for mode in (None, "ephemeral", "isolated", "deidentified", "anonymous"):
            feature.agent.privacy_config = get_privacy_preset(mode) if mode else None
            assert (await feature.anchor_audit()).status == ToolResultStatus.ERROR
            assert (await feature.verify_audit()).status == ToolResultStatus.ERROR
        assert await feature._count_anchors() == 0
        assert await host.fetch_val("SELECT COUNT(*) FROM hosted_audit_archives") == 0
        feature.agent.privacy_config = get_privacy_preset("normal")
        ref = (await feature.anchor_audit()).data["storage_ref"]
        for mode in (None, "isolated"):
            feature.agent.privacy_config = get_privacy_preset(mode) if mode else None
            with pytest.raises(ExecutionAuthorityError):
                await feature._read_hosted_archive(ref)


@pytest.mark.asyncio
async def test_hosted_status_and_auto_count_without_materializing_audit_rows(
    hosted, monkeypatch
):
    host, owner, _ = hosted
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    async with _hosted_anchor(host, owner) as (feature, permissions):
        await _seed(permissions)
        assert (await feature.anchor_audit()).status == ToolResultStatus.OK
        for _ in range(AUTO_ANCHOR_THRESHOLD):
            await permissions.log_decision(
                "PhotoFeature", "share", "tool_execution", "blocked"
            )
        feature.agent.privacy_config = None
        # Observe the real store. Neither the threshold check nor the denied
        # auto-anchor may ask for the payload, even when a cursor already exists.
        calls = []
        raw = permissions.audit_rows_for_anchor
        count = permissions.audit_row_count

        async def read_rows():
            calls.append("rows")
            return await raw()

        async def count_rows(since):
            calls.append("count")
            return await count(since)

        monkeypatch.setattr(permissions, "audit_rows_for_anchor", read_rows)
        monkeypatch.setattr(permissions, "audit_row_count", count_rows)
        status = await feature.anchor_status()
        assert status.data["entries_since_last"] == AUTO_ANCHOR_THRESHOLD
        await feature.on_audit_complete({})
        assert calls == ["count", "count"]
        assert await feature._count_anchors() == 1
        feature.agent.privacy_config = get_privacy_preset("normal")
        await feature.on_audit_complete({})
        assert calls[-2:] == ["count", "rows"]
        assert await feature._count_anchors() == 2
        assert (await feature.anchor_status()).data["entries_since_last"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["write", "commit", "read"])
async def test_hosted_archive_rechecks_privacy_after_native_io(
    hosted, monkeypatch, boundary
):
    host, owner, _ = hosted
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    async with _hosted_anchor(host, owner) as (feature, permissions):
        await _seed(permissions)
        if boundary == "read":
            ref = (await feature.anchor_audit()).data["storage_ref"]
        db = feature.agent.storage.db
        method = "fetchval" if boundary == "read" else "execute"
        native_io = getattr(db, method)
        native_exit = asyncpg.pool.PoolAcquireContext.__aexit__
        observed = []

        async def audit_io(sql, params):
            result = await native_io(sql, params)
            if "hosted_audit_archives" in sql:
                observed.append(method)
                if boundary != "commit":
                    feature.agent.privacy_config = None
            return result

        async def release(checkout, *args):
            result = await native_exit(checkout, *args)
            if observed and boundary == "commit":
                feature.agent.privacy_config = None
            return result

        monkeypatch.setattr(db, method, audit_io)
        monkeypatch.setattr(asyncpg.pool.PoolAcquireContext, "__aexit__", release)
        with pytest.raises((DatabaseError, ExecutionAuthorityError)) as failure:
            if boundary == "read":
                await feature._read_hosted_archive(ref)
            else:
                await feature.anchor_audit()
        assert observed == [method]
        assert is_execution_control_error(failure.value)
        if boundary == "commit":
            assert execution_commit_outcome(failure.value) == "committed"
        persisted = int(boundary != "write")
        assert await feature._count_anchors() == persisted
        assert (
            await host.fetch_val("SELECT COUNT(*) FROM hosted_audit_archives")
            == persisted
        )


@pytest.mark.asyncio
async def test_first_hosted_anchors_share_the_schema_lock(hosted):
    host, first, second = hosted
    # Both original databases are ready before either tries the new DDL.
    bootstrap = PostgresBackend.from_pool(
        host.operational_pool, execution_custody=ExecutionCustody(_Fence(first))
    )
    async with AsyncStorage.from_backend(bootstrap, agent_id=first.agent_id):
        pass
    barrier = asyncio.Barrier(2)

    async def boot(owner):
        async with _hosted_anchor(host, owner, before_initialize=barrier):
            pass

    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        for owner in (first, second):
            group.create_task(boot(owner))
    assert await host.fetch_val("SELECT COUNT(*) FROM hosted_audit_archives") == 0


@pytest.mark.asyncio
async def test_hosted_archive_drains_whole_timestamp_groups_under_limit(hosted, monkeypatch):
    host, owner, _ = hosted
    monkeypatch.setenv("KESTREL_DATA_KEY", Fernet.generate_key().decode())
    async with _hosted_anchor(host, owner) as (feature, permissions):
        for _ in range(3):
            await _seed(permissions)
        rows = await permissions.audit_rows_for_anchor()
        for index, row in enumerate(rows):
            await host.execute(
                """UPDATE hosted_security_audit_log SET created_at=?
                   WHERE owner_scope=? AND id=?""",
                (f"2026-01-01T00:00:0{min(index, 1)}+00:00", permissions.owner_scope, row["id"]),
            )
        rows = await permissions.audit_rows_for_anchor()
        size = len(AuditHasher.serialize_entries(rows[:2]))
        limit = "kestrel_sovereign.features.audit_anchor.feature.MAX_FILE_SIZE"
        monkeypatch.setattr(limit, size)
        first = await feature.anchor_audit()
        assert first.status == ToolResultStatus.PARTIAL
        assert first.data["entries_count"] == 1
        assert (await feature.anchor_status()).data["entries_since_last"] == 2
        monkeypatch.setattr(limit, size // 2)
        assert (await feature.anchor_audit()).status == ToolResultStatus.ERROR
        assert await feature._count_anchors() == 1
        monkeypatch.setattr(limit, len(AuditHasher.serialize_entries(rows[1:])))
        last = await feature.anchor_audit()
        assert last.status == ToolResultStatus.OK
        assert last.data["entries_count"] == 2
        assert (await feature.anchor_status()).data["entries_since_last"] == 0
        assert (await feature.verify_audit()).data["passed"] == 2
