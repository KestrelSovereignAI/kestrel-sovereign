"""Hosted permissions use the original PostgreSQL owner, including on cold reopen."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import astuple, dataclass, replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from kestrel_sdk.storage.database import TransactionError

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCommitOutcomeError,
    ExecutionCustody,
    ProcessRuntimeExecutionFence,
    execution_commit_outcome,
    is_execution_control_error,
)
from kestrel_sovereign.features.audit_anchor.feature import AuditAnchorFeature
from kestrel_sovereign.features.peer_administration import PeerFeatureChangeRefused
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.security.permissions import (
    PermissionChangeRefused,
    PermissionLevel,
    PermissionOrigin,
    PermissionStore,
    ToolGrant,
)
from kestrel_sovereign.features.wellness.feature import WellnessFeature
from kestrel_sovereign.privacy import get_privacy_preset
from kestrel_sovereign.security.host_authority import HostAuthorityError
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.async_storage import AsyncStorage
from kestrel_sovereign.storage.db.postgres import PostgresBackend
from kestrel_sovereign.storage.privacy_wrapper import DurablePersistenceGate
from tests.integration.test_execution_authority_postgres import (
    native_pg as native_pg,  # noqa: PLC0414 - pytest fixture re-export
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@dataclass(frozen=True)
class _Owner:
    agent_id: str
    user_id: str
    companion_id: str
    runtime_generation: int = 1


@dataclass(frozen=True)
class _Fence:
    """A real host gate on the mutation connection in native_pg's private schema."""

    authority: _Owner
    backend_type = "postgres"

    def require_work(self):
        if self.authority.runtime_generation < 1:
            raise ExecutionAuthorityError("invalid hosted generation")

    async def lock_and_validate(self, connection):
        row = await connection.fetchrow(
            """SELECT 1 FROM hosted_agents
                WHERE did=$1 AND owner_id=$2 AND companion_id=$3 AND generation=$4
                FOR SHARE""",
            *astuple(self.authority),
        )
        if row is None:
            raise ExecutionAuthorityError("hosted owner changed")


@pytest.fixture
async def hosted(native_pg, tmp_path, monkeypatch):
    backend, _, _ = native_pg
    await backend.execute(
        """CREATE TABLE hosted_agents(
            did TEXT PRIMARY KEY, owner_id TEXT NOT NULL,
            companion_id TEXT NOT NULL, generation INTEGER NOT NULL)"""
    )
    # One user can own multiple agents. Equal owner and generation must
    # not grant access to the other companion's decisions.
    first = _Owner("did:example:first", str(uuid4()), str(uuid4()))
    second = replace(first, agent_id="did:example:second", companion_id=str(uuid4()))
    for owner in (first, second):
        await backend.execute(
            "INSERT INTO hosted_agents VALUES (?,?,?,?)", astuple(owner)
        )

    root = tmp_path / "readonly"
    root.mkdir(mode=0o555)
    monkeypatch.chdir(root)
    try:
        yield backend, first, second
        assert not list(root.iterdir())
    finally:
        root.chmod(0o700)


def _runtime(host, owner):
    return _bound_runtime(host, owner, ExecutionCustody(_Fence(owner)))


@asynccontextmanager
async def _bound_runtime(host, owner, custody):
    backend = PostgresBackend.from_pool(
        host.operational_pool, execution_custody=custody
    )
    storage = AsyncStorage(backend=backend, agent_id=owner.agent_id)
    storage.db = AsyncDatabase(backend)
    try:
        gate = DurablePersistenceGate()
        yield SimpleNamespace(
            did=owner.agent_id,
            _get_durable_persistence_gate=lambda: gate,
            privacy_config=get_privacy_preset("normal"),
            storage_path=None,
            storage=storage,
            _execution_custody=custody,
            _raw_storage=storage,
        )
    finally:
        await storage.db.close()


async def _open_store(agent):
    store = PermissionStore.for_agent(agent)
    await store.initialize()
    return store


@asynccontextmanager
async def _store(host, owner):
    async with _runtime(host, owner) as agent:
        yield await _open_store(agent)


@asynccontextmanager
async def _telemetry(host, owner):
    async with _runtime(host, owner) as agent:
        security = SecurityFeature(agent)
        agent.features = {security.name: security}
        security.permission_store = await _open_store(agent)
        wellness = WellnessFeature(agent)
        anchor = AuditAnchorFeature(agent)
        await wellness.initialize()
        await anchor.initialize()
        yield security.permission_store, wellness, anchor


async def test_concurrent_boot_and_reopen_keep_policy_and_decisions_scoped(hosted):
    host, first, second = hosted

    async def write(owner, level):
        async with _store(host, owner) as store:
            await store.set_permission("album", "share", level)
            assert (
                await store.migrate_legacy_feature_aliases({"album": "PhotoFeature"})
                == 1
            )
            await store.register_tool("PhotoFeature", "share")
            return await store.log_decision(
                "PhotoFeature", "share", "tool_execution", level.value
            )

    async with asyncio.TaskGroup() as group:
        grant = group.create_task(write(first, PermissionLevel.ALLOW))
        deny = group.create_task(write(second, PermissionLevel.DENY))

    for owner, expected, audit_id in (
        (first, PermissionLevel.ALLOW, grant.result()),
        (second, PermissionLevel.DENY, deny.result()),
    ):
        assert isinstance(audit_id, int) and audit_id > 0
        async with _store(host, owner) as store:
            assert await store.get_permission("PhotoFeature", "share") == expected
            assert {
                feature.feature_name for feature in await store.get_permission_tree()
            } == {"album", "PhotoFeature"}
            (decision,) = await store.get_audit_log()
            assert decision["id"] == audit_id
            assert decision["decision"] == expected.value


async def test_grant_provenance_and_legacy_anchor_survive_hosted_upgrade(hosted):
    host, first, second = hosted
    key = ("PhotoFeature", "share")
    async with _store(host, first) as store:
        await store.set_permission(*key, PermissionLevel.ALLOW)
        await store.log_decision(*key, "tool_execution", "allowed")
        legacy = await store.audit_rows_for_anchor()
        assert "grant_key" not in legacy[0]

    # A database initialized by the hosted release before grant provenance.
    await host.execute("ALTER TABLE hosted_security_permissions DROP COLUMN origin")
    await host.execute(
        "ALTER TABLE hosted_security_audit_log DROP COLUMN grant_key, "
        "DROP COLUMN grant_level, DROP COLUMN grant_source"
    )
    async with _store(host, first) as a, _store(host, second) as b:
        assert await a.audit_rows_for_anchor() == legacy
        (old,) = await a.permission_settings(*key)
        assert old.origin is None
        assert not await b.permission_settings(*key)
        await a.set_permission(*key, PermissionLevel.ALLOW, operator_edit=True)
        await b.set_permission(*key, PermissionLevel.DENY, approval_prompt=True)
        (grant,) = await a.permission_settings(*key)
        (prompt,) = await b.permission_settings(*key)
        assert grant.origin is PermissionOrigin.OPERATOR_EDIT
        assert prompt.origin is PermissionOrigin.APPROVAL_PROMPT
        assert prompt.level is PermissionLevel.DENY
        await a.log_decision(
            *key, "tool_execution", "tool_grant_allowed",
            grant=ToolGrant(grant.key, grant.level.value, grant.origin.value),
        )
        assert not await b.audit_rows_for_anchor()

    async with _store(host, first) as store:
        original, granted = await store.audit_rows_for_anchor()
        assert [original] == legacy
        latest = (await store.get_audit_log())[0]
        hits, more = await store.search_audit_log("share", limit=2)
        assert not more and len(hits) == 2
        for row in (granted, latest, hits[0]):
            assert row["grant_key"] == grant.key
            assert row["grant_level"] == "allow"
            assert row["grant_source"] == "operator_edit"
        await store.set_permission(*key, PermissionLevel.ASK)
        (cleared,) = await store.permission_settings(*key)
        assert cleared.origin is None


async def test_legacy_proxy_revision_reconciles_once_per_owner(hosted):
    host, first, second = hosted
    async with _store(host, first) as a, _store(host, second) as b:
        for store in (a, b):
            await store.register_tool(
                "ProxyFeature", "share", PermissionLevel.ALWAYS_ASK
            )
            await store.set_permission("PhotoFeature", "share", PermissionLevel.ALLOW)
            await store.reconcile_isolated_proxy_permissions("PhotoFeature", {"share"})
            assert (
                await store.get_permission("PhotoFeature", "share")
                == PermissionLevel.ALWAYS_ASK
            )
            await store.set_permission("PhotoFeature", "share", PermissionLevel.ASK)

    async with _store(host, first) as a, _store(host, second) as b:
        # A new revision of the same legacy restriction belongs only to A.
        await a.register_tool(
            "ProxyFeature", "share", PermissionLevel.DENY, hardened=True
        )
        for store, expected in ((a, PermissionLevel.DENY), (b, PermissionLevel.ASK)):
            await store.reconcile_isolated_proxy_permissions("PhotoFeature", {"share"})
            assert await store.get_permission("PhotoFeature", "share") == expected
        assert (
            await b.get_permission("ProxyFeature", "share")
            == PermissionLevel.ALWAYS_ASK
        )


async def test_audit_search_and_dispatch_filter_belong_to_each_agent(hosted):
    host, first, second = hosted
    async with _store(host, first) as a, _store(host, second) as b:
        a.mark_dispatch_entry("archive")
        await asyncio.gather(*tuple(a._dispatch_flush_tasks))
        for store in (a, b):
            for tool, title in (
                ("archive", "CAFÉ 100%_Azul"),
                ("find", "CAFÉ 100%_Azul"),
                ("decoy", "CAFÉ 100xxAzul"),
            ):
                await store.log_decision(
                    "PhotoFeature",
                    tool,
                    "tool_execution",
                    "allowed",
                    args_summary=json.dumps({"title": title}),
                )
    async with _store(host, first) as a, _store(host, second) as b:
        query = "café 100%_azul"
        hits, more = await a.search_audit_log(query, days=1, limit=1)
        assert [row["tool"] for row in hits] == ["find"]
        assert not more
        hits, more = await b.search_audit_log(query, limit=1)
        assert [row["tool"] for row in hits] == ["find"]
        assert more
        hits, more = await b.search_audit_log(query, tool_name="archive")
        assert [row["tool"] for row in hits] == ["archive"]
        assert not more


async def test_privacy_transition_holds_decision_until_new_policy_is_visible(hosted):
    host, owner, _ = hosted
    async with _runtime(host, owner) as agent:
        store = await _open_store(agent)
        started = asyncio.Event()

        async def decide():
            started.set()
            return await store.log_decision(
                "PhotoFeature",
                "share",
                "tool_execution",
                "user_approved",
                args_summary="private note",
            )

        async with agent._get_durable_persistence_gate().exclusive():
            writer = asyncio.create_task(decide())
            await started.wait()
            assert not writer.done()
            agent.privacy_config = get_privacy_preset("ephemeral")
        entry = await asyncio.wait_for(writer, 5)
        agent.privacy_config = get_privacy_preset("normal")
        (row,) = await store.audit_rows_for_anchor()
        assert row["id"] == entry and row["args_summary"] is None


@pytest.mark.parametrize(
    "mode",
    [
        "absent",
        "unset",
        "unknown",
        "ephemeral",
        "isolated",
        "anonymous",
        "deidentified",
    ],
)
async def test_hosted_audit_follows_live_privacy_without_reopening(
    hosted, native_pg, mode
):
    from fastapi import HTTPException
    from starlette.requests import Request

    from kestrel_sovereign.endpoints.security import (
        get_audit_log,
        get_auto_approve_audit,
    )

    host, owner, _ = hosted
    _, observer, schema = native_pg
    async with _runtime(host, owner) as agent:
        security = SecurityFeature(agent)
        agent.features = {security.name: security}
        await security.initialize()
        store = security.permission_store
        request = Request({"type": "http", "state": {"agent": agent}})

        async def record(label, *, full):
            choice = f"choice-{label}"
            title = f"CAFÉ-{label}"
            summary = json.dumps({"title": title})
            row_id = await store.log_decision(
                "PhotoFeature",
                "share",
                "tool_execution",
                "user_approved",
                user_choice=choice,
                args_summary=summary,
            )
            # Verify committed data independently, including the search projection.
            row = await observer.fetchrow(
                f"""SELECT decision, user_choice, args_summary, folded_args
                    FROM "{schema}".hosted_security_audit_log
                    WHERE owner_scope=$1 AND id=$2""",
                store.owner_scope,
                row_id,
            )
            assert row["decision"] == "user_approved"
            if full:
                assert row["user_choice"] == choice and row["args_summary"] == summary
                assert title.casefold() in row["folded_args"]
            else:
                assert tuple(row)[1:] == (None, None, "")

            details = {
                "agent_did": agent.did,
                "agent_name": f"member-{label}",
                "command": f"inspect {label}",
                "pattern": f"inspect {label}*",
                "repo_scope": f"archive-{label}",
                "rule_source": "dynamic",
            }
            audit_id = await store.log_auto_approve(
                feature_name="PhotoFeature", tool_name="preview", **details
            )
            # A tool may run for a long time. Even its pending row must be safe.
            for exit_code in (None, 7):
                if exit_code is not None:
                    await store.finalize_auto_approve(audit_id, exit_code)
                audit = await observer.fetchrow(
                    f"""SELECT decision, exit_code, completed_at, agent_did, agent_name,
                               command, pattern, repo_scope, rule_source
                        FROM "{schema}".hosted_auto_approve_audit
                        WHERE owner_scope=$1 AND id=$2""",
                    store.owner_scope,
                    audit_id,
                )
                assert audit["decision"] == "auto_approved"
                assert audit["exit_code"] == exit_code
                assert bool(audit["completed_at"]) == (exit_code is not None)
                for key, value in details.items():
                    assert audit[key] == (value if full else None)
            return row_id

        before = await record("before", full=True)
        if mode in {"absent", "unset"}:
            # A stale storage policy cannot authorize reads or writes for the agent.
            agent.storage.privacy_config = get_privacy_preset("normal")
        if mode == "absent":
            del agent.privacy_config
        elif mode == "unset":
            agent.privacy_config = None
        elif mode == "unknown":
            agent.privacy_config = replace(agent.privacy_config, storage="unknown")
        else:
            agent.privacy_config = get_privacy_preset(mode)

        hidden = await record("hidden", full=False)
        with pytest.raises(PermissionError):
            await store.get_audit_log()
        with pytest.raises(PermissionError):
            await store.search_audit_log("before")
        with pytest.raises(PermissionError):
            await store.get_auto_approve_audit()
        with pytest.raises(PermissionError):
            await store.audit_rows_for_anchor()
        for route in (get_audit_log, get_auto_approve_audit):
            with pytest.raises(HTTPException) as denied:
                await route(request, limit=10)
            assert denied.value.status_code == 403
        cutoff = "1970-01-01T00:00:00+00:00"
        assert await store.audit_row_count() == 2
        assert await store.audit_row_count(since=cutoff) == 2
        assert await store.audit_decisions_since(cutoff) == ["user_approved"] * 2

        agent.privacy_config = get_privacy_preset("normal")
        after = await record("after", full=True)
        assert [r["id"] for r in await store.audit_rows_for_anchor()] == [
            before,
            hidden,
            after,
        ]
        assert len((await get_audit_log(request, limit=10)).logs) == 3
        assert (await get_auto_approve_audit(request, limit=10))["count"] == 3
        hits, more = await store.search_audit_log("CAFÉ")
        assert not more
        assert [hit["user_choice"] for hit in hits] == ["choice-after", "choice-before"]


async def test_telemetry_and_anchor_reads_are_owner_scoped_across_transfer(hosted):
    host, first, second = hosted
    cases = ((first, "blocked", 1.0), (second, "allowed", 0.0))
    for owner, decision, _ in cases:
        async with _store(host, owner) as store:
            await store.log_decision(
                "PhotoFeature", "share", "tool_execution", decision
            )

    for owner, decision, rate in cases:
        async with _telemetry(host, owner) as (store, wellness, anchor):
            check = (await wellness.wellness_check()).data
            friction = check["dimensions"]["constitutional_friction"]
            assert friction["total_events"] == 1 and friction["friction_rate"] == rate
            assert check["checkpoint_saved"]
            (checkpoint,) = (await wellness.wellness_export()).data["checkpoints"]
            assert checkpoint["id"] == check["checkpoint_id"]
            assert checkpoint["agent_id"] == owner.agent_id
            key = await host.fetch_val(
                "SELECT agent_id FROM wellness_checkpoints WHERE id=?",
                (checkpoint["id"],),
            )
            assert key == store.owner_scope
            assert (await anchor.anchor_status()).data["entries_since_last"] == 1
            (entry,) = await anchor._get_audit_entries_since(None)
            assert entry["decision"] == decision

    successor = replace(first, user_id=str(uuid4()))
    await host.execute(
        "UPDATE hosted_agents SET owner_id=? WHERE did=?",
        (successor.user_id, first.agent_id),
    )
    async with _telemetry(host, successor) as (_, wellness, anchor):
        assert (await wellness.wellness_history()).data["count"] == 0
        assert (await anchor.anchor_status()).data["entries_since_last"] == 0


async def test_automatic_approval_rules_and_completion_are_private(hosted):
    host, first, second = hosted
    async with _store(host, first) as a:
        await a.set_global_auto_mode_scope("always")
        await a.add_auto_approve_rule(agent="member", pattern="inspect")
        audit_id = await a.log_auto_approve(
            agent_did=first.agent_id,
            agent_name="member",
            feature_name="PhotoFeature",
            tool_name="preview",
            command="inspect",
            pattern="inspect",
            repo_scope="",
            rule_source="dynamic",
        )
    async with _store(host, first) as a, _store(host, second) as b:
        assert a.get_global_auto_mode_scope() == "always"
        assert b.get_global_auto_mode_scope() == "off"
        (rule,) = await a.list_auto_approve_rules()
        assert not await b.list_auto_approve_rules()
        assert not await b.remove_auto_approve_rule(rule["id"])
        await b.finalize_auto_approve(audit_id, 9)
        assert not await b.get_auto_approve_audit()
        (pending,) = await a.get_auto_approve_audit()
        assert pending["id"] == audit_id
        assert pending["exit_code"] is None
        await a.finalize_auto_approve(audit_id, 0)
        (complete,) = await a.get_auto_approve_audit()
        assert complete["exit_code"] == 0 and complete["completed_at"]
        assert await a.remove_auto_approve_rule(rule["id"])
        await a.set_global_auto_mode_scope("off")
    async with _store(host, first) as a:
        assert not a.get_global_auto_mode()
        assert not await a.list_auto_approve_rules()


async def test_duplicate_rules_without_an_agent_are_deduplicated_per_owner(hosted):
    host, first, second = hosted
    async with _store(host, first) as a, _store(host, second) as b:
        await asyncio.gather(
            a.add_auto_approve_rule(pattern="inspect"),
            a.add_auto_approve_rule(pattern="inspect"),
            b.add_auto_approve_rule(pattern="inspect"),
        )
        (rule,) = await a.list_auto_approve_rules()
        assert rule["agent"] is None and rule["pattern"] == "inspect"
        assert await a.remove_auto_approve_rule(rule["id"])
        assert not await a.list_auto_approve_rules()
        (remaining,) = await b.list_auto_approve_rules()
        assert remaining["agent"] is None and remaining["pattern"] == "inspect"


async def test_ambient_transaction_cannot_publish_an_uncommitted_auto_grant(hosted):
    host, owner, _ = hosted
    async with _runtime(host, owner) as agent:
        store = await _open_store(agent)
        async with agent._raw_storage.db.transaction():
            with pytest.raises(RuntimeError, match="commit boundary"):
                await store.set_global_auto_mode_scope("always")
            assert store.get_global_auto_mode_scope() == "off"
    async with _store(host, owner) as reopened:
        assert reopened.get_global_auto_mode_scope() == "off"


@pytest.mark.parametrize("older", ["permission", "plan"])
@pytest.mark.parametrize("newer", ["disable", "refresh"])
async def test_delayed_auto_read_cannot_restore_a_superseded_grant(
    hosted, monkeypatch, older, newer,
):
    host, owner, _ = hosted
    async with _store(host, owner) as store, _store(host, owner) as other:
        await store.register_tool("PhotoFeature", "share")
        await store.set_global_auto_mode_scope("always")
        read = store._read_global_auto_always
        captured, resume = asyncio.Event(), asyncio.Event()

        async def delay_first_result(db):
            # Hold the first *real* SELECT result, without changing it. Another
            # pool connection can commit the disable while this result waits.
            enabled = await read(db)
            if not captured.is_set():
                assert enabled is True
                captured.set()
                await resume.wait()
            return enabled

        monkeypatch.setattr(store, "_read_global_auto_always", delay_first_result)
        operation = (
            store.get_permission("PhotoFeature", "share")
            if older == "permission"
            else store.preview_permission_changes("PhotoFeature", {"share": "ask"})
        )
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            pending = group.create_task(operation)
            await captured.wait()
            if newer == "disable":
                await store.set_global_auto_mode_scope("off")
            else:
                await other.set_global_auto_mode_scope("off")
                assert await store.read_global_auto_mode_scope() == "off"
            assert store.get_global_auto_mode() is False
            resume.set()

        # ApprovalQueue uses this synchronous value without another SELECT.
        assert store.get_global_auto_mode() is False
        if older == "permission":
            assert pending.result() == PermissionLevel.ASK
        else:
            assert pending.result().global_auto == "off"
            assert pending.result().edits[0].effective == PermissionLevel.ASK
        assert await other.read_global_auto_mode_scope() == "off"


@pytest.mark.parametrize("newer", ["write", "refresh"])
@pytest.mark.parametrize("first, last", [("always", "off"), ("off", "always")])
async def test_late_auto_writer_return_cannot_reverse_a_newer_commit(
    hosted, monkeypatch, newer, first, last,
):
    host, owner, _ = hosted
    async with _store(host, owner) as store, _store(host, owner) as other:
        database = type(store._database)
        transaction = database.transaction
        committed, resume = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def delay_first_return(self, **options):
            async with transaction(self, **options) as db:
                yield db
            if self is store._database and options.get("write") and not committed.is_set():
                committed.set()
                await resume.wait()

        monkeypatch.setattr(database, "transaction", delay_first_return)
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(store.set_global_auto_mode_scope(first))
            await committed.wait()
            if newer == "write":
                await store.set_global_auto_mode_scope(last)
            else:
                await other.set_global_auto_mode_scope(last)
                assert await store.read_global_auto_mode_scope() == last
            resume.set()
        assert store.get_global_auto_mode_scope() == last
        assert await store.read_global_auto_mode_scope() == last


async def test_approval_rechecks_persistent_auto_after_review_in_another_runtime(
    hosted,
):
    host, owner, _ = hosted
    async with _store(host, owner) as reviewer, _store(host, owner) as operator:
        await reviewer.register_tool("PhotoFeature", "share", PermissionLevel.DENY)
        changes = {"share": "ask"}
        plan = await reviewer.preview_permission_changes("PhotoFeature", changes)
        assert plan.global_auto == "off"
        assert plan.edits[0].effective_after == PermissionLevel.ASK

        await operator.set_global_auto_mode_scope("always")
        with pytest.raises(PermissionChangeRefused):
            await reviewer.apply_permission_changes(plan, {}, validate=lambda: None)
        assert not await reviewer.get_audit_log()
        current = await reviewer.preview_permission_changes("PhotoFeature", changes)
        assert current.global_auto == "always"
        assert current.edits[0].effective == PermissionLevel.DENY
        assert current.edits[0].effective_after == PermissionLevel.AUTO


async def test_same_did_new_owner_cannot_replay_an_identical_review(hosted):
    host, original, _ = hosted
    async with _store(host, original) as first:
        await first.register_tool("PhotoFeature", "share")
        plan = await first.preview_permission_changes(
            "PhotoFeature", {"share": "allow"}
        )
    successor = replace(original, user_id=str(uuid4()))
    await host.execute(
        "UPDATE hosted_agents SET owner_id=? WHERE did=?",
        (successor.user_id, original.agent_id),
    )
    async with _store(host, successor) as second:
        await second.register_tool("PhotoFeature", "share")
        with pytest.raises(PermissionChangeRefused):
            await second.apply_permission_changes(plan, {}, validate=lambda: None)
        assert (
            await second.get_permission("PhotoFeature", "share") == PermissionLevel.ASK
        )
        assert not await second.get_audit_log()


@pytest.mark.parametrize("refusal", [PeerFeatureChangeRefused, HostAuthorityError])
@pytest.mark.parametrize("validation", [1, 2])
async def test_hosted_peer_revalidation_refusal_survives_clean_rollback(
    hosted, refusal, validation,
):
    host, owner, _ = hosted
    async with _store(host, owner) as writer, _store(host, owner) as reader:
        for store in (writer, reader):
            await store.register_tool("PhotoFeature", "share")
        proposal = {"share": "allow"}
        plan = await writer.preview_permission_changes("PhotoFeature", proposal)
        original = refusal("Authority changed during peer review")
        validations = 0

        def validate():
            nonlocal validations
            validations += 1
            if validations == validation:
                raise original

        with pytest.raises(refusal) as caught:
            await writer.apply_permission_changes(plan, {}, validate=validate)
        assert caught.value is original
        assert validations == validation
        # The second validation follows both writes. Neither can survive.
        assert await reader.preview_permission_changes("PhotoFeature", proposal) == plan
        assert not await reader.get_audit_log()


@pytest.mark.parametrize("cause", ["other", "control", "unknown", "rollback"])
async def test_hosted_peer_revalidation_never_normalizes_control_or_storage_errors(
    hosted, cause, monkeypatch,
):
    import asyncpg

    from tests.unit.test_execution_custody_review43_native import carries

    host, owner, _ = hosted
    async with _store(host, owner) as store:
        await store.register_tool("PhotoFeature", "share")
        plan = await store.preview_permission_changes("PhotoFeature", {"share": "allow"})
        original = PeerFeatureChangeRefused("Refused")
        if cause == "rollback":
            native_exit = asyncpg.transaction.Transaction.__aexit__
            lost = OSError("Lost rollback acknowledgement")

            async def lose_ack(tx, kind, error, traceback):
                result = await native_exit(tx, kind, error, traceback)
                if error is original and not tx._nested:
                    raise lost
                return result

            monkeypatch.setattr(asyncpg.transaction.Transaction, "__aexit__", lose_ack)

        def validate():
            if cause == "other":
                raise ValueError("Unclassified application failure")
            if cause == "control":
                raise original from ExecutionAuthorityError("Original custody denied")
            if cause == "rollback":
                raise original
            raise original from ExecutionCommitOutcomeError("unknown")

        with pytest.raises(TransactionError) as caught:
            await store.apply_permission_changes(plan, {}, validate=validate)
        if cause == "other":
            assert type(caught.value.__cause__) is ValueError
        elif cause == "rollback":
            assert carries(caught.value, original) and carries(caught.value, lost)
            assert is_execution_control_error(caught.value)
        else:
            assert caught.value.__cause__ is original
            assert is_execution_control_error(caught.value)
            assert execution_commit_outcome(caught.value) == ("unknown" if cause == "unknown" else None)


async def test_cancelled_batch_and_competing_revisions_keep_one_atomic_audit(hosted):
    host, owner, _ = hosted
    async with _store(host, owner) as one, _store(host, owner) as two:
        changes = {"find": "deny", "label": "allow"}
        for store in (one, two):
            for tool in changes:
                await store.register_tool("PhotoFeature", tool)
        plan = await one.preview_permission_changes("PhotoFeature", changes)
        validations = 0

        def cancel_before_commit():
            nonlocal validations
            validations += 1
            if validations == 2:
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await one.apply_permission_changes(plan, {}, validate=cancel_before_commit)
        assert validations == 2
        assert not await two.get_audit_log()
        assert await two.preview_permission_changes("PhotoFeature", changes) == plan
        results = await asyncio.gather(
            *(
                store.apply_permission_changes(plan, {}, validate=lambda: None)
                for store in (one, two)
            ),
            return_exceptions=True,
        )
        assert sum(result is None for result in results) == 1
        assert (
            sum(isinstance(result, PermissionChangeRefused) for result in results) == 1
        )
        (row,) = await two.get_audit_log()
        assert row["decision"] == "applied"
        for tool, level in changes.items():
            assert await one.get_permission("PhotoFeature", tool) == PermissionLevel(
                level
            )


@pytest.mark.parametrize("transfer", ["new_owner", "new_generation"])
async def test_stale_runtime_cannot_reuse_a_cached_allow_or_write_policy(
    hosted, transfer
):
    host, original, _ = hosted
    successor = (
        replace(original, user_id=str(uuid4()))
        if transfer == "new_owner"
        else replace(original, runtime_generation=original.runtime_generation + 1)
    )
    async with _store(host, original) as old:
        await old.set_permission(
            "PhotoFeature", "share", PermissionLevel.ALLOW, scope="session"
        )
        await old.set_permission("PhotoFeature", "label", PermissionLevel.ALLOW)
        await old.log_decision("PhotoFeature", "label", "tool_execution", "allowed")
        await host.execute(
            "UPDATE hosted_agents SET owner_id=?, generation=? WHERE did=?",
            (successor.user_id, successor.runtime_generation, original.agent_id),
        )
        with pytest.raises(ExecutionAuthorityError):
            await old.get_permission("PhotoFeature", "share")
        with pytest.raises(ExecutionAuthorityError):
            await old.set_global_auto_mode_scope("always")
        assert not old.get_global_auto_mode()
        with pytest.raises(ExecutionAuthorityError):
            await old.set_permission("PhotoFeature", "share", PermissionLevel.ALLOW)
        async with _store(host, successor) as new:
            assert not await new.get_permission_tree()
            assert not await new.get_audit_log()
            assert not new.get_global_auto_mode()


async def test_reject_missing_or_conflicting_host_authority(hosted):
    host, first, second = hosted
    for path in (None, "None", "", "   "):
        with pytest.raises(RuntimeError):
            PermissionStore(path)
    async with _runtime(host, first) as agent, _runtime(host, second) as other:
        for override in (
            {"did": second.agent_id},
            {"_raw_storage": None, "storage": None},
            {"_raw_storage": other._raw_storage},
            {"_execution_custody": None},
            {"_execution_custody": None, "storage_path": "fallback.db"},
        ):
            with pytest.raises(RuntimeError):
                PermissionStore.for_agent(SimpleNamespace(**(vars(agent) | override)))


async def test_hosted_postgres_without_authority_cannot_take_an_explicit_path(
    hosted, tmp_path
):
    host, owner, _ = hosted
    path = tmp_path / "wrong.db"
    async with _bound_runtime(host, owner, None) as agent:
        agent.isolated_runtime_hosted = True
        agent.storage_path = str(path)
        with pytest.raises(ExecutionAuthorityError):
            PermissionStore.for_agent(agent)
    assert not path.exists()


async def test_process_owned_postgres_preserves_local_policy_until_retirement(
    hosted, tmp_path
):
    host, owner, other = hosted
    path = str(tmp_path / "kestrel_prime.db")
    fence = ProcessRuntimeExecutionFence(agent_id=owner.agent_id)
    async with _bound_runtime(host, owner, ExecutionCustody(fence)) as agent:
        # AgentManager hosts isolated features on PostgreSQL even for the
        # built-in server with a per-agent local permissions file.
        agent.isolated_runtime_hosted = True
        agent.storage_path = path
        with pytest.raises(ExecutionAuthorityError):
            PermissionStore.for_agent(
                SimpleNamespace(**(vars(agent) | {"did": other.agent_id}))
            )
        store = await _open_store(agent)
        assert store.db_path == path
        await store.set_permission("PhotoFeature", "share", PermissionLevel.DENY)
        await store.set_permission(
            "PhotoFeature", "label", PermissionLevel.ALLOW, scope="session"
        )
        fence.retire()
        with pytest.raises(ExecutionAuthorityError):
            await store.get_permission("PhotoFeature", "label")
        with pytest.raises(ExecutionAuthorityError):
            await store.get_permission("PhotoFeature", "share")
        with pytest.raises(ExecutionAuthorityError):
            await store.set_permission("PhotoFeature", "share", PermissionLevel.ALLOW)
        with pytest.raises(ExecutionAuthorityError):
            PermissionStore.for_agent(agent)

    reopened = PermissionStore(path)
    await reopened.initialize()
    assert (
        await reopened.get_permission("PhotoFeature", "share") == PermissionLevel.DENY
    )


async def test_active_security_reinitialization_and_policy_readback(hosted):
    from starlette.requests import Request

    from kestrel_sovereign.endpoints.security import get_auto_mode

    host, owner, _ = hosted
    async with _runtime(host, owner) as agent, _store(host, owner) as operator:
        feature = SecurityFeature(agent)
        agent.features = {"SecurityFeature": feature}
        await feature.initialize()
        store = feature.permission_store
        queue = feature.approval_queue
        await store.set_permission(
            "PhotoFeature", "share", PermissionLevel.DENY, scope="session"
        )
        await feature.initialize()
        assert feature.permission_store is store
        assert feature.approval_queue is queue
        assert (
            await store.get_permission("PhotoFeature", "share") == PermissionLevel.DENY
        )
        request = Request({"type": "http", "state": {"agent": agent}})
        assert not (await get_auto_mode(request)).enabled
        await operator.set_global_auto_mode_scope("always")
        current = await get_auto_mode(request)
        assert current.enabled and current.scope == "always"
        await operator.set_global_auto_mode_scope("off")
        assert not (await get_auto_mode(request)).enabled
        agent._execution_custody.revoke("isolated owner retired")
        with pytest.raises(ExecutionAuthorityError):
            await get_auto_mode(request)
        with pytest.raises(ExecutionAuthorityError):
            await feature.initialize()


async def test_peer_review_detects_new_operator_grant_at_the_same_level(hosted):
    host, owner, _ = hosted
    key = ("PhotoFeature", "share")
    async with _store(host, owner) as reviewer, _store(host, owner) as operator:
        await reviewer.register_tool(*key, PermissionLevel.ALLOW)
        plan = await reviewer.preview_permission_changes("PhotoFeature", {"share": "ask"})
        await operator.set_permission(*key, PermissionLevel.ALLOW, operator_edit=True)
        with pytest.raises(PermissionChangeRefused, match="changed during review"):
            await reviewer.apply_permission_changes(plan, {}, validate=lambda: None)
        (preserved,) = await reviewer.permission_settings(*key)
        assert preserved.origin is PermissionOrigin.OPERATOR_EDIT
        assert not await reviewer.get_audit_log()


@pytest.mark.parametrize("tier", ["session", "always"])
async def test_rejected_auto_disable_still_revokes_local_authority(hosted, tier):
    host, owner, _ = hosted
    async with _runtime(host, owner) as agent:
        store = await _open_store(agent)
        await store.set_global_auto_mode_scope(tier)
        assert store.get_global_auto_mode()
        async with agent._raw_storage.db.transaction():
            with pytest.raises(RuntimeError, match="commit boundary"):
                await store.set_global_auto_mode_scope("off")
        assert not store.get_global_auto_mode()

        # The failed transaction never changed persistent policy. A fresh
        # read must distinguish that condition from a successful revocation.
        persisted = "always" if tier == "always" else "off"
        assert await store.read_global_auto_mode_scope() == persisted
        await store.set_global_auto_mode_scope("off")
        assert await store.read_global_auto_mode_scope() == "off"
