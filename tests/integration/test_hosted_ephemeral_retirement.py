"""Real tenant retirement on the original PostgreSQL generation and connection."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from uuid import uuid4

import pytest

from kestrel_sovereign.a2a.stores.unified.observability_store import ObservabilityStore
from kestrel_sovereign.execution_custody import ExecutionAuthorityError, execution_commit_outcome
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.privacy import PrivacyMode, get_privacy_preset
from kestrel_sovereign.storage.db.ephemeral_cleanup import _HostedEphemeralRetirement
from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage, PurgeOutcome
from tests.integration.test_execution_authority_postgres import native_pg as native_pg
from tests.integration.test_execution_custody_review56_pg import lose_native_ack
from tests.integration.test_hosted_permission_store import _open_store, _runtime, hosted as hosted

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@asynccontextmanager
async def _stint(hosted):
    host, owner, peer = hosted
    async with _runtime(host, owner) as agent:
        storage = agent._raw_storage
        await storage.initialize()
        security = SecurityFeature(agent)
        agent.features = {security.name: security}
        security.permission_store = await _open_store(agent)
        obs = ObservabilityStore(storage._backend, owns_backend=False)
        await obs.initialize()
        agent.observability_store = obs
        agent._privacy_mode = PrivacyMode.EPHEMERAL
        agent.privacy_config = get_privacy_preset("ephemeral")
        agent.storage = PrivacyEnforcingStorage(storage, agent._privacy_mode)
        agent.storage.set_observability_purge(
            partial(obs.purge_observability_since, agent_did=agent.did, agent_name=agent.did)
        )
        agent.storage._entered_ephemeral_at = (
            datetime.now(timezone.utc) - timedelta(minutes=1)
        ).strftime("%Y-%m-%d %H:%M:%S.%f")
        agent.storage._session_files["private"] = b"test"
        await storage.conversation.add_conversation("user", "synthetic leak")
        for label, did, when in (("old", owner.agent_id, "NOW()-INTERVAL '1 hour'"),
                                 ("other", peer.agent_id, "NOW()"), ("new", owner.agent_id, "NOW()")):
            await host.execute(
                f"INSERT INTO a2a_observability(id, agent_name, event_type, timestamp) VALUES (?, ?, 'metric', {when})",
                (label, did),
            )
            await host.execute(
                f"""INSERT INTO a2a_tool_dispatches(agent_did,turn_id,tool_name,adapter,args_redacted,
                    result_status,latency_ms,ts) VALUES (?,?,'test','test','{{}}','success',0,{when})""",
                (did, label),
            )
        yield agent


async def _purge(agent, retirement):
    return await KestrelAgent._purge_ephemeral_leaks(
        agent, reason="ephemeral-agent-shutdown", retirement=retirement,
    )


async def test_retirement_only_purges_original_ephemeral_stint(hosted):
    host, _, _ = hosted
    async with _stint(hosted) as agent:
        scope = agent._execution_custody
        # A custom callback on the live instance must not receive cleanup
        # authority, even when it replaces the canonical boot-time callback.
        def refused(_since):
            pytest.fail("invoked the injected observability callback")
        agent.storage.set_observability_purge(refused)
        retirement = _HostedEphemeralRetirement(agent, scope, reason="host shutdown")
        with pytest.raises(ExecutionAuthorityError):
            scope.require_work()
        report = await _purge(agent, retirement)
        assert not report.any_sweep_failed
        assert report["conversation_history"] == 1
        assert report["a2a_observability"] == report["a2a_tool_dispatches"] == 1
        assert agent.storage._entered_ephemeral_at is None
        assert not agent.storage._session_files
        assert not await host.fetch_val("SELECT COUNT(*) FROM conversation_history")
        for table, field in (("a2a_tool_dispatches", "turn_id"), ("a2a_observability", "id")):
            rows = await host.fetch_all(f"SELECT {field} FROM {table} ORDER BY {field}")
            assert [r[0] for r in rows] == ["old", "other"]
        owner_key = agent.features["SecurityFeature"].permission_store.owner_scope
        rows = await host.fetch_all(
            "SELECT owner_scope,decision,args_summary,user_choice,folded_args FROM hosted_security_audit_log"
        )
        assert [tuple(r) for r in rows] == [(owner_key, "leak_purged", None, None, "")]
        with pytest.raises(ExecutionAuthorityError):
            await agent._raw_storage._backend.fetch_val("SELECT 1")
        with pytest.raises(ExecutionAuthorityError):
            await _purge(agent, retirement)


async def test_missing_cutoff_never_falls_back_to_unscoped_deletion(hosted):
    host, _, _ = hosted
    async with _stint(hosted) as agent:
        agent.storage._entered_ephemeral_at = None
        retirement = _HostedEphemeralRetirement(agent, agent._execution_custody, reason="host shutdown")
        report = await _purge(agent, retirement)
        assert report.store_results["conversation_history"].outcome is PurgeOutcome.SKIPPED
        assert await host.fetch_val("SELECT COUNT(*) FROM conversation_history") == 1
        assert await host.fetch_val("SELECT COUNT(*) FROM a2a_tool_dispatches") == 3


async def test_failed_native_sweep_retains_cutoff_and_records_only_failure(hosted):
    host, _, _ = hosted
    async with _stint(hosted) as agent:
        cutoff = agent.storage._entered_ephemeral_at
        # A real late SQL failure aborts the transaction, including earlier
        # deletes. Neither the audit nor local publication may claim success.
        await host.execute("ALTER TABLE a2a_observability RENAME COLUMN agent_name TO old_name")
        retirement = _HostedEphemeralRetirement(agent, agent._execution_custody, reason="host shutdown")
        report = await _purge(agent, retirement)
        assert report.required_sweep_failed
        assert agent.storage._entered_ephemeral_at == cutoff
        assert agent.storage._session_files
        assert await host.fetch_val("SELECT COUNT(*) FROM conversation_history") == 1
        assert await host.fetch_val("SELECT COUNT(*) FROM a2a_tool_dispatches") == 3
        assert await host.fetch_val("SELECT decision FROM hosted_security_audit_log") == "purge_failed"


@pytest.mark.parametrize("failure", ["denied", "unknown", "generation", "owner", "cutoff", "authority"])
async def test_retirement_never_cleans_an_unproved_or_changed_scope(hosted, failure):
    host, owner, peer = hosted
    async with _stint(hosted) as agent:
        scope = agent._execution_custody
        if failure == "denied":
            scope.revoke("host shutdown")  # same reason alone must never admit
        if failure == "unknown":
            scope.preserve_commit_uncertainty("unknown")
        if failure == "authority":
            agent.did = peer.agent_id
        with pytest.raises(ExecutionAuthorityError):
            retirement = _HostedEphemeralRetirement(agent, scope, reason="host shutdown")
            if failure == "generation":
                await host.execute("UPDATE hosted_agents SET generation=2 WHERE did=?", (owner.agent_id,))
            if failure == "owner":
                await host.execute("UPDATE hosted_agents SET owner_id=? WHERE did=?", (str(uuid4()), owner.agent_id))
            if failure == "cutoff":
                agent.storage._entered_ephemeral_at = "2000-01-01 00:00:00.000000"
            await _purge(agent, retirement)
        with pytest.raises(ExecutionAuthorityError):
            scope.require_work()
        assert agent.storage._session_files
        assert await host.fetch_val("SELECT COUNT(*) FROM conversation_history") == 1
        assert await host.fetch_val("SELECT COUNT(*) FROM a2a_observability") == 3
        assert not await host.fetch_val("SELECT COUNT(*) FROM hosted_security_audit_log")


@pytest.mark.parametrize("boundary", ["commit", "release"])
async def test_hosted_retirement_ack_loss_retains_original_cutoff(hosted, monkeypatch, boundary):
    async with _stint(hosted) as agent:
        cutoff = agent.storage._entered_ephemeral_at
        retirement = _HostedEphemeralRetirement(agent, agent._execution_custody, reason="host shutdown")
        with monkeypatch.context() as faults:
            receipts = lose_native_ack(faults, boundary=boundary, original=OSError("lost native receipt"))
            with pytest.raises(BaseException) as caught:
                await _purge(agent, retirement)
        assert receipts == [True]
        assert execution_commit_outcome(caught.value) == ("unknown" if boundary == "commit" else "committed")
        assert agent.storage._entered_ephemeral_at == cutoff
        assert agent.storage._session_files
        with pytest.raises(ExecutionAuthorityError):
            await _purge(agent, retirement)
