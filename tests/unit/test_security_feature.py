"""
Unit Tests for Kestrel Security Feature.

Tests the security infrastructure:
- PermissionStore
- ApprovalQueue
- SecurityHook
- SecurityFeature
"""

import asyncio
import pytest
import pytest_asyncio
import tempfile
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, AsyncMock
from datetime import datetime, timedelta, timezone

# Registry to track stores for cleanup
_stores_to_close = []


@pytest.fixture(autouse=True)
def _cleanup_stores():
    """Clear store registry before each test."""
    _stores_to_close.clear()
    yield


@pytest_asyncio.fixture(autouse=True)
async def _async_cleanup_stores():
    """Async cleanup for stores after each test."""
    yield
    # Cancel any pending tasks that might be waiting
    for task in asyncio.all_tasks():
        if task.get_name().startswith('Task-') and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=0.1)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
    for store in _stores_to_close:
        try:
            if hasattr(store, 'close'):
                await store.close()
            elif hasattr(store, '_db') and store._db:
                await store._db.close()
        except Exception:
            pass
    _stores_to_close.clear()


def track_store(store):
    """Register a store for cleanup after the test."""
    _stores_to_close.append(store)
    return store


from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
    ToolPermission,
    FeaturePermissions,
    UnknownFeatureError,
)
from kestrel_sovereign.features.security.args_summary import (
    mask_sensitive,
    summarize_args,
)
from kestrel_sovereign.features.security.approval_queue import (
    ApprovalQueue,
    ApprovalRequest,
    DecisionResult,
)
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.spawn.feature import SpawnFeature
from kestrel_sdk.hooks.base import HookInput, HookEvent, PermissionDecision
from tests.shared.approval_deciders import SOVEREIGN_DECIDER


def _sovereign_approves(security):
    """Stand in for the Sovereign approving each ``set_permission`` change.

    These tests are about which names and levels the tool accepts. Who may
    approve a change, and that nothing is written until they do, is tested
    in ``tests/unit/test_security_policy_chat_path.py``.
    """
    security._sovereign_approval = AsyncMock(return_value=None)


# === PermissionStore Tests ===

class TestPermissionStore:
    """Tests for PermissionStore."""

    @pytest.fixture
    def db_path(self, tmp_path):
        """Create a temporary database path."""
        return str(tmp_path / "test_permissions.db")

    @pytest.fixture
    async def store(self, db_path):
        """Create and initialize a permission store."""
        store = track_store(PermissionStore(db_path))
        await store.initialize()
        yield store

    @pytest.mark.asyncio
    async def test_initialize_creates_tables(self, db_path):
        store = track_store(PermissionStore(db_path))
        await store.initialize()
        assert os.path.exists(db_path)

    @pytest.mark.asyncio
    async def test_register_tool(self, store):
        await store.register_tool(
            feature_name="WalletAgent",
            tool_name="get_balance",
            default_level=PermissionLevel.ASK,
        )

        level = await store.get_permission("WalletAgent", "get_balance")
        assert level == PermissionLevel.ASK

    @pytest.mark.asyncio
    async def test_set_permission(self, store):
        # Register first
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)

        # Change permission
        await store.set_permission(
            feature_name="WalletAgent",
            tool_name="get_balance",
            level=PermissionLevel.ALLOW,
        )

        level = await store.get_permission("WalletAgent", "get_balance")
        assert level == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_set_permission_with_scope(self, store):
        await store.register_tool("WalletAgent", "send_tokens", PermissionLevel.ASK)

        # Set with session scope
        await store.set_permission(
            feature_name="WalletAgent",
            tool_name="send_tokens",
            level=PermissionLevel.ALLOW,
            scope="session",
        )

        level = await store.get_permission("WalletAgent", "send_tokens")
        assert level == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_session_overrides(self, store):
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)

        # Set session override
        await store.set_permission(
            feature_name="WalletAgent",
            tool_name="get_balance",
            level=PermissionLevel.ALLOW,
            scope="session",
        )

        # Session override should take effect
        level = await store.get_permission("WalletAgent", "get_balance")
        assert level == PermissionLevel.ALLOW

        # Clear session overrides
        store.clear_session_overrides()

        # Should fall back to stored permission
        level = await store.get_permission("WalletAgent", "get_balance")
        assert level == PermissionLevel.ASK

    @pytest.mark.asyncio
    async def test_global_auto_mode_overrides_non_denied_permissions(self, store):
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)
        await store.register_tool("WalletAgent", "delete_everything", PermissionLevel.DENY)
        await store.register_tool("ShellFeature", "rm", PermissionLevel.ALWAYS_ASK)
        await store.register_tool("SearchFeature", "web_search", PermissionLevel.ALLOW)

        store.set_global_auto_mode(True)

        assert await store.get_permission("WalletAgent", "get_balance") == PermissionLevel.AUTO
        assert await store.get_permission("SearchFeature", "web_search") == PermissionLevel.ALLOW
        assert await store.get_permission("NewFeature", "new_tool") == PermissionLevel.AUTO
        assert await store.get_permission("WalletAgent", "delete_everything") == PermissionLevel.DENY
        assert await store.get_permission("ShellFeature", "rm") == PermissionLevel.ALWAYS_ASK

    # Global auto mode stands in for a missing human approver, so it rewrites
    # only the levels that would wait for one. An explicit operator ALLOW stays
    # ALLOW: a consumer that needs an *explicit* grant (the Workflows deadline
    # gate) could not see one when ALLOW came back as AUTO (#3503).
    _AUTO_MODE_RESOLUTION = [
        (PermissionLevel.ALLOW, PermissionLevel.ALLOW),
        (PermissionLevel.AUTO, PermissionLevel.AUTO),
        (PermissionLevel.ASK, PermissionLevel.AUTO),
        (PermissionLevel.SESSION, PermissionLevel.AUTO),
        (PermissionLevel.DENY, PermissionLevel.DENY),
        (PermissionLevel.ALWAYS_ASK, PermissionLevel.ALWAYS_ASK),
    ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("stored", "expected"), _AUTO_MODE_RESOLUTION)
    async def test_global_auto_mode_resolves_persisted_row(
        self, store, stored, expected
    ):
        await store.set_permission("WorkflowsFeature", "deadline", stored)
        store.set_global_auto_mode(True)

        assert await store.get_permission("WorkflowsFeature", "deadline") is expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("stored", "expected"), _AUTO_MODE_RESOLUTION)
    async def test_global_auto_mode_resolves_session_override(
        self, store, stored, expected
    ):
        await store.set_permission(
            "WorkflowsFeature", "deadline", PermissionLevel.ASK
        )
        await store.set_permission(
            "WorkflowsFeature", "deadline", stored, scope="session"
        )
        store.set_global_auto_mode(True)

        assert await store.get_permission("WorkflowsFeature", "deadline") is expected

    @pytest.mark.asyncio
    async def test_global_auto_mode_resolves_missing_row_to_auto(self, store):
        store.set_global_auto_mode(True)

        assert (
            await store.get_permission("WorkflowsFeature", "never_registered")
            is PermissionLevel.AUTO
        )

    @pytest.mark.asyncio
    async def test_always_scope_auto_mode_keeps_explicit_allow(self, store):
        """The persisted ``always`` tier is the one prod runs in."""
        await store.set_permission(
            "WorkflowsFeature", "deadline", PermissionLevel.ALLOW
        )
        await store.set_global_auto_mode_scope("always")

        assert (
            await store.get_permission("WorkflowsFeature", "deadline")
            is PermissionLevel.ALLOW
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stored", [level for level, _ in _AUTO_MODE_RESOLUTION])
    async def test_without_global_auto_mode_levels_are_returned_unchanged(
        self, store, stored
    ):
        await store.set_permission("WorkflowsFeature", "deadline", stored)
        await store.set_permission(
            "WorkflowsFeature", "session_tool", stored, scope="session"
        )

        assert await store.get_permission("WorkflowsFeature", "deadline") is stored
        assert (
            await store.get_permission("WorkflowsFeature", "session_tool") is stored
        )
        assert (
            await store.get_permission("WorkflowsFeature", "never_registered")
            is PermissionLevel.ASK
        )

    @pytest.mark.asyncio
    async def test_clear_session_overrides_disables_global_auto(self, store):
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)
        store.set_global_auto_mode(True)

        store.clear_session_overrides()

        assert store.get_global_auto_mode() is False
        assert await store.get_permission("WalletAgent", "get_balance") == PermissionLevel.ASK

    @pytest.mark.asyncio
    async def test_always_auto_survives_clear_session(self, store):
        """The persistent ('always') tier must outlive a session reset."""
        await store.set_global_auto_mode_scope("always")
        assert store.get_global_auto_mode_scope() == "always"

        store.clear_session_overrides()

        # Session tier cleared, but persistent Auto remains in effect.
        assert store.get_global_auto_mode() is True
        assert store.get_global_auto_mode_scope() == "always"

    @pytest.mark.asyncio
    async def test_always_auto_rehydrates_on_new_store(self, db_path):
        """Persistent Auto survives a 'restart' (a fresh store on the same DB)."""
        store_a = track_store(PermissionStore(db_path))
        await store_a.initialize()
        await store_a.set_global_auto_mode_scope("always")

        store_b = track_store(PermissionStore(db_path))
        await store_b.initialize()
        assert store_b.get_global_auto_mode() is True
        assert store_b.get_global_auto_mode_scope() == "always"

    @pytest.mark.asyncio
    async def test_session_scope_is_not_persisted(self, db_path):
        """The session tier must NOT rehydrate on a fresh store."""
        store_a = track_store(PermissionStore(db_path))
        await store_a.initialize()
        await store_a.set_global_auto_mode_scope("session")
        assert store_a.get_global_auto_mode_scope() == "session"

        store_b = track_store(PermissionStore(db_path))
        await store_b.initialize()
        assert store_b.get_global_auto_mode_scope() == "off"

    @pytest.mark.asyncio
    async def test_off_scope_clears_persisted_always(self, db_path):
        store_a = track_store(PermissionStore(db_path))
        await store_a.initialize()
        await store_a.set_global_auto_mode_scope("always")
        await store_a.set_global_auto_mode_scope("off")

        store_b = track_store(PermissionStore(db_path))
        await store_b.initialize()
        assert store_b.get_global_auto_mode_scope() == "off"

    @pytest.mark.asyncio
    async def test_session_scope_downgrades_persisted_always(self, db_path):
        """Explicitly choosing 'session' clears a previously persisted 'always'."""
        store_a = track_store(PermissionStore(db_path))
        await store_a.initialize()
        await store_a.set_global_auto_mode_scope("always")
        await store_a.set_global_auto_mode_scope("session")
        assert store_a.get_global_auto_mode_scope() == "session"

        store_b = track_store(PermissionStore(db_path))
        await store_b.initialize()
        assert store_b.get_global_auto_mode_scope() == "off"

    @pytest.mark.asyncio
    async def test_set_global_auto_mode_scope_rejects_invalid(self, store):
        with pytest.raises(ValueError):
            await store.set_global_auto_mode_scope("forever")

    @pytest.mark.asyncio
    async def test_set_feature_permission(self, store):
        # Register multiple tools
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)
        await store.register_tool("WalletAgent", "send_tokens", PermissionLevel.ASK)
        await store.register_tool("WalletAgent", "get_history", PermissionLevel.ASK)

        # Set all to ALLOW
        await store.set_feature_permission("WalletAgent", PermissionLevel.ALLOW)

        # Check all
        assert await store.get_permission("WalletAgent", "get_balance") == PermissionLevel.ALLOW
        assert await store.get_permission("WalletAgent", "send_tokens") == PermissionLevel.ALLOW
        assert await store.get_permission("WalletAgent", "get_history") == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_set_feature_permission_alias_resolves_and_writes_canonical(self, store):
        """F253: an alias spelling (``task_feature``) must resolve to the
        canonical tree group (``TaskFeature``) and write rows there — not
        silently no-op while confirming success."""
        await store.register_tool("TaskFeature", "run_task", PermissionLevel.ASK)
        await store.register_tool("TaskFeature", "cancel_task", PermissionLevel.ASK)

        # Snake-alias spelling — the read path resolves it, so the write path
        # must too.
        await store.set_feature_permission("task_feature", PermissionLevel.DENY)

        # Rows are readable under BOTH the canonical name and the alias
        # (the read path resolves variants), proving the write landed.
        assert await store.get_permission("TaskFeature", "run_task") == PermissionLevel.DENY
        assert await store.get_permission("TaskFeature", "cancel_task") == PermissionLevel.DENY
        assert await store.get_permission("task_feature", "run_task") == PermissionLevel.DENY

        # And the rows were written under the CANONICAL spelling, not the alias.
        tree = await store.get_permission_tree()
        names = {f.feature_name for f in tree}
        assert "TaskFeature" in names
        assert "task_feature" not in names

    @pytest.mark.asyncio
    async def test_set_feature_permission_unknown_raises(self, store):
        """F253: a truly-unknown feature must raise rather than log a false
        success and persist nothing."""
        with pytest.raises(UnknownFeatureError):
            await store.set_feature_permission(
                "NoSuchFeatureXyz", PermissionLevel.DENY
            )

    @pytest.mark.asyncio
    async def test_get_permission_tree(self, store):
        # Register tools
        await store.register_tool("WalletAgent", "get_balance", PermissionLevel.ALLOW)
        await store.register_tool("WalletAgent", "send_tokens", PermissionLevel.DENY)
        await store.register_tool("SearchFeature", "web_search", PermissionLevel.ASK)

        tree = await store.get_permission_tree()

        assert len(tree) == 2  # Two features
        wallet_feature = next(f for f in tree if f.feature_name == "WalletAgent")
        assert len(wallet_feature.tools) == 2
        assert wallet_feature.rollup_state == "mixed"

        search_feature = next(f for f in tree if f.feature_name == "SearchFeature")
        assert len(search_feature.tools) == 1
        assert search_feature.rollup_state == "ask_all"

    @pytest.mark.asyncio
    async def test_auto_permission_rolls_up(self, store):
        await store.register_tool("ComputeFeature", "run_script", PermissionLevel.AUTO)
        await store.register_tool("ComputeFeature", "list_scripts", PermissionLevel.AUTO)

        tree = await store.get_permission_tree()

        compute_feature = next(f for f in tree if f.feature_name == "ComputeFeature")
        assert compute_feature.rollup_state == "auto_all"
        assert {tool.level for tool in compute_feature.tools} == {PermissionLevel.AUTO}

    @pytest.mark.asyncio
    async def test_log_decision(self, store):
        await store.log_decision(
            feature_name="WalletAgent",
            tool_name="get_balance",
            action="tool_execution",
            decision="auto_allowed",
        )

        logs = await store.get_audit_log(limit=10)
        assert len(logs) == 1
        assert logs[0]["feature"] == "WalletAgent"
        assert logs[0]["tool"] == "get_balance"
        assert logs[0]["decision"] == "auto_allowed"

    @pytest.mark.asyncio
    async def test_get_audit_log_limit(self, store):
        # Log multiple decisions
        for i in range(15):
            await store.log_decision(
                feature_name=f"Feature{i}",
                tool_name="tool",
                action="test",
                decision="auto_allowed",
            )

        logs = await store.get_audit_log(limit=10)
        assert len(logs) == 10


# === ApprovalQueue Tests ===

class TestApprovalQueue:
    """Tests for ApprovalQueue."""

    @pytest.fixture
    def queue(self):
        """Create an approval queue."""
        return ApprovalQueue()

    @pytest.mark.asyncio
    async def test_request_approval_and_approve(self, queue):
        # Start approval request in background
        async def approve_later():
            await asyncio.sleep(0.1)
            # Find the request
            pending = queue.pending_requests
            assert len(pending) == 1
            await queue.submit_decision(pending[0].id, True, "session", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(approve_later())

        approved, scope = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="get_balance",
            tool_args={"test": True},
        )

        assert approved is True
        assert scope == "session"

    @pytest.mark.asyncio
    async def test_request_approval_and_deny(self, queue):
        async def deny_later():
            await asyncio.sleep(0.1)
            pending = queue.pending_requests
            assert len(pending) == 1
            await queue.submit_decision(pending[0].id, False, "denied", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(deny_later())

        approved, scope = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_tokens",
            tool_args={"amount": 100},
        )

        assert approved is False
        assert scope == "denied"

    @pytest.mark.asyncio
    async def test_submit_decision_is_idempotent(self, queue):
        """A second decision on the same request must be rejected.

        Closes the race that flaked test_fs_write_requires_real_approval
        on the v0.10.0 release-sign rerun: submit_decision() resolves
        resume_event but does not pop _pending — that pop happens in
        request_approval()'s finally-block on the awaiter's next tick.
        Without this guard, a polling responder (UI double-click,
        background poller) silently overwrites the user's first
        decision on every loop iteration that lands inside the race
        window.
        """
        async def respond_twice():
            await asyncio.sleep(0.05)
            pending = queue.pending_requests
            assert len(pending) == 1
            req_id = pending[0].id
            # First decision: approve once. Must succeed.
            result = await queue.submit_decision(req_id, True, "once", operator_caller=SOVEREIGN_DECIDER)
            assert result.in_memory is True
            assert result.persisted is True
            # Second decision: approve again with a different scope.
            # Must be rejected — same request, already decided.
            result = await queue.submit_decision(req_id, True, "session", operator_caller=SOVEREIGN_DECIDER)
            assert result.in_memory is False
            # Even an opposite decision must be rejected.
            result = await queue.submit_decision(req_id, False, "denied", operator_caller=SOVEREIGN_DECIDER)
            assert result.in_memory is False

        asyncio.create_task(respond_twice())

        approved, scope = await queue.request_approval(
            feature_name="ComputerUseFeature",
            tool_name="fs_write",
            tool_args={"path": "/tmp/x"},
        )

        # First decision wins; second/third are no-ops.
        assert approved is True
        assert scope == "once"

    @pytest.mark.asyncio
    async def test_approved_secret_arg_is_masked_in_audit_log(self, tmp_path):
        """F252: the queue's decision-persistence path must mask secret args
        before writing them to ``security_audit_log`` — the same masking the
        hook path applies. Previously the queue wrote raw args at rest."""
        store = track_store(PermissionStore(str(tmp_path / "perms.db")))
        await store.initialize()
        await store.register_tool("WalletAgent", "send_payment", PermissionLevel.ASK)
        queue = ApprovalQueue(permission_store=store)

        async def approve_later():
            await asyncio.sleep(0.05)
            pending = queue.pending_requests
            assert len(pending) == 1
            await queue.submit_decision(pending[0].id, True, "always", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(approve_later())

        approved, _ = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"api_key": "sk-live-SECRET", "amount": 100},
        )
        assert approved is True

        entries = await store.get_audit_log()
        assert entries, "expected an audit row for the approved call"
        summary = entries[0]["args_summary"]
        assert "sk-live-SECRET" not in summary
        assert "***MASKED***" in summary
        # Non-sensitive fields survive for triage.
        assert "100" in summary

    @pytest.mark.asyncio
    async def test_request_approval_timeout(self, queue):
        # Use very short timeout to test timeout behavior
        approved, scope = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="slow_operation",
            tool_args={},
            timeout=0.1,  # Pass timeout as parameter
        )

        assert approved is False
        assert scope == "timeout"

    @pytest.mark.asyncio
    async def test_test_instance_returns_no_approver_without_blocking(self, tmp_path):
        """#2029: a headless test instance must NOT block forever on an
        unanswerable approval. With no human attached, ``request_approval``
        short-circuits to a non-blocking ``(False, "no_approver")`` instead of
        queuing a request that nobody can decide (the exact spawn_agent hang).
        """
        store = track_store(PermissionStore(str(tmp_path / "perms.db")))
        await store.initialize()
        await store.register_tool("SpawnFeature", "spawn_agent", PermissionLevel.ASK)

        agent = MagicMock()
        agent.is_test_instance = True
        queue = ApprovalQueue(permission_store=store, agent=agent)

        # Must return promptly without anything ever submitting a decision.
        approved, scope = await asyncio.wait_for(
            queue.request_approval(
                feature_name="SpawnFeature",
                tool_name="spawn_agent",
                tool_args={"name": "child", "purpose": "x"},
            ),
            timeout=1.0,
        )

        assert approved is False
        assert scope == "no_approver"
        # Nothing was queued — the worker is not wedged.
        assert queue.pending_requests == []
        # Audited distinctly, NOT as a user denial (#1542).
        logs = await store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "no_approver"

    @pytest.mark.asyncio
    async def test_non_test_agent_still_queues_for_human(self, tmp_path):
        """A production/sovereign agent (``is_test_instance`` falsy) keeps the
        interactive behavior: the request is queued and waits for a human
        decision rather than short-circuiting (#2029 scope guard)."""
        store = track_store(PermissionStore(str(tmp_path / "perms.db")))
        await store.initialize()
        await store.register_tool("SpawnFeature", "spawn_agent", PermissionLevel.ASK)

        agent = MagicMock()
        agent.is_test_instance = False
        queue = ApprovalQueue(permission_store=store, agent=agent)

        async def approve_later():
            await asyncio.sleep(0.05)
            pending = queue.pending_requests
            assert len(pending) == 1
            await queue.submit_decision(pending[0].id, True, "once", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(approve_later())

        approved, scope = await queue.request_approval(
            feature_name="SpawnFeature",
            tool_name="spawn_agent",
            tool_args={"name": "child"},
        )

        assert approved is True
        assert scope == "once"

    @pytest.mark.asyncio
    async def test_non_interactive_caller_returns_no_approver_on_production_agent(
        self, tmp_path
    ):
        """#2111: a non-interactive caller (allow_blocking=False) must NOT block
        even on a PRODUCTION agent (is_test_instance falsy). A scheduler tick has
        no human to answer the queue, so an ASK-gated tool short-circuits to a
        non-blocking (False, "no_approver") instead of wedging the loop forever.
        """
        store = track_store(PermissionStore(str(tmp_path / "perms.db")))
        await store.initialize()
        await store.register_tool("SpawnFeature", "spawn_agent", PermissionLevel.ASK)

        agent = MagicMock()
        agent.is_test_instance = False  # production/sovereign agent
        queue = ApprovalQueue(permission_store=store, agent=agent)

        # Must return promptly with NO human decision and NOTHING queued.
        approved, scope = await asyncio.wait_for(
            queue.request_approval(
                feature_name="SpawnFeature",
                tool_name="spawn_agent",
                tool_args={"name": "child", "purpose": "x"},
                allow_blocking=False,
            ),
            timeout=1.0,
        )

        assert approved is False
        assert scope == "no_approver"
        assert queue.pending_requests == []

    @pytest.mark.asyncio
    async def test_cancel_request(self, queue):
        # Start a request
        request_task = asyncio.create_task(
            queue.request_approval("Feature", "tool", {})
        )

        await asyncio.sleep(0.05)
        pending = queue.pending_requests
        assert len(pending) == 1

        # Cancel it
        result = queue.cancel_request(pending[0].id)
        assert result is True

        approved, scope = await request_task
        assert approved is False

    @pytest.mark.asyncio
    async def test_cancel_all(self, queue):
        # Start multiple requests
        tasks = [
            asyncio.create_task(queue.request_approval(f"Feature{i}", "tool", {}))
            for i in range(3)
        ]

        await asyncio.sleep(0.05)
        assert len(queue.pending_requests) == 3

        # Cancel all
        count = queue.cancel_all()
        assert count == 3

        # All should return denied
        for task in tasks:
            approved, scope = await task
            assert approved is False

    @pytest.mark.asyncio
    async def test_callback_on_request(self):
        callback_calls = []

        async def callback(request: ApprovalRequest):
            callback_calls.append(request)

        queue = ApprovalQueue(on_request_added=callback)

        # Start request but cancel quickly
        request_task = asyncio.create_task(
            queue.request_approval("Feature", "tool", {"arg": "value"})
        )

        await asyncio.sleep(0.05)
        queue.cancel_all()
        await request_task

        assert len(callback_calls) == 1
        assert callback_calls[0].feature_name == "Feature"
        assert callback_calls[0].tool_args == {"arg": "value"}

    @pytest.mark.asyncio
    async def test_withdrawn_callback_fires_on_timeout(self):
        # #877: when ``request_approval`` exits via timeout (no user
        # submit), ``_on_request_withdrawn`` MUST fire so the UI can close
        # any modal showing this request — otherwise the user clicks
        # ""Approve"" on a stale modal and submits to a now-empty queue,
        # getting a 404 with a misleading ""expired"" message.
        added: list = []
        withdrawn: list = []

        async def on_added(req: ApprovalRequest):
            added.append(req)

        async def on_withdrawn(req: ApprovalRequest, reason: str):
            withdrawn.append((req, reason))

        queue = ApprovalQueue(
            on_request_added=on_added,
            on_request_withdrawn=on_withdrawn,
        )

        approved, scope = await queue.request_approval(
            "Feature", "tool", {}, timeout=0.05,
        )
        assert (approved, scope) == (False, "timeout")
        assert len(withdrawn) == 1
        assert withdrawn[0][0].id == added[0].id
        assert withdrawn[0][1] == "timeout"

    @pytest.mark.asyncio
    async def test_cancellation_keeps_request_alive_for_user(self):
        # New contract (replaces the old #877 spackle): when the
        # calling task is cancelled (HTTP stream dropped, browser
        # closed, user switched to a different agent in the
        # multi_agent), the request MUST survive in ``_pending`` so the
        # user's modal stays interactive. No ``approval_withdrawn``
        # event fires, because the user has not abandoned the
        # decision — only the agent's read of it.
        withdrawn: list = []

        async def on_withdrawn(req: ApprovalRequest, reason: str):
            withdrawn.append((req, reason))

        queue = ApprovalQueue(on_request_withdrawn=on_withdrawn)

        request_task = asyncio.create_task(
            queue.request_approval("Feature", "tool", {})
        )
        await asyncio.sleep(0.05)
        request_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request_task

        # Request stayed alive. No withdrawal event fired.
        assert len(queue._pending) == 1
        assert withdrawn == []

        # The user can still submit a decision against the surviving
        # request — exactly the "user comes back later" path that
        # the old behavior denied them.
        request_id = next(iter(queue._pending.keys()))
        result = await queue.submit_decision(
            request_id, approved=True, scope="once", operator_caller=SOVEREIGN_DECIDER,
        )
        assert result.in_memory is True

    @pytest.mark.asyncio
    async def test_sweep_stale_reaps_old_pending(self):
        # The cancellation-leaves-request-alive contract means
        # ``_pending`` grows when many agent tasks die before users
        # decide. ``sweep_stale(cutoff)`` is the operator's GC: pass
        # an explicit age cutoff, anything older gets reaped.
        from datetime import timedelta

        withdrawn: list = []

        async def on_withdrawn(req: ApprovalRequest, reason: str):
            withdrawn.append((req, reason))

        queue = ApprovalQueue(on_request_withdrawn=on_withdrawn)

        fresh = ApprovalRequest(
            id="fresh", feature_name="f", tool_name="t", tool_args={},
            created_at=datetime.now(timezone.utc),
        )
        ancient = ApprovalRequest(
            id="ancient", feature_name="f", tool_name="t", tool_args={},
            created_at=datetime.now(timezone.utc) - timedelta(hours=25),
        )
        queue._pending[fresh.id] = fresh
        queue._pending[ancient.id] = ancient

        # 24h cutoff: ancient is older, fresh isn't.
        reaped = await queue.sweep_stale(older_than_seconds=24 * 3600)
        assert reaped == 1
        assert "fresh" in queue._pending
        assert "ancient" not in queue._pending
        assert len(withdrawn) == 1
        assert withdrawn[0][0].id == "ancient"
        assert withdrawn[0][1] == "timeout"

    @pytest.mark.asyncio
    async def test_withdrawn_callback_does_not_fire_on_user_submit(self):
        # User-submitted decisions resolve via ``submit_decision`` which
        # sets ``resume_event``. The normal path runs, ``request_approval``
        # returns. The withdrawal callback must NOT fire — the modal
        # already closed when the user clicked.
        withdrawn: list = []

        async def on_withdrawn(req: ApprovalRequest, reason: str):
            withdrawn.append((req, reason))

        queue = ApprovalQueue(on_request_withdrawn=on_withdrawn)

        request_task = asyncio.create_task(
            queue.request_approval("Feature", "tool", {})
        )
        await asyncio.sleep(0.05)
        # Find the queued request and resolve it as if the user clicked.
        request_id = next(iter(queue._pending.keys()))
        result = await queue.submit_decision(
            request_id, approved=True, scope="once", operator_caller=SOVEREIGN_DECIDER
        )
        assert result.in_memory is True
        approved, scope = await request_task
        assert approved is True
        assert scope == "once"
        assert withdrawn == []  # no spurious withdrawal event


def _approval_queue_with_reply(permission_store, *, approved, scope):
    """Answer actual queue publication, independently of policy-read latency."""
    replies = []

    async def reply(request):
        pending = tuple(queue.pending_requests)
        result = await queue.submit_decision(request.id, approved, scope, operator_caller=SOVEREIGN_DECIDER)
        replies.append((request, pending, result))

    queue = ApprovalQueue(permission_store=permission_store, on_request_added=reply)
    return queue, replies


def _assert_queued_reply(replies):
    assert len(replies) == 1, "Approval decision bypassed actual queued request"
    request, pending, result = replies[0]
    assert any(member is request for member in pending)
    assert result.in_memory and result.persisted


# === SecurityHook Tests ===

class TestSecurityHook:
    """Tests for SecurityHook."""

    @pytest.fixture
    async def permission_store(self, tmp_path):
        """Create a permission store."""
        store = track_store(PermissionStore(str(tmp_path / "test.db")))
        await store.initialize()
        return store

    @pytest.fixture
    async def approval_queue(self, permission_store):
        """Create an approval queue wired to the permission store.

        Mirrors production wiring (SecurityFeature passes the store in)
        so the queue can persist scope choices and write audit rows
        centrally — see #785.
        """
        return ApprovalQueue(permission_store=permission_store)

    @pytest.fixture
    async def hook(self, permission_store, approval_queue):
        """Create a security hook."""
        return SecurityHook(permission_store, approval_queue)

    def test_security_hook_is_marked_awaits_user_input(
        self, permission_store, approval_queue,
    ):
        """SecurityHook blocks on a human decision, so the hook
        manager must NOT wrap it in ``asyncio.wait_for``. The
        ``awaits_user_input=True`` flag tells the manager to skip
        the watchdog. Without it, the manager's default 5s timeout
        cancelled the queue's await before the user could click —
        the actual driver of the "modal disappears in ~5 seconds"
        bug. Bumping the timeout to a bigger arbitrary number was
        spackle; the structural answer is to take the manager's
        clock off this hook entirely.
        """
        hook = SecurityHook(permission_store, approval_queue)
        assert hook.awaits_user_input is True, (
            "SecurityHook must declare awaits_user_input=True so the "
            "hook manager doesn't impose a timeout on a human "
            "response."
        )

    @pytest.mark.asyncio
    async def test_scheduler_session_ask_denies_without_blocking(
        self, hook, permission_store, approval_queue
    ):
        """#2111: an ASK-gated tool invoked on a scheduler tick (non-interactive
        session) must resolve to a non-blocking deny, not queue-and-wait forever.
        The fixture queue has no test-instance agent, so pre-fix this would hang
        on the production queue-and-wait path — the exact scheduler wedge."""
        await permission_store.register_tool(
            "SpawnFeature", "spawn_agent", PermissionLevel.ASK
        )
        input = HookInput(
            session_id="scheduler",  # matches SchedulerFeature's tick session
            hook_event_name="PreToolUse",
            tool_name="spawn_agent",
            feature_name="SpawnFeature",
            tool_input={"name": "child"},
        )

        output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert output.continue_execution is False  # blocked (deny)
        assert output.permission_decision == PermissionDecision.DENY
        # Nothing left queued — the scheduler loop is not wedged.
        assert approval_queue.pending_requests == []

    @pytest.mark.asyncio
    async def test_a_feature_lifecycle_call_is_denied_not_queued(
        self, hook, permission_store, approval_queue
    ):
        """#3280. A feature's ready hook runs before the host serves HTTP, so an
        approval it waits on can never be answered -- the Approvals surface is
        served by the server that has not started. It must get the scheduler's
        guarantee: a non-blocking deny with nothing left queued. Under its OWN
        id, so the audit row says who actually called."""
        from kestrel_sovereign.features.security.hooks import (
            FEATURE_LIFECYCLE_SESSION_ID,
            NON_INTERACTIVE_SESSION_IDS,
        )

        await permission_store.register_tool(
            "WorkflowsFeature", "workflow_define", PermissionLevel.ASK
        )
        input = HookInput(
            session_id=FEATURE_LIFECYCLE_SESSION_ID,
            hook_event_name="PreToolUse",
            tool_name="workflow_define",
            feature_name="WorkflowsFeature",
            tool_input={"spec": {}},
        )

        output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert FEATURE_LIFECYCLE_SESSION_ID in NON_INTERACTIVE_SESSION_IDS
        assert FEATURE_LIFECYCLE_SESSION_ID != "scheduler"
        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY
        assert approval_queue.pending_requests == []

    def test_the_feature_lifecycle_id_is_a_stable_contract(self):
        """Feature packages hard-code this string: they cannot import it
        without raising their core floor, and raising it strands them on any
        host whose core is older. So the value itself is the contract."""
        from kestrel_sovereign.features.security.hooks import (
            FEATURE_LIFECYCLE_SESSION_ID,
        )

        assert FEATURE_LIFECYCLE_SESSION_ID == "feature-lifecycle"

    def test_scheduler_session_id_pinned_to_non_interactive_set(self):
        """Drift guard: the SchedulerFeature tags ticks with a session id that
        MUST be in NON_INTERACTIVE_SESSION_IDS, or the #2111 wedge returns. Pins
        both ends so renaming one without the other fails here, not in prod."""
        import kestrel_sovereign.features.scheduler.feature as sched
        from kestrel_sovereign.features.security.hooks import (
            NON_INTERACTIVE_SESSION_IDS,
        )
        src = Path(sched.__file__).read_text()
        assert 'session_id="scheduler"' in src, (
            "SchedulerFeature no longer tags ticks session_id='scheduler'; "
            "update NON_INTERACTIVE_SESSION_IDS to match."
        )
        assert "scheduler" in NON_INTERACTIVE_SESSION_IDS

    @staticmethod
    def _signal_chain():
        from kestrel_sdk.signals import CausationFrame

        return [
            CausationFrame(
                agent_id="did:test:nellie",
                source="a2a.task_submitted",
                signal_id="sig-question",
                turn_id=None,
                depth=1,
                emitted_at=datetime(2026, 10, 2, tzinfo=timezone.utc),
            )
        ]

    @pytest.mark.asyncio
    async def test_a_signal_driven_turn_is_denied_not_queued(
        self, hook, permission_store, approval_queue
    ):
        """#3439. An A2A-task or wake turn has nobody in its conversation to
        answer an approval, and it waits holding the agent's conversation lock,
        so one unanswered ASK stopped every later turn the agent had. It must
        resolve as no_approver at once, with nothing left queued, and tell the
        model which tool needs operator approval."""
        from kestrel_sovereign.agent.turn_lifecycle import bind_current_chain

        await permission_store.register_tool(
            "MemoryFeature", "memory_status", PermissionLevel.ASK
        )
        input = HookInput(
            session_id="a2a-session-23823405",
            hook_event_name="PreToolUse",
            tool_name="memory_status",
            feature_name="MemoryFeature",
            tool_input={},
        )

        with bind_current_chain(self._signal_chain()):
            output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY
        assert approval_queue.pending_requests == []
        assert "MemoryFeature.memory_status" in output.permission_reason
        assert "requires operator approval" in output.permission_reason
        assert "signal" in output.permission_reason
        assert "KESTREL_TEST_AUTO_APPROVE" not in output.permission_reason
        logs = await permission_store.get_audit_log(limit=10)
        assert [row["decision"] for row in logs] == ["no_approver"]

    @pytest.mark.asyncio
    async def test_a_direct_user_turn_still_queues_and_waits(
        self, hook, permission_store, approval_queue
    ):
        """The Sovereign answers a direct user turn's approval through the
        approval panel, so with no causation chain bound the hook still queues
        and waits for that decision (#3439 leaves this path alone)."""
        from kestrel_sovereign.agent.turn_lifecycle import (
            current_turn_is_signal_driven,
        )

        await permission_store.register_tool(
            "MemoryFeature", "memory_status", PermissionLevel.ASK
        )
        input = HookInput(
            session_id="chat-session",
            hook_event_name="PreToolUse",
            tool_name="memory_status",
            feature_name="MemoryFeature",
            tool_input={},
        )

        assert current_turn_is_signal_driven() is False
        pending = asyncio.create_task(hook.execute(input))
        for _ in range(100):
            if approval_queue.pending_requests:
                break
            await asyncio.sleep(0.01)
        assert len(approval_queue.pending_requests) == 1
        assert not pending.done()

        request = approval_queue.pending_requests[0]
        await approval_queue.submit_decision(request.id, approved=True, operator_caller=SOVEREIGN_DECIDER)
        output = await asyncio.wait_for(pending, timeout=1.0)

        assert output.permission_decision == PermissionDecision.ALLOW
        assert approval_queue.pending_requests == []

    @pytest.mark.asyncio
    async def test_a_scheduler_denial_names_the_tool_and_operator_approval(
        self, hook, permission_store, approval_queue
    ):
        """The non-interactive session ids keep their non-blocking deny, and
        the text the model sees says which tool needs operator approval
        without blaming a test instance that is not one (#3439)."""
        await permission_store.register_tool(
            "SpawnFeature", "spawn_agent", PermissionLevel.ASK
        )
        input = HookInput(
            session_id="scheduler",
            hook_event_name="PreToolUse",
            tool_name="spawn_agent",
            feature_name="SpawnFeature",
            tool_input={"name": "child"},
        )

        output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert output.permission_decision == PermissionDecision.DENY
        assert approval_queue.pending_requests == []
        assert "SpawnFeature.spawn_agent" in output.permission_reason
        assert "requires operator approval" in output.permission_reason
        assert "'scheduler'" in output.permission_reason
        assert "KESTREL_TEST_AUTO_APPROVE" not in output.permission_reason

    @pytest.mark.asyncio
    async def test_a_headless_test_instance_keeps_its_auto_approve_hint(
        self, permission_store
    ):
        """A direct turn on a headless test instance is short-circuited by the
        queue, not by the hook, and the hint about KESTREL_TEST_AUTO_APPROVE
        still applies to it (#2029)."""
        queue = ApprovalQueue(
            permission_store=permission_store,
            agent=MagicMock(is_test_instance=True),
        )
        hook = SecurityHook(permission_store, queue)
        await permission_store.register_tool(
            "SpawnFeature", "spawn_agent", PermissionLevel.ASK
        )
        input = HookInput(
            session_id="chat-session",
            hook_event_name="PreToolUse",
            tool_name="spawn_agent",
            feature_name="SpawnFeature",
            tool_input={"name": "child"},
        )

        output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert output.permission_decision == PermissionDecision.DENY
        assert queue.pending_requests == []
        assert "SpawnFeature.spawn_agent" in output.permission_reason
        assert "requires operator approval" in output.permission_reason
        assert "KESTREL_TEST_AUTO_APPROVE=1" in output.permission_reason

    @pytest.mark.asyncio
    async def test_auto_allow(self, hook, permission_store):
        await permission_store.register_tool(
            "WalletAgent", "get_balance", PermissionLevel.ALLOW
        )

        input = HookInput(
            session_id="test",
            hook_event_name="PreToolUse",
            tool_name="get_balance",
            feature_name="WalletAgent",
            tool_input={},
        )

        output = await hook.execute(input)
        assert output.continue_execution is True
        assert output.permission_decision == PermissionDecision.ALLOW

    @pytest.mark.asyncio
    async def test_auto_mode_allows_without_queue_and_audits_distinctly(
        self, hook, permission_store, approval_queue
    ):
        await permission_store.register_tool(
            "WalletAgent", "get_balance", PermissionLevel.AUTO
        )

        input = HookInput(
            session_id="test",
            hook_event_name="PreToolUse",
            tool_name="get_balance",
            feature_name="WalletAgent",
            tool_input={},
        )

        output = await hook.execute(input)

        assert output.continue_execution is True
        assert output.permission_decision == PermissionDecision.ALLOW
        assert approval_queue.pending_requests == []

        logs = await permission_store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "auto_mode_allowed"
        assert logs[0]["user_choice"] == "constitutional_honesty_unflagged"

    @pytest.mark.asyncio
    async def test_explicit_allow_under_global_auto_mode_is_audited_as_allow(
        self, hook, permission_store, approval_queue
    ):
        """#3503: auto mode no longer relabels the operator's explicit grant."""
        await permission_store.set_permission(
            "WorkflowsFeature",
            "workflow_await_signal_deadline",
            PermissionLevel.ALLOW,
        )
        permission_store.set_global_auto_mode(True)

        output = await hook.execute(
            HookInput(
                session_id="test",
                hook_event_name="PreToolUse",
                tool_name="workflow_await_signal_deadline",
                feature_name="WorkflowsFeature",
                tool_input={},
            )
        )

        assert output.continue_execution is True
        assert output.permission_decision == PermissionDecision.ALLOW
        assert approval_queue.pending_requests == []

        logs = await permission_store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "auto_allowed"
        assert logs[0]["user_choice"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy_gated", [False, True])
    async def test_always_ask_prompts_under_global_auto_mode(
        self, permission_store, monkeypatch, policy_gated
    ):
        await permission_store.register_tool("ShellFeature", "rm", PermissionLevel.ALWAYS_ASK)
        permission_store.set_global_auto_mode(True)
        queue, replies = _approval_queue_with_reply(permission_store, approved=True, scope="once")
        hook = SecurityHook(permission_store, queue)
        entered, release = asyncio.Event(), asyncio.Event()
        original = permission_store.get_permission

        async def gated_permission(*args, **kwargs):
            result = await original(*args, **kwargs)
            entered.set()
            await release.wait()
            return result

        if policy_gated:
            monkeypatch.setattr(permission_store, "get_permission", gated_permission)
        operation = asyncio.create_task(
            hook.execute(HookInput(
                session_id="test", hook_event_name="PreToolUse", tool_name="rm",
                feature_name="ShellFeature", tool_input={"command": "rm /tmp/outside-workspace"},
            )),
            name="security-approval-test",
        )
        try:
            async with asyncio.timeout(5):
                if policy_gated:
                    await entered.wait()
                    assert replies == [] and not operation.done()
                    release.set()
                output = await operation
            assert output.continue_execution is True
            assert output.permission_decision == PermissionDecision.ALLOW
            _assert_queued_reply(replies)
            assert queue.pending_requests == []
        finally:
            release.set()
            if not operation.done():
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_auto_deny(self, hook, permission_store):
        await permission_store.register_tool(
            "WalletAgent", "delete_everything", PermissionLevel.DENY
        )

        input = HookInput(
            session_id="test",
            hook_event_name="PreToolUse",
            tool_name="delete_everything",
            feature_name="WalletAgent",
            tool_input={},
        )

        output = await hook.execute(input)
        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY

    @pytest.mark.asyncio
    async def test_destructive_memory_tool_routes_to_approval_and_denies(self, permission_store):
        """A destructive memory tool remains behind the actual approval queue."""
        await permission_store.register_tool("MemoryFeature", "purge_conversation", PermissionLevel.ALWAYS_ASK)
        queue, replies = _approval_queue_with_reply(permission_store, approved=False, scope="user_denied")
        hook = SecurityHook(permission_store, queue)
        output = await hook.execute(HookInput(
            session_id="test", hook_event_name="PreToolUse", tool_name="purge_conversation",
            feature_name="MemoryFeature", tool_input={"session_id": "abc", "confirm": True},
        ))
        _assert_queued_reply(replies)
        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY

    @pytest.mark.asyncio
    async def test_ask_mode_approve(self, permission_store):
        await permission_store.register_tool("WalletAgent", "send_tokens", PermissionLevel.ASK)
        queue, replies = _approval_queue_with_reply(permission_store, approved=True, scope='once')
        hook = SecurityHook(permission_store, queue)
        output = await hook.execute(HookInput(
            session_id="test", hook_event_name="PreToolUse", tool_name="send_tokens",
            feature_name="WalletAgent", tool_input={"amount": 50},
        ))
        _assert_queued_reply(replies)
        assert output.continue_execution is True
        assert output.permission_decision == PermissionDecision.ALLOW

    @pytest.mark.asyncio
    async def test_ask_mode_deny(self, permission_store):
        await permission_store.register_tool("WalletAgent", "send_tokens", PermissionLevel.ASK)
        queue, replies = _approval_queue_with_reply(permission_store, approved=False, scope='denied')
        hook = SecurityHook(permission_store, queue)
        output = await hook.execute(HookInput(
            session_id="test", hook_event_name="PreToolUse", tool_name="send_tokens",
            feature_name="WalletAgent", tool_input={"amount": 50},
        ))
        _assert_queued_reply(replies)
        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY

    @pytest.mark.asyncio
    async def test_ask_mode_headless_test_instance_denies_non_blocking(
        self, permission_store
    ):
        """#2029: an ASK-gated tool on a headless test instance returns a
        non-blocking DENY (requires-approval / no approver) instead of queuing
        forever. This is what stops a single spawn_agent call from wedging the
        agent's request worker until restart.
        """
        await permission_store.register_tool(
            "SpawnFeature", "spawn_agent", PermissionLevel.ASK
        )
        agent = MagicMock()
        agent.is_test_instance = True
        queue = ApprovalQueue(permission_store=permission_store, agent=agent)
        hook = SecurityHook(permission_store, queue)

        input = HookInput(
            session_id="test",
            hook_event_name="PreToolUse",
            tool_name="spawn_agent",
            feature_name="SpawnFeature",
            tool_input={"name": "child", "purpose": "x"},
        )

        output = await asyncio.wait_for(hook.execute(input), timeout=1.0)

        assert output.continue_execution is False
        assert output.permission_decision == PermissionDecision.DENY
        # No request was ever queued.
        assert queue.pending_requests == []

    @pytest.mark.asyncio
    async def test_ask_approve_always_updates_permission(self, permission_store):
        await permission_store.register_tool("WalletAgent", "get_balance", PermissionLevel.ASK)
        queue, replies = _approval_queue_with_reply(permission_store, approved=True, scope="always")
        hook = SecurityHook(permission_store, queue)
        await hook.execute(HookInput(
            session_id="test", hook_event_name="PreToolUse", tool_name="get_balance",
            feature_name="WalletAgent", tool_input={},
        ))
        _assert_queued_reply(replies)
        level = await permission_store.get_permission("WalletAgent", "get_balance")
        assert level == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_mask_sensitive_data(self, hook):
        sensitive_data = {
            "password": "secret123",
            "api_key": "sk-abc123",
            "user": "john",
            "nested": {"token": "tok-xyz"},
        }

        masked = hook._mask_sensitive(sensitive_data)

        assert masked["password"] == "***MASKED***"
        assert masked["api_key"] == "***MASKED***"
        assert masked["user"] == "john"  # Not sensitive
        assert masked["nested"]["token"] == "***MASKED***"


# === Integration Test ===

class TestSecurityIntegration:
    """Integration tests for the security system."""

    @pytest.fixture
    async def setup(self, tmp_path):
        """Set up the full security stack with the queue wired to the store
        (matches production wiring per #785 — the queue owns scope
        persistence and audit-row writes)."""
        db_path = str(tmp_path / "test.db")
        store = track_store(PermissionStore(db_path))
        await store.initialize()

        queue = ApprovalQueue(permission_store=store)
        hook = SecurityHook(store, queue)

        return store, queue, hook

    @pytest.mark.asyncio
    async def test_full_approval_flow(self, setup):
        store, _, _ = setup
        await store.register_tool("MCPAgent", "execute_server", PermissionLevel.ASK)
        queue, replies = _approval_queue_with_reply(store, approved=True, scope="session")
        hook = SecurityHook(store, queue)
        output = await hook.execute(HookInput(
            session_id="test-session", hook_event_name="PreToolUse", tool_name="execute_server",
            feature_name="MCPAgent", tool_input={"server": "test-server"},
        ))
        _assert_queued_reply(replies)
        assert output.continue_execution is True
        logs = await store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "user_approved"
        assert logs[0]["user_choice"] == "session"


class TestApprovalQueueScopePersistence:
    """Regression suite for #785.

    Six features (code_edit, compute, keys, reflection.*) call
    ``ApprovalQueue.request_approval`` directly without going through
    ``SecurityHook``.  Before #785 they all discarded the user's scope,
    so "This Session" / "Always" never stuck.  These tests pin that the
    queue itself now persists scope and writes audit rows whenever a
    ``permission_store`` is wired in.
    """

    @pytest.fixture
    async def store(self, tmp_path):
        from kestrel_sovereign.features.security.permissions import PermissionStore
        s = PermissionStore(str(tmp_path / "scope.db"))
        await s.initialize()
        return s

    @pytest.fixture
    def queue_with_store(self, store):
        return ApprovalQueue(permission_store=store)

    @pytest.fixture
    def queue_without_store(self):
        return ApprovalQueue()

    @pytest.mark.asyncio
    async def test_global_auto_mode_direct_request_approval_does_not_prompt(
        self, store
    ):
        """Direct ApprovalQueue callers must honor global Auto too.

        Several features call ``request_approval`` directly instead of going
        through SecurityHook. Global Auto is only global if this path bypasses
        the human queue as well.
        """
        request_added = False

        async def on_request_added(_request):
            nonlocal request_added
            request_added = True

        queue = ApprovalQueue(
            on_request_added=on_request_added,
            permission_store=store,
        )
        await store.register_tool("ComputeFeature", "run_script", PermissionLevel.ASK)
        store.set_global_auto_mode(True)

        approved, scope = await queue.request_approval(
            feature_name="ComputeFeature",
            tool_name="run_script",
            tool_args={"script_id": "s-auto"},
        )

        assert approved is True
        assert scope == "auto"
        assert request_added is False
        assert queue.pending_requests == []

        logs = await store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "auto_mode_allowed"
        assert logs[0]["user_choice"] == "constitutional_honesty_unflagged"

    @pytest.mark.asyncio
    async def test_global_auto_mode_direct_request_approval_allows_explicit_allow(
        self, store
    ):
        """An explicit ALLOW reads as ALLOW under auto mode (#3503), and must
        still skip the human queue exactly as it did when it read as AUTO."""
        request_added = False

        async def on_request_added(_request):
            nonlocal request_added
            request_added = True

        auto_policy = MagicMock()
        auto_policy.evaluate = AsyncMock(
            side_effect=AssertionError("auto mode must resolve before the allowlist")
        )
        queue = ApprovalQueue(
            on_request_added=on_request_added,
            permission_store=store,
            auto_approve_policy=auto_policy,
        )
        await store.set_permission("ComputeFeature", "run_script", PermissionLevel.ALLOW)
        store.set_global_auto_mode(True)

        approved, scope = await queue.request_approval(
            feature_name="ComputeFeature",
            tool_name="run_script",
            tool_args={"script_id": "s-allow"},
            timeout=0.01,
        )

        assert approved is True
        assert scope == "auto"
        assert request_added is False
        assert queue.pending_requests == []
        auto_policy.evaluate.assert_not_awaited()

        logs = await store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "auto_allowed"
        assert logs[0]["user_choice"] is None

    @pytest.mark.asyncio
    async def test_global_auto_mode_direct_request_approval_respects_deny(
        self, store
    ):
        queue = ApprovalQueue(permission_store=store)
        await store.register_tool(
            "WalletAgent",
            "delete_everything",
            PermissionLevel.DENY,
        )
        store.set_global_auto_mode(True)

        approved, scope = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="delete_everything",
            tool_args={},
        )

        assert approved is False
        assert scope == "denied"
        assert queue.pending_requests == []

        logs = await store.get_audit_log(limit=1)
        assert logs[0]["decision"] == "auto_denied"

    @pytest.mark.asyncio
    async def test_global_auto_mode_direct_request_approval_always_ask_prompts(
        self, store
    ):
        request_added = False

        async def on_request_added(_request):
            nonlocal request_added
            request_added = True

        auto_policy = MagicMock()
        auto_policy.evaluate = AsyncMock(
            side_effect=AssertionError("ALWAYS_ASK must not reach auto-approve")
        )
        queue = ApprovalQueue(
            on_request_added=on_request_added,
            permission_store=store,
            auto_approve_policy=auto_policy,
        )
        await store.register_tool(
            "codex_native",
            "commandExecution",
            PermissionLevel.ALWAYS_ASK,
        )
        store.set_global_auto_mode(True)

        approved, scope = await queue.request_approval(
            feature_name="codex_native",
            tool_name="commandExecution",
            tool_args={"command": "rm /etc/passwd"},
            timeout=0.01,
        )

        assert approved is False
        assert scope == "timeout"
        assert request_added is True
        assert queue.pending_requests == []
        auto_policy.evaluate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_session_scope_persists_via_direct_caller(self, queue_with_store, store):
        """A direct ``request_approval`` call (the path used by code_edit,
        compute, keys, reflection.*) with scope='session' must produce a
        SESSION-level permission so the next call doesn't re-prompt."""
        async def approve_session(request):
            assert queue_with_store.pending_requests == [request]
            await queue_with_store.submit_decision(request.id, True, "session", operator_caller=SOVEREIGN_DECIDER)

        queue_with_store.set_callback(approve_session)
        approved, scope = await queue_with_store.request_approval(
            feature_name="code_edit",
            tool_name="code_edit",
            tool_args={"path": "foo.py"},
        )

        assert approved is True
        assert scope == "session"
        # Permission persisted as ALLOW so the second call short-circuits.
        level = await store.get_permission("code_edit", "code_edit")
        from kestrel_sovereign.features.security.permissions import PermissionLevel
        assert level == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_always_scope_persists_via_direct_caller(self, queue_with_store, store):
        async def approve_always(request):
            await queue_with_store.submit_decision(request.id, True, "always", operator_caller=SOVEREIGN_DECIDER)

        queue_with_store.set_callback(approve_always)
        approved, scope = await queue_with_store.request_approval(
            feature_name="compute",
            tool_name="execute_script",
            tool_args={"script": "x.py"},
        )

        assert approved is True
        assert scope == "always"
        from kestrel_sovereign.features.security.permissions import PermissionLevel
        # ALWAYS goes to the SQLite row (not just the in-memory session dict).
        # We can verify via raw SQL — bypassing the in-memory session cache.
        import aiosqlite
        async with aiosqlite.connect(store.db_path) as db:
            cursor = await db.execute(
                "SELECT level FROM security_permissions WHERE feature_name=? AND tool_name=?",
                ("compute", "execute_script"),
            )
            row = await cursor.fetchone()
        assert row is not None
        assert row[0] == "allow"

    @pytest.mark.asyncio
    async def test_once_scope_does_not_persist(self, queue_with_store, store):
        """``scope='once'`` should grant the current call but NOT persist —
        the user explicitly asked for one-time approval."""
        async def approve_once(request):
            await queue_with_store.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)

        queue_with_store.set_callback(approve_once)
        approved, _ = await queue_with_store.request_approval(
            feature_name="keys",
            tool_name="set_key",
            tool_args={"provider": "openai"},
        )

        assert approved is True
        from kestrel_sovereign.features.security.permissions import PermissionLevel
        level = await store.get_permission("keys", "set_key")
        assert level == PermissionLevel.ASK  # Default — nothing persisted.

    @pytest.mark.asyncio
    async def test_every_decision_writes_audit_row(self, queue_with_store, store):
        """Audit log MUST capture every popup decision regardless of scope
        or which caller fired the request — the empty audit log on real
        agents was the most visible symptom of #785."""
        async def approve_session(request):
            await queue_with_store.submit_decision(request.id, True, "session", operator_caller=SOVEREIGN_DECIDER)

        queue_with_store.set_callback(approve_session)
        await queue_with_store.request_approval(
            feature_name="reflection",
            tool_name="self_model",
            tool_args={},
        )

        logs = await store.get_audit_log(limit=5)
        assert any(
            log["decision"] == "user_approved"
            and log["user_choice"] == "session"
            and log["feature"] == "reflection"
            and log["tool"] == "self_model"
            for log in logs
        )

    @pytest.mark.asyncio
    async def test_submit_decision_reports_persistence_failure(
        self, queue_with_store, store
    ):
        async def fail_set_permission(*args, **kwargs):
            raise RuntimeError("permission store write failed")

        store.set_permission = fail_set_permission

        request_task = asyncio.create_task(
            queue_with_store.request_approval(
                feature_name="reflection",
                tool_name="self_model",
                tool_args={},
            )
        )
        await asyncio.sleep(0.05)
        pending = queue_with_store.pending_requests

        result = await queue_with_store.submit_decision(
            pending[0].id, True, "session", operator_caller=SOVEREIGN_DECIDER
        )
        approved, scope = await request_task

        assert result.in_memory is True
        assert result.persisted is False
        assert "permission store write failed" in result.error
        assert approved is True
        assert scope == "session"

    @pytest.mark.asyncio
    async def test_user_denied_writes_audit_row(self, queue_with_store, store):
        async def deny():
            await asyncio.sleep(0.05)
            pending = queue_with_store.pending_requests
            await queue_with_store.submit_decision(pending[0].id, False, "denied", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(deny())
        approved, _ = await queue_with_store.request_approval(
            feature_name="code_edit",
            tool_name="code_commit",
            tool_args={},
        )

        assert approved is False
        logs = await store.get_audit_log(limit=5)
        assert any(
            log["decision"] == "user_denied" and log["feature"] == "code_edit"
            for log in logs
        )

    @pytest.mark.asyncio
    async def test_timeout_writes_audit_row(self, queue_with_store, store):
        approved, scope = await queue_with_store.request_approval(
            feature_name="code_edit",
            tool_name="code_test",
            tool_args={},
            timeout=0.05,
        )

        assert approved is False
        assert scope == "timeout"
        logs = await store.get_audit_log(limit=5)
        assert any(log["decision"] == "timeout" for log in logs)

    @pytest.mark.asyncio
    async def test_queue_without_store_remains_compatible(self, queue_without_store):
        """ApprovalQueue must remain usable without a permission_store
        (legacy callers / standalone tests).  The queue silently skips
        persistence when no store is configured."""
        async def approve():
            await asyncio.sleep(0.05)
            pending = queue_without_store.pending_requests
            await queue_without_store.submit_decision(pending[0].id, True, "session", operator_caller=SOVEREIGN_DECIDER)

        asyncio.create_task(approve())
        approved, scope = await queue_without_store.request_approval(
            feature_name="x", tool_name="y", tool_args={},
        )
        assert approved is True
        assert scope == "session"  # Returned to caller; just nothing persisted.


class TestSecurityFeature:
    """Tests for SecurityFeature command contracts."""

    @staticmethod
    def _spawn_feature() -> SpawnFeature:
        """Return the real SpawnFeature shape used by tool registration."""

        agent = MagicMock()
        agent._agent_manager = None
        agent.agent_manager = None
        return SpawnFeature(agent)

    @pytest.mark.asyncio
    async def test_security_set_replaces_alias_grants_and_refuses_retired_groups(self, tmp_path):
        security = SecurityFeature(SimpleNamespace(storage_path=str(tmp_path / "security.db")))
        await security.initialize()
        _sovereign_approves(security)
        store = security.permission_store
        await store.register_tool("ProxyFeature", "read", PermissionLevel.DENY)
        await store.register_tool("ProbeFeature", "read", PermissionLevel.ALLOW)
        await store.register_tool("probe_feature", "read", PermissionLevel.AUTO)

        refused = await security.set_permission("Proxy_Feature", "read", "auto")
        assert "read-only" in refused.error
        result = await security.set_permission("ProbeFeature", "read", "ask")
        assert result.data["level"] == "ask"
        assert await store.get_permission("ProxyFeature", "read") is PermissionLevel.DENY
        assert await store.get_permission("probe_feature", "read") is PermissionLevel.ASK

    @pytest.mark.asyncio
    async def test_core_permission_registration_needs_no_isolated_runtime(self, tmp_path, monkeypatch):
        from kestrel_sovereign.features.base import feature_hook_name

        monkeypatch.setitem(sys.modules, "kestrel_sovereign.features.isolated_runtime", None)
        agent = SimpleNamespace(storage_path=str(tmp_path / "security.db"))
        security = SecurityFeature(agent)
        spawn = SpawnFeature(agent)
        agent.features = {spawn.name: spawn}
        await security.initialize()
        await security.post_all_features_loaded(agent)
        assert feature_hook_name(spawn) == "SpawnFeature"
        assert await security.permission_store.get_permission(
            "SpawnFeature", "terminate_child",
        ) is PermissionLevel.ALWAYS_ASK

    @pytest.mark.asyncio
    async def test_terminate_child_registers_on_static_always_ask_rail(
        self,
        tmp_path,
    ):
        """Fresh production registration uses the destructive static rail."""

        security = SecurityFeature(MagicMock())
        security.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await security.permission_store.initialize()

        await security.register_feature_tools(
            "SpawnFeature",
            self._spawn_feature(),
        )

        assert (
            await security.permission_store.get_permission(
                "SpawnFeature",
                "terminate_child",
            )
            is PermissionLevel.ALWAYS_ASK
        )

    @pytest.mark.asyncio
    async def test_terminate_child_registration_migrates_stale_allow(
        self,
        tmp_path,
    ):
        """Upgrade registration hardens the legacy restart-only ALLOW row."""

        security = SecurityFeature(MagicMock())
        security.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await security.permission_store.initialize()
        store = security.permission_store
        await store.set_permission(
            "SpawnFeature",
            "terminate_child",
            PermissionLevel.ALLOW,
        )

        await security.register_feature_tools(
            "SpawnFeature",
            self._spawn_feature(),
        )

        assert (
            await store.get_permission("SpawnFeature", "terminate_child")
            is PermissionLevel.ALWAYS_ASK
        )

    @pytest.mark.asyncio
    async def test_terminate_child_static_rail_survives_global_auto_mode(
        self,
        tmp_path,
    ):
        """Auto mode promotes ordinary ASK tools but not tenant deletion."""

        security = SecurityFeature(MagicMock())
        security.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await security.permission_store.initialize()
        store = security.permission_store
        await security.register_feature_tools(
            "SpawnFeature",
            self._spawn_feature(),
        )

        store.set_global_auto_mode(True)

        assert (
            await store.get_permission("SpawnFeature", "spawn_agent")
            is PermissionLevel.AUTO
        )
        assert (
            await store.get_permission("SpawnFeature", "terminate_child")
            is PermissionLevel.ALWAYS_ASK
        )

    @pytest.mark.asyncio
    async def test_register_all_tools_seeds_codex_native_as_always_ask(self, tmp_path):
        agent = MagicMock()
        agent.features = {}
        feature = SecurityFeature(agent)
        feature.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feature.permission_store.initialize()

        await feature._register_all_tools()

        assert (
            await feature.permission_store.get_permission(
                "codex_native", "commandExecution"
            )
        ) == PermissionLevel.ALWAYS_ASK
        assert (
            await feature.permission_store.get_permission("codex_native", "fileChange")
        ) == PermissionLevel.ALWAYS_ASK

    @staticmethod
    def _memory_feature_stub():
        """A fake MemoryFeature exposing a read tool + the destructive tools.

        Mirrors the shape ``_register_all_tools`` consumes: ``get_tools()``
        yields objects with a ``.name``, and ``tool_name`` is the subagent
        dispatch entry. (SimpleNamespace avoids MagicMock's special-casing of
        the ``name`` attribute.)
        """
        from types import SimpleNamespace

        tool_names = [
            "search_memory",          # non-destructive read → stays ALLOW
            "purge_conversation",
            "purge_message_by_id",
            "delete_messages",
            "delete_conversation",
            "delete_message_by_id",
        ]
        feature = MagicMock()
        feature.get_tools.return_value = [
            SimpleNamespace(name=n) for n in tool_names
        ]
        feature.tool_name = None
        return feature

    @pytest.mark.asyncio
    async def test_destructive_memory_tools_register_as_always_ask(self, tmp_path):
        """F203 (#2093): the destructive MemoryFeature tools must resolve to
        ALWAYS_ASK via the permission path, while non-destructive reads keep
        the feature-level ALLOW default."""
        agent = MagicMock()
        agent.features = {"MemoryFeature": self._memory_feature_stub()}
        feature = SecurityFeature(agent)
        feature.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feature.permission_store.initialize()

        await feature._register_all_tools()

        store = feature.permission_store
        for destructive in (
            "purge_conversation",
            "purge_message_by_id",
            "delete_messages",
            "delete_conversation",
            "delete_message_by_id",
        ):
            assert (
                await store.get_permission("MemoryFeature", destructive)
            ) == PermissionLevel.ALWAYS_ASK, destructive

        # Non-destructive read stays on the per-feature ALLOW default.
        assert (
            await store.get_permission("MemoryFeature", "search_memory")
        ) == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_demo_override_does_not_downgrade_destructive_memory_tools(
        self, tmp_path, monkeypatch
    ):
        """Even on a demo server (which force-ALLOWs every other tool), the
        destructive memory tools stay ALWAYS_ASK so a demo/governed agent can't
        purge history — the exact hole F203 named."""
        monkeypatch.setenv("KESTREL_DEMO_SERVER", "1")
        agent = MagicMock()
        agent.features = {"MemoryFeature": self._memory_feature_stub()}
        feature = SecurityFeature(agent)
        feature.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feature.permission_store.initialize()

        await feature._register_all_tools()

        store = feature.permission_store
        # Demo override force-ALLOWs the read tool...
        assert (
            await store.get_permission("MemoryFeature", "search_memory")
        ) == PermissionLevel.ALLOW
        # ...but the destructive tools are excluded from that override.
        for destructive in (
            "purge_conversation",
            "purge_message_by_id",
            "delete_messages",
            "delete_conversation",
            "delete_message_by_id",
        ):
            assert (
                await store.get_permission("MemoryFeature", destructive)
            ) == PermissionLevel.ALWAYS_ASK, destructive

    @pytest.mark.asyncio
    async def test_register_upgrades_stale_allow_row_on_destructive_tool(
        self, tmp_path
    ):
        """F203 upgrade gap (#2093): an already-running agent that persisted a
        permissive ALLOW row for a destructive memory tool under the old
        feature-level default must be force-upgraded to ALWAYS_ASK by
        registration — INSERT-OR-IGNORE would otherwise leave the ALLOW row in
        place and the tool would keep bypassing approval after upgrade."""
        agent = MagicMock()
        agent.features = {"MemoryFeature": self._memory_feature_stub()}
        feature = SecurityFeature(agent)
        feature.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feature.permission_store.initialize()
        store = feature.permission_store

        # Pre-seed the stale permissive row an old agent DB would carry.
        await store.set_permission(
            "MemoryFeature", "purge_conversation", PermissionLevel.ALLOW
        )
        assert (
            await store.get_permission("MemoryFeature", "purge_conversation")
        ) == PermissionLevel.ALLOW

        await feature._register_all_tools()

        assert (
            await store.get_permission("MemoryFeature", "purge_conversation")
        ) == PermissionLevel.ALWAYS_ASK

    @pytest.mark.asyncio
    async def test_register_preserves_stricter_deny_on_destructive_tool(
        self, tmp_path
    ):
        """The hard-rail upgrade must never downgrade the operator's last
        word: a persisted DENY (stricter than ALWAYS_ASK) survives
        registration."""
        agent = MagicMock()
        agent.features = {"MemoryFeature": self._memory_feature_stub()}
        feature = SecurityFeature(agent)
        feature.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feature.permission_store.initialize()
        store = feature.permission_store

        await store.set_permission(
            "MemoryFeature", "delete_conversation", PermissionLevel.DENY
        )

        await feature._register_all_tools()

        assert (
            await store.get_permission("MemoryFeature", "delete_conversation")
        ) == PermissionLevel.DENY

    @pytest.mark.asyncio
    async def test_pending_approvals_uses_wall_clock_age(self):
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = ApprovalQueue()

        request = ApprovalRequest(
            id="req-12345678",
            feature_name="WalletAgent",
            tool_name="send_tokens",
            tool_args={"amount": 5},
            created_at=datetime.now(timezone.utc) - timedelta(seconds=12),
        )
        feature.approval_queue._pending[request.id] = request

        result = await feature.pending_approvals()

        assert result.status is ToolResultStatus.OK
        assert "Pending Approvals (1):" in result.confirmation
        assert "[req-1234] WalletAgent.send_tokens" in result.confirmation
        assert (
            "(12s ago)" in result.confirmation
            or "(11s ago)" in result.confirmation
            or "(13s ago)" in result.confirmation
        )
        # Structured data also surfaces the request
        assert result.data["count"] == 1
        assert result.data["requests"][0]["id"] == "req-12345678"
        assert result.data["requests"][0]["feature_name"] == "WalletAgent"

    @pytest.mark.asyncio
    async def test_approve_once_returns_ok(self):
        """scope='once' has no durable permission row — OK is honest."""
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = MagicMock()
        feature.approval_queue.submit_decision = AsyncMock(
            return_value=DecisionResult(in_memory=True, persisted=True)
        )
        feature.approval_queue.pending_requests = [
            ApprovalRequest(
                id="req-once-12345678",
                feature_name="WalletAgent",
                tool_name="get_balance",
                tool_args={},
                created_at=datetime.now(timezone.utc),
            )
        ]

        result = await feature.approve_request("req-once-1", scope="once")
        assert result.status is ToolResultStatus.OK
        assert result.data["scope"] == "once"
        assert result.data["scope_persisted"] is True

    @pytest.mark.asyncio
    async def test_approve_with_durable_scope_returns_ok_when_persisted(self):
        """scope='session'/'always' returns OK when the queue confirms
        durable persistence succeeded."""
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = MagicMock()
        feature.approval_queue.submit_decision = AsyncMock(
            return_value=DecisionResult(in_memory=True, persisted=True)
        )
        feature.approval_queue.pending_requests = [
            ApprovalRequest(
                id="req-session-12345678",
                feature_name="WalletAgent",
                tool_name="send_tokens",
                tool_args={},
                created_at=datetime.now(timezone.utc),
            )
        ]

        for scope in ("session", "always"):
            result = await feature.approve_request("req-session-1", scope=scope)
            assert result.status is ToolResultStatus.OK, scope
            assert result.data["scope"] == scope
            assert result.data["scope_persisted"] is True

    @pytest.mark.asyncio
    async def test_approve_with_durable_scope_is_partial_when_persistence_fails(self):
        """If the queue accepts the decision but reports a store failure,
        the tool reports PARTIAL instead of claiming the scope stuck."""
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = MagicMock()
        feature.approval_queue.submit_decision = AsyncMock(
            return_value=DecisionResult(
                in_memory=True,
                persisted=False,
                error="database is locked",
            )
        )
        feature.approval_queue.pending_requests = [
            ApprovalRequest(
                id="req-session-12345678",
                feature_name="WalletAgent",
                tool_name="send_tokens",
                tool_args={},
                created_at=datetime.now(timezone.utc),
            )
        ]

        result = await feature.approve_request("req-session-1", scope="session")
        assert result.status is ToolResultStatus.PARTIAL
        assert "database is locked" in result.error
        assert result.data["scope"] == "session"
        assert result.data["scope_persisted"] is False

    @pytest.mark.asyncio
    async def test_approve_when_request_withdrawn_is_error(self):
        """When the queue withdrew the request between lookup and
        submit, surface ERROR with a specific framing."""
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = MagicMock()
        # submit reports in_memory=False — withdrawal race
        feature.approval_queue.submit_decision = AsyncMock(
            return_value=DecisionResult(
                in_memory=False,
                persisted=False,
                error="request not found or expired",
            )
        )
        feature.approval_queue.pending_requests = [
            ApprovalRequest(
                id="req-race-12345678",
                feature_name="WalletAgent",
                tool_name="send_tokens",
                tool_args={},
                created_at=datetime.now(timezone.utc),
            )
        ]

        result = await feature.approve_request("req-race-1", scope="once")
        assert result.status is ToolResultStatus.ERROR
        assert "request not found or expired" in result.error.lower()

    @pytest.mark.asyncio
    async def test_security_audit_filters_sensitive_fields_from_data(self):
        """Round 1 codex finding: security_audit's data.entries goes
        back into the LLM context. Audit rows carry ``args_summary``
        (sometimes unmasked direct-ApprovalQueue callers) with paths,
        tokens, request payloads. The pre-fix str output deliberately
        omitted args; the new ToolResult must do the same in
        ``data.entries``."""
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        # Mock permission_store.get_audit_log to return rows with sensitive fields
        feature.permission_store = MagicMock()
        feature.permission_store.get_audit_log = AsyncMock(return_value=[
            {
                "feature": "WalletAgent",
                "tool": "send_tokens",
                "decision": "user_approved",
                "user_choice": "always",
                "timestamp": "2026-05-07T22:00:00",
                # Fields that MUST NOT be exposed to the LLM
                "args_summary": '{"recipient": "0xSECRET", "amount": 9999, "token": "FIL"}',
                "raw_args": {"private_key": "0xDEADBEEF"},
            },
        ])

        result = await feature.security_audit(limit=10)

        assert result.status is ToolResultStatus.OK
        # data.entries must NOT include args_summary or raw_args
        for entry in result.data["entries"]:
            assert "args_summary" not in entry, (
                "args_summary leaked into LLM context — "
                "would expose tool arguments to the model"
            )
            assert "raw_args" not in entry
            # Safe fields are present
            assert "feature" in entry
            assert "tool" in entry
            assert "decision" in entry
        # Confirmation text already omitted args (pre-fix) — preserve that
        assert "0xSECRET" not in result.confirmation
        assert "0xDEADBEEF" not in result.confirmation

    @pytest.mark.asyncio
    async def test_pending_approvals_handles_legacy_naive_timestamps(self):
        from kestrel_sdk.tools.result import ToolResultStatus
        agent = MagicMock()
        feature = SecurityFeature(agent)
        feature.approval_queue = ApprovalQueue()

        request = ApprovalRequest(
            id="req-legacy",
            feature_name="WalletAgent",
            tool_name="get_balance",
            tool_args={},
            created_at=(datetime.now(timezone.utc) - timedelta(seconds=5)).replace(tzinfo=None),
        )
        feature.approval_queue._pending[request.id] = request

        result = await feature.pending_approvals()

        assert result.status is ToolResultStatus.OK
        assert "WalletAgent.get_balance" in result.confirmation
        assert "ago)" in result.confirmation


class TestSetPermissionUnknownTarget:
    """set_permission must not silently write a dead permission row for a
    typo'd / nonexistent feature_name or tool_name (#1946)."""

    @pytest.fixture
    async def feature(self, tmp_path):
        agent = MagicMock()
        agent.features = {}
        feat = SecurityFeature(agent)
        feat.permission_store = PermissionStore(str(tmp_path / "security.db"))
        await feat.permission_store.initialize()
        _sovereign_approves(feat)
        # Seed a real registered feature/tool, mirroring _register_all_tools.
        await feat.permission_store.register_tool(
            "WalletAgent", "get_balance", PermissionLevel.ASK
        )
        await feat.permission_store.register_tool(
            "WalletAgent", "send_tokens", PermissionLevel.ASK
        )
        return feat

    @pytest.mark.asyncio
    async def test_unknown_feature_is_partial_and_persists_nothing(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus

        result = await feature.set_permission("NoSuchFeature", level="deny")

        assert result.status is ToolResultStatus.PARTIAL
        assert "NoSuchFeature" in result.error
        assert "list_permissions" in result.error
        assert result.data["persisted"] is False
        # No dead row was written.
        tree = await feature.permission_store.get_permission_tree()
        assert all(f.feature_name != "NoSuchFeature" for f in tree)

    @pytest.mark.asyncio
    async def test_unknown_tool_on_real_feature_is_partial(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus

        result = await feature.set_permission(
            "WalletAgent", tool_name="typo_tool", level="deny"
        )

        assert result.status is ToolResultStatus.PARTIAL
        assert "typo_tool" in result.error
        assert "list_permissions" in result.error
        assert result.data["persisted"] is False
        # The bogus tool name was not persisted under the real feature: it
        # does not appear in the registered tree.
        tree = await feature.permission_store.get_permission_tree()
        wallet = next(f for f in tree if f.feature_name == "WalletAgent")
        assert all(t.tool_name != "typo_tool" for t in wallet.tools)

    @pytest.mark.asyncio
    async def test_known_feature_tool_still_succeeds(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus

        result = await feature.set_permission(
            "WalletAgent", tool_name="get_balance", level="deny"
        )

        assert result.status is ToolResultStatus.OK
        assert result.data["scope"] == "tool"
        assert (
            await feature.permission_store.get_permission(
                "WalletAgent", "get_balance"
            )
        ) == PermissionLevel.DENY

    @pytest.mark.asyncio
    async def test_known_feature_bulk_still_succeeds(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus

        result = await feature.set_permission("WalletAgent", level="allow")

        assert result.status is ToolResultStatus.OK
        assert result.data["scope"] == "feature"
        assert (
            await feature.permission_store.get_permission(
                "WalletAgent", "send_tokens"
            )
        ) == PermissionLevel.ALLOW

    @pytest.mark.asyncio
    async def test_legacy_snake_case_alias_is_accepted(self, feature):
        """A feature registered under its PascalCase name must still accept a
        write addressed by its snake_case form — the store resolves both
        (codex review #1946 P2). It must not be rejected as unknown."""
        from kestrel_sdk.tools.result import ToolResultStatus

        # ``WalletAgent`` is registered; ``wallet_agent`` is the snake variant
        # the store resolves at read time.
        result = await feature.set_permission(
            "wallet_agent", tool_name="get_balance", level="allow"
        )
        assert result.status is ToolResultStatus.OK

    @pytest.mark.asyncio
    async def test_registered_cross_form_alias_is_accepted(self, feature):
        """A non-derived registered alias (e.g. ``computer_use`` ↔
        ``ComputerUseFeature``) must be accepted, matching the store's own
        alias resolution."""
        from kestrel_sdk.tools.result import ToolResultStatus

        await feature.permission_store.register_tool(
            "ComputerUseFeature", "fs_read", PermissionLevel.ASK
        )
        # Register the cross-form alias the store consults.
        feature.permission_store._feature_alias_to_class["computer_use"] = (
            "ComputerUseFeature"
        )
        feature.permission_store._feature_class_to_alias[
            "ComputerUseFeature"
        ] = "computer_use"

        result = await feature.set_permission(
            "computer_use", tool_name="fs_read", level="allow"
        )
        assert result.status is ToolResultStatus.OK

    @pytest.mark.asyncio
    async def test_tree_read_failure_fails_open(self, feature):
        """If the registry can't be read, name validation is skipped rather
        than blocking a legitimate change (the store path surfaces real
        errors)."""
        from kestrel_sdk.tools.result import ToolResultStatus

        feature.permission_store.get_permission_tree = AsyncMock(
            side_effect=RuntimeError("db unavailable")
        )
        feature.permission_store.set_feature_permission = AsyncMock()

        result = await feature.set_permission("WalletAgent", level="allow")
        assert result.status is ToolResultStatus.OK


class TestArgsSummaryHelper:
    """F252: the shared masking helper both write paths call."""

    def test_mask_sensitive_nested_and_lists(self):
        data = {
            "password": "secret123",
            "api_key": "sk-abc",
            "user": "john",
            "nested": {"token": "tok-xyz", "note": "ok"},
            "items": [{"secret": "x"}, "plain"],
        }
        masked = mask_sensitive(data)
        assert masked["password"] == "***MASKED***"
        assert masked["api_key"] == "***MASKED***"
        assert masked["user"] == "john"
        assert masked["nested"]["token"] == "***MASKED***"
        assert masked["nested"]["note"] == "ok"
        assert masked["items"][0]["secret"] == "***MASKED***"
        assert masked["items"][1] == "plain"

    def test_summarize_args_masks_and_never_leaks_on_error(self):
        assert summarize_args(None) is None
        assert summarize_args({}) is None
        out = summarize_args({"api_key": "sk-live-SECRET", "n": 1})
        assert "sk-live-SECRET" not in out
        assert "***MASKED***" in out

    def test_summarize_args_truncates(self):
        out = summarize_args({"note": "a" * 1000}, max_length=50)
        assert len(out) == 50
        assert out.endswith("...")


# === Run tests ===

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
