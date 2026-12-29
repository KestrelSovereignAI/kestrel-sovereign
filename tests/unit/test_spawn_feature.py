"""Unit tests for SpawnFeature and AgentManager spawn extensions."""

import asyncio
from dataclasses import replace
from pathlib import Path
import pytest
from kestrel_sdk.tools.result import ToolResultStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from kestrel_sovereign.features.spawn.feature import SpawnFeature
from kestrel_sovereign.hold import (
    EffectiveHoldState,
    HoldScope,
    HoldState,
    HoldTurnRefusal,
)
from kestrel_sovereign.inception_service import generate_secp256k1_keypair
from kestrel_sovereign.features.isolated_runtime import (
    derive_isolated_runtime_namespace,
    prepare_isolated_runtime_namespace,
    resolve_isolated_runtime_namespace,
)
from kestrel_sovereign.multi_agent.agent_manager import (
    AgentManager,
    ChildTerminationNotPerformedError,
    ChildTerminationReconciliationError,
    RuntimeOffboardingNotPerformedError,
    RuntimeOffboardingRetainedError,
    _uncommitted_spawn_not_hosted_cancellation,
)
from kestrel_sovereign.multi_agent.config import LocalAgentConfig, MultiAgentConfig
from kestrel_sovereign.spawn.lifecycle import SpawnedAgentLifecycle, SpawnMode
from kestrel_sovereign.spawn.mandate import SpawnMandate, sign_mandate
from kestrel_sovereign.spawn.authority_registry import (
    spawn_authority_host_base_dir,
    standalone_spawn_manager_base_dir,
)


def _make_mock_agent(agent_id: str = "did:pkh:eip155:1:0xPARENT"):
    """Create a mock KestrelAgent."""
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.initialize = AsyncMock()
    agent.shutdown = AsyncMock()
    agent.process_input = AsyncMock(return_value="task completed")
    agent._private_key = None  # No signing in unit tests
    agent.identity = None

    async def durable_edges(node_id: str):
        mandate = vars(agent).get("_persisted_spawn_mandate")
        if not isinstance(mandate, SpawnMandate):
            return []
        return [
            SimpleNamespace(
                label="spawned_by",
                source_id=node_id,
                target_id=mandate.parent_did,
                properties=mandate.to_edge_properties(),
            )
        ]

    agent.storage = SimpleNamespace(get_edges_from=durable_edges)
    return agent


def _register_spawn_parent(manager: AgentManager, parent) -> None:
    manager._agents["Parent"] = parent
    manager._agent_names[parent.agent_id] = "Parent"


async def _persist_and_publish_spawn_test_child(
    manager,
    name,
    child,
    *,
    spawn_kwargs,
) -> None:
    child._raw_storage = SimpleNamespace(
        graph=SimpleNamespace(add_trusted_cross_agent_edge=AsyncMock())
    )
    admission = manager._agent_operations[manager._canonical_agent_name(name)]
    assert admission.before_publish is not None
    if admission.spawn_candidate_config is None:
        admission.spawn_candidate_config = LocalAgentConfig(
            data_dir=Path("agent_data") / name,
            port=8802,
        )
    if admission.spawn_authority_pending_id is None:
        pending = manager._spawn_authority_registry.reserve_pending(
            child_name=name,
            parent_did=spawn_kwargs["parent_did"],
            mandate=spawn_kwargs["mandate"],
            config=admission.spawn_candidate_config,
        )
        admission.spawn_authority_pending_id = pending.reservation_id
    assert manager.get_agent(name) is None
    await admission.before_publish(child)
    manager._agents[name] = child
    manager._agent_names[child.agent_id] = name


def _exception_leaves(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for nested in error.exceptions:
            leaves.extend(_exception_leaves(nested))
        return leaves
    return [error]


def test_uncommitted_spawn_not_hosted_classifier_is_narrow() -> None:
    not_hosted = RuntimeOffboardingNotPerformedError(
        agent_name="Kid",
        agent_id="did:test:kid",
        cleanup_state="not_hosted",
    )
    already_absent = RuntimeOffboardingNotPerformedError(
        agent_name="Kid",
        agent_id="did:test:kid",
        cleanup_state="already_absent",
    )
    custody_unknown = RuntimeOffboardingNotPerformedError(
        agent_name="Kid",
        agent_id="did:test:kid",
        cleanup_state="custody_unknown",
    )

    assert _uncommitted_spawn_not_hosted_cancellation(not_hosted) is False
    assert (
        _uncommitted_spawn_not_hosted_cancellation(
            BaseExceptionGroup(
                "cancelled storage-backed rollback",
                [asyncio.CancelledError(), not_hosted],
            )
        )
        is True
    )
    assert _uncommitted_spawn_not_hosted_cancellation(already_absent) is None
    assert _uncommitted_spawn_not_hosted_cancellation(custody_unknown) is None
    assert (
        _uncommitted_spawn_not_hosted_cancellation(
            ExceptionGroup(
                "refund failure must survive",
                [not_hosted, RuntimeError("refund failed")],
            )
        )
        is None
    )


def _make_spawn_feature(parent_agent=None, manager=None):
    """Create a SpawnFeature with a mock agent and optional manager.

    When manager is None, disables lazy resolution by setting a sentinel.
    """
    if parent_agent is None:
        parent_agent = _make_mock_agent()
        # Ensure lazy resolution doesn't find a manager on the mock
        parent_agent._agent_manager = None
        parent_agent.agent_manager = None
    feature = SpawnFeature(parent_agent)
    # Manually set initialized state
    feature._agent_manager = manager
    feature._child_results = {}
    feature._child_tasks = {}
    return feature


def _use_runtime_projection_as_authority_test_double(manager: AgentManager) -> None:
    """Keep lifecycle-only tests focused on their pre-authority fixtures."""

    manager.get_authoritative_children = AsyncMock(side_effect=manager.get_children)

    def relations() -> dict[str, tuple[str, str]]:
        projected: dict[str, tuple[str, str]] = {}
        for parent_did, child_names in manager._parent_children.items():
            for child_name in child_names:
                child = manager.get_agent(child_name)
                child_did = getattr(child, "agent_id", None)
                mandate = manager.get_mandate(child_name)
                if not isinstance(child_did, str) or not child_did:
                    child_did = getattr(mandate, "child_did", None)
                if isinstance(child_did, str) and child_did:
                    projected[child_did] = (parent_did, child_name)
        return projected

    manager.get_authoritative_spawn_relations = AsyncMock(side_effect=relations)


class TestSpawnFeatureTools:
    """Verify SpawnFeature exposes the correct tools."""

    def test_has_seven_tools(self):
        feature = _make_spawn_feature()
        tools = feature.get_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "spawn_agent",
            "list_children",
            "delegate_task",
            "get_child_result",
            "terminate_child",
            "hold_descendant",
            "release_descendant_hold",
        }

    def test_tool_description(self):
        feature = _make_spawn_feature()
        assert "child agents" in feature.tool_description

    def test_tool_name(self):
        feature = _make_spawn_feature()
        assert feature.tool_name == "spawn_feature"


class TestSpawnFeatureAutoManager:
    """In single-agent mode, SpawnFeature auto-creates an AgentManager."""

    @pytest.mark.asyncio
    async def test_auto_creates_manager(self):
        parent = _make_mock_agent()
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = "/tmp/test/kestrel_prime.db"
        feature = SpawnFeature(parent)
        feature._agent_manager = None
        feature._child_results = {}
        feature._child_tasks = {}
        feature._lifecycle = None
        manager = feature._get_agent_manager()
        assert manager is not None
        assert parent._agent_manager is manager  # attached back

    def test_auto_manager_uses_canonical_authority_base_derivation(self, tmp_path):
        """The witness producer stays wired to direct boot's shared rail."""

        parent = _make_mock_agent()
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(tmp_path / "Parent" / "kestrel_prime.db")
        feature = SpawnFeature(parent)
        feature._agent_manager = None
        feature._child_results = {}
        feature._child_tasks = {}
        feature._lifecycle = None
        expected_base = tmp_path / "canonical-authority-owner"

        with patch(
            "kestrel_sovereign.spawn.authority_registry."
            "standalone_spawn_manager_base_dir",
            return_value=expected_base,
        ) as derive_base:
            manager = feature._get_agent_manager()

        derive_base.assert_called_once_with(parent.storage_path)
        assert manager._base_data_dir == expected_base.resolve()

    def test_standalone_child_direct_boot_finds_its_producing_manager(self, tmp_path):
        """Root-manager and child-verifier derivations meet on one host base."""

        root_storage = tmp_path / "agent_data" / "Root" / "kestrel_prime.db"
        manager_base = standalone_spawn_manager_base_dir(root_storage)
        child_storage = (
            manager_base / "agent_data" / "Child" / "kestrel_prime.db"
        )

        assert spawn_authority_host_base_dir(child_storage) == manager_base

    @pytest.mark.asyncio
    async def test_list_children_auto_manager(self):
        parent = _make_mock_agent()
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = "/tmp/test/kestrel_prime.db"
        feature = SpawnFeature(parent)
        feature._agent_manager = None
        feature._child_results = {}
        feature._child_tasks = {}
        feature._lifecycle = None
        envelope = await feature.list_children()
        assert envelope.data["children"] == []
        assert envelope.data["count"] == 0

    @pytest.mark.asyncio
    async def test_agent_ready_restores_standalone_registry_before_tools(self, tmp_path):
        parent = _make_mock_agent("did:test:standalone-parent")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()

        with patch.object(
            AgentManager,
            "load_from_config",
            new_callable=AsyncMock,
        ) as restore:
            await feature.on_agent_ready(parent)
            restore.assert_awaited_once()
            envelope = await feature.list_children()

        restore.assert_awaited_once()
        restored_config = restore.await_args.args[0]
        assert isinstance(restored_config, MultiAgentConfig)
        assert restored_config.agents == {}
        assert restore.await_args.kwargs["authority_roots"] == frozenset(
            {parent.agent_id}
        )
        assert envelope.data["children"] == []
        assert feature._standalone_restore_pending is False

    @pytest.mark.asyncio
    async def test_standalone_restore_retries_reported_child_failure(self, tmp_path):
        parent = _make_mock_agent("did:test:standalone-retry-parent")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        attempts = 0

        async def restore(_manager, _config, **_kwargs):
            nonlocal attempts
            attempts += 1
            _manager._init_failures = (
                [("TransientChild", RuntimeError("provider unavailable"))]
                if attempts == 1
                else []
            )
            return 0

        with patch.object(AgentManager, "load_from_config", new=restore):
            await feature.on_agent_ready(parent)
            assert feature._standalone_restore_pending is True
            await feature.list_children()

        assert attempts == 2
        assert feature._standalone_restore_pending is False

    @pytest.mark.asyncio
    async def test_standalone_restore_has_one_cancellation_safe_owner(self, tmp_path):
        parent = _make_mock_agent("did:test:standalone-shared-restore")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def restore(_root):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            manager._init_failures = []
            return 0

        manager.restore_spawn_authority_tree = restore
        first = asyncio.create_task(feature._get_ready_agent_manager())
        second = asyncio.create_task(feature._get_ready_agent_manager())
        await entered.wait()
        first.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second is manager
        assert calls == 1
        assert feature._standalone_restore_task is None
        assert feature._standalone_restore_pending is False

    @pytest.mark.asyncio
    async def test_standalone_shutdown_joins_restore_before_descendants(self, tmp_path):
        parent = _make_mock_agent("did:test:standalone-shutdown-restore")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        entered = asyncio.Event()
        restore_exited = asyncio.Event()

        async def restore(_root):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                restore_exited.set()

        async def shutdown_descendants(_root):
            assert restore_exited.is_set()

        manager.restore_spawn_authority_tree = restore
        manager.shutdown_spawn_authority_tree = AsyncMock(
            side_effect=shutdown_descendants
        )
        ready = asyncio.create_task(feature._get_ready_agent_manager())
        await entered.wait()

        await feature.shutdown()

        with pytest.raises(asyncio.CancelledError):
            await ready
        manager.shutdown_spawn_authority_tree.assert_awaited_once_with(parent)
        assert feature._agent_manager is None
        assert parent._agent_manager is None

    @pytest.mark.asyncio
    async def test_finite_standalone_soft_reenable_reuses_deadline_owner_manager(
        self, tmp_path
    ):
        """A soft toggle cannot split live runtime from its signed TTL owner."""

        parent_did = "did:pkh:eip155:1:0xStandaloneToggleParent"
        child_did = "did:pkh:eip155:1:0xStandaloneToggleChild"
        parent = _make_mock_agent(parent_did)
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        private_key, _ = generate_secp256k1_keypair()
        mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent_did,
                child_did=child_did,
                ttl_seconds=300,
            ),
            private_key,
        )
        manager._spawn_authority_registry.record_active(
            child_name="FiniteChild",
            child_did=child_did,
            mandate=mandate,
            config=LocalAgentConfig(
                data_dir=Path("agent_data") / "FiniteChild",
                port=8802,
                autostart=False,
            ),
        )

        try:
            await feature.shutdown()
            lifecycle = manager._lifecycle
            assert lifecycle is not None
            assert any(
                not task.done() for task in lifecycle._cold_ttl_tasks.values()
            )

            # Runtime soft-enable reinitializes the same feature instance. It
            # must recover the exact manager that owns the cold deadline; a
            # fresh manager could publish the child while this old timer later
            # retires the shared witness underneath it.
            await feature.initialize()
            assert feature._get_agent_manager() is manager
            assert parent._agent_manager is manager
            assert feature._standalone_restore_pending is True
        finally:
            tasks = tuple(manager._lifecycle._cold_ttl_tasks.values())
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_rapid_soft_reenable_joins_detached_shutdown_owner(self, tmp_path):
        """Re-enable cannot erase a cancellation-resistant shutdown owner."""

        parent = _make_mock_agent("did:test:rapid-reenable-parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "RapidReenableParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        feature._standalone_restore_pending = False
        child = _make_mock_agent("did:test:rapid-reenable-child")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        allow_finish = asyncio.Event()

        async def suppress_cancellation(_task):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await allow_finish.wait()
            return "late result"

        child.process_input = suppress_cancellation
        child._persisted_spawn_mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent.agent_id,
                child_did=child.agent_id,
            ),
            parent._private_key,
        )
        manager._register_agent("Helper", child)
        manager.shutdown_spawn_authority_tree = AsyncMock()

        await feature.delegate_task(child_name="Helper", task="keep working")
        delegated = feature._child_tasks["Helper"]
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.wait_for(feature.shutdown(), timeout=0.1)
        await asyncio.wait_for(cancellation_seen.wait(), timeout=0.1)
        shutdown_owner = feature._standalone_shutdown_task
        assert shutdown_owner is not None and not shutdown_owner.done()

        reenable = asyncio.create_task(feature.initialize())
        await asyncio.sleep(0)
        assert not reenable.done()
        assert feature._standalone_shutdown_task is shutdown_owner

        allow_finish.set()
        await asyncio.wait_for(asyncio.shield(delegated), timeout=1)
        await asyncio.wait_for(reenable, timeout=1)

        manager.shutdown_spawn_authority_tree.assert_awaited_once_with(parent)
        assert feature._get_agent_manager() is manager
        assert parent._agent_manager is manager
        assert feature._standalone_restore_pending is True

    @pytest.mark.asyncio
    async def test_owned_standalone_manager_stops_descendants_not_root(self, tmp_path):
        parent = _make_mock_agent("did:test:standalone-owned-root")
        parent._private_key, _ = generate_secp256k1_keypair()
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        feature._standalone_restore_pending = False
        child = _make_mock_agent("did:test:standalone-owned-child")
        child._private_key, _ = generate_secp256k1_keypair()
        grandchild = _make_mock_agent("did:test:standalone-owned-grandchild")
        child._persisted_spawn_mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent.agent_id,
                child_did=child.agent_id,
                max_child_depth=1,
            ),
            parent._private_key,
        )
        grandchild._persisted_spawn_mandate = sign_mandate(
            SpawnMandate(
                parent_did=child.agent_id,
                child_did=grandchild.agent_id,
            ),
            child._private_key,
        )
        manager._register_agent("Child", child)
        manager._register_agent("Grandchild", grandchild)

        await feature.shutdown()

        parent.shutdown.assert_not_awaited()
        child.shutdown.assert_awaited_once_with()
        grandchild.shutdown.assert_awaited_once_with()
        assert feature._agent_manager is None
        assert parent._agent_manager is None

    @pytest.mark.asyncio
    async def test_agent_ready_does_not_reload_injected_host_manager(self, tmp_path):
        parent = _make_mock_agent("did:test:hosted-parent")
        manager = AgentManager(base_data_dir=tmp_path)
        parent._agent_manager = manager
        feature = SpawnFeature(parent)
        await feature.initialize()

        with patch.object(
            AgentManager,
            "load_from_config",
            new_callable=AsyncMock,
        ) as restore:
            await feature.on_agent_ready(parent)

        restore.assert_not_awaited()
        assert feature._agent_manager is manager

    @pytest.mark.asyncio
    async def test_hosted_restored_leaf_uses_host_manager_and_keeps_depth_ceiling(
        self, tmp_path
    ):
        parent_did = "did:test:durable-parent"
        leaf = _make_mock_agent("did:test:restored-leaf")
        leaf.features = {}
        leaf._agent_manager = None
        leaf.agent_manager = None
        parent = _make_mock_agent(parent_did)
        parent_private, _ = generate_secp256k1_keypair()
        parent._private_key = parent_private
        parent.identity = None
        parent._persisted_spawn_mandate = None
        leaf._persisted_spawn_mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent_did,
                child_did=leaf.agent_id,
                max_child_depth=0,
            ),
            parent_private,
        )
        host_manager = AgentManager(base_data_dir=tmp_path)
        host_manager._register_agent("DurableParent", parent)
        host_manager._register_agent("RestoredLeaf", leaf)
        feature = SpawnFeature(leaf)
        await feature.initialize()

        resolved = feature._get_agent_manager()

        assert resolved is host_manager
        assert resolved.get_children(parent_did) == ["RestoredLeaf"]
        with pytest.raises(ValueError, match="max child depth"):
            await resolved.spawn_agent(
                "ForbiddenGrandchild",
                leaf,
                SpawnMandate(parent_did=leaf.agent_id),
            )

    def test_budgeted_published_child_manager_lookup_is_idempotent(self, tmp_path):
        child = _make_mock_agent("did:test:budgeted-child")
        child._persisted_spawn_mandate = SpawnMandate(
            parent_did="did:test:parent",
            child_did=child.agent_id,
            budget_allocation=5,
            parent_signature="already-verified-at-publication",
        )
        manager = AgentManager(base_data_dir=tmp_path)
        manager._agents["BudgetedChild"] = child
        manager._agent_names[child.agent_id] = "BudgetedChild"
        child._agent_manager = manager
        feature = SpawnFeature(child)
        feature._agent_manager = manager
        manager._register_agent = MagicMock(
            side_effect=AssertionError("published agents must not be re-registered")
        )

        assert feature._get_agent_manager() is manager
        manager._register_agent.assert_not_called()

    def test_private_host_candidate_cannot_self_publish_from_spawn_feature(
        self,
        tmp_path,
    ):
        candidate = _make_mock_agent("did:test:private-candidate")
        manager = AgentManager(base_data_dir=tmp_path)
        candidate._agent_manager = manager
        feature = SpawnFeature(candidate)
        feature._agent_manager = None
        manager._register_agent = MagicMock(
            side_effect=AssertionError("host commit owns publication")
        )

        assert feature._get_agent_manager() is manager
        manager._register_agent.assert_not_called()
        assert manager.get_agent("private-candidate") is None

    @pytest.mark.asyncio
    async def test_delegate_without_children(self):
        manager = MagicMock()
        manager.get_agent.return_value = None
        feature = _make_spawn_feature(manager=manager)
        envelope = await feature.delegate_task(child_name="child1", task="do stuff")
        assert envelope.status is ToolResultStatus.ERROR

    @pytest.mark.asyncio
    async def test_terminate_without_manager(self, tmp_path):
        feature = _make_spawn_feature(manager=None)
        feature.agent.storage_path = str(tmp_path / "Parent" / "kestrel_prime.db")
        envelope = await feature.terminate_child(child_name="child1")
        assert envelope.status is ToolResultStatus.ERROR


class TestSpawnFeatureWithManager:
    """Test SpawnFeature tools with a mock AgentManager."""

    @pytest.mark.asyncio
    async def test_spawn_agent_success(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")

        manager = MagicMock()
        manager.spawn_agent = AsyncMock(return_value=child)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.spawn_agent(
            name="helper",
            purpose="assist with research",
            ttl=1800,
            constraints="max_tokens=1000,no_web",
            features="memory,web_search",
        )

        assert envelope.status is ToolResultStatus.OK
        assert envelope.data["child_name"] == "helper"
        assert envelope.data["child_did"] == "did:child"

        # Verify mandate was constructed correctly
        call_args = manager.spawn_agent.call_args
        mandate = call_args.kwargs["mandate"]
        assert mandate.parent_did == "did:parent"
        assert mandate.purpose == "assist with research"
        assert mandate.ttl_seconds == 1800
        # max_tokens is coerced to int so ScopedConstitution.validate_constraints
        # (which type-checks it as int/float) accepts it (#2138); flags stay str.
        assert mandate.additional_constraints == {"max_tokens": 1000, "no_web": "true"}
        # Shorthand feature names are canonicalized to their class names so the
        # child's feature loader (which filters by cls.__name__) can match them
        # (#1946).
        assert mandate.features_allowed == ["MemoryFeature", "WebSearchFeature"]

    @pytest.mark.asyncio
    async def test_spawn_lifecycle_uses_signed_mandate_start(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        signed_start = "2026-08-28T16:00:00+00:00"
        manager = MagicMock()

        async def signed_spawn(**kwargs):
            proposal = kwargs["mandate"]
            assert proposal.created_at != signed_start
            child._persisted_spawn_mandate = replace(
                proposal,
                child_did=child.agent_id,
                created_at=signed_start,
            )
            return child

        manager.spawn_agent = AsyncMock(side_effect=signed_spawn)
        manager._child_mandates = {}
        manager._parent_children = {}
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle.register = AsyncMock()
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.spawn_agent(
            name="helper",
            purpose="signed deadline",
            ttl=1800,
        )

        assert envelope.status is ToolResultStatus.OK
        manager._lifecycle.register.assert_awaited_once_with(
            child_name="helper",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=1800,
            purpose="signed deadline",
            mode=SpawnMode.EPHEMERAL,
            started_at=signed_start,
        )

    @pytest.mark.asyncio
    async def test_persistent_spawn_does_not_repeat_manager_registration_commit(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        manager = MagicMock()
        manager.spawn_agent = AsyncMock(return_value=child)
        manager.persist_created_agent_registration = AsyncMock(
            side_effect=AssertionError("feature must not own durable commit")
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.spawn_agent(
            name="durable-helper",
            purpose="survive restart",
            ttl=0,
        )

        assert envelope.status is ToolResultStatus.OK
        manager.persist_created_agent_registration.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_persistent_spawn_surfaces_startup_registration_failure(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.spawn_agent = AsyncMock(side_effect=OSError("registry unavailable"))
        manager.rollback_unregistered_persistent_spawn = AsyncMock(
            side_effect=AssertionError("manager transaction owns rollback")
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.spawn_agent(
            name="durable-helper",
            purpose="survive restart",
            ttl=0,
        )

        assert envelope.status is ToolResultStatus.ERROR
        assert "registry unavailable" in envelope.error
        manager.rollback_unregistered_persistent_spawn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_persistent_spawn_surfaces_committed_child_rollback_failure(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.spawn_agent = AsyncMock(
            side_effect=RuntimeError(
                "Persistent spawn registration failed and the committed child "
                "rollback also failed: child shutdown refused"
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.spawn_agent(
            name="durable-helper",
            purpose="survive restart",
            ttl=0,
        )

        assert envelope.status is ToolResultStatus.ERROR
        assert "registration failed" in envelope.error
        assert "rollback also failed" in envelope.error
        assert "child shutdown refused" in envelope.error

    @pytest.mark.asyncio
    async def test_spawn_agent_failure(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.spawn_agent = AsyncMock(side_effect=ValueError("already exists"))

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.spawn_agent(name="dup", purpose="test")

        assert envelope.status is ToolResultStatus.ERROR
        assert "already exists" in envelope.error

    @pytest.mark.asyncio
    async def test_list_children(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")

        manager = MagicMock()
        manager.get_children = MagicMock(return_value=[])
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=child)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.list_children()

        assert envelope.data["count"] == 1
        assert envelope.data["children"][0]["name"] == "helper"
        assert envelope.data["children"][0]["status"] == "running"
        manager.get_authoritative_children.assert_awaited_once_with("did:parent")
        manager.get_children.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_children_surfaces_stopped_persistent_cleanup_custody(
        self,
        tmp_path,
    ):
        """A stopped persistent child stays visible without active authority."""

        parent = _make_mock_agent("did:parent:persistent")
        child_did = "did:child:persistent"
        child_name = "PersistentChild"
        manager = AgentManager(base_data_dir=tmp_path)
        canonical_name = manager._canonical_agent_name(child_name)
        manager._persistent_spawn_registrations[canonical_name] = (
            child_name,
            child_did,
        )
        manager._persistent_spawn_parent_dids[canonical_name] = (
            child_did,
            parent.agent_id,
        )
        manager._persistent_spawn_mandates[canonical_name] = SpawnMandate(
            parent_did=parent.agent_id,
            child_did=child_did,
            ttl_seconds=0,
            parent_signature="signed",
            authority_committed=True,
        )
        manager.get_authoritative_children = AsyncMock(return_value=[])
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.list_children()

        assert envelope.data["count"] == 1
        assert envelope.data["children"] == [
            {
                "name": child_name,
                "status": "stopped",
                "has_result": False,
                "has_pending_task": False,
            }
        ]
        manager.get_authoritative_children.assert_awaited_once_with(parent.agent_id)

    @pytest.mark.asyncio
    async def test_list_children_surfaces_exhausted_ttl_refusal(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=child)
        manager.terminate_child = AsyncMock(return_value=False)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=0.01,
        )
        for _ in range(100):
            if lifecycle.get_termination_refusal("helper") is not None:
                break
            await asyncio.sleep(0.01)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.list_children()

        child_record = envelope.data["children"][0]
        assert child_record["status"] == "running"
        assert child_record["has_result"] is False
        assert child_record["operator_action_required"] is True
        refusal = child_record["termination_refusal"]
        assert refusal["automatic_termination_attempts"] == 3
        assert refusal["automatic_retries_exhausted"] is True
        assert refusal["retry_termination"] is True
        assert lifecycle.get_result("helper") is None

        manager.terminate_child.return_value = True
        await lifecycle.terminate("helper")

    @pytest.mark.asyncio
    async def test_expired_refused_child_stays_visible_and_operator_retryable(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=[])
        manager.get_agent = MagicMock(return_value=child)
        manager.get_children = MagicMock(return_value=["helper"])
        manager.terminate_child = AsyncMock(return_value=False)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=0.01,
        )
        for _ in range(100):
            if lifecycle.get_termination_refusal("helper") is not None:
                break
            await asyncio.sleep(0.01)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        listed = await feature.list_children()

        assert listed.data["count"] == 1
        assert listed.data["children"][0]["name"] == "helper"
        assert listed.data["children"][0]["operator_action_required"] is True

        manager.terminate_child.return_value = True
        terminated = await feature.terminate_child(child_name="helper")

        assert terminated.status is ToolResultStatus.OK
        assert not lifecycle.is_tracked("helper")

    @pytest.mark.asyncio
    async def test_delegate_task_success(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")

        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=child)
        manager.get_children = MagicMock(return_value=[])
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle.report_result = AsyncMock()

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.delegate_task(child_name="helper", task="analyze data")

        assert envelope.status is ToolResultStatus.OK
        assert envelope.data["child_name"] == "helper"
        manager.get_children.assert_not_called()

        # Wait for the async task to finish
        await asyncio.sleep(0.1)
        assert "helper" in feature._child_tasks
        # #F279: completing a delegated task records the result but must NOT
        # finalize/terminate the child. report_result (which runs
        # _terminate_and_cleanup) is NOT called per task, so the child stays
        # alive for the next delegate_task / get_child_result.
        manager._lifecycle.report_result.assert_not_awaited()
        assert feature._child_results["helper"]["success"] is True

    @pytest.mark.asyncio
    async def test_delegate_rejects_another_parents_same_name_replacement(self):
        parent = _make_mock_agent("did:parent")
        removed_child = _make_mock_agent("did:removed")
        replacement = _make_mock_agent("did:replacement")
        manager = MagicMock()
        manager.get_agent = MagicMock(side_effect=[removed_child, replacement])
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])

        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={removed_child.agent_id: (parent.agent_id, "helper")}
        )
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.delegate_task(
            child_name="helper", task="must not cross parent authority"
        )
        await asyncio.sleep(0)

        assert envelope.status is ToolResultStatus.ERROR
        assert "generation changed" in envelope.error
        manager.get_authoritative_children.assert_not_awaited()
        replacement.process_input.assert_not_awaited()
        removed_child.process_input.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_delegate_twice_keeps_child_alive(self):
        """#F279: the documented spawn → delegate → get_result → delegate-again
        flow. A second delegate must succeed (first task didn't kill the child)."""
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=child)
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle.report_result = AsyncMock()
        manager.terminate_child = AsyncMock()

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        first = await feature.delegate_task(child_name="helper", task="task 1")
        await asyncio.sleep(0.05)
        second = await feature.delegate_task(child_name="helper", task="task 2")
        await asyncio.sleep(0.05)

        assert first.status is ToolResultStatus.OK
        assert second.status is ToolResultStatus.OK  # child still alive
        manager._lifecycle.report_result.assert_not_awaited()
        manager.terminate_child.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_spawn_forwards_budget_to_mandate(self):
        """#2113: a per-child budget is now ENFORCED by AgentManager (hold from
        the parent wallet + ceiling'd DelegatedWallet), so the feature forwards it
        on the mandate rather than rejecting it. Refusal of an unbacked budget is
        the manager's job (validated in test_spawn_budget_enforcement)."""
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.spawn_agent = AsyncMock(return_value=_make_mock_agent("did:child"))

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.spawn_agent(name="helper", purpose="x", budget=5.0)

        assert envelope.status is ToolResultStatus.OK
        manager.spawn_agent.assert_awaited_once()
        mandate = manager.spawn_agent.call_args.kwargs["mandate"]
        assert mandate.budget_allocation == 5.0

    @pytest.mark.asyncio
    async def test_delegate_task_not_our_child(self):
        parent = _make_mock_agent("did:parent")
        other = _make_mock_agent("did:other")

        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=other)
        manager.get_authoritative_children = AsyncMock(return_value=[])  # not our child
        manager.get_authoritative_spawn_relations = AsyncMock(return_value={})

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.delegate_task(child_name="stranger", task="hack")

        assert envelope.status is ToolResultStatus.ERROR
        assert "not a child" in envelope.error

    @pytest.mark.asyncio
    async def test_get_child_result_after_delegation(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        child.process_input = AsyncMock(return_value="analysis complete: 42")

        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=child)
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        # Delegate and wait for completion
        await feature.delegate_task(child_name="helper", task="analyze")
        await feature._child_tasks["helper"]

        envelope = await feature.get_child_result(child_name="helper")
        assert envelope.data["ready"] is True
        assert envelope.data["result"] == "analysis complete: 42"

    @pytest.mark.asyncio
    async def test_delegated_held_child_records_typed_refusal(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        latch = HoldState(
            scope=HoldScope.AGENT,
            target_id=child.agent_id,
            reason="operator hold",
            actor_id="did:sovereign:operator",
            set_at="2026-08-28T12:00:00+00:00",
            hold_receipt_id="hold:delegated-child",
            revision=2,
        )
        refusal = HoldTurnRefusal(
            agent_id=child.agent_id,
            effective_state=EffectiveHoldState(host=None, agent=latch),
        )
        child.process_input = AsyncMock(side_effect=refusal)
        manager = MagicMock()
        manager.get_agent.return_value = child
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        await feature.delegate_task(child_name="helper", task="held task")
        await feature._child_tasks["helper"]

        result = await feature.get_child_result(child_name="helper")
        assert result.data["ready"] is True
        assert result.data["success"] is False
        assert result.data["refusal"] == refusal.wire_payload()
        assert "error" not in result.data

    @pytest.mark.asyncio
    async def test_get_child_result_still_running(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")

        # Make the child take a long time
        async def slow_chat(msg):
            await asyncio.sleep(10)
            return "done"

        child.process_input = slow_chat

        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=child)
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        await feature.delegate_task(child_name="helper", task="slow work")

        envelope = await feature.get_child_result(child_name="helper")
        assert envelope.data["ready"] is False
        assert "still running" in envelope.data["note"]

        # Clean up
        feature._child_tasks["helper"].cancel()

    @pytest.mark.asyncio
    async def test_get_child_result_no_task(self):
        feature = _make_spawn_feature(manager=MagicMock())
        envelope = await feature.get_child_result(child_name="nobody")
        assert envelope.data["ready"] is False

    @pytest.mark.asyncio
    async def test_terminate_child_success(self):
        parent = _make_mock_agent("did:parent")

        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle.is_tracked = MagicMock(return_value=True)
        manager._lifecycle.terminate = AsyncMock(return_value=SimpleNamespace())

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.OK
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained_for_restart"] is True
        manager._lifecycle.terminate.assert_awaited_once_with(
            child_name="helper",
            reason="explicit termination",
        )

    @pytest.mark.asyncio
    async def test_terminate_child_explicit_offboard_threads_destructive_intent(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle.is_tracked = MagicMock(return_value=True)
        manager._lifecycle.terminate = AsyncMock(return_value=SimpleNamespace())
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.OK
        assert envelope.data["runtime_offboarded"] is True
        assert envelope.data["runtime_retained_for_restart"] is False
        manager._lifecycle.terminate.assert_awaited_once_with(
            child_name="helper",
            reason="explicit termination",
            offboard_runtime=True,
        )

    @pytest.mark.asyncio
    async def test_terminate_child_reports_stopped_with_retained_runtime(self, caplog):
        """The tool separates successful stop from retained runtime custody."""

        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager.terminate_child = AsyncMock()
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did="did:child",
            parent_did="did:parent",
            ttl_seconds=3600,
        )
        secret_path = Path("/operator/private/runtime/helper")
        secret = "retained-cause-secret"
        manager.terminate_child.side_effect = RuntimeOffboardingRetainedError(
            agent_name="helper",
            agent_id="did:child",
            runtime_path=secret_path,
            cause=OSError(secret),
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        with caplog.at_level("ERROR"):
            envelope = await feature.terminate_child(
                child_name="helper",
                offboard_runtime=True,
            )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.confirmation == "Terminated child 'helper'."
        assert "runtime custody was retained" in envelope.error
        assert "Do not retry termination" in envelope.error
        assert envelope.data == {
            "terminated": True,
            "child_name": "helper",
            "agent_removed": True,
            "runtime_offboard_requested": True,
            "runtime_offboarded": False,
            "runtime_retained": True,
            "runtime_retained_for_restart": False,
            "named_child_runtime_retained": True,
            "named_child_runtime_removed": False,
            "runtime_cleanup_pending": False,
            "runtime_cleanup_state": "retained",
            "operator_action_required": True,
            "retry_termination": False,
            "retained_outcome_count": 1,
            "retained_agents": ["helper"],
            "retained_agent": "helper",
            "pending_agents": [],
            "retained_only_agents": ["helper"],
            "additional_outcome_count": 0,
            "additional_outcome_types": [],
            "runtime_custody_code": "runtime_offboarding_retained",
            "retained_cause_types": ["OSError"],
            "retained_cause_type": "OSError",
        }
        serialized = str(envelope.to_dict()) + caplog.text
        assert str(secret_path) not in serialized
        assert secret not in serialized
        assert lifecycle.is_tracked("helper") is False
        assert lifecycle.get_result("helper").status.value == "terminated"
        manager.terminate_child.assert_awaited_once_with(
            "did:parent",
            "helper",
            offboard_runtime=True,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("cleanup_state", "runtime_retained"),
        (("not_hosted", True), ("already_absent", False)),
    )
    async def test_terminate_child_reports_noop_destructive_cleanup_truthfully(
        self,
        cleanup_state,
        runtime_retained,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager.terminate_child = AsyncMock(
            side_effect=RuntimeOffboardingNotPerformedError(
                agent_name="helper",
                agent_id="did:child",
                cleanup_state=cleanup_state,
            )
        )
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did="did:child",
            parent_did="did:parent",
            ttl_seconds=3600,
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is True
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained"] is runtime_retained
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["named_child_runtime_retained"] is runtime_retained
        assert envelope.data["runtime_cleanup_state"] == cleanup_state
        assert envelope.data["runtime_already_absent"] is (
            cleanup_state == "already_absent"
        )
        assert envelope.data["not_performed_agents"] == ["helper"]
        assert envelope.data["retry_termination"] is False
        assert "Do not retry termination" in envelope.error
        assert lifecycle.is_tracked("helper") is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "named_state",
            "descendant_state",
            "named_runtime_retained",
            "hosted_runtime_configured",
            "runtime_already_absent",
        ),
        (
            ("already_absent", "not_hosted", False, True, True),
            ("not_hosted", "already_absent", True, False, False),
        ),
    )
    async def test_mixed_noop_cascade_fields_are_named_child_scoped(
        self,
        named_state,
        descendant_state,
        named_runtime_retained,
        hosted_runtime_configured,
        runtime_already_absent,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "mixed no-op custody",
                [
                    RuntimeOffboardingNotPerformedError(
                        agent_name="Grandchild",
                        agent_id="did:grandchild",
                        cleanup_state=descendant_state,
                    ),
                    RuntimeOffboardingNotPerformedError(
                        agent_name="Child",
                        agent_id="did:child",
                        cleanup_state=named_state,
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == named_state
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained"] is True
        assert (
            envelope.data["named_child_runtime_retained"]
            is named_runtime_retained
        )
        assert (
            envelope.data["hosted_runtime_configured"]
            is hosted_runtime_configured
        )
        assert envelope.data["runtime_already_absent"] is runtime_already_absent
        assert envelope.data["not_performed_agents"] == ["Child", "Grandchild"]
        assert "finalized_from_absence" not in envelope.data
        manager.terminate_child.assert_awaited_once_with(
            parent.agent_id,
            "Child",
            offboard_runtime=True,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("descendant_state", "runtime_retained"),
        (("not_hosted", True), ("already_absent", False)),
    )
    async def test_descendant_only_noop_never_scopes_named_removed_child(
        self,
        descendant_state,
        runtime_retained,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=RuntimeOffboardingNotPerformedError(
                agent_name="Grandchild",
                agent_id="did:grandchild",
                cleanup_state=descendant_state,
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is True
        assert envelope.data["runtime_cleanup_state"] == "removed"
        assert envelope.data["runtime_retained"] is runtime_retained
        assert envelope.data["named_child_runtime_retained"] is False
        assert envelope.data["named_child_runtime_removed"] is True
        assert "hosted_runtime_configured" not in envelope.data
        assert "runtime_already_absent" not in envelope.data
        assert envelope.data["not_performed_agents"] == ["Grandchild"]
        assert "mixed runtime custody outcomes" in envelope.error

    @pytest.mark.asyncio
    async def test_retained_named_child_and_descendant_noop_preserve_both_facts(
        self,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        retained = RuntimeOffboardingRetainedError(
            agent_name="Child",
            agent_id="did:child",
            runtime_path=Path("/private/child-runtime"),
            cause=OSError("private-retained-detail"),
        )
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "mixed retained and no-op custody",
                [
                    retained,
                    RuntimeOffboardingNotPerformedError(
                        agent_name="Grandchild",
                        agent_id="did:grandchild",
                        cleanup_state="not_hosted",
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == "retained"
        assert envelope.data["runtime_retained"] is True
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["retained_agents"] == ["Child"]
        assert envelope.data["pending_agents"] == []
        assert envelope.data["retained_only_agents"] == ["Child"]
        assert envelope.data["not_performed_agents"] == ["Grandchild"]
        assert envelope.data["runtime_custody_code"] == (
            "runtime_offboarding_retained"
        )
        assert envelope.data["runtime_custody_codes"] == [
            "runtime_offboarding_retained",
            "runtime_offboarding_not_performed",
        ]
        assert "hosted_runtime_configured" not in envelope.data
        assert "runtime_already_absent" not in envelope.data
        assert "Child" in envelope.error
        assert "Grandchild" in envelope.error
        assert "retained tree" in envelope.error
        assert "was retained for Child" in envelope.error
        assert "may complete" not in envelope.error
        serialized = str(envelope.to_dict())
        assert "/private/child-runtime" not in serialized
        assert "private-retained-detail" not in serialized

    @pytest.mark.asyncio
    async def test_descendant_retention_does_not_override_removed_named_child(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=RuntimeOffboardingRetainedError(
                agent_name="Grandchild",
                agent_id="did:grandchild",
                runtime_path=Path("/private/grandchild-runtime"),
                cause=OSError("private-grandchild-detail"),
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == "removed"
        assert envelope.data["named_child_runtime_removed"] is True
        assert envelope.data["named_child_runtime_retained"] is False
        assert envelope.data["retained_agents"] == ["Grandchild"]
        assert envelope.data["runtime_retained"] is True
        assert "Grandchild" in envelope.error
        serialized = str(envelope.to_dict())
        assert "/private/grandchild-runtime" not in serialized
        assert "private-grandchild-detail" not in serialized

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("named_state", "named_runtime_retained"),
        (("already_absent", False), ("not_hosted", True)),
    )
    async def test_descendant_retention_preserves_named_child_noop_state(
        self,
        named_state,
        named_runtime_retained,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "descendant retained and named child no-op",
                [
                    RuntimeOffboardingRetainedError(
                        agent_name="Grandchild",
                        agent_id="did:grandchild",
                        runtime_path=Path("/private/grandchild-runtime"),
                        cause=OSError("private-grandchild-detail"),
                    ),
                    RuntimeOffboardingNotPerformedError(
                        agent_name="Child",
                        agent_id="did:child",
                        cleanup_state=named_state,
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == named_state
        assert (
            envelope.data["named_child_runtime_retained"]
            is named_runtime_retained
        )
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["retained_agents"] == ["Grandchild"]
        assert envelope.data["not_performed_agents"] == ["Child"]
        assert envelope.data["runtime_custody_code"] == (
            "runtime_offboarding_retained"
        )
        assert envelope.data["runtime_custody_codes"] == [
            "runtime_offboarding_retained",
            "runtime_offboarding_not_performed",
        ]
        serialized = str(envelope.to_dict())
        assert "/private/grandchild-runtime" not in serialized
        assert "private-grandchild-detail" not in serialized

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("named_pending", "descendant_pending", "named_cleanup_state"),
        ((True, False, "pending"), (False, True, "retained")),
    )
    async def test_retained_cleanup_state_is_named_child_scoped(
        self,
        named_pending,
        descendant_pending,
        named_cleanup_state,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "opposite retained cleanup states",
                [
                    RuntimeOffboardingRetainedError(
                        agent_name="Child",
                        agent_id="did:child",
                        runtime_path=Path("/private/child-runtime"),
                        cause=OSError("private-child-detail"),
                        cleanup_pending=named_pending,
                    ),
                    RuntimeOffboardingRetainedError(
                        agent_name="Grandchild",
                        agent_id="did:grandchild",
                        runtime_path=Path("/private/grandchild-runtime"),
                        cause=OSError("private-grandchild-detail"),
                        cleanup_pending=descendant_pending,
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == named_cleanup_state
        assert envelope.data["runtime_cleanup_pending"] is True
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["retained_agents"] == ["Child", "Grandchild"]
        pending_agent = "Child" if named_pending else "Grandchild"
        retained_agent = "Grandchild" if named_pending else "Child"
        assert envelope.data["pending_agents"] == [pending_agent]
        assert envelope.data["retained_only_agents"] == [retained_agent]
        assert f"still pending for {pending_agent}" in envelope.error
        assert f"was retained for {retained_agent}" in envelope.error
        assert f"still pending for {retained_agent}" not in envelope.error
        assert f"{retained_agent} and may complete" not in envelope.error
        serialized = str(envelope.to_dict())
        assert "/private/child-runtime" not in serialized
        assert "/private/grandchild-runtime" not in serialized
        assert "private-child-detail" not in serialized
        assert "private-grandchild-detail" not in serialized

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("named_pending", "descendant_pending", "named_cleanup_state"),
        ((True, False, "pending"), (False, True, "retained")),
    )
    async def test_mixed_retained_and_noop_messages_scope_pending_agents(
        self,
        named_pending,
        descendant_pending,
        named_cleanup_state,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "mixed retained states and no-op custody",
                [
                    RuntimeOffboardingRetainedError(
                        agent_name="Child",
                        agent_id="did:child",
                        runtime_path=Path("/private/child-runtime"),
                        cause=OSError("private-child-detail"),
                        cleanup_pending=named_pending,
                    ),
                    RuntimeOffboardingRetainedError(
                        agent_name="Grandchild",
                        agent_id="did:grandchild",
                        runtime_path=Path("/private/grandchild-runtime"),
                        cause=OSError("private-grandchild-detail"),
                        cleanup_pending=descendant_pending,
                    ),
                    RuntimeOffboardingNotPerformedError(
                        agent_name="StorageGrandchild",
                        agent_id="did:storage-grandchild",
                        cleanup_state="not_hosted",
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        pending_agent = "Child" if named_pending else "Grandchild"
        retained_agent = "Grandchild" if named_pending else "Child"
        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == named_cleanup_state
        assert envelope.data["runtime_cleanup_pending"] is True
        assert envelope.data["pending_agents"] == [pending_agent]
        assert envelope.data["retained_only_agents"] == [retained_agent]
        assert envelope.data["not_performed_agents"] == ["StorageGrandchild"]
        assert f"still pending for {pending_agent}" in envelope.error
        assert f"was retained for {retained_agent}" in envelope.error
        assert f"still pending for {retained_agent}" not in envelope.error
        assert f"{retained_agent} and may complete" not in envelope.error
        assert "not performed for StorageGrandchild" in envelope.error
        serialized = str(envelope.to_dict())
        assert "/private/child-runtime" not in serialized
        assert "/private/grandchild-runtime" not in serialized
        assert "private-child-detail" not in serialized
        assert "private-grandchild-detail" not in serialized

    @pytest.mark.asyncio
    async def test_terminate_child_maps_real_shutdown_handoff_to_pending_partial(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "kestrel_sovereign.multi_agent.agent_manager.SHUTDOWN_TIMEOUT",
            0.01,
        )

        class HostileChild:
            agent_id = "did:child:handoff"

            def __init__(self):
                self.shutdown_entered = asyncio.Event()
                self.allow_shutdown_finish = asyncio.Event()

            async def shutdown(self):
                self.shutdown_entered.set()
                while not self.allow_shutdown_finish.is_set():
                    try:
                        await self.allow_shutdown_finish.wait()
                    except asyncio.CancelledError:
                        pass

            def handoff_shutdown_to_reaper(self, shutdown_task):
                async def reap():
                    await asyncio.shield(shutdown_task)

                return asyncio.create_task(reap())

        parent = _make_mock_agent("did:parent")
        child = HostileChild()
        manager = AgentManager()
        _register_spawn_parent(manager, parent)
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children[parent.agent_id] = ["helper"]
        _use_runtime_projection_as_authority_test_double(manager)
        manager._offboard_agent_runtime_namespace = AsyncMock(return_value=(False, None))
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=3600,
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        try:
            envelope = await feature.terminate_child(
                child_name="helper",
                offboard_runtime=True,
            )

            assert envelope.status is ToolResultStatus.PARTIAL
            assert envelope.data["runtime_cleanup_state"] == "pending"
            assert envelope.data["retry_termination"] is False
            assert envelope.data["retained_agent"] == "helper"
            assert manager.get_agent("helper") is None
            manager._offboard_agent_runtime_namespace.assert_not_awaited()

            child.allow_shutdown_finish.set()
            assert await manager.drain_quarantined_shutdowns() is False
        finally:
            child.allow_shutdown_finish.set()

        manager._offboard_agent_runtime_namespace.assert_awaited_once_with(
            child, name="helper",
            withdrawals=[],
        )

    @pytest.mark.asyncio
    async def test_terminate_child_flattens_grouped_retained_agents(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager.terminate_child = AsyncMock()
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did="did:child",
            parent_did="did:parent",
            ttl_seconds=3600,
        )
        manager.terminate_child.side_effect = ExceptionGroup(
            "retained descendants",
            [
                RuntimeOffboardingRetainedError(
                    agent_name="helper",
                    agent_id="did:child",
                    runtime_path=Path("/private/helper"),
                    cause=OSError("helper-secret"),
                ),
                ExceptionGroup(
                    "nested",
                    [
                        RuntimeOffboardingRetainedError(
                            agent_name="grandchild",
                            agent_id="did:grandchild",
                            runtime_path=Path("/private/grandchild"),
                            cause=PermissionError("grandchild-secret"),
                        )
                    ],
                ),
            ],
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["retained_agents"] == ["grandchild", "helper"]
        assert "retained_agent" not in envelope.data
        assert envelope.data["retained_outcome_count"] == 2
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["additional_outcome_count"] == 0
        assert envelope.data["retained_cause_types"] == [
            "OSError",
            "PermissionError",
        ]
        serialized = str(envelope.to_dict())
        assert "/private" not in serialized
        assert "helper-secret" not in serialized
        assert "grandchild-secret" not in serialized

    @pytest.mark.asyncio
    async def test_terminate_child_reports_descendant_custody_truthfully(
        self,
        tmp_path,
    ):
        parent = _make_mock_agent("did:parent")
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child")
        grandchild = _make_mock_agent("did:grandchild")
        manager._agents.update({"Child": child, "Grandchild": grandchild})
        manager._agent_names.update(
            {child.agent_id: "Child", grandchild.agent_id: "Grandchild"}
        )
        manager._parent_children["did:parent"] = ["Child"]
        manager._parent_children[child.agent_id] = ["Grandchild"]
        _use_runtime_projection_as_authority_test_double(manager)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="Child",
            child_did="did:child",
            parent_did="did:parent",
            ttl_seconds=3600,
        )
        descendant_retained = RuntimeOffboardingRetainedError(
            agent_name="Grandchild",
            agent_id="did:grandchild",
            runtime_path=Path("/private/grandchild"),
            cause=OSError("descendant-secret"),
        )

        async def remove_agent(
            name: str,
            *,
            offboard_runtime: bool,
            _lifecycle_cleanup_expected_agent_id: str,
        ) -> bool:
            assert offboard_runtime is True
            assert _lifecycle_cleanup_expected_agent_id == manager.get_agent(
                name
            ).agent_id
            removed = manager._agents.pop(name, None)
            if removed is None:
                return False
            manager._agent_names.pop(removed.agent_id, None)
            if name == "Grandchild":
                raise descendant_retained
            return True

        manager.remove_agent = AsyncMock(side_effect=remove_agent)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["retained_agent"] == "Grandchild"
        assert envelope.data["retained_agents"] == ["Grandchild"]
        assert envelope.data["named_child_runtime_retained"] is False
        assert envelope.data["named_child_runtime_removed"] is True
        assert "Child" not in envelope.error
        assert "Grandchild" in envelope.error
        assert "descendant-secret" not in str(envelope.to_dict())
        assert manager.remove_agent.await_args_list == [
            (
                ("Grandchild",),
                {
                    "offboard_runtime": True,
                    "_lifecycle_cleanup_expected_agent_id": "did:grandchild",
                },
            ),
            (
                ("Child",),
                {
                    "offboard_runtime": True,
                    "_lifecycle_cleanup_expected_agent_id": "did:child",
                },
            ),
        ]
        assert manager.get_agent("Child") is None
        assert manager.get_agent("Grandchild") is None
        assert manager.get_children("did:parent") == []

    @pytest.mark.asyncio
    async def test_descendant_not_performed_never_claims_runtime_offboarded(
        self,
        tmp_path,
    ):
        """A surviving grandchild makes subtree custody unknown, not removed."""

        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        grandchild = _make_mock_agent("did:grandchild")
        manager = AgentManager(base_data_dir=tmp_path)
        manager._agents.update({"Child": child, "Grandchild": grandchild})
        manager._agent_names.update(
            {child.agent_id: "Child", grandchild.agent_id: "Grandchild"}
        )
        manager._parent_children[parent.agent_id] = ["Child"]
        manager._parent_children[child.agent_id] = ["Grandchild"]
        _use_runtime_projection_as_authority_test_double(manager)
        manager._lifecycle = None
        manager.terminate_children = AsyncMock(
            side_effect=BaseExceptionGroup(
                "descendant was not removed",
                [
                    asyncio.CancelledError(),
                    ChildTerminationNotPerformedError(child_name="Grandchild"),
                ],
            )
        )

        async def remove_named_child(
            name: str,
            *,
            offboard_runtime: bool,
            _lifecycle_cleanup_expected_agent_id: str,
        ) -> bool:
            assert name == "Child"
            assert offboard_runtime is True
            assert _lifecycle_cleanup_expected_agent_id == child.agent_id
            removed = manager._agents.pop(name)
            manager._agent_names.pop(removed.agent_id)
            return True

        manager.remove_agent = AsyncMock(side_effect=remove_named_child)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is True
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained"] is True
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["runtime_cleanup_state"] == "removed"
        assert envelope.data["named_child_runtime_removed"] is True
        assert envelope.data["surviving_subtree_agents"] == ["Grandchild"]
        assert envelope.data["retry_termination"] is False
        assert envelope.data["retry_descendant_termination"] is True
        assert envelope.data["retry_descendant_agents"] == ["Grandchild"]
        assert "Grandchild" in envelope.error
        assert "Retry termination" in envelope.error
        manager.terminate_children.assert_awaited_once_with(
            child.agent_id,
            offboard_runtime=True,
        )
        manager.remove_agent.assert_awaited_once_with(
            "Child",
            offboard_runtime=True,
            _lifecycle_cleanup_expected_agent_id=child.agent_id,
        )
        assert manager.get_agent("Grandchild") is grandchild

    @pytest.mark.asyncio
    async def test_descendant_tnp_and_retention_leave_named_removed_state(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=BaseExceptionGroup(
                "descendant termination and custody outcomes",
                [
                    ChildTerminationNotPerformedError(child_name="Grandchild"),
                    RuntimeOffboardingRetainedError(
                        agent_name="OtherGrandchild",
                        agent_id="did:other-grandchild",
                        runtime_path=Path("/private/other-grandchild"),
                        cause=OSError("private-retained-detail"),
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == "removed"
        assert envelope.data["named_child_runtime_removed"] is True
        assert envelope.data["named_child_runtime_retained"] is False
        assert envelope.data["named_child_termination_not_performed"] is False
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["surviving_subtree_agents"] == ["Grandchild"]
        assert envelope.data["retained_agents"] == ["OtherGrandchild"]
        assert envelope.data["retained_only_agents"] == ["OtherGrandchild"]
        assert envelope.data["pending_agents"] == []
        assert "OtherGrandchild" in envelope.error
        serialized = str(envelope.to_dict())
        assert "/private/other-grandchild" not in serialized
        assert "private-retained-detail" not in serialized

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("named_outcome", "named_cleanup_state", "named_runtime_retained"),
        (
            ("already_absent", "already_absent", False),
            ("retained", "retained", True),
        ),
    )
    async def test_descendant_tnp_preserves_named_child_custody_state(
        self,
        named_outcome,
        named_cleanup_state,
        named_runtime_retained,
    ):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        if named_outcome == "retained":
            named_error = RuntimeOffboardingRetainedError(
                agent_name="Child",
                agent_id="did:child",
                runtime_path=Path("/private/child-runtime"),
                cause=OSError("private-child-detail"),
            )
        else:
            named_error = RuntimeOffboardingNotPerformedError(
                agent_name="Child",
                agent_id="did:child",
                cleanup_state=named_outcome,
            )
        manager.terminate_child = AsyncMock(
            side_effect=BaseExceptionGroup(
                "descendant termination and named custody outcomes",
                [
                    ChildTerminationNotPerformedError(child_name="Grandchild"),
                    named_error,
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_cleanup_state"] == named_cleanup_state
        assert (
            envelope.data["named_child_runtime_retained"]
            is named_runtime_retained
        )
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["named_child_termination_not_performed"] is False
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["surviving_subtree_agents"] == ["Grandchild"]
        serialized = str(envelope.to_dict())
        assert "/private/child-runtime" not in serialized
        assert "private-child-detail" not in serialized

    @pytest.mark.asyncio
    async def test_descendant_not_performed_rejects_unsafe_name_metadata(self):
        """Manager metadata cannot reflect traversal-like names into a tool result."""

        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["Child"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        unsafe = ChildTerminationNotPerformedError(child_name="../private")
        manager.terminate_child = AsyncMock(
            side_effect=BaseExceptionGroup(
                "unsafe descendant metadata",
                [asyncio.CancelledError(), unsafe],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        with pytest.raises(BaseExceptionGroup) as raised:
            await feature.terminate_child(
                child_name="Child",
                offboard_runtime=True,
            )

        assert raised.value.exceptions[1] is unsafe

    @pytest.mark.asyncio
    async def test_terminate_child_flattens_retained_and_cancellation(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager.terminate_child = AsyncMock()
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="helper",
            child_did="did:child",
            parent_did="did:parent",
            ttl_seconds=3600,
        )
        manager.terminate_child.side_effect = BaseExceptionGroup(
            "cancelled cleanup",
            [
                asyncio.CancelledError("private-cancel-text"),
                RuntimeOffboardingRetainedError(
                    agent_name="helper",
                    agent_id="did:child",
                    runtime_path=Path("/private/helper"),
                    cause=TimeoutError("private-timeout-text"),
                    cleanup_pending=True,
                ),
            ],
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["additional_outcome_count"] == 1
        assert envelope.data["additional_outcome_types"] == ["CancelledError"]
        assert envelope.data["runtime_cleanup_pending"] is True
        assert envelope.data["runtime_cleanup_state"] == "pending"
        assert "may complete" in envelope.error
        serialized = str(envelope.to_dict())
        assert "private-cancel-text" not in serialized
        assert "private-timeout-text" not in serialized
        assert "/private/helper" not in serialized
        manager.terminate_child.assert_awaited_once_with(
            "did:parent",
            "helper",
            offboard_runtime=True,
        )

    @pytest.mark.asyncio
    async def test_terminate_child_preserves_active_cancellation_group(self):
        from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task

        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        retained = RuntimeOffboardingRetainedError(
            agent_name="helper",
            agent_id="did:child",
            runtime_path=Path("/private/helper"),
            cause=OSError("private-custody-text"),
        )

        async def actively_cancelled(*_args, **_kwargs):
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            raise BaseExceptionGroup(
                "active cancellation and custody",
                [asyncio.CancelledError(), retained],
            )

        manager.terminate_child = AsyncMock(side_effect=actively_cancelled)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        # The actual invocation owns its cancellation, not pytest's runner.
        # Python 3.11 uncancel() does not retract pending cancellation delivery.
        operation = create_owned_task(feature.terminate_child(child_name="helper"))
        outcome = await await_owned_task(operation)
        assert operation.done()
        assert isinstance(outcome.error, BaseExceptionGroup)
        assert any(isinstance(item, asyncio.CancelledError)
                   for item in outcome.error.exceptions)
        assert retained in outcome.error.exceptions

    @pytest.mark.asyncio
    async def test_terminate_child_supports_typed_reconciliation_outcome(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ChildTerminationReconciliationError(
                child_name="helper",
                cause=OSError("private-reconcile-text"),
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_offboard_requested"] is False
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained"] is True
        assert envelope.data["runtime_retained_for_restart"] is True
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["runtime_cleanup_state"] == "not_requested"
        assert envelope.data["tracking_reconciled"] is False
        assert envelope.data["additional_outcome_types"] == [
            "ChildTerminationReconciliationError"
        ]
        assert "private-reconcile-text" not in str(envelope.to_dict())

    @pytest.mark.asyncio
    async def test_destructive_reconciliation_partial_reports_runtime_removed(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ChildTerminationReconciliationError(
                child_name="helper",
                cause=OSError("private-reconcile-text"),
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["runtime_offboard_requested"] is True
        assert envelope.data["runtime_offboarded"] is True
        assert envelope.data["runtime_retained"] is False
        assert envelope.data["runtime_retained_for_restart"] is False
        assert envelope.data["named_child_runtime_retained"] is False
        assert envelope.data["named_child_runtime_removed"] is True
        assert envelope.data["runtime_cleanup_state"] == "removed"
        assert envelope.data["tracking_reconciled"] is False
        assert "private-reconcile-text" not in str(envelope.to_dict())
        manager.terminate_child.assert_awaited_once_with(
            parent.agent_id,
            "helper",
            offboard_runtime=True,
        )

    @pytest.mark.asyncio
    async def test_terminate_child_flattens_retained_and_reconciliation(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(
            side_effect=ExceptionGroup(
                "custody and reconciliation",
                [
                    RuntimeOffboardingRetainedError(
                        agent_name="grandchild",
                        agent_id="did:grandchild",
                        runtime_path=Path("/private/grandchild"),
                        cause=OSError("private-custody-text"),
                    ),
                    ChildTerminationReconciliationError(
                        child_name="helper",
                        cause=OSError("private-reconcile-text"),
                    ),
                ],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["retained_agent"] == "grandchild"
        assert envelope.data["runtime_offboard_requested"] is False
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_retained_for_restart"] is True
        assert envelope.data["runtime_cleanup_state"] == "not_requested"
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["tracking_reconciled"] is False
        assert envelope.data["additional_outcome_count"] == 1
        assert envelope.data["additional_outcome_types"] == [
            "ChildTerminationReconciliationError"
        ]
        serialized = str(envelope.to_dict())
        assert "/private/grandchild" not in serialized
        assert "private-custody-text" not in serialized
        assert "private-reconcile-text" not in serialized

    @pytest.mark.asyncio
    async def test_terminate_child_reraises_unsupported_grouped_failure(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        retained = RuntimeOffboardingRetainedError(
            agent_name="helper",
            agent_id="did:child",
            runtime_path=Path("/private/helper"),
            cause=OSError("private-custody-text"),
        )
        programmer_failure = AssertionError("programmer invariant")
        manager.terminate_child = AsyncMock(
            side_effect=BaseExceptionGroup(
                "mixed unsupported outcome",
                [retained, programmer_failure],
            )
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        with pytest.raises(BaseExceptionGroup) as raised:
            await feature.terminate_child(child_name="helper")

        assert programmer_failure in raised.value.exceptions

    @pytest.mark.asyncio
    async def test_terminate_child_reraises_untyped_operational_failure(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.get_agent = MagicMock(return_value=None)
        manager._lifecycle = None
        failure = RuntimeError("untyped lifecycle failure")
        manager.terminate_child = AsyncMock(side_effect=failure)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        with pytest.raises(RuntimeError) as raised:
            await feature.terminate_child(child_name="helper")

        assert raised.value is failure

    @pytest.mark.asyncio
    async def test_terminate_child_falls_back_without_lifecycle(self):
        parent = _make_mock_agent("did:parent")

        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(return_value=True)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.OK
        manager.terminate_child.assert_awaited_once_with("did:parent", "helper")

    @pytest.mark.asyncio
    async def test_terminate_child_false_result_remains_error(self):
        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager._lifecycle = None
        manager.terminate_child = AsyncMock(return_value=False)
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.ERROR
        assert envelope.error == "Failed to terminate 'helper'"
        manager.terminate_child.assert_awaited_once_with("did:parent", "helper")

    @pytest.mark.asyncio
    async def test_real_lifecycle_preserves_manager_false_as_tool_error(self):
        """Lifecycle tracking cannot turn a pruned manager edge into success."""

        parent = _make_mock_agent("did:parent")
        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=["helper"])
        manager.terminate_child = AsyncMock(return_value=False)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            "helper",
            "did:helper",
            parent.agent_id,
            ttl_seconds=3600,
        )
        lifecycle._fire_hook = AsyncMock()
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        ttl_task = lifecycle._tracked["helper"].ttl_task

        envelope = await feature.terminate_child(child_name="helper")

        assert envelope.status is ToolResultStatus.ERROR
        assert envelope.error == "Failed to terminate 'helper'"
        assert lifecycle.is_tracked("helper")
        assert lifecycle.get_result("helper") is None
        assert lifecycle._tracked["helper"].ttl_task is ttl_task
        assert ttl_task is not None and not ttl_task.done()
        lifecycle._fire_hook.assert_not_awaited()
        manager.terminate_child.assert_awaited_once_with(
            parent.agent_id,
            "helper",
        )

        manager.terminate_child.return_value = True
        retried = await feature.terminate_child(child_name="helper")

        assert retried.status is ToolResultStatus.OK
        assert manager.terminate_child.await_count == 2
        assert not lifecycle.is_tracked("helper")
        assert lifecycle.get_result("helper").status.value == "terminated"
        lifecycle._fire_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_destructive_terminate_losing_to_offboard_has_unknown_custody(
        self, tmp_path, caplog
    ):
        """A destructive winner is not retention proof for the losing request."""

        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child:destructive-request-race")
        manager = AgentManager(base_data_dir=tmp_path)
        scope = resolve_isolated_runtime_namespace(
            manager._isolated_runtime_root,
            derive_isolated_runtime_namespace(child.agent_id),
        )
        prepare_isolated_runtime_namespace(
            scope,
            child.agent_id,
            relative_directories=(("feature_venvs", "feature-safe"),),
        )
        credential = scope.path / "feature_venvs" / "feature-safe" / "credential"
        credential.write_text("deleted-by-concurrent-offboard")
        child.isolated_runtime_scope = scope
        manager._agents["worker"] = child
        manager._agent_names[child.agent_id] = "worker"
        manager._parent_children[parent.agent_id] = ["worker"]
        _use_runtime_projection_as_authority_test_double(manager)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="worker",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=3600,
            mode=SpawnMode.EPHEMERAL,
        )
        lifecycle._fire_hook = AsyncMock()
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        caplog.set_level("WARNING", logger="kestrel_sovereign.spawn.lifecycle")

        await lifecycle._lock.acquire()
        tool_task = asyncio.create_task(
            feature.terminate_child("worker", offboard_runtime=True)
        )
        try:
            for _ in range(100):
                if getattr(lifecycle._lock, "_waiters", None):
                    break
                await asyncio.sleep(0)
            assert getattr(lifecycle._lock, "_waiters", None)
            assert (
                await manager.remove_agent("worker", offboard_runtime=True) is True
            )
            assert manager.get_agent("worker") is None
            assert manager.get_children(parent.agent_id) == []
            assert not scope.path.exists()
        finally:
            lifecycle._lock.release()

        envelope = await tool_task

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is True
        assert envelope.data["runtime_offboarded"] is False
        assert "runtime_retained" not in envelope.data
        assert "named_child_runtime_retained" not in envelope.data
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["runtime_retention_unknown"] is True
        assert envelope.data["runtime_cleanup_state"] == "custody_unknown"
        assert envelope.data["runtime_already_absent"] is False
        assert envelope.data["finalized_from_absence"] is True
        assert "hosted_runtime_configured" not in envelope.data
        assert envelope.data["operator_action_required"] is True
        assert "operator reconciliation" in envelope.error
        assert not credential.exists()
        assert not lifecycle.is_tracked("worker")
        stored_result = lifecycle.get_result("worker")
        assert stored_result.status.value == "terminated"
        assert stored_result.finalized_from_absence is True
        assert "Finalizing child 'worker' from routing absence" in caplog.text
        assert "offboard_runtime=True" in caplog.text
        assert "runtime custody is unknown" in caplog.text
        assert str(scope.path) not in caplog.text
        lifecycle._fire_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_nondestructive_terminate_losing_to_offboard_has_unknown_custody(
        self, tmp_path, caplog
    ):
        """Routing absence cannot be promoted to a restart-retention claim."""

        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child:destructive-delete-race")
        manager = AgentManager(base_data_dir=tmp_path)
        scope = resolve_isolated_runtime_namespace(
            manager._isolated_runtime_root,
            derive_isolated_runtime_namespace(child.agent_id),
        )
        prepare_isolated_runtime_namespace(
            scope,
            child.agent_id,
            relative_directories=(("feature_venvs", "feature-safe"),),
        )
        credential = scope.path / "feature_venvs" / "feature-safe" / "credential"
        credential.write_text("deleted-by-concurrent-offboard")
        child.isolated_runtime_scope = scope
        manager._agents["worker"] = child
        manager._agent_names[child.agent_id] = "worker"
        manager._parent_children[parent.agent_id] = ["worker"]
        _use_runtime_projection_as_authority_test_double(manager)
        lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle = lifecycle
        await lifecycle.register(
            child_name="worker",
            child_did=child.agent_id,
            parent_did=parent.agent_id,
            ttl_seconds=3600,
            mode=SpawnMode.EPHEMERAL,
        )
        lifecycle._fire_hook = AsyncMock()
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        caplog.set_level("WARNING", logger="kestrel_sovereign.spawn.lifecycle")

        await lifecycle._lock.acquire()
        tool_task = asyncio.create_task(feature.terminate_child("worker"))
        try:
            for _ in range(100):
                if getattr(lifecycle._lock, "_waiters", None):
                    break
                await asyncio.sleep(0)
            assert getattr(lifecycle._lock, "_waiters", None)
            assert (
                await manager.remove_agent("worker", offboard_runtime=True) is True
            )
            assert manager.get_agent("worker") is None
            assert manager.get_children(parent.agent_id) == []
            assert not scope.path.exists()
        finally:
            lifecycle._lock.release()

        envelope = await tool_task

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is True
        assert envelope.data["finalized_from_absence"] is True
        assert envelope.data["runtime_offboard_requested"] is False
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["runtime_cleanup_state"] == "custody_unknown"
        assert envelope.data["runtime_already_absent"] is False
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["runtime_retention_unknown"] is True
        assert "runtime_retained" not in envelope.data
        assert "runtime_retained_for_restart" not in envelope.data
        assert "named_child_runtime_retained" not in envelope.data
        assert "named_child_runtime_removed" not in envelope.data
        assert envelope.data["retry_termination"] is False
        assert "reconcile runtime custody" in envelope.error
        assert not credential.exists()
        assert not lifecycle.is_tracked("worker")
        stored_result = lifecycle.get_result("worker")
        assert stored_result.status.value == "terminated"
        assert stored_result.finalized_from_absence is True
        assert "Finalizing child 'worker' from routing absence" in caplog.text
        assert "offboard_runtime=False" in caplog.text
        assert "runtime custody is unknown" in caplog.text
        assert str(scope.path) not in caplog.text
        lifecycle._fire_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_descendant_failure_never_claims_named_child_removed(
        self,
        tmp_path,
    ):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        manager = AgentManager(base_data_dir=tmp_path)
        manager._agents["Child"] = child
        manager._agent_names[child.agent_id] = "Child"
        manager._parent_children[parent.agent_id] = ["Child"]
        _use_runtime_projection_as_authority_test_double(manager)
        manager.terminate_children = AsyncMock(
            side_effect=ChildTerminationReconciliationError(
                child_name="Grandchild",
                cause=OSError("private descendant path"),
            )
        )
        manager.remove_agent = AsyncMock(return_value=False)
        manager._lifecycle = None
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        envelope = await feature.terminate_child(
            child_name="Child",
            offboard_runtime=True,
        )

        assert envelope.status is ToolResultStatus.PARTIAL
        assert envelope.data["terminated"] is False
        assert envelope.data["agent_removed"] is False
        assert envelope.data["runtime_offboarded"] is False
        assert envelope.data["named_child_runtime_removed"] is False
        assert envelope.data["named_child_runtime_retained"] is True
        assert envelope.data["runtime_cleanup_state"] == (
            "termination_not_performed"
        )
        assert envelope.data["runtime_retained"] is True
        assert envelope.data["runtime_custody_known"] is False
        assert envelope.data["retry_termination"] is True
        assert envelope.data["named_child_termination_not_performed"] is True
        assert envelope.data["retry_named_child_termination"] is True
        assert envelope.data["surviving_subtree_agents"] == []
        assert envelope.data["retry_descendant_termination"] is False
        assert envelope.data["retry_descendant_agents"] == []
        assert envelope.data["additional_outcome_types"] == [
            "ChildTerminationNotPerformedError",
            "ChildTerminationReconciliationError",
        ]
        assert "named child" in envelope.error
        assert "named descendant" not in envelope.error
        assert "private descendant path" not in str(envelope.to_dict())

    @pytest.mark.asyncio
    async def test_terminate_child_not_ours(self):
        parent = _make_mock_agent("did:parent")

        manager = MagicMock()
        manager.get_authoritative_children = AsyncMock(return_value=[])

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        envelope = await feature.terminate_child(child_name="stranger")

        assert envelope.status is ToolResultStatus.ERROR
        assert "not a child" in envelope.error

    @pytest.mark.asyncio
    async def test_shutdown_cancels_tasks(self):
        feature = _make_spawn_feature(manager=MagicMock())

        # Simulate a running task
        async def long_running():
            await asyncio.sleep(100)

        feature._child_tasks["helper"] = asyncio.create_task(long_running())
        feature._child_results["helper"] = {"some": "data"}

        await feature.shutdown()

        assert len(feature._child_tasks) == 0
        assert len(feature._child_results) == 0

    @pytest.mark.asyncio
    async def test_shutdown_detaches_delegated_task_that_suppresses_cancellation(self):
        """Delegated cognition cannot defeat the bounded feature shutdown."""

        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        allow_finish = asyncio.Event()

        async def suppress_cancellation(_task):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await allow_finish.wait()
            return "late stale result"

        child.process_input = suppress_cancellation
        manager = MagicMock()
        manager.get_agent = MagicMock(return_value=child)
        manager.get_children = MagicMock(return_value=["helper"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "helper")}
        )
        feature = _make_spawn_feature(parent_agent=parent, manager=manager)
        await feature.delegate_task(child_name="helper", task="never finish")
        delegated = feature._child_tasks["helper"]
        await asyncio.wait_for(started.wait(), timeout=1)
        shutdown = asyncio.create_task(feature.shutdown())
        try:
            done, _pending = await asyncio.wait({shutdown}, timeout=0.1)
            assert shutdown in done
            await shutdown
            await asyncio.wait_for(cancellation_seen.wait(), timeout=0.1)
            assert feature._child_tasks == {}
            assert feature._child_results == {}
        finally:
            allow_finish.set()
            await asyncio.wait_for(asyncio.shield(delegated), timeout=1)

        assert feature._child_results == {}

    @pytest.mark.asyncio
    async def test_standalone_shutdown_defers_descendant_close_until_delegated_turn_quiesces(
        self, tmp_path
    ):
        """A detached child turn must retain its runtime until it is terminal."""

        parent = _make_mock_agent("did:test:standalone-busy-parent")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path / "agent_data" / "StandaloneBusyParent" / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        feature._standalone_restore_pending = False

        child = _make_mock_agent("did:test:standalone-busy-child")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        allow_finish = asyncio.Event()
        descendant_shutdown = asyncio.Event()
        closed_while_busy = False

        async def suppress_cancellation(_task):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await allow_finish.wait()
            return "late stale result"

        async def close_descendants(_root):
            nonlocal closed_while_busy
            closed_while_busy = not delegated.done()
            descendant_shutdown.set()

        child.process_input = suppress_cancellation
        manager._agents["Helper"] = child
        manager._agent_names[child.agent_id] = "Helper"
        manager._parent_children[parent.agent_id] = ["Helper"]
        _use_runtime_projection_as_authority_test_double(manager)
        manager.shutdown_spawn_authority_tree = AsyncMock(
            side_effect=close_descendants
        )

        await feature.delegate_task(child_name="Helper", task="keep working")
        delegated = feature._child_tasks["Helper"]
        await asyncio.wait_for(started.wait(), timeout=1)
        try:
            await asyncio.wait_for(feature.shutdown(), timeout=0.1)
            await asyncio.wait_for(cancellation_seen.wait(), timeout=0.1)
            assert not descendant_shutdown.is_set()

            allow_finish.set()
            await asyncio.wait_for(descendant_shutdown.wait(), timeout=1)
            assert not closed_while_busy
        finally:
            allow_finish.set()
            await asyncio.wait_for(asyncio.shield(delegated), timeout=1)

        manager.shutdown_spawn_authority_tree.assert_awaited_once_with(parent)
        assert feature._child_results == {}

    @pytest.mark.asyncio
    async def test_detached_standalone_shutdown_retains_and_surfaces_failure(
        self, tmp_path
    ):
        """A late descendant failure keeps its manager retryable and observable."""

        parent = _make_mock_agent("did:test:standalone-failed-shutdown-parent")
        parent._agent_manager = None
        parent.agent_manager = None
        parent.storage_path = str(
            tmp_path
            / "agent_data"
            / "StandaloneFailedShutdownParent"
            / "kestrel_prime.db"
        )
        feature = SpawnFeature(parent)
        await feature.initialize()
        manager = feature._get_agent_manager()
        feature._standalone_restore_pending = False
        child = _make_mock_agent("did:test:standalone-failed-shutdown-child")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        allow_finish = asyncio.Event()

        async def suppress_cancellation(_task):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await allow_finish.wait()
            return "late result"

        child.process_input = suppress_cancellation
        manager._agents["Helper"] = child
        manager._agent_names[child.agent_id] = "Helper"
        manager._parent_children[parent.agent_id] = ["Helper"]
        _use_runtime_projection_as_authority_test_double(manager)
        manager.shutdown_spawn_authority_tree = AsyncMock(
            side_effect=RuntimeError("descendant cleanup failed")
        )

        await feature.delegate_task(child_name="Helper", task="keep working")
        delegated = feature._child_tasks["Helper"]
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.wait_for(feature.shutdown(), timeout=0.1)
        await asyncio.wait_for(cancellation_seen.wait(), timeout=0.1)
        allow_finish.set()
        await asyncio.wait_for(asyncio.shield(delegated), timeout=1)
        shutdown_owner = feature._standalone_shutdown_task
        assert shutdown_owner is not None
        while not shutdown_owner.done():
            await asyncio.sleep(0)

        assert feature._agent_manager is manager
        assert parent._agent_manager is manager
        with pytest.raises(RuntimeError, match="descendant cleanup failed"):
            await feature.shutdown()

        manager.shutdown_spawn_authority_tree.side_effect = None
        await feature.shutdown()
        assert manager.shutdown_spawn_authority_tree.await_count == 2
        assert feature._agent_manager is None
        assert parent._agent_manager is None


class TestAgentManagerSpawn:
    """Test AgentManager spawn extensions."""

    def test_parent_children_tracking_initialized(self):
        manager = AgentManager()
        assert manager._parent_children == {}
        assert manager._child_mandates == {}

    def test_get_children_empty(self):
        manager = AgentManager()
        assert manager.get_children("did:nonexistent") == []

    @pytest.mark.asyncio
    async def test_spawn_agent_creates_and_tracks(self, tmp_path):
        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")

        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)

        # No budget here — this test covers spawn tracking, not budget
        # enforcement (which requires a funded parent wallet; see
        # test_spawn_budget_enforcement). #2113.
        mandate = SpawnMandate(
            parent_did="did:parent",
            purpose="test spawning",
            ttl_seconds=600,
        )

        async def create_and_publish(name, **kwargs):
            # Public spawn commits its mandate only for the exact child already
            # published by create/load; this fake keeps the test on that
            # production contract.
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            result = await manager.spawn_agent("helper", parent, mandate)

        assert result is child
        assert "helper" in manager.get_children("did:parent")
        persisted = manager.get_mandate("helper")
        assert persisted is not mandate
        assert persisted.child_did == child.agent_id
        assert persisted.parent_signature is not None
        assert mandate.child_did is None
        assert mandate.parent_signature is None

    @pytest.mark.asyncio
    async def test_persistent_spawn_joins_existing_host_startup_roster(self, tmp_path):
        """A config-driven host must select its signed child after restart."""

        config_path = tmp_path / "multi_agent.toml"
        MultiAgentConfig(
            agents={
                "Parent": LocalAgentConfig(
                    data_dir="agent_data/Parent",
                    port=8801,
                )
            }
        ).save(config_path)
        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        child_config = LocalAgentConfig(
            data_dir="agent_data/PersistentChild",
            port=8802,
        )
        manager = AgentManager(
            base_data_dir=tmp_path,
            startup_config_path=config_path,
        )
        _register_spawn_parent(manager, parent)
        mandate = SpawnMandate(
            parent_did=parent.agent_id,
            purpose="survive host restart",
            ttl_seconds=0,
        )

        async def create_and_publish(name, **kwargs):
            manager._created_configs[name] = child_config
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            assert (
                await manager.spawn_agent("PersistentChild", parent, mandate)
                is child
            )

        restarted = MultiAgentConfig.load(
            config_path,
            auto_discover_fallback=True,
        )
        assert restarted.agents["PersistentChild"] == child_config

    @pytest.mark.asyncio
    async def test_spawn_revalidates_exact_parent_after_inception_yields(
        self,
        tmp_path,
    ):
        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        mandate = SpawnMandate(parent_did=parent.agent_id, purpose="test")
        budget_started = asyncio.Event()
        continue_commit = asyncio.Event()

        async def create_and_publish(name, **kwargs):
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        async def yield_after_inception(*_args, **_kwargs):
            budget_started.set()
            await continue_commit.wait()

        manager._apply_delegated_budget = yield_after_inception
        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            spawn = asyncio.create_task(
                manager.spawn_agent("helper", parent, mandate)
            )
            await asyncio.wait_for(budget_started.wait(), timeout=1.0)
            manager._agents.pop("Parent")
            manager._agent_names.pop(parent.agent_id)
            continue_commit.set()
            with pytest.raises(RuntimeError, match="parent authority changed"):
                await spawn

        assert manager.get_mandate("helper") is None

    @pytest.mark.asyncio
    async def test_spawned_parent_receipt_is_reverified_before_child_commit(
        self,
        tmp_path,
    ):
        parent = _make_mock_agent("did:spawned-parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        parent_mandate = SpawnMandate(
            parent_did="did:grandparent",
            child_did=parent.agent_id,
            max_child_depth=2,
            parent_signature="durable-parent-receipt",
            authority_committed=True,
        )
        manager._child_mandates["Parent"] = parent_mandate
        mandate = SpawnMandate(
            parent_did=parent.agent_id,
            purpose="test",
            max_child_depth=1,
        )

        async def create_and_publish(name, **kwargs):
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        manager._verified_spawn_relations_under_lease = AsyncMock(
            return_value={}
        )
        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            with pytest.raises(RuntimeError, match="revoked or expired"):
                await manager.spawn_agent("helper", parent, mandate)

        manager._verified_spawn_relations_under_lease.assert_awaited_once_with()
        assert manager.get_mandate("helper") is None

    @pytest.mark.asyncio
    async def test_spawn_agent_duplicate_raises(self):
        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()

        manager = AgentManager()
        _register_spawn_parent(manager, parent)
        manager._agents["helper"] = _make_mock_agent("did:existing")

        mandate = SpawnMandate(parent_did="did:parent", purpose="test")

        with pytest.raises(ValueError, match="already exists"):
            await manager.spawn_agent("helper", parent, mandate)

    @pytest.mark.asyncio
    async def test_failed_spawn_surfaces_live_uncommitted_child_rollback_failure(
        self,
        tmp_path,
    ):
        """A refused rollback cannot masquerade as a completed failed spawn."""

        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        child.shutdown.side_effect = [RuntimeError("shutdown refused"), None]
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        mandate = SpawnMandate(parent_did="did:parent", purpose="test")

        async def create_and_publish(name, **kwargs):
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        # Fail after create_agent has crossed its prepublication receipt and
        # routing commit. Budget setup now belongs before publication, so using
        # it as this test's failure seam would describe a child that was never
        # routable and would no longer exercise the rollback claim below.
        manager._ensure_spawn_operation_admitted = AsyncMock(
            side_effect=RuntimeError("governance commit fenced")
        )
        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            with pytest.raises(ExceptionGroup) as exc_info:
                await manager.spawn_agent("helper", parent, mandate)

        assert any(
            "did not remove its live routable child" in str(error)
            for error in exc_info.value.exceptions
        )
        # The first failed rollback is surfaced instead of returning a child
        # whose parent edge/mandate never committed. Its retained owner retries
        # the exact runtime, and the quarantine drain joins that cleanup before
        # the admission/cap slot retire.
        await asyncio.wait_for(manager.drain_quarantined_shutdowns(), timeout=1.0)
        assert manager.get_agent("helper") is None
        assert manager.get_children("did:parent") == []
        assert manager.get_mandate("helper") is None
        assert manager._pending_spawns == 0
        assert manager._agent_operations == {}

    @pytest.mark.asyncio
    async def test_cancelled_spawn_surfaces_live_uncommitted_child_rollback_failure(
        self,
        tmp_path,
    ):
        """Cancellation cannot hide a rollback that left a child routable."""

        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        child.shutdown.side_effect = [RuntimeError("shutdown refused"), None]
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        mandate = SpawnMandate(parent_did="did:parent", purpose="test")

        async def create_and_publish(name, **kwargs):
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        commit_started = asyncio.Event()

        async def wait_for_cancellation(*_args, **_kwargs):
            commit_started.set()
            await asyncio.Event().wait()

        # Cancellation likewise lands after publication; otherwise this test
        # would assert a routable-child outcome for a private candidate.
        manager._ensure_spawn_operation_admitted = wait_for_cancellation
        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            spawn = asyncio.create_task(manager.spawn_agent("helper", parent, mandate))
            await asyncio.wait_for(commit_started.wait(), timeout=1.0)
            spawn.cancel()
            with pytest.raises(BaseExceptionGroup) as exc_info:
                await spawn

        assert any(
            "did not remove its live routable child" in str(error)
            for error in _exception_leaves(exc_info.value)
        )
        assert any(
            isinstance(error, asyncio.CancelledError)
            for error in _exception_leaves(exc_info.value)
        )
        await asyncio.wait_for(manager.drain_quarantined_shutdowns(), timeout=1.0)
        assert manager.get_agent("helper") is None
        assert manager._pending_spawns == 0
        assert manager._agent_operations == {}

    @pytest.mark.asyncio
    async def test_cancelled_spawn_preserves_rollback_refund_failure_group(
        self,
        tmp_path,
    ):
        """Final slot retirement cannot replace rollback evidence with cancellation."""

        parent = _make_mock_agent("did:parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        child = _make_mock_agent("did:child")
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        mandate = SpawnMandate(parent_did="did:parent", purpose="test")
        budget_entry = (object(), object())
        budget_started = asyncio.Event()
        refund_retry_started = asyncio.Event()
        allow_refund_retry = asyncio.Event()
        refund_attempts = 0

        async def create_and_publish(name, **kwargs):
            await _persist_and_publish_spawn_test_child(
                manager,
                name,
                child,
                spawn_kwargs=kwargs,
            )
            return child

        async def allocate_then_wait(name, *_args, **_kwargs):
            manager._child_budgets[name] = budget_entry
            budget_started.set()
            await asyncio.Event().wait()

        async def fail_refund(name: str) -> bool:
            nonlocal refund_attempts
            assert name == "helper"
            assert manager._child_budgets[name] is budget_entry
            refund_attempts += 1
            if refund_attempts == 1:
                raise RuntimeError("rollback refund failed")
            refund_retry_started.set()
            await allow_refund_retry.wait()
            manager._child_budgets.pop(name)
            return False

        manager._apply_delegated_budget = allocate_then_wait
        manager._release_child_budget_cancellation_safe = fail_refund
        with patch.object(manager, "create_agent", side_effect=create_and_publish):
            spawn = asyncio.create_task(manager.spawn_agent("helper", parent, mandate))
            await asyncio.wait_for(budget_started.wait(), timeout=1.0)
            spawn.cancel()
            with pytest.raises(BaseExceptionGroup) as exc_info:
                await asyncio.wait_for(spawn, timeout=1.0)

        assert any(
            isinstance(error, asyncio.CancelledError)
            for error in _exception_leaves(exc_info.value)
        )
        assert any(
            "rollback refund failed" in str(error)
            for error in _exception_leaves(exc_info.value)
        )
        # The receipt-first path fails while the candidate is still private.
        # Refund failure is therefore the runtime cleanup fact; its retained
        # owner holds admission until the exact budget cleanup can succeed.
        await asyncio.wait_for(refund_retry_started.wait(), timeout=1.0)
        assert manager.get_agent("helper") is None
        assert manager._child_budgets["helper"] is budget_entry
        assert manager._pending_spawns == 1
        allow_refund_retry.set()
        with pytest.raises(BaseExceptionGroup) as drain_info:
            await asyncio.wait_for(
                manager.drain_quarantined_shutdowns(), timeout=1.0
            )
        assert any(
            "retained an unacknowledged cleanup failure" in str(error)
            for error in _exception_leaves(drain_info.value)
        )
        budget_failures = manager.unsafe_removal_budget_release_failures()
        assert any(
            "rollback refund failed" in str(record["failure"])
            for record in budget_failures.values()
        )
        for release_id in budget_failures:
            assert manager.acknowledge_unsafe_removal_budget_release_failure(
                release_id
            )
        shutdown_failures = {
            reaper_id: record
            for reaper_id, record in manager.quarantined_shutdowns().items()
            if record["failure"] is not None
        }
        for reaper_id in shutdown_failures:
            assert manager.acknowledge_unsafe_quarantined_shutdown_failure(
                reaper_id
            )
        await asyncio.wait_for(manager.drain_quarantined_shutdowns(), timeout=1.0)
        assert "helper" not in manager._child_budgets
        assert manager._pending_spawns == 0
        assert manager._agent_operations == {}

    @pytest.mark.asyncio
    async def test_terminate_child(self):
        child = _make_mock_agent("did:child")

        manager = AgentManager()
        manager._agents["helper"] = child
        manager._agent_names["did:child"] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent", purpose="test"
        )
        _use_runtime_projection_as_authority_test_double(manager)

        removed = await manager.terminate_child("did:parent", "helper")

        assert removed is True
        assert manager.get_agent("helper") is None
        assert "helper" not in manager.get_children("did:parent")
        assert manager.get_mandate("helper") is None
        child.shutdown.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_terminate_child_default_retains_hosted_runtime_for_restart(
        self,
        tmp_path,
    ):
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child:retained")
        scope = resolve_isolated_runtime_namespace(
            manager._isolated_runtime_root,
            derive_isolated_runtime_namespace(child.agent_id),
        )
        prepare_isolated_runtime_namespace(
            scope,
            child.agent_id,
            relative_directories=(("feature_venvs", "feature-safe"),),
        )
        credential = scope.path / "feature_venvs" / "feature-safe" / "credential"
        credential.write_text("retain-on-stop")
        child.isolated_runtime_scope = scope
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        _use_runtime_projection_as_authority_test_double(manager)

        assert await manager.terminate_child("did:parent", "helper") is True

        assert credential.read_text() == "retain-on-stop"
        assert scope.path.is_dir()

    @pytest.mark.asyncio
    async def test_terminate_child_explicit_offboard_deletes_hosted_runtime(
        self,
        tmp_path,
    ):
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child:offboard")
        scope = resolve_isolated_runtime_namespace(
            manager._isolated_runtime_root,
            derive_isolated_runtime_namespace(child.agent_id),
        )
        prepare_isolated_runtime_namespace(
            scope,
            child.agent_id,
            relative_directories=(("feature_venvs", "feature-safe"),),
        )
        (scope.path / "feature_venvs" / "feature-safe" / "credential").write_text(
            "delete-on-offboard"
        )
        child.isolated_runtime_scope = scope
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        _use_runtime_projection_as_authority_test_double(manager)

        assert await manager.terminate_child(
            "did:parent",
            "helper",
            offboard_runtime=True,
        ) is True

        assert not scope.path.exists()

    @pytest.mark.asyncio
    async def test_persistent_child_offboard_removes_startup_registration_first(
        self,
        tmp_path,
    ):
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child:persistent-offboard")
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent",
            child_did=child.agent_id,
            ttl_seconds=0,
        )
        _use_runtime_projection_as_authority_test_double(manager)
        registration_removed = False
        rollback = AsyncMock()

        async def remove_registration(name: str, expected_did: str):
            nonlocal registration_removed
            assert name == "helper"
            assert expected_did == child.agent_id
            registration_removed = True
            return rollback

        async def remove_agent(name: str, **kwargs) -> bool:
            assert name == "helper"
            assert registration_removed is True
            kwargs["offboarding_admission"].started = True
            manager._agents.pop(name, None)
            manager._agent_names.pop(child.agent_id, None)
            return True

        manager.set_created_agent_registration_removal_hook(remove_registration)
        manager.remove_agent = AsyncMock(side_effect=remove_agent)

        assert await manager.terminate_child(
            "did:parent",
            "helper",
            offboard_runtime=True,
        ) is True
        rollback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_feature_can_offboard_stopped_persistent_child(self, tmp_path):
        """The tool keeps exact cleanup custody after the live route is gone."""

        parent = _make_mock_agent("did:test:feature-cold-parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        parent.identity = None
        child = _make_mock_agent("did:test:feature-cold-child")
        mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent.agent_id,
                child_did=child.agent_id,
                ttl_seconds=0,
                authority_committed=True,
            ),
            parent._private_key,
        )
        child._persisted_spawn_mandate = mandate
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children[parent.agent_id] = ["helper"]
        manager._child_mandates["helper"] = mandate
        canonical_name = manager._canonical_agent_name("helper")
        child_config = LocalAgentConfig(
            data_dir=Path("agent_data") / "helper",
            port=8801,
            autostart=True,
        )
        manager._created_configs["helper"] = child_config
        manager._persistent_spawn_registrations[canonical_name] = (
            "helper",
            child.agent_id,
        )
        manager._persistent_spawn_parent_dids[canonical_name] = (
            child.agent_id,
            parent.agent_id,
        )
        manager._persistent_spawn_mandates[canonical_name] = mandate
        manager._persistent_spawn_configs[canonical_name] = (
            child.agent_id,
            child_config,
        )
        assert await manager.remove_agent("helper") is True
        manager.set_created_agent_registration_removal_hook(
            AsyncMock(return_value=AsyncMock())
        )
        manager._start_agent_runtime_offboarding_identity = MagicMock(
            return_value=SimpleNamespace()
        )
        manager._finish_agent_runtime_offboarding = AsyncMock(
            return_value=(False, None)
        )
        # The host lifecycle remains installed after the non-destructive stop,
        # but its per-child tracker has finalized. Cleanup custody now belongs
        # to the manager's durable persistent-registration witness.
        manager._lifecycle = SpawnedAgentLifecycle(manager)
        manager._lifecycle._tracked.clear()
        feature = _make_spawn_feature(parent, manager)

        result = await feature.terminate_child(
            child_name="helper",
            offboard_runtime=True,
        )

        assert result.status is ToolResultStatus.OK
        assert canonical_name not in manager._persistent_spawn_registrations

    @pytest.mark.asyncio
    async def test_feature_lists_and_offboards_registry_only_committed_child(
        self,
        tmp_path,
    ):
        """The public parent tool reaches verified pre-projection cleanup custody."""

        parent = _make_mock_agent("did:test:feature-registry-parent")
        parent._private_key, _ = generate_secp256k1_keypair()
        parent.identity = None
        child_did = "did:test:feature-registry-child"
        child_name = "RegistryOnlyChild"
        mandate = sign_mandate(
            SpawnMandate(
                parent_did=parent.agent_id,
                child_did=child_did,
                ttl_seconds=0,
                authority_committed=True,
            ),
            parent._private_key,
        )
        config = LocalAgentConfig(
            data_dir=Path("agent_data") / child_name,
            port=8801,
            autostart=False,
        )
        manager = AgentManager(base_data_dir=tmp_path)
        _register_spawn_parent(manager, parent)
        manager._spawn_authority_registry.record_active(
            child_name=child_name,
            child_did=child_did,
            mandate=mandate,
            config=config,
        )
        manager._start_agent_runtime_offboarding_identity = MagicMock(
            return_value=SimpleNamespace()
        )
        manager._finish_agent_runtime_offboarding = AsyncMock(
            return_value=(False, None)
        )
        feature = _make_spawn_feature(parent, manager)

        listed = await feature.list_children()
        retained = await feature.terminate_child(child_name=child_name)
        active_witness = manager._spawn_authority_registry.get(child_did)
        result = await feature.terminate_child(
            child_name=child_name,
            offboard_runtime=True,
        )

        assert listed.data["children"] == [
            {
                "name": child_name,
                "status": "stopped",
                "has_result": False,
                "has_pending_task": False,
            }
        ]
        assert retained.status is ToolResultStatus.ERROR
        assert active_witness is not None and active_witness.active
        assert result.status is ToolResultStatus.OK
        witness = manager._spawn_authority_registry.get(child_did)
        assert witness is not None and witness.retired

    @pytest.mark.asyncio
    async def test_failed_persistence_rollback_discards_exact_unregistered_child(
        self,
        tmp_path,
    ):
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child:never-registered")
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent",
            child_did=child.agent_id,
            ttl_seconds=0,
        )
        _use_runtime_projection_as_authority_test_double(manager)
        registration_removal = AsyncMock(
            side_effect=AssertionError("no registration exists to remove")
        )
        manager.set_created_agent_registration_removal_hook(
            registration_removal
        )

        async def remove_agent(name: str, **kwargs) -> bool:
            assert name == "helper"
            assert kwargs["offboard_runtime"] is True
            assert kwargs["_lifecycle_cleanup_expected_agent_id"] == child.agent_id
            manager._agents.pop(name, None)
            manager._agent_names.pop(child.agent_id, None)
            return True

        manager.remove_agent = AsyncMock(side_effect=remove_agent)

        assert await manager.rollback_unregistered_persistent_spawn(
            "did:parent",
            "helper",
            expected_child_did=child.agent_id,
        ) is True
        registration_removal.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_persistence_rollback_refuses_same_name_replacement(self):
        manager = AgentManager()
        replacement = _make_mock_agent("did:child:replacement")
        manager._agents["helper"] = replacement
        manager._agent_names[replacement.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent",
            child_did=replacement.agent_id,
            ttl_seconds=0,
        )
        _use_runtime_projection_as_authority_test_double(manager)
        manager.remove_agent = AsyncMock(return_value=True)

        with pytest.raises(ValueError, match="exact child identity"):
            await manager.rollback_unregistered_persistent_spawn(
                "did:parent",
                "helper",
                expected_child_did="did:child:stale",
            )

        manager.remove_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_persistent_child_offboard_restores_registration_if_not_admitted(
        self,
    ):
        manager = AgentManager()
        child = _make_mock_agent("did:child:persistent-compensation")
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent",
            child_did=child.agent_id,
            ttl_seconds=0,
        )
        _use_runtime_projection_as_authority_test_double(manager)
        rollback = AsyncMock()
        manager.set_created_agent_registration_removal_hook(
            AsyncMock(return_value=rollback)
        )
        manager.remove_agent = AsyncMock(return_value=False)

        assert await manager.terminate_child(
            "did:parent",
            "helper",
            offboard_runtime=True,
        ) is False
        rollback.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_registry_only_persistent_child_offboards_without_toml_inverse(
        self,
        tmp_path,
    ):
        manager = AgentManager(base_data_dir=tmp_path)
        child = _make_mock_agent("did:child:registry-only-persistent")
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        mandate = SpawnMandate(
            parent_did="did:parent",
            child_did=child.agent_id,
            ttl_seconds=0,
            parent_signature="signed",
            authority_committed=True,
        )
        manager._child_mandates["helper"] = mandate
        config = LocalAgentConfig(data_dir="agent_data/helper", port=8801)
        manager._created_configs["helper"] = config
        manager._spawn_authority_registry.record_active(
            child_name="helper",
            child_did=child.agent_id,
            mandate=mandate,
            config=config,
        )
        _use_runtime_projection_as_authority_test_double(manager)

        async def remove_agent(name: str, **_kwargs) -> bool:
            manager._agents.pop(name, None)
            manager._agent_names.pop(child.agent_id, None)
            return True

        manager.remove_agent = AsyncMock(side_effect=remove_agent)

        assert await manager.terminate_child(
            "did:parent",
            "helper",
            offboard_runtime=True,
        ) is True
        witness = manager._spawn_authority_registry.get(child.agent_id)
        assert witness is not None and witness.retired

    @pytest.mark.asyncio
    async def test_persistent_child_offboard_restores_toml_when_retirement_setup_fails(
        self,
    ):
        manager = AgentManager()
        child = _make_mock_agent("did:child:persistent-setup-failure")
        manager._agents["helper"] = child
        manager._agent_names[child.agent_id] = "helper"
        manager._parent_children["did:parent"] = ["helper"]
        manager._child_mandates["helper"] = SpawnMandate(
            parent_did="did:parent",
            child_did=child.agent_id,
            ttl_seconds=0,
        )
        _use_runtime_projection_as_authority_test_double(manager)
        rollback = AsyncMock()
        manager.set_created_agent_registration_removal_hook(
            AsyncMock(return_value=rollback)
        )
        manager._withdraw_committed_spawn_startup_registration = MagicMock(
            side_effect=OSError("authority registry unavailable")
        )
        manager.remove_agent = AsyncMock(return_value=True)

        with pytest.raises(OSError, match="authority registry unavailable"):
            await manager.terminate_child(
                "did:parent",
                "helper",
                offboard_runtime=True,
            )

        rollback.assert_awaited_once_with()
        manager.remove_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_terminate_child_not_found(self):
        manager = AgentManager()
        removed = await manager.terminate_child("did:parent", "ghost")
        assert removed is False

    @pytest.mark.asyncio
    async def test_terminate_children_cascading(self):
        """Terminating children should cascade to grandchildren."""
        child = _make_mock_agent("did:child")
        grandchild = _make_mock_agent("did:grandchild")

        manager = AgentManager()
        manager._agents["child1"] = child
        manager._agents["grandchild1"] = grandchild
        manager._agent_names["did:child"] = "child1"
        manager._agent_names["did:grandchild"] = "grandchild1"

        # parent -> child1 -> grandchild1
        manager._parent_children["did:parent"] = ["child1"]
        manager._parent_children["did:child"] = ["grandchild1"]
        manager._child_mandates["child1"] = SpawnMandate(
            parent_did="did:parent", purpose="child"
        )
        manager._child_mandates["grandchild1"] = SpawnMandate(
            parent_did="did:child", purpose="grandchild"
        )
        _use_runtime_projection_as_authority_test_double(manager)

        count = await manager.terminate_children("did:parent")

        assert count == 1  # 1 direct child terminated
        assert manager.get_agent("child1") is None
        assert manager.get_agent("grandchild1") is None
        assert manager.get_children("did:parent") == []
        assert manager.get_children("did:child") == []
        child.shutdown.assert_awaited_once()
        grandchild.shutdown.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_shutdown_all_clears_tracking(self):
        manager = AgentManager()
        manager._parent_children["did:p"] = ["c1"]
        manager._child_mandates["c1"] = SpawnMandate(parent_did="did:p", purpose="test")

        agent = _make_mock_agent("did:c1")
        manager._agents["c1"] = agent
        manager._agent_names["did:c1"] = "c1"

        await manager.shutdown_all()

        assert manager._parent_children == {}
        assert manager._child_mandates == {}
        assert len(manager._agents) == 0


class TestSpawnLifecycle:
    """End-to-end lifecycle: spawn → delegate → get result → terminate."""

    @pytest.mark.asyncio
    async def test_full_lifecycle(self):
        parent = _make_mock_agent("did:parent")
        child = _make_mock_agent("did:child")
        child.process_input = AsyncMock(return_value="result: 42")

        manager = MagicMock()
        manager.spawn_agent = AsyncMock(return_value=child)
        manager.get_agent = MagicMock(return_value=child)
        manager.get_authoritative_children = AsyncMock(return_value=["worker"])
        manager.get_authoritative_spawn_relations = AsyncMock(
            return_value={child.agent_id: (parent.agent_id, "worker")}
        )
        manager.terminate_child = AsyncMock(return_value=True)

        feature = _make_spawn_feature(parent_agent=parent, manager=manager)

        # 1. Spawn
        spawn_envelope = await feature.spawn_agent(name="worker", purpose="compute")
        assert spawn_envelope.status is ToolResultStatus.OK

        # 2. Delegate
        delegate_envelope = await feature.delegate_task(
            child_name="worker", task="compute 6*7"
        )
        assert delegate_envelope.status is ToolResultStatus.OK

        # 3. Wait for result
        await asyncio.sleep(0.2)

        # 4. Get result
        get_envelope = await feature.get_child_result(child_name="worker")
        assert get_envelope.status is ToolResultStatus.OK
        assert get_envelope.data["ready"] is True
        assert get_envelope.data["result"] == "result: 42"

        # 5. Terminate
        term_envelope = await feature.terminate_child(child_name="worker")
        assert term_envelope.status is ToolResultStatus.OK
