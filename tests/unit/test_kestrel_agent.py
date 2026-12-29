"""
Unit tests for KestrelAgent core methods.

Tests actual behavior, error handling, and side effects.
NO mock-returns-mock tests - each test verifies real logic.
"""

import pytest
import asyncio
import contextlib
import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from decimal import Decimal

from kestrel_sovereign.features.peers.directory import PeerRequester
import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign.kestrel_agent import (
    DurableShutdownContinuationError,
    KestrelAgent,
    _load_prompt_file,
    await_agent_shutdown_completion,
)
from kestrel_sovereign.prompt_templates import user_prompt_template
from kestrel_sovereign.storage import AsyncStorage, PrivacyEnforcingStorage
from kestrel_sovereign.storage.async_graph_store import NodeSwapResult
from kestrel_sovereign.agent.streaming import (
    StreamingMixin,
    resolve_turn_invocation_context,
)
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.service import LLMService
from kestrel_sovereign.features import MandatoryFeatureReadinessError
from kestrel_sovereign.features.base import Feature
from kestrel_sovereign.features.isolated_runtime import (
    IsolatedRuntimeNamespaceError,
    ProxyFeature,
)
from kestrel_sovereign.feature_registry import InstalledFeatureRuntime
from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.features.privacy.feature import PrivacyTransitionDecision
from kestrel_sovereign.signals import DurableSignalStore
from tests.utils.aiosqlite_workers import (
    CloseStage,
    aiosqlite_worker,
    block_aiosqlite_native_close,
    delay_aiosqlite_worker_exit,
    observe_bounded_close_stages,
    wait_for_lifecycle_checkpoint,
    wait_until_aiosqlite_worker_exit_is_delayed,
)
from tests.utils.virtual_clock import (
    await_within_hang_guard,
    observe_asyncio_waits,
    pinned_loop_clock,
    wait_for_thread_event,
)


# How long a test waits for work it set in motion before calling it hung. This
# bounds a deadlock, not the work: a passing run returns as soon as the awaited
# event fires. A loaded xdist worker can stretch a 0.5s shutdown past a tight
# wall-clock bound (#3458), so it must stay generous yet well inside CI's 60s
# per-test timeout.
_HANG_GUARD_SECONDS = 30


def _no_confirm_evaluate():
    # evaluate_transition mock for non-destructive transitions (never
    # PUBLIC→EPHEMERAL): the agent applies rather than staging pending.
    return MagicMock(side_effect=lambda m: PrivacyTransitionDecision(target=m, requires_confirmation=False))


def _durable_backend_double() -> MagicMock:
    """Provide the transactional backend contract used during signal boot."""
    backend = MagicMock()
    backend.backend_type = "sqlite"
    backend.connect = AsyncMock()
    backend.close = AsyncMock()
    backend.execute_script = AsyncMock()
    backend.execute = AsyncMock(return_value=1)

    async def fetch_one(query, params=()):
        if "FROM sqlite_master" in query and "COLLATE NOCASE" in query:
            return (
                "index",
                DurableSignalStore.SOURCE_SEQUENCE_SCOPE_INDEX,
                DurableSignalStore.EVENTS,
            )
        return None

    backend.fetch_one = AsyncMock(side_effect=fetch_one)

    async def fetch_all(query, params=()):
        if query.strip() == "PRAGMA table_info(durable_signal_events)":
            # Signal boot's normal path now trusts the same catalog evidence
            # as a real freshly-created SQLite ledger. Keep this production-
            # wiring double honest instead of making it resemble a partially
            # migrated database whose history would need scanning.
            return [
                (0, "caller_identity", "TEXT", 0, None, 0),
                (1, "source_sequence", "BIGINT", 1, None, 0),
            ]
        if "FROM sqlite_master" in query and "type = 'trigger'" in query:
            return [
                (name, "durable_signal_events", ddl)
                for name, ddl in DurableSignalStore.SOURCE_SEQUENCE_GUARDS
            ] + [
                (name, "durable_signal_source_sequences", ddl)
                for name, ddl in DurableSignalStore.SOURCE_SEQUENCE_COUNTER_FENCES
            ]
        if query.startswith("PRAGMA index_list"):
            return [
                (
                    0,
                    DurableSignalStore.SOURCE_SEQUENCE_SCOPE_INDEX,
                    1,
                    "c",
                    0,
                )
            ]
        if query.startswith("PRAGMA index_xinfo"):
            return [
                (0, 0, "agent_id", 0, "BINARY", 1),
                (1, 1, "source", 0, "BINARY", 1),
                (2, 2, "source_sequence", 0, "BINARY", 1),
                (3, -1, None, 0, "BINARY", 0),
            ]
        return []

    backend.fetch_all = AsyncMock(side_effect=fetch_all)
    backend.fetch_val = AsyncMock(return_value=None)

    @contextlib.asynccontextmanager
    async def transaction(*, immediate: bool = False):
        yield

    backend.transaction = transaction
    return backend


def _mandatory_feature_double(
    feature_name: str,
    *,
    fail_stage: str | None = None,
) -> Feature:
    """Build a real Feature subtype whose class name is a mandatory name."""

    async def initialize(self):
        if fail_stage == "initialization":
            raise RuntimeError("secret-init-detail")

    async def on_enable(self):
        if fail_stage == "enablement":
            raise RuntimeError("secret-enable-detail")

    def get_hooks(self):
        if fail_stage == "hook registration":
            raise RuntimeError("secret-hook-detail")
        return []

    def get_tools(self):
        if fail_stage == "tool registration":
            raise RuntimeError("secret-tool-detail")
        return []

    async def post_all_features_loaded(self, agent):
        if fail_stage == "post-load wiring":
            raise RuntimeError("secret-post-load-detail")

    feature_class = type(
        feature_name,
        (Feature,),
        {
            "initialize": initialize,
            "on_enable": on_enable,
            "get_hooks": get_hooks,
            "get_tools": get_tools,
            "post_all_features_loaded": post_all_features_loaded,
            "tool_description": property(lambda self: "mandatory test double"),
        },
    )
    return feature_class(MagicMock())


def _native_boot_task_manager_double(backend):
    """Keep boot collaborators faithful to native sync/async service contracts."""
    manager = AsyncMock()
    manager.register_provider = MagicMock()
    manager.unregister_provider = MagicMock()
    manager.observability_store.backend = backend
    manager.observability_store.set_privacy_config_provider = MagicMock()
    manager.observability_store.purge_observability_since = AsyncMock(return_value={})
    return manager


async def _initialize_with_features(
    agent: KestrelAgent,
    features: list[Feature],
) -> None:
    """Drive the real initialize boundary with controlled feature doubles."""
    with patch("kestrel_sovereign.kestrel_agent.AsyncStorage") as MockStorage:
        with patch(
            "kestrel_sovereign.kestrel_agent.discover_features",
            return_value=features,
        ):
            with patch(
                "kestrel_sovereign.kestrel_agent.MemorySystem"
            ) as MockMemorySystem:
                with patch(
                    "kestrel_sovereign.kestrel_agent.TaskManager"
                ) as MockTaskManager:
                    mock_storage = AsyncMock()
                    mock_storage.initialize = AsyncMock()
                    mock_storage.get_node = AsyncMock(return_value=None)
                    mock_storage.add_node = AsyncMock()
                    mock_storage.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                    mock_storage.db = MagicMock()
                    mock_storage._backend = _durable_backend_double()
                    # Hosted feature config is deliberately accessible only
                    # through a store bound to the current agent identity.
                    # Keep this full-initialize test double faithful to the
                    # production AsyncStorage construction contract.
                    mock_storage.agent_id = agent.did
                    MockStorage.return_value = mock_storage

                    mock_memory_system = AsyncMock()
                    mock_memory_system.initialize = AsyncMock()
                    mock_memory_system.retriever = MagicMock()
                    mock_memory_system.consolidator = MagicMock()
                    MockMemorySystem.return_value = mock_memory_system

                    mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                    MockTaskManager.from_backend.return_value = mock_task_manager

                    await agent.initialize()


async def _shutdown_feature_init_test_agent(agent: KestrelAgent) -> None:
    """Close resources constructed before the mocked TaskManager owns them."""
    await agent.shutdown()
    observability_store = getattr(agent, "observability_store", None)
    backend = getattr(observability_store, "backend", None)
    if backend is not None:
        await backend.close()


# =============================================================================
# Tests for _load_prompt_file() - pure file I/O logic
# =============================================================================

class TestLoadPromptFile:
    """Tests for _load_prompt_file function."""

    def test_load_existing_file_returns_content(self, tmp_path):
        """File exists → returns exact content."""
        prompt_file = tmp_path / "test_prompt.txt"
        expected_content = "Test prompt content\nwith multiple lines"
        prompt_file.write_text(expected_content, encoding="utf-8")

        result = _load_prompt_file(prompt_file, fallback="should not use this")

        assert result == expected_content

    def test_load_missing_file_returns_fallback(self, tmp_path):
        """File doesn't exist → returns fallback."""
        prompt_file = tmp_path / "nonexistent.txt"
        fallback = "fallback content"

        result = _load_prompt_file(prompt_file, fallback=fallback)

        assert result == fallback

    def test_load_file_with_unicode(self, tmp_path):
        """File with unicode → handles correctly."""
        prompt_file = tmp_path / "unicode.txt"
        unicode_content = "Hello 世界 🌍"
        prompt_file.write_text(unicode_content, encoding="utf-8")

        result = _load_prompt_file(prompt_file, fallback="fallback")

        assert result == unicode_content

    def test_load_unreadable_file_returns_fallback(self, tmp_path):
        """File exists but unreadable → returns fallback."""
        if os.name == 'nt':
            pytest.skip("Permission test not reliable on Windows")

        prompt_file = tmp_path / "unreadable.txt"
        prompt_file.write_text("content")
        os.chmod(prompt_file, 0o000)

        try:
            result = _load_prompt_file(prompt_file, fallback="fallback")
            assert result == "fallback"
        finally:
            os.chmod(prompt_file, 0o644)

    def test_load_empty_file_returns_empty_string(self, tmp_path):
        """Empty file → returns empty string (not fallback)."""
        prompt_file = tmp_path / "empty.txt"
        prompt_file.write_text("")

        result = _load_prompt_file(prompt_file, fallback="fallback")

        # Empty string stripped becomes empty, should use fallback? Let's verify actual behavior
        # Reading the code: filepath.read_text().strip() - empty file becomes ""
        assert result == ""


# =============================================================================
# Tests for KestrelAgent.__init__() - initialization state
# =============================================================================

class TestKestrelAgentInit:
    """Tests for KestrelAgent initialization (sync part)."""

    def test_init_sets_basic_attributes(self, tmp_path):
        """Init sets DID, storage_path, and privacy mode."""
        did = "did:pkh:eip155:1:0xTest123"
        db_path = str(tmp_path / "test.db")

        agent = KestrelAgent(
            did=did,
            storage_path=db_path,
            privacy_mode=PrivacyMode.ISOLATED
        )

        assert agent.did == did
        assert agent.storage_path == db_path
        assert agent._privacy_mode == PrivacyMode.ISOLATED
        assert agent.agent_id == did

    def test_init_exposes_hosted_telegram_route_resolver_before_feature_boot(self, tmp_path):
        """A host can inject the resolver before isolated feature discovery."""

        resolver = lambda _proxy: None
        agent = KestrelAgent(
            did="did:pkh:eip155:1:0xTelegramRoute",
            storage_path=str(tmp_path / "test.db"),
            hosted_telegram_route_attestation_resolver=resolver,
        )

        assert agent.hosted_telegram_route_attestation_resolver is resolver
        with pytest.raises(TypeError, match="must be callable"):
            KestrelAgent(
                did="did:pkh:eip155:1:0xTelegramRouteInvalid",
                storage_path=str(tmp_path / "invalid.db"),
                hosted_telegram_route_attestation_resolver=object(),
            )

    def test_init_retains_injected_scoped_peer_dependencies(self, tmp_path):
        """Hosted embedding supplies a router plus trusted opaque scope once."""
        router = object()
        scope = object()
        requester = PeerRequester(
            identity="did:test:caller",
            authorization_scope=scope,
        )

        agent = KestrelAgent(
            did="did:test:caller",
            storage_path=str(tmp_path / "test.db"),
            peer_directory_router=router,
            peer_requester=requester,
        )

        assert agent.peer_directory_router is router
        assert agent.peer_requester is requester
        assert agent.peer_requester.authorization_scope is scope

    def test_init_defaults_to_normal_privacy_mode(self, tmp_path):
        """Default privacy mode is NORMAL."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        assert agent._privacy_mode == PrivacyMode.NORMAL
        assert agent.privacy_mode == PrivacyMode.NORMAL

    def test_init_creates_llm_service_if_not_provided(self, tmp_path):
        """LLMService created automatically if not provided."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        assert agent.llm_service is not None
        assert hasattr(agent.llm_service, 'generate_with_messages')

    def test_init_uses_provided_llm_service(self, tmp_path):
        """Uses provided LLM service instead of creating new one."""
        mock_llm = MagicMock()

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=mock_llm
        )

        assert agent.llm_service is mock_llm

    def test_init_with_postgres_backend(self):
        """PostgreSQL backend configuration stored correctly."""
        agent = KestrelAgent(
            did="did:test:123",
            database_url="postgresql://user:pass@localhost/kestrel",
            db_backend="postgres"
        )

        assert agent._db_backend == "postgres"
        assert agent._database_url == "postgresql://user:pass@localhost/kestrel"

    def test_init_threads_explicit_hosted_runtime_scope(self, tmp_path):
        root = tmp_path / "hosted-runtime"
        agent = KestrelAgent(
            did="did:test:hosted-agent",
            database_url="postgresql://host/kestrel",
            db_backend="postgres",
            isolated_runtime_root=root,
            isolated_runtime_namespace="agent-hosted",
            isolated_runtime_hosted=True,
        )

        assert agent.isolated_runtime_hosted is True
        assert agent.isolated_runtime_root == root.resolve()
        assert str(agent.isolated_runtime_namespace) == "agent-hosted"
        assert agent.isolated_runtime_path == root.resolve() / "agent-hosted"
        assert agent.isolated_runtime_scope.path == agent.isolated_runtime_path

    def test_init_rejects_partial_hosted_runtime_scope(self, tmp_path):
        with pytest.raises(IsolatedRuntimeNamespaceError, match="namespace"):
            KestrelAgent(
                did="did:test:partial-hosted-agent",
                isolated_runtime_root=tmp_path / "hosted-runtime",
                isolated_runtime_hosted=True,
            )

    def test_init_marks_pathless_postgres_agent_as_hosted(self):
        agent = KestrelAgent(
            did="did:test:pathless-postgres",
            storage_path=None,
            database_url="postgresql://host/kestrel",
            db_backend="postgres",
        )

        assert agent.isolated_runtime_hosted is True
        assert agent.isolated_runtime_scope is None

    def test_init_defaults_to_sqlite_backend(self, tmp_path):
        """Defaults to SQLite backend."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        assert agent._db_backend == "sqlite"

    def test_init_initializes_empty_event_listeners(self, tmp_path):
        """Event listeners list starts empty."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        assert agent._event_listeners == []

    def test_init_initializes_empty_cancelled_requests(self, tmp_path):
        """Cancelled requests set starts empty."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        assert agent._cancelled_requests == set()
        assert agent._current_request_id is None

    def test_init_defaults_bootstrap_service_to_none(self, tmp_path):
        """bootstrap_service defaults to None before initialize() runs (#1632).

        Regression: a COGNITION signal dispatch (e.g. talon.job_complete)
        reaches process_input's bootstrap check, which evaluates
        ``self.bootstrap_service``. Before this fix the attribute only existed
        after initialize(), so an early/partial dispatch raised
        ``AttributeError: 'KestrelAgent' object has no attribute
        'bootstrap_service'`` and the signal was never marked delivered.
        Accessing the attribute must yield None rather than raising.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        # Must not raise AttributeError; the bootstrap-needed guard in
        # process_input relies on this short-circuiting to False.
        assert agent.bootstrap_service is None
        assert bool(agent.bootstrap_service) is False

    def test_init_defaults_sync_service_enabled(self, tmp_path):
        """Sync service is enabled by default for production behavior."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=MagicMock(),
        )

        assert agent._sync_enabled is True

    def test_init_accepts_explicit_sync_disabled(self, tmp_path):
        """Callers can explicitly disable sync side effects."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=MagicMock(),
            sync_enabled=False,
        )

        assert agent._sync_enabled is False

    def test_init_reads_sync_disabled_env(self, tmp_path, monkeypatch):
        """Environment can disable sync without removing provider credentials."""
        monkeypatch.setenv("KESTREL_SYNC_ENABLED", "false")

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=MagicMock(),
        )

        assert agent._sync_enabled is False


# =============================================================================
# Tests for Privacy Mode - getter/setter behavior
# =============================================================================

class TestPrivacyMode:
    """Tests for privacy mode getter/setter."""

    def test_privacy_mode_getter_returns_current_mode(self, tmp_path):
        """privacy_mode property returns current mode."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            privacy_mode=PrivacyMode.ANONYMOUS
        )

        assert agent.privacy_mode == PrivacyMode.ANONYMOUS

    @pytest.mark.asyncio
    async def test_set_privacy_mode_changes_internal_state(self, tmp_path, native_tool_effect_agent):
        """set_privacy_mode() updates internal _privacy_mode."""
        agent = await native_tool_effect_agent(did="did:test:123")

        # Observe the actual storage and policy transitions without replacing ownership.
        agent.storage.set_privacy_mode = MagicMock(wraps=agent.storage.set_privacy_mode)
        agent.privacy_agent.set_mode = MagicMock(wraps=agent.privacy_agent.set_mode)
        agent.privacy_agent.evaluate_transition = _no_confirm_evaluate()

        await agent.set_privacy_mode(PrivacyMode.EPHEMERAL)

        assert agent._privacy_mode == PrivacyMode.EPHEMERAL
        assert agent.privacy_mode == PrivacyMode.EPHEMERAL

    @pytest.mark.asyncio
    async def test_set_privacy_mode_updates_storage_wrapper(self, tmp_path, native_tool_effect_agent):
        """set_privacy_mode() updates storage wrapper if initialized."""
        agent = await native_tool_effect_agent(did="did:test:123")

        # Mock storage to verify call
        mock_storage = agent.storage
        mock_storage.set_privacy_mode = MagicMock(wraps=mock_storage.set_privacy_mode)
        agent.storage = mock_storage

        # Mock privacy agent
        mock_privacy_agent = agent.privacy_agent
        mock_privacy_agent.set_mode = MagicMock(wraps=mock_privacy_agent.set_mode)
        mock_privacy_agent.evaluate_transition = _no_confirm_evaluate()
        agent.privacy_agent = mock_privacy_agent

        await agent.set_privacy_mode(PrivacyMode.ISOLATED)

        mock_storage.set_privacy_mode.assert_called_once_with(PrivacyMode.ISOLATED)
        mock_privacy_agent.set_mode.assert_called_once_with(PrivacyMode.ISOLATED)

    @pytest.mark.asyncio
    async def test_storage_refusal_returns_retryable_non_applied_transition(
        self,
        tmp_path,native_tool_effect_agent
    ):
        """An in-flight durable fact cannot leave agent/privacy state split."""
        from kestrel_sovereign.storage.privacy_wrapper import (
            PRIVACY_TRANSITION_RETRY_MESSAGE,
            PrivacyViolationError,
        )

        agent = await native_tool_effect_agent(did="did:test:123")
        agent.storage.set_privacy_mode = MagicMock(side_effect=PrivacyViolationError(
            "explicit semantic fact operation is in flight"))
        agent.privacy_agent.set_mode = MagicMock(wraps=agent.privacy_agent.set_mode)
        agent.privacy_agent.evaluate_transition = _no_confirm_evaluate()

        result = await agent.set_privacy_mode_with_effects(
            PrivacyMode.ISOLATED
        )

        assert result.applied is False
        assert result.retryable_conflict is True
        assert result.message == PRIVACY_TRANSITION_RETRY_MESSAGE
        assert agent._privacy_mode is PrivacyMode.NORMAL
        agent.privacy_agent.set_mode.assert_not_called()

    @pytest.mark.asyncio
    async def test_set_privacy_mode_returns_privacy_agent_message(self, tmp_path, native_tool_effect_agent):
        """set_privacy_mode() returns the canonical privacy-agent status message."""
        agent = await native_tool_effect_agent(did="did:test:123")

        mock_storage = agent.storage
        mock_storage.set_privacy_mode = MagicMock(wraps=mock_storage.set_privacy_mode)
        agent.storage = mock_storage

        mock_privacy_agent = agent.privacy_agent
        original_set_mode = mock_privacy_agent.set_mode

        def reported_transition(mode):
            original_set_mode(mode)
            return "Privacy mode changed from normal to isolated."

        mock_privacy_agent.set_mode = MagicMock(side_effect=reported_transition)
        mock_privacy_agent.evaluate_transition = _no_confirm_evaluate()
        agent.privacy_agent = mock_privacy_agent

        result = await agent.set_privacy_mode(PrivacyMode.ISOLATED)

        assert result == "Privacy mode changed from normal to isolated."
        mock_storage.set_privacy_mode.assert_called_once_with(PrivacyMode.ISOLATED)
        mock_privacy_agent.set_mode.assert_called_once_with(PrivacyMode.ISOLATED)


# =============================================================================
# Tests for Model Selection
# =============================================================================

class TestModelSelection:
    """Tests for model selection methods."""

    def test_set_model_delegates_to_model_agent(self, tmp_path):
        """set_model() delegates to model_agent.set_model_preference()."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        mock_model_agent = MagicMock()
        mock_model_agent.set_model_preference.return_value = "Model set to gpt-5"
        agent.features["ModelAgent"] = mock_model_agent

        result = agent.set_model("gpt-5")

        # Verify delegation happened with correct argument
        mock_model_agent.set_model_preference.assert_called_once_with("gpt-5")
        # Verify result contains success message
        assert "Model set" in result


class TestTrustedAgentCreation:
    """Tests for trusted-agent creation boundaries."""

    @pytest.mark.asyncio
    async def test_create_trusted_agent_awaits_graph_store_write(self, tmp_path):
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        graph_store = MagicMock()
        graph_store.add_node = AsyncMock()
        agent.storage = MagicMock(graph_store=graph_store)

        with patch(
            "kestrel_sovereign.inception_service.generate_kestrel_identity",
            return_value=({"id": "did:test:new"}, {"private_key": "secret"}),
        ), patch(
            "kestrel_sovereign.inception_service.save_kestrel_identity",
        ):
            result = await agent.create_trusted_agent("new-friend")

        assert "Created trusted agent 'new-friend'" in result
        graph_store.add_node.assert_awaited_once()
        created_node = graph_store.add_node.await_args.args[0]
        assert created_node.node_id == "did:test:new"
        assert created_node.label == "new-friend"


class TestMemoryAnchoring:
    """Tests for async anchoring boundaries."""

    @pytest.mark.asyncio
    async def test_anchor_memory_state_awaits_wallet_transfer(self, tmp_path):
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        conversation = MagicMock()
        conversation.get_conversation_history_hash.return_value = "hash-123"
        conversation.add_log_anchor = MagicMock()
        agent.storage = MagicMock(conversation=conversation)

        wallet = MagicMock()
        wallet.can_afford.return_value = True
        wallet.transfer = AsyncMock()
        agent.wallet = wallet

        notary = MagicMock()
        notary.estimate_cost.return_value = Decimal("0.5")
        notary.publish_anchor.return_value = "tx-abc"
        agent.notary_service = notary

        privacy_config = MagicMock()
        privacy_config.is_ephemeral.return_value = False
        agent.privacy_agent = MagicMock(privacy_config=privacy_config)

        result = await agent.anchor_memory_state()

        assert "Successfully anchored memory state." in result
        wallet.transfer.assert_awaited_once_with(Decimal("0.5"), "Notary Service for memory anchor")
        conversation.add_log_anchor.assert_called_once_with("hash-123", "tx-abc")

    def test_get_current_model_with_preference_set(self, tmp_path):
        """get_current_model() returns vendor/model when preference set."""
        mock_llm = MagicMock()
        mock_llm.get_active_model_id.return_value = "gpt-5"
        mock_llm.get_model_preference.return_value = {
            "vendor": "openai",
            "model": "gpt-5",
            "route": None,
        }
        mock_llm.providers = [
            {"name": "openai:api", "vendor": "openai", "route": "api", "model": "gpt-5"},
        ]

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=mock_llm
        )

        result = agent.get_current_model()

        assert result == "openai/gpt-5"

    def test_get_current_model_with_route_preference_set(self, tmp_path):
        """get_current_model() returns vendor:route/model when route mandated."""
        mock_llm = MagicMock()
        mock_llm.get_active_model_id.return_value = "claude-sonnet-4-6"
        mock_llm.get_model_preference.return_value = {
            "vendor": "anthropic",
            "model": "claude-sonnet-4-6",
            "route": "plan",
        }
        mock_llm.providers = [
            {"name": "anthropic:plan", "vendor": "anthropic", "route": "plan", "model": "claude-sonnet-4-6"},
        ]

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=mock_llm
        )

        result = agent.get_current_model()

        assert result == "anthropic:plan/claude-sonnet-4-6"

    def test_get_current_model_falls_back_to_first_provider(self, tmp_path):
        """get_current_model() falls back to first route when no preference."""
        mock_llm = MagicMock()
        mock_llm.get_active_model_id.return_value = "claude-sonnet-4-5"
        mock_llm.get_model_preference.return_value = {
            "vendor": None,
            "model": None,
            "route": None,
        }
        mock_llm.providers = [
            {"name": "anthropic:api", "vendor": "anthropic", "route": "api", "model": "claude-sonnet-4-5"},
        ]

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=mock_llm
        )

        result = agent.get_current_model()

        assert result == "anthropic:api/claude-sonnet-4-5"

    def test_get_current_model_returns_auto_when_no_providers(self, tmp_path):
        """get_current_model() returns 'auto' when no providers available."""
        mock_llm = MagicMock()
        mock_llm.get_active_model_id.return_value = "auto"
        mock_llm.get_model_preference.return_value = {
            "vendor": None,
            "model": None,
            "route": None,
        }
        mock_llm.providers = []

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
            llm_service=mock_llm
        )

        result = agent.get_current_model()

        assert result == "auto"


# =============================================================================
# Tests for Event System
# =============================================================================

class TestEventSystem:
    """Tests for event listener system."""

    def test_add_event_listener_adds_to_list(self, tmp_path):
        """add_event_listener() adds listener to internal list."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        listener1 = MagicMock()
        listener2 = MagicMock()

        agent.add_event_listener(listener1)
        agent.add_event_listener(listener2)

        assert listener1 in agent._event_listeners
        assert listener2 in agent._event_listeners
        assert len(agent._event_listeners) == 2

    def test_remove_event_listener_removes_from_list(self, tmp_path):
        """remove_event_listener() removes listener from list."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        listener = MagicMock()
        agent.add_event_listener(listener)

        agent.remove_event_listener(listener)

        assert listener not in agent._event_listeners

    def test_remove_nonexistent_listener_does_not_crash(self, tmp_path):
        """Removing non-existent listener doesn't crash."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        listener = MagicMock()

        # Should not raise exception
        agent.remove_event_listener(listener)

    @pytest.mark.asyncio
    async def test_emit_event_calls_all_listeners(self, tmp_path):
        """emit_event() calls all registered listeners with correct args."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        # Track calls to listeners
        listener1_calls = []
        listener2_calls = []

        async def listener1(event_type, data):
            listener1_calls.append((event_type, data))

        async def listener2(event_type, data):
            listener2_calls.append((event_type, data))

        agent.add_event_listener(listener1)
        agent.add_event_listener(listener2)

        event_data = {"key": "value", "count": 42}
        await agent.emit_event("test_event", event_data)

        # Verify both listeners received the event
        assert len(listener1_calls) == 1
        assert listener1_calls[0] == ("test_event", event_data)
        assert len(listener2_calls) == 1
        assert listener2_calls[0] == ("test_event", event_data)

    @pytest.mark.asyncio
    async def test_emit_event_handles_listener_exceptions(self, tmp_path):
        """emit_event() continues calling listeners even if one raises exception."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        successful_calls = []

        async def failing_listener(event_type, data):
            raise ValueError("Listener error")

        async def successful_listener(event_type, data):
            successful_calls.append((event_type, data))

        agent.add_event_listener(failing_listener)
        agent.add_event_listener(successful_listener)

        # Should not crash despite failing listener
        await agent.emit_event("test_event", {"test": "data"})

        # Successful listener should still have been called
        assert len(successful_calls) == 1
        assert successful_calls[0] == ("test_event", {"test": "data"})

    @pytest.mark.asyncio
    async def test_emit_event_with_no_listeners_buffers_for_replay(self, tmp_path):
        """An event emitted while no listener is connected must be buffered
        and returned by get_pending_events — the host-startup reality the
        restart `completed` status straddles (#1551).
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        # No listeners connected — the boot reality.
        assert agent._event_listeners == []
        await agent.emit_event("restart_status", {"status": "completed"})

        drained = agent.get_pending_events()
        assert drained == [("restart_status", {"status": "completed"})]
        # Drain-once: a second drain is empty.
        assert agent.get_pending_events() == []

    @pytest.mark.asyncio
    async def test_emit_event_with_listener_does_not_buffer(self, tmp_path):
        """When a listener IS connected the event delivers live and is NOT
        also buffered (no double-delivery on a later reconnect).
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        calls = []

        async def listener(event_type, data):
            calls.append((event_type, data))

        agent.add_event_listener(listener)
        await agent.emit_event("restart_status", {"status": "pending"})

        assert calls == [("restart_status", {"status": "pending"})]
        assert agent.get_pending_events() == []

    @pytest.mark.asyncio
    async def test_pending_events_buffer_is_bounded(self, tmp_path):
        """A headless host that never opens an SSE stream must not grow the
        buffer without bound — oldest events drop past the cap.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        cap = agent._MAX_PENDING_EVENTS
        for i in range(cap + 25):
            await agent.emit_event("restart_status", {"n": i})

        drained = agent.get_pending_events()
        assert len(drained) == cap
        # Oldest dropped; the most recent event is retained.
        assert drained[-1] == ("restart_status", {"n": cap + 24})
        assert drained[0] == ("restart_status", {"n": 25})


# =============================================================================
# Tests for Cancellation
# =============================================================================

class TestCancellation:
    """Tests for request cancellation."""

    def test_cancel_current_request_with_active_request_returns_true(self, tmp_path):
        """cancel_current_request() returns True when request is active."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent.register_active_request("request-123")
        agent._current_request_id = "request-123"

        result = agent.cancel_current_request()

        assert result is True
        assert "request-123" in agent._cancelled_requests

    def test_cancel_current_request_with_no_active_request_returns_false(self, tmp_path):
        """cancel_current_request() returns False when no active request."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent._current_request_id = None

        result = agent.cancel_current_request()

        assert result is False
        assert len(agent._cancelled_requests) == 0

    def test_is_request_cancelled_for_current_request(self, tmp_path):
        """is_request_cancelled() returns True for cancelled current request."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent.register_active_request("request-456")
        agent._current_request_id = "request-456"
        agent.cancel_current_request("request-456")

        assert agent.is_request_cancelled() is True

    def test_is_request_cancelled_for_specific_request_id(self, tmp_path):
        """is_request_cancelled(request_id) checks specific request."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent.register_active_request("request-456")
        agent.cancel_current_request("request-456")

        assert agent.is_request_cancelled("request-456") is True
        assert agent.is_request_cancelled("request-789") is False

    def test_is_request_cancelled_returns_false_when_not_cancelled(self, tmp_path):
        """is_request_cancelled() returns False when request not cancelled."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent.register_active_request("request-999")
        agent._current_request_id = "request-999"

        assert agent.is_request_cancelled() is False

    def test_cancel_current_request_specific_id_returns_true(self, tmp_path):
        """cancel_current_request(request_id) cancels the targeted active request."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent.register_active_request("request-1")
        agent.register_active_request("request-2")

        result = agent.cancel_current_request("request-1")

        assert result is True
        assert "request-1" in agent._cancelled_requests


# =============================================================================
# Tests for Notifications
# =============================================================================

class TestNotifications:
    """Tests for pending task notifications."""

    def test_get_pending_notifications_returns_empty_list_initially(self, tmp_path):
        """get_pending_notifications() returns [] when no notifications."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        notifications = agent.get_pending_notifications()

        assert notifications == []

    def test_get_pending_notifications_returns_all_notifications(self, tmp_path):
        """get_pending_notifications() returns all accumulated notifications."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent._pending_task_notifications.append("Task 1 completed")
        agent._pending_task_notifications.append("Task 2 failed")
        agent._pending_task_notifications.append("Task 3 started")

        notifications = agent.get_pending_notifications()

        assert len(notifications) == 3
        assert "Task 1 completed" in notifications
        assert "Task 2 failed" in notifications
        assert "Task 3 started" in notifications

    def test_get_pending_notifications_clears_queue(self, tmp_path):
        """get_pending_notifications() clears queue after returning."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        agent._pending_task_notifications.append("Notification 1")
        agent._pending_task_notifications.append("Notification 2")

        # First call returns notifications
        first_call = agent.get_pending_notifications()
        assert len(first_call) == 2

        # Second call returns empty (queue cleared)
        second_call = agent.get_pending_notifications()
        assert second_call == []
        assert len(agent._pending_task_notifications) == 0


async def _bare_agent_whose_dispatcher_release_waits(tmp_path, did, storage):
    """A bare agent on a real durable dispatcher whose owner release waits.

    The dispatcher's ledger is its own SQLite file. Its durable owner release
    sets ``release_entered`` and then waits for ``allow_release``, so a
    shutdown cancelled meanwhile leaves the agent-owned continuation owning
    the close of ``storage``. Retire it with
    :func:`_retire_bare_agent_dispatcher`.
    """
    from kestrel_sovereign.signals import (
        OrderedLockManager,
        SignalDispatcher,
        SignalLogStore,
        SourceRegistry,
    )
    from kestrel_sovereign.storage.db import SQLiteBackend

    agent = KestrelAgent(did=did, storage_path=str(tmp_path / "agent.db"))
    backend = SQLiteBackend(str(tmp_path / "ledger.db"))
    await backend.connect()
    log_store = SignalLogStore(backend)
    await log_store.initialize()
    dispatcher = SignalDispatcher(
        agent=agent,
        registry=SourceRegistry(),
        lock_manager=OrderedLockManager(),
        store=log_store,
    )
    await dispatcher.initialize_durable_delivery()
    agent.dispatcher = dispatcher

    original_release = dispatcher._durable_store.release_initial_reservations
    release_entered, allow_release = asyncio.Event(), asyncio.Event()

    async def block_release(*args, **kwargs):
        release_entered.set()
        await allow_release.wait()
        return await original_release(*args, **kwargs)

    dispatcher._durable_store.release_initial_reservations = block_release
    agent.features = {}
    agent.llm_service = None
    agent.task_manager = None
    agent.memory_system = None
    agent._sync_service = None
    agent.storage = storage
    return SimpleNamespace(
        agent=agent,
        dispatcher=dispatcher,
        backend=backend,
        original_release=original_release,
        release_entered=release_entered,
        allow_release=allow_release,
    )


async def _retire_bare_agent_dispatcher(harness, *tasks):
    """Let the dispatcher release finish, settle ``tasks`` and the agent's
    continuation, and close the dispatcher's ledger."""
    harness.allow_release.set()
    dispatcher = harness.dispatcher
    dispatcher._durable_store.release_initial_reservations = harness.original_release
    try:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await dispatcher.shutdown_durable_delivery()
        continuation = harness.agent._durable_shutdown_continuation
        if continuation is not None:
            await asyncio.gather(continuation, return_exceptions=True)
    finally:
        if harness.backend._connection is not None:
            await harness.backend.close()


async def _cancel_a_shutdown_leaving_its_continuation(harness) -> asyncio.Task:
    """Cancel a first shutdown during its durable dispatcher release.

    Returns the continuation that shutdown left owning the storage close,
    still waiting for the dispatcher release.
    """
    agent = harness.agent
    first = asyncio.create_task(agent.shutdown())
    try:
        await await_within_hang_guard(
            harness.release_entered.wait(), step="the dispatcher release"
        )
        first.cancel("the first caller's deadline")
        with pytest.raises(asyncio.CancelledError):
            await await_within_hang_guard(first, step="the cancelled first shutdown")
    finally:
        if not first.done():
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
    continuation = agent._durable_shutdown_continuation
    assert continuation is not None and not continuation.done()
    return continuation


def _record_joins_of_the_continuation(agent, monkeypatch) -> asyncio.Event:
    """An event set once an observer joins the agent's current continuation.

    The completion join shields the continuation and awaits that shield
    without yielding first, so once the event is set the observer is parked
    on the continuation.
    """
    joined = asyncio.Event()
    shield = asyncio.shield

    def recording_shield(awaitable):
        outer = shield(awaitable)
        if awaitable is agent._durable_shutdown_continuation:
            joined.set()
        return outer

    monkeypatch.setattr(asyncio, "shield", recording_shield)
    return joined


class _StorageWhoseFirstCloseIsHeld:
    """Primary storage whose first close waits for ``allow_first_close``.

    ``closes`` records how each close ended: ``"cancelled"`` while held, or
    ``"closed"``.
    """

    def __init__(self, closes: list[str]):
        self.closes = closes
        self.close_entered = asyncio.Event()
        self.allow_first_close = asyncio.Event()

    async def close(self):
        if not self.closes and not self.close_entered.is_set():
            self.close_entered.set()
            try:
                await self.allow_first_close.wait()
            except asyncio.CancelledError:
                self.closes.append("cancelled")
                raise
        self.closes.append("closed")


class _StorageClosingABackendOnAHeldClock:
    """Primary storage over a real SQLite backend.

    Its first close runs with the loop clock pinned, so the backend's close
    deadline passes only where the test advances ``held_clock``'s clock.
    ``failures`` records what each close raised.
    """

    def __init__(self, backend, connection):
        self.backend = backend
        self.connection = connection
        self.held_clock = asyncio.get_running_loop().create_future()
        self.failures: list[BaseException] = []

    async def close(self):
        try:
            if self.held_clock.done():
                await self.backend.close()
                return
            with observe_bounded_close_stages() as stages, pinned_loop_clock() as clock:
                self.held_clock.set_result((clock, stages))
                await self.backend.close()
        except BaseException as failure:
            self.failures.append(failure)
            raise


# =============================================================================
# Tests for Lifecycle Methods
# =============================================================================

class TestLifecycle:
    """Tests for lifecycle methods."""

    @pytest.mark.asyncio
    async def test_shutdown_closes_all_components(self, tmp_path):
        """shutdown() calls close/shutdown on all components."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        # Mock all components
        mock_security = AsyncMock()
        mock_security.shutdown = AsyncMock()

        mock_mcp = AsyncMock()
        mock_mcp.shutdown = AsyncMock()
        agent.features = {"SecurityFeature": mock_security, "MCPAgent": mock_mcp}

        mock_llm = AsyncMock()
        mock_llm.close = AsyncMock()
        agent.llm_service = mock_llm

        mock_task_manager = AsyncMock()
        mock_task_manager.close = AsyncMock()
        agent.task_manager = mock_task_manager

        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        # Verify all cleanup methods were called
        mock_security.shutdown.assert_called_once()
        mock_mcp.shutdown.assert_called_once()
        mock_llm.close.assert_called_once()
        mock_task_manager.close.assert_called_once()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_handles_missing_components_gracefully(self, tmp_path):
        """shutdown() doesn't crash when components not initialized."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        # Don't initialize any components
        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        agent.storage = None

        # Should not raise exception
        await agent.shutdown()

    @pytest.mark.asyncio
    async def test_background_task_removed_after_completion(self, tmp_path):
        """Agent-owned background tasks are removed when they finish."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        async def complete():
            return None

        task = agent._track_background_task(complete(), name="test_complete")

        await task
        await asyncio.sleep(0)

        assert agent._background_tasks == set()

    @pytest.mark.asyncio
    async def test_shutdown_cancels_background_tasks_before_storage_close(self, tmp_path):
        """shutdown() cancels agent-owned background tasks before closing storage."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )
        started = asyncio.Event()

        async def never_finishes():
            started.set()
            await asyncio.Event().wait()

        task = agent._track_background_task(never_finishes(), name="test_pending")
        await started.wait()

        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        assert task.done()
        assert agent._background_tasks == set()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_background_shutdown_preserves_dispatcher_reservation_repair(
        self, tmp_path
    ):
        """A critical durable repair survives the agent's cancel-all sweep.

        The first consumer's activation has already leased its row when the
        second consumer fails.  The agent's real background-task shutdown
        cancels the dispatch parent while its reservation repair is newly
        scheduled.  That repair must be dispatcher-owned, not part of the
        generic cancellation set, and it must finish before storage closes.
        """
        from kestrel_sdk.signals import (
            RedactionPolicy,
            Signal,
            SignalMode,
            SourceRegistration,
            Status,
            Trust,
        )
        from kestrel_sovereign.privacy import get_privacy_preset
        from kestrel_sovereign.signals import (
            RETRY,
            DurableConsumerRegistration,
            OrderedLockManager,
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.storage.db import SQLiteBackend

        agent = KestrelAgent(
            did="did:test:critical-reservation-repair",
            storage_path=str(tmp_path / "agent.db"),
        )
        agent.privacy_agent = SimpleNamespace(
            privacy_config=get_privacy_preset("ephemeral")
        )
        backend = SQLiteBackend(str(tmp_path / "dispatcher.db"))
        await backend.connect()
        log_store = SignalLogStore(backend)
        await log_store.initialize()

        registry = SourceRegistry()

        async def handler(_payload):
            return {"handled": True}

        registry.register(
            SourceRegistration(
                name="provider.message",
                schema=lambda payload: {
                    "message": str(payload["message"]),
                    "workflow": str(payload["workflow"]),
                },
                default_mode=SignalMode.ACTION,
                allowed_modes=frozenset({SignalMode.ACTION}),
                handler=handler,
                trust=Trust.TRUSTED,
                log_redaction=RedactionPolicy(summarize=lambda _payload: "<redacted>"),
                retention_days=7,
            )
        )
        dispatcher = SignalDispatcher(
            agent=agent,
            registry=registry,
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        agent.dispatcher = dispatcher
        await dispatcher.initialize_durable_delivery()
        for consumer_id in ("workflow-wait-a", "workflow-wait-b"):
            await dispatcher.register_durable_consumer(
                DurableConsumerRegistration(
                    consumer_id=consumer_id,
                    source="provider.message",
                    agent_id=agent.did,
                )
            )

        original_activate = dispatcher._durable_store.activate_initial_delivery
        original_requeue = dispatcher._requeue_committed_initial_reservations
        repair_started = asyncio.Event()
        allow_repair = asyncio.Event()
        activation_count = 0

        async def fail_second_activation(**kwargs):
            nonlocal activation_count
            delivery = await original_activate(**kwargs)
            activation_count += 1
            if activation_count == 2:
                raise RuntimeError("injected second activation readback failure")
            return delivery

        async def block_repair_until_background_shutdown(persisted):
            repair_started.set()
            await allow_repair.wait()
            await original_requeue(persisted)

        dispatcher._durable_store.activate_initial_delivery = fail_second_activation
        dispatcher._requeue_committed_initial_reservations = (
            block_repair_until_background_shutdown
        )
        try:
            handle = await dispatcher.enqueue_signal(
                Signal(
                    source="provider.message",
                    kind="inbound",
                    mode=SignalMode.ACTION,
                    payload={
                        "message": "critical-repair@example.com",
                        "workflow": "wf-critical-repair",
                    },
                    target_agent=agent.did,
                ),
                source_event_id="critical-reservation-repair",
            )
            await asyncio.wait_for(repair_started.wait(), timeout=1.0)

            # This is the precise ownership boundary: only the dispatch parent
            # belongs to KestrelAgent's cancel-all set. The repair must remain
            # live for dispatcher teardown to drain.
            assert dispatcher._post_commit_reservation_repairs
            assert not (
                dispatcher._post_commit_reservation_repairs
                & agent._background_tasks
            )

            background_shutdown = asyncio.create_task(
                agent._shutdown_background_tasks()
            )
            await asyncio.sleep(0)
            assert not background_shutdown.done()

            allow_repair.set()
            await asyncio.wait_for(background_shutdown, timeout=1.0)
            result = await handle.task
            assert result.status is Status.FAILED

            # A normal dispatcher teardown drains any remaining critical work
            # before releasing the owner. Verify all rows are marker-only
            # retry work immediately before closing the backing storage.
            await dispatcher.shutdown_durable_delivery()
            # Public durable APIs are deliberately closed once teardown begins;
            # inspect the real ledger directly to verify the completed repair.
            deliveries = await dispatcher._durable_store.list_deliveries(
                agent_id=agent.did
            )
            assert len(deliveries) == 2
            assert all(delivery.status == RETRY for delivery in deliveries)
            assert all(delivery.lease_owner is None for delivery in deliveries)
            assert all(delivery.lease_token is None for delivery in deliveries)
            assert all(delivery.lease_expires_at is None for delivery in deliveries)
        finally:
            allow_repair.set()
            dispatcher._durable_store.activate_initial_delivery = original_activate
            dispatcher._requeue_committed_initial_reservations = original_requeue
            if not dispatcher._durable_shutdown:
                await dispatcher.shutdown_durable_delivery()
            await backend.close()

    @pytest.mark.asyncio
    async def test_shutdown_stops_memory_system_before_storage_close(self, tmp_path):
        """Memory-owned background work is stopped before storage closes."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )
        call_order = []

        async def shutdown_memory():
            call_order.append("memory")

        async def close_storage():
            call_order.append("storage")

        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        agent.memory_system = MagicMock()
        agent.memory_system.shutdown = AsyncMock(side_effect=shutdown_memory)
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock(side_effect=close_storage)
        agent.storage = mock_storage

        await agent.shutdown()

        agent.memory_system.shutdown.assert_called_once()
        mock_storage.close.assert_called_once()
        assert call_order == ["memory", "storage"]

    @pytest.mark.asyncio
    async def test_shutdown_stops_all_feature_owned_workers(self, tmp_path):
        """Whole-agent shutdown stops feature-owned background workers (#2409)."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        class _WorkerFeature:
            """Representative feature that owns a background worker task."""

            def __init__(self, name):
                self.name = name
                self.worker = None
                self._started = asyncio.Event()

            async def start(self):
                async def _run():
                    self._started.set()
                    await asyncio.Event().wait()

                self.worker = asyncio.create_task(_run())
                await self._started.wait()

            async def shutdown(self):
                if self.worker and not self.worker.done():
                    self.worker.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await self.worker

        health = _WorkerFeature("HealthFeature")
        delivery = _WorkerFeature("DeliveryFeature")
        scheduler = _WorkerFeature("SchedulerFeature")
        await health.start()
        await delivery.start()
        await scheduler.start()

        agent.features = {
            "HealthFeature": health,
            "DeliveryFeature": delivery,
            "SchedulerFeature": scheduler,
        }
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        # No feature worker survives normal whole-agent shutdown.
        assert health.worker.done()
        assert delivery.worker.done()
        assert scheduler.worker.done()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_stops_real_health_feature_background_task(self, tmp_path):
        """A real HealthFeature's owned background task does not survive (#2409).

        The fake-worker tests prove the sweep calls shutdown(); this proves
        the contract against a real in-tree feature that owns an
        ``asyncio.create_task`` background loop, so the actual
        ``HealthFeature.shutdown`` cancellation path is exercised end to end.
        """
        from kestrel_sovereign.features.health.feature import HealthFeature

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        # Drive the real feature's background loop without touching the DB:
        # a large interval means the loop parks in its first sleep and is
        # torn down purely by HealthFeature.shutdown()'s cancel path.
        health = HealthFeature(agent)
        health._agent_id = agent.did
        health._interval_seconds = 3600
        health._running = False
        health._background_task = None
        # This fixture bypasses normal initialize(). Publish the same READY
        # barrier before asserting shutdown of a genuinely resident loop.
        health._health_persist_tasks = set()
        health._health_persist_control = None
        agent._runtime_publication_ready.set()
        health._start_background_loop()
        await asyncio.sleep(0)
        assert health._background_task is not None
        assert not health._background_task.done()

        agent.features = {"HealthFeature": health}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        # The real feature's owned task is cancelled and cleared.
        assert health._background_task is None
        assert health._running is False
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_does_not_double_stop_security_feature(self, tmp_path):
        """SecurityFeature is shut down exactly once, not by the feature sweep (#2409)."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        mock_security = AsyncMock()
        mock_security.shutdown = AsyncMock()
        other = AsyncMock()
        other.shutdown = AsyncMock()

        agent.features = {"SecurityFeature": mock_security, "OtherFeature": other}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        mock_security.shutdown.assert_called_once()
        other.shutdown.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_feature_sweep_runs_before_storage_close(self, tmp_path):
        """Feature-owned workers stop before storage teardown, never racing it (#2409)."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )
        call_order = []

        feature = MagicMock()

        async def shutdown_feature():
            call_order.append("feature")

        feature.shutdown = AsyncMock(side_effect=shutdown_feature)

        async def close_storage():
            call_order.append("storage")

        agent.features = {"WorkerFeature": feature}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock(side_effect=close_storage)
        agent.storage = mock_storage

        await agent.shutdown()

        assert call_order == ["feature", "storage"]

    @pytest.mark.asyncio
    async def test_shutdown_twice_is_safe_with_stateful_feature(self, tmp_path):
        """A second whole-agent shutdown is safe against real feature state (#2409).

        A bare AsyncMock called twice proves nothing about idempotency — it
        cannot fail. This uses a stateful feature whose shutdown() operates
        on a real worker task: the first shutdown cancels+awaits it, and the
        second must observe the already-stopped state and return cleanly
        (no double-cancel error, no await on a consumed task).
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        class _StatefulFeature:
            """Owns a real worker; shutdown() must be safe to call twice."""

            def __init__(self):
                self.worker = None
                self.shutdown_calls = 0
                self._started = asyncio.Event()

            async def start(self):
                async def _run():
                    self._started.set()
                    await asyncio.Event().wait()

                self.worker = asyncio.create_task(_run())
                await self._started.wait()

            async def shutdown(self):
                self.shutdown_calls += 1
                # Guard on real state: only cancel/await a live worker.
                # A naive impl that unconditionally `await self.worker`
                # would raise on the second call (task already consumed).
                if self.worker is not None and not self.worker.done():
                    self.worker.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await self.worker
                self.worker = None

        feature = _StatefulFeature()
        await feature.start()

        agent.features = {"WorkerFeature": feature}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()
        # A second whole-agent shutdown must not raise despite the worker
        # already being stopped, and must not double-cancel a consumed task.
        await agent.shutdown()

        assert feature.shutdown_calls == 2
        assert feature.worker is None

    @pytest.mark.asyncio
    async def test_shutdown_continues_when_one_feature_shutdown_fails(self, tmp_path):
        """A failing feature shutdown does not block the rest or storage close (#2409)."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        failing = AsyncMock()
        failing.shutdown = AsyncMock(side_effect=RuntimeError("worker boom"))
        healthy = AsyncMock()
        healthy.shutdown = AsyncMock()

        agent.features = {"FailingFeature": failing, "HealthyFeature": healthy}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        await agent.shutdown()

        failing.shutdown.assert_called_once()
        healthy.shutdown.assert_called_once()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_runs_durable_tail_then_propagates_cancellation(
        self, tmp_path
    ):
        """Cancellation runs the durable tail, then propagates (#2409).

        agent.shutdown() is wrapped in asyncio.wait_for() by the CLI/server
        shutdown paths. If a feature shutdown is cancelled by the outer
        timeout, the sweep must NOT report a successful shutdown — but it
        must also NOT skip the safety-critical durable cleanup tail
        (background-task cleanup, memory shutdown, owed-snapshot record,
        storage close). So storage MUST still close, and CancelledError
        MUST still propagate so wait_for surfaces the timeout.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        cancelled = AsyncMock()
        cancelled.shutdown = AsyncMock(side_effect=asyncio.CancelledError())

        agent.features = {"SlowFeature": cancelled}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with pytest.raises(asyncio.CancelledError):
            await agent.shutdown()

        cancelled.shutdown.assert_called_once()
        # Durable cleanup MUST run despite cancellation — data safety wins.
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_prefix_cancellation_still_runs_durable_tail(
        self, tmp_path
    ):
        """Cancellation in the fallible PREFIX cannot bypass the durable tail (#2409).

        The heartbeat runner, resume monitor, salvage worker, and
        SecurityFeature run *before* the feature sweep. Before this fix they
        sat outside the try/finally, so a cancellation there (the outer
        wait_for timeout firing early) propagated straight out and skipped the
        durable cleanup tail entirely — leaking data/storage. They now live
        inside the protected region: cancellation anywhere in the prefix still
        runs the durable tail, then re-raises.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        # Cancellation strikes while stopping the heartbeat — the very first
        # prefix step, well before any feature sweep.
        heartbeat = MagicMock()
        heartbeat.stop = AsyncMock(side_effect=asyncio.CancelledError())
        agent.heartbeat_runner = heartbeat

        later_feature = AsyncMock()
        later_feature.shutdown = AsyncMock()
        agent.features = {"LaterFeature": later_feature}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with pytest.raises(asyncio.CancelledError):
            await agent.shutdown()

        heartbeat.stop.assert_called_once()
        # The durable tail MUST still run even though cancellation hit the
        # prefix before the feature sweep.
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_tight_shutdown_tail_releases_live_dispatcher_owner_before_storage_close(
        self, tmp_path
    ):
        """The dispatcher owns a full tail reservation before storage close.

        A live dispatcher carries both a runtime-owner heartbeat timer and a
        durable owner row.  Under a tight composed deadline, its cleanup must
        still run before storage is closed; otherwise the timer/owner can touch
        a dead backend or strand volatile handoffs on the next boot.
        """
        from kestrel_sovereign.signals import (
            OrderedLockManager,
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.storage.db import SQLiteBackend

        agent = KestrelAgent(
            did="did:test:tail-dispatcher",
            storage_path=str(tmp_path / "tail-dispatcher.db"),
        )
        backend = SQLiteBackend(str(tmp_path / "dispatcher-ledger.db"))
        await backend.connect()
        log_store = SignalLogStore(backend)
        await log_store.initialize()
        dispatcher = SignalDispatcher(
            agent=agent,
            registry=SourceRegistry(),
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        await dispatcher.initialize_durable_delivery()
        agent.dispatcher = dispatcher
        assert dispatcher._runtime_owner_heartbeat_timer is not None

        order = []

        class _TightStorage:
            minimum_close_timeout_s = 0.03

            async def close(self):
                owner = await backend.fetch_one(
                    "SELECT stopped_at FROM durable_signal_runtime_owners "
                    "WHERE agent_id = ? AND owner_id = ?",
                    (agent.did, dispatcher._durable_delivery_owner),
                )
                assert owner is not None and owner[0] is not None
                assert dispatcher._runtime_owner_heartbeat_timer is None
                order.append("storage")

        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        agent.memory_system = None
        agent._sync_service = None
        agent.storage = _TightStorage()

        try:
            with patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                0.12,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                0.01,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                0.03,
            ):
                # background tasks + dispatcher + storage close: all three
                # tail steps need their own 30ms reservation.
                assert agent._durable_tail_minimum_budget(0.03) == pytest.approx(
                    0.09
                )
                await asyncio.wait_for(agent.shutdown(), timeout=1.0)

            assert order == ["storage"]
            assert dispatcher._durable_runtime_owner_registered is False
        finally:
            await backend.close()

    @pytest.mark.asyncio
    async def test_signal_handler_shutdown_refuses_before_agent_storage_closes(
        self, tmp_path
    ):
        """A handler cannot close storage while its dispatch owns admission."""
        from kestrel_sdk.signals import (
            RedactionPolicy,
            Signal,
            SignalMode,
            SourceRegistration,
            Status,
            Trust,
        )
        from kestrel_sovereign.signals import (
            OrderedLockManager,
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.storage.db import SQLiteBackend

        agent = KestrelAgent(
            did="did:test:handler-shutdown",
            storage_path=str(tmp_path / "handler-shutdown-agent.db"),
        )
        backend = SQLiteBackend(str(tmp_path / "handler-shutdown-ledger.db"))
        await backend.connect()
        log_store = SignalLogStore(backend)
        await log_store.initialize()
        handler_started = asyncio.Event()
        storage_close_attempts: list[str] = []

        async def handler(_payload):
            handler_started.set()
            # This is the production-shaped failure: agent.shutdown() reaches
            # its bounded durable tail from inside the parent dispatch.
            await agent.shutdown()

        registry = SourceRegistry()
        registry.register(
            SourceRegistration(
                name="handler.shutdown",
                schema=lambda payload: payload,
                default_mode=SignalMode.ACTION,
                allowed_modes=frozenset({SignalMode.ACTION}),
                handler=handler,
                trust=Trust.TRUSTED,
                log_redaction=RedactionPolicy(
                    summarize=lambda _payload: "<redacted>"
                ),
                retention_days=7,
            )
        )
        dispatcher = SignalDispatcher(
            agent=agent,
            registry=registry,
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        await dispatcher.initialize_durable_delivery()
        agent.dispatcher = dispatcher

        class _Storage:
            async def close(self):
                # The durable owner must be stopped before the agent's real
                # tail reaches storage close.
                owner = await backend.fetch_one(
                    "SELECT stopped_at FROM durable_signal_runtime_owners "
                    "WHERE agent_id = ? AND owner_id = ?",
                    (agent.did, dispatcher._durable_delivery_owner),
                )
                assert owner is not None and owner[0] is not None
                assert dispatcher._durable_active_admissions == 0
                storage_close_attempts.append("closed")
                await backend.close()

        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        agent.memory_system = None
        agent._sync_service = None
        agent.storage = _Storage()

        try:
            result = await dispatcher.dispatch_signal(
                Signal(
                    source="handler.shutdown",
                    kind="inbound",
                    mode=SignalMode.ACTION,
                    payload={},
                    target_agent=agent.did,
                )
            )
            assert handler_started.is_set()
            assert result.status is Status.FAILED
            assert "live durable signal operation" in (result.error or "")
            # The failed nested request leaves both the ledger and the
            # dispatcher live, allowing dispatch audit completion and an
            # external lifecycle owner to perform shutdown safely.
            assert storage_close_attempts == []
            assert await backend.fetch_val("SELECT 1") == 1

            await agent.shutdown()
            assert storage_close_attempts == ["closed"]
            assert backend._connection is None
        finally:
            if backend._connection is not None:
                await backend.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("continuation_failure", ["none", "cancel", "error"])
    async def test_cancelled_agent_shutdown_continuation_closes_storage_without_retry(
        self, tmp_path, continuation_failure
    ):
        """A cancelled outer shutdown leaves one owned completion path.

        The caller invokes shutdown exactly once.  Once its bounded wrapper
        times out, the agent's continuation must join dispatcher release and
        close storage itself; no test-only dispatcher/agent retry may mask a
        leaked SQLite worker. A withdrawn cleanup observer may be retried, but
        it must join the same dispatcher owner and close storage only once.
        """
        storage_close_attempts: list[str] = []

        class _Storage:
            async def close(self):
                storage_close_attempts.append("closed")

        harness = await _bare_agent_whose_dispatcher_release_waits(
            tmp_path, "did:test:cancelled-agent-shutdown", _Storage()
        )
        agent, dispatcher = harness.agent, harness.dispatcher

        if continuation_failure == "error":
            original_completion = agent._complete_durable_shutdown_continuation
            completion_attempts = 0

            async def fail_first_completion(*args):
                nonlocal completion_attempts
                completion_attempts += 1
                if completion_attempts == 1:
                    # Forward the actual dispatcher join before the declared
                    # ordinary observer callback fault; no fake native ACK.
                    await dispatcher.wait_for_durable_shutdown_release()
                    raise RuntimeError("original cleanup observer callback failed")
                return await original_completion(*args)

            agent._complete_durable_shutdown_continuation = fail_first_completion

        shutdown = asyncio.create_task(agent.shutdown())
        try:
            # Enter the actual tail before starting the outer observer clock;
            # otherwise this tests prefix versus tail timing by accident.
            await asyncio.wait_for(harness.release_entered.wait(), timeout=3.0)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(shutdown, timeout=0.05)

            # The outer agent shutdown is gone, but its shielded dispatcher
            # cleanup remains live. Storage must stay untouched until the
            # agent-owned continuation sees owner release complete.
            assert storage_close_attempts == []
            assert dispatcher._durable_shutdown_completion is not None
            assert not dispatcher._durable_shutdown_completion.done()
            assert agent._durable_shutdown_continuation is not None
            original_continuation = agent._durable_shutdown_continuation
            # The outer caller's deadline withdrawal reached that caller as
            # its timeout. The agent keeps no record of it, so no later
            # completion waiter raises it again (#4000).
            assert vars(agent).get("_shutdown_control") is None
            if continuation_failure == "cancel":
                original_continuation.cancel("withdraw original cleanup observer")
                await asyncio.gather(original_continuation, return_exceptions=True)

            harness.allow_release.set()
            # A third party cancelling the cleanup observer is not this
            # waiter's outcome. Its retry closed storage, so the join
            # succeeds and raises no CancelledError (#4322).
            await asyncio.wait_for(
                agent.wait_for_shutdown_completion(), timeout=3.0
            )
            assert storage_close_attempts == ["closed"]
            assert dispatcher._durable_shutdown_completion.done()
            assert agent._durable_shutdown_continuation.done()
            assert not agent._durable_shutdown_continuation.cancelled(), (
                "physical completion must not become a cancelled owner merely "
                "because an earlier observer was withdrawn"
            )
            await agent.wait_for_shutdown_completion()
            assert storage_close_attempts == ["closed"]
        finally:
            await _retire_bare_agent_dispatcher(harness, shutdown)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "observer", ["wait_for_shutdown_completion", "shutdown", "lifecycle join"]
    )
    async def test_a_third_party_cancelling_the_continuation_is_not_its_waiters_outcome(
        self, tmp_path, monkeypatch, observer
    ):
        """An observer joining the continuation when a third party cancels
        it was not itself cancelled, so it raises no ``CancelledError``
        (#4322). It retries once; that retry closes storage, so it succeeds:
        ``shutdown()`` returns without reporting itself cancelled, and the
        lifecycle join reports neither a cancellation nor a failure."""
        closes: list[str] = []
        harness = await _bare_agent_whose_dispatcher_release_waits(
            tmp_path, "did:test:continuation-cancelled-by-a-third-party",
            _StorageWhoseFirstCloseIsHeld(closes),
        )
        agent = harness.agent
        storage = agent.storage
        joined = _record_joins_of_the_continuation(agent, monkeypatch)
        finite_errors: list[BaseException] = []
        joining = None
        try:
            continuation = await _cancel_a_shutdown_leaving_its_continuation(
                harness
            )
            harness.allow_release.set()
            await await_within_hang_guard(
                storage.close_entered.wait(),
                step="the continuation's first storage close",
            )
            joining = asyncio.create_task(
                {
                    "wait_for_shutdown_completion": agent.wait_for_shutdown_completion,
                    "shutdown": agent.shutdown,
                    "lifecycle join": lambda: await_agent_shutdown_completion(
                        agent, finite_errors=finite_errors
                    ),
                }[observer]()
            )
            await await_within_hang_guard(
                joined.wait(), step=f"the {observer} joining the continuation"
            )

            continuation.cancel("a third party withdraws the continuation")
            outcome = await await_within_hang_guard(
                joining, step=f"the {observer} after the third party's cancel"
            )

            assert continuation.cancelled()
            assert closes == ["cancelled", "closed"]
            retry = agent._durable_shutdown_continuation
            assert retry is not continuation
            assert retry.done() and retry.exception() is None
            if observer == "lifecycle join":
                assert outcome is False, "the lifecycle join reported itself cancelled"
                assert finite_errors == []
        finally:
            storage.allow_first_close.set()
            await _retire_bare_agent_dispatcher(
                harness, *(() if joining is None else (joining,))
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("observer", ["wait_for_shutdown_completion", "shutdown"])
    @pytest.mark.parametrize("continuation_ends", ["running", "cancelled-too"])
    async def test_a_waiter_cancelled_while_joining_the_continuation_raises_its_own_cancellation(
        self, tmp_path, monkeypatch, observer, continuation_ends
    ):
        """A waiter that is cancelled itself while it joins the continuation
        raises its own ``CancelledError`` (#4322), even when a third party
        cancels the continuation at the same moment. It leaves without
        retrying the continuation, which a later join still completes."""
        closes: list[str] = []
        harness = await _bare_agent_whose_dispatcher_release_waits(
            tmp_path, "did:test:continuation-waiter-cancelled",
            _StorageWhoseFirstCloseIsHeld(closes),
        )
        agent = harness.agent
        storage = agent.storage
        joined = _record_joins_of_the_continuation(agent, monkeypatch)
        joining = None
        try:
            continuation = await _cancel_a_shutdown_leaving_its_continuation(
                harness
            )
            harness.allow_release.set()
            await await_within_hang_guard(
                storage.close_entered.wait(),
                step="the continuation's first storage close",
            )
            joining = asyncio.create_task(getattr(agent, observer)())
            await await_within_hang_guard(
                joined.wait(), step=f"the {observer} joining the continuation"
            )

            if continuation_ends == "cancelled-too":
                continuation.cancel("a third party withdraws the continuation")
            joining.cancel("the waiter's own withdrawal")
            with pytest.raises(asyncio.CancelledError) as raised:
                await await_within_hang_guard(
                    joining, step=f"the cancelled {observer}"
                )

            assert raised.value.args == ("the waiter's own withdrawal",)
            # The cancelled waiter did not retry the continuation.
            assert agent._durable_shutdown_continuation is continuation
            if continuation_ends == "running":
                assert not continuation.done()
                assert closes == []
                storage.allow_first_close.set()
                await await_within_hang_guard(
                    agent.wait_for_shutdown_completion(),
                    step="a later join of the running continuation",
                )
                assert closes == ["closed"]
            else:
                assert continuation.cancelled()
                assert closes == ["cancelled"]
                await await_within_hang_guard(
                    agent.wait_for_shutdown_completion(),
                    step="a later join retrying the cancelled continuation",
                )
                assert closes == ["cancelled", "closed"]
        finally:
            storage.allow_first_close.set()
            await _retire_bare_agent_dispatcher(
                harness, *(() if joining is None else (joining,))
            )

    @pytest.mark.asyncio
    async def test_a_storage_close_overrun_in_the_continuation_is_raised_as_its_named_error(
        self, tmp_path
    ):
        """The native close of the storage the continuation closes is held
        past its deadline. The close overruns; the waiter's one retry finds
        the worker still in that native close and fails too. The waiter
        raises ``DurableShutdownContinuationError``, a ``RuntimeError``,
        from the retry's own failure (#4322). A later ``shutdown()`` and a
        lifecycle join raise the same, and once the worker has retired a
        later join closes storage."""
        from kestrel_sovereign.storage.db import SQLiteBackend

        primary = SQLiteBackend(str(tmp_path / "primary.db"))
        await primary.connect()
        connection = primary._ensure_connected()
        worker = aiosqlite_worker(connection)
        entered, release = block_aiosqlite_native_close(connection)
        storage = _StorageClosingABackendOnAHeldClock(primary, connection)
        harness = await _bare_agent_whose_dispatcher_release_waits(
            tmp_path, "did:test:continuation-close-overrun", storage
        )
        agent = harness.agent
        waiter = None
        try:
            await _cancel_a_shutdown_leaving_its_continuation(harness)
            harness.allow_release.set()
            waiter = asyncio.create_task(agent.wait_for_shutdown_completion())
            clock, stages = await await_within_hang_guard(
                storage.held_clock, step="the continuation's storage close"
            )
            await wait_for_thread_event(
                entered, step="the native close holding on its worker"
            )
            await stages.reached(connection, CloseStage.CONNECTION_CLOSE)
            # The close's deadline passes while its native close is held.
            clock.advance(stages.deadlines[connection] - clock.time() + 0.05)
            with pytest.raises(DurableShutdownContinuationError) as raised:
                await await_within_hang_guard(
                    waiter, step="the continuation's waiter"
                )

            overrun, retried = storage.failures
            assert isinstance(
                overrun, sqlite_backend_module.SQLiteCloseOverrunError
            ), overrun
            assert isinstance(
                retried, sqlite_backend_module.SQLiteWorkerNotRetiredError
            ), retried
            assert isinstance(raised.value, RuntimeError)
            assert raised.value.__cause__ is retried
            assert worker.is_alive() and primary.connection_retirement_pending

            # A later shutdown and a lifecycle join see the same, while the
            # worker is still in its native close.
            for later in (
                agent.shutdown,
                lambda: await_agent_shutdown_completion(agent),
            ):
                seen = len(storage.failures)
                with pytest.raises(DurableShutdownContinuationError) as again:
                    await await_within_hang_guard(
                        later(), step="a later observer of the continuation"
                    )
                assert len(storage.failures) > seen
                assert again.value.__cause__ is storage.failures[-1]
                assert isinstance(
                    again.value.__cause__,
                    sqlite_backend_module.SQLiteWorkerNotRetiredError,
                ), again.value.__cause__
            assert worker.is_alive()

            release.set()
            await await_within_hang_guard(
                asyncio.to_thread(worker.join, _HANG_GUARD_SECONDS),
                step="joining the primary connection's worker",
            )
            assert not worker.is_alive()
            failed = len(storage.failures)
            await await_within_hang_guard(
                agent.wait_for_shutdown_completion(),
                step="a join after the worker retired",
            )
            assert len(storage.failures) == failed
            assert not primary.connection_retirement_pending
        finally:
            release.set()
            await _retire_bare_agent_dispatcher(
                harness, *(() if waiter is None else (waiter,))
            )
            if worker.is_alive():
                await await_within_hang_guard(
                    asyncio.to_thread(worker.join, _HANG_GUARD_SECONDS),
                    step="joining the primary connection's worker",
                )

    @pytest.mark.asyncio
    async def test_boot_rollback_retries_owner_release_before_storage_close(
        self, tmp_path
    ):
        """Boot rollback retains its dispatcher until a fail-once release works."""
        from kestrel_sovereign.agent.boot import (
            BootContext,
            BootPhase,
            run_boot_sequence,
        )
        from kestrel_sovereign.signals import (
            OrderedLockManager,
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.storage.db import SQLiteBackend

        agent = KestrelAgent(
            did="did:test:boot-rollback-durable-release",
            storage_path=str(tmp_path / "agent.db"),
        )
        backend = SQLiteBackend(str(tmp_path / "ledger.db"))
        await backend.connect()
        log_store = SignalLogStore(backend)
        await log_store.initialize()
        dispatcher = SignalDispatcher(
            agent=agent,
            registry=SourceRegistry(),
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        await dispatcher.initialize_durable_delivery()
        agent.dispatcher = dispatcher

        release_calls = 0
        original_release = dispatcher._durable_store.release_initial_reservations
        raw_close_calls: list[str] = []

        async def fail_once_release(*args, **kwargs):
            nonlocal release_calls
            release_calls += 1
            if release_calls == 1:
                raise RuntimeError("injected owner-release failure")
            return await original_release(*args, **kwargs)

        class _RawStorage:
            async def close(self):
                raw_close_calls.append("closed")
                await backend.close()

        dispatcher._durable_store.release_initial_reservations = fail_once_release
        agent._raw_storage = _RawStorage()
        agent.storage = object()
        ctx = BootContext()
        states = []

        async def acquire(ctx):
            # These are the actual rollback actions and their real LIFO
            # ordering: storage first, dispatcher second.
            ctx.on_rollback("storage", agent._boot_teardown_storage)
            ctx.on_rollback("signal_dispatcher", agent._boot_teardown_dispatcher)

        async def fail_after_dispatcher(_ctx):
            raise RuntimeError("fail after dispatcher startup")

        try:
            with pytest.raises(RuntimeError, match="fail after dispatcher startup"):
                await run_boot_sequence(
                    [BootPhase("acquire", acquire), BootPhase("fail", fail_after_dispatcher)],
                    ctx,
                    states.append,
                )

            assert release_calls == 2
            assert agent.dispatcher is None
            assert agent._raw_storage is None
            assert raw_close_calls == ["closed"]
            assert backend._connection is None
        finally:
            dispatcher._durable_store.release_initial_reservations = original_release
            if backend._connection is not None:
                await backend.close()

    @pytest.mark.asyncio
    async def test_boot_rollback_keeps_storage_open_beneath_a_fenced_dispatcher(
        self, tmp_path, monkeypatch
    ):
        """A dispatcher fenced by live cognition keeps its handle and storage.

        The real ``shutdown_durable_delivery`` returns ``False`` while a
        retained cognition task still owns its delivery (#3522). Rollback must
        keep the dispatcher handle and leave storage open beneath its live
        owner; the agent-owned continuation closes storage only after the
        owner release, and a later shutdown joins it instead of closing twice.
        """
        from kestrel_sovereign.agent.boot import (
            BootContext,
            BootPhase,
            run_boot_sequence,
        )
        from kestrel_sovereign.signals import (
            OrderedLockManager,
            SignalDispatcher,
            SignalLogStore,
            SourceRegistry,
        )
        from kestrel_sovereign.signals import dispatcher as dispatcher_module
        from kestrel_sovereign.storage.db import SQLiteBackend

        monkeypatch.setattr(
            dispatcher_module, "_DURABLE_COGNITION_CANCELLATION_GRACE", 0.01
        )
        agent = KestrelAgent(
            did="did:test:boot-rollback-fenced-dispatcher",
            storage_path=str(tmp_path / "agent.db"),
        )
        backend = SQLiteBackend(str(tmp_path / "ledger.db"))
        await backend.connect()
        log_store = SignalLogStore(backend)
        await log_store.initialize()
        dispatcher = SignalDispatcher(
            agent=agent,
            registry=SourceRegistry(),
            lock_manager=OrderedLockManager(),
            store=log_store,
        )
        await dispatcher.initialize_durable_delivery()
        agent.dispatcher = dispatcher

        allow_exit = asyncio.Event()

        async def hostile_cognition():
            # Ignores every cancellation until the test lets it settle.
            while True:
                try:
                    await allow_exit.wait()
                    return None
                except asyncio.CancelledError:
                    continue

        cognition = asyncio.create_task(hostile_cognition())
        dispatcher._retain_durable_cognition_task(
            cognition, delivery=SimpleNamespace(delivery_id="fenced-delivery")
        )

        owner_stopped_at_close: list[object] = []

        async def owner_stopped_at():
            row = await backend.fetch_one(
                "SELECT stopped_at FROM durable_signal_runtime_owners "
                "WHERE agent_id = ? AND owner_id = ?",
                (agent.did, dispatcher._durable_delivery_owner),
            )
            return None if row is None else row[0]

        class _RawStorage:
            async def close(self):
                owner_stopped_at_close.append(await owner_stopped_at())
                await backend.close()

        raw = _RawStorage()
        agent._raw_storage = raw
        agent.storage = raw
        # The agent's own custody, as ``initialize()`` passes it, so what the
        # rollback keeps is what the continuation later releases.
        ctx = BootContext(custody=agent._resource_custody())

        async def acquire(ctx):
            ctx.on_rollback("storage", agent._boot_teardown_storage)
            ctx.on_rollback("signal_dispatcher", agent._boot_teardown_dispatcher)

        async def fail_after_dispatcher(_ctx):
            raise RuntimeError("fail after dispatcher startup")

        try:
            with pytest.raises(RuntimeError, match="fail after dispatcher startup"):
                await run_boot_sequence(
                    [
                        BootPhase("acquire", acquire),
                        BootPhase("fail", fail_after_dispatcher),
                    ],
                    ctx,
                    lambda _state: None,
                )

            assert dispatcher.durable_shutdown_owner_fenced is True
            assert agent.dispatcher is dispatcher
            assert agent._raw_storage is raw
            assert owner_stopped_at_close == []
            assert backend._connection is not None
            assert await owner_stopped_at() is None
            assert {"signal_dispatcher", "storage"} <= set(ctx.retained_resources)
            assert {"signal_dispatcher", "storage"} <= set(
                agent._resource_custody().held
            )
            continuation = agent._durable_shutdown_continuation
            assert continuation is not None and not continuation.done()

            allow_exit.set()
            await asyncio.wait_for(agent.wait_for_shutdown_completion(), timeout=10)

            # Storage closed once, and only after the owner was released.
            assert len(owner_stopped_at_close) == 1
            assert owner_stopped_at_close[0] is not None
            assert backend._connection is None

            # A later lifecycle shutdown joins the finished continuation.
            agent.llm_service = None
            agent.task_manager = None
            agent.features = {}
            await asyncio.wait_for(agent.shutdown(), timeout=30)
            assert len(owner_stopped_at_close) == 1
        finally:
            allow_exit.set()
            await asyncio.gather(cognition, return_exceptions=True)
            if backend._connection is not None:
                await backend.close()

    @pytest.mark.asyncio
    async def test_shutdown_bounds_a_hung_feature(self, tmp_path):
        """A feature that never returns from shutdown() is bounded (#2409).

        A single hung feature must not stall the sweep or starve the durable
        cleanup tail — it is abandoned after the per-feature timeout and the
        rest of shutdown (including storage close) still completes.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        hung_started = asyncio.Event()

        async def _never_returns():
            hung_started.set()
            await asyncio.Event().wait()

        hung = MagicMock()
        hung.shutdown = _never_returns
        healthy = AsyncMock()
        healthy.shutdown = AsyncMock()

        agent.features = {"HungFeature": hung, "HealthyFeature": healthy}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_FEATURE_SHUTDOWN_TIMEOUT_S",
            0.05,
        ):
            await agent.shutdown()

        assert hung_started.is_set()
        # The hung feature was abandoned but the sweep and teardown finished.
        healthy.shutdown.assert_called_once()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix_overrun", [False, True])
    async def test_hung_early_feature_does_not_starve_later_feature_or_storage(
        self, tmp_path, prefix_overrun, monkeypatch,
    ):
        """Coherent deadline composition under the production outer wait_for (#2409).

        The CLI/server/AgentManager paths all wrap agent.shutdown() in
        ``asyncio.wait_for(agent.shutdown(), timeout=SHUTDOWN_TIMEOUT)``. If a
        single early feature hangs forever, the per-feature bound must be
        composed against that outer deadline (not a larger fixed per-feature
        timeout) so the hung feature consumes only its fair slice and a LATER
        feature — plus the durable storage close — still run *inside* the
        outer deadline. This is the regression the review asked for: it drives
        shutdown through the real production-style outer wait_for rather than
        awaiting shutdown() directly.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        hung_started = asyncio.Event()
        late_started = asyncio.Event()

        async def _never_returns():
            hung_started.set()
            if prefix_overrun:
                # A bounded, CPU-idle scheduling gap reproduces the CI clock
                # overrun without stress processes or background busy loops.
                # The later fast step must still receive a scheduling turn.
                import time
                time.sleep(0.7)
            await asyncio.Event().wait()

        async def _late_shutdown():
            late_started.set()

        hung = MagicMock()
        hung.shutdown = _never_returns
        late = MagicMock()
        late.shutdown = _late_shutdown

        # Order matters: the hung feature is FIRST so a naive sweep would
        # never reach the late feature within the outer deadline.
        agent.features = {"HungFeature": hung, "LateFeature": late}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        loop = asyncio.get_running_loop()
        actual_call_at = loop.call_at
        previous_factory = loop.get_task_factory()
        admission_ends = []
        def observe_admission(loop, coroutine, **kwargs):
            frame = getattr(coroutine, "cr_frame", None)
            operation = frame.f_locals.get("operation", coroutine) if frame is not None else coroutine
            if prefix_overrun and getattr(operation, "cr_code", None) is _never_returns.__code__:
                import time
                time.sleep(0.35)
                admission_ends.append(loop.time())
            return previous_factory(loop, coroutine, **kwargs) if previous_factory else asyncio.Task(coroutine, loop=loop, **kwargs)
        monkeypatch.setattr(loop, "_task_factory", observe_admission)
        charged = []
        def observe_timeout(when, callback, *args, context=None):
            if getattr(callback, "__name__", "") == "expire_step" and args:
                coroutine = args[0].get_coro()
                frame = getattr(coroutine, "cr_frame", None)
                operation = frame.f_locals.get("operation", coroutine) if frame is not None else coroutine
                if getattr(operation, "cr_code", None) is _never_returns.__code__:
                    charged.append(when)
            return actual_call_at(when, callback, *args, context=context)
        monkeypatch.setattr(loop, "call_at", observe_timeout)

        # Shrink the internal budget so the test is fast, but keep the shape
        # identical to production: the internal budget is composed BELOW the
        # outer wait_for deadline, and each feature fair-divides it.
        outer_deadline = 2.0
        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
            0.6,
        ), patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
            0.2,
        ):
            # Production-style outer wait_for. It must NOT be what saves us —
            # shutdown() must complete on its own well within the deadline.
            await asyncio.wait_for(agent.shutdown(), timeout=outer_deadline)

        assert hung_started.is_set()
        # The hung early feature did not starve the later feature...
        assert late_started.is_set()
        assert len(charged) == 1
        if prefix_overrun:
            assert len(admission_ends) == 1 and charged[0] < admission_ends[0], "Task admission renewed the exhausted shutdown budget"
        # ...nor the durable storage close.
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_agent_shutdown_bounds_isolated_sdk_stop_without_detaching_it(
        self, tmp_path
    ):
        """An isolated stop yields its fair share while retaining its sole handle."""

        agent = KestrelAgent(
            did="did:test:isolated-shutdown-budget",
            storage_path=str(tmp_path / "test.db"),
        )
        stop_started = asyncio.Event()
        release_stop = asyncio.Event()
        late_started = asyncio.Event()

        class SlowSdkFacade:
            async def stop(self):
                stop_started.set()
                await release_stop.wait()

        runtime = InstalledFeatureRuntime(
            class_name="BudgetedIsolatedFeature",
            entry_point="test.feature:BudgetedIsolatedFeature",
            distribution="test-isolated-feature",
            runtime="isolated-venv",
            service="test-service",
        )
        isolated = ProxyFeature(agent, runtime)
        isolated._client = SlowSdkFacade()

        async def late_shutdown():
            late_started.set()

        late = MagicMock()
        late.shutdown = late_shutdown
        agent.features = {"BudgetedIsolatedFeature": isolated, "LateFeature": late}
        agent.llm_service = None
        agent.task_manager = None
        storage = AsyncMock()
        storage.close = AsyncMock()
        agent.storage = storage

        try:
            with patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                0.25,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                0.05,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                0.01,
            ):
                await asyncio.wait_for(agent.shutdown(), timeout=1)

            assert stop_started.is_set()
            assert late_started.is_set()
            assert storage.close.called
            # The agent's fair-share timeout released the sweep, but it did
            # not cancel/detach the SDK stop coroutine after it acquired the
            # facade's only process handle.
            assert isolated._terminal_cleanup_task is not None
            assert not isolated._terminal_cleanup_task.done()
        finally:
            release_stop.set()
            cleanup = isolated._terminal_cleanup_task
            if cleanup is not None:
                await asyncio.wait_for(asyncio.shield(cleanup), timeout=1)
            await isolated.shutdown()

    @pytest.mark.asyncio
    async def test_agent_zero_fair_share_still_owns_isolated_shutdown(self, tmp_path):
        """A spent prefix budget cannot skip terminal isolated cleanup setup."""

        agent = KestrelAgent(
            did="did:test:isolated-zero-shutdown-budget",
            storage_path=str(tmp_path / "test.db"),
        )
        stop_started = asyncio.Event()
        release_stop = asyncio.Event()

        class SlowSdkFacade:
            async def stop(self):
                stop_started.set()
                await release_stop.wait()

        runtime = InstalledFeatureRuntime(
            class_name="ZeroBudgetIsolatedFeature",
            entry_point="test.feature:ZeroBudgetIsolatedFeature",
            distribution="test-isolated-feature",
            runtime="isolated-venv",
            service="test-service",
        )
        isolated = ProxyFeature(agent, runtime)
        isolated._client = SlowSdkFacade()

        async def consume_prefix_budget():
            # A blocking legacy shutdown cannot be preempted by wait_for, so
            # it makes the next fair share exactly zero when it returns.
            time.sleep(0.03)

        budget_consumer = MagicMock()
        budget_consumer.shutdown = consume_prefix_budget
        agent.features = {
            "BudgetConsumer": budget_consumer,
            "ZeroBudgetIsolatedFeature": isolated,
        }
        agent.llm_service = None
        agent.task_manager = None
        storage = AsyncMock()
        storage.close = AsyncMock()
        agent.storage = storage

        try:
            with patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                0.04,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                0.02,
            ), patch(
                "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                0.001,
            ):
                await asyncio.wait_for(agent.shutdown(), timeout=1)

            await asyncio.wait_for(stop_started.wait(), timeout=1)
            assert isolated._terminal_cleanup_task is not None
            assert isolated._traffic_gate.sealed is True
            assert isolated._client is None
            assert storage.close.called
        finally:
            release_stop.set()
            cleanup = isolated._terminal_cleanup_task
            if cleanup is not None:
                await asyncio.wait_for(asyncio.shield(cleanup), timeout=1)
            await isolated.shutdown()

    @pytest.mark.asyncio
    async def test_agent_shutdown_fair_share_owns_hostile_health_probe(self, tmp_path):
        """A stale health probe cannot detach or starve later agent teardown."""

        import kestrel_sovereign.features.isolated_runtime as isolated_runtime

        agent = KestrelAgent(
            did="did:test:isolated-health-shutdown-budget",
            storage_path=str(tmp_path / "test.db"),
        )
        health_started = asyncio.Event()
        release_health = asyncio.Event()
        late_started = asyncio.Event()

        class CancellationResistantHealthFacade:
            async def health(self):
                health_started.set()
                while not release_health.is_set():
                    try:
                        await release_health.wait()
                    except asyncio.CancelledError:
                        pass

            async def stop(self):
                pass

        runtime = InstalledFeatureRuntime(
            class_name="BudgetedHealthFeature",
            entry_point="test.feature:BudgetedHealthFeature",
            distribution="test-isolated-feature",
            runtime="isolated-venv",
            service="test-service",
        )
        isolated = ProxyFeature(agent, runtime)
        isolated._client = CancellationResistantHealthFacade()

        async def late_shutdown():
            late_started.set()

        late = MagicMock()
        late.shutdown = late_shutdown
        agent.features = {"BudgetedHealthFeature": isolated, "LateFeature": late}
        agent.llm_service = None
        agent.task_manager = None
        storage = AsyncMock()
        storage.close = AsyncMock()
        agent.storage = storage

        real_sleep = asyncio.sleep

        async def immediate_sleep(_delay, result=None):
            await real_sleep(0)
            return result

        supervisor = None
        try:
            with patch.object(isolated_runtime.asyncio, "sleep", immediate_sleep):
                supervisor = asyncio.create_task(isolated._supervise())
                isolated._supervision_task = supervisor
                await asyncio.wait_for(health_started.wait(), timeout=1)
                with patch(
                    "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                    0.25,
                ), patch(
                    "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                    0.05,
                ), patch(
                    "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                    0.01,
                ):
                    await asyncio.wait_for(agent.shutdown(), timeout=1)

            assert late_started.is_set()
            assert storage.close.called
            assert isolated._terminal_health_probe_task is not None
            assert not isolated._terminal_health_probe_task.done()
            assert isolated._traffic_gate.sealed is True
        finally:
            release_health.set()
            for _ in range(100):
                if isolated._terminal_health_probe_task is None:
                    break
                await real_sleep(0)
            if supervisor is not None and not supervisor.done():
                supervisor.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await supervisor
            await isolated.shutdown()

    @pytest.mark.asyncio
    async def test_hung_prefix_component_does_not_starve_later_feature(
        self, tmp_path
    ):
        """A hung PREFIX component (heartbeat) cannot starve a later feature (#2409).

        This reproduces the exact blocker the reviewer demonstrated on
        ``4bb9e425``: with a tiny internal budget/reserve, a
        cancellation-cooperative hung *heartbeat* (a prefix op, not a feature)
        followed by a real ``LateFeature`` and MCP/LLM/TaskManager sentinels,
        all wrapped in the production-style outer ``asyncio.wait_for``. The
        old fair-share denominator covered only the feature sweep, so the hung
        heartbeat consumed the whole prefix window and the later feature's
        body never ran (``late_shutdown_calls == 0``). The unified per-op
        budget must give the heartbeat only its fair slice so every later
        sentinel's coroutine BODY actually runs.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        heartbeat_started = asyncio.Event()
        late_started = asyncio.Event()
        mcp_started = asyncio.Event()
        llm_started = asyncio.Event()
        task_mgr_started = asyncio.Event()

        async def _hung_heartbeat():
            heartbeat_started.set()
            # Cancellation-cooperative: an infinite wait that yields to the
            # loop so wait_for's cancellation actually lands.
            await asyncio.Event().wait()

        heartbeat = MagicMock()
        heartbeat.stop = _hung_heartbeat
        agent.heartbeat_runner = heartbeat

        async def _late_shutdown():
            late_started.set()

        late = MagicMock()
        late.shutdown = _late_shutdown

        async def _mcp_shutdown():
            mcp_started.set()

        mcp = MagicMock()
        mcp.shutdown = _mcp_shutdown
        # ``mcp_agent`` is a read-only property backed by features["MCPAgent"];
        # the dedicated MCP block handles it and the sweep skips it.
        agent.features = {"LateFeature": late, "MCPAgent": mcp}

        async def _llm_close():
            llm_started.set()

        llm = MagicMock()
        llm.close = _llm_close
        agent.llm_service = llm

        async def _task_mgr_close():
            task_mgr_started.set()

        task_mgr = MagicMock()
        task_mgr.close = _task_mgr_close
        agent.task_manager = task_mgr

        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
            0.20,
        ), patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
            0.05,
        ), patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
            0.01,
        ):
            await asyncio.wait_for(agent.shutdown(), timeout=5.0)

        assert heartbeat_started.is_set()
        # Every later op's coroutine BODY must have executed — proven by events
        # set from inside the bodies, not by AsyncMock call assertions (a
        # timeout-zero coroutine can be "called" without its body starting).
        assert late_started.is_set(), "later feature body was starved"
        assert mcp_started.is_set(), "MCP shutdown body was starved"
        assert llm_started.is_set(), "LLM close body was starved"
        assert task_mgr_started.is_set(), "TaskManager close body was starved"
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_durable_tail_bounds_cancellation_suppressing_step(
        self, tmp_path
    ):
        """A tail step that suppresses cancellation cannot hang the tail (#2409).

        ``asyncio.wait_for`` cancels once and then waits for completion. If the
        durable tail performed fresh unbounded awaits, a step that swallows
        ``CancelledError`` would make the outer timeout / CLI "forcing exit"
        branch unreachable forever. The tail must ABANDON such a step past its
        guard and continue to the data-critical storage close.
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        storage_started = asyncio.Event()

        async def _suppresses_cancel():
            # Swallow cancellation and keep running forever.
            while True:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    continue

        async def _close_storage():
            storage_started.set()

        # Force the memory step to be the cancellation-suppressing hang.
        agent.memory_system = MagicMock()
        agent.memory_system.shutdown = _suppresses_cancel
        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock(side_effect=_close_storage)
        agent.storage = mock_storage

        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
            0.05,
        ):
            # Must finish well within a generous outer bound despite the
            # suppressing step; the tail's own guard bounds it.
            await asyncio.wait_for(agent.shutdown(), timeout=3.0)

        # Storage close (data-critical) still ran after the hung step was
        # abandoned.
        assert storage_started.is_set()
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_sqlite_storage_close_reserves_worker_deadline_under_short_tail_guard(
        self, tmp_path, monkeypatch
    ):
        """A delayed SQLAlchemy disposal cannot steal SQLite's worker guard.

        This drives the production file-backed agent → privacy wrapper →
        async storage → cached SQLAlchemy factory → SQLite path.  The
        SQLAlchemy pre-close consumes and exceeds its own fair share, but the
        following primary close retains the backend's declared worker-drain
        reservation and leaves no late callback for a closed event loop.
        """
        import math

        import kestrel_sovereign.storage.db.sqlite as sqlite_module
        from kestrel_sovereign.execution_custody import execution_observation_error
        from kestrel_sovereign.kestrel_agent import await_agent_shutdown_completion
        from kestrel_sovereign.storage.sqla import make_session_factory

        release_worker = threading.Event()
        worker_exit_delayed = threading.Event()
        factory_disposal_started = asyncio.Event()
        allow_factory_disposal = asyncio.Event()
        loop = asyncio.get_running_loop()
        prior_handler = loop.get_exception_handler()
        loop_errors = []
        worker = None
        shutdown_task = None
        agent = None
        clock = None
        close_owner = None
        preclose_owner = None
        schedule = contextlib.ExitStack()
        failures = []
        withdrawals = []

        def capture_loop_error(active_loop, context):
            loop_errors.append(context)
            if prior_handler is not None:
                prior_handler(active_loop, context)

        loop.set_exception_handler(capture_loop_error)
        try:
            with delay_aiosqlite_worker_exit(
                release_worker,
                worker_exit_delayed,
                should_delay=lambda candidate: candidate is worker,
            ) as workers, patch(
                "kestrel_sovereign.storage.db.sqlite."
                "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S",
                0.20,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                0.50,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                0.02,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                0.01,
            ):
                raw_storage = AsyncStorage(str(tmp_path / "agent.db"))
                await raw_storage.initialize()
                connection = raw_storage._backend._connection
                assert connection is not None
                worker = aiosqlite_worker(connection)

                # Populate the real file-backed factory cache. Hold its SAME
                # close owner beyond the finite pre-close observer guard,
                # then let it finish; no abandoned observer is a native ACK.
                factory = make_session_factory(raw_storage.db)
                factory_close = factory.close

                async def delayed_factory_close():
                    factory_disposal_started.set()
                    try:
                        await allow_factory_disposal.wait()
                    finally:
                        await factory_close()

                factory.close = delayed_factory_close

                agent = KestrelAgent(did="did:test:sqlite-shutdown")
                agent.features = {}
                agent.llm_service = None
                agent.task_manager = None
                agent.memory_system = None
                agent._sync_service = None
                agent.storage = PrivacyEnforcingStorage(raw_storage, PrivacyMode.NORMAL)

                from kestrel_sovereign import _async_ownership

                original_create = _async_ownership.create_owned_task
                native_closers = []
                primary_admitted = asyncio.Event()

                def observe_native_admission(*args, **kwargs):
                    owner = original_create(*args, **kwargs)
                    if kwargs.get("retirement_resource") is agent.storage:
                        native_closers.append(owner)
                        if len(native_closers) == 2:
                            primary_admitted.set()
                    return owner

                monkeypatch.setattr(_async_ownership, "create_owned_task", observe_native_admission)
                original_close = agent.storage.close
                original_preclose = agent.storage.dispose_cached_sqla_factory

                async def observe_close():
                    nonlocal close_owner
                    close_owner = asyncio.current_task()
                    return await original_close()

                async def observe_preclose():
                    nonlocal preclose_owner
                    preclose_owner = asyncio.current_task()
                    return await original_preclose()

                monkeypatch.setattr(agent.storage, "close", observe_close)
                monkeypatch.setattr(
                    agent.storage, "dispose_cached_sqla_factory", observe_preclose,
                )
                clock = schedule.enter_context(pinned_loop_clock())
                bounded_waits = schedule.enter_context(observe_asyncio_waits())
                stages = schedule.enter_context(observe_bounded_close_stages())
                shutdown_task = asyncio.create_task(agent.shutdown())
                await wait_for_lifecycle_checkpoint(
                    factory_disposal_started.wait(),
                    shutdown_task,
                    description="SQLAlchemy factory disposal started",
                )
                assert native_closers == [preclose_owner], (
                    "Wrapped native pre-close was admitted without its original retirement resource"
                )
                preclose_bounds = [
                    timeout for originals, timeout in bounded_waits
                    if preclose_owner in originals
                ]
                assert len(preclose_bounds) == 1 and preclose_bounds[0] is not None
                # Cross the actual original pre-close guard by one clock ULP,
                # not by waiting for a loaded test continuation to wake up.
                # Keep the native factory owner until that guard has fired.
                crossed = asyncio.Event()
                boundary = math.nextafter(clock.time() + preclose_bounds[0], math.inf)
                barrier = loop.call_at(boundary, crossed.set)
                try:
                    clock.advance(boundary - clock.time())
                    await await_within_hang_guard(
                        crossed.wait(), step="the original pre-close guard expiring",
                    )
                finally:
                    barrier.cancel()
                await await_within_hang_guard(
                    primary_admitted.wait(), step="original native primary close admission",
                )
                assert len(native_closers) == 2
                assert native_closers[0] is preclose_owner and not preclose_owner.done()
                assert preclose_owner in agent._durable_shutdown_tail_tasks
                allow_factory_disposal.set()
                await wait_for_lifecycle_checkpoint(
                    wait_until_aiosqlite_worker_exit_is_delayed(
                        worker_exit_delayed,
                    ),
                    shutdown_task,
                    description="SQLite worker exit was delayed",
                )
                await stages.reached(connection, CloseStage.WORKER_EXIT)
                assert workers == [worker]
                assert not shutdown_task.done()

                close_bounds = [
                    timeout for originals, timeout in bounded_waits
                    if close_owner in originals
                ]
                assert len(close_bounds) == 1 and close_bounds[0] is not None
                # This is the timeout actually passed for this SAME original
                # storage close, not elapsed time or a different tail step.
                minimum = sqlite_module.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S
                assert (
                    close_bounds[0] >= minimum
                    or close_bounds[0] == pytest.approx(minimum)
                ), close_bounds
                assert worker.is_alive()
        except BaseException as failure:  # noqa: BLE001 - preserve the original test/control through every independent native join
            failures.append(failure)
        finally:
            release_worker.set()
            allow_factory_disposal.set()
            try:
                if worker is not None:
                    await await_within_hang_guard(
                        asyncio.to_thread(worker.join, _HANG_GUARD_SECONDS),
                        step="the SAME delayed SQLite worker physically retiring",
                    )
                    assert not worker.is_alive()
            except BaseException as failure:  # noqa: BLE001 - a failed physical join must not skip the remaining original owners
                failures.append(failure)
            try:
                if clock is not None:
                    # Only after the real worker joined, wake its existing
                    # native retirement poll inside the unchanged deadline.
                    clock.advance(sqlite_module._AIOSQLITE_WORKER_SHUTDOWN_POLL_S * 1.1)
                if shutdown_task is not None:
                    await await_within_hang_guard(
                        shutdown_task, step="the original agent shutdown settling",
                    )
            except BaseException as failure:  # noqa: BLE001 - retain the finite shutdown failure without skipping native completion
                failures.append(failure)
            try:
                if agent is not None:
                    await await_within_hang_guard(
                        await_agent_shutdown_completion(
                            agent, withdrawals=withdrawals, finite_errors=failures,
                        ),
                        step="all original agent-native cleanup owners settling",
                    )
            except BaseException as failure:  # noqa: BLE001 - compose every actual cleanup original, never claim a successful native join
                failures.append(failure)
            finally:
                schedule.close()
                loop.set_exception_handler(prior_handler)

        terminal = execution_observation_error(*failures, *withdrawals)
        if terminal is not None:
            raise terminal
        assert worker is not None and not worker.is_alive()
        assert not any(
            "Event loop is closed" in str(context) for context in loop_errors
        )

    @pytest.mark.asyncio
    async def test_feature_shutdown_late_sqla_factory_keeps_both_worker_reservations(
        self, tmp_path
    ):
        """A factory created by feature shutdown cannot steal primary-close time.

        This drives the real file-backed path where the cache is empty when
        ``KestrelAgent.shutdown`` composes its deadline, then a feature lazily
        creates and opens a SQLAlchemy SQLite factory during the prefix.  Both
        the factory worker and the primary worker must terminate before the
        agent reports shutdown complete.
        """
        from sqlalchemy import text

        from kestrel_sovereign.storage.sqla import make_session_factory

        release_worker = threading.Event()
        worker_exit_delayed = threading.Event()
        factory_created = asyncio.Event()
        factory_worker = None
        primary_worker = None
        shutdown_task = None

        raw_storage = AsyncStorage(str(tmp_path / "late-factory-agent.db"))
        await raw_storage.initialize()
        primary_connection = raw_storage._backend._connection
        assert primary_connection is not None
        primary_worker = aiosqlite_worker(primary_connection)

        async def feature_shutdown():
            nonlocal factory_worker
            factory = make_session_factory(raw_storage.db)
            async with factory.read_session() as session:
                await session.execute(text("SELECT 1"))
            factory_worker = aiosqlite_worker(factory._sqlite_connections[0])
            factory_created.set()

        feature = MagicMock()
        feature.shutdown = feature_shutdown
        agent = KestrelAgent(did="did:test:late-sqla-factory")
        agent.features = {"LateSqlaFactoryFeature": feature}
        agent.llm_service = None
        agent.task_manager = None
        agent.memory_system = None
        agent._sync_service = None
        agent.storage = PrivacyEnforcingStorage(raw_storage, PrivacyMode.NORMAL)

        try:
            with delay_aiosqlite_worker_exit(
                release_worker,
                worker_exit_delayed,
                should_delay=lambda candidate: candidate is factory_worker,
            ) as workers, patch(
                "kestrel_sovereign.storage.db.sqlite."
                "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S",
                1.0,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
                3.0,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
                0.02,
            ), patch(
                "kestrel_sovereign.kestrel_agent."
                "KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
                0.01,
            ), patch.object(
                agent, "_run_durable_shutdown_tail",
                wraps=agent._run_durable_shutdown_tail,
            ) as tail:
                # Healthy worker scheduling is not a 130ms performance
                # contract. Measure the composed reservations directly while
                # retaining native blocked-worker and physical-join probes.
                shutdown_task = asyncio.create_task(agent.shutdown())
                await wait_for_lifecycle_checkpoint(
                    factory_created.wait(),
                    shutdown_task,
                    description="late SQLAlchemy factory was created",
                )
                await wait_for_lifecycle_checkpoint(
                    wait_until_aiosqlite_worker_exit_is_delayed(
                        worker_exit_delayed,
                    ),
                    shutdown_task,
                    description="late SQLAlchemy worker exit was delayed",
                )
                assert factory_worker is not None
                assert workers == [factory_worker]
                assert factory_worker.is_alive()
                assert primary_worker.is_alive()
                assert not shutdown_task.done()

                # The tail is waiting in the late-created factory's own
                # reservation, not reporting a false success or abandoning
                # the primary backend's subsequent worker close.
                await asyncio.sleep(0.03)
                assert not shutdown_task.done()
                assert tail.call_args.kwargs["storage_close_timeout"] >= 1.0
                assert tail.call_args.kwargs["storage_preclose_timeout"] >= 1.0
                assert tail.call_args.args[0] >= (
                    tail.call_args.kwargs["storage_close_timeout"]
                    + tail.call_args.kwargs["storage_preclose_timeout"]
                )

                release_worker.set()
                await asyncio.wait_for(shutdown_task, timeout=4.0)
                assert not factory_worker.is_alive()
                assert not primary_worker.is_alive()
        finally:
            release_worker.set()
            if shutdown_task is not None and not shutdown_task.done():
                await asyncio.wait_for(shutdown_task, timeout=4.0)
            if factory_worker is not None:
                factory_worker.join(timeout=1.0)
            primary_worker.join(timeout=1.0)

        assert not factory_worker.is_alive()
        assert not primary_worker.is_alive()

    @pytest.mark.asyncio
    async def test_durable_tail_never_extends_past_clamped_storage_requirement(
        self, tmp_path
    ):
        """An oversized SQLite requirement uses the live outer remainder.

        A backend may honestly report a worker-drain requirement larger than
        an operator's total shutdown budget.  The resolver gives that tail all
        available time, but execution must not recompute the original larger
        value and silently run beyond the outer deadline.

        The bound is read from the timeout the tail hands ``asyncio.wait`` for
        storage close, not from how long shutdown took: a loaded xdist worker
        can fire the abandoning timer late, but cannot change the timeout the
        tail asked for (#3458).
        """
        budget = 0.50
        agent = KestrelAgent(
            did="did:test:sqlite-requirement-clamp",
            storage_path=str(tmp_path / "agent.db"),
        )
        close_started = asyncio.Event()
        release_close = asyncio.Event()
        close_task = None

        class OversizedCloseStorage:
            # Far past the budget and the hang guard alike: a tail that kept
            # this requirement instead of the clamp could not return within
            # the hang guard either.
            minimum_close_timeout_s = 10.0 * _HANG_GUARD_SECONDS

            async def close(self):
                nonlocal close_task
                close_task = asyncio.current_task()
                close_started.set()
                # Only the test's cleanup releases this, so an unclamped tail
                # unwinds at once instead of holding close for the whole
                # requirement.
                await release_close.wait()

        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        agent.memory_system = None
        agent._sync_service = None
        agent.storage = OversizedCloseStorage()

        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S",
            budget,
        ), patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_DURABLE_RESERVE_S",
            0.02,
        ), patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
            0.01,
        ), observe_asyncio_waits() as bounded_waits:
            shutdown_task = asyncio.create_task(agent.shutdown())
            try:
                await asyncio.wait_for(
                    close_started.wait(), timeout=_HANG_GUARD_SECONDS
                )
                close_bounds = [
                    timeout
                    for aws, timeout in bounded_waits
                    if close_task in aws
                ]
                # The requirement cannot fit, so the resolver hands the tail
                # the whole budget and storage close gets what is left of it,
                # never the requirement it declared.
                assert close_bounds, "storage close was not run under a bound"
                assert max(close_bounds) <= budget, close_bounds

                await asyncio.wait_for(shutdown_task, timeout=_HANG_GUARD_SECONDS)
            finally:
                release_close.set()
                if not shutdown_task.done():
                    await asyncio.wait_for(
                        shutdown_task, timeout=_HANG_GUARD_SECONDS
                    )

    @pytest.mark.asyncio
    async def test_cancellation_during_owed_record_completes_it_and_stops(
        self, tmp_path
    ):
        """Cancellation during the owed-snapshot record: it completes, stop() runs.

        Shutdown uploads no snapshot (#4028); it records the remote snapshot
        as owed. The record is shielded so cancellation neither aborts it nor
        skips the following ``stop()`` (which releases the sync worker), while
        cancellation still propagates out of ``shutdown()`` (#2409).
        """
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        recorded = asyncio.Event()
        stop_called = asyncio.Event()

        async def _slow_record():
            await asyncio.sleep(0.1)
            recorded.set()
            return True

        async def _stop():
            stop_called.set()

        sync = MagicMock()
        sync.is_running = True
        sync.force_snapshot = AsyncMock(
            side_effect=AssertionError("shutdown started a remote snapshot upload")
        )
        sync.record_remote_snapshot_owed = _slow_record
        sync.stop = _stop
        agent._sync_service = sync

        # A feature that cancels the whole shutdown, so cancellation is in
        # flight when the durable tail (and its owed record) runs.
        cancelling = MagicMock()
        cancelling.shutdown = AsyncMock(side_effect=asyncio.CancelledError())
        agent.features = {"Canceller": cancelling}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with pytest.raises(asyncio.CancelledError):
            await agent.shutdown()

        # The record was NOT aborted by the in-flight cancellation...
        assert recorded.is_set()
        # ...no upload started...
        sync.force_snapshot.assert_not_awaited()
        # ...and stop() still ran...
        assert stop_called.is_set()
        # ...and storage still closed...
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_abandoned_tail_step_is_not_reported_as_completed(
        self, tmp_path, caplog
    ):
        """No 'durable cleanup completed' when a tail step was abandoned (#2409)."""
        import logging as _logging

        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db"),
        )

        async def _hangs():
            await asyncio.Event().wait()

        agent.memory_system = MagicMock()
        agent.memory_system.shutdown = _hangs
        agent.features = {}
        agent.llm_service = None
        agent.task_manager = None
        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()
        agent.storage = mock_storage

        with patch(
            "kestrel_sovereign.kestrel_agent.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S",
            0.05,
        ), caplog.at_level(_logging.INFO):
            await asyncio.wait_for(agent.shutdown(), timeout=3.0)

        text = caplog.text
        # The abandoned step must be surfaced as DEGRADED, never "completed".
        assert "DEGRADED" in text
        assert "async shutdown complete." not in text or "DEGRADED" in text
        # Storage still closed despite the degraded step.
        mock_storage.close.assert_called_once()

    def test_resolve_shutdown_budget_clamps_reserve_over_budget(self):
        """reserve >= budget is an explicit, safe clamp (#2409)."""
        from kestrel_sovereign import kestrel_agent as ka

        with patch.object(ka, "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S", 4.0), patch.object(
            ka, "KESTREL_SHUTDOWN_DURABLE_RESERVE_S", 10.0
        ):
            prefix, reserve = ka._resolve_shutdown_budget()

        # Prefix keeps a nonzero majority; reserve clamped to at most half.
        assert prefix > 0
        assert reserve > 0
        assert reserve <= 4.0 / 2.0
        assert abs((prefix + reserve) - 4.0) < 1e-9

    def test_resolve_shutdown_budget_clamps_timeout_over_outer(self):
        """An internal timeout above the production outer deadline is clamped (#2409)."""
        from kestrel_sovereign import kestrel_agent as ka
        from kestrel_sovereign.kestrel_config.constants import SHUTDOWN_TIMEOUT

        with patch.object(
            ka, "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S", float(SHUTDOWN_TIMEOUT) + 100.0
        ), patch.object(ka, "KESTREL_SHUTDOWN_DURABLE_RESERVE_S", 1.0):
            prefix, reserve = ka._resolve_shutdown_budget()

        # Total internal budget never exceeds the outer deadline.
        assert prefix + reserve <= float(SHUTDOWN_TIMEOUT) + 1e-9

    def test_sqlite_close_reservation_preserves_prefix_budget_split(self):
        """One shared SQLite close window must not silently squeeze prefix work."""
        from kestrel_sovereign import kestrel_agent as ka
        from kestrel_sovereign.storage.db import sqlite as sqlite_backend

        backend = sqlite_backend.SQLiteBackend(":memory:")
        with patch.object(
            sqlite_backend, "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S", 1.0
        ), patch.object(
            ka, "KESTREL_AGENT_SHUTDOWN_TIMEOUT_S", 5.0
        ), patch.object(
            ka, "KESTREL_SHUTDOWN_DURABLE_RESERVE_S", 1.0
        ), patch.object(
            ka, "KESTREL_SHUTDOWN_TAIL_MIN_STEP_S", 0.5
        ):
            storage_close = backend.minimum_close_timeout_s
            prefix, reserve = ka._resolve_shutdown_budget(
                storage_close + ka.KESTREL_SHUTDOWN_TAIL_MIN_STEP_S
            )

        # One renewal attempt the close joins (#4040), then one worker
        # shutdown window and its poll interval.
        assert storage_close == pytest.approx(1.11)
        assert (prefix, reserve) == pytest.approx((3.39, 1.61))


# =============================================================================
# Tests for Error Handling
# =============================================================================

class TestErrorHandling:
    """Tests for error handling in various scenarios."""

    @pytest.mark.asyncio
    async def test_shutdown_handles_component_shutdown_exceptions(self, tmp_path):
        """shutdown() continues closing other components if one fails."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        # Mock components where one fails
        mock_llm = AsyncMock()
        mock_llm.close.side_effect = RuntimeError("LLM close failed")
        agent.llm_service = mock_llm

        mock_storage = AsyncMock()
        mock_storage.close = AsyncMock()  # This should still be called
        agent.storage = mock_storage

        agent.features = {}
        agent.task_manager = None

        # Should not crash
        await agent.shutdown()

        # Storage close should still have been attempted
        mock_storage.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_emit_event_logs_listener_exception(self, tmp_path):
        """emit_event() logs exception from failing listener."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        async def failing_listener(event_type, data):
            raise ValueError("Listener failed")

        agent.add_event_listener(failing_listener)

        # Should not crash - exception is caught and logged at warning level
        with patch('logging.warning') as mock_log:
            await agent.emit_event("test_event", {"data": "value"})

            # Verify warning was logged
            assert mock_log.called
            # Verify the exception message was logged
            call_args = str(mock_log.call_args)
            assert "Listener failed" in call_args or "Failed to emit event" in call_args


# =============================================================================
# Tests for initialize() - Side Effects
# =============================================================================

class TestInitialize:
    """Tests for async initialize() method."""

    @pytest.mark.asyncio
    async def test_initialize_creates_storage(self, tmp_path):
        """initialize() creates and initializes storage."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        with patch('kestrel_sovereign.kestrel_agent.AsyncStorage') as MockStorage:
            with patch('kestrel_sovereign.kestrel_agent.discover_features', return_value=[]), \
                 patch('kestrel_sovereign.kestrel_agent.verify_mandatory_feature_set'):
                with patch('kestrel_sovereign.kestrel_agent.MemorySystem') as MockMemorySystem:
                    with patch('kestrel_sovereign.kestrel_agent.TaskManager') as MockTaskManager:
                        mock_storage_instance = AsyncMock()
                        mock_storage_instance.initialize = AsyncMock()
                        mock_storage_instance.get_node = AsyncMock(return_value=None)
                        mock_storage_instance.add_node = AsyncMock()
                        mock_storage_instance.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                        mock_storage_instance.db = MagicMock()
                        mock_storage_instance._backend = _durable_backend_double()
                        MockStorage.return_value = mock_storage_instance

                        mock_memory_system = AsyncMock()
                        mock_memory_system.initialize = AsyncMock()
                        mock_memory_system.retriever = MagicMock()
                        mock_memory_system.consolidator = MagicMock()
                        MockMemorySystem.return_value = mock_memory_system

                        mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                        MockTaskManager.from_backend.return_value = mock_task_manager

                        await agent.initialize()

                        # Verify storage was created and initialized
                        assert agent._raw_storage is not None
                        assert agent.storage is not None
                        mock_storage_instance.initialize.assert_called_once()
                        # Live turns and history replay must fill one template.
                        assert agent.user_prompt_template == user_prompt_template()
                        await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_initialize_wires_observability_store_into_llm_service(self, tmp_path):
        """initialize() attaches the observability store to the LLMService (#2236).

        Without this attach, LLMService._log_llm_call is a silent no-op and
        the LLM Calls panel only shows rows from features that log directly
        to the store (e.g. per-turn reflection) — never real chat calls."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        with patch('kestrel_sovereign.kestrel_agent.AsyncStorage') as MockStorage:
            with patch('kestrel_sovereign.kestrel_agent.discover_features', return_value=[]), \
                 patch('kestrel_sovereign.kestrel_agent.verify_mandatory_feature_set'):
                with patch('kestrel_sovereign.kestrel_agent.MemorySystem') as MockMemorySystem:
                    with patch('kestrel_sovereign.kestrel_agent.TaskManager') as MockTaskManager:
                        mock_storage_instance = AsyncMock()
                        mock_storage_instance.initialize = AsyncMock()
                        mock_storage_instance.get_node = AsyncMock(return_value=None)
                        mock_storage_instance.add_node = AsyncMock()
                        mock_storage_instance.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                        mock_storage_instance.db = MagicMock()
                        mock_storage_instance._backend = _durable_backend_double()
                        MockStorage.return_value = mock_storage_instance

                        mock_memory_system = AsyncMock()
                        mock_memory_system.initialize = AsyncMock()
                        mock_memory_system.retriever = MagicMock()
                        mock_memory_system.consolidator = MagicMock()
                        MockMemorySystem.return_value = mock_memory_system

                        mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                        MockTaskManager.from_backend.return_value = mock_task_manager

                        await agent.initialize()

                        assert agent.observability_store is not None
                        assert agent.llm_service._observability_store is agent.observability_store
                        await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_initialize_creates_memory_system(self, tmp_path):
        """initialize() creates memory_system."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        with patch('kestrel_sovereign.kestrel_agent.AsyncStorage') as MockStorage:
            with patch('kestrel_sovereign.kestrel_agent.discover_features', return_value=[]), \
                 patch('kestrel_sovereign.kestrel_agent.verify_mandatory_feature_set'):
                with patch('kestrel_sovereign.kestrel_agent.MemorySystem') as MockMemorySystem:
                    with patch('kestrel_sovereign.kestrel_agent.TaskManager') as MockTaskManager:
                        mock_storage = AsyncMock()
                        mock_storage.initialize = AsyncMock()
                        mock_storage.get_node = AsyncMock(return_value=None)
                        mock_storage.add_node = AsyncMock()
                        mock_storage.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                        mock_storage.db = MagicMock()
                        mock_storage._backend = _durable_backend_double()
                        MockStorage.return_value = mock_storage

                        mock_memory_system = AsyncMock()
                        mock_memory_system.initialize = AsyncMock()
                        mock_memory_system.retriever = MagicMock()
                        mock_memory_system.consolidator = MagicMock()
                        MockMemorySystem.return_value = mock_memory_system

                        mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                        MockTaskManager.from_backend.return_value = mock_task_manager

                        await agent.initialize()

                        # Verify memory system created and initialized
                        assert agent.memory_system is not None
                        mock_memory_system.initialize.assert_called_once()
                        await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_initialize_creates_agent_node_if_missing(self, tmp_path):
        """initialize() creates agent node in storage if it doesn't exist."""
        agent = KestrelAgent(
            did="did:test:agent123",
            storage_path=str(tmp_path / "test.db")
        )

        with patch('kestrel_sovereign.kestrel_agent.AsyncStorage') as MockStorage:
            with patch('kestrel_sovereign.kestrel_agent.discover_features', return_value=[]), \
                 patch('kestrel_sovereign.kestrel_agent.verify_mandatory_feature_set'):
                with patch('kestrel_sovereign.kestrel_agent.MemorySystem') as MockMemorySystem:
                    with patch('kestrel_sovereign.kestrel_agent.TaskManager') as MockTaskManager:
                        mock_storage = AsyncMock()
                        mock_storage.initialize = AsyncMock()
                        mock_storage.get_node = AsyncMock(return_value=None)  # No existing node
                        mock_storage.add_node = AsyncMock()
                        mock_storage.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                        mock_storage.db = MagicMock()
                        mock_storage._backend = _durable_backend_double()
                        MockStorage.return_value = mock_storage

                        mock_memory_system = AsyncMock()
                        mock_memory_system.initialize = AsyncMock()
                        mock_memory_system.retriever = MagicMock()
                        mock_memory_system.consolidator = MagicMock()
                        MockMemorySystem.return_value = mock_memory_system

                        mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                        MockTaskManager.from_backend.return_value = mock_task_manager

                        await agent.initialize()

                        # New roots are compare-created, never whole-row upserted.
                        mock_storage.add_node.assert_not_awaited()
                        mock_storage.compare_and_swap_node.assert_awaited_once()
                        args = mock_storage.compare_and_swap_node.await_args.args
                        assert args[:2] == ("did:test:agent123", None)
                        call_args = args[2]
                        assert call_args.node_id == "did:test:agent123"
                        assert call_args.node_type == "agent"
                        await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_initialize_registers_features(self, tmp_path):
        """initialize() registers discovered features."""
        agent = KestrelAgent(
            did="did:test:123",
            storage_path=str(tmp_path / "test.db")
        )

        mock_feature = MagicMock()
        mock_feature.name = "TestFeature"
        mock_feature.initialize = AsyncMock()
        mock_feature.on_enable = AsyncMock()
        mock_feature.post_all_features_loaded = AsyncMock()
        mock_feature.get_hooks.return_value = []
        mock_feature.get_tools.return_value = []
        mock_feature.get_agent_card.return_value = MagicMock(name="TestFeature", skills=[])
        mandatory_features = [
            _mandatory_feature_double(name)
            for name in sorted(MANDATORY_FEATURES)
        ]
        for feature in mandatory_features:
            feature.agent = agent

        with patch('kestrel_sovereign.kestrel_agent.AsyncStorage') as MockStorage:
            with patch(
                'kestrel_sovereign.kestrel_agent.discover_features',
                return_value=[*mandatory_features, mock_feature],
            ):
                with patch('kestrel_sovereign.kestrel_agent.MemorySystem') as MockMemorySystem:
                    with patch('kestrel_sovereign.kestrel_agent.TaskManager') as MockTaskManager:
                        mock_storage = AsyncMock()
                        mock_storage.initialize = AsyncMock()
                        mock_storage.get_node = AsyncMock(return_value=None)
                        mock_storage.add_node = AsyncMock()
                        mock_storage.compare_and_swap_node = AsyncMock(return_value=NodeSwapResult.SWAPPED)
                        mock_storage.db = MagicMock()
                        mock_storage._backend = _durable_backend_double()
                        MockStorage.return_value = mock_storage

                        mock_memory_system = AsyncMock()
                        mock_memory_system.initialize = AsyncMock()
                        mock_memory_system.retriever = MagicMock()
                        mock_memory_system.consolidator = MagicMock()
                        MockMemorySystem.return_value = mock_memory_system

                        mock_task_manager = _native_boot_task_manager_double(MockStorage.return_value._backend)
                        MockTaskManager.from_backend.return_value = mock_task_manager

                        await agent.initialize()

                        # Verify feature was registered
                        assert "TestFeature" in agent.features
                        assert agent.features["TestFeature"] is mock_feature
                        mock_feature.initialize.assert_called_once()
                        await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_core_feature_failure_never_imports_isolated_runtime(
        self,
        monkeypatch,
    ):
        """The real optional-core failure path has no isolated dependency."""

        agent = KestrelAgent(did="did:test:core-registration")
        module_name = "kestrel_sovereign.features.isolated_runtime"
        # This test module imports ProxyFeature for separate hosted tests. Make
        # the production classifier face a genuinely absent optional module,
        # then drive a real Feature.initialize failure through _register_feature
        # rather than mocking the exact seam under test.
        monkeypatch.delitem(sys.modules, module_name, raising=False)

        class OrdinaryCoreFeature(Feature):
            @property
            def tool_description(self):
                return "ordinary core test feature"

            async def initialize(self):
                raise RuntimeError("ordinary core initialization failed")

        feature = OrdinaryCoreFeature(agent)
        real_import = __import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == module_name:
                raise AssertionError("core registration imported isolated runtime")
            return real_import(name, globals, locals, fromlist, level)

        with patch(
            "builtins.__import__",
            side_effect=guarded_import,
        ):
            with pytest.raises(
                RuntimeError,
                match="ordinary core initialization failed",
            ):
                await agent._register_startup_feature(feature)

        assert module_name not in sys.modules
        assert feature.name not in agent.features

    @pytest.mark.asyncio
    async def test_hosted_boot_quarantines_late_optional_environment_config(
        self,
        caplog,
        monkeypatch,
        tmp_path,
    ):
        """A post-discovery env mutation cannot take down mandatory features."""

        agent = KestrelAgent(
            did="did:test:late-hosted-feature-config",
            storage_path=str(tmp_path / "agent" / "test.db"),
            isolated_runtime_root=tmp_path / "hosted-runtime",
            isolated_runtime_namespace="tenant/agent",
            isolated_runtime_hosted=True,
        )
        runtime = InstalledFeatureRuntime(
            class_name="LateScopedConfigFeature",
            entry_point="test.feature:LateScopedConfigFeature",
            distribution="late-scoped-config-feature",
            runtime="isolated-venv",
            service="late-scoped-config-service",
        )
        bin_key = "KESTREL_FEATURE_LATESCOPEDCONFIGFEATURE_BIN"
        unsafe_key = "KESTREL_FEATURE_LATESCOPEDCONFIGFEATURE_TOKEN"
        monkeypatch.setenv(bin_key, "/usr/bin/true")
        client_factory = MagicMock(
            side_effect=AssertionError("quarantined child must not start")
        )
        optional = ProxyFeature(
            agent,
            runtime,
            client_factory=client_factory,
        )
        # Construction validated the then-safe environment. Mutating it now
        # exercises the second validation inside _isolated_child_env during
        # initialize, closing the discovery-to-start TOCTOU window.
        secret = "late-process-wide-secret"
        monkeypatch.setenv(unsafe_key, secret)
        mandatory_features = [
            _mandatory_feature_double(name)
            for name in sorted(MANDATORY_FEATURES)
        ]
        for feature in mandatory_features:
            feature.agent = agent

        try:
            with caplog.at_level("ERROR"):
                await _initialize_with_features(
                    agent,
                    [*mandatory_features, optional],
                )

            assert set(MANDATORY_FEATURES).issubset(agent.features)
            assert optional.name not in agent.features
            assert optional._client is None
            client_factory.assert_not_called()
            assert "Optional isolated feature 'LateScopedConfigFeature'" in caplog.text
            assert unsafe_key in caplog.text
            assert "unsafe process-wide environment keys" in caplog.text
            assert "persisted per-agent feature configuration" in caplog.text
            assert "runtime could not be prepared" not in caplog.text
            assert secret not in caplog.text
            rejections = agent.rejected_feature_contributions
            assert [item.feature_name for item in rejections] == [optional.name]
            assert unsafe_key in rejections[0].reason
            from kestrel_sovereign.server import _with_contribution_rejections

            health = _with_contribution_rejections(
                agent,
                {"status": "healthy", "checks": {}},
            )
            assert health["status"] == "degraded"
            assert health["features_not_loaded"] == [
                {
                    "feature": optional.name,
                    "reason": rejections[0].reason,
                }
            ]
        finally:
            await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    async def test_hosted_boot_quarantines_operational_child_start_failure(
        self,
        caplog,
        monkeypatch,
        tmp_path,
    ):
        """An optional subprocess failure degrades health, not agent identity."""

        agent = KestrelAgent(
            did="did:test:optional-child-start",
            storage_path=str(tmp_path / "agent" / "test.db"),
            isolated_runtime_root=tmp_path / "hosted-runtime",
            isolated_runtime_namespace="tenant/agent",
            isolated_runtime_hosted=True,
        )
        runtime = InstalledFeatureRuntime(
            class_name="StartFailureFeature",
            entry_point="test.feature:StartFailureFeature",
            distribution="start-failure-feature",
            runtime="isolated-venv",
            service="start-failure-service",
        )
        monkeypatch.setenv(
            "KESTREL_FEATURE_STARTFAILUREFEATURE_BIN",
            "/usr/bin/true",
        )

        class FailingClient:
            async def start(self):
                raise RuntimeError("third-party-secret-start-detail")

            async def stop(self):
                return None

        def client_factory(command, *, env, cwd, **_kwargs):
            assert env is not None
            assert cwd is not None
            return FailingClient()

        optional = ProxyFeature(
            agent,
            runtime,
            client_factory=client_factory,
        )
        mandatory_features = [
            _mandatory_feature_double(name)
            for name in sorted(MANDATORY_FEATURES)
        ]
        for feature in mandatory_features:
            feature.agent = agent

        try:
            with caplog.at_level("ERROR"):
                await _initialize_with_features(
                    agent,
                    [*mandatory_features, optional],
                )

            assert set(MANDATORY_FEATURES).issubset(agent.features)
            assert optional.name not in agent.features
            assert [
                item.feature_name
                for item in agent.rejected_feature_contributions
            ] == [optional.name]
            assert "agent-scoped runtime could not be prepared" in caplog.text
            assert "third-party-secret-start-detail" not in caplog.text
        finally:
            await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_mandatory_initialize_failure_is_typed_and_sanitized(
        self, feature_name
    ):
        agent = KestrelAgent(did="did:test:mandatory-init")
        feature = _mandatory_feature_double(
            feature_name,
            fail_stage="initialization",
        )

        with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
            await agent._register_feature(feature)

        error = exc_info.value
        assert error.feature_name == feature_name
        assert error.stage == "initialization"
        assert "secret-init-detail" not in str(error)
        assert "secret-init-detail" in str(error.__cause__)
        assert feature_name not in agent.features

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_mandatory_enable_failure_is_typed_and_sanitized(
        self, feature_name
    ):
        agent = KestrelAgent(did="did:test:mandatory-enable")
        feature = _mandatory_feature_double(
            feature_name,
            fail_stage="enablement",
        )

        with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
            await agent._register_feature(feature)

        error = exc_info.value
        assert error.feature_name == feature_name
        assert error.stage == "enablement"
        assert "secret-enable-detail" not in str(error)
        assert "secret-enable-detail" in str(error.__cause__)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    @pytest.mark.parametrize(
        ("fail_stage", "expected_problem", "secret"),
        [
            (
                "hook registration",
                "could not register its hooks",
                "secret-hook-detail",
            ),
            (
                "tool registration",
                "could not register its tools",
                "secret-tool-detail",
            ),
        ],
    )
    async def test_mandatory_registration_failure_is_typed_and_sanitized(
        self,
        feature_name,
        fail_stage,
        expected_problem,
        secret,
    ):
        agent = KestrelAgent(did="did:test:mandatory-registration")
        feature = _mandatory_feature_double(
            feature_name,
            fail_stage=fail_stage,
        )

        with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
            await agent._register_feature(feature)

        error = exc_info.value
        assert error.feature_name == feature_name
        assert error.stage == "registration"
        assert error.problem == expected_problem
        assert secret not in str(error)
        assert secret in str(error.__cause__)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_mandatory_post_load_failure_is_typed_and_sanitized(
        self,
        feature_name,
        tmp_path,
    ):
        agent = KestrelAgent(
            did="did:test:mandatory-post-load",
            storage_path=str(tmp_path / "test.db"),
        )
        mandatory_features = [
            _mandatory_feature_double(
                name,
                fail_stage=(
                    "post-load wiring" if name == feature_name else None
                ),
            )
            for name in sorted(MANDATORY_FEATURES)
        ]
        for feature in mandatory_features:
            feature.agent = agent

        try:
            with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
                await _initialize_with_features(agent, mandatory_features)

            error = exc_info.value
            assert error.feature_name == feature_name
            assert error.stage == "post-load wiring"
            assert error.problem == "could not finish cross-feature wiring"
            assert "secret-post-load-detail" not in str(error)
            assert "secret-post-load-detail" in str(error.__cause__)
        finally:
            await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_agent_readiness_rejects_noncanonical_registration_key(
        self,
        feature_name,
        tmp_path,
    ):
        agent = KestrelAgent(
            did="did:test:mandatory-registration-set",
            storage_path=str(tmp_path / "test.db"),
        )
        mandatory_features = [
            _mandatory_feature_double(name)
            for name in sorted(MANDATORY_FEATURES)
        ]
        for feature in mandatory_features:
            feature.agent = agent
            if type(feature).__name__ == feature_name:
                feature.name = f"Renamed{feature_name}"

        try:
            with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
                await _initialize_with_features(agent, mandatory_features)

            error = exc_info.value
            assert error.feature_name == feature_name
            assert error.stage == "agent readiness"
            assert error.problem == "has a non-canonical runtime name"
        finally:
            await _shutdown_feature_init_test_agent(agent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_mandatory_feature_cannot_be_disabled_at_runtime(
        self, feature_name
    ):
        agent = KestrelAgent(did="did:test:mandatory-runtime")
        feature = _mandatory_feature_double(feature_name)
        feature.on_disable = AsyncMock()
        feature.shutdown = AsyncMock()
        agent.features = {feature_name: feature}

        with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
            await agent._disable_feature(feature_name)

        assert exc_info.value.feature_name == feature_name
        assert agent.features == {feature_name: feature}
        feature.on_disable.assert_not_awaited()
        feature.shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feature_name", sorted(MANDATORY_FEATURES))
    async def test_mandatory_feature_cannot_persist_disabled_delta(
        self, feature_name
    ):
        agent = KestrelAgent(did="did:test:mandatory-delta")
        store = AsyncMock()
        agent._feature_enablement_store = store

        with pytest.raises(MandatoryFeatureReadinessError) as exc_info:
            await agent.persist_feature_enablement(
                "feature",
                feature_name,
                "disabled",
                actor="test",
            )

        assert exc_info.value.feature_name == feature_name
        store.set_state.assert_not_awaited()


# =============================================================================
# Tests for injectable PayerPolicy + host db (#1649, multi-tenant embedding)
# =============================================================================

class TestPayerPolicyInjection:
    """A host can inject PayerPolicy + host_db instead of reading them off disk."""

    def test_injected_policy_overrides_toml(self):
        """payer_policy injected → _resolve_payer_policy returns it, no toml."""
        sentinel = object()
        agent = KestrelAgent(did="did:test:inject-policy", payer_policy=sentinel)
        assert agent._resolve_payer_policy() is sentinel

    def test_no_policy_falls_back_to_toml_default(self):
        """No injection → loads the toml policy (host_env default sans kestrel.toml)."""
        from kestrel_sdk.payer_policy import PayerPolicy

        agent = KestrelAgent(did="did:test:fallback-policy")
        assert isinstance(agent._resolve_payer_policy(), PayerPolicy)

    @pytest.mark.asyncio
    async def test_injected_host_db_overrides_disk(self):
        """host_db injected → _resolve_host_db returns it, no on-disk lookup."""
        sentinel = object()
        agent = KestrelAgent(did="did:test:inject-hostdb", host_db=sentinel)
        assert await agent._resolve_host_db() is sentinel

    @pytest.mark.asyncio
    async def test_no_host_db_returns_none_without_host_file(self):
        """No injection + no on-disk host.db → None (resolver falls back to agent db)."""
        agent = KestrelAgent(did="did:test:no-hostdb", storage_path=None)
        assert await agent._resolve_host_db() is None


class TestInvocationContextThreading:
    """#2614 — invocation_context threading through the agent layer.

    The precedence rule under test (from resolve_turn_invocation_context):
      1. explicit ``invocation_context`` wins;
      2. else fall back to ``LLMService.set_observability_context`` ambient;
      3. explicit ``session_id`` fills an empty session slot either way.
    """

    def _fresh_service(self):
        """Real LLMService with the resolver + ambient state; no network."""
        return LLMService.__new__(LLMService)

    def _init_service_state(self, svc):
        # __new__ skips __init__, so hand-initialize the pieces the resolver
        # touches. Nothing else about the service is exercised here.
        from kestrel_sovereign.llm.invocation_context import (
            LLMInvocationContextState,
        )
        svc._invocation_context_state = LLMInvocationContextState()
        svc._metering_callback = None
        svc._metering_callback_accepts_cost = False

    def test_explicit_context_wins_over_ambient(self):
        svc = self._fresh_service()
        self._init_service_state(svc)
        svc.set_observability_context(companion_id="C_amb", user_id="U_amb")

        explicit = LLMInvocationContext(companion_id="C_new", user_id="U_new")
        resolved = resolve_turn_invocation_context(svc, explicit, session_id=None)

        assert resolved.companion_id == "C_new"
        assert resolved.user_id == "U_new"

    def test_none_falls_back_to_ambient(self):
        svc = self._fresh_service()
        self._init_service_state(svc)
        svc.set_observability_context(companion_id="C_amb", user_id="U_amb")

        resolved = resolve_turn_invocation_context(svc, None, session_id=None)

        assert resolved.companion_id == "C_amb"
        assert resolved.user_id == "U_amb"

    def test_explicit_session_id_fills_empty_slot(self):
        svc = self._fresh_service()
        self._init_service_state(svc)

        explicit = LLMInvocationContext(companion_id="C", user_id="U")
        resolved = resolve_turn_invocation_context(svc, explicit, session_id="S")

        assert resolved.session_id == "S"
        assert resolved.companion_id == "C"
        assert resolved.user_id == "U"

    def test_agent_arg_session_id_wins_over_context_session_id(self):
        """The agent-argument ``session_id`` is authoritative when present.

        Documents the pre-existing resolver contract: ``session_id`` kwarg is
        placed FIRST in ``_first_defined(...)``, so it wins over any
        ``context.session_id`` the caller also supplied. Callers who want the
        context's session to survive must pass ``session_id=None`` to the
        agent entry point.
        """
        svc = self._fresh_service()
        self._init_service_state(svc)

        explicit = LLMInvocationContext(
            session_id="from_context", companion_id="C", user_id="U",
        )
        resolved = resolve_turn_invocation_context(
            svc, explicit, session_id="from_agent_arg",
        )

        assert resolved.session_id == "from_agent_arg"

    def test_minimal_service_double_still_resolves(self):
        """A test double without ``_resolve_invocation_context`` still works.

        Guards the fallback branch in resolve_turn_invocation_context so a
        stripped-down service (used by other unit tests) doesn't blow up.
        """
        double = SimpleNamespace()  # no _resolve_invocation_context attr
        explicit = LLMInvocationContext(companion_id="C", user_id="U")
        resolved = resolve_turn_invocation_context(double, explicit, session_id="S")

        assert resolved.session_id == "S"
        assert resolved.companion_id == "C"
        assert resolved.user_id == "U"

    def test_ambient_wins_over_no_context_no_session_id(self):
        """No explicit context, no session_id → resolver returns ambient as-is."""
        svc = self._fresh_service()
        self._init_service_state(svc)
        svc.set_observability_context(
            session_id="S_amb", companion_id="C_amb", user_id="U_amb",
        )

        resolved = resolve_turn_invocation_context(svc, None, session_id=None)

        assert resolved.session_id == "S_amb"
        assert resolved.companion_id == "C_amb"
        assert resolved.user_id == "U_amb"


class TestInvocationContextEndToEndThreading:
    """#2614 — end-to-end: explicit invocation_context reaches EVERY LLM call.

    Codex round-1 P0: talon's initial cut only wired the first LLM call.
    The tool-loop continuation, streaming-continuation, and repair paths
    all lost the context — metering silently no-op'd for callers on the
    modern (explicit-context) path because there was no ambient fallback.

    These tests spy on ``LLMService.generate_with_messages`` /
    ``stream_with_tool_detection`` invocation_context kwarg across every
    call in a turn.
    """

    def test_orchestrator_response_threads_context_into_continuation(
        self,
    ):
        """Tool-loop continuation must receive the same explicit context."""
        import asyncio as _asyncio
        from kestrel_sovereign.llm.adapter import LLMResponse

        seen_contexts = []

        class _StubService:
            async def generate_with_messages(self, **kwargs):
                seen_contexts.append(kwargs.get("invocation_context"))
                # Return a terminal string so the loop exits after one call.
                return "final answer"

        agent = KestrelAgent.__new__(KestrelAgent)
        agent.llm_service = _StubService()
        agent._make_inline_tool_executor = lambda sid, watchdog=None: None
        agent._visible_features_by_tool_name = lambda: {}
        agent._visible_known_tool_names = lambda: set()
        agent._known_tool_names = lambda: set()
        agent._execute_tool_batch = _AsyncMockCallable()
        agent._build_all_tools = lambda: []
        agent._prune_orchestrator_messages = lambda m, t, **_kw: m

        # A single tool_calls-carrying response that triggers ONE continuation.
        tc = MagicMock(id="tc1", name="dummy_tool", arguments={})
        first_response = LLMResponse(content=None, tool_calls=[tc])

        explicit_ctx = LLMInvocationContext(companion_id="C", user_id="U")
        _asyncio.run(agent._handle_orchestrator_response(
            response=first_response,
            feature_tools=[],
            system_prompt="sys",
            force_local_only=False,
            effective_model="test-model",
            max_iterations=2,
            user_message="hi",
            session_id="S",
            invocation_context=explicit_ctx,
        ))

        assert seen_contexts, "continuation call was never made"
        assert seen_contexts[0] is explicit_ctx, (
            "continuation LLM call lost the explicit invocation_context"
        )

    def test_process_input_accepts_positional_model_override(self):
        """Backwards-compat: positional model_override must still work.

        Codex round-1 P1: talon's initial cut used ``*, invocation_context``
        which broke ``agent.process_input(\"hi\", \"gpt-4\", \"session\")``.
        """
        import inspect as _inspect
        sig = _inspect.signature(KestrelAgent.process_input)
        params = list(sig.parameters.values())
        # user_input, model_override must both be positional (POSITIONAL_OR_KEYWORD)
        assert params[1].name == "user_input"
        assert params[1].kind == _inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params[2].name == "model_override"
        assert params[2].kind == _inspect.Parameter.POSITIONAL_OR_KEYWORD
        # invocation_context lives at the end as an optional kwarg
        ctx_param = sig.parameters.get("invocation_context")
        assert ctx_param is not None
        assert ctx_param.default is None

    def test_process_input_streaming_accepts_positional_model_override(self):
        """Same backwards-compat cover for the streaming entry point."""
        import inspect as _inspect
        sig = _inspect.signature(StreamingMixin.process_input_streaming)
        params = list(sig.parameters.values())
        assert params[1].name == "user_input"
        assert params[1].kind == _inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params[2].name == "model_override"
        assert params[2].kind == _inspect.Parameter.POSITIONAL_OR_KEYWORD
        ctx_param = sig.parameters.get("invocation_context")
        assert ctx_param is not None
        assert ctx_param.default is None


class _AsyncMockCallable:
    """Trivial async no-op used to stub agent hooks in end-to-end tests."""
    def __init__(self):
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
