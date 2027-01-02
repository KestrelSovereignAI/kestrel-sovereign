"""
Unit Tests for the Heartbeat Feature (#151).

Tests:
- Individual health check functions (database, LLM, memory, disk, context)
- HealthFeature lifecycle (initialize, shutdown)
- health_check tool runs all checks and persists results
- health_history tool returns history and uptime
- health_interval tool changes the interval
- Overall status derivation (healthy, degraded, unhealthy)
- Background loop start/stop
- Graceful handling of missing DB and components
- Tool discovery
"""

import asyncio
import inspect
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import DEFAULT, AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from kestrel_sovereign.bootstrap.service import BootstrapService, BootstrapState
from kestrel_sovereign.features.health import checks as health_checks
from kestrel_sovereign.features.health.checks import (
    check_bootstrap_state,
    check_context_budget,
    check_database,
    check_disk_space,
    check_llm_service,
    check_memory_system,
    check_resource_locks,
    run_standard_checks,
)
from kestrel_sovereign.features.health.feature import (
    DEFAULT_INTERVAL_SECONDS,
    HealthFeature,
    _derive_overall_status,
)
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.db import SQLiteBackend
from kestrel_sovereign.storage.db import sqlite as sqlite_backend_module
from tests.utils.virtual_clock import HANG_GUARD_SECONDS

# ============================================================================
# Helpers
# ============================================================================


def _make_db(fetchone_data=None, fetchall_data=None, table_exists_map=None):
    """Create a mock AsyncDatabase."""
    db = AsyncMock()

    if table_exists_map is None:
        table_exists_map = {}

    async def _table_exists(name):
        return table_exists_map.get(name, True)

    db.table_exists = AsyncMock(side_effect=_table_exists)
    db.fetchone = AsyncMock(return_value=fetchone_data if fetchone_data is not None else (1,))
    db.fetchall = AsyncMock(return_value=fetchall_data or [])
    db.execute = AsyncMock(return_value=0)
    return db


def _make_agent(db=None, agent_id="test-heartbeat-agent"):
    """Create a mock KestrelAgent with configurable components."""
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.did = agent_id

    storage = MagicMock()
    storage.db = db
    storage.retriever = MagicMock()
    storage.consolidator = None
    agent.storage = storage
    agent._raw_storage = None

    # LLM service — providers list matches real LLMService.providers structure
    llm_service = MagicMock()
    llm_service.providers = [
        {"name": "anthropic:api", "vendor": "anthropic", "route": "api", "model": "claude-opus-4-6"},
    ]
    llm_service.get_model_preference = MagicMock(
        return_value={"model": "claude-opus-4-6", "vendor": "anthropic", "route": None}
    )
    llm_service.get_active_model_id = MagicMock(return_value="claude-opus-4-6")
    agent.llm_service = llm_service

    # No context manager by default
    agent.context_manager = None

    # Features list (empty by default)
    agent.features = []

    return agent


@dataclass
class _Node:
    node_id: str
    properties: dict


class _Storage:
    def __init__(self, node):
        self.node = node
        self.saved = None

    async def get_node(self, node_id):
        return self.node if node_id == self.node.node_id else None

    async def add_node(self, node):
        self.saved = node
        self.node = node


class _MetadataDB:
    def __init__(self):
        self.data = {}

    async def fetchall(self, query, params=None):
        key = (params[0], params[1]) if params and len(params) >= 2 else None
        if key in self.data:
            return [(self.data[key],)]
        return []

    async def execute(self, query, params=None):
        if params and len(params) >= 4:
            self.data[(params[0], params[1])] = params[2]


# ============================================================================
# Individual Check Tests
# ============================================================================


class TestCheckDatabase:
    @pytest.mark.asyncio
    async def test_pass_when_healthy(self):
        db = _make_db(fetchone_data=(1,))
        result = await check_database(db)
        assert result["name"] == "database"
        assert result["status"] == "pass"
        assert result["duration_ms"] >= 0

    @pytest.mark.asyncio
    async def test_fail_when_no_db(self):
        result = await check_database(None)
        assert result["status"] == "fail"
        assert "No database" in result["message"]

    @pytest.mark.asyncio
    async def test_fail_when_query_raises(self):
        db = AsyncMock()
        db.fetchone = AsyncMock(side_effect=Exception("connection lost"))
        result = await check_database(db)
        assert result["status"] == "fail"
        assert "connection lost" in result["message"]

    @pytest.mark.asyncio
    async def test_fail_when_sqlite_write_path_is_fenced(self):
        db = SimpleNamespace(
            backend=SimpleNamespace(
                write_connection_unavailable=True,
                write_connection_requires_reconnect=True,
            ),
            fetchone=AsyncMock(
                side_effect=AssertionError("read probe must not mask write failure")
            ),
        )

        result = await check_database(db)

        assert result["status"] == "fail"
        assert "write connection is unavailable" in result["message"]
        assert "reconnect is required" in result["message"]
        db.fetchone.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_warn_when_sqlite_cancellation_cleanup_is_pending(self):
        db = SimpleNamespace(
            backend=SimpleNamespace(
                write_connection_unavailable=True,
                write_connection_requires_reconnect=False,
            ),
            fetchone=AsyncMock(
                side_effect=AssertionError("fenced state is diagnosed directly")
            ),
        )

        result = await check_database(db)

        assert result["status"] == "warn"
        assert "cleanup is still pending" in result["message"]
        db.fetchone.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fail_when_real_sqlite_cleanup_exceeds_deadline(
        self, tmp_path, monkeypatch
    ):
        """Health ages a real worker drain without requiring another query."""
        monkeypatch.setattr(
            sqlite_backend_module,
            "_CANCELLED_OPERATION_DRAIN_TIMEOUT_S",
            0.1,
        )
        # Every duration here is a HANG bound, not a coordination window: the
        # test waits for an EVENT and these numbers only exist so a genuine
        # hang fails instead of blocking for ever. They were tight enough
        # (0.5s, and a 2.0s watchdog inside them) that a loaded machine crossed
        # them while the code was working, and the watchdog releasing the
        # worker mid-test changed the behaviour under assertion (#3077).
        #
        # The one duration that is NOT a bound is the patched drain timeout
        # above: this test asserts THAT the deadline fires, so it stays short.
        backend = SQLiteBackend(str(tmp_path / "expired-cleanup.db"))
        await backend.connect()
        db = AsyncDatabase(backend)
        conn = backend._ensure_connected()
        entered_worker = threading.Event()
        release_worker = threading.Event()
        watchdog = threading.Timer(60.0, release_worker.set)

        def block_in_worker() -> int:
            entered_worker.set()
            release_worker.wait()
            return 1

        await conn.create_function("block_in_worker", 0, block_in_worker)
        blocked_read = asyncio.create_task(
            backend.fetch_one("SELECT block_in_worker()")
        )
        try:
            watchdog.start()
            async with asyncio.timeout(10):
                while not entered_worker.is_set():
                    await asyncio.sleep(0.005)

            blocked_read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await blocked_read

            initial = await check_database(db)
            assert initial["status"] == "warn"
            assert "cleanup is still pending" in initial["message"]

            async with asyncio.timeout(10):
                while not backend.write_connection_cleanup_deadline_exceeded:
                    await asyncio.sleep(0.005)

            assert backend.write_connection_cleanup_deadline_exceeded is True
            assert backend._cancelled_write_drain_error is None
            result = await check_database(db)

            assert result["status"] == "fail"
            assert "cleanup exceeded its deadline" in result["message"]
            assert health_checks.derive_overall_status([result]) == "unhealthy"
        finally:
            watchdog.cancel()
            release_worker.set()
            await asyncio.gather(blocked_read, return_exceptions=True)
            drain = backend._cancelled_write_drain
            if drain is not None:
                await asyncio.gather(drain, return_exceptions=True)
            await backend.close()

    @pytest.mark.asyncio
    async def test_timed_out_probe_does_not_poison_later_database_work(
        self, tmp_path, monkeypatch
    ):
        """A probe-created drain uses runtime, not worker-shutdown, timing."""
        backend = SQLiteBackend(str(tmp_path / "probe-cancellation.db"))
        await backend.connect()
        db = AsyncDatabase(backend)
        conn = backend._ensure_connected()
        entered_worker = threading.Event()
        release_worker = threading.Event()
        watchdog = threading.Timer(60.0, release_worker.set)
        first_probe = True
        real_fetchone = db.fetchone

        def block_first_probe() -> int:
            entered_worker.set()
            release_worker.wait()
            return 1

        async def fetchone_with_slow_first_probe(query, params=()):
            nonlocal first_probe
            if first_probe:
                first_probe = False
                return await backend.fetch_one("SELECT block_first_probe()")
            return await real_fetchone(query, params)

        await conn.create_function("block_first_probe", 0, block_first_probe)
        db.fetchone = fetchone_with_slow_first_probe
        release_handle = None
        try:
            watchdog.start()
            with (
                monkeypatch.context() as deadlines,
                patch.object(
                    health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.02
                ),
            ):
                deadlines.setattr(
                    sqlite_backend_module,
                    "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S",
                    0.02,
                )
                deadlines.setattr(
                    sqlite_backend_module,
                    "_CANCELLED_OPERATION_DRAIN_TIMEOUT_S",
                    0.3,
                )
                first = await health_checks._run_database_bound_check(
                    "database", check_database(db)
                )
                assert entered_worker.is_set()
                assert first["status"] == "fail"
                assert "timed out" in first["message"]
                assert backend.write_connection_unavailable is True

                # This release occurs after the old 20ms shutdown window. The
                # following application write must wait for retained rollback
                # and recover instead of receiving a false lifecycle failure.
                release_handle = asyncio.get_running_loop().call_later(
                    0.08, release_worker.set
                )
                async with asyncio.timeout(10):
                    await db.execute(
                        "CREATE TABLE after_probe (id INTEGER PRIMARY KEY)"
                    )

                recovered = await check_database(db)
                assert recovered["status"] == "pass"
                assert backend.write_connection_unavailable is False
        finally:
            watchdog.cancel()
            if release_handle is not None:
                release_handle.cancel()
            release_worker.set()
            drain = backend._cancelled_write_drain
            if drain is not None:
                await asyncio.gather(drain, return_exceptions=True)
            await backend.close()

    @pytest.mark.asyncio
    async def test_warn_when_unexpected_result(self):
        db = _make_db(fetchone_data=(42,))
        result = await check_database(db)
        assert result["status"] == "warn"


class TestCheckLLMService:
    @pytest.mark.asyncio
    async def test_pass_with_providers(self):
        agent = _make_agent()
        result = await check_llm_service(agent)
        assert result["name"] == "llm_service"
        assert result["status"] == "pass"
        assert "anthropic" in result["message"]

    @pytest.mark.asyncio
    async def test_fail_when_no_llm(self):
        agent = _make_agent()
        agent.llm_service = None
        result = await check_llm_service(agent)
        assert result["status"] == "fail"

    @pytest.mark.asyncio
    async def test_warn_when_no_providers(self):
        agent = _make_agent()
        agent.llm_service.providers = []
        result = await check_llm_service(agent)
        assert result["status"] == "warn"

    @pytest.mark.asyncio
    async def test_includes_active_model(self):
        agent = _make_agent()
        result = await check_llm_service(agent)
        # Heartbeat should report the resolved active model, not a raw dict
        assert "(active: anthropic/claude-opus-4-6)" in result["message"]

    @pytest.mark.asyncio
    async def test_reports_mandated_model_not_config_default(self):
        """When a mandate overrides the vendor default, heartbeat should
        report the mandated model — not the first route's config."""
        agent = _make_agent()
        # Config default is anthropic/claude-opus-4-6, but mandate points to openai/gpt-5
        agent.llm_service.get_active_model_id = MagicMock(return_value="gpt-5")
        agent.llm_service.get_model_preference = MagicMock(
            return_value={"model": "gpt-5", "vendor": "openai", "route": None}
        )
        result = await check_llm_service(agent)
        assert "(active: openai/gpt-5)" in result["message"]
        # Must NOT report the config default
        assert "claude-opus-4-6" not in result["message"].split("(active:")[1]

    @pytest.mark.asyncio
    async def test_reports_vendor_route_when_mandated(self):
        """Mandate including a route should surface vendor:route/model."""
        agent = _make_agent()
        agent.llm_service.get_active_model_id = MagicMock(return_value="claude-sonnet-4-6")
        agent.llm_service.get_model_preference = MagicMock(
            return_value={"model": "claude-sonnet-4-6", "vendor": "anthropic", "route": "plan"}
        )
        result = await check_llm_service(agent)
        assert "(active: anthropic:plan/claude-sonnet-4-6)" in result["message"]

    @pytest.mark.asyncio
    async def test_reports_model_without_vendor_when_no_mandate_vendor(self):
        """When active model is set but no vendor preference, report model only."""
        agent = _make_agent()
        agent.llm_service.get_active_model_id = MagicMock(return_value="llama3.2:3b")
        agent.llm_service.get_model_preference = MagicMock(
            return_value={"model": None, "vendor": None, "route": None}
        )
        result = await check_llm_service(agent)
        assert "(active: llama3.2:3b)" in result["message"]


class TestCheckMemorySystem:
    @pytest.mark.asyncio
    async def test_pass_with_components(self):
        agent = _make_agent(db=_make_db())
        result = await check_memory_system(agent)
        assert result["status"] == "pass"
        assert "retriever" in result["message"]
        assert "database" in result["message"]

    @pytest.mark.asyncio
    async def test_fail_when_no_storage(self):
        agent = _make_agent()
        agent.storage = None
        result = await check_memory_system(agent)
        assert result["status"] == "fail"

    @pytest.mark.asyncio
    async def test_warn_when_no_components(self):
        agent = _make_agent()
        # Use spec=[] to create a storage mock that has no auto-created attributes
        bare_storage = MagicMock(spec=[])
        agent.storage = bare_storage
        agent.memory_retriever = None
        agent.memory_consolidator = None
        result = await check_memory_system(agent)
        assert result["status"] == "warn"

    @pytest.mark.asyncio
    async def test_privacy_wrapper_database_is_resolved_without_deprecation(self):
        from warnings import catch_warnings, simplefilter

        from kestrel_sovereign.privacy import PrivacyMode
        from kestrel_sovereign.storage.privacy_wrapper import (
            PrivacyEnforcingStorage,
        )

        raw_db = object()
        raw_storage = SimpleNamespace(db=raw_db)
        agent = SimpleNamespace(
            storage=PrivacyEnforcingStorage(raw_storage, PrivacyMode.NORMAL),
            memory_retriever=object(),
            memory_consolidator=None,
        )

        with catch_warnings():
            simplefilter("error", DeprecationWarning)
            result = await check_memory_system(agent)

        assert result["status"] == "pass"
        assert "database" in result["message"]


class TestCheckResourceLocks:
    @staticmethod
    def _agent(holds):
        lock_manager = SimpleNamespace(
            active_hold_diagnostics=lambda: holds
        )
        return SimpleNamespace(
            dispatcher=SimpleNamespace(lock_manager=lock_manager)
        )

    @pytest.mark.asyncio
    async def test_passes_without_lock_diagnostics(self):
        result = await check_resource_locks(SimpleNamespace())

        assert result["status"] == "pass"

    @pytest.mark.asyncio
    async def test_warns_when_lock_diagnostics_raise(self):
        def broken_snapshot():
            raise RuntimeError("snapshot unavailable")

        agent = SimpleNamespace(
            dispatcher=SimpleNamespace(
                lock_manager=SimpleNamespace(
                    active_hold_diagnostics=broken_snapshot
                )
            )
        )

        result = await check_resource_locks(agent)

        assert result["status"] == "warn"
        assert result["message"] == (
            "Resource lock diagnostics failed: snapshot unavailable"
        )

    @pytest.mark.asyncio
    async def test_subthreshold_slow_blocked_hold_remains_ready(self):
        result = await check_resource_locks(
            self._agent(
                [
                    {
                        "resource": "memory",
                        "label": "cron sleep",
                        "held_seconds": 120.0,
                        "blocked_acquirers": 2,
                    }
                ]
            )
        )

        assert result["status"] == "pass"
        assert "memory lock has been held for 120 seconds" in result["message"]
        assert "cron sleep" in result["message"]

    @pytest.mark.asyncio
    async def test_ignores_contended_conversation_turn(self):
        result = await check_resource_locks(
            self._agent(
                [
                    {
                        "resource": "conversation",
                        "label": "Claw turn_abc",
                        "held_seconds": 66.7 * 3600,
                        "blocked_acquirers": 2,
                    }
                ]
            )
        )

        assert result["status"] == "pass"
        assert "memory lock" in result["message"]

    @pytest.mark.asyncio
    async def test_reads_slow_threshold_from_lock_manager(self, monkeypatch):
        monkeypatch.setattr(
            "kestrel_sovereign.signals.lock_manager.SLOW_HOLD_WARN_SECONDS",
            180.0,
        )

        result = await check_resource_locks(
            self._agent(
                [
                    {
                        "resource": "memory",
                        "label": "cron sleep",
                        "held_seconds": 120.0,
                        "blocked_acquirers": 2,
                    }
                ]
            )
        )

        assert result["status"] == "pass"

    @pytest.mark.asyncio
    async def test_reads_escalation_threshold_from_lock_manager(self, monkeypatch):
        monkeypatch.setattr(
            "kestrel_sovereign.signals.lock_manager.BLOCKED_HOLD_ERROR_SECONDS",
            110.0,
        )

        result = await check_resource_locks(
            self._agent(
                [
                    {
                        "resource": "memory",
                        "label": "cron sleep",
                        "held_seconds": 120.0,
                        "blocked_acquirers": 2,
                    }
                ]
            )
        )

        assert result["status"] == "warn"
        assert result["details"]["escalation_threshold_seconds"] == 110.0

    @pytest.mark.asyncio
    async def test_warns_and_reports_hours_after_escalation_threshold(self):
        result = await check_resource_locks(
            self._agent(
                [
                    {
                        "resource": "memory",
                        "label": "Claw MemoryFeature.memory_consolidate",
                        "held_seconds": 66.7 * 3600,
                        "blocked_acquirers": 2,
                    }
                ]
            )
        )

        assert result["status"] == "warn"
        assert "66.7 hours" in result["message"]
        assert result["details"]["held_locks"][0]["resource"] == "memory"

    @pytest.mark.asyncio
    async def test_standard_checks_return_lock_diagnosis_when_database_wedges(self):
        """Real bootstrap reads cannot reintroduce a health-suite DB wedge."""
        never_release = asyncio.Event()

        async def blocked_fetchone(_query):
            await never_release.wait()

        async def blocked_get_node(_agent_id):
            await never_release.wait()

        db = SimpleNamespace(fetchone=blocked_fetchone)
        agent = self._agent(
            [
                {
                    "resource": "memory",
                    "label": "cron sleep",
                    "held_seconds": 66.7 * 3600,
                    "blocked_acquirers": 2,
                }
            ]
        )
        agent.agent_id = "did:test:blocked-health"
        agent.storage = SimpleNamespace(get_node=blocked_get_node)
        agent.bootstrap_service = SimpleNamespace(
            check_pending_timeout=AsyncMock(
                side_effect=AssertionError(
                    "bootstrap timeout evaluation must not run after a blocked read"
                )
            )
        )
        passing_checks = {
            name: AsyncMock(
                return_value={"name": name, "status": "pass", "message": "ok"}
            )
            for name in (
                "llm_service",
                "memory_system",
                "disk_space",
                "context_budget",
                "signal_audit_log",
                "birth_record",
            )
        }

        with (
            patch.object(health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.01),
            patch.object(
                health_checks,
                "check_llm_service",
                passing_checks["llm_service"],
            ),
            patch.object(
                health_checks,
                "check_memory_system",
                passing_checks["memory_system"],
            ),
            patch.object(
                health_checks,
                "check_disk_space",
                passing_checks["disk_space"],
            ),
            patch.object(
                health_checks,
                "check_context_budget",
                passing_checks["context_budget"],
            ),
            patch.object(
                health_checks,
                "check_signal_audit_log",
                passing_checks["signal_audit_log"],
            ),
            patch.object(
                health_checks,
                "check_birth_record",
                passing_checks["birth_record"],
            ),
        ):
            checks = await asyncio.wait_for(
                run_standard_checks(agent, db), timeout=0.2
            )

        assert checks[0]["name"] == "resource_locks"
        assert checks[0]["status"] == "warn"
        assert checks[1]["name"] == "database"
        assert checks[1]["status"] == "fail"
        assert "timed out" in checks[1]["message"]
        bootstrap = next(
            check for check in checks if check["name"] == "bootstrap_state"
        )
        assert bootstrap["status"] == "fail"
        assert "timed out" in bootstrap["message"]
        agent.bootstrap_service.check_pending_timeout.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_database_checks_each_receive_a_full_timeout_budget(self):
        async def delayed_llm_check(_agent):
            await asyncio.sleep(0.075)
            return {"name": "llm_service", "status": "pass", "message": "ok"}

        agent = SimpleNamespace(
            bootstrap_service=None,
            context_manager=None,
            dispatcher=None,
            llm_service=None,
            memory_retriever=None,
            memory_consolidator=None,
            storage=None,
        )
        db = SimpleNamespace(fetchone=AsyncMock(return_value=(1,)))

        with (
            patch.object(health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.05),
            patch.object(
                health_checks, "check_llm_service", side_effect=delayed_llm_check
            ),
        ):
            checks = await run_standard_checks(agent, db)

        bootstrap = next(
            check for check in checks if check["name"] == "bootstrap_state"
        )
        assert bootstrap["status"] == "pass"

    @pytest.mark.asyncio
    async def test_database_check_does_not_relabel_nested_timeout(self):
        """Only the wrapper's own expired deadline becomes a health result."""
        async def nested_timeout():
            raise TimeoutError("database driver timed out")

        with pytest.raises(TimeoutError, match="database driver timed out"):
            await health_checks._run_database_bound_check(
                "database",
                nested_timeout(),
            )


class TestCheckDiskSpace:
    @pytest.mark.asyncio
    async def test_pass_normally(self):
        result = await check_disk_space()
        assert result["name"] == "disk_space"
        # On any real system, disk space should be available
        assert result["status"] in ("pass", "warn", "fail")
        assert result["duration_ms"] >= 0

    @pytest.mark.asyncio
    async def test_warn_on_low_space(self):
        # Mock shutil.disk_usage to simulate low space
        with patch("kestrel_sovereign.features.health.checks.shutil") as mock_shutil:
            # 50MB free on 1TB disk
            mock_shutil.disk_usage.return_value = MagicMock(
                total=1_000_000_000_000,
                used=999_950_000_000,
                free=50_000_000,  # 50MB
            )
            result = await check_disk_space(threshold_mb=100)
            assert result["status"] in ("warn", "fail")
            assert "Low disk" in result["message"]


class TestCheckContextBudget:
    @pytest.mark.asyncio
    async def test_pass_with_low_usage(self):
        agent = _make_agent()
        agent.context_manager = MagicMock()
        agent.context_manager.tokens_used = 2000
        agent.context_manager.max_tokens = 8000
        result = await check_context_budget(agent)
        assert result["status"] == "pass"
        assert "25.0%" in result["message"]

    @pytest.mark.asyncio
    async def test_warn_on_high_usage(self):
        agent = _make_agent()
        agent.context_manager = MagicMock()
        agent.context_manager.tokens_used = 6500
        agent.context_manager.max_tokens = 8000
        result = await check_context_budget(agent)
        assert result["status"] == "warn"

    @pytest.mark.asyncio
    async def test_fail_on_critical_usage(self):
        agent = _make_agent()
        agent.context_manager = MagicMock()
        agent.context_manager.tokens_used = 7500
        agent.context_manager.max_tokens = 8000
        result = await check_context_budget(agent)
        assert result["status"] == "fail"

    @pytest.mark.asyncio
    async def test_pass_when_no_context_manager(self):
        agent = _make_agent()
        result = await check_context_budget(agent)
        assert result["status"] == "pass"
        assert "not tracked" in result["message"]

    @pytest.mark.asyncio
    async def test_fallback_to_token_budget(self):
        agent = _make_agent()
        agent.llm_service.token_budget = MagicMock()
        agent.llm_service.token_budget.used = 1000
        agent.llm_service.token_budget.total = 10000
        result = await check_context_budget(agent)
        assert result["status"] == "pass"
        assert "10.0%" in result["message"]


class TestCheckBootstrapState:
    @pytest.mark.asyncio
    async def test_pass_when_bootstrap_complete(self, tmp_path):
        agent_id = "did:test:complete"
        db = _MetadataDB()
        mock_storage = MagicMock()
        service = BootstrapService(
            db=db,
            agent_id=agent_id,
            agent_name="Complete",
            llm_service=object(),
            agent_data_path=tmp_path,
            storage=mock_storage,
        )
        await service.set_bootstrap_state(BootstrapState.COMPLETE)
        agent = _make_agent(agent_id=agent_id)
        agent.bootstrap_service = service
        agent.storage = _Storage(_Node(agent_id, {"bootstrap_state": "complete"}))

        result = await check_bootstrap_state(agent)

        assert result["name"] == "bootstrap_state"
        assert result["status"] == "pass"
        assert "complete" in result["message"]

    @pytest.mark.asyncio
    async def test_warn_when_pending_past_threshold(self, tmp_path):
        agent_id = "did:test:stale-bootstrap-health"
        node = _Node(
            agent_id,
            {
                "bootstrap_state": "pending",
                "created_at": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
            },
        )
        mock_storage = MagicMock()
        service = BootstrapService(
            db=_MetadataDB(),
            agent_id=agent_id,
            agent_name="Stale",
            llm_service=object(),
            agent_data_path=tmp_path,
            storage=mock_storage,
        )
        agent = _make_agent(agent_id=agent_id)
        agent.bootstrap_service = service
        agent.storage = _Storage(node)

        result = await check_bootstrap_state(agent, threshold_seconds=3600)

        assert result["status"] == "warn"
        assert "stale_bootstrap" in result["message"]
        assert result["details"]["is_stale"] is True


# ============================================================================
# Overall Status Derivation Tests
# ============================================================================


class TestDeriveOverallStatus:
    def test_all_pass(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "pass"},
            {"name": "memory_system", "status": "pass"},
            {"name": "disk_space", "status": "pass"},
            {"name": "context_budget", "status": "pass"},
        ]
        assert _derive_overall_status(checks) == "healthy"

    def test_warn_is_degraded(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "pass"},
            {"name": "disk_space", "status": "warn"},
        ]
        assert _derive_overall_status(checks) == "degraded"

    def test_critical_fail_is_unhealthy(self):
        checks = [
            {"name": "database", "status": "fail"},
            {"name": "llm_service", "status": "pass"},
            {"name": "disk_space", "status": "pass"},
        ]
        assert _derive_overall_status(checks) == "unhealthy"

    def test_llm_fail_is_unhealthy(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "fail"},
        ]
        assert _derive_overall_status(checks) == "unhealthy"

    def test_scheduler_liveness_fail_is_unhealthy(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "pass"},
            {"name": "scheduler_liveness", "status": "fail"},
        ]
        assert _derive_overall_status(checks) == "unhealthy"

    def test_escalated_resource_lock_is_degraded(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "pass"},
            {"name": "resource_locks", "status": "warn"},
        ]
        assert _derive_overall_status(checks) == "degraded"

    def test_noncritical_subsystem_fail_is_degraded(self):
        checks = [
            {"name": "database", "status": "pass"},
            {"name": "llm_service", "status": "pass"},
            {"name": "disk_space", "status": "fail"},
        ]
        assert _derive_overall_status(checks) == "degraded"

    def test_empty_checks(self):
        assert _derive_overall_status([]) == "healthy"


# ============================================================================
# HealthFeature Tests
# ============================================================================


class TestHealthFeatureInitialize:
    @pytest_asyncio.fixture
    async def feature(self):
        """Create and initialize a HealthFeature with mock agent."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        # Patch asyncio.create_task to avoid actually starting the loop
        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()
            yield feat
            feat._running = False

    @pytest.mark.asyncio
    async def test_creates_table(self, feature):
        """Initialize creates the health_log table."""
        create_calls = [
            c for c in feature._db.execute.call_args_list
            if "CREATE TABLE" in str(c) and "health_log" in str(c)
        ]
        assert len(create_calls) == 1

    @pytest.mark.asyncio
    async def test_creates_index(self, feature):
        """Initialize creates the index on health_log."""
        index_calls = [
            c for c in feature._db.execute.call_args_list
            if "CREATE INDEX" in str(c) and "health_log" in str(c)
        ]
        assert len(index_calls) == 1

    @pytest.mark.asyncio
    async def test_sets_agent_id(self, feature):
        assert feature._agent_id == "test-heartbeat-agent"

    @pytest.mark.asyncio
    async def test_sets_default_interval(self, feature):
        assert feature._interval_seconds == DEFAULT_INTERVAL_SECONDS


class TestHeartbeatCheck:
    @pytest_asyncio.fixture
    async def feature(self):
        """Create an initialized HealthFeature."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()
            yield feat
            feat._running = False

    @pytest.mark.asyncio
    async def test_returns_all_checks(self, feature):
        """health_check returns results for all liveness checks."""
        from kestrel_sdk.tools.result import ToolResultStatus
        result = await feature.health_check()
        assert result.status is ToolResultStatus.OK
        data = result.data
        assert "id" in data
        assert "status" in data
        assert "checks" in data
        assert "created_at" in data

        check_names = {c["name"] for c in data["checks"]}
        assert "database" in check_names
        assert "llm_service" in check_names
        assert "memory_system" in check_names
        assert "disk_space" in check_names
        assert "context_budget" in check_names
        assert "scheduler_liveness" in check_names
        assert "bootstrap_state" in check_names
        # #3785 — the database grew to 1.89 GB with nothing reporting its size.
        assert "database_size" in check_names
        # #2871 — a birth record the runtime database could not be given is a
        # capability the agent boots WITHOUT. Registration here is what makes
        # that loss visible; unregistered, it is silent again, which was the
        # original defect.
        assert "birth_record" in check_names

    @pytest.mark.asyncio
    async def test_persists_to_db(self, feature):
        """health_check writes a row to health_log."""
        await feature.health_check()

        insert_calls = [
            c for c in feature._db.execute.call_args_list
            if "INSERT INTO health_log" in str(c)
        ]
        assert len(insert_calls) == 1

    @pytest.mark.asyncio
    async def test_stores_in_memory_history(self, feature):
        """health_check appends to in-memory history."""
        assert len(feature._in_memory_history) == 0
        await feature.health_check()
        assert len(feature._in_memory_history) == 1

    @pytest.mark.asyncio
    async def test_database_timeout_skips_blocked_persistence(self):
        """A wedged DB still yields an in-memory unhealthy result."""
        db = _make_db(table_exists_map={"health_log": True})
        never_release = asyncio.Event()

        async def blocked_fetchone(*_args, **_kwargs):
            await never_release.wait()

        db.fetchone = AsyncMock(side_effect=blocked_fetchone)
        db.execute = AsyncMock(
            side_effect=AssertionError("must not persist through a failed DB check")
        )
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)
        feat._db = db
        feat._agent_id = agent.did
        feat._in_memory_history = []

        # The outer wait is only a hang guard. The message and duration prove
        # the patched database bound, not the 5s default, ended the check. A
        # 0.2s guard here failed on a loaded xdist worker.
        default_bound_ms = health_checks.DATABASE_HEALTH_CHECK_TIMEOUT_S * 1000
        with patch.object(
            health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.01
        ):
            result = await asyncio.wait_for(
                feat.run_once(), timeout=HANG_GUARD_SECONDS
            )

        assert result["status"] == "unhealthy"
        assert result["checks"][1]["name"] == "database"
        assert result["checks"][1]["status"] == "fail"
        assert result["checks"][1]["message"] == (
            "Database health check timed out after 0.01 seconds"
        )
        assert result["checks"][1]["duration_ms"] < default_bound_ms
        assert feat._in_memory_history == [result]
        db.execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_write_lock_timeout_keeps_health_tick_live(self, tmp_path):
        """A healthy read cannot hide a write lock that blocks persistence."""
        backend = SQLiteBackend(str(tmp_path / "health-write-lock.db"))
        await backend.connect()
        db = AsyncDatabase(backend)
        await db.execute(
            """
            CREATE TABLE health_log (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                status TEXT NOT NULL,
                checks_json TEXT NOT NULL,
                overall_healthy INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        agent = _make_agent(db=db)
        agent.bootstrap_service = None
        agent.dispatcher = None
        feat = HealthFeature(agent)
        feat._db = db
        feat._agent_id = agent.did
        feat._in_memory_history = []
        transaction_entered = asyncio.Event()
        release_transaction = asyncio.Event()

        async def hold_write_lock():
            async with backend.transaction():
                transaction_entered.set()
                await release_transaction.wait()

        holder = asyncio.create_task(hold_write_lock())
        try:
            await transaction_entered.wait()
            with patch.object(
                health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.05
            ):
                result = await asyncio.wait_for(feat.run_once(), timeout=1.0)

            database = next(
                check for check in result["checks"] if check["name"] == "database"
            )
            assert database["status"] == "pass"
            assert feat._in_memory_history == [result]
            assert not holder.done()
            assert backend._cancelled_write_drain is None

            pending_persists = list(feat._health_persist_tasks)
            assert len(pending_persists) == 1
        finally:
            release_transaction.set()
            await holder
            if "pending_persists" in locals():
                await asyncio.gather(*pending_persists)
            await backend.close()

    @pytest.mark.asyncio
    async def test_healthy_when_all_pass(self, feature):
        """Status is 'healthy' when all checks pass."""
        from kestrel_sdk.tools.result import ToolResultStatus
        result = await feature.health_check()
        assert result.status is ToolResultStatus.OK
        data = result.data
        # With our mock agent that has db, llm, storage, the checks should mostly pass
        assert data["status"] in ("healthy", "degraded")
        # overall_healthy should match
        assert data["overall_healthy"] == (data["status"] == "healthy")


class TestHeartbeatStatus:
    @pytest_asyncio.fixture
    async def feature(self):
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()
            yield feat
            feat._running = False

    @pytest.mark.asyncio
    async def test_returns_uptime(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus
        result = await feature.health_history()
        assert result.status is ToolResultStatus.OK
        assert "uptime_seconds" in result.data
        assert result.data["uptime_seconds"] >= 0

    @pytest.mark.asyncio
    async def test_returns_interval(self, feature):
        result = await feature.health_history()
        assert result.data["interval_seconds"] == DEFAULT_INTERVAL_SECONDS

    @pytest.mark.asyncio
    async def test_returns_history_from_db(self, feature):
        """health_history queries the database for history."""
        feature._db.fetchall = AsyncMock(return_value=[
            ("id-1", "healthy", '[{"name":"database","status":"pass"}]', 1, "2026-03-05T12:00:00"),
            ("id-2", "degraded", '[{"name":"database","status":"warn"}]', 0, "2026-03-05T11:00:00"),
        ])

        result = await feature.health_history(limit=10)
        data = result.data
        assert data["history_count"] == 2
        assert data["history"][0]["id"] == "id-1"
        assert data["history"][1]["id"] == "id-2"

    @pytest.mark.asyncio
    async def test_health_history_hides_pre_upgrade_settlement_references(self, feature):
        pair = {"mailbox": "legacy-mailbox-slot", "message_reference": "legacy-event-ref"}
        checks = [{
            "name": "signal_audit_log",
            "status": "warn",
            "message": "Unverified legacy settlement. Check the listed mailbox inboxes for missed email notices.",
            "details": {"unverified_legacy_settlements": [pair]},
        }]
        feature._db.fetchall = AsyncMock(return_value=[
            ("old", "degraded", json.dumps(checks), 0, "2027-01-01"),
        ])

        result = await feature.health_history(limit=1)
        [entry] = result.data["history"]
        [warning] = entry["checks"]
        assert warning["status"] == "warn"
        assert "unverified legacy settlement" in warning["message"].lower()
        assert "unverified_legacy_settlements" not in warning.get("details", {})
        assert pair["mailbox"] not in repr(result.data)
        assert pair["message_reference"] not in repr(result.data)

    @pytest.mark.asyncio
    async def test_trend_stable(self, feature):
        """Trend is 'stable' when recent heartbeats are both healthy."""
        feature._db.fetchall = AsyncMock(return_value=[
            ("id-1", "healthy", '[]', 1, "2026-03-05T12:00:00"),
            ("id-2", "healthy", '[]', 1, "2026-03-05T11:00:00"),
        ])
        result = await feature.health_history()
        assert result.data["trend"] == "stable"

    @pytest.mark.asyncio
    async def test_trend_declining(self, feature):
        """Trend is 'declining' when latest is unhealthy but previous was healthy."""
        feature._db.fetchall = AsyncMock(return_value=[
            ("id-1", "unhealthy", '[]', 0, "2026-03-05T12:00:00"),
            ("id-2", "healthy", '[]', 1, "2026-03-05T11:00:00"),
        ])
        result = await feature.health_history()
        assert result.data["trend"] == "declining"

    @pytest.mark.asyncio
    async def test_trend_recovering(self, feature):
        """Trend is 'recovering' when latest is healthy but previous was not."""
        feature._db.fetchall = AsyncMock(return_value=[
            ("id-1", "healthy", '[]', 1, "2026-03-05T12:00:00"),
            ("id-2", "unhealthy", '[]', 0, "2026-03-05T11:00:00"),
        ])
        result = await feature.health_history()
        assert result.data["trend"] == "recovering"

    @pytest.mark.asyncio
    async def test_falls_back_to_memory_history(self, feature):
        """Falls back to in-memory history when DB is empty."""
        feature._db.fetchall = AsyncMock(return_value=[])
        feature._in_memory_history = [
            {"id": "mem-1", "status": "healthy", "overall_healthy": True},
        ]
        result = await feature.health_history()
        data = result.data
        assert data["history_count"] == 1
        assert data["history"][0]["id"] == "mem-1"


class _FakeTask(asyncio.Future):
    """A native Future with cancellation observation for legacy unit fixtures.

    Used in tests to replace asyncio.create_task() without starting a real loop.
    """

    def __init__(self):
        super().__init__()
        self.cancel_called = False

    def cancel(self, msg=None):
        self.cancel_called = True
        return super().cancel(msg)


def _make_awaitable_task():
    """Create a fake asyncio.Task for testing."""
    return _FakeTask()


def _close_suppressed_background(coroutine, **_kwargs):
    """Dispose the original coroutine when a structural fixture suppresses it.

    DEFAULT keeps each existing Mock's exact configured Future/cancel identity.
    This does not claim a real background Task, native ACK, or READY handoff.
    """
    try:
        coroutine.close()
        assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
    finally:
        coroutine.close()
    return DEFAULT


class TestHeartbeatInterval:
    @pytest_asyncio.fixture
    async def feature(self):
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=_make_awaitable_task()):
            await feat.initialize()
            yield feat
            feat._running = False

    @pytest.mark.asyncio
    async def test_changes_interval(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus
        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=_make_awaitable_task()):
            result = await feature.health_interval(seconds=120)

        assert result.status is ToolResultStatus.OK
        assert result.data["old_interval_seconds"] == DEFAULT_INTERVAL_SECONDS
        assert result.data["new_interval_seconds"] == 120
        assert feature._interval_seconds == 120

    @pytest.mark.asyncio
    async def test_interval_restart_does_not_cancel_pending_persistence(
        self, tmp_path
    ):
        """Changing cadence restarts only the loop, not a finite DB write."""
        backend = SQLiteBackend(str(tmp_path / "health-interval-persist.db"))
        await backend.connect()
        db = AsyncDatabase(backend)
        await db.execute(
            """
            CREATE TABLE health_log (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                status TEXT NOT NULL,
                checks_json TEXT NOT NULL,
                overall_healthy INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        agent = _make_agent(db=db)
        agent.bootstrap_service = None
        agent.dispatcher = None
        feat = HealthFeature(agent)
        feat._db = db
        feat._agent_id = agent.did
        feat._interval_seconds = DEFAULT_INTERVAL_SECONDS
        feat._in_memory_history = []
        feat._health_persist_tasks = set()
        feat._running = True
        old_background = asyncio.create_task(asyncio.Event().wait())
        feat._background_task = old_background
        transaction_entered = asyncio.Event()
        release_transaction = asyncio.Event()

        async def hold_write_lock():
            async with backend.transaction():
                transaction_entered.set()
                await release_transaction.wait()

        holder = asyncio.create_task(hold_write_lock())
        pending_persist = None
        try:
            await transaction_entered.wait()
            with patch.object(
                health_checks, "DATABASE_HEALTH_CHECK_TIMEOUT_S", 0.05
            ):
                await feat.run_once()

            assert len(feat._health_persist_tasks) == 1
            pending_persist = next(iter(feat._health_persist_tasks))
            assert not pending_persist.done()

            result = await feat._apply_interval(120)

            assert result["new_interval_seconds"] == 120
            assert old_background.cancelled()
            assert feat._background_task is not old_background
            assert not pending_persist.cancelled()
            assert pending_persist in feat._health_persist_tasks
            assert backend._cancelled_write_drain is None

            release_transaction.set()
            await holder
            await pending_persist
            assert backend._cancelled_write_drain is None
            assert await db.fetchval("SELECT COUNT(*) FROM health_log") == 1
        finally:
            release_transaction.set()
            await asyncio.gather(holder, return_exceptions=True)
            if pending_persist is not None:
                await asyncio.gather(pending_persist, return_exceptions=True)
            await feat.shutdown()
            await backend.close()

    @pytest.mark.asyncio
    async def test_clamps_minimum(self, feature):
        """Round 1 honesty: requesting an out-of-range interval is
        silently clamped — surface as PARTIAL with the actual applied
        value so the LLM cannot claim "set to 1" when the runtime
        accepted 10."""
        from kestrel_sdk.tools.result import ToolResultStatus
        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=_make_awaitable_task()):
            result = await feature.health_interval(seconds=1)

        assert result.status is ToolResultStatus.PARTIAL
        assert result.data["new_interval_seconds"] == 10
        assert result.data["requested_seconds"] == 1
        assert "outside" in result.error.lower()

    @pytest.mark.asyncio
    async def test_clamps_maximum(self, feature):
        from kestrel_sdk.tools.result import ToolResultStatus
        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=_make_awaitable_task()):
            result = await feature.health_interval(seconds=9999)

        assert result.status is ToolResultStatus.PARTIAL
        assert result.data["new_interval_seconds"] == 3600
        assert result.data["requested_seconds"] == 9999


class TestHeartbeatAliasesRemoved:
    """#4133: the deprecated ``heartbeat_*`` aliases are gone.

    A typed ``!heartbeat`` is the built-in command handler's (HeartbeatRunner,
    an LLM turn), and built-ins win dispatch, so the feature alias that claimed
    the same prefix was never reachable as a command. No HealthFeature tool may
    claim a ``heartbeat`` name or a ``!heartbeat`` prefix again.
    """

    @pytest.mark.asyncio
    async def test_no_heartbeat_tool_or_prefix(self):
        feat = HealthFeature(_make_agent(db=_make_db()))
        tools = feat.get_tools()

        assert [t.name for t in tools if "heartbeat" in t.name] == []
        assert [
            t.schema.command_prefix
            for t in tools
            if (t.schema.command_prefix or "").startswith("!heartbeat")
        ] == []


# ============================================================================
# Lifecycle Tests
# ============================================================================


class TestLifecycle:
    @pytest.mark.asyncio
    async def test_initialize_prefers_raw_storage_without_touching_wrapper_db(self):
        """Privacy-wrapped storage.db must not be touched during initialization."""
        db = _make_db(table_exists_map={"health_log": True})

        class PrivacyWrappedStorage:
            @property
            def db(self):
                raise AssertionError("wrapper db property should not be accessed")

        agent = _make_agent(db=None)
        agent.storage = PrivacyWrappedStorage()
        agent._raw_storage = MagicMock(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=_make_awaitable_task()):
            await feat.initialize()

        assert feat._db is db

    @pytest.mark.asyncio
    async def test_shutdown_stops_background_task(self):
        """shutdown() cancels the background task."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        mock_task = _make_awaitable_task()

        with patch("asyncio.create_task", side_effect=_close_suppressed_background, return_value=mock_task):
            await feat.initialize()
            assert feat._running is True

            await feat.shutdown()
            assert feat._running is False
            assert mock_task.cancel_called is True

    @pytest.mark.asyncio
    async def test_initialize_without_db(self):
        """Initialize works gracefully without a database."""
        agent = _make_agent(db=None)
        agent.storage.db = None
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        assert feat._db is None
        # Should still be running (background loop doesn't need DB)
        assert feat._running is True

        feat._running = False


# ============================================================================
# No DB / Graceful Degradation Tests
# ============================================================================


class TestGracefulDegradation:
    @pytest.mark.asyncio
    async def test_health_check_without_db(self):
        """health_check works even without a database."""
        agent = _make_agent(db=None)
        agent.storage.db = None
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        result = await feat.health_check()
        from kestrel_sdk.tools.result import ToolResultStatus
        assert result.status is ToolResultStatus.OK
        data = result.data
        assert "id" in data
        assert "checks" in data
        # Database check should fail but others should still run
        db_check = next(c for c in data["checks"] if c["name"] == "database")
        assert db_check["status"] == "fail"
        # LLM check should pass
        llm_check = next(c for c in data["checks"] if c["name"] == "llm_service")
        assert llm_check["status"] == "pass"

        feat._running = False

    @pytest.mark.asyncio
    async def test_health_history_without_db(self):
        """health_history works with in-memory history when DB unavailable."""
        agent = _make_agent(db=None)
        agent.storage.db = None
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        # Run a heartbeat to populate in-memory history
        await feat.health_check()

        result = await feat.health_history()
        assert result.data["history_count"] == 1

        feat._running = False

    @pytest.mark.asyncio
    async def test_persist_failure_does_not_crash(self):
        """If DB persist fails, the heartbeat still returns results."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        # Make INSERT fail
        original_execute = db.execute

        async def failing_execute(sql, *args, **kwargs):
            if "INSERT INTO health_log" in sql:
                raise Exception("DB write failed")
            return await original_execute(sql, *args, **kwargs)

        db.execute = AsyncMock(side_effect=failing_execute)

        # Should not raise
        result = await feat.health_check()
        assert "id" in result.data
        assert len(feat._in_memory_history) == 1

        feat._running = False


# ============================================================================
# Tool Discovery Tests
# ============================================================================


class TestToolDiscovery:
    @pytest.mark.asyncio
    async def test_tools_registered(self):
        """HealthFeature exposes expected tools via get_tools()."""
        db = _make_db()
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        tools = feat.get_tools()
        tool_names = {t.name for t in tools}

        # Canonical tools
        assert "health_check" in tool_names
        assert "health_history" in tool_names
        assert "health_interval" in tool_names
        assert len(tool_names) == 3

        feat._running = False

    @pytest.mark.asyncio
    async def test_tool_description(self):
        """HealthFeature has a meaningful tool_description."""
        agent = _make_agent()
        feat = HealthFeature(agent)
        desc = feat.tool_description.lower()
        assert "liveness" in desc or "health" in desc
        # Must name the subsystems it probes so the tool catalog is useful.
        assert "database" in desc

    @pytest.mark.asyncio
    async def test_command_prefixes(self):
        """Tools have correct command prefixes."""
        db = _make_db()
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        tools = feat.get_tools()
        prefixes = {t.schema.command_prefix for t in tools}
        # Canonical commands
        assert "!health" in prefixes
        assert "!health-history" in prefixes
        assert "!health-interval" in prefixes

        feat._running = False


# ============================================================================
# get_latest Tests
# ============================================================================


class TestGetLatestHeartbeat:
    @pytest.mark.asyncio
    async def test_returns_last_from_memory(self):
        """get_latest returns the most recent in-memory result."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        # Run two heartbeats
        await feat._run_health()
        await feat._run_health()

        latest = await feat.get_latest()
        assert latest == feat._in_memory_history[-1]

        feat._running = False

    @pytest.mark.asyncio
    async def test_runs_fresh_when_no_history(self):
        """get_latest runs a fresh heartbeat when no history exists."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        assert len(feat._in_memory_history) == 0
        latest = await feat.get_latest()
        assert "id" in latest
        assert len(feat._in_memory_history) == 1

        feat._running = False


class TestGetLatestStaleness:
    """A cached result is never served as current once it is stale (#4515),
    and callers get a copy of it (#4526)."""

    @pytest_asyncio.fixture
    async def feat(self):
        db = _make_db(table_exists_map={"health_log": True})
        feat = HealthFeature(_make_agent(db=db))
        with patch(
            "asyncio.create_task",
            side_effect=_close_suppressed_background,
            return_value=_make_awaitable_task(),
        ):
            await feat.initialize()
        await feat._run_health()
        # Stand in for the last good tick.
        feat._in_memory_history[-1].update(
            {"status": "healthy", "overall_healthy": True}
        )
        yield feat
        feat._running = False

    @staticmethod
    def _age(feat, intervals):
        feat._latest_at -= intervals * feat._interval_seconds

    @pytest.mark.asyncio
    async def test_returns_a_copy_that_cannot_change_history(self, feat):
        cached = feat._in_memory_history[-1]
        snapshot = dict(cached)

        latest = await feat.get_latest()
        latest.setdefault("tracing", {"enabled": False})
        latest["status"] = "unhealthy"

        assert latest is not cached
        assert cached == snapshot

    @pytest.mark.asyncio
    async def test_current_result_is_served_without_a_new_pass(self, feat):
        cached = feat._in_memory_history[-1]
        self._age(feat, 1.5)

        with patch.object(
            feat, "_run_health", AsyncMock(side_effect=AssertionError("re-ran"))
        ):
            latest = await feat.get_latest()

        assert latest == cached

    @pytest.mark.asyncio
    async def test_stale_result_is_replaced_by_a_fresh_pass(self, feat):
        stale = feat._in_memory_history[-1]
        self._age(feat, 3)

        latest = await feat.get_latest()

        assert latest["id"] != stale["id"]
        assert latest == feat._in_memory_history[-1]

    @pytest.mark.asyncio
    async def test_stale_result_is_never_served_as_healthy_when_rerun_raises(
        self, feat
    ):
        stale = feat._in_memory_history[-1]
        snapshot = dict(stale)
        self._age(feat, 3)

        with patch.object(
            feat, "_run_health", AsyncMock(side_effect=RuntimeError("wedged"))
        ):
            latest = await feat.get_latest()

        assert latest["id"] == stale["id"]
        assert latest["status"] == "unhealthy"
        assert latest["overall_healthy"] is False
        assert latest["stale"] is True
        assert "raised RuntimeError" in latest["stale_reason"]
        assert "wedged" not in latest["stale_reason"]
        assert stale == snapshot

    @pytest.mark.asyncio
    async def test_failing_loop_is_reported_within_two_intervals(self, feat):
        """The issue's scenario: ticks start raising after a healthy one."""
        feat._interval_seconds = 0.05
        feat._latest_at = time.monotonic()
        failing_run = AsyncMock(side_effect=RuntimeError("tick failed"))
        feat._running = True
        with patch.object(feat, "_run_health", failing_run):
            loop_task = asyncio.get_running_loop().create_task(
                feat._background_loop()
            )
            try:
                await asyncio.sleep(0.25)
                latest = await feat.get_latest()
            finally:
                feat._running = False
                loop_task.cancel()
                await asyncio.gather(loop_task, return_exceptions=True)

        assert failing_run.await_count >= 2
        assert latest["status"] == "unhealthy"
        assert latest["stale"] is True

    @pytest.mark.asyncio
    async def test_concurrent_callers_share_one_refresh(self, feat):
        self._age(feat, 3)
        release = asyncio.Event()
        real_run = feat._run_health

        async def slow_run():
            await release.wait()
            return await real_run()

        run = AsyncMock(side_effect=slow_run)
        with patch.object(feat, "_run_health", run):
            callers = [
                asyncio.get_running_loop().create_task(feat.get_latest())
                for _ in range(3)
            ]
            await asyncio.sleep(0.01)
            release.set()
            results = await asyncio.gather(*callers)

        assert run.await_count == 1
        assert len({result["id"] for result in results}) == 1


# ============================================================================
# In-Memory History Cap Tests
# ============================================================================


class TestInMemoryHistoryCap:
    @pytest.mark.asyncio
    async def test_caps_at_max(self):
        """In-memory history is capped at MAX_IN_MEMORY_HISTORY."""
        db = _make_db(table_exists_map={"health_log": True})
        agent = _make_agent(db=db)
        feat = HealthFeature(agent)

        with patch("asyncio.create_task", side_effect=_close_suppressed_background) as mock_create_task:
            mock_create_task.return_value = _make_awaitable_task()
            await feat.initialize()

        # Fill beyond the cap
        for i in range(105):
            feat._in_memory_history.append({"id": f"test-{i}"})

        # Run one more heartbeat which triggers the cap
        await feat._run_health()

        # Should be capped at 100
        assert len(feat._in_memory_history) <= 100

        feat._running = False
