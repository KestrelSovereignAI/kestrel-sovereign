"""Tests for the per-agent feature/MCP-server enablement delta store + the
startup reconcile-union (bootstrap config ∪ DB deltas)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.a2a.stores.unified.feature_enablement_store import (
    FeatureEnablementStore,
    KIND_FEATURE,
    KIND_MCP_SERVER,
    STATE_DISABLED,
    STATE_ENABLED,
)
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend


# ---------------------------------------------------------------------------
# Store CRUD
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_store_upsert_get_clear(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "enablement.db"))
    await backend.connect()
    store = FeatureEnablementStore(backend)
    await store.initialize()
    try:
        did = "did:test:agent"
        await store.set_state(agent_did=did, kind=KIND_FEATURE, name="VoiceFeature",
                              state=STATE_ENABLED, actor="agent",
                              metadata={"pre_explore": True})
        await store.set_state(agent_did=did, kind=KIND_MCP_SERVER, name="fetch",
                              state=STATE_ENABLED, actor="agent")

        feat = await store.get_deltas(did, KIND_FEATURE)
        assert len(feat) == 1
        assert feat[0]["name"] == "VoiceFeature" and feat[0]["state"] == "enabled"
        assert feat[0]["metadata"] == {"pre_explore": True}

        mcp = await store.get_deltas(did, KIND_MCP_SERVER)
        assert [d["name"] for d in mcp] == ["fetch"]

        # both kinds returned when unfiltered
        assert len(await store.get_deltas(did)) == 2

        # upsert overwrites state in place (still one row for the key)
        await store.set_state(agent_did=did, kind=KIND_FEATURE, name="VoiceFeature",
                              state=STATE_DISABLED)
        feat = await store.get_deltas(did, KIND_FEATURE)
        assert len(feat) == 1 and feat[0]["state"] == "disabled"

        # isolation by agent_did
        assert await store.get_deltas("did:other") == []

        # clear reverts (row gone)
        await store.clear(did, KIND_FEATURE, "VoiceFeature")
        assert await store.get_deltas(did, KIND_FEATURE) == []
    finally:
        await backend.close()


# ---------------------------------------------------------------------------
# Reconcile-union (_effective_allowed_features)
# ---------------------------------------------------------------------------
class _UnionAgent:
    """Minimal stand-in exposing only what the union helpers need."""

    from kestrel_sovereign.kestrel_agent import KestrelAgent as _KA
    _effective_allowed_features = _KA._effective_allowed_features
    _disabled_feature_names = _KA._disabled_feature_names
    _restart_feature_policy = _KA._restart_feature_policy

    def __init__(self, allowed, deltas):
        self._allowed_features = allowed
        self._deltas = deltas
        self.did = None
        self.storage = None
        self._feature_enablement_store = SimpleNamespace()

    async def get_enablement_deltas(self, kind=None):
        return self._deltas


@pytest.mark.asyncio
async def test_restart_policy_applies_persisted_delta_and_mandate_ceiling():
    agent = _UnionAgent(
        {"StrategicMemoryFeature", "SaveFeature", "VoiceFeature"},
        [{"name": "SaveFeature", "state": "disabled"}],
    )
    agent.did = "did:test:child"
    agent.storage = SimpleNamespace()
    agent._persisted_spawn_mandate = SimpleNamespace(
        features_allowed=["StrategicMemoryFeature", "SaveFeature"],
    )

    allowed, disabled = await agent._restart_feature_policy()

    assert allowed == {"StrategicMemoryFeature"}
    assert disabled == {"SaveFeature"}


@pytest.mark.asyncio
async def test_strict_restart_policy_includes_host_feature_disables(tmp_path, monkeypatch):
    from kestrel_sovereign import paths

    (tmp_path / "kestrel.toml").write_text(
        '[features]\ndisabled = ["SaveFeature"]\n',
    )
    monkeypatch.setattr(paths, "project_dir", lambda: tmp_path)
    monkeypatch.setenv("KESTREL_DISABLED_FEATURES", "StrategicMemoryFeature")
    agent = _UnionAgent(None, [])

    allowed, disabled = await agent._restart_feature_policy(strict=True)

    assert allowed is None
    assert {"SaveFeature", "StrategicMemoryFeature"} <= disabled


@pytest.mark.asyncio
async def test_strict_restart_policy_refuses_failed_delta_read(monkeypatch):
    agent = _UnionAgent(None, [])

    async def unavailable(_kind):
        raise OSError("enablement read temporarily unavailable")

    monkeypatch.setattr(agent, "get_enablement_deltas", unavailable)

    with pytest.raises(ValueError, match="Cannot read disabled feature deltas"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_strict_restart_policy_reads_current_profile():
    agent = _UnionAgent({"SaveFeature", "StrategicMemoryFeature"}, [])
    agent._restart_feature_profile_resolver = lambda: {"StrategicMemoryFeature"}

    allowed, _disabled = await agent._restart_feature_policy(strict=True)

    assert allowed == {"StrategicMemoryFeature"}
    assert agent._allowed_features == {"SaveFeature", "StrategicMemoryFeature"}


def _write_emma_roster(path, *, data_dir="agent_data/Emma", features=("StrategicMemoryFeature",)):
    path.write_text(
        f'[agents.Emma]\ndata_dir = "{data_dir}"\nport = 8801\n'
        f"features = {list(features)!r}\n"
    )


@pytest.fixture
def emma_data_dir(tmp_path):
    data_dir = tmp_path / "agent_data" / "Emma"
    data_dir.mkdir(parents=True)
    (data_dir / "kestrel_prime.db").touch()
    return data_dir


@pytest.fixture
def initialize_hosted_emma(tmp_path, monkeypatch):
    from kestrel_sovereign.multi_agent import agent_manager
    from kestrel_sovereign.multi_agent.config import (
        host_registry_path,
        load_host_registry,
        resolve_multi_agent_path,
    )

    monkeypatch.setattr(agent_manager, "LLMService", lambda **kwargs: object())
    monkeypatch.setattr(
        agent_manager, "read_anchor_agent_did", AsyncMock(return_value="did:test:emma"),
    )

    async def initialize(**launch_env):
        env = {"KESTREL_HOME": str(tmp_path), **launch_env}
        path = host_registry_path(env, tmp_path)
        manager = agent_manager.AgentManager(
            base_data_dir=tmp_path,
            startup_config_path=path,
            startup_roster_source_path=resolve_multi_agent_path(env, base=tmp_path),
            startup_runtime_env=env,
        )
        config = load_host_registry(env, tmp_path).get_local_agents()["Emma"]
        agent = _UnionAgent(set(config.features) if config.features is not None else None, [])
        agent.initialize = AsyncMock()
        monkeypatch.setattr(agent_manager, "KestrelAgent", lambda **kwargs: agent)
        await manager._initialize_agent("Emma", config)
        return agent

    return initialize


@pytest.mark.asyncio
async def test_current_agent_profile_reloads_roster(tmp_path, emma_data_dir, initialize_hosted_emma):
    roster = tmp_path / "multi_agent.toml"
    _write_emma_roster(roster, features=("StrategicMemoryFeature", "SaveFeature"))
    agent = await initialize_hosted_emma()
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature", "SaveFeature"}

    _write_emma_roster(roster)
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}


@pytest.mark.asyncio
async def test_current_agent_profile_follows_retargeted_roster_symlink(
    tmp_path, emma_data_dir, initialize_hosted_emma,
):
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    _write_emma_roster(first, features=("StrategicMemoryFeature", "SaveFeature"))
    _write_emma_roster(second)
    source = tmp_path / "multi_agent.toml"
    source.symlink_to(first)
    agent = await initialize_hosted_emma()
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature", "SaveFeature"}

    source.unlink()
    source.symlink_to(second)
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}

    second.write_text('[agents.Emma]\nurl = "https://example.test"\n')
    with pytest.raises(ValueError, match="not a local entry"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_current_agent_profile_reads_roster_created_after_discovery(
    tmp_path, emma_data_dir, initialize_hosted_emma,
):
    agent = await initialize_hosted_emma(KESTREL_MULTI_AGENT="1")
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed is None

    _write_emma_roster(tmp_path / "multi_agent.toml")
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}


@pytest.mark.asyncio
@pytest.mark.parametrize("active_at_startup", [False, True], ids=["discovery", "default-roster"])
async def test_current_agent_profile_prefers_override_when_it_appears(
    tmp_path, emma_data_dir, initialize_hosted_emma, active_at_startup,
):
    default = tmp_path / "multi_agent.toml"
    override = tmp_path / "alternate.toml"
    original_features = ("StrategicMemoryFeature", "SaveFeature")
    if active_at_startup:
        _write_emma_roster(default, features=original_features)
    agent = await initialize_hosted_emma(
        KESTREL_MULTI_AGENT="1", KESTREL_MULTI_AGENT_CONFIG=override.name,
    )
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == (set(original_features) if active_at_startup else None)

    _write_emma_roster(default)
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}

    _write_emma_roster(override, features=("SaveFeature",))
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"SaveFeature"}


@pytest.fixture
def emma_override(tmp_path, emma_data_dir):
    override = tmp_path / "rosters" / "alternate.toml"
    override.parent.mkdir()
    _write_emma_roster(override, features=("StrategicMemoryFeature", "SaveFeature"))
    return override


@pytest.mark.asyncio
async def test_strict_restart_policy_uses_default_when_active_override_is_removed(
    tmp_path, emma_override, initialize_hosted_emma,
):
    default = tmp_path / "multi_agent.toml"
    _write_emma_roster(default, features=("StrategicMemoryFeature", "SaveFeature"))
    agent = await initialize_hosted_emma(KESTREL_MULTI_AGENT_CONFIG=str(emma_override))
    emma_override.unlink()

    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature", "SaveFeature"}

    _write_emma_roster(default)
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}

    default.unlink()
    with pytest.raises(ValueError, match="no fleet roster on restart"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_strict_restart_policy_refuses_changed_roster_data_directory(
    tmp_path, emma_data_dir, emma_override, initialize_hosted_emma,
):
    agent = await initialize_hosted_emma(KESTREL_MULTI_AGENT_CONFIG=str(emma_override))
    roster = emma_override.read_text()
    new_data_dir = tmp_path / "agent_data" / "new-emma"
    new_data_dir.mkdir()
    (new_data_dir / "kestrel_prime.db").touch()
    emma_override.write_text(roster.replace("agent_data/Emma", "agent_data/new-emma"))

    with pytest.raises(ValueError, match="restart roster.*data_dir") as refused:
        await agent._restart_feature_policy(strict=True)
    assert str(new_data_dir.resolve()) in str(refused.value)
    assert str(emma_data_dir.resolve()) in str(refused.value)

    emma_override.write_text(roster.replace("agent_data/Emma", "agent_data/new-emma/../Emma"))
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == agent._allowed_features


@pytest.mark.asyncio
async def test_strict_restart_policy_checks_data_dir_after_discovery(
    tmp_path, emma_data_dir, initialize_hosted_emma,
):
    first = tmp_path / "first"
    second = tmp_path / "second"
    emma_data_dir.rename(first)
    second.mkdir()
    (second / "kestrel_prime.db").touch()
    emma_data_dir.symlink_to(first, target_is_directory=True)
    agent = await initialize_hosted_emma(KESTREL_MULTI_AGENT="1")
    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed is None

    emma_data_dir.unlink()
    emma_data_dir.symlink_to(second, target_is_directory=True)
    with pytest.raises(ValueError, match="restart roster.*data_dir") as refused:
        await agent._restart_feature_policy(strict=True)
    assert str(first.resolve()) in str(refused.value)
    assert str(second.resolve()) in str(refused.value)


@pytest.mark.asyncio
async def test_strict_restart_policy_accepts_case_alias_in_default_roster(
    tmp_path, emma_data_dir, emma_override, initialize_hosted_emma,
):
    alias = emma_data_dir.with_name("emma")
    if not alias.is_dir() or not alias.samefile(emma_data_dir):
        pytest.skip("temporary directory is on a case-sensitive filesystem")

    _write_emma_roster(tmp_path / "multi_agent.toml", data_dir="agent_data/emma")
    agent = await initialize_hosted_emma(KESTREL_MULTI_AGENT_CONFIG=str(emma_override))
    emma_override.unlink()

    allowed, _ = await agent._restart_feature_policy(strict=True)
    assert allowed == {"StrategicMemoryFeature"}


@pytest.mark.asyncio
async def test_strict_restart_policy_refuses_replaced_data_directory(
    tmp_path, emma_data_dir, initialize_hosted_emma,
):
    _write_emma_roster(tmp_path / "multi_agent.toml")
    agent = await initialize_hosted_emma()
    emma_data_dir.rename(tmp_path / "original-emma")
    emma_data_dir.mkdir()
    (emma_data_dir / "kestrel_prime.db").touch()

    with pytest.raises(ValueError, match="differs from running data_dir"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_strict_restart_policy_requires_directory_identity_from_initialization(
    tmp_path, monkeypatch, emma_data_dir, initialize_hosted_emma,
):
    from kestrel_sovereign.multi_agent.config import LocalAgentConfig

    _write_emma_roster(tmp_path / "multi_agent.toml")
    original_dir = tmp_path / "original-emma"
    validate_runtime = LocalAgentConfig.validate_runtime

    def remove_dir_after_validation(config, **kwargs):
        errors = validate_runtime(config, **kwargs)
        emma_data_dir.rename(original_dir)
        return errors

    monkeypatch.setattr(LocalAgentConfig, "validate_runtime", remove_dir_after_validation)
    agent = await initialize_hosted_emma()
    original_dir.rename(emma_data_dir)

    with pytest.raises(ValueError, match="directory identity was unavailable at initialization"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_strict_restart_policy_refuses_missing_enablement_store():
    agent = _UnionAgent(None, [])
    agent._feature_enablement_store = None

    with pytest.raises(ValueError, match="Feature enablement store is unavailable"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_strict_restart_policy_propagates_execution_authority_loss(monkeypatch):
    from kestrel_sovereign.execution_custody import ExecutionAuthorityError

    agent = _UnionAgent(None, [])

    async def lost_authority(_kind):
        raise ExecutionAuthorityError("execution authority lost")

    monkeypatch.setattr(agent, "get_enablement_deltas", lost_authority)

    with pytest.raises(ExecutionAuthorityError, match="execution authority lost"):
        await agent._restart_feature_policy(strict=True)


@pytest.mark.asyncio
async def test_union_no_deltas_equals_bootstrap():
    agent = _UnionAgent({"VoiceFeature", "MemoryFeature"}, [])
    eff = await agent._effective_allowed_features()
    assert eff == {"VoiceFeature", "MemoryFeature"}


@pytest.mark.asyncio
async def test_union_enabled_adds_disabled_removes():
    agent = _UnionAgent(
        {"VoiceFeature", "MemoryFeature"},
        [
            {"name": "WebSearchFeature", "state": "enabled"},
            {"name": "VoiceFeature", "state": "disabled"},
        ],
    )
    eff = await agent._effective_allowed_features()
    assert eff == {"MemoryFeature", "WebSearchFeature"}


@pytest.mark.asyncio
async def test_union_mandatory_cannot_be_disabled():
    from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
    mandatory = next(iter(MANDATORY_FEATURES))
    agent = _UnionAgent(
        {mandatory, "MemoryFeature"},
        [{"name": mandatory, "state": "disabled"}],
    )
    eff = await agent._effective_allowed_features()
    assert mandatory in eff  # delta cannot drop a mandatory feature


@pytest.mark.asyncio
async def test_union_none_bootstrap_passthrough():
    agent = _UnionAgent(None, [{"name": "X", "state": "enabled"}])
    assert await agent._effective_allowed_features() is None


@pytest.mark.asyncio
async def test_disabled_skip_applies_without_allowlist():
    # Bootstrap-less agent (None) must still honor a persisted disabled delta —
    # discover_features loads all, so the load loop skips these names.
    agent = _UnionAgent(None, [
        {"name": "WebSearchFeature", "state": "disabled"},
        {"name": "VoiceFeature", "state": "enabled"},
    ])
    disabled = await agent._disabled_feature_names()
    assert disabled == {"WebSearchFeature"}


@pytest.mark.asyncio
async def test_disabled_skip_never_includes_mandatory():
    from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
    mandatory = next(iter(MANDATORY_FEATURES))
    agent = _UnionAgent(None, [{"name": mandatory, "state": "disabled"}])
    assert mandatory not in await agent._disabled_feature_names()


# ---------------------------------------------------------------------------
# End-to-end primitive: host API writes a delta -> startup union reads it back
# (proves persist_feature_enablement -> get_enablement_deltas ->
# _effective_allowed_features round-trips through a real store, i.e. a change
# survives a "restart". The production callers — feature_add/remove + MCP — wire
# into persist_feature_enablement in the follow-up PRs.)
# ---------------------------------------------------------------------------
class _StoreBackedAgent:
    from kestrel_sovereign.kestrel_agent import KestrelAgent as _KA
    persist_feature_enablement = _KA.persist_feature_enablement
    get_enablement_deltas = _KA.get_enablement_deltas
    clear_feature_enablement = _KA.clear_feature_enablement
    _effective_allowed_features = _KA._effective_allowed_features

    def __init__(self, did, store, allowed):
        self.did = did
        self._feature_enablement_store = store
        self._allowed_features = allowed


@pytest.mark.asyncio
async def test_persist_then_union_reflects_change_across_restart(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "e2e.db"))
    await backend.connect()
    store = FeatureEnablementStore(backend)
    await store.initialize()
    try:
        # "Session 1": agent enables a non-bootstrap feature, disables a bootstrap one.
        a1 = _StoreBackedAgent("did:test:e2e", store, {"VoiceFeature"})
        await a1.persist_feature_enablement("feature", "WebSearchFeature", "enabled", actor="agent")
        await a1.persist_feature_enablement("feature", "VoiceFeature", "disabled", actor="agent")

        # "Session 2": a fresh agent object over the SAME db reflects the deltas.
        a2 = _StoreBackedAgent("did:test:e2e", store, {"VoiceFeature"})
        eff = await a2._effective_allowed_features()
        assert eff == {"WebSearchFeature"}  # voice disabled, websearch enabled — persisted

        # clearing reverts to the bootstrap default
        await a2.clear_feature_enablement("feature", "VoiceFeature")
        await a2.clear_feature_enablement("feature", "WebSearchFeature")
        assert await a2._effective_allowed_features() == {"VoiceFeature"}
    finally:
        await backend.close()
