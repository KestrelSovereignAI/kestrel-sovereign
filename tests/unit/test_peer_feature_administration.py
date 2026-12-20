"""Loading a feature on a peer from the admin agent's chat (#4601).

The admin load door must not reuse the *disable* rule: a class that can never
be disabled (mandatory or host-scope) is exactly a class a peer should be able
to gain. Host-scope classes take part in a host-wide protocol and are only ever
started at boot, so the door stages them for the peer's next restart instead
of activating them live. A genuine host disable or the peer's spawn mandate
still refuses the load, with a message that names the actual source.
"""

from types import SimpleNamespace

import pytest
from kestrel_sdk.tools.result import ToolResultStatus

from kestrel_sovereign.a2a.stores.unified.feature_enablement_store import (
    FeatureEnablementStore,
)
from kestrel_sovereign.feature_registry import (
    HostScopeFeatureError,
    feature_disable_refusal,
    host_scope_feature_classes,
)
from kestrel_sovereign.features import peer_administration
from kestrel_sovereign.kestrel_agent import (
    FeatureRoutesRequireStartup,
    KestrelAgent,
    MandatoryFeatureReadinessError,
)
from kestrel_sovereign.multi_agent.config import MANDATORY_FEATURES
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

HOST_SCOPE = sorted(host_scope_feature_classes())
PEER_DID = "did:test:peer"
BOOTSTRAP = frozenset({"MemoryFeature"})


def test_the_registry_still_declares_host_scope_classes():
    # Every parametrized test below is vacuous without at least one row.
    assert "RestartCoordinatorFeature" in HOST_SCOPE


class _Peer:
    """A running peer with the real enablement and boot-policy code."""

    persist_feature_enablement = KestrelAgent.persist_feature_enablement
    get_enablement_deltas = KestrelAgent.get_enablement_deltas
    _effective_allowed_features = KestrelAgent._effective_allowed_features
    _disabled_feature_names = KestrelAgent._disabled_feature_names

    def __init__(self, store, *, features=None, mandate=None):
        self.did = PEER_DID
        self.storage = None
        self._feature_enablement_store = store
        self._allowed_features = set(BOOTSTRAP)
        self._persisted_spawn_mandate = mandate
        self.features = dict(features or {})
        self.activated = []
        self.readied = []
        self.activation_error = None

    async def _activate_feature_runtime(
        self, feature, *, notify_ready, allow_new_web_routes
    ):
        self.activated.append(feature)
        if self.activation_error is not None:
            raise self.activation_error
        self.features[feature.name] = feature

    async def _notify_feature_runtime_ready(self, feature):
        self.readied.append(feature)


class _ApprovalQueue:
    def __init__(self):
        self.requests = []

    async def request_approval(self, feature, tool, details, **_kwargs):
        self.requests.append(details)
        return True, "once"


@pytest.fixture
async def store(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "enablement.db"))
    await backend.connect()
    enablement = FeatureEnablementStore(backend)
    await enablement.initialize()
    try:
        yield enablement
    finally:
        await backend.close()


@pytest.fixture
def host(tmp_path, monkeypatch):
    """No host-wide disables unless a test writes one."""
    from kestrel_sovereign import paths

    monkeypatch.setattr(paths, "project_dir", lambda: tmp_path)
    monkeypatch.delenv("KESTREL_DISABLED_FEATURES", raising=False)
    return tmp_path


@pytest.fixture
def admin(monkeypatch):
    """The designated admin, already resolved to the peer under test."""
    queue = _ApprovalQueue()
    security = SimpleNamespace(enabled=True, approval_queue=queue, permission_store=None)
    agent = SimpleNamespace(did="did:test:admin", features={"SecurityFeature": security})
    state = SimpleNamespace(target=None)

    monkeypatch.setattr(
        peer_administration,
        "_resolve_peer",
        lambda _admin, _name: ("sovereign", "peer", state.target),
    )

    async def settle(_agent, operation_factory, **_kwargs):
        return await operation_factory()

    monkeypatch.setattr(peer_administration, "_settle_feature_transition", settle)
    return SimpleNamespace(
        feature=SimpleNamespace(name="KestrelAdminFeature", agent=agent, enabled=True),
        queue=queue,
        state=state,
    )


async def _load(admin, target, feature_name):
    admin.state.target = target
    return await peer_administration.request_peer_feature_change(
        admin.feature, "kestrel_admin_load_feature", "peer", feature_name
    )


async def _enabled_deltas(store):
    return [
        delta["name"]
        for delta in await store.get_deltas(PEER_DID, "feature")
        if delta["state"] == "enabled"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("feature_name", HOST_SCOPE)
async def test_a_host_scope_feature_the_peer_lacks_is_staged_for_its_restart(
    feature_name, store, host, admin
):
    peer = _Peer(store)

    result = await _load(admin, peer, feature_name)

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["status"] == "pending_restart"
    assert result.data["restart_reason"] == "host_scope"
    assert f"{feature_name} will load on peer at its next restart" in result.confirmation
    assert "host-wide protocol" in result.confirmation
    assert "disabled" not in result.confirmation
    # Staged, never started live: its lifecycle only runs at boot.
    assert peer.activated == []
    assert peer.readied == []
    assert feature_name not in peer.features
    assert [details["operation"] for details in admin.queue.requests] == ["load"]
    assert await _enabled_deltas(store) == [feature_name]

    # The next boot of the same agent replays the delta onto its allowlist.
    restarted = _Peer(store)
    # Release branch: the boot policy is these two methods (main folds them into _restart_feature_policy).
    effective = await restarted._effective_allowed_features()
    disabled = await restarted._disabled_feature_names()
    assert feature_name in effective
    assert feature_name not in disabled


@pytest.mark.asyncio
async def test_staging_without_a_confirmed_delta_is_refused(host, admin):
    peer = _Peer(None)

    result = await _load(admin, peer, "RestartCoordinatorFeature")

    assert result.status is ToolResultStatus.ERROR
    assert "could not confirm its startup enablement" in result.error
    assert peer.activated == []


@pytest.mark.asyncio
async def test_staging_requires_the_class_to_be_available_on_the_host(
    store, host, admin, monkeypatch
):
    monkeypatch.setattr(peer_administration, "discover_feature_selections", dict)
    monkeypatch.setattr(
        peer_administration, "get_installed_feature_runtime", lambda _name: None
    )
    peer = _Peer(store)

    result = await _load(admin, peer, "RestartCoordinatorFeature")

    assert result.status is ToolResultStatus.ERROR
    assert "not installed on the host" in result.error
    assert await _enabled_deltas(store) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["env", "toml"])
async def test_a_host_disabled_feature_is_refused_naming_the_list(
    source, store, host, admin, monkeypatch
):
    if source == "env":
        monkeypatch.setenv("KESTREL_DISABLED_FEATURES", "RestartCoordinatorFeature")
    else:
        (host / "kestrel.toml").write_text(
            '[features]\ndisabled = ["RestartCoordinatorFeature"]\n'
        )
    peer = _Peer(store)

    result = await _load(admin, peer, "RestartCoordinatorFeature")

    assert result.status is ToolResultStatus.ERROR
    assert "KESTREL_DISABLED_FEATURES" in result.error
    assert "[features].disabled" in result.error
    assert admin.queue.requests == []
    assert await _enabled_deltas(store) == []


@pytest.mark.asyncio
async def test_a_host_disable_made_during_approval_still_refuses(
    store, host, admin, monkeypatch
):
    approve = admin.queue.request_approval

    async def disable_while_pending(*args, **kwargs):
        monkeypatch.setenv("KESTREL_DISABLED_FEATURES", "RestartCoordinatorFeature")
        return await approve(*args, **kwargs)

    admin.queue.request_approval = disable_while_pending
    peer = _Peer(store)

    result = await _load(admin, peer, "RestartCoordinatorFeature")

    assert result.status is ToolResultStatus.ERROR
    assert "KESTREL_DISABLED_FEATURES" in result.error
    assert len(admin.queue.requests) == 1
    assert await _enabled_deltas(store) == []


@pytest.mark.asyncio
async def test_a_feature_outside_the_spawn_mandate_is_refused(store, host, admin):
    peer = _Peer(store, mandate=SimpleNamespace(features_allowed=["MemoryFeature"]))

    result = await _load(admin, peer, "RestartCoordinatorFeature")

    assert result.status is ToolResultStatus.ERROR
    assert "mandate" in result.error
    assert admin.queue.requests == []
    assert await _enabled_deltas(store) == []


@pytest.mark.asyncio
async def test_a_mandatory_feature_the_peer_runs_is_already_enabled(store, host, admin):
    name = min(MANDATORY_FEATURES)
    loaded = SimpleNamespace(name=name, enabled=True)
    peer = _Peer(store, features={name: loaded})

    result = await _load(admin, peer, name)

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["status"] == "already_enabled"
    assert peer.activated == []


@pytest.mark.asyncio
async def test_an_ordinary_feature_still_loads_live(store, host, admin, monkeypatch):
    candidate = SimpleNamespace(name="OrdinaryFeature", enabled=True)
    monkeypatch.setattr(
        peer_administration, "_load_candidate", lambda _target, _name: candidate
    )
    peer = _Peer(store)

    result = await _load(admin, peer, "OrdinaryFeature")

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["status"] == "enabled"
    assert peer.activated == [candidate]
    assert peer.readied == [candidate]
    assert await _enabled_deltas(store) == ["OrdinaryFeature"]


@pytest.mark.asyncio
async def test_an_ordinary_feature_with_new_routes_is_staged(
    store, host, admin, monkeypatch
):
    candidate = SimpleNamespace(name="RoutedFeature", enabled=True)
    monkeypatch.setattr(
        peer_administration, "_load_candidate", lambda _target, _name: candidate
    )
    peer = _Peer(store)
    peer.activation_error = FeatureRoutesRequireStartup("RoutedFeature")

    result = await _load(admin, peer, "RoutedFeature")

    assert result.status is ToolResultStatus.OK, result.error
    assert result.data["status"] == "pending_restart"
    assert result.data["restart_reason"] == "web_routes"
    assert "RoutedFeature will load on peer at its next restart" in result.confirmation
    assert "web routes" in result.confirmation
    assert peer.readied == []
    assert await _enabled_deltas(store) == ["RoutedFeature"]


@pytest.mark.asyncio
@pytest.mark.parametrize("feature_name", [*HOST_SCOPE, min(MANDATORY_FEATURES)])
@pytest.mark.parametrize("operation", ["configure", "permissions"])
async def test_a_protected_feature_still_cannot_be_changed_on_a_peer(
    feature_name, operation, store, host, admin
):
    # Only loading is opened. Settings and tool permissions of a class that
    # protects every agent stay out of the admin's reach, as before #4601.
    loaded = SimpleNamespace(name=feature_name, enabled=True, config_schema={})
    peer = _Peer(store, features={feature_name: loaded})
    admin.state.target = peer
    if operation == "configure":
        result = await peer_administration.request_peer_feature_change(
            admin.feature,
            "kestrel_admin_configure_feature",
            "peer",
            feature_name,
            {"enabled": True},
        )
    else:
        result = await peer_administration.request_peer_feature_change(
            admin.feature,
            "kestrel_admin_set_permissions",
            "peer",
            feature_name,
            permissions={"some_tool": "allow"},
        )

    assert result.status is ToolResultStatus.ERROR
    assert "protects this feature on every agent" in result.error
    assert "disabled" not in result.error
    assert admin.queue.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("feature_name", [*HOST_SCOPE, *sorted(MANDATORY_FEATURES)])
async def test_disabling_a_protected_feature_is_still_refused(feature_name, store):
    peer = _Peer(store)

    assert feature_disable_refusal(feature_name) is not None
    with pytest.raises((HostScopeFeatureError, MandatoryFeatureReadinessError)):
        await peer.persist_feature_enablement("feature", feature_name, "disabled")
    assert await store.get_deltas(PEER_DID, "feature") == []
