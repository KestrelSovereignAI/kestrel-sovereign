"""Doctrine-anchoring must survive the privacy graph boundary in volatile modes.

Regression for #2672 finding P3. The dispatcher anchors the doctrine bundle on
the agent identity node on the first full-constitution signal
(``_ensure_doctrine_bundle_anchored`` → ``anchor_doctrine_bundle`` →
``agent.storage.add_node(agent_node)``). That write carries the governance
fields ``doctrine_bundle_hash`` / ``doctrine_bundle_files`` /
``doctrine_bundle_anchored_at``.

An earlier #2672 revision omitted ``doctrine_bundle_files`` /
``doctrine_bundle_anchored_at`` from the control-plane schema, so in EPHEMERAL /
ISOLATED the write raised ``PrivacyViolationError``, the dispatcher swallowed it
as non-fatal, and the anchor never persisted — silently disabling doctrine-drift
detection for born-volatile agents.

This drives the REAL anchor primitive through a REAL privacy-enforcing wrapper in
a volatile mode and asserts the anchor persists on the durable agent node.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_sovereign.agent.doctrine_bundle import (
    PROP_BUNDLE_ANCHORED_AT,
    PROP_BUNDLE_FILES,
    PROP_BUNDLE_HASH,
    PROP_BUNDLE_INPUT_ROLES,
    anchor_doctrine_bundle,
)
from kestrel_sovereign.agent.constitution import ConstitutionMixin
from kestrel_sovereign.features.bootstrap.loader import BootstrapLoader
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.async_graph_store import GraphNode
from kestrel_sovereign.storage.privacy_wrapper import (
    DurablePersistenceGate,
    PrivacyEnforcingStorage,
)
from kestrel_sdk.signals import Status
from tests.unit.test_signals_dispatcher_constitution_injection import (
    _AuditingAgent, _cognition_reg, _drain, _make_dispatcher, _signal,
)


AGENT_ID = "did:test:doctrine-anchor"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_project(root: Path) -> Path:
    """Minimal project root with the DEFAULT_ANCHORED_PATHS doctrine files."""
    _write(root / "docs" / "principles" / "KESTREL_CONSTITUTION.md",
           "Article I. Identity rules.\n")
    _write(root / "docs" / "TORTOISE_DOCTRINE.md",
           "Slow is smooth. Smooth is fast.\n")
    _write(root / "AGENTS.md", "Agent conventions live here.\n")
    return root


class _Agent:
    """The minimal agent shape ``anchor_doctrine_bundle`` consumes."""

    def __init__(self, storage):
        self.agent_id = AGENT_ID
        self.storage = storage


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PrivacyMode.EPHEMERAL, PrivacyMode.ISOLATED])
async def test_doctrine_anchor_persists_in_volatile_mode(tmp_path, mode):
    """The doctrine bundle anchors (and PERSISTS) through the privacy wrapper in a
    volatile mode — the write carries ``doctrine_bundle_files`` /
    ``doctrine_bundle_anchored_at``, which the reconciled control-plane schema now
    admits via the trusted path (#2672 finding P3)."""
    project = _make_project(tmp_path / "project")

    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        # Seed the agent identity node as a prior (persistent) stint would.
        await raw.add_node(
            GraphNode(
                node_id=AGENT_ID,
                node_type="agent",
                label="Kestrel",
                # A realistic 64-hex SHA-256 constitution hash — the per-field
                # validator (#2672 review P1) rejects a non-hash in this field.
                properties={
                    "name": "Kestrel",
                    "constitution_hash": "b" * 64,
                },
            )
        )

        wrapper = PrivacyEnforcingStorage(raw, mode)
        agent = _Agent(wrapper)

        # This is the primitive the dispatcher's first full-constitution signal
        # drives. It must NOT raise, and it must persist the anchor.
        snapshot = await anchor_doctrine_bundle(
            agent, project_root=project, bootstrap_files=OrderedDict()
        )

        stored = await raw.get_node(AGENT_ID)
        assert stored is not None
        # The anchor persisted: hash + file list + timestamp are all durable, so
        # the dispatcher's subsequent drift check has an anchored hash to compare.
        assert stored.properties.get(PROP_BUNDLE_HASH) == snapshot.hash
        assert stored.properties.get(PROP_BUNDLE_FILES) == list(snapshot.files)
        assert stored.properties.get(PROP_BUNDLE_ANCHORED_AT)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    PrivacyMode.EPHEMERAL, PrivacyMode.ISOLATED, PrivacyMode.DEIDENTIFIED,
])
async def test_volatile_first_anchor_omits_new_source_provenance(tmp_path, mode):
    project = _make_project(tmp_path / "project")
    data = tmp_path / "agent-data"
    data.mkdir()
    target = data / "private-tools.md"
    target.write_text("Private local tools\n")
    (data / "TOOLS.md").symlink_to(target)
    loader = BootstrapLoader(agent_data_path=str(data))

    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        await raw.add_node(GraphNode(
            node_id=AGENT_ID, node_type="agent", label="Kestrel",
            properties={"constitution_hash": "b" * 64},
        ))
        agent = _Agent(PrivacyEnforcingStorage(raw, mode))
        agent.context_builder = SimpleNamespace(_bootstrap_loader=loader)

        snapshot = await anchor_doctrine_bundle(
            agent, project_root=project,
            bootstrap_files=OrderedDict(loader.load()),
        )

        stored = await raw.get_node(AGENT_ID)
        assert stored.properties[PROP_BUNDLE_HASH] == snapshot.hash
        assert PROP_BUNDLE_INPUT_ROLES not in stored.properties
        assert str(target) not in str(stored.properties)


@pytest.mark.asyncio
async def test_first_anchor_holds_privacy_gate_through_commit(tmp_path, monkeypatch):
    project = _make_project(tmp_path / "project")
    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        await raw.add_node(GraphNode(
            node_id=AGENT_ID, node_type="agent", label="Kestrel", properties={},
        ))
        wrapper = PrivacyEnforcingStorage(raw, PrivacyMode.NORMAL)
        agent = _Agent(wrapper)
        gate = DurablePersistenceGate()
        agent._get_durable_persistence_gate = lambda: gate
        entered = asyncio.Event()
        release = asyncio.Event()
        original = raw.compare_and_swap_node

        async def paused_swap(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(raw, "compare_and_swap_node", paused_swap)
        anchor = asyncio.create_task(anchor_doctrine_bundle(
            agent, project_root=project, bootstrap_files=OrderedDict(),
        ))
        await asyncio.wait_for(entered.wait(), 5)

        async def transition():
            async with gate.exclusive():
                wrapper.set_privacy_mode(PrivacyMode.ISOLATED)

        change = asyncio.create_task(transition())
        await asyncio.sleep(0)
        assert not change.done()
        release.set()
        await asyncio.wait_for(anchor, 5)
        await asyncio.wait_for(change, 5)
        assert (await raw.get_node(AGENT_ID)).properties[PROP_BUNDLE_INPUT_ROLES]


@pytest.mark.asyncio
async def test_first_anchor_captures_bootstrap_bytes_and_source_together(tmp_path, monkeypatch):
    project = _make_project(tmp_path / "project")
    data = tmp_path / "agent-data"
    data.mkdir()
    first = data / "first-tools.md"
    second = data / "second-tools.md"
    first.write_text("First tools\n")
    second.write_text("Second tools\n")
    alias = data / "TOOLS.md"
    alias.symlink_to(first)
    loader = BootstrapLoader(agent_data_path=str(data), file_order=["TOOLS.md"])
    files = OrderedDict(loader.load())
    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        await raw.add_node(GraphNode(
            node_id=AGENT_ID, node_type="agent", label="Kestrel", properties={},
        ))
        agent = _Agent(PrivacyEnforcingStorage(raw, PrivacyMode.NORMAL))
        agent.context_builder = SimpleNamespace(_bootstrap_loader=loader)
        original = agent.storage.get_node

        async def reloaded_read(*args, **kwargs):
            alias.unlink()
            alias.symlink_to(second)
            loader.reload()
            return await original(*args, **kwargs)

        monkeypatch.setattr(agent.storage, "get_node", reloaded_read)
        await anchor_doctrine_bundle(
            agent, project_root=project, bootstrap_files=files,
        )
        roles = (await raw.get_node(AGENT_ID)).properties[PROP_BUNDLE_INPUT_ROLES]
        tools_source = roles["bootstrap_sources"][roles["bootstrap_names"].index("TOOLS.md")]
        assert str(first) in tools_source
        assert str(second) not in tools_source


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    PrivacyMode.EPHEMERAL, PrivacyMode.ISOLATED, PrivacyMode.DEIDENTIFIED,
])
async def test_full_doctrine_first_wake_anchors_in_volatile_mode(tmp_path, mode):
    project = _make_project(tmp_path / "project")
    template = tmp_path / "signal.md"
    template.write_text("A full-doctrine signal: {payload}")

    class Agent(_AuditingAgent):
        def __init__(self, storage):
            super().__init__(did=AGENT_ID, constitution_hash="b" * 64)
            self.agent_id = AGENT_ID
            self.storage = storage
            self.context_builder = SimpleNamespace(_bootstrap_files=OrderedDict())

        async def _resolve_project_root_for_doctrine(self):
            return project

        async def compute_live_doctrine_bundle_hash(self):
            return await ConstitutionMixin.compute_live_doctrine_bundle_hash(self)

        async def ensure_doctrine_bundle_anchored(self):
            return await ConstitutionMixin.ensure_doctrine_bundle_anchored(self)

        async def get_anchored_doctrine_bundle_hash(self):
            return await ConstitutionMixin.get_anchored_doctrine_bundle_hash(self)

    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        await raw.add_node(GraphNode(
            node_id=AGENT_ID, node_type="agent", label="Kestrel",
            properties={"constitution_hash": "b" * 64},
        ))
        agent = Agent(PrivacyEnforcingStorage(raw, mode))
        environment = await _make_dispatcher(tmp_path, agent)
        try:
            environment.registry.register(_cognition_reg(
                template, name="first_doctrine_turn", constitution_injection="full",
            ))
            result = await environment.dispatcher.dispatch_signal(
                _signal("first_doctrine_turn", target=AGENT_ID)
            )
            await _drain(environment)
            assert result.status == Status.OK, result.error
            assert len(agent.process_input_calls) == 1
            stored = await raw.get_node(AGENT_ID)
            assert stored.properties[PROP_BUNDLE_HASH]
            assert PROP_BUNDLE_INPUT_ROLES not in stored.properties
        finally:
            await environment.backend.close()


@pytest.mark.asyncio
async def test_doctrine_anchor_is_idempotent_in_volatile_mode(tmp_path):
    """A second anchor with the same bundle is a no-op and does not raise — the
    idempotent path also survives the volatile-mode graph boundary."""
    project = _make_project(tmp_path / "project")

    async with AsyncStorage(str(tmp_path / "kestrel.db"), agent_id=AGENT_ID) as raw:
        await raw.add_node(
            GraphNode(
                node_id=AGENT_ID,
                node_type="agent",
                label="Kestrel",
                properties={"name": "Kestrel"},
            )
        )
        wrapper = PrivacyEnforcingStorage(raw, PrivacyMode.EPHEMERAL)
        agent = _Agent(wrapper)

        first = await anchor_doctrine_bundle(
            agent, project_root=project, bootstrap_files=OrderedDict()
        )
        second = await anchor_doctrine_bundle(
            agent, project_root=project, bootstrap_files=OrderedDict()
        )
        assert first.hash == second.hash
        stored = await raw.get_node(AGENT_ID)
        assert stored.properties.get(PROP_BUNDLE_HASH) == first.hash
