"""A Sovereign recovery command ratifies the exact live doctrine bundle."""

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kestrel_sovereign.agent.doctrine_bundle import (
    DoctrineBundleError,
    DoctrineBundleDriftError,
    anchor_doctrine_bundle,
    compute_doctrine_bundle_hash,
    reanchor_doctrine_bundle,
    resolve_anchored_paths,
    verify_doctrine_bundle,
)
from kestrel_sovereign.agent.constitution import ConstitutionMixin
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.command_handler import CommandHandler
from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.async_graph_store import GraphNode
from kestrel_sdk.signals import Status
from tests.unit.test_signals_dispatcher_constitution_injection import (
    _AuditingAgent, _cognition_reg, _drain, _make_dispatcher, _signal,
)


DID = "did:test:doctrine-command"


def _agent(storage, root, bootstrap):
    return SimpleNamespace(
        agent_id=DID,
        storage=storage,
        _resolve_project_root_for_doctrine=AsyncMock(return_value=root),
        context_builder=SimpleNamespace(_bootstrap_files=bootstrap),
    )


def _checkout(root):
    root.mkdir()
    (root / "AGENTS.md").write_text("Old contributor guidance\n")
    doctrine = root / "docs" / "TORTOISE_DOCTRINE.md"
    doctrine.parent.mkdir()
    doctrine.write_text("Slow is smooth.\n")
    constitution = root / "doctrine" / "constitutions" / "v1" / "KESTREL_CONSTITUTION.md"
    constitution.parent.mkdir(parents=True)
    constitution.write_text("Original constitution\n")


@pytest.mark.asyncio
async def test_sovereign_reanchor_repairs_existing_receipt_with_exact_live_inputs(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    bootstrap = OrderedDict([
        ("SOUL.md", "The agent's identity\n"),
        ("STRATEGY_DECISION_INDEX", "A rendered decision index\n"),
    ])
    db = tmp_path / "agent.db"
    async with AsyncStorage(str(db), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, bootstrap)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        (root / "AGENTS.md").write_text("New contributor guidance\n")
        with pytest.raises(DoctrineBundleDriftError):
            await verify_doctrine_bundle(
                agent, project_root=root, bootstrap_files=bootstrap,
            )

        handler = CommandHandler(agent)
        unauthorized = await handler.handle("!reanchor-doctrine", caller=None)
        assert "Unauthorized" in unauthorized
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash

        preview = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        assert before.hash in preview and candidate.hash in preview
        assert "STRATEGY_DECISION_INDEX" in preview

        invalid = await handler.handle(
            "!reanchor-doctrine " + "0" * 64,
            caller=CallerContext.sovereign(),
        )
        assert "Nothing was written" in invalid
        short = await handler.handle(
            "!reanchor-doctrine " + candidate.hash[:8],
            caller=CallerContext.sovereign(),
        )
        assert "exact 64-character" in short
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash

        accepted = await handler.handle(
            f"!reanchor-doctrine {candidate.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        node = await storage.get_node(DID)
        assert node.properties["doctrine_bundle_hash"] == candidate.hash
        assert node.properties["doctrine_bundle_reanchor"]["old_hash"] == before.hash
        assert node.properties["doctrine_bundle_reanchor"]["new_hash"] == candidate.hash
        assert await verify_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        ) == candidate

        (root / "AGENTS.md").write_text("Third contributor guidance\n")
        next_candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        accepted_again = await handler.handle(
            f"!reanchor-doctrine {next_candidate.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted_again
        history = (await storage.get_node(DID)).properties["doctrine_bundle_reanchor_history"]
        assert history[0]["receipt"]["new_hash"] == candidate.hash
        assert history[0]["superseded_by_doctrine_bundle_hash"] == next_candidate.hash

    async with AsyncStorage(str(db), agent_id=DID) as reopened:
        assert await verify_doctrine_bundle(
            _agent(reopened, root, bootstrap),
            project_root=root, bootstrap_files=bootstrap,
        ) == next_candidate


@pytest.mark.asyncio
async def test_reanchor_refuses_missing_runtime_inputs(tmp_path):
    agent = SimpleNamespace(
        _resolve_project_root_for_doctrine=AsyncMock(return_value=None),
    )
    handler = CommandHandler(agent)
    result = await handler.handle(
        "!reanchor-doctrine " + "a" * 64,
        caller=CallerContext.sovereign(),
    )
    assert "no project root" in result


@pytest.mark.asyncio
async def test_reanchor_refuses_missing_anchor_and_checkout_doctrine(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        handler = CommandHandler(agent)
        unanchored = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "no existing doctrine anchor" in unanchored

        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "docs" / "TORTOISE_DOCTRINE.md").unlink()
        missing = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Required checkout doctrine file is missing" in missing
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_input", ["unreadable", "invalid-utf8"])
async def test_reanchor_refuses_doctrine_that_cannot_enter_prompts(
    tmp_path, monkeypatch, bad_input,
):
    root = tmp_path / "checkout"
    _checkout(root)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        target = root / "AGENTS.md"
        if bad_input == "invalid-utf8":
            target.write_bytes(b"\xff\xfeA\x00")
        else:
            original_read = Path.read_bytes

            def refuse_target(path):
                if path == target:
                    raise PermissionError("access denied")
                return original_read(path)

            monkeypatch.setattr(Path, "read_bytes", refuse_target)

        permissive = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "cannot be read" in preview or "not UTF-8" in preview
        ratification = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {permissive.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "cannot be read" in ratification or "not UTF-8" in ratification
        with pytest.raises(DoctrineBundleError, match="cannot be read|not UTF-8"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(),
                expected_hash=permissive.hash,
                authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_reanchor_writes_the_agents_runtime_backend(tmp_path, db_backend):
    root = tmp_path / "checkout"
    _checkout(root)
    async with AsyncStorage(backend=db_backend, agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Runtime-bound agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated runtime doctrine\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in result
        properties = (await storage.get_node(DID)).properties
        assert properties["doctrine_bundle_hash"] == candidate.hash
        assert properties["doctrine_bundle_reanchor"]["old_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_restores_full_doctrine_dispatch(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    template = tmp_path / "signal.md"
    template.write_text("A full-doctrine signal: {payload}")
    bootstrap = OrderedDict([("SOUL.md", "Agent identity\n")])

    class LiveDoctrineAgent(_AuditingAgent):
        def __init__(self, storage):
            super().__init__(did=DID, constitution_hash="constitution-hash")
            self.agent_id = DID
            self.storage = storage
            self.context_builder = SimpleNamespace(_bootstrap_files=bootstrap)

        async def _resolve_project_root_for_doctrine(self):
            return root

        async def get_anchored_doctrine_bundle_hash(self):
            return await ConstitutionMixin.get_anchored_doctrine_bundle_hash(self)

        async def compute_live_doctrine_bundle_hash(self):
            return await ConstitutionMixin.compute_live_doctrine_bundle_hash(self)

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Dispatching agent", properties={},
        ))
        agent = LiveDoctrineAgent(storage)
        await anchor_doctrine_bundle(agent, project_root=root, bootstrap_files=bootstrap)
        environment = await _make_dispatcher(tmp_path, agent)
        try:
            environment.registry.register(_cognition_reg(
                template, name="doctrine_turn", constitution_injection="full",
            ))
            (root / "AGENTS.md").write_text("Changed governance guidance\n")
            dropped = await environment.dispatcher.dispatch_signal(
                _signal("doctrine_turn", target=DID)
            )
            await _drain(environment)
            assert dropped.status == Status.DROPPED_VALIDATION
            assert "doctrine_bundle_drift" in (dropped.error or "")

            candidate = compute_doctrine_bundle_hash(
                anchored_files=resolve_anchored_paths(project_root=root),
                bootstrap_files=bootstrap,
            )
            ratified = await CommandHandler(agent).handle(
                f"!reanchor-doctrine {candidate.hash}",
                caller=CallerContext.sovereign(),
            )
            assert "Doctrine bundle re-anchored" in ratified
            delivered = await environment.dispatcher.dispatch_signal(
                _signal("doctrine_turn", target=DID)
            )
            await _drain(environment)
            assert delivered.status == Status.OK
            assert len(agent.process_input_calls) == 1
        finally:
            await environment.backend.close()
