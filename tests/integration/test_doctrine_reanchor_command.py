"""A Sovereign recovery command ratifies the exact live doctrine bundle."""

from collections import OrderedDict
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
import asyncio
import errno
import json
import os
from pathlib import Path
import re
import sqlite3
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from kestrel_sovereign.agent import doctrine_bundle
from kestrel_sovereign.agent.doctrine_bundle import (
    DoctrineBundleError,
    DoctrineBundleDriftError,
    anchor_doctrine_bundle,
    compute_doctrine_bundle_hash,
    compute_ratifiable_doctrine_bundle,
    doctrine_input_roles,
    reanchor_doctrine_bundle,
    resolve_anchored_paths,
    verify_doctrine_bundle,
)
from kestrel_sovereign.agent.constitution import ConstitutionMixin
from kestrel_sovereign.agent.context_builder import ContextBuilder
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.command_handler import CommandHandler
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.features.bootstrap.loader import (
    BootstrapLoader, RenderedSection, configured_bootstrap_budgets,
)
from kestrel_sovereign.features.bootstrap.feature import BootstrapFeature
from kestrel_sovereign.features.strategic_memory.prompt_index import decision_index_section
from kestrel_sovereign.storage import AsyncStorage
from kestrel_sovereign.storage.async_graph_store import GraphNode
from kestrel_sovereign.storage.db.interface import QueryError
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


async def _preview_token(agent):
    preview = await CommandHandler(agent).handle(
        "!reanchor-doctrine", caller=CallerContext.sovereign(),
    )
    assert "Source confirmation token: " in preview, preview
    return preview.split("Source confirmation token: ", 1)[1].splitlines()[0]


class _LoaderBuilder:
    def __init__(self, loader):
        self._bootstrap_loader = loader

    @property
    def _bootstrap_files(self):
        return self._bootstrap_loader.load()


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
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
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
            f"!reanchor-doctrine {next_candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted_again
        history = (await storage.get_node(DID)).properties["doctrine_bundle_reanchor_history"]
        assert history[0]["anchor"]["hash"] == before.hash
        assert history[0]["anchor"]["files"] == before.files
        assert history[0]["anchor"]["input_roles"]["bootstrap_names"] == list(bootstrap)
        assert history[0]["receipt"] is None
        assert history[1]["receipt"]["new_hash"] == candidate.hash
        assert history[1]["anchor"]["files"] == candidate.files
        assert history[1]["anchor"]["input_roles"]["bootstrap_names"] == list(bootstrap)
        assert history[1]["superseded_by_doctrine_bundle_hash"] == next_candidate.hash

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
        refused = set()
        if bad_input == "invalid-utf8":
            target.write_bytes(b"\xff\xfeA\x00")
        else:
            # The receipt reader opens with Path.open; ratification opens
            # without blocking through os.open. Refuse the target to both.
            def refusing(opener, original):
                def refuse_target(path, *args, **kwargs):
                    if path == target:
                        refused.add(opener)
                        raise PermissionError("access denied")
                    return original(path, *args, **kwargs)
                return refuse_target

            monkeypatch.setattr(Path, "open", refusing("Path.open", Path.open))
            monkeypatch.setattr(os, "open", refusing("os.open", os.open))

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
        assert refused == ({"Path.open", "os.open"} if bad_input == "unreadable" else set())
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper_slot", ["archive", "legacy", "archive-edited"])
async def test_reanchor_refuses_navigation_page_in_place_of_archived_constitution(
    tmp_path, wrapper_slot,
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
        archive = root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"
        if wrapper_slot == "legacy":
            archive.unlink()
            bookmark = root / "docs/principles/KESTREL_CONSTITUTION.md"
        else:
            bookmark = archive
        bookmark.parent.mkdir(parents=True, exist_ok=True)
        wrapper = (
            Path(__file__).resolve().parents[2] / "docs/principles/KESTREL_CONSTITUTION.md"
        ).read_bytes()
        bookmark.write_bytes(wrapper + (b"\n" if wrapper_slot == "archive-edited" else b""))
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        if wrapper_slot == "legacy":
            assert "Previously anchored archived first-edition Constitution is missing" in preview
        else:
            assert "navigation page cannot replace it" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("move_checkout", [False, True])
async def test_reanchor_refuses_missing_previously_anchored_extra(
    tmp_path, move_checkout,
):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "operator" / "EXTRA.md"
    extra.parent.mkdir()
    extra.write_text("Operator doctrine\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": ["operator/EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        assert str(extra) in (await storage.get_node(DID)).properties["doctrine_bundle_files"]
        if move_checkout:
            moved = tmp_path / "moved-checkout"
            root.rename(moved)
            root = moved
            extra = root / "operator" / "EXTRA.md"
            agent._resolve_project_root_for_doctrine.return_value = root
        extra.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in preview
        permissive = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(
                project_root=root, extra_paths=["operator/EXTRA.md"],
            ),
            bootstrap_files=OrderedDict(),
        )
        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(),
                expected_hash=permissive.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_legacy_relative_checkout_receipt_retains_missing_extra(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "TEAM.md"
    extra.write_text("Team doctrine\n")
    monkeypatch.chdir(tmp_path)
    relative_root = Path("checkout")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Relative checkout",
            properties={"doctrine_anchored_paths": ["TEAM.md"]},
        ))
        agent = _agent(storage, relative_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        legacy_files = [
            str(relative_root / Path(path).relative_to(root))
            for path in before.files
        ]
        assert "checkout/TEAM.md" in legacy_files
        node.properties["doctrine_bundle_files"] = legacy_files
        node.properties.pop("doctrine_bundle_input_roles")
        await storage.add_node(node)
        extra.unlink()
        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            compute_ratifiable_doctrine_bundle(
                project_root=relative_root, extra_paths=["TEAM.md"],
                bootstrap_files=OrderedDict(),
                previously_anchored_files=legacy_files,
            )


def test_checkout_extra_cannot_shadow_loaded_bootstrap(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "SOUL.md").write_text("Checkout replacement\n")
    with pytest.raises(DoctrineBundleError, match="shadows a bootstrap input"):
        compute_ratifiable_doctrine_bundle(
            project_root=root, extra_paths=["SOUL.md"],
            bootstrap_files=OrderedDict([("SOUL.md", "Canonical identity\n")]),
        )


@pytest.mark.asyncio
async def test_first_anchor_refuses_checkout_extra_shadowing_soul(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "SOUL.md").write_text("Checkout replacement\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent",
            properties={"doctrine_anchored_paths": ["SOUL.md"]},
        ))
        agent = _agent(storage, root, OrderedDict([("SOUL.md", "Canonical identity\n")]))
        with pytest.raises(DoctrineBundleError, match="shadows a bootstrap input"):
            await anchor_doctrine_bundle(
                agent, project_root=root,
                bootstrap_files=OrderedDict([("SOUL.md", "Canonical identity\n")]),
            )
        assert "doctrine_bundle_hash" not in (await storage.get_node(DID)).properties


@pytest.mark.asyncio
async def test_missing_checkout_extra_does_not_shadow_bootstrap(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    bootstrap = OrderedDict([("TOOLS.md", "Loaded tools\n")])
    extra_paths = ["optional/TOOLS.md"]
    candidate = compute_ratifiable_doctrine_bundle(
        project_root=root, extra_paths=extra_paths, bootstrap_files=bootstrap,
    )
    assert "TOOLS.md" in candidate.files
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent",
            properties={"doctrine_anchored_paths": extra_paths},
        ))
        agent = _agent(storage, root, bootstrap)
        anchored = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        assert anchored.hash == candidate.hash


@pytest.mark.asyncio
async def test_heartbeat_bootstrap_does_not_shadow_checkout_extra(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "HEARTBEAT.md").write_text("Checkout heartbeat doctrine\n")
    bootstrap = OrderedDict([("HEARTBEAT.md", "Agent heartbeat instructions\n")])
    candidate = compute_ratifiable_doctrine_bundle(
        project_root=root, extra_paths=["HEARTBEAT.md"], bootstrap_files=bootstrap,
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent",
            properties={"doctrine_anchored_paths": ["HEARTBEAT.md"]},
        ))
        agent = _agent(storage, root, bootstrap)
        anchored = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        assert anchored.hash == candidate.hash


@pytest.mark.asyncio
async def test_hash_only_constitution_extra_does_not_shadow_bootstrap(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "special" / "KESTREL_CONSTITUTION.md"
    extra.parent.mkdir()
    extra.write_text("Extra archive\n")
    bootstrap = OrderedDict([("KESTREL_CONSTITUTION.md", "Bootstrap archive\n")])
    candidate = compute_ratifiable_doctrine_bundle(
        project_root=root, extra_paths=["special/KESTREL_CONSTITUTION.md"],
        bootstrap_files=bootstrap,
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent",
            properties={"doctrine_anchored_paths": ["special/KESTREL_CONSTITUTION.md"]},
        ))
        agent = _agent(storage, root, bootstrap)
        anchored = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        assert anchored.hash == candidate.hash


@pytest.mark.asyncio
async def test_moved_checkout_retains_missing_symlink_target_extra(tmp_path):
    old_root = tmp_path / "old-checkout"
    _checkout(old_root)
    target = old_root / "targets" / "TEAM.md"
    target.parent.mkdir()
    target.write_text("Team doctrine\n")
    alias = old_root / "alias" / "TEAM.md"
    alias.parent.mkdir()
    alias.symlink_to(target)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Symlink extra",
            properties={"doctrine_anchored_paths": ["alias/TEAM.md"]},
        ))
        agent = _agent(storage, old_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=old_root, bootstrap_files=OrderedDict(),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["source_targets"][-1] == str(target)
        new_root = tmp_path / "new-checkout"
        old_root.rename(new_root)
        (new_root / "alias" / "TEAM.md").unlink()
        (new_root / "targets" / "TEAM.md").unlink()
        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            compute_ratifiable_doctrine_bundle(
                project_root=new_root, extra_paths=["targets/TEAM.md"],
                bootstrap_files=OrderedDict(),
                previously_anchored_files=before.files,
                previous_input_roles=roles,
            )


@pytest.mark.asyncio
async def test_moved_symlinked_checkout_retains_missing_physical_target_extra(tmp_path):
    old_root = tmp_path / "old-checkout"
    _checkout(old_root)
    logical_root = tmp_path / "logical-checkout"
    logical_root.symlink_to(old_root, target_is_directory=True)
    target = old_root / "targets" / "TEAM.md"
    target.parent.mkdir()
    target.write_text("Team doctrine\n")
    alias = logical_root / "alias" / "TEAM.md"
    alias.parent.mkdir()
    alias.symlink_to(target)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Symlinked checkout extra",
            properties={"doctrine_anchored_paths": ["alias/TEAM.md"]},
        ))
        agent = _agent(storage, logical_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=logical_root, bootstrap_files=OrderedDict(),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["checkout_root"] == str(logical_root)
        assert roles["source_targets"][-1] == str(target)

        new_root = tmp_path / "new-checkout"
        old_root.rename(new_root)
        (new_root / "alias" / "TEAM.md").unlink()
        (new_root / "targets" / "TEAM.md").unlink()

        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            compute_ratifiable_doctrine_bundle(
                project_root=new_root, extra_paths=["targets/TEAM.md"],
                bootstrap_files=OrderedDict(),
                previously_anchored_files=before.files,
                previous_input_roles=roles,
            )


@pytest.mark.asyncio
async def test_moved_checkout_matches_original_broken_symlink_target(tmp_path):
    old_root = tmp_path / "old-checkout"
    _checkout(old_root)
    target = old_root / "targets" / "TEAM.md"
    target.parent.mkdir()
    target.write_text("Team doctrine\n")
    alias = old_root / "alias" / "TEAM.md"
    alias.parent.mkdir()
    alias.symlink_to(target)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Symlink extra",
            properties={"doctrine_anchored_paths": ["alias/TEAM.md"]},
        ))
        agent = _agent(storage, old_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=old_root, bootstrap_files=OrderedDict(),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        new_root = tmp_path / "new-checkout"
        old_root.rename(new_root)
        replacement = new_root / "replacement" / "TEAM.md"
        replacement.parent.mkdir()
        replacement.symlink_to(target)
        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            compute_ratifiable_doctrine_bundle(
                project_root=new_root, extra_paths=["replacement/TEAM.md"],
                bootstrap_files=OrderedDict(),
                previously_anchored_files=before.files,
                previous_input_roles=roles,
            )


@pytest.mark.asyncio
async def test_legacy_alias_keeps_missing_target_required(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    target = root / "shared" / "TEAM.md"
    target.parent.mkdir()
    target.write_text("Team doctrine\n")
    alias = root / "TEAM.md"
    alias.symlink_to(target)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy symlink extra",
            properties={"doctrine_anchored_paths": ["TEAM.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        await storage.add_node(node)
        target.unlink()
        with pytest.raises(DoctrineBundleError, match="Previously anchored doctrine file is missing"):
            compute_ratifiable_doctrine_bundle(
                project_root=root, extra_paths=["shared/TEAM.md"],
                bootstrap_files=OrderedDict(),
                previously_anchored_files=before.files,
                durably_configured_bootstrap_names=set(),
            )


@pytest.mark.asyncio
async def test_preview_reports_invalid_source_provenance_with_receipt_status(tmp_path):
    root = tmp_path / "checkout\nwith-newline"
    _checkout(root)
    old = compute_doctrine_bundle_hash(
        anchored_files=resolve_anchored_paths(project_root=root),
        bootstrap_files=OrderedDict(),
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy receipt", properties={
                "doctrine_bundle_hash": old.hash,
                "doctrine_bundle_files": old.files,
            },
        ))
        agent = _agent(storage, root, OrderedDict())
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Current receipt: verified" in preview
        assert "Literal candidate: unavailable" in preview
        assert "Doctrine input provenance is not valid" in preview


@pytest.mark.asyncio
@pytest.mark.parametrize("contents", [
    "[bootstrap\ninvalid",
    "bootstrap = 'invalid'",
    "bootstrap = false",
    "bootstrap = 0",
    "bootstrap = []",
    "[bootstrap]\nmax_total_chars = 'invalid'",
])
async def test_invalid_bootstrap_budget_config_refuses_ratification(
    tmp_path, monkeypatch, contents,
):
    from kestrel_sovereign import config
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    monkeypatch.delenv("KESTREL_DB_PATH", raising=False)
    monkeypatch.setattr(config, "_project_root_for_config", lambda: tmp_path)
    data = tmp_path / "agent-data"
    data.mkdir()
    (data / "TOOLS.md").write_text("Original tools\n")
    loader = BootstrapLoader(
        agent_data_path=str(data), file_order=["TOOLS.md"],
        budget_resolver=configured_bootstrap_budgets,
    )
    assert loader.load()["TOOLS.md"] == "Original tools\n"
    (tmp_path / "kestrel.toml").write_text(contents)
    agent = SimpleNamespace(context_builder=_LoaderBuilder(loader))
    with pytest.raises(DoctrineBundleError, match="Durable bootstrap configuration is invalid"):
        await ratifiable_bootstrap_snapshot(agent)


def test_malformed_bootstrap_section_keeps_startup_budgets(tmp_path, monkeypatch):
    from kestrel_sovereign import config
    from kestrel_sovereign.features.bootstrap.loader import (
        DEFAULT_MAX_CHARS_PER_FILE, DEFAULT_MAX_TOTAL_CHARS,
    )

    monkeypatch.setattr(config, "_project_root_for_config", lambda: tmp_path)
    (tmp_path / "kestrel.toml").write_text("bootstrap = 'invalid'\n")

    builder = ContextBuilder(storage=SimpleNamespace(), agent_data_path=str(tmp_path))

    assert builder._bootstrap_loader._max_chars_per_file == DEFAULT_MAX_CHARS_PER_FILE
    assert builder._bootstrap_loader._max_total_chars == DEFAULT_MAX_TOTAL_CHARS


@pytest.mark.asyncio
async def test_ratification_refuses_inaccessible_optional_bootstrap_source(
    tmp_path, monkeypatch,
):
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    data = tmp_path / "agent-data"
    data.mkdir()
    loader = BootstrapLoader(agent_data_path=str(data), file_order=["TOOLS.md"])
    assert loader.load() == {}
    source = data / "TOOLS.md"
    original_lstat = Path.lstat

    def blocked_lstat(path, *args, **kwargs):
        if path == source:
            raise PermissionError("bootstrap directory cannot be traversed")
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", blocked_lstat)
    agent = SimpleNamespace(context_builder=_LoaderBuilder(loader))

    with pytest.raises(DoctrineBundleError, match="Cannot inspect bootstrap source"):
        await ratifiable_bootstrap_snapshot(agent)


@pytest.mark.asyncio
async def test_budget_change_during_canonical_lookup_refuses_ratification(tmp_path, monkeypatch):
    from kestrel_sovereign import config
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    limits = {"max_chars_per_file": 500, "max_total_chars": 1000}
    monkeypatch.setattr(
        config, "load_section",
        lambda section, *, strict=False: limits if section == "bootstrap" else {},
    )
    data = tmp_path / "agent-data"
    data.mkdir()
    (data / "TOOLS.md").write_text("T" * 400)
    loader = BootstrapLoader(
        agent_data_path=str(data), file_order=["TOOLS.md"],
        max_chars_per_file=500, max_total_chars=1000,
        budget_resolver=configured_bootstrap_budgets,
    )
    assert len(loader.load()["TOOLS.md"]) == 400

    async def lookup():
        limits["max_chars_per_file"] = 100
        return None

    agent = SimpleNamespace(context_builder=SimpleNamespace(
        _bootstrap_loader=loader,
        storage=SimpleNamespace(get_current_agent_resource=lookup),
    ))
    with pytest.raises(DoctrineBundleError, match="Loaded bootstrap inputs differ from a fresh durable load"):
        await ratifiable_bootstrap_snapshot(agent)


@pytest.mark.asyncio
async def test_budget_change_during_renderer_policy_read_refuses_ratification(tmp_path):
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    limits = {"max_chars_per_file": 500, "max_total_chars": 1000}
    data = tmp_path / "agent-data"
    data.mkdir()
    (data / "TOOLS.md").write_text("T" * 400)

    async def policy_read():
        limits["max_chars_per_file"] = 100
        return True

    loader = BootstrapLoader(
        agent_data_path=str(data), file_order=["TOOLS.md"],
        max_chars_per_file=500, max_total_chars=1000,
        budget_resolver=lambda: (
            limits["max_chars_per_file"], limits["max_total_chars"],
        ),
        rendered_sections=[RenderedSection(
            name="POLICY_INDEX", source="policy.txt", render=lambda _room: None,
            ratification_ready=policy_read,
        )],
    )
    assert len(loader.load()["TOOLS.md"]) == 400
    agent = SimpleNamespace(context_builder=_LoaderBuilder(loader))

    with pytest.raises(DoctrineBundleError, match="Durable bootstrap inputs changed during ratification"):
        await ratifiable_bootstrap_snapshot(agent)


@pytest.mark.asyncio
async def test_renderer_disabled_during_final_reload_refuses_ratification(tmp_path):
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    enabled = {"value": True}
    reads = 0

    async def policy_read():
        return enabled["value"]

    loader = BootstrapLoader(
        agent_data_path=str(tmp_path), file_order=["POLICY_INDEX"],
        rendered_sections=[RenderedSection(
            name="POLICY_INDEX", source="policy.txt",
            render=lambda _room: "Current policy\n",
            ratification_ready=policy_read,
        )],
    )
    assert "POLICY_INDEX" in loader.load()
    reload = loader.loaded_from_durable_config

    async def reload_with_policy_change():
        nonlocal reads
        reads += 1
        if reads == 2:
            enabled["value"] = False
        return await reload()

    loader.loaded_from_durable_config = reload_with_policy_change
    agent = SimpleNamespace(context_builder=_LoaderBuilder(loader))
    with pytest.raises(DoctrineBundleError, match="cannot be verified for restart: POLICY_INDEX"):
        await ratifiable_bootstrap_snapshot(agent)
    assert reads == 2


@pytest.mark.asyncio
async def test_first_anchor_refuses_provenance_rejected_by_privacy_schema(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    data.mkdir()
    target = data / "guidance\r.md"
    target.write_text("Tool guidance\n")
    (data / "TOOLS.md").symlink_to(target)
    loader = BootstrapLoader(agent_data_path=str(data), file_order=["TOOLS.md"])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unanchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        with pytest.raises(DoctrineBundleError, match="provenance is not valid"):
            await anchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
            )
        assert "doctrine_bundle_hash" not in (await storage.get_node(DID)).properties


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["identity-read", "write"])
async def test_reanchor_reports_database_failure(tmp_path, monkeypatch, phase):
    root = tmp_path / "checkout"
    _checkout(root)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        token = await _preview_token(agent)

        async def unavailable(*_args, **_kwargs):
            raise QueryError("synthetic database failure")

        monkeypatch.setattr(
            storage,
            "get_node" if phase == "identity-read" else "compare_and_swap_node",
            unavailable,
        )
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {token}",
            caller=CallerContext.sovereign(),
        )
        if phase == "identity-read":
            assert "agent identity could not be read" in result
        else:
            assert "write outcome is unknown" in result
            assert "Inspect the current anchor before retrying" in result


@pytest.mark.asyncio
async def test_canonical_lookup_does_not_hide_concurrent_bootstrap_edit(tmp_path):
    from kestrel_sovereign.agent.doctrine_bundle import ratifiable_bootstrap_snapshot

    data = tmp_path / "agent-data"
    data.mkdir()
    tools = data / "TOOLS.md"
    tools.write_text("Original tools\n")
    loader = BootstrapLoader(agent_data_path=str(data), file_order=["TOOLS.md"])
    assert loader.load()["TOOLS.md"] == "Original tools\n"

    async def lookup():
        tools.write_text("Updated tools\n")
        return None

    agent = SimpleNamespace(context_builder=SimpleNamespace(
        _bootstrap_loader=loader,
        storage=SimpleNamespace(get_current_agent_resource=lookup),
    ))
    with pytest.raises(DoctrineBundleError, match="Loaded bootstrap inputs differ from a fresh durable load"):
        await ratifiable_bootstrap_snapshot(agent)


@pytest.mark.asyncio
async def test_reanchor_refuses_anchored_extra_shadowed_by_restored_default(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "AGENTS.md").unlink()
    extra = root / "operator/AGENTS.md"
    extra.parent.mkdir()
    extra.write_text("Operator guidance\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": ["operator/AGENTS.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Restored root guidance\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "share injection basename 'AGENTS.md'" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_records_changed_extra_source_when_hash_is_unchanged(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    first = root / "old/EXTRA.md"
    first.parent.mkdir()
    first.write_text("Same source bytes\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": ["old/EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        old_preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        old_token = old_preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        replacement = root / "new/EXTRA.md"
        replacement.parent.mkdir()
        replacement.write_bytes(first.read_bytes())
        node = await storage.get_node(DID)
        node.properties["doctrine_anchored_paths"] = ["new/EXTRA.md"]
        await storage.add_node(node)
        first.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert before.hash in preview
        current_token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        assert current_token != old_token
        missing_token = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {before.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "provide the source confirmation token" in missing_token
        stale = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {before.hash} {old_token}",
            caller=CallerContext.sovereign(),
        )
        assert "source confirmation token does not match" in stale
        assert (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]["extra_files"] == [str(first)]
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {before.hash} {current_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine source receipt re-anchored" in accepted
        node = await storage.get_node(DID)
        assert node.properties["doctrine_bundle_hash"] == before.hash
        assert node.properties["doctrine_bundle_input_roles"]["extra_files"] == [str(replacement)]
        assert node.properties["doctrine_bundle_reanchor"]["source_changed"] is True
        replacement.unlink()
        later = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in later


@pytest.mark.asyncio
async def test_reanchor_binds_bootstrap_source_path_to_confirmation(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    fallback = tmp_path / "fallback"
    data.mkdir()
    fallback.mkdir()
    first = data / "TOOLS.md"
    second = fallback / "TOOLS.md"
    first.write_text("Tool guidance\n")
    second.write_bytes(first.read_bytes())
    loader = BootstrapLoader(
        agent_data_path=str(data), extra_paths=[str(fallback)],
        file_order=["TOOLS.md"],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Bootstrap source", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        first_token = await _preview_token(agent)
        first.unlink()
        loader.reload()
        next_token = await _preview_token(agent)
        assert next_token != first_token
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )
        stale = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {first_token}",
            caller=CallerContext.sovereign(),
        )
        assert "source confirmation token does not match" in stale
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {next_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["bootstrap_sources"] == [json.dumps(
            [str(second), str(second)], separators=(",", ":"),
        )]


def test_source_token_separates_bootstrap_path_and_target(tmp_path):
    from kestrel_sovereign.agent.doctrine_bundle import (
        _bootstrap_sources_for_loader, doctrine_candidate_source_token,
    )

    root = tmp_path / "checkout"
    _checkout(root)
    bootstrap = OrderedDict([("TOOLS.md", "Same guidance\n")])
    snapshot = compute_doctrine_bundle_hash(
        anchored_files=resolve_anchored_paths(project_root=root),
        bootstrap_files=bootstrap,
    )
    display_source = {"TOOLS.md": "a -> b -> c"}
    first = doctrine_candidate_source_token(
        snapshot, bootstrap, project_root=root, extra_paths=[],
        bootstrap_sources=display_source,
        bootstrap_source_pairs={"TOOLS.md": ("a -> b", "c")},
    )
    second = doctrine_candidate_source_token(
        snapshot, bootstrap, project_root=root, extra_paths=[],
        bootstrap_sources=display_source,
        bootstrap_source_pairs={"TOOLS.md": ("a", "b -> c")},
    )

    assert first != second
    first_sources = _bootstrap_sources_for_loader(
        SimpleNamespace(
            _resolved_paths={"TOOLS.md": "a -> b"},
            _resolved_targets={"TOOLS.md": "c"},
        ), bootstrap,
    )
    second_sources = _bootstrap_sources_for_loader(
        SimpleNamespace(
            _resolved_paths={"TOOLS.md": "a"},
            _resolved_targets={"TOOLS.md": "b -> c"},
        ), bootstrap,
    )
    assert first_sources != second_sources
    first_roles = doctrine_input_roles(
        snapshot, bootstrap, project_root=root, extra_paths=[],
        bootstrap_sources=first_sources,
    )
    second_roles = doctrine_input_roles(
        snapshot, bootstrap, project_root=root, extra_paths=[],
        bootstrap_sources=second_sources,
    )
    assert first_roles != second_roles


@pytest.mark.asyncio
async def test_reanchor_binds_bootstrap_symlink_target_to_confirmation(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    data.mkdir()
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("Same tools\n")
    second.write_bytes(first.read_bytes())
    alias = data / "TOOLS.md"
    alias.symlink_to(first)
    loader = BootstrapLoader(agent_data_path=str(data), file_order=["TOOLS.md"])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Linked bootstrap", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        first_token = await _preview_token(agent)
        alias.unlink()
        alias.symlink_to(second)
        loader.reload()
        next_token = await _preview_token(agent)
        assert next_token != first_token
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )
        stale = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {first_token}",
            caller=CallerContext.sovereign(),
        )
        assert "source confirmation token does not match" in stale
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {next_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["bootstrap_sources"] == [json.dumps(
            [str(alias), str(second)], separators=(",", ":"),
        )]


@pytest.mark.asyncio
async def test_reanchor_binds_symlink_target_to_confirmation(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    first = root / "first.md"
    second = root / "second.md"
    first.write_text("Same guidance\n")
    second.write_bytes(first.read_bytes())
    alias = root / "EXTRA.md"
    alias.symlink_to(first)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Linked doctrine",
            properties={"doctrine_anchored_paths": ["EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        first_token = await _preview_token(agent)
        alias.unlink()
        alias.symlink_to(second)
        next_token = await _preview_token(agent)
        assert next_token != first_token
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(
                project_root=root, extra_paths=["EXTRA.md"],
            ), bootstrap_files=OrderedDict(),
        )
        stale = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {first_token}",
            caller=CallerContext.sovereign(),
        )
        assert "source confirmation token does not match" in stale
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {next_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["source_targets"][-1] == str(second)


@pytest.mark.asyncio
async def test_matching_legacy_receipt_does_not_invent_source_targets(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    first = root / "first.md"
    second = root / "second.md"
    first.write_text("Same guidance\n")
    second.write_bytes(first.read_bytes())
    alias = root / "EXTRA.md"
    alias.symlink_to(first)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy provenance",
            properties={"doctrine_anchored_paths": ["EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        await storage.add_node(node)
        alias.unlink()
        alias.symlink_to(second)
        assert (await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )).hash == before.hash
        assert "doctrine_bundle_input_roles" not in (await storage.get_node(DID)).properties


@pytest.mark.asyncio
async def test_legacy_bare_bootstrap_entry_cannot_be_reclassified_as_extra(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "AGENTS.md").unlink()
    monkeypatch.chdir(root)
    bootstrap = OrderedDict([("TOOLS.md", "Original tools\n")])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Ambiguous legacy", properties={},
        ))
        agent = _agent(storage, Path("."), bootstrap)
        before = await anchor_doctrine_bundle(
            agent, project_root=Path("."), bootstrap_files=bootstrap,
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        node.properties["doctrine_bundle_files"] = [
            str(Path(path).relative_to(root)) for path in before.files[:-1]
        ] + ["TOOLS.md"]
        node.properties["doctrine_anchored_paths"] = ["TOOLS.md"]
        await storage.add_node(node)
        (root / "AGENTS.md").write_text("New checkout guidance\n")
        (root / "TOOLS.md").write_text("Original tools\n")
        agent.context_builder._bootstrap_files = OrderedDict()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "ambiguous bare checkout or bootstrap input" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.parametrize("present", [False, True])
def test_legacy_bootstrap_entry_does_not_block_unrelated_new_extra(tmp_path, present):
    root = tmp_path / "checkout"
    _checkout(root)
    bootstrap = OrderedDict([("SOUL.md", "Identity\n")])
    before = compute_doctrine_bundle_hash(
        anchored_files=resolve_anchored_paths(project_root=root),
        bootstrap_files=bootstrap,
    )
    if present:
        (root / "TEAM.md").write_text("New team guidance\n")

    candidate = compute_ratifiable_doctrine_bundle(
        project_root=root, extra_paths=["TEAM.md"],
        bootstrap_files=bootstrap, previously_anchored_files=before.files,
    )

    assert (str(root / "TEAM.md") in candidate.files) is present


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_checkout", [False, True])
async def test_reanchor_refuses_missing_legacy_extra_with_equivalent_path(
    tmp_path, moved_checkout,
):
    old_root = tmp_path / "old-checkout"
    _checkout(old_root)
    extra = old_root / "EXTRA.md"
    extra.write_text("Previously anchored extra\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy extra", properties={
                "doctrine_anchored_paths": ["EXTRA.md"],
            },
        ))
        agent = _agent(storage, old_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=old_root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        extra.unlink()
        if moved_checkout:
            new_root = tmp_path / "new-checkout"
            _checkout(new_root)
            node.properties["doctrine_anchored_paths"] = [str(new_root / "EXTRA.md")]
            agent._resolve_project_root_for_doctrine = AsyncMock(return_value=new_root)
        else:
            node.properties["doctrine_anchored_paths"] = ["docs/../EXTRA.md"]
        await storage.add_node(node)

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_reports_source_change_after_write(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    first = root / "old/EXTRA.md"
    second = root / "new/EXTRA.md"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("Same guidance\n")
    second.write_bytes(first.read_bytes())
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Changing source",
            properties={"doctrine_anchored_paths": ["old/EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        token = await _preview_token(agent)
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(
                project_root=root, extra_paths=["old/EXTRA.md"],
            ), bootstrap_files=OrderedDict(),
        )
        original_get = storage.get_node
        reads = 0

        async def repoint_after_verification(node_id):
            nonlocal reads
            reads += 1
            if reads == 4:
                changed = await original_get(node_id)
                changed.properties["doctrine_anchored_paths"] = ["new/EXTRA.md"]
                await storage.add_node(changed)
            return await original_get(node_id)

        monkeypatch.setattr(storage, "get_node", repoint_after_verification)
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {token}",
            caller=CallerContext.sovereign(),
        )
        assert "stored receipt or source paths changed before verification" in result
        assert (await original_get(DID)).properties["doctrine_bundle_hash"] == candidate.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_source_change_between_confirmation_and_write(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    first = root / "old/EXTRA.md"
    first.parent.mkdir()
    first.write_text("Same source bytes\n")
    second = root / "new/EXTRA.md"
    second.parent.mkdir()
    second.write_bytes(first.read_bytes())
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": ["old/EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        original_get = storage.get_node
        reads = 0

        async def repoint_on_writer_read(node_id):
            nonlocal reads
            reads += 1
            if reads == 2:
                changed = await original_get(node_id)
                changed.properties["doctrine_anchored_paths"] = ["new/EXTRA.md"]
                await storage.add_node(changed)
            return await original_get(node_id)

        monkeypatch.setattr(storage, "get_node", repoint_on_writer_read)
        refused = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {before.hash} {token}",
            caller=CallerContext.sovereign(),
        )
        assert "source paths changed after preview" in refused
        node = await original_get(DID)
        assert node.properties["doctrine_bundle_hash"] == before.hash
        assert "doctrine_bundle_reanchor" not in node.properties


@pytest.mark.asyncio
async def test_reanchor_matches_relative_receipt_to_absolute_extra(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "EXTRA.md"
    extra.write_text("Operator guidance\n")
    monkeypatch.chdir(root)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Relative checkout",
            properties={"doctrine_anchored_paths": ["EXTRA.md"]},
        ))
        agent = _agent(storage, Path("."), OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=Path("."), bootstrap_files=OrderedDict(),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["checkout_root"] == str(root.resolve())
        assert roles["extra_files"] == [str(extra)]
        node = await storage.get_node(DID)
        # Simulate a receipt written before checkout paths were normalized.
        relative = [str(Path(path).relative_to(root)) for path in before.files]
        node.properties["doctrine_bundle_files"] = relative
        old_roles = node.properties["doctrine_bundle_input_roles"]
        old_roles["anchored_files"] = relative
        old_roles["default_files"] = relative[:-1]
        old_roles["extra_files"] = relative[-1:]
        node.properties["doctrine_anchored_paths"] = [str(extra)]
        await storage.add_node(node)
        extra.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", [False, True])
async def test_reanchor_refuses_missing_extra_with_equivalent_path_spelling(tmp_path, linked):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "EXTRA.md"
    if linked:
        target = root / "target.md"
        target.write_text("Operator guidance\n")
        extra.symlink_to(target)
    else:
        extra.write_text("Operator guidance\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Renamed path spelling",
            properties={"doctrine_anchored_paths": ["EXTRA.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties["doctrine_anchored_paths"] = ["docs/../EXTRA.md"]
        await storage.add_node(node)
        extra.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_moved_checkout_keeps_absolute_extra_required(tmp_path):
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    _checkout(old_root)
    _checkout(new_root)
    old_extra = old_root / "EXTRA.md"
    old_extra.write_text("Operator guidance\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Moved absolute extra",
            properties={"doctrine_anchored_paths": [str(old_extra)]},
        ))
        agent = _agent(storage, new_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=old_root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties["doctrine_anchored_paths"] = [str(new_root / "EXTRA.md")]
        await storage.add_node(node)

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_missing_optional_extra_respects_symlink_parent_traversal(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    outside = tmp_path / "outside"
    (outside / "nested").mkdir(parents=True)
    (outside / "EXTRA.md").write_text("Loaded guidance\n")
    (root / "linked-dir").symlink_to(outside / "nested", target_is_directory=True)
    extras = ["linked-dir/../EXTRA.md", "EXTRA.md"]
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Traversed extra",
            properties={"doctrine_anchored_paths": extras},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        assert str(root / extras[0]) in before.files
        assert str(root / extras[1]) not in before.files
        (root / "AGENTS.md").write_text("Updated guidance\n")

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Source confirmation token: " in preview
        assert "Previously anchored doctrine file is missing" not in preview


@pytest.mark.asyncio
async def test_reanchor_with_relative_checkout_directory_records_absolute_sources(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    monkeypatch.chdir(tmp_path)
    relative_root = Path("checkout")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Relative checkout", properties={},
        ))
        agent = _agent(storage, relative_root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        token = await _preview_token(agent)
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=relative_root),
            bootstrap_files=OrderedDict(),
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["default_files"][-1] == str(root / "AGENTS.md")


@pytest.mark.asyncio
@pytest.mark.parametrize("bootstrap_name", ["TOOLS.md", "team/TOOLS.md"])
async def test_reanchor_refuses_previously_anchored_bootstrap_after_failed_reload(
    tmp_path, bootstrap_name,
):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    tools_file = data_dir / bootstrap_name
    tools_file.parent.mkdir(parents=True, exist_ok=True)
    tools_file.write_text("Tool instructions\n")
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=[bootstrap_name])

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        assert bootstrap_name in (await storage.get_node(DID)).properties["doctrine_bundle_files"]
        tools_file.write_bytes(b"\xff\xfe")
        assert bootstrap_name not in loader.reload()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert f"Previously anchored bootstrap input did not load: {bootstrap_name}" in preview
        reduced = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )
        with pytest.raises(DoctrineBundleError, match="Previously anchored bootstrap input did not load"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
                expected_hash=reduced.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_default_bootstrap_removed_only_from_live_order(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "TOOLS.md").write_text("Normal boot tools\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Bootstrap removal", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        assert "TOOLS.md" in builder._bootstrap_files
        await BootstrapFeature(agent).bootstrap_remove("TOOLS.md")
        assert "TOOLS.md" not in builder._bootstrap_files

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Live bootstrap order differs from restart-time configuration" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash
        restarted = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await restarted.load_bootstrap_db_config()
        assert "TOOLS.md" in restarted._bootstrap_files


@pytest.mark.asyncio
async def test_reanchor_refuses_bootstrap_add_that_did_not_persist(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "NOTES.md").write_text("New notes\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Failed bootstrap add", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        monkeypatch.setattr(
            builder._bootstrap_loader, "save_db_entry",
            AsyncMock(side_effect=OSError("database write refused")),
        )
        result = await BootstrapFeature(agent).bootstrap_add("NOTES.md")
        assert result.data["db_persisted"] is False
        assert "NOTES.md" in builder._bootstrap_files

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Live bootstrap order differs from restart-time configuration" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_writer_refuses_bootstrap_reload_after_identity_read(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    tools = data_dir / "TOOLS.md"
    tools.write_text("Original tools\n")
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=["TOOLS.md"])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Racing bootstrap", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        preview_files = OrderedDict(loader.load())
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=preview_files,
        )
        original_get = storage.get_node

        async def get_then_reload(node_id):
            node = await original_get(node_id)
            tools.write_text("Replacement tools\n")
            loader.reload()
            return node

        monkeypatch.setattr(storage, "get_node", get_then_reload)
        with pytest.raises(DoctrineBundleError, match="Bootstrap inputs changed after preview"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=preview_files,
                expected_hash=candidate.hash, authorization="test",
            )
        assert (await original_get(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_cached_file_deleted_after_preview(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    tools = data_dir / "TOOLS.md"
    tools.write_text("Original tools\n")
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=["TOOLS.md"])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Cached bootstrap", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        handler = CommandHandler(agent)
        preview = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        candidate = preview.split("Literal candidate from this agent's loaded inputs: ", 1)[1].splitlines()[0]
        token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        tools.unlink()

        refused = await handler.handle(
            f"!reanchor-doctrine {candidate} {token}",
            caller=CallerContext.sovereign(),
        )

        assert "Loaded bootstrap inputs differ from a fresh durable load" in refused
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_new_unreadable_optional_bootstrap_file(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    loader = BootstrapLoader(agent_data_path=str(data_dir))
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unreadable bootstrap", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (data_dir / "TOOLS.md").write_bytes(b"\xff\xfe")

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Fresh bootstrap load failed for a configured input: TOOLS.md" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_allows_persisted_custom_bootstrap_removal(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "NOTES.md").write_text("Old operator notes\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Removed bootstrap", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        agent.context_builder = builder
        added = await BootstrapFeature(agent).bootstrap_add("NOTES.md")
        assert added.data["db_persisted"] is True
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        removed = await BootstrapFeature(agent).bootstrap_remove("NOTES.md")
        assert "Removed 'NOTES.md'" in removed.confirmation
        durable_loader = await builder._bootstrap_loader.loaded_from_durable_config()
        assert durable_loader is not None
        assert "NOTES.md" not in durable_loader.file_order
        handler = CommandHandler(agent)
        preview = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        candidate = preview.split("Literal candidate from this agent's loaded inputs: ", 1)[1].splitlines()[0]
        token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]

        result = await handler.handle(
            f"!reanchor-doctrine {candidate} {token}",
            caller=CallerContext.sovereign(),
        )

        assert "Doctrine bundle re-anchored" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] != before.hash
        restarted = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await restarted.load_bootstrap_db_config()
        assert "NOTES.md" not in restarted._bootstrap_files
        await verify_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(restarted._bootstrap_files),
        )


@pytest.mark.asyncio
async def test_reanchor_refuses_changed_restart_bootstrap_budget(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "TOOLS.md").write_text("T" * 1800)
    limits = {"max_chars_per_file": 2000, "max_total_chars": 5000}
    monkeypatch.setattr(
        "kestrel_sovereign.config.load_section",
        lambda section, *, strict=False: limits if section == "bootstrap" else {},
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Budget change", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir),
            db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        limits["max_chars_per_file"] = 1200
        (root / "AGENTS.md").write_text("Updated guidance\n")

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Loaded bootstrap inputs differ from a fresh durable load" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_skips_durably_disabled_renderer_source_check(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Disabled renderer", properties={},
        ))
        loader = BootstrapLoader(
            agent_data_path=str(data_dir), db=storage.db, agent_id=DID,
            rendered_sections=[RenderedSection(
                name="STRATEGY_DECISION_INDEX", source="STRATEGY.yaml",
                render=lambda _room: "Decision index\n",
                source_matches_loaded=lambda: False,
            )],
        )
        await loader.save_db_entry("STRATEGY_DECISION_INDEX", enabled=False)
        await loader.load_db_config()
        assert "STRATEGY_DECISION_INDEX" not in loader.file_order
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )

        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )

        assert "Doctrine bundle re-anchored" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] != before.hash


@pytest.mark.asyncio
async def test_reanchor_migrates_legacy_raw_strategy_to_rendered_index(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "STRATEGY.yaml").write_text("decisions: []\n")
    legacy = OrderedDict([("STRATEGY.yaml", "decisions: []\n")])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy strategy", properties={},
        ))
        agent = _agent(storage, root, legacy)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=legacy,
        )
        section = RenderedSection(
            name="STRATEGY_DECISION_INDEX", source="STRATEGY.yaml",
            render=lambda _room: "Current decision index\n",
        )
        loader = BootstrapLoader(
            agent_data_path=str(data_dir), rendered_sections=[section],
        )
        agent.context_builder = _LoaderBuilder(loader)
        handler = CommandHandler(agent)
        preview = await handler.handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        candidate = preview.split("Literal candidate from this agent's loaded inputs: ", 1)[1].splitlines()[0]
        token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]

        result = await handler.handle(
            f"!reanchor-doctrine {candidate} {token}",
            caller=CallerContext.sovereign(),
        )

        assert "Doctrine bundle re-anchored" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] != before.hash
        restarted = BootstrapLoader(
            agent_data_path=str(data_dir), rendered_sections=[section],
        )
        await verify_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(restarted.load()),
        )


@pytest.mark.asyncio
async def test_reanchor_refuses_new_configured_bootstrap_that_failed_to_load(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=["NEW.md"])

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (data_dir / "NEW.md").write_bytes(b"\xff\xfe")
        assert "NEW.md" not in loader.reload()
        assert loader.load_failures == {"NEW.md"}
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Configured bootstrap input failed to load: NEW.md" in preview
        with pytest.raises(DoctrineBundleError, match="Configured bootstrap input failed to load"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
                expected_hash=before.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_new_rendered_section_that_failed_to_load(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    broken = {"value": False}

    def render(_room):
        if broken["value"]:
            raise ValueError("source unavailable")
        return None

    loader = BootstrapLoader(
        agent_data_path=str(data_dir),
        rendered_sections=[RenderedSection(
            name="OPERATOR_INDEX", source="SOURCE.md", render=render,
        )],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        broken["value"] = True
        assert "OPERATOR_INDEX" not in loader.reload()
        assert "OPERATOR_INDEX" in loader.load_failures
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Configured bootstrap input failed to load: OPERATOR_INDEX" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["tool", "direct", "startup"])
async def test_uninspectable_soul_seed_does_not_override_source_controls(tmp_path, request, operation):
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    protected_dir = tmp_path / "protected"
    protected_dir.mkdir()
    protected_soul = protected_dir / "SOUL.md"
    protected_soul.write_text("Search-root soul\n", encoding="utf-8")
    seed = data_dir / "SOUL.md"
    seed.symlink_to(protected_soul)
    requested_soul = tmp_path / "SOUL.md"
    requested_soul.write_text("Requested soul\n", encoding="utf-8")
    request.addfinalizer(lambda: protected_dir.chmod(0o700))
    protected_dir.chmod(0o600)
    try:
        seed.stat()
    except PermissionError:
        pass
    else:
        pytest.skip("The filesystem permits lookup without directory search permission")

    if operation == "startup":
        loader = BootstrapLoader(agent_data_path=str(data_dir), extra_paths=[str(tmp_path)])
        assert loader.load()["SOUL.md"] == "Requested soul\n"
        assert not loader.load_failures
        return

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        loader = BootstrapLoader(
            agent_data_path=str(data_dir), extra_paths=[str(tmp_path)],
            file_order=["AGENTS.md"], db=storage.db, agent_id=DID,
        )
        agent = _agent(storage, tmp_path, OrderedDict())
        agent.context_builder._bootstrap_loader = loader

        if operation == "direct":
            with pytest.raises(PermissionError):
                loader.add_file("SOUL.md")
        else:
            result = await BootstrapFeature(agent).bootstrap_add(str(requested_soul))
            assert "Cannot inspect bootstrap source" in result.error
            assert result.data["filename"] == "SOUL.md"
        assert loader.file_order == ["AGENTS.md"]
        await loader.load_db_config()
        assert loader.file_order == ["AGENTS.md"]


@pytest.mark.asyncio
@pytest.mark.parametrize("seed_failure", ["invalid-utf8", "dangling-link", "inaccessible-link"])
async def test_reanchor_accepts_canonical_soul_after_disk_seed_failure(
    tmp_path, request, seed_failure,
):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "STRATEGY.yaml").write_text("decisions: []\n", encoding="utf-8")
    seed = data_dir / "SOUL.md"
    target = tmp_path / "seeds" / "soul.md"
    if seed_failure == "invalid-utf8":
        seed.write_bytes(b"\xff\xfe")
    else:
        seed.symlink_to(target)

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        canonical = await storage.promote_soul_seed("Canonical identity\n", created_by=DID)
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir), db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        assert "SOUL.md" not in builder._bootstrap_files
        assert await builder.load_canonical_soul_resource() is True
        assert builder._bootstrap_loader.load_failures == set()
        assert builder._bootstrap_files["SOUL.md"] == canonical.content
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        if seed_failure == "inaccessible-link":
            target.parent.mkdir()
            target.write_text("Disk seed\n", encoding="utf-8")
            request.addfinalizer(lambda: target.parent.chmod(0o700))
            target.parent.chmod(0o600)
            try:
                seed.stat()
            except PermissionError:
                pass
            else:
                pytest.skip("The filesystem permits lookup without directory search permission")
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        assert candidate.hash != before.hash
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        properties = (await storage.get_node(DID)).properties
        assert properties["doctrine_bundle_hash"] == candidate.hash
        roles = properties["doctrine_bundle_input_roles"]
        assert roles["bootstrap_names"] == ["SOUL.md"]
        source = f"agent-resource:{canonical.resource_id}:v{canonical.version}"
        assert [json.loads(value) for value in roles["bootstrap_sources"]] == [[source, source]]

        restarted = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir), db=storage.db, agent_id=DID,
        )
        await restarted.load_bootstrap_db_config()
        assert "SOUL.md" not in restarted._bootstrap_files
        assert restarted._bootstrap_loader.load_failures == {"SOUL.md"}
        assert await restarted.load_canonical_soul_resource() is True
        assert restarted._bootstrap_loader.load_failures == set()
        assert restarted._bootstrap_files == builder._bootstrap_files


@pytest.mark.asyncio
async def test_reanchor_refuses_canonical_soul_changed_during_final_reload(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    content = "Canonical identity\n"
    canonical = {"value": SimpleNamespace(
        content=content, resource_id="test-soul", version=1,
    )}

    async def current_resource():
        return canonical["value"]

    builder = ContextBuilder(
        storage=SimpleNamespace(get_current_agent_resource=current_resource),
        agent_data_path=str(data_dir),
    )
    assert await builder.load_canonical_soul_resource() is True
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Canonical agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        reload = builder._bootstrap_loader.loaded_from_durable_config
        reads = 0

        async def reload_with_soul_update():
            nonlocal reads
            reads += 1
            if reads == 2:
                canonical["value"] = SimpleNamespace(
                    content=content, resource_id="test-soul", version=2,
                )
            return await reload()

        builder._bootstrap_loader.loaded_from_durable_config = reload_with_soul_update
        with pytest.raises(DoctrineBundleError, match="not the canonical SOUL resource"):
            await reanchor_doctrine_bundle(
                agent, project_root=root,
                bootstrap_files=OrderedDict(builder._bootstrap_files),
                expected_hash=candidate.hash, authorization="test",
            )
        assert reads == 2
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_preserves_canonical_soul_position_after_seed_removal(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    seed = data_dir / "SOUL.md"
    seed.write_text("Disk seed\n")
    (data_dir / "IDENTITY.md").write_text("Other identity\n")
    source = SimpleNamespace(get_current_agent_resource=AsyncMock(
        return_value=SimpleNamespace(
            content="Canonical identity\n", resource_id="test-soul", version=1,
        ),
    ))
    builder = ContextBuilder(storage=source, agent_data_path=str(data_dir))
    assert await builder.load_canonical_soul_resource() is True
    assert list(builder._bootstrap_files).index("SOUL.md") < list(builder._bootstrap_files).index("IDENTITY.md")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Canonical order", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        seed.unlink()
        (root / "AGENTS.md").write_text("Updated guidance\n")

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Loaded bootstrap inputs differ from a fresh durable load" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


async def _start_with_extra_root(storage, data, extra):
    builder = ContextBuilder(storage=storage, agent_data_path=str(data))
    builder._bootstrap_loader = BootstrapLoader(
        agent_data_path=str(data), extra_paths=[str(extra)], db=storage.db, agent_id=DID,
    )
    await builder.load_bootstrap_db_config()
    assert await builder.load_canonical_soul_resource()
    return builder


async def _prepare_soul_confirmation(storage, root, builder):
    await storage.add_node(GraphNode(node_id=DID, node_type="agent", label="Agent", properties={}))
    agent = _agent(storage, root, OrderedDict())
    agent.context_builder = builder
    before = await anchor_doctrine_bundle(
        agent, project_root=root, bootstrap_files=OrderedDict(builder._bootstrap_files),
    )
    (root / "AGENTS.md").write_text("Updated guidance\n")
    candidate = compute_doctrine_bundle_hash(
        anchored_files=resolve_anchored_paths(project_root=root),
        bootstrap_files=OrderedDict(builder._bootstrap_files),
    )
    token = await _preview_token(agent)
    return agent, before, f"!reanchor-doctrine {candidate.hash} {token}"


@pytest.mark.asyncio
async def test_reanchor_refuses_changed_soul_order_from_extra_root(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "data"
    data.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    (data / "SOUL.md").symlink_to(data / "missing")
    (data / "TOOLS.md").write_text("Tools\n")
    (data / "STRATEGY.yaml").write_text("decisions: []\n")

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.promote_soul_seed("Canonical identity\n", created_by=DID)
        builder = await _start_with_extra_root(storage, data, extra)
        assert list(builder._bootstrap_files) == ["TOOLS.md", "SOUL.md"]
        agent, before, confirmation = await _prepare_soul_confirmation(storage, root, builder)

        (extra / "SOUL.md").write_text("Extra seed\n")
        restarted = await _start_with_extra_root(storage, data, extra)
        assert list(restarted._bootstrap_files) == ["SOUL.md", "TOOLS.md"]
        result = await CommandHandler(agent).handle(confirmation, caller=CallerContext.sovereign())
        assert "Loaded bootstrap inputs differ from a fresh durable load" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash

        agent.context_builder = restarted
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=restarted._bootstrap_files,
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["bootstrap_names"] == ["SOUL.md", "TOOLS.md"]


@pytest.mark.asyncio
async def test_reanchor_refuses_dangling_soul_beyond_content_budget(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "data"
    data.mkdir()
    (data / "AGENTS.md").write_text("A" * 200)
    monkeypatch.setattr(
        "kestrel_sovereign.config.load_section",
        lambda section, *, strict=False: {"max_total_chars": 50} if section == "bootstrap" else {},
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        builder = ContextBuilder(storage=storage, agent_data_path=str(data))
        assert not builder._bootstrap_files
        agent, before, confirmation = await _prepare_soul_confirmation(storage, root, builder)

        (data / "SOUL.md").symlink_to(data / "missing")
        result = await CommandHandler(agent).handle(confirmation, caller=CallerContext.sovereign())
        assert "Fresh bootstrap load failed for a configured input: SOUL.md" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_extra_soul_alias_behind_inaccessible_seed(tmp_path, request):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "data"
    data.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "seed").write_text("Primary seed\n")
    seed = data / "SOUL.md"
    seed.symlink_to(protected / "seed")
    request.addfinalizer(lambda: protected.chmod(0o700))
    protected.chmod(0o600)
    try:
        seed.stat()
    except PermissionError:
        pass
    else:
        pytest.skip("The filesystem permits lookup without directory search permission")

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.promote_soul_seed("Canonical identity\n", created_by=DID)
        builder = await _start_with_extra_root(storage, data, extra)
        agent, before, confirmation = await _prepare_soul_confirmation(storage, root, builder)

        strategy = extra / "STRATEGY.yaml"
        strategy.write_text("decisions: []\n")
        (extra / "SOUL.md").symlink_to(strategy)
        agent.context_builder = await _start_with_extra_root(storage, data, extra)
        result = await CommandHandler(agent).handle(confirmation, caller=CallerContext.sovereign())
        assert "Configured bootstrap input was rejected: SOUL.md" in result
        assert agent.context_builder._bootstrap_loader.rejected_names == {"SOUL.md"}
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash

        # The running loader admitted the name before the alias existed.
        builder.reload_bootstrap_files()
        assert "SOUL.md" not in builder._bootstrap_files
        assert await builder.load_canonical_soul_resource()
        assert builder._bootstrap_loader.load_failures == {"SOUL.md"}


@pytest.mark.asyncio
async def test_reanchor_refuses_dangling_soul_seed_without_canonical_resource(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "STRATEGY.yaml").write_text("decisions: []\n", encoding="utf-8")
    (data_dir / "SOUL.md").symlink_to(tmp_path / "missing-soul")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Dangling seed", properties={},
        ))
        builder = ContextBuilder(
            storage=storage, agent_data_path=str(data_dir), db=storage.db, agent_id=DID,
        )
        await builder.load_bootstrap_db_config()
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "Literal candidate: unavailable" in preview
        assert "SOUL.md" in preview
        assert "Source confirmation token" not in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_soul_seed_awaiting_promotion(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    source = SimpleNamespace(get_current_agent_resource=AsyncMock(return_value=None))
    builder = ContextBuilder(storage=source, agent_data_path=str(data_dir))
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Unpromoted seed", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        (data_dir / "SOUL.md").write_text("New disk seed\n" * 3000)
        builder.reload_bootstrap_files()

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )

        assert "SOUL.md seed awaits canonical promotion" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_disk_seed_after_canonical_soul_read_failure(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "SOUL.md").write_text("Disk seed\n")
    source = SimpleNamespace(get_current_agent_resource=AsyncMock(
        side_effect=OSError("canonical store unavailable"),
    ))
    builder = ContextBuilder(storage=source, agent_data_path=str(data_dir))
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Canonical read failed", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        assert await builder.load_canonical_soul_resource() is False
        builder.reload_bootstrap_files()
        (root / "AGENTS.md").write_text("Updated guidance\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Canonical SOUL resource could not be read" in preview
        assert "Current receipt: drifted" in preview
        assert "Literal candidate: unavailable" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_session_only_soul_after_context_reload(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    soul = data_dir / "SOUL.md"
    soul.write_text("Disk seed\n")
    source = SimpleNamespace(get_current_agent_resource=AsyncMock(
        return_value=SimpleNamespace(
            content="Canonical identity\n", resource_id="test-soul", version=2,
        ),
    ))
    builder = ContextBuilder(storage=source, agent_data_path=str(data_dir))
    assert await builder.load_canonical_soul_resource() is True
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Canonical agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = builder
        before = await anchor_doctrine_bundle(
            agent, project_root=root,
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        soul.write_text("Temporary session identity\n")
        builder.reload_bootstrap_files()
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )

        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Loaded SOUL.md is not the canonical SOUL resource" in preview
        assert "Current receipt: drifted" in preview
        assert "Literal candidate: unavailable" in preview
        with pytest.raises(DoctrineBundleError, match="not the canonical SOUL"):
            await reanchor_doctrine_bundle(
                agent, project_root=root,
                bootstrap_files=OrderedDict(builder._bootstrap_files),
                expected_hash=candidate.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash

        assert await builder.load_canonical_soul_resource() is True
        canonical_candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(builder._bootstrap_files),
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {canonical_candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_reanchor_refuses_new_index_only_bootstrap_alias(tmp_path, restart):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    loader = BootstrapLoader(agent_data_path=str(data_dir))
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        (data_dir / "STRATEGY.yaml").write_text("private strategy\n")
        (data_dir / "TOOLS.md").symlink_to(data_dir / "STRATEGY.yaml")
        if restart:
            loader = BootstrapLoader(agent_data_path=str(data_dir))
            agent.context_builder = _LoaderBuilder(loader)
        else:
            loader.reload()
        (root / "AGENTS.md").write_text("Updated guidance\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert (
            "Configured bootstrap input was rejected: TOOLS.md" in preview
            or "Configured bootstrap input failed to load: TOOLS.md" in preview
            or "Fresh bootstrap load rejected a configured input: TOOLS.md" in preview
        )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_bootstrap_name_rejected_before_file_order(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    tools_file = data_dir / "TOOLS.md"
    tools_file.write_text("Original tool guidance\n")
    (data_dir / "IDENTITY.md").write_text("Agent identity\n")
    order = ["TOOLS.md", "IDENTITY.md"]
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=order)
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        tools_file.unlink()
        (data_dir / "STRATEGY.yaml").write_text("index source\n")
        tools_file.symlink_to(data_dir / "STRATEGY.yaml")
        restarted_loader = BootstrapLoader(
            agent_data_path=str(data_dir), file_order=order,
        )
        assert "TOOLS.md" not in restarted_loader.file_order
        assert "TOOLS.md" in restarted_loader.rejected_names
        agent.context_builder = _LoaderBuilder(restarted_loader)
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored bootstrap input did not load: TOOLS.md" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash
        tools_file.unlink()
        tools_file.write_text("Repaired tool guidance\n")
        assert "TOOLS.md" in restarted_loader.reload()
        assert "TOOLS.md" not in restarted_loader.rejected_names
        assert restarted_loader.file_order == order
        clean_restart = BootstrapLoader(agent_data_path=str(data_dir), file_order=order)
        assert list(restarted_loader.load().items()) == list(clean_restart.load().items())
        repaired = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(restarted_loader.load()),
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {repaired.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted


@pytest.mark.asyncio
async def test_reanchor_refuses_failed_persisted_bootstrap_config_read(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "CUSTOM.md").write_text("Persisted guidance\n")
    original_loader = BootstrapLoader(
        agent_data_path=str(data_dir), file_order=["CUSTOM.md"],
    )

    class FailedConfig:
        async def fetchall(self, *_args):
            raise sqlite3.OperationalError("bootstrap_config unavailable")

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(original_loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(original_loader.load()),
        )
        restarted_loader = BootstrapLoader(
            agent_data_path=str(data_dir), file_order=["TOOLS.md"],
            db=FailedConfig(), agent_id=DID,
        )
        await restarted_loader.load_db_config()
        assert restarted_loader.db_config_loaded is False
        agent.context_builder = _LoaderBuilder(restarted_loader)
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Bootstrap configuration did not load" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_allows_intentionally_empty_rendered_section(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    active = {"enabled": True}
    loader = BootstrapLoader(
        agent_data_path=str(data_dir),
        rendered_sections=[RenderedSection(
            name="STRATEGY_DECISION_INDEX", source="STRATEGY.md",
            render=lambda _room: "Decision index\n" if active["enabled"] else None,
        )],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        active["enabled"] = False
        assert "STRATEGY_DECISION_INDEX" not in loader.reload()
        assert "STRATEGY_DECISION_INDEX" in loader.intentional_omissions
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == candidate.hash


@pytest.mark.asyncio
async def test_reanchor_allows_inactive_rendered_section_skipped_for_budget(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    (data_dir / "SOUL.md").write_text("S" * 30)
    loader = BootstrapLoader(
        agent_data_path=str(data_dir),
        file_order=["SOUL.md"],
        max_chars_per_file=120,
        max_total_chars=120,
        rendered_sections=[RenderedSection(
            name="STRATEGY_DECISION_INDEX", source="STRATEGY.yaml",
            render=lambda _room: None,
        )],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        assert "STRATEGY_DECISION_INDEX" not in loader.load_failures
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(loader.load()),
        )
        assert candidate.hash != before.hash
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted


@pytest.mark.asyncio
async def test_reanchor_refuses_decision_index_source_failure_diagnostic(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    failing = {"value": False}

    class Strategic:
        enabled = True

        def decision_index(self, _room):
            return (
                "Decision index unavailable: unreadable STRATEGY.yaml"
                if failing["value"] else "Decisions recorded in STRATEGY.yaml: 1 current"
            )

    strategic = Strategic()
    save = SimpleNamespace(enabled=True)
    provider = SimpleNamespace(get_feature=lambda name: strategic if name == "StrategicMemoryFeature" else save)
    loader = BootstrapLoader(
        agent_data_path=str(data_dir),
        rendered_sections=[decision_index_section(provider)],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        failing["value"] = True
        assert "Decision index unavailable:" in loader.reload()["STRATEGY_DECISION_INDEX"]
        assert "STRATEGY_DECISION_INDEX" in loader.render_failures
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Bootstrap section rendered a source failure: STRATEGY_DECISION_INDEX" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_render_failure_exceeding_prompt_budget(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    failing = {"value": False}
    loader = BootstrapLoader(
        agent_data_path=str(data_dir),
        max_chars_per_file=120, max_total_chars=120,
        rendered_sections=[RenderedSection(
            name="STRATEGY_DECISION_INDEX", source="STRATEGY.yaml",
            render=lambda _room: (
                "Source failure: " + "x" * 120 if failing["value"] else None
            ),
            is_failure=lambda content: content.startswith("Source failure:"),
        )],
    )
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(loader.load()),
        )
        failing["value"] = True
        assert "STRATEGY_DECISION_INDEX" not in loader.reload()
        assert loader.render_failures == {"STRATEGY_DECISION_INDEX"}
        (root / "AGENTS.md").write_text("Updated guidance\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Bootstrap section rendered a source failure" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_with_relative_project_root_keeps_checkout_agents_separate(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    monkeypatch.chdir(root)
    relative_root = Path(".")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, relative_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )
        assert str(root / "AGENTS.md") in (await storage.get_node(DID)).properties["doctrine_bundle_files"]
        (root / "AGENTS.md").write_text("New relative-root guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=relative_root),
            bootstrap_files=OrderedDict(),
        )
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        source_token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {source_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in result
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] != before.hash


@pytest.mark.asyncio
async def test_reanchor_with_partial_relative_receipt_does_not_require_bootstrap_agents(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    tortoise = root / "docs/TORTOISE_DOCTRINE.md"
    tortoise.unlink()
    monkeypatch.chdir(root)
    relative_root = Path(".")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Partial anchor", properties={},
        ))
        agent = _agent(storage, relative_root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_files"][-1] == str(root / "AGENTS.md")
        assert (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"] == {
            "anchored_files": [
                str(root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"),
                str(root / "AGENTS.md"),
            ],
            "bootstrap_names": [],
            "checkout_root": str(root.resolve()),
            "default_files": [
                str(root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"),
                str(root / "AGENTS.md"),
            ],
            "extra_files": [],
            "source_targets": [
                str(root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"),
                str(root / "AGENTS.md"),
            ],
            "bootstrap_sources": [],
        }
        tortoise.write_text("Restored Tortoise Doctrine\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=relative_root),
            bootstrap_files=OrderedDict(),
        )
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        source_token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {source_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in result


@pytest.mark.asyncio
async def test_relative_checkout_and_bootstrap_agents_keep_distinct_source_roles(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "docs/TORTOISE_DOCTRINE.md").unlink()
    monkeypatch.chdir(root)
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir()
    bootstrap_agents = data_dir / "AGENTS.md"
    bootstrap_agents.write_text("Bootstrap agent guidance\n")
    loader = BootstrapLoader(agent_data_path=str(data_dir), file_order=["AGENTS.md"])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Two AGENTS sources", properties={},
        ))
        agent = _agent(storage, Path("."), OrderedDict())
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=Path("."), bootstrap_files=OrderedDict(loader.load()),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["anchored_files"][-1] == str(root / "AGENTS.md")
        assert roles["bootstrap_names"] == ["AGENTS.md"]
        assert roles["bootstrap_sources"] == [json.dumps(
            [str(bootstrap_agents), str(bootstrap_agents)], separators=(",", ":"),
        )]
        bootstrap_agents.unlink()
        agent.context_builder = _LoaderBuilder(BootstrapLoader(
            agent_data_path=str(data_dir), file_order=["AGENTS.md"],
        ))
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored bootstrap input did not load: AGENTS.md" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_legacy_absolute_receipt_with_bootstrap_agents_remains_ratifiable(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    bootstrap = OrderedDict([("AGENTS.md", "Agent-local guidance\n")])
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy absolute anchor", properties={},
        ))
        agent = _agent(storage, root, bootstrap)
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        await storage.add_node(node)
        (root / "AGENTS.md").write_text("New checkout guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted
        assert (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]["bootstrap_names"] == ["AGENTS.md"]


@pytest.mark.asyncio
async def test_legacy_relative_receipt_refuses_ambiguous_source_even_after_restore(
    tmp_path, monkeypatch,
):
    root = tmp_path / "checkout"
    _checkout(root)
    monkeypatch.chdir(root)
    relative_root = Path(".")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy anchor", properties={},
        ))
        agent = _agent(storage, relative_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_input_roles")
        node.properties["doctrine_bundle_files"] = [
            str(Path(path).relative_to(root)) for path in before.files
        ]
        await storage.add_node(node)
        (root / "AGENTS.md").write_text("Changed checkout guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=relative_root),
            bootstrap_files=OrderedDict(),
        )
        refused = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash}",
            caller=CallerContext.sovereign(),
        )
        assert "ambiguous AGENTS.md source" in refused
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash
        (root / "AGENTS.md").write_text("Old contributor guidance\n")
        assert (await anchor_doctrine_bundle(
            agent, project_root=relative_root, bootstrap_files=OrderedDict(),
        )).hash == before.hash
        assert "doctrine_bundle_input_roles" not in (await storage.get_node(DID)).properties
        refused_again = await CommandHandler(agent).handle(
            "!reanchor-doctrine",
            caller=CallerContext.sovereign(),
        )
        assert "Current receipt: verified" in refused_again
        assert "ambiguous AGENTS.md source" in refused_again


@pytest.mark.asyncio
async def test_reanchor_refuses_existing_hash_without_file_list(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "TEAM.md"
    extra.write_text("Team doctrine\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Incomplete old receipt",
            properties={"doctrine_anchored_paths": ["TEAM.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        node = await storage.get_node(DID)
        node.properties.pop("doctrine_bundle_files")
        node.properties.pop("doctrine_bundle_input_roles")
        await storage.add_node(node)
        extra.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Current receipt: drifted" in preview
        assert "no contributing file list" in preview
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(
                project_root=root, extra_paths=["TEAM.md"],
            ),
            bootstrap_files=OrderedDict(),
        )
        with pytest.raises(DoctrineBundleError, match="no contributing file list"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(),
                expected_hash=candidate.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_first_anchor_refuses_source_change_between_hash_and_receipt(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "team" / "AGENTS.md"
    extra.parent.mkdir()
    extra.write_text("Team instructions\n")

    class Agent(ConstitutionMixin):
        agent_id = DID
        context_builder = SimpleNamespace(_bootstrap_files=OrderedDict())

        async def _resolve_project_root_for_doctrine(self):
            return root

        async def compute_live_doctrine_bundle_hash(self):
            live_hash = await super().compute_live_doctrine_bundle_hash()
            extra.unlink()
            return live_hash

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Racing anchor",
            properties={"doctrine_anchored_paths": ["team/AGENTS.md"]},
        ))
        agent = Agent()
        agent.storage = storage
        with pytest.raises(DoctrineBundleError, match="source changed during first anchor"):
            await agent.ensure_doctrine_bundle_anchored()
        properties = (await storage.get_node(DID)).properties
        assert "doctrine_bundle_hash" not in properties
        assert "doctrine_bundle_files" not in properties
        assert "doctrine_bundle_input_roles" not in properties


@pytest.mark.asyncio
async def test_first_anchor_refuses_checkout_change_while_waiting_for_gate(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    entered = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    async def shared():
        entered.set()
        await release.wait()
        yield

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Racing anchor", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent._get_durable_persistence_gate = lambda: SimpleNamespace(shared=shared)
        task = asyncio.create_task(anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        ))
        await asyncio.wait_for(entered.wait(), timeout=5)
        (root / "AGENTS.md").write_text("Changed while the anchor waited\n")
        release.set()

        with pytest.raises(DoctrineBundleError, match="source changed during first anchor"):
            await task
        assert "doctrine_bundle_hash" not in (await storage.get_node(DID)).properties


@pytest.mark.asyncio
async def test_first_wake_drops_when_anchor_sources_change_between_reads(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "team" / "AGENTS.md"
    extra.parent.mkdir()
    extra.write_text("Team instructions\n")
    template = tmp_path / "signal.md"
    template.write_text("A full-doctrine signal: {payload}")

    class RacingAgent(_AuditingAgent):
        def __init__(self, storage):
            super().__init__(did=DID, constitution_hash="constitution-hash")
            self.agent_id = DID
            self.storage = storage
            self.context_builder = SimpleNamespace(_bootstrap_files=OrderedDict())

        async def _resolve_project_root_for_doctrine(self):
            return root

        async def compute_live_doctrine_bundle_hash(self):
            result = await ConstitutionMixin.compute_live_doctrine_bundle_hash(self)
            if extra.exists():
                extra.unlink()
            return result

        async def ensure_doctrine_bundle_anchored(self):
            return await ConstitutionMixin.ensure_doctrine_bundle_anchored(self)

        async def get_anchored_doctrine_bundle_hash(self):
            return await ConstitutionMixin.get_anchored_doctrine_bundle_hash(self)

    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Racing dispatch",
            properties={"doctrine_anchored_paths": ["team/AGENTS.md"]},
        ))
        agent = RacingAgent(storage)
        environment = await _make_dispatcher(tmp_path, agent)
        try:
            environment.registry.register(_cognition_reg(
                template, name="racing_doctrine_turn", constitution_injection="full",
            ))
            result = await environment.dispatcher.dispatch_signal(
                _signal("racing_doctrine_turn", target=DID)
            )
            await _drain(environment)
            assert result.status == Status.DROPPED_VALIDATION
            assert "doctrine_bundle_anchor_failed" in (result.error or "")
            assert agent.process_input_calls == []
            assert "doctrine_bundle_hash" not in (await storage.get_node(DID)).properties
        finally:
            await environment.backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_first_extra", [False, True])
@pytest.mark.parametrize("first_extra", [
    "team/AGENTS.md", "team/docs/TORTOISE_DOCTRINE.md",
])
async def test_partial_old_receipt_cannot_lose_extra_when_checkout_moves(
    tmp_path, drop_first_extra, first_extra,
):
    old_root = tmp_path / "old"
    _checkout(old_root)
    (old_root / "AGENTS.md").unlink()
    (old_root / "docs/TORTOISE_DOCTRINE.md").unlink()
    (old_root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md").unlink()
    (old_root / first_extra).parent.mkdir(parents=True, exist_ok=True)
    (old_root / first_extra).write_text("Team instructions\n")
    (old_root / "EXTRA.md").write_text("Other extra\n")
    new_root = tmp_path / "new"
    _checkout(new_root)
    (new_root / first_extra).parent.mkdir(parents=True, exist_ok=True)
    (new_root / first_extra).write_text("Team instructions\n")
    extras = [first_extra, "EXTRA.md"]
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Partial extra receipt",
            properties={"doctrine_anchored_paths": extras},
        ))
        agent = _agent(storage, new_root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=old_root, bootstrap_files=OrderedDict(),
        )
        roles = (await storage.get_node(DID)).properties["doctrine_bundle_input_roles"]
        assert roles["checkout_root"] == str(old_root)
        assert roles["default_files"] == []
        assert str(old_root / first_extra) in roles["extra_files"]
        if drop_first_extra:
            node = await storage.get_node(DID)
            node.properties["doctrine_anchored_paths"] = ["EXTRA.md"]
            await storage.add_node(node)
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_defaults", [False, True])
async def test_missing_optional_extra_does_not_match_nested_prior_extra(
    tmp_path, partial_defaults,
):
    root = tmp_path / "checkout"
    _checkout(root)
    tortoise = root / "docs/TORTOISE_DOCTRINE.md"
    if partial_defaults:
        tortoise.unlink()
    nested = root / "guides" / "TEAM.md"
    nested.parent.mkdir()
    nested.write_text("Guide\n")
    extras = ["guides/TEAM.md", "TEAM.md"]
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Nested extra",
            properties={"doctrine_anchored_paths": extras},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        if partial_defaults:
            tortoise.write_text("Restored doctrine\n")
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root, extra_paths=extras),
            bootstrap_files=OrderedDict(),
        )
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        source_token = preview.split("Source confirmation token: ", 1)[1].splitlines()[0]
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {source_token}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted


@pytest.mark.asyncio
async def test_reanchor_partial_receipt_does_not_confuse_extra_agents_with_root(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "AGENTS.md").unlink()
    extra = root / "team" / "AGENTS.md"
    extra.parent.mkdir()
    extra.write_text("Team guidance\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Partial anchor",
            properties={"doctrine_anchored_paths": ["team/AGENTS.md"]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        assert str(extra) in before.files
        (root / "AGENTS.md").write_text("Restored root guidance\n")
        extra.unlink()
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored doctrine file is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_legacy_fallback_when_prior_archive_disappears(tmp_path):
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
        (root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md").unlink()
        legacy = root / "docs/principles/KESTREL_CONSTITUTION.md"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("Custom legacy first-edition text\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored archived first-edition Constitution is missing" in preview
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_refuses_missing_prior_archive_from_partial_receipt(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    tortoise = root / "docs/TORTOISE_DOCTRINE.md"
    tortoise.unlink()
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Partial anchor", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        prior_files = (await storage.get_node(DID)).properties["doctrine_bundle_files"]
        assert len(prior_files) == 2
        assert "doctrine/constitutions/v1" in prior_files[0]
        (root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md").unlink()
        tortoise.write_text("Restored doctrine\n")
        legacy = root / "docs/principles/KESTREL_CONSTITUTION.md"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("Custom legacy first-edition text\n")
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "Previously anchored archived first-edition Constitution is missing" in preview


@pytest.mark.asyncio
async def test_archive_named_extra_does_not_impersonate_prior_default(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    (root / "doctrine/constitutions/v1/KESTREL_CONSTITUTION.md").unlink()
    legacy = root / "docs/principles/KESTREL_CONSTITUTION.md"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("Custom legacy Constitution\n")
    extra = tmp_path / "other/doctrine/constitutions/v1/KESTREL_CONSTITUTION.md"
    extra.parent.mkdir(parents=True)
    extra.write_text("Other explicit Constitution archive\n")
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Legacy with explicit archive",
            properties={"doctrine_anchored_paths": [str(extra)]},
        ))
        agent = _agent(storage, root, OrderedDict())
        await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(
                project_root=root, extra_paths=[str(extra)],
            ),
            bootstrap_files=OrderedDict(),
        )
        accepted = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
            caller=CallerContext.sovereign(),
        )
        assert "Doctrine bundle re-anchored" in accepted


@pytest.mark.asyncio
async def test_reanchor_refuses_reserved_name_even_if_extra_is_missing(tmp_path):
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
        node = await storage.get_node(DID)
        node.properties["doctrine_anchored_paths"] = ["missing/SESSION_BRIEFING"]
        await storage.add_node(node)
        preview = await CommandHandler(agent).handle(
            "!reanchor-doctrine", caller=CallerContext.sovereign(),
        )
        assert "reserved host audit name" in preview
        with pytest.raises(ValueError, match="reserved host audit name"):
            await reanchor_doctrine_bundle(
                agent, project_root=root, bootstrap_files=OrderedDict(),
                expected_hash=before.hash, authorization="test",
            )
        assert (await storage.get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", [
        "read-error-after-write", "control-error-after-write", "drift-after-noop",
        "read-error-final", "superseded-final",
        "literal-failure-final",
    ],
)
async def test_reanchor_reports_write_status_when_verification_fails(
    tmp_path, monkeypatch, scenario,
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
        if scenario in (
            "read-error-after-write", "control-error-after-write",
            "read-error-final", "superseded-final",
            "literal-failure-final",
        ):
            (root / "AGENTS.md").write_text("Updated guidance\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        source_token = await _preview_token(agent)
        original_get_node = storage.get_node
        reads = 0

        async def fail_verification(node_id):
            nonlocal reads
            reads += 1
            if reads == 3:
                if scenario == "read-error-after-write":
                    raise sqlite3.OperationalError("synthetic read failed")
                if scenario == "control-error-after-write":
                    raise QueryError("synthetic wrapped query failure") from ExecutionAuthorityError(
                        "execution authority revoked"
                    )
                if scenario == "drift-after-noop":
                    (root / "AGENTS.md").write_text("Changed after no-op\n")
            if reads == 4:
                if scenario == "read-error-final":
                    raise sqlite3.OperationalError("synthetic final read failed")
                if scenario == "superseded-final":
                    changed = await original_get_node(node_id)
                    changed.properties["doctrine_bundle_hash"] = "f" * 64
                    await storage.add_node(changed)
                if scenario == "literal-failure-final":
                    (root / "AGENTS.md").write_bytes(b"\xff\xfe")
            return await original_get_node(node_id)

        monkeypatch.setattr(storage, "get_node", fail_verification)
        if scenario == "control-error-after-write":
            with pytest.raises(QueryError, match="synthetic wrapped query failure"):
                await CommandHandler(agent).handle(
                    f"!reanchor-doctrine {candidate.hash} {source_token}",
                    caller=CallerContext.sovereign(),
                )
            assert (await original_get_node(DID)).properties["doctrine_bundle_hash"] == candidate.hash
            return
        result = await CommandHandler(agent).handle(
            f"!reanchor-doctrine {candidate.hash} {source_token}",
            caller=CallerContext.sovereign(),
        )
        if scenario == "read-error-final":
            assert "source verification failed" in result
            assert "anchor was updated from" in result
            return
        if scenario == "superseded-final":
            assert "stored receipt or source paths changed" in result
            assert "anchor was updated from" in result
            return
        if scenario == "literal-failure-final":
            assert "source verification failed" in result
            assert "not UTF-8" in result
            assert "anchor was updated from" in result
            return
        assert "immediate verification failed" in result
        if scenario == "read-error-after-write":
            assert "anchor was updated from" in result
            assert (await original_get_node(DID)).properties["doctrine_bundle_hash"] == candidate.hash
        else:
            assert "anchor was unchanged" in result
            assert (await original_get_node(DID)).properties["doctrine_bundle_hash"] == before.hash


@pytest.mark.asyncio
async def test_reanchor_reports_when_a_newer_receipt_wins_before_readback(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _checkout(root)
    db = str(tmp_path / "agent.db")
    async with AsyncStorage(db, agent_id=DID) as first:
        await first.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        await anchor_doctrine_bundle(
            _agent(first, root, OrderedDict()),
            project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Revision B\n")
        candidate_b = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        agent = _agent(first, root, OrderedDict())
        source_token = await _preview_token(agent)
        async with AsyncStorage(db, agent_id=DID) as second:
            original_get_node = first.get_node
            reads = 0
            newer_hash = None

            async def concurrent_read(node_id):
                nonlocal reads, newer_hash
                reads += 1
                if reads == 3:
                    (root / "AGENTS.md").write_text("Revision C\n")
                    newer_hash = compute_doctrine_bundle_hash(
                        anchored_files=resolve_anchored_paths(project_root=root),
                        bootstrap_files=OrderedDict(),
                    ).hash
                    await reanchor_doctrine_bundle(
                        _agent(second, root, OrderedDict()),
                        project_root=root, bootstrap_files=OrderedDict(),
                        expected_hash=newer_hash, authorization="other process",
                    )
                return await original_get_node(node_id)

            monkeypatch.setattr(first, "get_node", concurrent_read)
            result = await CommandHandler(agent).handle(
                f"!reanchor-doctrine {candidate_b.hash} {source_token}",
                caller=CallerContext.sovereign(),
            )
            assert "newer doctrine receipt" in result
            assert candidate_b.hash in result and newer_hash in result
            assert (await original_get_node(DID)).properties["doctrine_bundle_hash"] == newer_hash


@pytest.mark.asyncio
async def test_reanchor_reports_newer_receipt_written_during_final_bootstrap_check(
    tmp_path, monkeypatch,
):
    from kestrel_sovereign.agent import doctrine_bundle as doctrine_module

    root = tmp_path / "checkout"
    _checkout(root)
    db = str(tmp_path / "agent.db")
    async with AsyncStorage(db, agent_id=DID) as first:
        await first.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent", properties={},
        ))
        await anchor_doctrine_bundle(
            _agent(first, root, OrderedDict()),
            project_root=root, bootstrap_files=OrderedDict(),
        )
        (root / "AGENTS.md").write_text("Revision B\n")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        agent = _agent(first, root, OrderedDict())
        token = await _preview_token(agent)
        async with AsyncStorage(db, agent_id=DID) as second:
            original_snapshot = doctrine_module.ratifiable_bootstrap_snapshot
            calls = 0
            newer_hash = None

            async def concurrent_snapshot(target):
                nonlocal calls, newer_hash
                if target is agent:
                    calls += 1
                if target is agent and calls == 3:
                    other_root = tmp_path / "next-checkout"
                    _checkout(other_root)
                    (other_root / "AGENTS.md").write_text("Revision C\n")
                    newer_hash = compute_doctrine_bundle_hash(
                        anchored_files=resolve_anchored_paths(project_root=other_root),
                        bootstrap_files=OrderedDict(),
                    ).hash
                    await reanchor_doctrine_bundle(
                        _agent(second, other_root, OrderedDict()),
                        project_root=other_root, bootstrap_files=OrderedDict(),
                        expected_hash=newer_hash, authorization="other process",
                    )
                return await original_snapshot(target)

            monkeypatch.setattr(doctrine_module, "ratifiable_bootstrap_snapshot", concurrent_snapshot)
            result = await CommandHandler(agent).handle(
                f"!reanchor-doctrine {candidate.hash} {token}",
                caller=CallerContext.sovereign(),
            )
            assert "stored receipt or source paths changed" in result
            assert "Doctrine bundle re-anchored" not in result
            assert (await first.get_node(DID)).properties["doctrine_bundle_hash"] == newer_hash


@contextmanager
def _require_prompt_fifo_refusal(path):
    """Release a regressed blocking FIFO read so the test can fail and clean up."""
    finished = Event()
    deadline_elapsed = Event()

    def release_blocked_reader():
        if finished.wait(5):
            return
        deadline_elapsed.set()
        while not finished.is_set():
            try:
                writer = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENXIO):
                    raise
            else:
                os.close(writer)
            finished.wait(0.05)

    watchdog = Thread(target=release_blocked_reader)
    watchdog.start()
    try:
        yield
    finally:
        finished.set()
        watchdog.join()
    assert not deadline_elapsed.is_set(), "Ratification waited for a writer to open a FIFO"


_POSIX_FIFO = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="named pipes are POSIX-only",
)


async def _ratify_while_write_lock_is_held(
    storage, monkeypatch, agent_id, command, agent, change,
):
    """Run ``command`` while another writer holds the receipt-write lock.

    Once ratification waits for that lock, ``change`` runs with an ExitStack
    that stays open until ratification finishes, and the lock is released.
    Returns the command result and the identity a second writer then reads
    under the same lock, which also proves ratification released it.
    """
    waiting = asyncio.Event()
    async with AsyncExitStack() as peers:
        if storage.backend_type == "sqlite":
            holder = await peers.enter_async_context(
                AsyncStorage(storage.db_path, agent_id=agent_id)
            )
            transaction = storage.transaction

            @asynccontextmanager
            async def observe_writer_slot(*, immediate=False):
                waiting.set()
                async with transaction(immediate=immediate):
                    yield

            monkeypatch.setattr(storage, "transaction", observe_writer_slot)
        else:
            # PostgreSQL uses a separate transaction connection per task.
            holder = storage
            lock_nodes = storage.lock_nodes_for_update

            async def observe_graph_lock(node_ids):
                if asyncio.current_task() is ratification:
                    waiting.set()
                return await lock_nodes(node_ids)

            monkeypatch.setattr(storage, "lock_nodes_for_update", observe_graph_lock)

        ratification = None
        with ExitStack() as watch:
            async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
                async with holder.transaction(immediate=True):
                    await holder.lock_nodes_for_update([agent_id])
                    ratification = tasks.create_task(CommandHandler(agent).handle(
                        command, caller=CallerContext.sovereign(),
                    ))
                    await waiting.wait()
                    change(watch)

        async with asyncio.timeout(5), holder.transaction(immediate=True):
            assert await holder.lock_nodes_for_update([agent_id]) == [agent_id]
            properties = (await holder.get_node(agent_id)).properties
    return ratification.result(), properties


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("change", [
    "content", "target", "appeared",
    pytest.param("fifo", marks=_POSIX_FIFO),
    pytest.param("fifo-extra", marks=_POSIX_FIFO),
])
async def test_reanchor_refuses_checkout_change_while_waiting_for_write_lock(
    tmp_path, monkeypatch, db_backend, change,
):
    root = tmp_path / "checkout"
    _checkout(root)
    guidance = root / "AGENTS.md"
    extra = root / "EXTRA.md"
    later = root / "LATER.md"
    first = root / "first.md"
    second = root / "second.md"
    first.write_text("Same guidance\n", encoding="utf-8")
    second.write_bytes(first.read_bytes())
    extra.symlink_to(first)
    # LATER.md is a configured extra that is absent when it is selected.
    extras = [extra.name, later.name]

    agent_id = f"{DID}:{uuid4().hex}"
    async with AsyncStorage(backend=db_backend, agent_id=agent_id) as storage:
        await storage.add_node(GraphNode(
            node_id=agent_id, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": extras},
        ))
        bootstrap = OrderedDict()
        agent = _agent(storage, root, bootstrap)
        agent.agent_id = agent_id
        await anchor_doctrine_bundle(agent, project_root=root, bootstrap_files=bootstrap)
        before = (await storage.get_node(agent_id)).properties
        guidance.write_text("Confirmed guidance\n", encoding="utf-8")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root, extra_paths=extras),
            bootstrap_files=bootstrap,
        )
        token = await _preview_token(agent)

        def change_checkout(watch):
            if change == "content":
                guidance.write_text("Changed guidance\n", encoding="utf-8")
            elif change == "target":
                extra.unlink()
                extra.symlink_to(second)
            elif change == "appeared":
                later.write_text("Doctrine that appeared during the wait\n", encoding="utf-8")
            else:
                replaced = guidance if change == "fifo" else extra
                replaced.unlink()
                os.mkfifo(replaced)
                watch.enter_context(_require_prompt_fifo_refusal(replaced))

        result, properties = await _ratify_while_write_lock_is_held(
            storage, monkeypatch, agent_id,
            f"!reanchor-doctrine {candidate.hash} {token}", agent, change_checkout,
        )

        assert result.startswith("🚨 Doctrine re-anchor refused:"), result
        if change.startswith("fifo"):
            replaced = guidance if change == "fifo" else extra
            assert f"Doctrine file cannot be read: {replaced}" in result, result
            assert "is not a regular file" in result, result
        else:
            assert "candidate hash or source paths changed before the receipt write" in result, result
        assert properties == before


@pytest.mark.asyncio
@_POSIX_FIFO
async def test_reanchor_refuses_fifo_extra_without_waiting_for_a_writer(tmp_path):
    root = tmp_path / "checkout"
    _checkout(root)
    extra = root / "EXTRA.md"
    async with AsyncStorage(str(tmp_path / "agent.db"), agent_id=DID) as storage:
        await storage.add_node(GraphNode(
            node_id=DID, node_type="agent", label="Anchored agent",
            properties={"doctrine_anchored_paths": [extra.name]},
        ))
        agent = _agent(storage, root, OrderedDict())
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=OrderedDict(),
        )
        properties = (await storage.get_node(DID)).properties
        os.mkfifo(extra)

        with _require_prompt_fifo_refusal(extra):
            with pytest.raises(
                DoctrineBundleError,
                match=rf"^Doctrine file cannot be read: {re.escape(str(extra))}: .* is not a regular file$",
            ):
                await reanchor_doctrine_bundle(
                    agent, project_root=root, bootstrap_files=OrderedDict(),
                    expected_hash=before.hash, authorization="test",
                )
        assert (await storage.get_node(DID)).properties == properties


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_reanchor_refuses_source_replaced_during_locked_recheck(
    tmp_path, monkeypatch, db_backend,
):
    root = tmp_path / "checkout"
    _checkout(root)
    guidance = root / "AGENTS.md"
    agent_id = f"{DID}:{uuid4().hex}"
    async with AsyncStorage(backend=db_backend, agent_id=agent_id) as storage:
        await storage.add_node(GraphNode(
            node_id=agent_id, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.agent_id = agent_id
        await anchor_doctrine_bundle(agent, project_root=root, bootstrap_files=OrderedDict())
        before = (await storage.get_node(agent_id)).properties
        guidance.write_text("Confirmed guidance\n", encoding="utf-8")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=OrderedDict(),
        )
        token = await _preview_token(agent)
        original_read = doctrine_bundle._read_ratifiable_identity
        armed = False
        replaced = []

        def read_then_replace(path):
            content = original_read(path)
            if armed and path == guidance and not replaced:
                # Same bytes in a new file: only the path check can tell.
                fresh = root / "replacement.md"
                fresh.write_bytes(content[0])
                fresh.replace(guidance)
                replaced.append(path)
            return content

        def arm(watch):
            nonlocal armed
            armed = True

        monkeypatch.setattr(doctrine_bundle, "_read_ratifiable_identity", read_then_replace)
        result, properties = await _ratify_while_write_lock_is_held(
            storage, monkeypatch, agent_id,
            f"!reanchor-doctrine {candidate.hash} {token}", agent, arm,
        )

        assert replaced == [guidance]
        assert result == (
            "🚨 Doctrine re-anchor refused: Doctrine source target could not "
            f"be verified while reading: {guidance}"
        ), result
        assert properties == before


@pytest.mark.asyncio
@pytest.mark.dual_backend
@_POSIX_FIFO
async def test_reanchor_refuses_soul_seed_fifo_while_waiting_for_write_lock(
    tmp_path, monkeypatch, db_backend,
):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    data.mkdir()
    # No canonical SOUL resource, so the locked check inspects the disk seed.
    canonical = SimpleNamespace(get_current_agent_resource=AsyncMock(return_value=None))
    builder = ContextBuilder(storage=canonical, agent_data_path=str(data))

    agent_id = f"{DID}:{uuid4().hex}"
    async with AsyncStorage(backend=db_backend, agent_id=agent_id) as storage:
        await storage.add_node(GraphNode(
            node_id=agent_id, node_type="agent", label="Anchored agent", properties={},
        ))
        agent = _agent(storage, root, OrderedDict())
        agent.agent_id = agent_id
        agent.context_builder = builder
        bootstrap = OrderedDict(builder._bootstrap_files)
        await anchor_doctrine_bundle(agent, project_root=root, bootstrap_files=bootstrap)
        before = (await storage.get_node(agent_id)).properties
        (root / "AGENTS.md").write_text("Confirmed guidance\n", encoding="utf-8")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        token = await _preview_token(agent)
        seed = data / "SOUL.md"

        def replace_seed_with_fifo(watch):
            os.mkfifo(seed)
            watch.enter_context(_require_prompt_fifo_refusal(seed))

        result, properties = await _ratify_while_write_lock_is_held(
            storage, monkeypatch, agent_id,
            f"!reanchor-doctrine {candidate.hash} {token}", agent, replace_seed_with_fifo,
        )

        assert result.startswith(
            "🚨 Doctrine re-anchor refused: SOUL.md seed could not be read before promotion:"
        ), result
        assert "is not a regular file" in result, result
        assert properties == before


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("change", [
    "reload",
    pytest.param("invalidated", marks=_POSIX_FIFO),
])
async def test_reanchor_refuses_live_bootstrap_change_while_waiting_for_write_lock(
    tmp_path, monkeypatch, db_backend, change,
):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    data.mkdir()
    tools = data / "TOOLS.md"
    tools.write_text("Confirmed tools\n", encoding="utf-8")
    loader = BootstrapLoader(agent_data_path=str(data), file_order=[tools.name])

    agent_id = f"{DID}:{uuid4().hex}"
    async with AsyncStorage(backend=db_backend, agent_id=agent_id) as storage:
        await storage.add_node(GraphNode(
            node_id=agent_id, node_type="agent", label="Anchored agent", properties={},
        ))
        bootstrap = OrderedDict(loader.load())
        agent = _agent(storage, root, bootstrap)
        agent.agent_id = agent_id
        agent.context_builder = _LoaderBuilder(loader)
        await anchor_doctrine_bundle(agent, project_root=root, bootstrap_files=bootstrap)
        before = (await storage.get_node(agent_id)).properties
        (root / "AGENTS.md").write_text("Confirmed guidance\n", encoding="utf-8")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        token = await _preview_token(agent)

        def change_bootstrap(watch):
            if change == "reload":
                tools.write_text("Reloaded tools\n", encoding="utf-8")
                loader.reload()
            else:
                # An added file invalidates the cache. The locked check must
                # refuse instead of reading sources, and this one would block.
                notes = data / "NOTES.md"
                os.mkfifo(notes)
                watch.enter_context(_require_prompt_fifo_refusal(notes))
                assert loader.add_file(notes.name)

        result, properties = await _ratify_while_write_lock_is_held(
            storage, monkeypatch, agent_id,
            f"!reanchor-doctrine {candidate.hash} {token}", agent, change_bootstrap,
        )

        assert result == (
            "🚨 Doctrine re-anchor refused: Live bootstrap inputs or source paths "
            "changed after validation; request a fresh preview"
        ), result
        assert properties == before


@pytest.mark.asyncio
@pytest.mark.dual_backend
@pytest.mark.parametrize("outcome", ["committed", "no-op"])
@pytest.mark.parametrize("change", ["content", "target"])
async def test_reanchor_reports_bootstrap_reload_during_final_identity_read(
    tmp_path, monkeypatch, db_backend, change, outcome,
):
    root = tmp_path / "checkout"
    _checkout(root)
    data = tmp_path / "agent-data"
    data.mkdir()
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("Confirmed tools\n", encoding="utf-8")
    second.write_bytes(first.read_bytes())
    source = data / "TOOLS.md"
    source.symlink_to(first)
    loader = BootstrapLoader(agent_data_path=str(data), file_order=[source.name])

    agent_id = f"{DID}:{uuid4().hex}"
    async with AsyncStorage(backend=db_backend, agent_id=agent_id) as storage:
        await storage.add_node(GraphNode(
            node_id=agent_id, node_type="agent", label="Anchored agent", properties={},
        ))
        bootstrap = OrderedDict(loader.load())
        agent = _agent(storage, root, bootstrap)
        agent.agent_id = agent_id
        agent.context_builder = _LoaderBuilder(loader)
        before = await anchor_doctrine_bundle(
            agent, project_root=root, bootstrap_files=bootstrap,
        )
        (root / "AGENTS.md").write_text("Updated guidance\n", encoding="utf-8")
        candidate = compute_doctrine_bundle_hash(
            anchored_files=resolve_anchored_paths(project_root=root),
            bootstrap_files=bootstrap,
        )
        command = f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}"
        if outcome == "no-op":
            ratified = await CommandHandler(agent).handle(
                command, caller=CallerContext.sovereign(),
            )
            assert ratified == (
                f"✅ Doctrine bundle re-anchored: {before.hash} → {candidate.hash}."
            ), ratified
            assert f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}" == command
        ratified_properties = (await storage.get_node(agent_id)).properties

        # The command's last identity read follows its immediate verification.
        original_verify = doctrine_bundle.verify_doctrine_bundle
        original_get_node = storage.get_node
        verified = False
        reloaded = False

        async def note_verification(*args, **kwargs):
            nonlocal verified
            snapshot = await original_verify(*args, **kwargs)
            verified = True
            return snapshot

        async def reload_during_final_identity_read(node_id):
            nonlocal reloaded
            node = await original_get_node(node_id)
            if verified and not reloaded:
                reloaded = True
                if change == "content":
                    first.write_text("Reloaded tools\n", encoding="utf-8")
                else:
                    source.unlink()
                    source.symlink_to(second)
                loader.reload()
            return node

        monkeypatch.setattr(doctrine_bundle, "verify_doctrine_bundle", note_verification)
        monkeypatch.setattr(storage, "get_node", reload_during_final_identity_read)
        result = await CommandHandler(agent).handle(
            command, caller=CallerContext.sovereign(),
        )

        assert reloaded
        write_status = (
            f"The anchor was updated from {before.hash} to {candidate.hash}"
            if outcome == "committed" else "The anchor was unchanged"
        )
        assert result == (
            f"⚠️ {write_status}, but source verification failed: Live bootstrap "
            "inputs or source paths changed after validation; request a fresh preview"
        ), result
        properties = (await original_get_node(agent_id)).properties
        assert properties["doctrine_bundle_hash"] == candidate.hash
        assert properties["doctrine_bundle_reanchor"]["old_hash"] == before.hash
        assert properties["doctrine_bundle_input_roles"]["bootstrap_sources"] == [
            json.dumps([str(source), str(first)], separators=(",", ":")),
        ]
        if outcome == "no-op":
            assert properties == ratified_properties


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
            f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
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
                f"!reanchor-doctrine {candidate.hash} {await _preview_token(agent)}",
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
