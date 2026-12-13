"""The generic paged recall read of a registered node type (#4155, rv-4135-1).

Every test here runs against a real SQLite agent store behind the real
``PrivacyEnforcingStorage``, with a real assertion store, because the
properties under test (ownership scope, keyset paging, canonical assertion
status, message trash state) live in those layers and not in a double.
"""

from __future__ import annotations

import base64
import dataclasses
import importlib
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.a2a.task_manager import TaskManager
from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.features import registered_recall
from kestrel_sovereign.features.memory.feature import MemoryFeature
from kestrel_sovereign.features.registered_recall import (
    ALIAS_REMOVAL_RELEASE,
    FIXED_RECALL_ALIASES,
    MAX_PAGE_SIZE,
    WITHHELD_REASONS,
    RecallRefused,
    ScopeCarrier,
    ServedType,
    SourceCheck,
    list_recall_types,
    read_node,
    read_page,
)
from kestrel_sovereign.features.save import feature as save_module
from kestrel_sovereign.features.save.feature import SaveFeature
from kestrel_sovereign.features.strategic_memory import ledger as ledger_module
from kestrel_sovereign.features.strategic_memory.feature import (
    StrategicMemoryFeature,
)
from kestrel_sovereign.kestrel_agent import KestrelAgent
from kestrel_sovereign.knowledge import AssertionQuery, AssertionStatus
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage.async_graph_store import AsyncGraphStore, GraphNode
from kestrel_sovereign.storage.node_type_registry import (
    Governance,
    derive_governance,
    list_node_types,
)
from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
from tests.utils import merge_base_recall
from tests.utils.recall_storage import governed_storage

AGENT = "did:test:recall-agent"
OTHER = "did:test:other-agent"

SERVED = {
    "action_item",
    "decision",
    "strategy_decision",
    "strategy_pattern",
    "strategy_blocker",
    "message",
}


@pytest.fixture
async def stores(tmp_path):
    async with governed_storage(str(tmp_path / "kestrel.db"), AGENT) as pair:
        yield pair


def _agent(storage, tmp_path):
    agent = MagicMock()
    agent.agent_id = AGENT
    agent.did = AGENT
    agent.agent_data_dir = str(tmp_path)
    agent.storage = storage
    agent.features = {}
    agent.get_feature = lambda name: agent.features.get(name)
    return agent


async def _save(agent) -> SaveFeature:
    feature = SaveFeature(agent)
    await feature.initialize()
    return feature


async def _strategic(agent) -> StrategicMemoryFeature:
    feature = StrategicMemoryFeature(agent)
    await feature.initialize()
    agent.features["StrategicMemoryFeature"] = feature
    return feature


def _decision(index, *, created_at, agent=AGENT, node_type="decision", **extra):
    return GraphNode(
        node_id=f"{node_type}:{agent}:{index:016x}",
        node_type=node_type,
        label=f"{node_type} {index}",
        properties={
            "text": f"{node_type} {index}",
            "agent_id": agent,
            "confidence": 0.8,
            **({"created_at": created_at} if created_at is not None else {}),
            **extra,
        },
    )


async def _recall(save, **kwargs):
    result = await save.recall(**kwargs)
    assert result.status is ToolResultStatus.OK, result
    return result.data


def _ids(data):
    return [row["node_id"] for row in data["results"]]


async def _all_pages(save, node_type, limit, **kwargs):
    seen, cursor, pages = [], "", 0
    while True:
        data = await _recall(save, node_type=node_type, limit=limit, cursor=cursor, **kwargs)
        seen.extend(_ids(data))
        pages += 1
        cursor = data["next_cursor"] or ""
        if not cursor:
            return seen, pages


# ---------------------------------------------------------------------------
# recall_types and the served-type declarations
# ---------------------------------------------------------------------------


async def test_recall_types_lists_registry(stores, tmp_path):
    storage, raw = stores
    save = await _save(_agent(storage, tmp_path))

    result = await save.recall_types()

    assert result.status is ToolResultStatus.OK, result
    listed = {row["node_type"]: row for row in result.data["types"]}
    registry = await list_node_types(raw.db)
    assert sorted(listed) == [entry.node_type for entry in registry]
    for entry in registry:
        row = listed[entry.node_type]
        for key, value in entry.to_dict().items():
            assert row[key] == value, (entry.node_type, key)
        governance = derive_governance(entry.node_type)
        assert row["governed"] is governance.governed
        assert row["governed_reason"] == governance.reason
        assert row["origin"] == ("projection" if entry.is_projection else "original")
        if row["generic_read"]:
            assert row["withheld_reason"] is None
        else:
            assert row["withheld_reason"], entry.node_type
    assert set(result.data["served"]) == SERVED
    assert listed["strategy_pattern"]["governed"] is True
    assert listed["strategy_blocker"]["governed"] is True
    assert listed["fact"]["governed"] is True
    assert listed["fact"]["generic_read"] is False
    assert "#4159" in listed["fact"]["withheld_reason"]
    assert listed["decision"]["canonical_home"] == "graph"
    assert listed["decision"]["is_projection"] is False
    assert listed["strategy_decision"]["canonical_home"] == "file"
    assert listed["strategy_decision"]["canonical_location"] == "STRATEGY.yaml"
    assert listed["strategy_decision"]["is_projection"] is True
    assert "API keys" in listed["feature_config"]["withheld_reason"]


def test_every_served_type_declares_scope_source_and_canonical_requirement():
    """C3 (au-4155-1): no served type goes without its three declarations.

    The three fields have no default, so a type added to ``_SERVED`` without
    one of them fails to construct; a default added to a field later fails
    here. The table pins what each type declares (Findings 5 and 6, and the
    message scoping of rv-4155-1).
    """
    fields = {f.name: f for f in dataclasses.fields(ServedType)}
    for name in ("scope", "source", "canonical_required"):
        assert fields[name].default is dataclasses.MISSING, name
        assert fields[name].default_factory is dataclasses.MISSING, name
    served = registered_recall._SERVED
    assert set(served) == SERVED
    for node_type, declaration in served.items():
        assert isinstance(declaration.scope, ScopeCarrier), node_type
        assert isinstance(declaration.source, SourceCheck), node_type
        assert type(declaration.canonical_required) is bool, node_type
    assert {
        node_type: (d.scope, d.source, d.canonical_required) for node_type, d in served.items()
    } == {
        "action_item": (ScopeCarrier.AGENT_ID_PROPERTY, SourceCheck.SOURCE_MESSAGE_ID, False),
        "decision": (ScopeCarrier.AGENT_ID_PROPERTY, SourceCheck.SOURCE_MESSAGE_ID, False),
        "strategy_decision": (ScopeCarrier.AGENT_ID_PROPERTY, SourceCheck.NONE, False),
        "strategy_pattern": (ScopeCarrier.AGENT_ID_PROPERTY, SourceCheck.NONE, True),
        "strategy_blocker": (ScopeCarrier.AGENT_ID_PROPERTY, SourceCheck.NONE, True),
        "message": (ScopeCarrier.NODE_ID_PREFIX, SourceCheck.OWN_ROW, False),
    }
    with pytest.raises(TypeError):
        ServedType(scope=None, source=SourceCheck.NONE, canonical_required=False)
    with pytest.raises(TypeError):
        ServedType(
            scope=ScopeCarrier.AGENT_ID_PROPERTY, source=SourceCheck.NONE, canonical_required=None
        )
    with pytest.raises(ValueError):
        ServedType(
            scope=ScopeCarrier.AGENT_ID_PROPERTY,
            source=SourceCheck.OWN_ROW,
            canonical_required=False,
        )


async def test_every_canonical_required_type_is_served_with_a_mapper(stores):
    """Finding 11: named types, so a missing mapper fails here, not elsewhere.

    ``withheld_reason`` withholds a governed type whose producer has no
    mapper, so asking "is every served governed type mapped" could never
    fail. This names the types that must be served and checks the mapper
    directly.
    """
    _, raw = stores
    required = {t for t, d in registered_recall._SERVED.items() if d.canonical_required}
    assert required == {"strategy_pattern", "strategy_blocker"}
    listed = {d.entry.node_type: d for d in await list_recall_types(raw.db)}
    for node_type in sorted(required):
        described = listed[node_type]
        assert described.served, (node_type, described.withheld)
        assert described.governance.governed, node_type
        module = importlib.import_module(described.governance.producer.module)
        assert callable(getattr(module, "graph_node_assertion_ids", None)), node_type


async def test_an_unregistered_or_withheld_type_is_refused(stores, tmp_path):
    storage, _ = stores
    save = await _save(_agent(storage, tmp_path))

    unregistered = await save.recall(node_type="no_such_type")
    withheld = await save.recall(node_type="feature_config")

    assert unregistered.status is ToolResultStatus.ERROR
    assert unregistered.data["refused"] == "unregistered"
    assert withheld.status is ToolResultStatus.ERROR
    assert withheld.data["refused"] == "withheld"
    assert "API keys" in withheld.error


def _governance_override(monkeypatch, node_type, governance):
    real = registered_recall.derive_governance

    def derive(name, **kwargs):
        return governance if name == node_type else real(name, **kwargs)

    monkeypatch.setattr(registered_recall, "derive_governance", derive)


async def test_a_canonical_required_type_governance_calls_ungoverned_is_refused(
    stores, tmp_path, monkeypatch
):
    """Finding 6: the canonical filter fails closed, not open.

    A producer/ontology pin mismatch, a broken vocabulary package or a
    missing producer module makes ``derive_governance`` report a ledger type
    ungoverned. The read then refuses the type instead of serving its graph
    nodes with no canonical check, so a retracted pattern stays out.
    """
    storage, _ = stores
    agent, _strategic_feature, save, assertion, node_id = await _pattern_and_its_assertion(
        storage, tmp_path
    )
    await storage.retract_assertion(
        assertion.assertion_id, assertion.revision_id, operation_id="test:retract:f6"
    )
    pin = "ledger_assertions binds ontology kestrel-vocab@1.3.0, not kestrel-vocab@1.2.0"
    _governance_override(
        monkeypatch, "strategy_pattern", Governance("strategy_pattern", False, pin)
    )

    for include_retired in (False, True):
        refused = await save.recall(node_type="strategy_pattern", include_retired=include_retired)
        assert refused.status is ToolResultStatus.ERROR, refused
        assert refused.data["refused"] == "withheld"
        assert "ungoverned" in refused.error and pin in refused.error
    lookup = await save.recall_get(node_id, node_type="strategy_pattern", include_retired=True)
    assert lookup.data["refused"] == "withheld"
    listed = {row["node_type"]: row for row in (await save.recall_types()).data["types"]}
    assert listed["strategy_pattern"]["generic_read"] is False
    assert pin in listed["strategy_pattern"]["withheld_reason"]
    assert listed["strategy_blocker"]["generic_read"] is True


@pytest.mark.parametrize("producer_module", [None, "kestrel_sovereign.features.registered_recall"])
async def test_a_canonical_required_type_with_no_mapping_producer_is_refused(
    stores, tmp_path, monkeypatch, producer_module
):
    """Governed with no producer, or one that maps no node: refused, not served.

    The listing names the reason rather than failing for every type.
    """
    storage, _ = stores
    agent, _strategic_feature, save, _assertion, node_id = await _pattern_and_its_assertion(
        storage, tmp_path
    )
    producer = derive_governance("strategy_pattern").producer
    if producer_module is not None:
        producer = dataclasses.replace(producer, module=producer_module)
    _governance_override(
        monkeypatch,
        "strategy_pattern",
        Governance("strategy_pattern", True, "test", None if producer_module is None else producer),
    )

    refused = await save.recall(node_type="strategy_pattern")
    lookup = await save.recall_get(node_id, node_type="strategy_pattern")
    listing = await save.recall_types()

    assert refused.data["refused"] == "withheld"
    assert "maps no graph node to its assertion" in refused.error
    assert lookup.data["refused"] == "withheld"
    assert listing.status is ToolResultStatus.OK, listing
    listed = {row["node_type"]: row for row in listing.data["types"]}
    assert listed["strategy_pattern"]["generic_read"] is False
    assert listed["strategy_blocker"]["generic_read"] is True


async def test_a_governed_type_not_declared_canonical_required_is_refused(
    stores, tmp_path, monkeypatch
):
    """A type that became governed is not served until its declaration says so."""
    storage, raw = stores
    await raw.graph.add_node(_decision(1, created_at="2026-07-01T00:00:00+00:00"))
    producer = derive_governance("strategy_pattern").producer
    _governance_override(
        monkeypatch, "decision", Governance("decision", True, "test producer", producer)
    )
    save = await _save(_agent(storage, tmp_path))

    refused = await save.recall(node_type="decision")

    assert refused.data["refused"] == "withheld"
    assert "does not require canonical status" in refused.error


# ---------------------------------------------------------------------------
# Paging, cap, scope, privacy
# ---------------------------------------------------------------------------


async def test_generic_read_is_paged_and_capped(stores, tmp_path):
    storage, raw = stores
    expected = []
    # Inserted out of node-id order, so storage order cannot stand in for the
    # node_id tie-break the keyset needs.
    for index in sorted(range(MAX_PAGE_SIZE + 37), key=lambda i: (i * 7919) % 241):
        # Ties on created_at, and unstamped rows, are where a keyset that is
        # not total would repeat or skip a row.
        created_at = None if index % 11 == 0 else f"2026-07-{1 + index % 9:02d}T00:00:00+00:00"
        node = _decision(index, created_at=created_at)
        await raw.graph.add_node(node)
        expected.append(node.node_id)
    save = await _save(_agent(storage, tmp_path))

    clamped = await _recall(save, node_type="decision", limit=MAX_PAGE_SIZE * 10)
    assert clamped["limit"] == MAX_PAGE_SIZE
    assert clamped["limit_clamped"] is True
    assert clamped["count"] == MAX_PAGE_SIZE
    assert clamped["next_cursor"]

    seen, pages = await _all_pages(save, "decision", 7)

    assert len(seen) == len(set(seen)), "a row came back twice"
    assert sorted(seen) == sorted(expected), "a row was skipped"
    assert pages == -(-len(expected) // 7)
    # Newest first, unstamped rows last.
    stamps = [
        (await raw.graph.get_node(node_id)).properties.get("created_at") for node_id in seen
    ]
    stamped = [s for s in stamps if s is not None]
    assert stamped == sorted(stamped, reverse=True)
    assert all(s is None for s in stamps[len(stamped):])


async def test_a_cursor_for_another_type_or_not_a_string_is_refused(stores, tmp_path):
    storage, raw = stores
    for index in range(3):
        await raw.graph.add_node(_decision(index, created_at="2026-07-01T00:00:00+00:00"))
    save = await _save(_agent(storage, tmp_path))
    first = await _recall(save, node_type="decision", limit=1)

    other = await save.recall(node_type="action_item", cursor=first["next_cursor"])
    garbage = await save.recall(node_type="decision", cursor="not-a-cursor")
    not_a_string = await save.recall(node_type="decision", cursor=17)
    nested = await save.recall(
        node_type="decision", cursor=base64.urlsafe_b64encode(b"[" * 200_000).decode()
    )

    assert other.data["refused"] == "bad_cursor"
    assert garbage.data["refused"] == "bad_cursor"
    assert not_a_string.data["refused"] == "bad_cursor"
    assert nested.data["refused"] == "bad_cursor"


async def test_generic_read_agent_scoped(stores, tmp_path):
    storage, raw = stores
    mine = _decision(1, created_at="2026-07-01T00:00:00+00:00")
    await raw.graph.add_node(mine)
    other_graph = AsyncGraphStore(raw.db, agent_id=OTHER)
    theirs = _decision(2, created_at="2026-07-02T00:00:00+00:00", agent=OTHER)
    await other_graph.add_node(theirs)
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="decision", limit=50)
    lookup = await save.recall_get(theirs.node_id, node_type="decision")

    assert _ids(data) == [mine.node_id]
    assert lookup.status is ToolResultStatus.ERROR
    assert lookup.data["missing"] == "not_found"


async def test_a_row_owned_here_but_naming_another_agent_is_not_returned(stores, tmp_path):
    """The agent_id property carrier holds even where the ownership ledger would not."""
    storage, raw = stores
    mine = _decision(1, created_at="2026-07-01T00:00:00+00:00")
    await raw.graph.add_node(mine)
    theirs = _decision(2, created_at="2026-07-02T00:00:00+00:00", agent=OTHER)
    await AsyncGraphStore(raw.db, agent_id=OTHER).add_node(theirs)
    await raw.db.execute(
        "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
        (theirs.node_id, AGENT),
    )
    assert await raw.graph.get_node(theirs.node_id) is not None, "owned here too"
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="decision", limit=50)
    lookup = await save.recall_get(theirs.node_id, node_type="decision")

    assert _ids(data) == [mine.node_id]
    assert lookup.data["missing"] == "foreign"


async def test_an_unbound_graph_store_is_refused(stores, tmp_path):
    storage, raw = stores
    await raw.graph.add_node(_decision(1, created_at="2026-07-01T00:00:00+00:00"))
    raw.graph = AsyncGraphStore(raw.db)

    with pytest.raises(RecallRefused) as refused:
        await read_page(
            storage=storage,
            registry_db=raw.db,
            agent_id=AGENT,
            node_types=("decision",),
            conversation_store=raw.conversation,
        )

    assert refused.value.reason == "unscoped"


async def test_a_missing_or_foreign_conversation_store_is_refused(stores, tmp_path):
    """A type whose source is a message is refused when that cannot be checked."""
    storage, raw = stores
    async with governed_storage(str(raw.db_path), OTHER) as (_, other_raw):
        for node_types in (("message",), ("decision",), ("action_item",)):
            with pytest.raises(RecallRefused) as missing:
                await read_page(
                    storage=storage, registry_db=raw.db, agent_id=AGENT, node_types=node_types
                )
            assert missing.value.reason == "unavailable", node_types
            with pytest.raises(RecallRefused) as foreign:
                await read_page(
                    storage=storage,
                    registry_db=raw.db,
                    agent_id=AGENT,
                    node_types=node_types,
                    conversation_store=other_raw.conversation,
                )
            assert foreign.value.reason == "unscoped", node_types
    # A type with no message source needs no conversation store.
    page = await read_page(
        storage=storage, registry_db=raw.db, agent_id=AGENT, node_types=("strategy_decision",)
    )
    assert page.rows == ()


@pytest.mark.parametrize(
    "mode", [PrivacyMode.EPHEMERAL, PrivacyMode.ISOLATED, PrivacyMode.DEIDENTIFIED]
)
async def test_generic_read_through_privacy_wrapper(stores, tmp_path, mode):
    storage, raw = stores
    await raw.graph.add_node(_decision(1, created_at="2026-07-01T00:00:00+00:00"))
    save = await _save(_agent(storage, tmp_path))
    assert (await _recall(save, node_type="decision"))["count"] == 1

    # The raw store, unwrapped, is refused outright.
    with pytest.raises(RecallRefused) as unwrapped:
        await read_page(
            storage=raw, registry_db=raw.db, agent_id=AGENT, node_types=("decision",)
        )
    assert unwrapped.value.reason == "not_privacy_wrapped"

    storage.set_privacy_mode(mode)
    results = {
        "recall": await save.recall(node_type="decision"),
        "recall_get": await save.recall_get(
            _decision(1, created_at=None).node_id, node_type="decision"
        ),
    }

    for name, result in results.items():
        assert result.status is ToolResultStatus.ERROR, name
        assert result.data["refused"] == "privacy", name


async def test_a_store_failure_is_a_failed_result_and_control_is_raised(
    stores, tmp_path, monkeypatch
):
    """Finding 7: only a refusal was turned into a result before."""
    storage, _ = stores
    save = await _save(_agent(storage, tmp_path))

    async def broken(**_):
        raise RuntimeError("the graph store is gone")

    monkeypatch.setattr(save_module, "read_page", broken)
    monkeypatch.setattr(save_module, "read_node", broken)
    failed_page = await save.recall(node_type="decision")
    failed_lookup = await save.recall_get("decision:x", node_type="decision")
    for result in (failed_page, failed_lookup):
        assert result.status is ToolResultStatus.ERROR, result
        assert "the graph store is gone" in result.error

    async def withdrawn(**_):
        raise ExecutionAuthorityError("original authority withdrawn")

    monkeypatch.setattr(save_module, "read_page", withdrawn)
    monkeypatch.setattr(save_module, "read_node", withdrawn)
    with pytest.raises(ExecutionAuthorityError):
        await save.recall(node_type="decision")
    with pytest.raises(ExecutionAuthorityError):
        await save.recall_get("decision:x", node_type="decision")


def _routed_save(tmp_path):
    """SaveFeature registered through the agent's own wiring on a real TaskManager."""
    manager = TaskManager.from_backend(
        SQLiteBackend(":memory:"),
        scope=NativeRecipientScope(AGENT),
        owns_backend=False,
        include_memory=False,
        include_feedback=False,
    )
    save = SaveFeature(_agent(MagicMock(), tmp_path))
    KestrelAgent._wire_feature_a2a(SimpleNamespace(task_manager=manager), save)
    return manager, save


def test_recall_types_command_routes_to_recall_types(tmp_path):
    """Finding 10: ``!recall`` must not claim ``!recall-types``.

    The prefix table compares whole words, so the one-word ``!recall-types``
    is its own registered prefix, not ``!recall`` followed by anything.
    """
    manager, save = _routed_save(tmp_path)

    assert manager.get_agent_for_command("!recall-types") == (save.name, "recall_types")


@pytest.mark.parametrize("command", ["!recalls foo", "!recall-typesX", "!recallget x"])
def test_an_unregistered_word_reaches_the_feature_fallback(tmp_path, monkeypatch, command):
    """The table leaves a word that only starts with ``!recall`` to the feature.

    The route is whatever ``SaveFeature.get_skill_for_command`` answers. That
    fallback is the SDK's ``Feature.get_skill_for_command``, which resolves
    with the same whole-word function as the prefix table (#4308), so it
    claims none of these lines and nothing routes them.
    """
    manager, save = _routed_save(tmp_path)
    fallback = save.get_skill_for_command
    asked = []

    def spy(line):
        asked.append(line)
        return fallback(line)

    monkeypatch.setattr(save, "get_skill_for_command", spy)

    routed = manager.get_agent_for_command(command)

    assert asked == [command]
    assert fallback(command) is None
    assert routed is None


@pytest.mark.parametrize(
    ("command", "skill", "args"),
    [
        ("!recall list", "recall_list", {}),
        ("!recall list structured 3", "recall_list", {"item_type": "structured", "limit": 3}),
        ("!recall get decision:x decision", "recall_get", {"item_id": "decision:x", "node_type": "decision"}),
        ("!recall delete item-1", "recall_delete", {"item_id": "item-1"}),
        ("  !RECALL   Get  item-1", "recall_get", {"item_id": "item-1"}),
        ("!recall foo", "recall", {"query": "foo"}),
        ("!recall", "recall", {}),
        ("!recall listing", "recall", {"query": "listing"}),
    ],
)
def test_recall_subcommands_reach_their_own_tool(tmp_path, command, skill, args):
    """#4253: the longest registered prefix wins, not the first word.

    ``!recall`` used to claim every ``!recall ...`` line, so ``!recall get X``
    searched saved items for "get". The routed tool's own parser then binds
    the rest of the line, as ``TaskManager.execute_command`` does.
    """
    manager, save = _routed_save(tmp_path)

    assert manager.get_agent_for_command(command) == (save.name, skill)
    parsed = save._get_tool_by_name(skill).parse_command_args(command)
    assert {name: parsed[name] for name in args} == args


# ---------------------------------------------------------------------------
# Governed types: canonical status
# ---------------------------------------------------------------------------


async def _pattern_and_its_assertion(storage, tmp_path):
    agent = _agent(storage, tmp_path)
    strategic = await _strategic(agent)
    added = await strategic.strategy_add_pattern(
        pattern="reviews find real defects", implication="keep them"
    )
    assert added.status is ToolResultStatus.OK, added
    assertions = await storage.query_assertions(AssertionQuery(limit=100))
    assert len(assertions) == 1, "the ledger projection wrote the row's assertion"
    save = await _save(agent)
    data = await _recall(save, node_type="strategy_pattern")
    assert data["count"] == 1
    assert data["results"][0]["canonical_status"] == "active"
    return agent, strategic, save, assertions[0], data["results"][0]["node_id"]


async def test_retracted_assertion_node_not_returned(stores, tmp_path):
    storage, _ = stores
    agent, strategic, save, assertion, node_id = await _pattern_and_its_assertion(
        storage, tmp_path
    )

    await storage.retract_assertion(
        assertion.assertion_id, assertion.revision_id, operation_id="test:retract:4155"
    )

    data = await _recall(save, node_type="strategy_pattern")
    assert data["count"] == 0
    assert data["withheld"] == {"canonical_inactive": 1}
    lookup = await save.recall_get(node_id, node_type="strategy_pattern")
    assert lookup.status is ToolResultStatus.ERROR
    assert lookup.data["missing"] == "canonical_inactive"


async def test_erased_assertion_node_not_returned(stores, tmp_path):
    storage, _ = stores
    agent, strategic, save, assertion, node_id = await _pattern_and_its_assertion(
        storage, tmp_path
    )

    await storage.erase_assertion(assertion.assertion_id, operation_id="test:erase:4155")

    # Erasure deletes the assertion and keeps no record of it, so the read
    # cannot tell it from one never written: it is withheld as absent.
    for include_retired in (False, True):
        data = await _recall(
            save, node_type="strategy_pattern", include_retired=include_retired
        )
        assert data["count"] == 0, include_retired
        assert data["withheld"] == {"canonical_absent": 1}
    lookup = await save.recall_get(node_id, node_type="strategy_pattern", include_retired=True)
    assert lookup.data["missing"] == "canonical_absent"


async def test_a_retired_pattern_returns_only_on_request_labelled_retracted(stores, tmp_path):
    storage, _ = stores
    agent, strategic, save, assertion, node_id = await _pattern_and_its_assertion(
        storage, tmp_path
    )
    pattern_id = (await storage.get_node(node_id)).properties["row_id"]

    await strategic.strategy_supersede_pattern(pattern_id=pattern_id, reason="re-measured")

    current = await _recall(save, node_type="strategy_pattern")
    retired = await _recall(save, node_type="strategy_pattern", include_retired=True)
    assert current["count"] == 0
    assert _ids(retired) == [node_id]
    assert retired["results"][0]["canonical_status"] == AssertionStatus.RETRACTED.value


async def test_anonymous_mode_refuses_governed_types_and_their_rows_read_as_absent(
    stores, tmp_path
):
    """ANONYMOUS writes no canonical assertions (rv-4155-1, Finding 2).

    The read refuses the governed types there, naming the mode. A row written
    in it has no assertion, so a later read in a mode that checks canonical
    status withholds it as absent, while a row written with its assertion is
    still returned. Ungoverned types still read in ANONYMOUS.
    """
    storage, raw = stores
    agent, strategic, save, assertion, kept = await _pattern_and_its_assertion(
        storage, tmp_path
    )
    await raw.graph.add_node(_decision(1, created_at="2026-07-01T00:00:00+00:00"))
    storage.set_privacy_mode(PrivacyMode.ANONYMOUS)

    added = await strategic.strategy_add_pattern(pattern="learned while anonymous")
    assert added.status is ToolResultStatus.OK, added
    nodes = await storage.graph.query_nodes_by_type_and_property(
        "strategy_pattern", filters={"agent_id": AGENT}
    )
    assert len(nodes) == 2, "the graph projection wrote the row"
    assert [a.assertion_id for a in await storage.query_assertions(AssertionQuery(limit=100))] == [
        assertion.assertion_id
    ], "the assertion projection did not: anonymous mode refuses the write"

    for node_type in ("strategy_pattern", "strategy_blocker"):
        refused = await save.recall(node_type=node_type)
        assert refused.status is ToolResultStatus.ERROR, node_type
        assert refused.data["refused"] == "privacy", node_type
        assert "anonymous" in refused.error, node_type
    lookup = await save.recall_get(kept, node_type="strategy_pattern")
    assert lookup.data["refused"] == "privacy"
    assert (await _recall(save, node_type="decision"))["count"] == 1

    storage.set_privacy_mode(PrivacyMode.NORMAL)
    data = await _recall(save, node_type="strategy_pattern")
    assert _ids(data) == [kept]
    assert data["withheld"] == {"canonical_absent": 1}
    assert "anonymous" in data["withheld_reasons"]["canonical_absent"]


# ---------------------------------------------------------------------------
# message: scope by owner table and id prefix, trash state of its own row
# ---------------------------------------------------------------------------


_EPOCH = datetime(2026, 7, 1, tzinfo=timezone.utc)


def _message_properties(row_id, *, stamp_agent):
    return {
        "message_id": str(row_id),
        **({"agent_id": AGENT} if stamp_agent else {}),
        # Later rows are newer, so the newest message has the highest id.
        "created_at": (_EPOCH + timedelta(minutes=row_id)).isoformat(),
    }


async def _message_with_node(storage, raw, text, *, stamp_agent=True):
    row_id = await storage.add_conversation("user", text)
    node_id = f"message:{AGENT}:{row_id}"
    await raw.graph.add_node(GraphNode(
        node_id=node_id,
        node_type="message",
        label=f"Message {row_id}",
        properties=_message_properties(row_id, stamp_agent=stamp_agent),
    ))
    return row_id, node_id


async def test_trashed_message_not_returned(stores, tmp_path):
    storage, raw = stores
    kept_row, kept = await _message_with_node(storage, raw, "kept")
    trashed_row, trashed = await _message_with_node(storage, raw, "trashed")
    save = await _save(_agent(storage, tmp_path))
    assert (await _recall(save, node_type="message"))["count"] == 2

    assert await storage.delete_conversation_message(trashed_row, AGENT) is True

    # Recorded on #4155 (rv-4135-1 asked for the check): trashing a message
    # stamps conversation_history.deleted_at and leaves its graph node, so the
    # node is reachable through the graph after the message is in Trash.
    assert await raw.graph.get_node(trashed) is not None
    data = await _recall(save, node_type="message")
    assert _ids(data) == [kept]
    assert data["withheld"] == {"source_trashed": 1}
    lookup = await save.recall_get(trashed, node_type="message")
    assert lookup.data["missing"] == "source_trashed"


async def test_a_message_without_an_agent_id_property_is_served(stores, tmp_path):
    """C2 (au-4155-1): owner row and id prefix scope a message, not the property."""
    storage, raw = stores
    row_id, node_id = await _message_with_node(storage, raw, "no property", stamp_agent=False)
    stored = await raw.graph.get_node(node_id)
    assert "agent_id" not in stored.properties, "the bound store stamps no property"
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="message")
    lookup = await save.recall_get(node_id, node_type="message")

    assert _ids(data) == [node_id]
    assert data["withheld"] == {}
    assert lookup.status is ToolResultStatus.OK, lookup
    assert lookup.data["result"]["node_id"] == node_id


async def _insert_legacy_message_node(raw, agent_id, row_id):
    """A message node as a pre-#2649 writer left it: no agent_id, no owner row."""
    await raw.db.execute(
        "INSERT OR IGNORE INTO graph_nodes (node_id, node_type, label, properties) "
        "VALUES (?, 'agent', ?, ?)",
        (agent_id, agent_id, json.dumps({})),
    )
    node_id = f"message:{agent_id}:{row_id}"
    await raw.db.execute(
        "INSERT INTO graph_nodes (node_id, node_type, label, properties) VALUES (?, ?, ?, ?)",
        (node_id, "message", f"Message {row_id}",
         json.dumps(_message_properties(row_id, stamp_agent=False))),
    )
    return node_id


async def test_a_legacy_message_node_is_served_after_the_ownership_backfill(stores, tmp_path):
    """rv-4155-1 (4): an upgraded database's message nodes stay readable.

    Message nodes written before #2649 carry no ``properties.agent_id``; the
    ownership backfill records their owner from the id prefix and does not
    stamp the property. Pushing ``agent_id`` into SQL for ``message`` (as
    eca5d166 did) would drop every such node silently. Another agent's legacy
    node is owned by that agent and returned by neither read.
    """
    storage, raw = stores
    mine_row = await storage.add_conversation("user", "before the owner table")
    mine = await _insert_legacy_message_node(raw, AGENT, mine_row)
    async with governed_storage(str(raw.db_path), OTHER) as (other, other_raw):
        theirs_row = await other.add_conversation("user", "another agent's")
        theirs = await _insert_legacy_message_node(other_raw, OTHER, theirs_row)
    assert await raw.graph.get_node(mine) is None, "unowned before the backfill"

    await raw.db._backfill_graph_ownership()

    owners = dict(await raw.db.fetchall(
        "SELECT node_id, agent_id FROM graph_node_owners WHERE node_id IN (?, ?)",
        (mine, theirs),
    ))
    assert owners == {mine: AGENT, theirs: OTHER}
    assert "agent_id" not in (await raw.graph.get_node(mine)).properties
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="message")
    page = await read_page(
        storage=storage,
        registry_db=raw.db,
        agent_id=AGENT,
        node_types=("message",),
        conversation_store=raw.conversation,
    )
    found = await read_node(
        storage=storage,
        registry_db=raw.db,
        agent_id=AGENT,
        node_type="message",
        node_id=mine,
        conversation_store=raw.conversation,
    )
    other_lookup = await read_node(
        storage=storage,
        registry_db=raw.db,
        agent_id=AGENT,
        node_type="message",
        node_id=theirs,
        conversation_store=raw.conversation,
    )

    assert _ids(data) == [mine]
    assert [row.node.node_id for row in page.rows] == [mine]
    assert page.withheld == {}
    assert found.row is not None and found.row.node.node_id == mine
    assert other_lookup.row is None and other_lookup.missing == "not_found"


async def test_a_message_node_owned_here_with_another_agents_prefix_is_foreign(
    stores, tmp_path
):
    """The id prefix is the message scope carrier: failing it is withheld and counted."""
    storage, raw = stores
    _, mine = await _message_with_node(storage, raw, "mine")
    row_id = await storage.add_conversation("user", "a live row of mine")
    stray = GraphNode(
        node_id=f"message:{OTHER}:{row_id}",
        node_type="message",
        label=f"Message {row_id}",
        properties=_message_properties(row_id, stamp_agent=False),
    )
    await AsyncGraphStore(raw.db, agent_id=OTHER).add_node(stray)
    await raw.db.execute(
        "INSERT INTO graph_node_owners (node_id, agent_id) VALUES (?, ?)",
        (stray.node_id, AGENT),
    )
    assert await raw.graph.get_node(stray.node_id) is not None, "owned here too"
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="message")
    lookup = await save.recall_get(stray.node_id, node_type="message")

    assert _ids(data) == [mine]
    assert data["withheld"] == {"foreign": 1}
    assert lookup.data["missing"] == "foreign"
    assert "not found" in lookup.error


async def test_an_archived_message_is_live_and_a_purged_one_is_not(stores, tmp_path):
    """Trash and erasure withhold a message; the consolidator's decay does not.

    ``memory_consolidator._archive_decayed`` stamps ``archived_at`` on any
    message whose strength decays below its floor, so archived means "faded",
    not trashed or erased. ``get_conversation_message`` hides archived rows,
    which is why the read does not ask it.
    """
    storage, raw = stores
    archived_row, archived = await _message_with_node(storage, raw, "faded")
    purged_row, purged = await _message_with_node(storage, raw, "destroyed")
    # The decay archive's own write: archived_at on the row, nothing else.
    await raw.db.execute(
        "UPDATE conversation_history SET archived_at = ? WHERE id = ?",
        (_EPOCH.isoformat(), archived_row),
    )
    assert await storage.purge_conversation_message(purged_row, AGENT) is True
    assert await storage.get_conversation_message(archived_row) is None, (
        "the other liveness check: an archived row reads as gone"
    )
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type="message")
    archived_lookup = await save.recall_get(archived, node_type="message")
    purged_lookup = await save.recall_get(purged, node_type="message")

    assert _ids(data) == [archived]
    assert data["withheld"] == {"source_trashed": 1}
    assert data["withheld_reasons"] == {"source_trashed": WITHHELD_REASONS["source_trashed"]}
    assert archived_lookup.status is ToolResultStatus.OK
    assert purged_lookup.data["missing"] == "source_trashed"
    assert "Trash or purged" in purged_lookup.error


async def test_live_message_ids_reads_trash_state_only(stores):
    """The conversation store's id-only liveness read the generic read uses."""
    storage, raw = stores
    live = await storage.add_conversation("user", "live")
    archived = await storage.add_conversation("user", "archived")
    trashed = await storage.add_conversation("user", "trashed")
    purged = await storage.add_conversation("user", "purged")
    await raw.db.execute(
        "UPDATE conversation_history SET archived_at = ? WHERE id = ?",
        (_EPOCH.isoformat(), archived),
    )
    assert await storage.delete_conversation_message(trashed, AGENT) is True
    assert await storage.purge_conversation_message(purged, AGENT) is True
    async with governed_storage(str(raw.db_path), OTHER) as (other, _):
        theirs = await other.add_conversation("user", "another agent's")

    found = await raw.conversation.live_message_ids(
        [live, archived, trashed, purged, theirs, 10_000]
    )

    assert found == {live, archived}
    assert await raw.conversation.live_message_ids([]) == set()
    # More ids than one IN clause takes.
    many = range(1, raw.conversation._LIVE_ID_CHUNK * 2 + 7)
    assert await raw.conversation.live_message_ids(many) == {live, archived}


async def _messages(storage, raw, *, total, trashed_newest):
    """``total`` messages, the newest ``trashed_newest`` in Trash."""
    made = [await _message_with_node(storage, raw, f"message {n}") for n in range(total)]
    for row_id, _ in made[total - trashed_newest:]:
        assert await storage.delete_conversation_message(row_id, AGENT) is True
    return [node_id for _, node_id in reversed(made[: total - trashed_newest])]


async def test_a_page_is_filled_past_withheld_rows(stores, tmp_path):
    """A page whose newest rows are withheld is not returned short (#4155 review).

    30 messages exist and the 10 newest are in Trash, so 20 are live. One
    bounded query of 10 finds only trashed messages; the read queries on
    until the page is full and says what it withheld.
    """
    storage, raw = stores
    live = await _messages(storage, raw, total=30, trashed_newest=10)
    save = await _save(_agent(storage, tmp_path))

    first = await _recall(save, node_type="message", limit=10)

    assert _ids(first) == live[:10]
    assert first["withheld"] == {"source_trashed": 10}
    assert first["stopped_short"] is False
    assert first["next_cursor"], "ten more live messages remain"
    rest = await _recall(save, node_type="message", limit=10, cursor=first["next_cursor"])
    assert _ids(rest) == live[10:]
    assert rest["withheld"] == {}, "a withheld row is counted on the page that passed it"


async def test_a_page_stopped_at_the_scan_bound_says_so(stores, tmp_path, monkeypatch):
    """A short page is partial when the read stopped before the type ran out."""
    storage, raw = stores
    live = await _messages(storage, raw, total=30, trashed_newest=10)
    monkeypatch.setattr(registered_recall, "MAX_SCAN_QUERIES", 1)
    save = await _save(_agent(storage, tmp_path))

    result = await save.recall(node_type="message", limit=10)

    assert result.status is ToolResultStatus.PARTIAL, result
    assert result.data["results"] == []
    assert result.data["withheld"] == {"source_trashed": 10}
    assert result.data["stopped_short"] is True
    assert result.data["next_cursor"]
    assert "older rows past next_cursor were not read" in result.error
    rest = await _recall(save, node_type="message", limit=10, cursor=result.data["next_cursor"])
    assert _ids(rest) == live[:10]


# ---------------------------------------------------------------------------
# action_item and decision: the message each was extracted from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("node_type", ["action_item", "decision"])
async def test_a_row_whose_source_message_is_gone_is_withheld(stores, tmp_path, node_type):
    """Finding 5: an extracted row is served only while its source message is live.

    ``schema_router`` writes the message text into the row and names the
    message as ``source_message_id``. Trash and purge leave the row in place
    (no cascade), so the read withholds it and counts it. A row with no
    source message, and an archived source, are served.
    """
    storage, raw = stores
    rows = {}
    for name in ("live", "archived", "trashed", "purged"):
        rows[name] = await storage.add_conversation("user", f"call my lawyer ({name})")
    nodes = {
        name: _decision(index, created_at=f"2026-07-0{index + 1}T00:00:00+00:00",
                        node_type=node_type, source_message_id=str(row_id))
        for index, (name, row_id) in enumerate(rows.items())
    }
    nodes["unsourced"] = _decision(5, created_at="2026-07-06T00:00:00+00:00",
                                   node_type=node_type, source_message_id=None)
    nodes["unverifiable"] = _decision(6, created_at="2026-07-07T00:00:00+00:00",
                                      node_type=node_type, source_message_id="not-a-row")
    for node in nodes.values():
        await raw.graph.add_node(node)
    await raw.db.execute(
        "UPDATE conversation_history SET archived_at = ? WHERE id = ?",
        (_EPOCH.isoformat(), rows["archived"]),
    )
    assert await storage.delete_conversation_message(rows["trashed"], AGENT) is True
    assert await storage.purge_conversation_message(rows["purged"], AGENT) is True
    save = await _save(_agent(storage, tmp_path))

    data = await _recall(save, node_type=node_type, limit=50)

    assert set(_ids(data)) == {
        nodes[name].node_id for name in ("live", "archived", "unsourced")
    }
    assert data["withheld"] == {"source_trashed": 2, "source_unverifiable": 1}
    for name in ("trashed", "purged"):
        assert await raw.graph.get_node(nodes[name].node_id) is not None, "no purge cascade"
        lookup = await save.recall_get(nodes[name].node_id, node_type=node_type)
        assert lookup.data["missing"] == "source_trashed", name
    unverifiable = await save.recall_get(nodes["unverifiable"].node_id, node_type=node_type)
    assert unverifiable.data["missing"] == "source_unverifiable"


# ---------------------------------------------------------------------------
# Home and projection
# ---------------------------------------------------------------------------


async def test_result_names_home_and_projection(stores, tmp_path):
    storage, raw = stores
    agent = _agent(storage, tmp_path)
    extracted = _decision(1, created_at="2026-07-03T00:00:00+00:00")
    await raw.graph.add_node(extracted)
    strategic = await _strategic(agent)
    await strategic.strategy_add_decision(decision="adopt durable leases", rationale="cron drops them")
    save = await _save(agent)

    rows = (await _recall(save, node_type="decision,strategy_decision", limit=10))["results"]

    homes = {row["node_type"]: row["home"] for row in rows}
    assert homes["decision"] == {
        "registered_type": "decision",
        "owning_feature": "core",
        "canonical_home": "graph",
        "canonical_location": "graph_nodes",
        "is_projection": False,
        "origin": "original",
    }
    assert homes["strategy_decision"]["canonical_home"] == "file"
    assert homes["strategy_decision"]["canonical_location"] == "STRATEGY.yaml"
    assert homes["strategy_decision"]["is_projection"] is True
    assert homes["strategy_decision"]["origin"] == "projection"
    assert homes["strategy_decision"]["owning_feature"] == "StrategicMemoryFeature"

    # A projected decision still typed ``decision`` (pre-split writer or
    # restore) is labelled with the file home, as mark_superseded treats it.
    projected = next(row for row in rows if row["node_type"] == "strategy_decision")
    await raw.db.execute(
        "UPDATE graph_nodes SET node_type = 'decision' WHERE node_id = ?",
        (projected["node_id"],),
    )
    relabelled = (await _recall(save, node_type="decision", limit=10))["results"]
    marked = next(row for row in relabelled if row["node_id"] == projected["node_id"])
    assert marked["home"]["registered_type"] == "strategy_decision"
    assert marked["home"]["is_projection"] is True


def test_no_knowledge_prefixed_tools():
    from kestrel_sovereign.feature_inventory import build_inventory

    inventory = build_inventory()
    names = [tool.name for feature in inventory.features for tool in feature.tools]
    assert names, "the inventory found no tools at all"
    assert [name for name in names if name.startswith("knowledge_")] == []
    assert "recall_types" in names


# ---------------------------------------------------------------------------
# The five fixed recall tools, aliases of the generic read (#4254, rv-4155-1)
# ---------------------------------------------------------------------------


CONCEPT = f"concept:{AGENT}:alice"


def _memory(agent) -> MemoryFeature:
    feature = MemoryFeature.__new__(MemoryFeature)
    feature.agent = agent
    feature.agent_id = AGENT
    return feature


def _extracted(index, node_type, *, created_at, source=None, **extra):
    """An action item or decision as ``schema_router`` writes one."""
    if source is not None:
        extra["source_message_id"] = str(source)
    return _decision(index, created_at=created_at, node_type=node_type, **extra)


async def _concept(raw):
    await raw.graph.add_node(GraphNode(
        node_id=CONCEPT, node_type="concept", label="alice",
        properties={"agent_id": AGENT, "category": "proper_noun"},
    ))


async def _mentioning(storage, raw, text, *, recorded_at, stamp_agent=False):
    """A message that mentions ``CONCEPT``, as the linker and router leave it.

    ``recorded_at=None`` is the linker's bare ``mentions`` edge, which the
    router never enriched.
    """
    row_id, node_id = await _message_with_node(storage, raw, text, stamp_agent=stamp_agent)
    properties = (
        None if recorded_at is None
        else {"sentiment": "positive", "topics": ["weekend"], "recorded_at": recorded_at}
    )
    await raw.graph.add_edge(node_id, CONCEPT, "mentions", properties=properties)
    return row_id, node_id


def _stamp(minute):
    return (_EPOCH + timedelta(minutes=minute)).isoformat()


#: The page sizes the parity test pages each alias at. On a page of two a
#: withheld row can fall between two the page returns; on a page of one each
#: withheld row opens the page after a cursor.
PARITY_PAGES = (1, 2)
#: A limit under which a merge-base tool returns every row of the legacy world.
EVERY_ROW = 1000
#: A source message named the way extracted rows named one before #2314.
_PRE_2314_SOURCE = "5b1e2a9c-6f0d-4c1b-9d7e-0a1b2c3d4e5f"
#: The rule an alias withholds an extracted row by, for its source's state.
_SOURCE_RULES = {
    "trashed": "source_trashed",
    "purged": "source_trashed",
    "uuid": "source_unverifiable",
}


async def _legacy_row(storage, raw, index, node_type, source, *, created_at, **extra):
    """An action item or decision as an older writer left it, on ``source``.

    ``source`` is the state of the message the row stands on: ``live``,
    ``trashed`` or ``purged`` (a conversation row in that state); ``uuid``
    (an id that is no conversation row); or ``absent`` / ``null`` (the row
    names no message). Returns the node id.
    """
    row_id = None
    if source in ("live", "trashed", "purged"):
        row_id = await storage.add_conversation("user", f"{node_type} {index} ({source})")
    elif source == "uuid":
        row_id = _PRE_2314_SOURCE
    elif source == "null":
        extra["source_message_id"] = None
    else:
        assert source == "absent", source
    node = _extracted(index, node_type, created_at=created_at, source=row_id, **extra)
    await raw.graph.add_node(node)
    if source == "trashed":
        assert await storage.delete_conversation_message(row_id, AGENT) is True
    elif source == "purged":
        assert await storage.purge_conversation_message(row_id, AGENT) is True
    return node.node_id


async def _legacy_world(storage, raw, tmp_path):
    """Rows of all five tools' types as older writers left them, pages of each.

    Message nodes carry no ``agent_id`` property (before #2649), and two
    ``mentions`` edges are the linker's bare edge. Extracted rows carry no
    epistemic fields, or some; some name no source message, one names it by
    a UUID, and one has no ``created_at``. A STRATEGY.yaml decision is still
    typed ``decision`` (before #4248). Each read the parity test makes returns
    at least three pages at every size in ``PARITY_PAGES``.

    ``withheld`` names the deliberate differences from the merge-base tools,
    with the rule the aliases withhold each by: three mentioning messages are
    in Trash, and some extracted rows stand on a message in Trash or purged, or
    name one by an id that is no conversation row. The merge-base tools
    returned them all. Any other difference would be a regression.
    """
    agent = _agent(storage, tmp_path)
    strategic = await _strategic(agent)
    withheld, unsourced = {}, set()

    await _concept(raw)
    # Written out of stamp order. Newest first, the mentions at minutes 8 and
    # 5 each fall between two live ones on a page of two.
    mentions = {
        minute: await _mentioning(storage, raw, f"alice at {minute}", recorded_at=_stamp(minute))
        for minute in (3, 9, 1, 6, 8, 2, 5, 7, 4)
    }
    # Two bare edges, which sort last and then by message node id. The second
    # is in Trash, so a page of one ends on the first, an unstamped edge.
    unenriched = [
        await _mentioning(storage, raw, f"alice, unenriched {n}", recorded_at=None)
        for n in range(2)
    ]
    assert unenriched[0][1] < unenriched[1][1]
    mid_page_mentions = {mentions[minute][1] for minute in (8, 5)}
    for row_id, node_id in (mentions[8], mentions[5], unenriched[1]):
        assert await storage.delete_conversation_message(row_id, AGENT) is True
        withheld[node_id] = "source_trashed"

    async def extracted(index, node_type, source, **extra):
        node_id = await _legacy_row(storage, raw, index, node_type, source, **extra)
        if source in _SOURCE_RULES:
            withheld[node_id] = _SOURCE_RULES[source]
        elif source in ("absent", "null"):
            unsourced.add(node_id)

    action_sources = {
        5: "trashed", 8: "purged", 10: "absent", 12: "trashed", 15: "uuid", 17: "null",
    }
    for index in range(1, 21):
        extra = {"status": "cancelled" if index == 20 else ("done" if index % 2 else "pending")}
        if index % 3:
            extra["assignee_concept_id"] = CONCEPT
        if index % 4 == 0:
            extra.update(claim_certainty=0.9, claim_source="direct")
        if index in (3, 14):
            extra["superseded_by"] = "action_item:x"
        await extracted(
            index, "action_item", action_sources.get(index, "live"),
            created_at=None if index == 19 else _stamp(index), **extra,
        )
    decision_sources = ("live", "absent", "live", "trashed", "live", "purged", "uuid", "null")
    for index, source in enumerate(decision_sources, start=1):
        extra = {}
        if index == 3:
            extra["superseded_by"] = "decision:x"
        if index == 5:
            extra.update(claim_certainty=0.7, claim_source="inferred")
        await extracted(
            index, "decision", source, created_at=f"2026-07-0{index}T12:00:00+00:00", **extra
        )
    await strategic.strategy_add_decision(decision="adopt durable leases", rationale="cron drops them")
    await strategic.strategy_add_decision(decision="keep one ledger", rationale="one source of truth")
    projected = (await raw.graph.query_nodes_by_type_and_property(
        "strategy_decision", filters={"agent_id": AGENT}
    ))[0]
    # Both STRATEGY.yaml decisions are stamped today. The merge-base query left
    # the order of equal stamps to the database and the keyset read breaks the
    # tie by node id, so the pre-split row gets a stamp of its own.
    await raw.db.execute(
        "UPDATE graph_nodes SET node_type = 'decision', "
        "properties = json_set(properties, '$.created_at', '2026-07-09T00:00:00+00:00') "
        "WHERE node_id = ?",
        (projected.node_id,),
    )

    # A ledger gains its rows over days, and stamps each with the day it is
    # written. Each write here is on a day of its own, for the same reason.
    clock = SimpleNamespace(day=date(2026, 6, 1))

    async def next_day(write, **arguments):
        clock.day += timedelta(days=1)
        result = await write(**arguments)
        assert result.status is ToolResultStatus.OK, result
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger_module, "date", SimpleNamespace(today=lambda: clock.day))
        patterns = [
            await next_day(
                strategic.strategy_add_pattern, pattern=f"pattern {n}: reviews find defects"
            )
            for n in range(7)
        ]
        for added in (patterns[1], patterns[4]):
            await next_day(
                strategic.strategy_supersede_pattern,
                pattern_id=added.data["pattern_id"], reason="re-measured",
            )
        blockers = [
            await next_day(
                strategic.strategy_add_blocker,
                issue=f"#{n}", title=f"blocker {n}", **({"severity": "high"} if n % 2 else {}),
            )
            for n in range(7)
        ]
        for added in (blockers[2], blockers[5]):
            await next_day(
                strategic.strategy_resolve_blocker,
                issue=added.data["blocker_id"], resolution="landed",
            )
    return SimpleNamespace(
        strategic=strategic,
        memory=_memory(agent),
        withheld=withheld,
        unsourced=unsourced,
        mid_page_mentions=mid_page_mentions,
    )


def _alias_rows(result, key):
    """An alias's rows without the fields it adds (``home``, ``canonical_status``)."""
    assert result.status is ToolResultStatus.OK, result
    assert result.data["deprecated_alias"]["removal_release"] == ALIAS_REMOVAL_RELEASE
    assert all(row.pop("home")["registered_type"] for row in result.data[key])
    for row in result.data[key]:
        row.pop("canonical_status", None)
    return result.data[key]


async def _alias_pages(call, key, id_key, limit, **kwargs):
    """One alias read, paged to its end through ``next_cursor``.

    Returns its rows, the ids of each page that returned any, and what its
    pages withheld, summed.
    """
    rows, pages, withheld, cursor = [], [], Counter(), ""
    for _ in range(EVERY_ROW):
        result = await call(limit=limit, cursor=cursor, **kwargs)
        page = _alias_rows(result, key)
        rows.extend(page)
        if page:
            pages.append([row[id_key] for row in page])
        withheld.update(result.data["withheld"])
        cursor = result.data["next_cursor"] or ""
        if not cursor:
            return rows, pages, dict(withheld)
    pytest.fail(f"{key}: a cursor on each of {EVERY_ROW} pages")


def _mid_page(expected_ids, pages, withheld_ids):
    """The withheld ids that fall between two ids one page returned."""
    page_of = {row_id: n for n, page in enumerate(pages) for row_id in page}
    found = set()
    for position, row_id in enumerate(expected_ids):
        if row_id not in withheld_ids:
            continue
        before = [i for i in expected_ids[:position] if i in page_of]
        after = [i for i in expected_ids[position + 1:] if i in page_of]
        if before and after and page_of[before[-1]] == page_of[after[0]]:
            found.add(row_id)
    return found


async def test_alias_parity(stores, tmp_path):
    """rv-4155-1, #4259: each alias, paged to its end, returns what the merge-base tool did.

    Measured against frozen copies of the merge-base tools
    (``tests/utils/merge_base_recall.py``), not against the aliases or the
    generic read, on legacy-shaped rows. Each alias read is paged to its end
    through ``next_cursor`` at every size in ``PARITY_PAGES``, over at least
    three pages, and the whole result is compared with every row the
    merge-base tool returned for the same read.

    The two deliberate differences are asserted, not left to parity. A row
    whose source message, or a mention whose message, is in Trash or purged
    is withheld as ``source_trashed``, and a row that names its source by an
    id that is no conversation row as ``source_unverifiable``; each is
    counted where it is withheld, mid-page included. A row that names no
    source message is served, as it was.
    """
    storage, raw = stores
    world = await _legacy_world(storage, raw, tmp_path)
    graph = storage.graph
    memory, strategic = world.memory, world.strategic
    leaked, served, mid_page = set(), set(), {}

    async def compare(owner, tool, key, id_key, expected, retired_count=0, **kwargs):
        """``tool`` paged to its end against ``expected``; returns what it withheld."""
        expected_ids = [row[id_key] for row in expected]
        rules = {i: world.withheld[i] for i in expected_ids if i in world.withheld}
        kept = [row for row in expected if row[id_key] not in rules]
        withheld = dict(Counter(rules.values()) + Counter(retired=retired_count))
        for size in PARITY_PAGES:
            rows, pages, counted = await _alias_pages(
                getattr(owner, tool), key, id_key, size, **kwargs
            )
            context = (tool, kwargs, size)
            assert rows == kept, context
            assert counted == withheld, context
            assert len(pages) >= 3, context
            if size > 1:
                mid_page.setdefault(tool, set()).update(_mid_page(expected_ids, pages, rules))
        leaked.update(rules)
        served.update(row[id_key] for row in kept)
        return withheld

    for kwargs in (
        {}, {"include_superseded": True}, {"status": "done"}, {"status": "pending"},
        {"assignee_concept_id": CONCEPT}, {"days": 3650},
    ):
        expected = await merge_base_recall.recall_action_items(
            graph, AGENT, limit=EVERY_ROW, **kwargs
        )
        everything = await merge_base_recall.recall_action_items(
            graph, AGENT, limit=EVERY_ROW, **{**kwargs, "include_superseded": True}
        )
        withheld = await compare(
            memory, "recall_action_items", "action_items", "id", expected,
            len(everything) - len(expected), **kwargs,
        )
        if not kwargs:
            assert withheld == {"retired": 2, "source_trashed": 3, "source_unverifiable": 1}
    for kwargs in ({}, {"include_superseded": True}):
        expected = await merge_base_recall.recall_decisions(graph, AGENT, limit=EVERY_ROW, **kwargs)
        everything = await merge_base_recall.recall_decisions(
            graph, AGENT, limit=EVERY_ROW, include_superseded=True
        )
        withheld = await compare(
            memory, "recall_decisions", "decisions", "id", expected,
            len(everything) - len(expected), **kwargs,
        )
        if not kwargs:
            assert withheld == {"retired": 1, "source_trashed": 2, "source_unverifiable": 1}
    expected = await merge_base_recall.recall_interactions(
        graph, AGENT, person_concept_id=CONCEPT, limit=EVERY_ROW
    )
    assert await compare(
        memory, "recall_interactions", "interactions", "message_node_id", expected,
        person_concept_id=CONCEPT,
    ) == {"source_trashed": 3}
    for tool, key, node_type, flag in (
        ("recall_patterns", "patterns", "strategy_pattern", "include_superseded"),
        ("recall_blockers", "blockers", "strategy_blocker", "include_resolved"),
    ):
        for retired in (False, True):
            expected = await merge_base_recall.recall_ledger_rows(
                graph, AGENT, node_type, include_retired=retired, limit=EVERY_ROW
            )
            assert await compare(
                strategic, tool, key, "node_id", expected, **{flag: retired}
            ) == {}, (tool, retired)

    # Every deliberate difference was exercised: the merge-base tool returned
    # the row, and the alias withheld it by its rule.
    assert leaked == set(world.withheld)
    # A row that names no source message stands on none, and is served.
    assert world.unsourced and world.unsourced <= served
    # A withheld row between two rows of one page shifted nothing: the
    # stamped mentions in Trash fell mid-page, and so did a row of each
    # extracted type.
    assert mid_page["recall_interactions"] == world.mid_page_mentions
    assert mid_page["recall_action_items"] and mid_page["recall_decisions"]


@pytest.mark.parametrize(
    ("tool", "node_type", "key"),
    [("recall_action_items", "action_item", "action_items"),
     ("recall_decisions", "decision", "decisions")],
)
async def test_an_alias_withholds_a_row_whose_source_message_is_gone(
    stores, tmp_path, tool, node_type, key
):
    """Finding 5: the fixed tools served rows whose source message was in Trash.

    The merge-base tool returns every row below. The alias returns the same
    rows less exactly the ones whose source message is in Trash or purged,
    or names a message by an id that is not a conversation row (the UUIDs
    written before #2314), and counts each as withheld.
    """
    storage, raw = stores
    memory = _memory(_agent(storage, tmp_path))
    names = ("live", "archived", "trashed", "purged")
    sources = {name: await storage.add_conversation("user", f"call my lawyer ({name})")
               for name in names}
    nodes = {
        name: _extracted(index, node_type, created_at=f"2026-07-0{index}T00:00:00+00:00",
                         source=sources[name])
        for index, name in enumerate(names, start=1)
    }
    nodes["uuid"] = _extracted(5, node_type, created_at="2026-07-05T00:00:00+00:00",
                               source="5b1e2a9c-6f0d-4c1b-9d7e-0a1b2c3d4e5f")
    for node in nodes.values():
        await raw.graph.add_node(node)
    await raw.db.execute(
        "UPDATE conversation_history SET archived_at = ? WHERE id = ?",
        (_EPOCH.isoformat(), sources["archived"]),
    )
    assert await storage.delete_conversation_message(sources["trashed"], AGENT) is True
    assert await storage.purge_conversation_message(sources["purged"], AGENT) is True

    oracle = getattr(merge_base_recall, tool)
    before = [row["id"] for row in await oracle(storage.graph, AGENT)]
    result = await getattr(memory, tool)()

    assert result.status is ToolResultStatus.OK, result
    gone = {nodes[name].node_id for name in ("trashed", "purged", "uuid")}
    assert set(before) >= gone, "the merge-base tool returned them"
    assert [row["id"] for row in result.data[key]] == [i for i in before if i not in gone]
    assert result.data["withheld"] == {"source_trashed": 2, "source_unverifiable": 1}
    assert result.data["withheld_reasons"]["source_trashed"] == WITHHELD_REASONS["source_trashed"]
    assert "withheld 2 source_trashed, 1 source_unverifiable" in result.confirmation


@pytest.mark.parametrize("node_type", ["action_item", "decision"])
async def test_a_row_that_names_no_source_message_is_served(stores, tmp_path, node_type):
    """The no-source_message_id policy (#4254), pinned.

    Trash and purge are states of a conversation row. A row that names no
    source message stands on none: ``SchemaRouter`` writes one only when it
    is given no persisted message id, with a random node id and no
    ``records_*`` edge, so no stored message can be trashed out from under
    it. It is served by the generic read and the alias even when every
    conversation row is in Trash. Naming a message by an unreadable id is the
    other case, and is withheld.
    """
    storage, raw = stores
    agent = _agent(storage, tmp_path)
    for n in range(3):
        row = await storage.add_conversation("user", f"message {n}")
        assert await storage.delete_conversation_message(row, AGENT) is True
    absent = _extracted(1, node_type, created_at="2026-07-01T00:00:00+00:00")
    null = _extracted(2, node_type, created_at="2026-07-02T00:00:00+00:00",
                      source_message_id=None)
    empty = _extracted(3, node_type, created_at="2026-07-03T00:00:00+00:00",
                       source_message_id="")
    assert "source_message_id" not in absent.properties
    for node in (absent, null, empty):
        await raw.graph.add_node(node)

    generic = await _recall(await _save(agent), node_type=node_type)
    tool = "recall_action_items" if node_type == "action_item" else "recall_decisions"
    alias = await getattr(_memory(agent), tool)()

    served = {null.node_id, absent.node_id}
    assert set(_ids(generic)) == served
    assert generic["withheld"] == {"source_unverifiable": 1}
    key = "action_items" if node_type == "action_item" else "decisions"
    assert {row["id"] for row in alias.data[key]} == served
    assert alias.data["withheld"] == {"source_unverifiable": 1}


async def test_recall_interactions_fills_its_page_past_trashed_messages(stores, tmp_path):
    """Attempt-1 P1-a: the limit counts only messages the read returns.

    30 messages mention the person and the 10 newest are in Trash. The alias
    returns the 10 newest live ones, says it withheld 10, and pages on to the
    rest through its cursor.
    """
    storage, raw = stores
    await _concept(raw)
    made = [
        await _mentioning(storage, raw, f"alice {n}", recorded_at=_stamp(n)) for n in range(30)
    ]
    for row_id, _ in made[20:]:
        assert await storage.delete_conversation_message(row_id, AGENT) is True
    live = [node_id for _, node_id in reversed(made[:20])]
    memory = _memory(_agent(storage, tmp_path))

    first = await memory.recall_interactions(person_concept_id=CONCEPT, limit=10)
    rest = await memory.recall_interactions(
        person_concept_id=CONCEPT, limit=10, cursor=first.data["next_cursor"]
    )

    assert first.status is ToolResultStatus.OK, first
    assert [i["message_node_id"] for i in first.data["interactions"]] == live[:10]
    assert first.data["withheld"] == {"source_trashed": 10}
    assert first.data["next_cursor"]
    assert first.data["stopped_short"] is False
    assert [i["message_node_id"] for i in rest.data["interactions"]] == live[10:]
    assert rest.data["withheld"] == {}
    assert rest.data["next_cursor"] is None
    assert first.data["interactions"][0]["properties"]["sentiment"] == "positive"


async def test_recall_interactions_reads_the_concepts_edges_not_every_message(
    stores, tmp_path, monkeypatch
):
    """Finding 8: the candidates are the concept's in-edges.

    Fifty messages mention nobody. The alias fetches only the three message
    nodes whose edges name the concept, by id, and never queries the type
    unnarrowed. A cursor issued for one concept does not continue another's.
    """
    storage, raw = stores
    await _concept(raw)
    for n in range(50):
        await _message_with_node(storage, raw, f"unrelated {n}")
    mentioning = {
        (await _mentioning(storage, raw, f"alice {n}", recorded_at=_stamp(n)))[1]
        for n in range(3)
    }
    calls = []
    original = AsyncGraphStore.query_nodes_by_type_and_property

    async def recording(self, node_type, filters=None, **kwargs):
        calls.append((node_type, kwargs.get("node_ids")))
        return await original(self, node_type, filters, **kwargs)

    monkeypatch.setattr(AsyncGraphStore, "query_nodes_by_type_and_property", recording)
    memory = _memory(_agent(storage, tmp_path))

    result = await memory.recall_interactions(person_concept_id=CONCEPT, limit=2)

    assert {i["message_node_id"] for i in result.data["interactions"]} <= mentioning
    message_calls = [ids for node_type, ids in calls if node_type == "message"]
    assert message_calls and all(ids is not None for ids in message_calls)
    assert {node_id for ids in message_calls for node_id in ids} <= mentioning
    refused = await memory.recall_interactions(
        person_concept_id=f"concept:{AGENT}:bob", cursor=result.data["next_cursor"]
    )
    assert refused.status is ToolResultStatus.ERROR
    assert refused.data["refused"] == "bad_cursor"


async def test_an_alias_pages_within_its_own_filters(stores, tmp_path):
    """An alias's cursor continues only a read narrowed the same way."""
    storage, raw = stores
    for index in range(1, 21):
        await raw.graph.add_node(_extracted(
            index, "action_item", created_at=_stamp(index),
            status="done" if index % 2 else "pending",
        ))
    memory = _memory(_agent(storage, tmp_path))

    seen, cursor = [], ""
    while True:
        page = await memory.recall_action_items(status="done", limit=3, cursor=cursor)
        assert page.status is ToolResultStatus.OK, page
        seen.extend(row["id"] for row in page.data["action_items"])
        cursor = page.data["next_cursor"] or ""
        if not cursor:
            break
    first = await memory.recall_action_items(status="done", limit=3)
    other = await memory.recall_action_items(status="pending", cursor=first.data["next_cursor"])
    generic = await (await _save(memory.agent)).recall(
        node_type="action_item", cursor=first.data["next_cursor"]
    )

    assert len(seen) == len(set(seen)) == 10
    assert {row["status"] for row in [n.properties for n in [
        await raw.graph.get_node(node_id) for node_id in seen
    ]]} == {"done"}
    assert other.data["refused"] == "bad_cursor"
    assert generic.data["refused"] == "bad_cursor"


@pytest.mark.parametrize("limit", [True, False])
@pytest.mark.parametrize("alias", FIXED_RECALL_ALIASES, ids=lambda alias: alias.tool)
async def test_a_bool_limit_is_refused_by_every_alias_as_by_the_generic_read(
    stores, tmp_path, alias, limit
):
    """#4261: an alias read ``limit=True`` as 1, where the generic read refuses it.

    One rule on both surfaces: a bool is not an integer, so each alias refuses
    it as ``bad_limit``, as ``recall(node_type=...)`` does, and reads nothing.
    ``limit=False`` is refused for being a bool, not for being below 1.
    """
    storage, raw = stores
    agent = _agent(storage, tmp_path)
    for index in range(1, 4):
        await raw.graph.add_node(_extracted(index, "action_item", created_at=_stamp(index)))
        await raw.graph.add_node(_extracted(index, "decision", created_at=_stamp(index)))
    if alias.feature == "MemoryFeature":
        owner = _memory(agent)
    else:
        owner = await _strategic(agent)
    arguments = {"limit": limit}
    if alias.tool == "recall_interactions":
        arguments["person_concept_id"] = CONCEPT

    refused = await getattr(owner, alias.tool)(**arguments)
    generic = await (await _save(agent)).recall(
        node_type=",".join(alias.node_types), limit=limit
    )

    for result in (refused, generic):
        assert result.status is ToolResultStatus.ERROR, result
        assert result.data["refused"] == "bad_limit", result
        assert f"limit must be an integer, got {limit!r}" in result.error
    assert refused.data["deprecated_alias"]["tool"] == alias.tool


@pytest.mark.parametrize("limit", [0, MAX_PAGE_SIZE + 1])
@pytest.mark.parametrize("alias", FIXED_RECALL_ALIASES, ids=lambda alias: alias.tool)
async def test_an_out_of_range_limit_is_refused_by_every_alias(stores, tmp_path, alias, limit):
    """#4261: every alias refuses a limit outside ``[1, MAX_PAGE_SIZE]``.

    The fixed tools refused one before they became aliases, and
    :func:`alias_limit` keeps that rule. The generic read clamps the same
    value instead. Each alias is checked on its own, because one wired to
    :func:`clamp_limit` would silently serve a clamped page.
    """
    storage, raw = stores
    agent = _agent(storage, tmp_path)
    for index in range(1, 4):
        await raw.graph.add_node(_extracted(index, "action_item", created_at=_stamp(index)))
        await raw.graph.add_node(_extracted(index, "decision", created_at=_stamp(index)))
    if alias.feature == "MemoryFeature":
        owner = _memory(agent)
    else:
        owner = await _strategic(agent)
    arguments = {"limit": limit}
    if alias.tool == "recall_interactions":
        arguments["person_concept_id"] = CONCEPT

    refused = await getattr(owner, alias.tool)(**arguments)

    assert refused.status is ToolResultStatus.ERROR, refused
    assert refused.data["refused"] == "bad_limit", refused
    assert f"limit must be in [1, {MAX_PAGE_SIZE}], got {limit}" in refused.error
    assert refused.data["deprecated_alias"]["tool"] == alias.tool


async def test_an_alias_filter_cannot_replace_the_reads_own(stores, tmp_path):
    storage, raw = stores
    with pytest.raises(RecallRefused) as refused:
        await read_page(
            storage=storage,
            registry_db=raw.db,
            agent_id=AGENT,
            node_types=("strategy_pattern",),
            filters={"status": "superseded"},
        )
    assert refused.value.reason == "bad_request"
    with pytest.raises(RecallRefused):
        await read_page(
            storage=storage,
            registry_db=raw.db,
            agent_id=AGENT,
            node_types=("decision",),
            conversation_store=raw.conversation,
            filters={"agent_id": OTHER},
        )


async def test_recall_patterns_and_blockers_follow_the_generic_reads_anonymous_rule(
    stores, tmp_path
):
    """Attempt-1 P1-b, the fixed-tool side: as recall(node_type=...) behaves.

    ANONYMOUS writes no canonical assertions, so both aliases are refused
    there, naming the mode. A pattern added in it is withheld as
    ``canonical_absent`` by a later read, and the note names that cause, not
    a hand edit of the ledger.
    """
    storage, raw = stores
    agent = _agent(storage, tmp_path)
    strategic = await _strategic(agent)
    await strategic.strategy_add_pattern(pattern="written with its assertion")
    storage.set_privacy_mode(PrivacyMode.ANONYMOUS)

    for tool in (strategic.recall_patterns, strategic.recall_blockers):
        refused = await tool()
        assert refused.status is ToolResultStatus.ERROR, tool
        assert refused.data["refused"] == "privacy"
        assert "anonymous" in refused.error
        assert refused.data["deprecated_alias"]["removal_release"] == ALIAS_REMOVAL_RELEASE
    added = await strategic.strategy_add_pattern(pattern="learned while anonymous")
    assert added.status is ToolResultStatus.OK, added
    storage.set_privacy_mode(PrivacyMode.NORMAL)

    result = await strategic.recall_patterns()

    assert result.status is ToolResultStatus.PARTIAL, result
    assert [row["text"] for row in result.data["patterns"]] == ["written with its assertion"]
    assert result.data["withheld"] == {"canonical_absent": 1}
    assert WITHHELD_REASONS["canonical_absent"] in result.error
    assert "anonymous" in result.error
    assert "by hand" not in result.error
    assert result.data["completeness_checked"] is True


def test_fixed_tools_are_marked_deprecated_with_their_removal_release():
    owners = {"MemoryFeature": MemoryFeature, "StrategicMemoryFeature": StrategicMemoryFeature}
    assert {alias.tool for alias in FIXED_RECALL_ALIASES} == {
        "recall_decisions",
        "recall_action_items",
        "recall_patterns",
        "recall_blockers",
        "recall_interactions",
    }
    for alias in FIXED_RECALL_ALIASES:
        assert alias.removal_release == ALIAS_REMOVAL_RELEASE
        description = getattr(owners[alias.feature], alias.tool)._tool_schema["description"]
        assert description.startswith("Deprecated alias of recall("), alias.tool
        assert f"removed in {ALIAS_REMOVAL_RELEASE}" in description, alias.tool
