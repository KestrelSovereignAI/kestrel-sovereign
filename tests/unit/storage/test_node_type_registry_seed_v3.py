"""#4156: ``action_item`` is superseded in place (rv-4156-1).

``action_item`` is a graph original owned by core that shares its writer and
home with ``decision``, so its retire behaviour is ``graph_supersede``, not
``owning_feature``. Only that entry, and only that field, changes; the v3 seed
migration brings a database seeded before the correction across it. Nothing
here enables a type on the retire verb or changes a permission.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kestrel_sovereign.storage import node_type_registry as registry
from kestrel_sovereign.storage.async_database import AsyncDatabase
from kestrel_sovereign.storage.node_type_registry import (
    ACTION_ITEM_NODE_TYPE,
    SEED_ENTRIES,
    SEED_V2_ACTION_ITEM,
    SEED_V3_MARKER,
    CanonicalHome,
    RetireBehaviour,
    SeedV3Refused,
    apply_seed_v3,
    get_node_type,
    list_node_types,
    register_node_type,
)
from kestrel_sovereign.storage.schema_router import CLAIM_SHAPED_NODE_TYPES

AGENT = "did:test:actions"
OLD_ID = f"action:{AGENT}:old"
NEW_ID = f"action:{AGENT}:new"

SEEDS = {entry.node_type: entry for entry in SEED_ENTRIES}


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "kestrel_prime.db"


async def rewind_to_v2(database: AsyncDatabase) -> None:
    """Put a database's ``action_item`` entry back as the v1 and v2 seeds left it."""
    await database.execute(
        f"DELETE FROM {registry.TABLE} WHERE node_type = ?", (ACTION_ITEM_NODE_TYPE,)
    )
    await register_node_type(database, SEED_V2_ACTION_ITEM)
    await database.execute("DELETE FROM schema_backfills WHERE name = ?", (SEED_V3_MARKER,))


async def v2_seeded_database(path: Path, *alterations: tuple) -> None:
    """A database as #4248 left it: v1 and v2 markers, the v2 ``action_item``.

    Each ``(sql, params)`` alteration runs in the same session, before the
    next open runs the v3 migration.
    """
    database = await AsyncDatabase.sqlite(str(path))
    try:
        await rewind_to_v2(database)
        assert await get_node_type(database, ACTION_ITEM_NODE_TYPE) == SEED_V2_ACTION_ITEM
        markers = {
            row[0] for row in await database.fetchall("SELECT name FROM schema_backfills")
        }
        assert {registry.SEED_MARKER, registry.SEED_V2_MARKER} <= markers
        assert SEED_V3_MARKER not in markers
        for sql, params in alterations:
            await database.execute(sql, params)
    finally:
        await database.close()


def _registry_rows(path: Path) -> dict:
    """Every registry row by node type, without the time it was registered."""
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        columns = [
            row[1] for row in connection.execute(f"PRAGMA table_info({registry.TABLE})")
        ]
        rows = connection.execute(f'SELECT * FROM "{registry.TABLE}"').fetchall()
    finally:
        connection.close()
    return {
        row[0]: {
            column: value
            for column, value in zip(columns, row)
            if column != "registered_at"
        }
        for row in rows
    }


def _graph_and_markers(path: Path) -> dict:
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        return {
            table: sorted(connection.execute(f'SELECT * FROM "{table}"').fetchall(), key=repr)
            for table in ("graph_nodes", "graph_edges", "graph_node_owners", "schema_backfills")
        }
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# rv-4156-1's added acceptance tests
# ---------------------------------------------------------------------------


@pytest.fixture(params=["fresh", "upgraded_from_v2"])
async def registered(request, db_path):
    """The registry a freshly created database holds, and an upgraded v2 one."""
    if request.param == "upgraded_from_v2":
        await v2_seeded_database(db_path)
    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        yield {entry.node_type: entry for entry in await list_node_types(database)}
    finally:
        await database.close()


async def test_registry_retire_mode_consistent(registered):
    """Projection => retire through the canonical home; graph original =>
    supersede in place (rv-4156-1).

    Bounded to ``CLAIM_SHAPED_NODE_TYPES``, the types ``mark_superseded``
    supersedes (au-batch-11-28-1 B2). The other graph originals keep the
    ``owning_feature`` mode they were seeded with; no other type changes here.
    """
    assert CLAIM_SHAPED_NODE_TYPES <= registered.keys()
    for node_type in sorted(CLAIM_SHAPED_NODE_TYPES):
        entry = registered[node_type]
        if entry.is_projection:
            assert entry.retire_behaviour is RetireBehaviour.CANONICAL_HOME, node_type
        else:
            assert entry.canonical_home is CanonicalHome.GRAPH, node_type
            assert entry.retire_behaviour is RetireBehaviour.GRAPH_SUPERSEDE, node_type


def _agent(raw):
    from kestrel_sovereign.privacy import PrivacyMode
    from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage

    agent = MagicMock()
    agent.agent_id = AGENT
    agent.did = AGENT
    agent.storage = PrivacyEnforcingStorage(raw, PrivacyMode.NORMAL)
    agent.features = {}
    agent.get_feature = lambda name: agent.features.get(name)
    return agent


def _memory(agent):
    from kestrel_sovereign.features.memory.feature import MemoryFeature

    feature = MemoryFeature.__new__(MemoryFeature)
    feature.agent = agent
    feature.agent_id = AGENT
    return feature


async def _add_action_items(raw) -> None:
    from kestrel_sovereign.storage.async_graph_store import GraphNode

    for node_id, text, created_at in (
        (OLD_ID, "call mom on sunday", "2026-07-01T09:00:00+00:00"),
        (NEW_ID, "call mom on saturday", "2026-07-02T09:00:00+00:00"),
    ):
        source = await raw.add_conversation("user", f"I need to {text}")
        await raw.graph.add_node(GraphNode(
            node_id=node_id,
            node_type=ACTION_ITEM_NODE_TYPE,
            label=text,
            properties={
                "agent_id": AGENT, "text": text, "status": "pending",
                "confidence": 0.8, "source_message_id": str(source),
                "created_at": created_at,
            },
        ))


async def _recalled_ids(memory, **kwargs) -> list:
    from kestrel_sdk.tools.result import ToolResultStatus

    result = await memory.recall_action_items(**kwargs)
    assert result.status is ToolResultStatus.OK, result
    return [item["id"] for item in result.data["action_items"]]


async def test_action_item_supersede_unchanged(tmp_path):
    """``mark_superseded`` on an ``action_item`` does the same with the v2 entry
    as with the v3 one: an edge from new to old, ``superseded_by`` in place."""
    from kestrel_sdk.tools.result import ToolResultStatus
    from kestrel_sovereign.storage import AsyncStorage

    outcomes = {}
    for migrated in (False, True):
        name = "after" if migrated else "before"
        async with AsyncStorage(str(tmp_path / f"{name}.db"), agent_id=AGENT) as raw:
            await rewind_to_v2(raw.db)
            if migrated:
                assert (await apply_seed_v3(raw.db)).action_item_entry_replaced
            assert await get_node_type(raw.db, ACTION_ITEM_NODE_TYPE) == (
                SEEDS[ACTION_ITEM_NODE_TYPE] if migrated else SEED_V2_ACTION_ITEM
            )
            await _add_action_items(raw)
            memory = _memory(_agent(raw))

            result = await memory.mark_superseded(old_id=OLD_ID, new_id=NEW_ID, reason="moved")
            assert result.status is ToolResultStatus.OK, result

            edges = [
                (e.source_id, e.target_id, e.label, dict(e.properties or {}))
                for e in await raw.graph.get_edges(NEW_ID, direction="out")
            ]
            for *_, properties in edges:
                assert properties.pop("superseded_at")
            old = dict((await raw.graph.get_node(OLD_ID)).properties)
            assert old.pop("superseded_at")
            new = (await raw.graph.get_node(NEW_ID)).properties
            outcomes[migrated] = {
                "status": result.status,
                "confirmation": result.confirmation,
                "data": result.data,
                "node_types": {
                    node_id: (await raw.graph.get_node(node_id)).node_type
                    for node_id in (OLD_ID, NEW_ID)
                },
                "edges": sorted(edges, key=repr),
                "old": old,
                "new": new,
                "current": await _recalled_ids(memory),
                "with_superseded": await _recalled_ids(memory, include_superseded=True),
            }

    assert outcomes[True] == outcomes[False]
    assert outcomes[True]["data"]["edge_written"] is True
    assert outcomes[True]["data"]["property_updated"] is True
    assert outcomes[True]["edges"] == [(NEW_ID, OLD_ID, "supersedes", {"reason": "moved"})]
    assert outcomes[True]["old"]["superseded_by"] == NEW_ID
    # Superseded in place: the node keeps its type and stays readable.
    assert outcomes[True]["node_types"] == {OLD_ID: ACTION_ITEM_NODE_TYPE, NEW_ID: ACTION_ITEM_NODE_TYPE}
    assert outcomes[True]["current"] == [NEW_ID]
    assert outcomes[True]["with_superseded"] == [NEW_ID, OLD_ID]


async def test_action_item_status_edit_is_not_a_retire(tmp_path):
    """Marking an item done or cancelled is a status edit (rv-4156-1 §3): it
    sets no ``superseded_by``, and recall still shows it under its status."""
    from kestrel_sdk.tools.result import ToolResultStatus
    from kestrel_sovereign.storage import AsyncStorage

    async with AsyncStorage(str(tmp_path / "status.db"), agent_id=AGENT) as raw:
        await _add_action_items(raw)
        memory = _memory(_agent(raw))
        for node_id, status in ((OLD_ID, "done"), (NEW_ID, "cancelled")):
            result = await memory.update_action_item(item_id=node_id, status=status)
            assert result.status is ToolResultStatus.OK, result

        for node_id in (OLD_ID, NEW_ID):
            properties = (await raw.graph.get_node(node_id)).properties
            assert "superseded_by" not in properties, node_id
        assert await _recalled_ids(memory) == [NEW_ID, OLD_ID]
        assert await _recalled_ids(memory, status="done") == [OLD_ID]
        assert await _recalled_ids(memory, status="cancelled") == [NEW_ID]


# ---------------------------------------------------------------------------
# The v3 seed migration (au-batch-11-28-1 B1, B3)
# ---------------------------------------------------------------------------


def test_v2_action_item_entry_is_the_seed_v1_and_v2_registered():
    """The precondition compares against the entry #4153 seeded and #4248 kept."""
    assert SEED_V2_ACTION_ITEM.to_dict() == {
        "node_type": "action_item",
        "owning_feature": "core",
        "canonical_home": "graph",
        "canonical_location": "graph_nodes",
        "writer": ["kestrel_sovereign.storage.schema_router"],
        "property_schema": None,
        "retire_behaviour": "owning_feature",
        "retention": "owning_feature",
        "decay": "owning_feature",
        "is_projection": False,
    }
    # The v3 seed differs from it in the retire behaviour only.
    assert SEEDS[ACTION_ITEM_NODE_TYPE].to_dict() == {
        **SEED_V2_ACTION_ITEM.to_dict(), "retire_behaviour": "graph_supersede",
    }


async def test_upgraded_v2_database_ends_with_graph_supersede(db_path):
    """B3: opening a v2-seeded database replaces the ``action_item`` entry, and
    no other registry row, graph row or edge changes."""
    await v2_seeded_database(db_path)
    registry_before = _registry_rows(db_path)
    graph_before = _graph_and_markers(db_path)

    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        stored = await get_node_type(database, ACTION_ITEM_NODE_TYPE)
    finally:
        await database.close()

    assert stored == SEEDS[ACTION_ITEM_NODE_TYPE]
    assert stored.retire_behaviour is RetireBehaviour.GRAPH_SUPERSEDE
    registry_after = _registry_rows(db_path)
    assert registry_after.keys() == registry_before.keys()
    changed = {
        node_type: {
            column
            for column, value in registry_after[node_type].items()
            if registry_before[node_type][column] != value
        }
        for node_type in registry_after
    }
    assert {node_type: columns for node_type, columns in changed.items() if columns} == {
        ACTION_ITEM_NODE_TYPE: {"retire_behaviour"},
    }
    graph_after = _graph_and_markers(db_path)
    for table in ("graph_nodes", "graph_edges", "graph_node_owners"):
        assert graph_after[table] == graph_before[table], table
    assert SEED_V3_MARKER in {row[0] for row in graph_after["schema_backfills"]}


async def test_a_database_seeded_before_the_split_crosses_both_migrations(db_path):
    """A v1-only database gets the v2 ``decision`` and the v3 ``action_item``."""
    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        await database.execute(
            f"DELETE FROM {registry.TABLE} WHERE node_type IN (?, ?)",
            (registry.DECISION_NODE_TYPE, registry.STRATEGY_DECISION_NODE_TYPE),
        )
        await register_node_type(database, registry.SEED_V1_DECISION)
        await database.execute(
            "DELETE FROM schema_backfills WHERE name = ?", (registry.SEED_V2_MARKER,)
        )
        await rewind_to_v2(database)
    finally:
        await database.close()

    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        entries = {entry.node_type: entry for entry in await list_node_types(database)}
    finally:
        await database.close()
    assert entries == SEEDS


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.records: list = []

    def emit(self, record):
        self.records.append(record)


async def test_open_reports_the_replacement(db_path):
    await v2_seeded_database(db_path)
    # On the module's own logger: opening a database can reconfigure the root
    # logging handlers, which drops caplog's.
    database_logger = logging.getLogger("kestrel_sovereign.storage.async_database")
    handler = _Records()
    level = database_logger.level
    database_logger.addHandler(handler)
    database_logger.setLevel(logging.INFO)
    try:
        database = await AsyncDatabase.sqlite(str(db_path))
        await database.close()
    finally:
        database_logger.removeHandler(handler)
        database_logger.setLevel(level)

    lines = [r for r in handler.records if r.getMessage().startswith(SEED_V3_MARKER)]
    assert len(lines) == 1
    assert lines[0].levelno == logging.INFO
    assert "graph_supersede, not owning_feature" in lines[0].getMessage()


async def test_a_second_run_changes_nothing(db_path):
    await v2_seeded_database(db_path)
    database = await AsyncDatabase.sqlite(str(db_path))
    await database.close()
    migrated = (_registry_rows(db_path), _graph_and_markers(db_path))

    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        # Run again by hand, past the marker: still nothing to do.
        report = await apply_seed_v3(database)
    finally:
        await database.close()

    assert report.action_item_entry_replaced is False
    assert "already the v3 entry" in report.describe()
    assert (_registry_rows(db_path), _graph_and_markers(db_path)) == migrated


async def test_a_fresh_database_is_seeded_with_graph_supersede(db_path):
    database = await AsyncDatabase.sqlite(str(db_path))
    try:
        stored = await get_node_type(database, ACTION_ITEM_NODE_TYPE)
        marker = await database.fetchone(
            "SELECT 1 FROM schema_backfills WHERE name = ?", (SEED_V3_MARKER,)
        )
    finally:
        await database.close()
    assert stored == SEEDS[ACTION_ITEM_NODE_TYPE]
    assert marker is not None


async def test_a_changed_action_item_entry_stops_the_migration(db_path):
    """Neither v2 nor v3: nothing is replaced, and the open fails by name."""
    await v2_seeded_database(db_path, (
        f"UPDATE {registry.TABLE} SET owning_feature = ? WHERE node_type = ?",
        ("ReassignedFeature", ACTION_ITEM_NODE_TYPE),
    ))
    before = (_registry_rows(db_path), _graph_and_markers(db_path))

    # By name, not wrapped in the migration transaction's TransactionError.
    with pytest.raises(SeedV3Refused, match="neither the v2 seed nor the v3 one"):
        await AsyncDatabase.sqlite(str(db_path))

    assert (_registry_rows(db_path), _graph_and_markers(db_path)) == before


async def test_an_absent_action_item_entry_stops_the_migration(db_path):
    await v2_seeded_database(db_path, (
        f"DELETE FROM {registry.TABLE} WHERE node_type = ?", (ACTION_ITEM_NODE_TYPE,),
    ))
    before = (_registry_rows(db_path), _graph_and_markers(db_path))

    with pytest.raises(SeedV3Refused, match="Stored: None"):
        await AsyncDatabase.sqlite(str(db_path))

    assert (_registry_rows(db_path), _graph_and_markers(db_path)) == before


async def test_an_unreadable_action_item_entry_is_refused_with_its_cause(db_path):
    await v2_seeded_database(db_path, (
        f"UPDATE {registry.TABLE} SET writer = ? WHERE node_type = ?",
        ('{"not": "an array"}', ACTION_ITEM_NODE_TYPE),
    ))

    with pytest.raises(SeedV3Refused, match="not a valid registry entry") as raised:
        await AsyncDatabase.sqlite(str(db_path))

    assert isinstance(raised.value.__cause__, ValueError)
    seen, error = set(), raised.value
    while error is not None:
        assert id(error) not in seen, "the cause chain is a cycle"
        seen.add(id(error))
        error = error.__cause__


async def _no_schema(db):
    """Schema initializer for the admin connection: run no DDL."""


# Parametrized with "postgres" so the #3381 guard fails this case, rather than
# letting it skip, in a job that provides PostgreSQL.
@pytest.fixture(params=["postgres"])
def postgres_url(request):
    import os

    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is not set")
    return url


async def test_migration_on_postgres(postgres_url):
    """The same replacement on PostgreSQL, in a schema of its own."""
    from tests.utils.postgres_schema import (
        disposable_postgres_schema,
        pgvector_schema,
        quoted_search_path,
        with_search_path,
    )

    admin = await AsyncDatabase.postgres(postgres_url, schema_initializer=_no_schema)
    try:
        await pgvector_schema(admin)
        async with disposable_postgres_schema(admin, "node_type_seed_v3") as schema:
            url = with_search_path(postgres_url, quoted_search_path(schema))
            database = await AsyncDatabase.postgres(url)
            try:
                await rewind_to_v2(database)
                others_before = {
                    entry.node_type: entry for entry in await list_node_types(database)
                    if entry.node_type != ACTION_ITEM_NODE_TYPE
                }
            finally:
                await database.close()

            database = await AsyncDatabase.postgres(url)
            try:
                stored = await get_node_type(database, ACTION_ITEM_NODE_TYPE)
                others_after = {
                    entry.node_type: entry for entry in await list_node_types(database)
                    if entry.node_type != ACTION_ITEM_NODE_TYPE
                }
                again = await apply_seed_v3(database)
            finally:
                await database.close()
    finally:
        await admin.close()

    assert stored == SEEDS[ACTION_ITEM_NODE_TYPE]
    assert others_after == others_before
    assert again.action_item_entry_replaced is False
