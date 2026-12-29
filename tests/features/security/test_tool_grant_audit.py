"""The audit row a tool grant writes is read back whole and is held by the audit anchor (#4737).

rv-4737-1 put three nullable columns on ``security_audit_log``: ``grant_key``,
``grant_level`` and ``grant_source``. rv-4737-2 (objection 5 and the anchor
rule) requires every reader to return them, and the anchor to hash them
without changing how an old row hashes: a row's hashed dict carries the
three keys only when at least one is set, so anchors made before the
migration still verify (conditions 19 and 20).
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest
from fastapi.testclient import TestClient

from kestrel_sovereign.features.audit_anchor.feature import AuditAnchorFeature
from kestrel_sovereign.features.audit_anchor.hasher import AuditHasher
from kestrel_sovereign.features.security.permissions import PermissionStore, ToolGrant

INNER = ("talon", "setup_workspace")
GRANT = ToolGrant(key="TalonCoordinatorFeature.talon_setup_workspace", level="auto", source="operator_edit")
ARGS = '{"repo": "owner/repo"}'
PRE_MIGRATION_COLUMNS = (
    "id, feature_name, tool_name, action, decision, user_choice, args_summary, created_at"
)


async def _grant_and_ordinary_rows(store):
    await store.log_decision(*INNER, "tool_execution", "no_approver", "no_approver", ARGS)
    await store.log_decision(*INNER, "tool_execution", "tool_grant_allowed", args_summary=ARGS, grant=GRANT)


@pytest.fixture
async def store(tmp_path):
    permissions = PermissionStore(str(tmp_path / "permissions.db"))
    await permissions.initialize()
    return permissions


def _grant_fields(row):
    return row["grant_key"], row["grant_level"], row["grant_source"]


async def test_the_recent_log_returns_the_grant_fields_and_null_for_other_rows(store):
    await _grant_and_ordinary_rows(store)
    newest, oldest = await store.get_audit_log()
    assert _grant_fields(newest) == ("TalonCoordinatorFeature.talon_setup_workspace", "auto", "operator_edit")
    assert _grant_fields(oldest) == (None, None, None)


async def test_the_audit_search_returns_the_grant_fields_and_null_for_other_rows(store):
    await _grant_and_ordinary_rows(store)
    (newest, oldest), has_more = await store.search_audit_log("owner/repo")
    assert has_more is False
    assert _grant_fields(newest) == ("TalonCoordinatorFeature.talon_setup_workspace", "auto", "operator_edit")
    assert _grant_fields(oldest) == (None, None, None)


@pytest.mark.parametrize("partial", [
    {"key": None}, {"level": None}, {"source": None}, {"key": ""},
])
def test_a_grant_is_recorded_whole_or_not_at_all(partial):
    """rv-4737-2 anchor rule: the write path sets all three fields or none."""
    fields = {"key": GRANT.key, "level": GRANT.level, "source": GRANT.source, **partial}
    with pytest.raises(ValueError, match="grant"):
        ToolGrant(**fields)


def test_the_audit_route_returns_the_grant_fields_and_null_for_other_rows(store):
    """rv-4737-2 c20."""
    from server import app

    asyncio.run(_grant_and_ordinary_rows(store))
    original = {
        "lifespan": app.router.lifespan_context,
        "agent": getattr(app.state, "agent", None),
        "manager": getattr(app.state, "agent_manager", None),
    }

    @asynccontextmanager
    async def noop_lifespan(_app):
        yield

    app.router.lifespan_context = noop_lifespan
    app.state.agent = SimpleNamespace(features={"SecurityFeature": SimpleNamespace(permission_store=store)})
    app.state.agent_manager = None
    try:
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}), TestClient(app) as client:
            response = client.get("/api/security/audit?limit=10", headers={"X-API-Key": "test-key"})
    finally:
        app.router.lifespan_context = original["lifespan"]
        app.state.agent = original["agent"]
        app.state.agent_manager = original["manager"]

    assert response.status_code == 200, response.text
    newest, oldest = response.json()["logs"]
    assert _grant_fields(newest) == ("TalonCoordinatorFeature.talon_setup_workspace", "auto", "operator_edit")
    assert _grant_fields(oldest) == (None, None, None)


# --- The anchor (rv-4737-2 c19) --------------------------------------------------------------------------


class SecurityFeature:
    """What the anchor reads the audit table through: a feature of this name holding the store."""

    def __init__(self, permission_store):
        self.permission_store = permission_store


def _agent(store):
    agent = MagicMock()
    agent.did = "did:test:anchor-agent"
    agent.storage_path = store.db_path
    storage = MagicMock()
    storage.store_file = AsyncMock(return_value="ref")
    storage.add_node = AsyncMock()
    storage.db = MagicMock()
    storage.db.execute = AsyncMock(return_value=0)
    storage.db.fetchone = AsyncMock(return_value=None)
    storage.db.fetchall = AsyncMock(return_value=[])
    storage.db.fetchval = AsyncMock(return_value=0)
    storage.db.table_exists = AsyncMock(return_value=True)
    agent.storage = storage
    agent.features = {"SecurityFeature": SecurityFeature(store)}
    return agent


async def _created_at_bounds(db_path):
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute("SELECT min(created_at), max(created_at), count(*) FROM security_audit_log")
        return await cursor.fetchone()


async def _anchor_hash(db_path):
    """The hash an anchor made now stores: the anchor's own read of the rows."""
    feature = AuditAnchorFeature(_agent(PermissionStore(db_path)))
    first, last, _count = await _created_at_bounds(db_path)
    return AuditHasher.hash_entries(await feature._get_audit_entries_range(first, last))


async def _verify(store, anchor_hash):
    first, last, count = await _created_at_bounds(store.db_path)
    agent = _agent(store)
    agent.storage.db.fetchall = AsyncMock(return_value=[
        ("anchor-1", "did:test:anchor-agent", anchor_hash, "ref", count, first, last,
         datetime.now(UTC).isoformat()),
    ])
    feature = AuditAnchorFeature(agent)
    await feature.initialize()
    return (await feature.verify_audit()).data["status"]


async def test_an_anchor_made_before_the_migration_still_verifies(tmp_path):
    path = str(tmp_path / "permissions.db")
    async with aiosqlite.connect(path) as db:
        await db.execute("""
            CREATE TABLE security_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feature_name TEXT,
                tool_name TEXT,
                action TEXT,
                decision TEXT,
                user_choice TEXT,
                args_summary TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        for decision, created_at in (("auto_denied", "2026-12-01T10:00:00+00:00"),
                                     ("user_approved", "2026-12-01T10:01:00+00:00")):
            await db.execute(
                "INSERT INTO security_audit_log (feature_name, tool_name, action, decision, args_summary, created_at)"
                " VALUES (?, ?, 'tool_execution', ?, ?, ?)",
                (*INNER, decision, ARGS, created_at),
            )
        await db.commit()
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(f"SELECT {PRE_MIGRATION_COLUMNS} FROM security_audit_log ORDER BY id")
        old_anchor_hash = AuditHasher.hash_entries([dict(row) for row in await cursor.fetchall()])

    store = PermissionStore(path)
    await store.initialize()
    assert await _verify(store, old_anchor_hash) == "verified"
    assert await _anchor_hash(path) == old_anchor_hash


async def test_an_anchor_over_a_grant_row_verifies(store):
    await _grant_and_ordinary_rows(store)
    assert await _verify(store, await _anchor_hash(store.db_path)) == "verified"


async def test_anchoring_and_verifying_hash_the_same_grant_fields(store):
    """New anchors read rows since the last anchor; verification reads a range. Both see the grant."""
    await _grant_and_ordinary_rows(store)
    feature = AuditAnchorFeature(_agent(store))
    anchored = await feature._get_audit_entries_since(None)
    assert [entry.get("grant_source") for entry in anchored] == [None, "operator_edit"]
    assert AuditHasher.hash_entries(anchored) == await _anchor_hash(store.db_path)


@pytest.mark.parametrize(("column", "value"), [
    ("grant_key", "TalonCoordinatorFeature.talon_verify"),
    ("grant_key", None),
    ("grant_level", "allow"),
    ("grant_level", None),
    ("grant_source", "approval_prompt"),
    ("grant_source", None),
])
async def test_an_anchor_over_a_grant_row_fails_after_a_grant_field_is_edited(store, column, value):
    await _grant_and_ordinary_rows(store)
    anchor_hash = await _anchor_hash(store.db_path)
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            f"UPDATE security_audit_log SET {column} = ? WHERE decision = 'tool_grant_allowed'", (value,),
        )
        await db.commit()
    assert await _verify(store, anchor_hash) == "integrity_failure"


@pytest.mark.parametrize("column", ["grant_key", "grant_level", "grant_source"])
async def test_an_anchor_fails_after_a_grant_field_is_added_to_an_old_row(store, column):
    await _grant_and_ordinary_rows(store)
    anchor_hash = await _anchor_hash(store.db_path)
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            f"UPDATE security_audit_log SET {column} = 'forged' WHERE decision = 'no_approver'",
        )
        await db.commit()
    assert await _verify(store, anchor_hash) == "integrity_failure"
