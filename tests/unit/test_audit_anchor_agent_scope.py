"""Audit-anchor reads are bound to the calling agent (#3230).

`audit_anchors` lives in the main agent storage: one table per agent on
SQLite, one per host on shared PostgreSQL. The audit *entries* an anchor
hashes stay per-agent either way (the PermissionStore's SQLite file), so
an unscoped anchor read mixes another agent's anchors with this agent's
log. Three things went wrong, each with its own read:

- last-anchor: a foreign newer anchor made this agent skip its own
  unanchored entries ("nothing to anchor");
- count: status reported the fleet's anchors;
- enumeration: verify checked a foreign hash against the local log and
  reported an integrity failure that never happened.

These run two agents over one table, through the real anchor/status/
verify tools, on both backends.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import aiosqlite
import pytest
from kestrel_sdk.tools.result import ToolResultStatus

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.features.audit_anchor.feature import AuditAnchorFeature
from kestrel_sovereign.features.security.permissions import PermissionStore
from kestrel_sovereign.features.wellness.feature import WellnessFeature
from kestrel_sovereign.storage.async_database import AsyncDatabase


class _Storage:
    def __init__(self, db):
        self.db = db
        self.stored = []

    async def store_file(self, data, filename):
        self.stored.append(filename)
        return f"ref-{len(self.stored)}"

    async def add_node(self, node):
        return None


class _Agent:
    """The attributes the feature reads, and nothing else.

    Not a MagicMock — see test_consent_agent_scope.py. `agent_name` is
    deliberately different from `did`.
    """

    def __init__(self, did, db, audit_db_path):
        self.did = did
        self.agent_name = f"display-name-for-{(did or 'nobody')[-8:]}"
        self.storage = _Storage(db)
        self.storage_path = audit_db_path
        self.features = {
            "SecurityFeature": SimpleNamespace(permission_store=PermissionStore(audit_db_path))
        }


async def _add_audit_entries(db_path, created_ats):
    """Append rows to this agent's own security_audit_log file.

    The PermissionStore creates the schema; this file is per agent,
    which is exactly why a foreign anchor can never verify against it.
    """
    await PermissionStore(str(db_path)).initialize()
    async with aiosqlite.connect(db_path) as conn:
        for created_at in created_ats:
            await conn.execute(
                """INSERT INTO security_audit_log
                   (feature_name, tool_name, action, decision, created_at)
                   VALUES ('WalletAgent', 'get_balance', 'tool_execution', 'allowed', ?)""",
                (created_at,),
            )
        await conn.commit()


@pytest.fixture
def identities():
    """Two DIDs nobody else has used (a shared PostgreSQL accumulates rows)."""
    unique = uuid4().hex[:12]
    return (
        f"did:pkh:eip155:1:0xMINE{unique}",
        f"did:pkh:eip155:1:0xTHEIRS{unique}",
    )


@pytest.fixture
def db(db_backend):
    """The handle a feature actually receives: the AsyncDatabase wrapper
    over the backend, which is what `resolve_feature_database` returns in
    production. The raw backend has no `fetchall`."""
    return AsyncDatabase(db_backend)


@pytest.fixture
async def features(db, identities, tmp_path):
    mine, theirs = identities
    mine_audit = str(tmp_path / "mine_permissions.db")
    theirs_audit = str(tmp_path / "theirs_permissions.db")
    mine_feature = AuditAnchorFeature(_Agent(mine, db, mine_audit))
    theirs_feature = AuditAnchorFeature(_Agent(theirs, db, theirs_audit))
    await mine_feature.initialize()
    await theirs_feature.initialize()
    return mine_feature, theirs_feature, mine_audit, theirs_audit


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_a_foreign_newer_anchor_does_not_suppress_local_anchoring(
    db, features, identities
):
    mine, _ = identities
    mine_feature, theirs_feature, mine_audit, theirs_audit = features

    await _add_audit_entries(mine_audit, ["2026-01-15T10:00:00", "2026-01-15T10:01:00"])
    first = await mine_feature.anchor_audit()
    assert first.data["status"] == "anchored", first
    assert first.data["entries_count"] == 2

    # The other agent anchors LATER entries: its anchor is the newest row
    # in the shared table, with a last_entry_at past everything of mine.
    await _add_audit_entries(theirs_audit, ["2026-01-15T12:00:00", "2026-01-15T12:01:00"])
    foreign = await theirs_feature.anchor_audit()
    assert foreign.data["status"] == "anchored", foreign

    # A new local entry, older than the foreign anchor's range but newer
    # than my own last anchor. Unscoped, the last-anchor lookup returns
    # the foreign 12:01 and this entry is "already anchored".
    await _add_audit_entries(mine_audit, ["2026-01-15T11:00:00"])
    second = await mine_feature.anchor_audit()
    assert second.data["status"] == "anchored", second
    assert second.data["entries_count"] == 1

    # Rows are stamped with the DID, not the display name.
    stamped = await db.fetchall(
        "SELECT agent_id FROM audit_anchors WHERE id IN (?, ?)",
        (first.data["anchor_id"], second.data["anchor_id"]),
    )
    assert sorted(row[0] for row in stamped) == [mine, mine]


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_status_counts_only_the_calling_agents_anchors(features):
    mine_feature, theirs_feature, mine_audit, theirs_audit = features

    await _add_audit_entries(mine_audit, ["2026-01-15T10:00:00"])
    await mine_feature.anchor_audit()
    await _add_audit_entries(mine_audit, ["2026-01-15T10:30:00"])
    await mine_feature.anchor_audit()
    await _add_audit_entries(theirs_audit, ["2026-01-15T12:00:00"])
    await theirs_feature.anchor_audit()

    mine_status = await mine_feature.anchor_status()
    theirs_status = await theirs_feature.anchor_status()

    assert mine_status.status == ToolResultStatus.OK, mine_status
    assert mine_status.data["total_anchors"] == 2, mine_status.data
    assert mine_status.data["entries_since_last"] == 0
    assert mine_status.data["last_anchor_at"].startswith("2026-01-15T10:30:00")
    assert theirs_status.data["total_anchors"] == 1, theirs_status.data
    assert theirs_status.data["last_anchor_at"].startswith("2026-01-15T12:00:00")


@pytest.mark.asyncio
@pytest.mark.dual_backend
async def test_verify_checks_only_the_calling_agents_anchors(features):
    """A foreign anchor's range selects nothing from the local log.

    Unscoped, verify enumerates the other agent's anchor, finds no local
    entries in its range, records a warning and reports integrity_failure
    for an audit trail that is intact.
    """
    mine_feature, theirs_feature, mine_audit, theirs_audit = features

    await _add_audit_entries(mine_audit, ["2026-01-15T10:00:00", "2026-01-15T10:01:00"])
    await mine_feature.anchor_audit()
    await _add_audit_entries(theirs_audit, ["2026-01-15T12:00:00"])
    await theirs_feature.anchor_audit()

    mine_verify = await mine_feature.verify_audit()
    theirs_verify = await theirs_feature.verify_audit()

    assert mine_verify.status == ToolResultStatus.OK, mine_verify
    assert mine_verify.data["status"] == "verified"
    assert mine_verify.data["total_anchors"] == 1
    assert mine_verify.data["passed"] == 1
    assert mine_verify.data["failed"] == 0
    assert mine_verify.data["warnings"] == 0
    assert theirs_verify.data["status"] == "verified", theirs_verify
    assert theirs_verify.data["total_anchors"] == 1

    # Tampering is still detected for the agent it belongs to: rewrite one
    # of my entries and my verify fails, theirs is untouched.
    async with aiosqlite.connect(mine_audit) as conn:
        await conn.execute(
            "UPDATE security_audit_log SET decision = 'denied' WHERE created_at = '2026-01-15T10:00:00'"
        )
        await conn.commit()
    tampered = await mine_feature.verify_audit()
    assert tampered.status == ToolResultStatus.ERROR, tampered
    assert tampered.data["status"] == "integrity_failure"
    assert (await theirs_feature.verify_audit()).data["status"] == "verified"


@pytest.mark.asyncio
async def test_anchor_inputs_omit_only_completely_absent_grants(sqlite_backend, tmp_path):
    """Both anchor reads retain partial grants, including their explicit NULLs."""
    path = str(tmp_path / "permissions.db")
    grants = (
        (None, None, None),
        ("WalletAgent.get_balance", None, None),
        (None, "allow", None),
        (None, None, "operator_edit"),
        ("WalletAgent.get_balance", "auto", "approval_prompt"),
    )
    stamps = [f"2026-01-15T10:00:0{i}" for i in range(len(grants))]
    await _add_audit_entries(path, stamps)
    async with aiosqlite.connect(path) as conn:
        await conn.executemany(
            """UPDATE security_audit_log SET grant_key=?, grant_level=?, grant_source=?
               WHERE created_at=?""",
            [(*grant, stamp) for grant, stamp in zip(grants, stamps, strict=True)],
        )
        await conn.commit()

    agent = _Agent("did:test:grant-owner", AsyncDatabase(sqlite_backend), path)
    feature = AuditAnchorFeature(agent)
    await feature.initialize()
    rows = await agent.features["SecurityFeature"].permission_store.audit_rows_for_anchor()
    assert rows == await feature._get_audit_entries_since(None)
    assert rows == await feature._get_audit_entries_range(stamps[0], stamps[-1])
    assert set(rows[0]) == {
        "id", "feature_name", "tool_name", "action", "decision", "user_choice",
        "args_summary", "created_at",
    }
    for row, grant in zip(rows[1:], grants[1:], strict=True):
        assert (row["grant_key"], row["grant_level"], row["grant_source"]) == grant


@pytest.mark.asyncio
@pytest.mark.parametrize("did", [None, ""])
async def test_missing_identity_refuses_rather_than_reads_unscoped(
    sqlite_backend, tmp_path, did
):
    """No DID refuses loudly; it is not swallowed into "no anchors yet".

    Each helper catches every exception from the query and answers
    None/0/[] — the shape of a fresh install. If the identity refusal
    landed inside that `except`, an agent with no DID would read "never
    anchored", re-anchor its whole log, and stamp the row with nothing.
    """
    audit = str(tmp_path / "permissions.db")
    await _add_audit_entries(audit, ["2026-01-15T10:00:00"])
    db = AsyncDatabase(sqlite_backend)
    feature = AuditAnchorFeature(_Agent(did, db, audit))
    await feature.initialize()

    with pytest.raises(RuntimeError, match="identity"):
        await feature._get_last_anchor_timestamp()
    with pytest.raises(RuntimeError, match="identity"):
        await feature._count_anchors()
    with pytest.raises(RuntimeError, match="identity"):
        await feature._get_all_anchors()
    with pytest.raises(RuntimeError, match="identity"):
        await feature.anchor_audit()
    with pytest.raises(RuntimeError, match="identity"):
        await feature.anchor_status()
    with pytest.raises(RuntimeError, match="identity"):
        await feature.verify_audit()
    assert await db.fetchval("SELECT COUNT(*) FROM audit_anchors") == 0
    assert feature.agent.storage.stored == []


@pytest.mark.asyncio
@pytest.mark.parametrize("attached", ["missing", "legacy", "standalone"])
async def test_hosted_consumers_refuse_missing_or_standalone_store(
    sqlite_backend, tmp_path, attached
):
    """An explicitly hosted runtime never reads a local log or global table."""
    audit = tmp_path / "must-not-be-created.db"
    db = AsyncDatabase(sqlite_backend)
    agent = _Agent("did:test:hosted", db, str(audit))
    agent.isolated_runtime_hosted = True
    if attached == "missing":
        agent.features.clear()
    elif attached == "legacy":
        agent.features["SecurityFeature"].permission_store = SimpleNamespace(db_path=audit)
    anchor = AuditAnchorFeature(agent)
    wellness = WellnessFeature(agent)
    await anchor.initialize()
    await wellness.initialize()

    for operation in (
        anchor.anchor_audit,
        anchor.anchor_status,
        anchor.verify_audit,
        wellness.wellness_check,
        wellness.wellness_history,
        wellness.wellness_export,
    ):
        with pytest.raises(ExecutionAuthorityError):
            await operation()
    assert await db.fetchval("SELECT COUNT(*) FROM audit_anchors") == 0
    assert await db.fetchval("SELECT COUNT(*) FROM wellness_checkpoints") == 0
    assert not audit.exists()
    assert not agent.storage.stored


@pytest.mark.asyncio
async def test_missing_hosted_store_is_control_during_auto_anchor(sqlite_backend, tmp_path):
    db = AsyncDatabase(sqlite_backend)
    agent = _Agent("did:test:hosted", db, str(tmp_path / "missing.db"))
    agent.isolated_runtime_hosted = True
    agent.features.clear()
    feature = AuditAnchorFeature(agent)
    await feature.initialize()
    with pytest.raises(ExecutionAuthorityError, match="hosted audit store"):
        await feature.on_audit_complete({})


@pytest.mark.asyncio
async def test_archive_reads_do_not_create_sqlite_logs(sqlite_backend, tmp_path):
    missing = tmp_path / "missing db?#.sqlite"
    db = AsyncDatabase(sqlite_backend)
    agent = _Agent("did:test:owner", db, str(missing))
    feature = AuditAnchorFeature(agent)
    await feature.initialize()
    with pytest.raises(aiosqlite.OperationalError):
        await feature.anchor_status()
    assert not missing.exists()
    agent.features.clear()
    agent.storage.destructive_audit = SimpleNamespace(db_path=missing)
    assert (await feature.anchor_status()).data["entries_since_last"] == 0
    assert not missing.exists()
    agent.isolated_runtime_hosted = True
    assert feature._destructive_audit_uri() is None


@pytest.mark.asyncio
async def test_retained_wellness_does_not_read_a_reassigned_owner(sqlite_backend, tmp_path):
    db = AsyncDatabase(sqlite_backend)
    agent = _Agent("did:test:original", db, str(tmp_path / "security.db"))
    feature = WellnessFeature(agent)
    await feature.initialize()
    agent.did = "did:test:different"
    for operation in (feature.wellness_check, feature.wellness_history, feature.wellness_export):
        with pytest.raises(ExecutionAuthorityError, match="owner changed"):
            await operation()
    assert await db.fetchval("SELECT COUNT(*) FROM wellness_checkpoints") == 0
