"""An operator's grant on a tool resolves the inner gate that tool declares, and nothing wider (#4737).

A feature may gate part of a tool's work a second time, inside the tool, through
``ApprovalQueue.request_approval``. Talon's ``talon_setup_workspace`` does: the
tool's own permission is ``TalonCoordinatorFeature.talon_setup_workspace``, and
its inner gate asks under ``talon.setup_workspace``. With global auto mode off,
the outer gate (``SecurityHook``) honours an explicit ``auto``, but the inner
gate did not, so an unattended turn waited for a human the Sovereign had already
said was not needed.

The fix is Meridian's rv-4737-1 as amended by rv-4737-2 (#4737, comments
8170043547 and 8170530547). A gate declares
``on_behalf_of=(<owner feature instance>, <tool name>)``. The queue derives the
tool's key itself, and only an ``auto`` or ``allow`` the Sovereign stored
through an operator edit counts. Each test names the condition it holds.

These tests run against a permission store in a temporary file. No agent, no
live approval and no host.
"""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiosqlite
import pytest
from kestrel_sdk.hooks.base import HookInput, PermissionDecision
from kestrel_sdk.tools import NativeActionContext
from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
)
from kestrel_sovereign.hooks.decision_gate import ApprovalAuditEvidence

OWNER_KEY = "TalonCoordinatorFeature"
TOOL = "talon_setup_workspace"
TOOL_KEY = (OWNER_KEY, TOOL)
INNER = ("talon", "setup_workspace")
ARGS = {"repo": "owner/repo", "workspace_path": "/workspaces/owner-repo", "fetch": True,
        "operation": "refresh existing clone"}
GRANT_LEVELS = [PermissionLevel.AUTO, PermissionLevel.ALLOW]
GLOBAL_MODES = pytest.mark.parametrize("global_auto", [False, True], ids=["global-auto-off", "global-auto-on"])
FENCES = pytest.mark.parametrize(("fence", "expected"), [
    (PermissionLevel.DENY, (False, "denied")),
    (PermissionLevel.ALWAYS_ASK, (False, "no_approver")),
], ids=["deny", "always-ask"])
BOTH_KEYS = pytest.mark.parametrize("key", [TOOL_KEY, INNER], ids=["tool-key", "inner-key"])


class TalonCoordinatorFeature(Feature):
    """Stands in for ``kestrel_feature_talon.feature.TalonCoordinatorFeature``.

    Core does not depend on the Talon package. The stand-in carries the module
    and qualified name that core's closed set of declared gates names.
    """

    tool_description = "Talon coordinator stand-in"

    async def initialize(self):
        return None

    @tool(TOOL, "Clone or refresh a repository's workspace", category=ToolCategory.UTILITY)
    async def talon_setup_workspace(self, repo: str) -> ToolResult:
        raise AssertionError("the gate under test never runs the tool")

    @tool("talon_status", "Report the coordinator's status", category=ToolCategory.UTILITY)
    async def talon_status(self) -> ToolResult:
        raise AssertionError("the gate under test never runs the tool")


TalonCoordinatorFeature.__module__ = "kestrel_feature_talon.feature"


class TalonCoordinatorSubclass(TalonCoordinatorFeature):
    """A subclass of the owner: not the class the closed set names."""


class OtherFeature(Feature):
    """Another feature that serves a tool of the same name."""

    tool_description = "another feature"

    async def initialize(self):
        return None

    @tool(TOOL, "Same name, different owner", category=ToolCategory.UTILITY)
    async def talon_setup_workspace(self, repo: str) -> ToolResult:
        raise AssertionError("the gate under test never runs the tool")


def _unrelated_class_named_like_the_owner():
    """A class from another module that shares the owner's bare name."""
    unrelated = type(OWNER_KEY, (OtherFeature,), {})
    unrelated.__module__ = "some_other_package.feature"
    return unrelated


class RecordingAutoApprovePolicy:
    """A scoped allowlist that records each time it is consulted."""

    def __init__(self):
        self.asked = []

    async def evaluate(self, **kwargs):
        self.asked.append(kwargs)


class World:
    """One agent: its live features, its permission store and its approval queue."""

    def __init__(self, store: PermissionStore, *, auto_approve_policy=None):
        self.store = store
        self.agent = SimpleNamespace(features={})
        self.owner = self.register(TalonCoordinatorFeature)
        self.queue = ApprovalQueue(
            permission_store=store, agent=self.agent, auto_approve_policy=auto_approve_policy,
        )

    def register(self, feature_class, key=None):
        feature = feature_class(self.agent)
        self.agent.features[key or feature.name] = feature
        return feature

    async def grant(self, level=PermissionLevel.AUTO, feature_name=OWNER_KEY, tool_name=TOOL):
        """The Sovereign's own edit, as the console and ``!security-set`` make it."""
        await self.store.set_permission(feature_name, tool_name, level, operator_edit=True)

    async def inner_gate(self, *, owner=None, tool_name=TOOL, key=INNER, **kwargs):
        """The inner gate as an unattended turn reaches it: nobody can answer the queue."""
        return await self.queue.request_approval(
            *key, ARGS, allow_blocking=False,
            on_behalf_of=(self.owner if owner is None else owner, tool_name), **kwargs,
        )

    async def undeclared_gate(self):
        return await self.queue.request_approval(*INNER, ARGS, allow_blocking=False)

    async def rows(self):
        """Every audit row, oldest first."""
        return list(reversed(await self.store.get_audit_log(limit=1000)))


@pytest.fixture
async def store(tmp_path):
    permissions = PermissionStore(str(tmp_path / "permissions.db"))
    await permissions.initialize()
    assert permissions.get_global_auto_mode() is False
    return permissions


@pytest.fixture
async def world(store):
    return World(store)


def _spellings(store, feature_name):
    return sorted(store.feature_name_variants(feature_name))


def _alias(store, feature_name):
    return next(name for name in _spellings(store, feature_name) if name != feature_name)


# --- The defect: the tool's grant reaches the inner gate it declares (rv-4737-1 c1, c7) -----------------


async def test_an_explicit_auto_on_the_tool_is_honoured_at_its_outer_gate_with_global_auto_off(world):
    """The half that already worked: the hook honours the grant."""
    await world.grant()
    output = await SecurityHook(world.store, world.queue).execute(HookInput(
        session_id="unattended", hook_event_name="PreToolUse", feature_name=OWNER_KEY, tool_name=TOOL,
        tool_input=ARGS,
    ))
    assert output.permission_decision == PermissionDecision.ALLOW, output.to_dict()


@GLOBAL_MODES
@pytest.mark.parametrize("level", GRANT_LEVELS, ids=lambda level: level.value)
async def test_an_operator_grant_on_the_tool_resolves_its_declared_inner_gate_without_asking(
    world, level, global_auto,
):
    await world.grant(level)
    world.store.set_global_auto_mode(global_auto)
    assert await world.inner_gate() == (True, "tool_grant")
    assert world.queue.pending_count == 0


@pytest.mark.parametrize("spelling", ["canonical", "alias"])
@pytest.mark.parametrize("level", GRANT_LEVELS, ids=lambda level: level.value)
async def test_the_grant_writes_one_audit_row_under_the_inner_key_naming_the_row_that_granted(
    world, level, spelling,
):
    granted_under = OWNER_KEY if spelling == "canonical" else _alias(world.store, OWNER_KEY)
    await world.grant(level, feature_name=granted_under)
    evidence = ApprovalAuditEvidence()

    assert await world.inner_gate(audit_evidence=evidence) == (True, "tool_grant")

    [row] = await world.rows()
    assert (row["feature"], row["tool"], row["decision"]) == (*INNER, "tool_grant_allowed")
    assert (row["grant_key"], row["grant_level"], row["grant_source"]) == (
        f"{granted_under}.{TOOL}", level.value, "operator_edit",
    )
    assert evidence.row_id == row["id"]


async def test_when_both_spellings_of_the_tool_key_grant_the_audit_names_the_owners_features_key(world):
    """The alias spelling sorts after the features key in storage, so the alias is granted first here."""
    alias = _alias(world.store, OWNER_KEY)
    await world.grant(feature_name=alias)
    await world.grant()
    granting = [
        setting.feature_name for setting in await world.store.permission_settings(OWNER_KEY, TOOL)
        if setting.origin is not None
    ]
    assert sorted(granting) == sorted([OWNER_KEY, alias])

    assert await world.inner_gate() == (True, "tool_grant")

    [row] = await world.rows()
    assert row["grant_key"] == f"{OWNER_KEY}.{TOOL}"


async def test_a_failed_audit_write_does_not_allow_the_call(world, monkeypatch):
    """rv-4737-1 c7: the row is committed before the gate returns, or the call is not allowed."""
    await world.grant()
    write = world.store.log_decision

    async def log_decision(*args, **kwargs):
        if kwargs.get("decision") == "tool_grant_allowed":
            raise sqlite3.OperationalError("disk I/O error")
        return await write(*args, **kwargs)

    monkeypatch.setattr(world.store, "log_decision", log_decision)
    assert await world.inner_gate() == (False, "no_approver")
    assert [row["decision"] for row in await world.rows()] == ["no_approver"]


# --- What does not grant ------------------------------------------------------------------------------


@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "declared"])
@pytest.mark.parametrize("level", GRANT_LEVELS, ids=lambda level: level.value)
async def test_an_auto_or_allow_on_the_inner_key_alone_still_asks_with_global_auto_off(world, level, declared):
    """rv-4737-1 c2: past "always" and "session" approvals wrote ALLOW on inner keys and were inert."""
    await world.grant(level, *INNER)
    result = await (world.inner_gate() if declared else world.undeclared_gate())
    assert result == (False, "no_approver")


async def test_with_no_grant_the_declared_inner_gate_still_asks(world):
    assert await world.inner_gate() == (False, "no_approver")


async def _plain_write(world):
    await world.store.set_permission(*TOOL_KEY, PermissionLevel.AUTO)


async def _registered_default(world):
    await world.store.register_tool(*TOOL_KEY, default_level=PermissionLevel.AUTO)


async def _hardened_registration(world):
    await world.store.set_permission(*TOOL_KEY, PermissionLevel.ASK)
    await world.store.register_tool(*TOOL_KEY, default_level=PermissionLevel.ALLOW, hardened=True)


async def _approval_prompt(world):
    await world.queue._persist_decision(
        feature_name=OWNER_KEY, tool_name=TOOL, tool_args=ARGS, approved=True, scope="always",
    )


async def _code_default(world):
    world.store.declare_code_default(*TOOL_KEY, PermissionLevel.AUTO)


@pytest.mark.parametrize("writer", [
    _plain_write, _registered_default, _hardened_registration, _approval_prompt, _code_default,
], ids=lambda writer: writer.__name__.strip("_"))
async def test_a_tool_level_from_anything_but_an_operator_edit_does_not_grant(world, writer):
    """rv-4737-2 c5: a stored row records its writer, and only the Sovereign's own edit is a grant."""
    await writer(world)
    assert await world.store.get_permission(*TOOL_KEY) in (PermissionLevel.AUTO, PermissionLevel.ALLOW)
    assert await world.inner_gate() == (False, "no_approver")


async def test_a_database_seeded_by_a_demo_server_grants_nothing_once_demo_mode_is_off(world, monkeypatch):
    """rv-4737-2 c5: the demo baseline is ALLOW for every tool, written by registration."""
    monkeypatch.setenv("KESTREL_DEMO_SERVER", "1")
    security = SecurityFeature(MagicMock())
    security.permission_store = world.store
    await security.register_feature_tools(OWNER_KEY, world.owner)
    assert await world.store.get_permission(*TOOL_KEY) is PermissionLevel.ALLOW
    assert await world.inner_gate() == (False, "no_approver")

    monkeypatch.delenv("KESTREL_DEMO_SERVER")
    assert await world.store.get_permission(*TOOL_KEY) is PermissionLevel.ALLOW
    assert await world.inner_gate() == (False, "no_approver")


async def test_a_grant_stored_before_writers_were_recorded_does_not_grant(tmp_path):
    """rv-4737-2 c5: a row from before the migration records no writer. The Sovereign sets it again."""
    path = tmp_path / "permissions.db"
    async with aiosqlite.connect(path) as db:
        await db.execute("""
            CREATE TABLE security_permissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feature_name TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'ask',
                reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(feature_name, tool_name)
            )
        """)
        await db.execute(
            "INSERT INTO security_permissions (feature_name, tool_name, level) VALUES (?, ?, 'auto')", TOOL_KEY,
        )
        await db.commit()
    store = PermissionStore(str(path))
    await store.initialize()
    world = World(store)

    assert await world.inner_gate() == (False, "no_approver")
    await world.grant()
    assert await world.inner_gate() == (True, "tool_grant")


@pytest.mark.parametrize("level", [PermissionLevel.ASK, PermissionLevel.SESSION], ids=lambda level: level.value)
async def test_an_operator_edit_to_a_level_that_is_not_auto_or_allow_does_not_grant(world, level):
    await world.grant(level)
    assert await world.inner_gate() == (False, "no_approver")


async def test_a_session_allow_on_the_tool_is_not_a_grant(world):
    """rv-4737-2 objection 2: a session override can narrow, never grant."""
    await world.store.set_permission(*TOOL_KEY, PermissionLevel.ALLOW, scope="session")
    assert await world.inner_gate() == (False, "no_approver")


# --- The declaration is bound to the live owner (rv-4737-2 objection 1, c6, c13, c14) -------------------


@GLOBAL_MODES
async def test_a_declaration_whose_owner_is_not_the_live_feature_grants_nothing(world, global_auto):
    """With global auto on too: a declaration that does not bind asks, where an undeclared gate would not."""
    await world.grant()
    await world.grant(PermissionLevel.AUTO, *INNER)
    world.store.set_global_auto_mode(global_auto)
    stranger = TalonCoordinatorFeature(world.agent)
    assert await world.inner_gate(owner=stranger) == (False, "no_approver")


async def test_a_declaration_naming_a_tool_the_owner_does_not_serve_grants_nothing(world):
    await world.grant(tool_name="talon_missing")
    assert await world.inner_gate(tool_name="talon_missing") == (False, "no_approver")


async def test_a_declaration_naming_a_disabled_tool_grants_nothing(world):
    await world.grant()
    world.owner.disabled_skills = {TOOL}
    assert await world.inner_gate() == (False, "no_approver")


async def test_a_queue_with_no_agent_grants_nothing(world):
    await world.grant()
    world.queue = ApprovalQueue(permission_store=world.store)
    assert await world.inner_gate() == (False, "no_approver")


async def test_another_feature_naming_the_granted_tool_is_not_resolved_by_any_grant(world):
    await world.grant()
    other = world.register(OtherFeature)
    await world.grant(feature_name=other.name)
    assert await world.inner_gate(owner=other) == (False, "no_approver")


@pytest.mark.parametrize("key", ["TalonCoordinatorSubclass", OWNER_KEY])
async def test_a_subclass_of_the_owner_is_not_resolved_by_any_grant(world, key):
    await world.grant()
    subclass = world.register(TalonCoordinatorSubclass, key=key)
    await world.grant(feature_name=key)
    assert await world.inner_gate(owner=subclass) == (False, "no_approver")


async def test_an_unrelated_class_sharing_the_owner_name_is_not_resolved_by_its_grant(world):
    """The closed set names the owner's class by module and qualified name, not by bare name."""
    await world.grant()
    impostor = world.register(_unrelated_class_named_like_the_owner(), key=OWNER_KEY)
    assert impostor.name == OWNER_KEY
    assert await world.inner_gate(owner=impostor) == (False, "no_approver")


async def test_a_gate_in_another_feature_naming_the_tool_is_not_resolved_by_its_grant(world):
    await world.grant()
    assert await world.inner_gate(key=("code", "edit")) == (False, "no_approver")


async def test_a_declared_pair_outside_the_closed_set_grants_nothing(world):
    """rv-4737-2 c14: a real feature and a tool it owns, but no ruling opted the pair in."""
    await world.grant(tool_name="talon_status")
    assert await world.inner_gate(tool_name="talon_status") == (False, "no_approver")


def _native_action():
    digest = "a" * 64
    return NativeActionContext(
        "update", "tasks/update", "owned-local", digest, "TaskFeature", "update_task", "registration-1",
        digest, "task", digest, 1,
    )


@pytest.mark.parametrize("combined", ["sovereign_once", "native_action"])
async def test_a_declaration_with_a_sovereign_decision_or_a_native_action_is_a_programming_error(world, combined):
    """rv-4737-1 c6: nothing is allowed, nothing is queued and nothing is written."""
    await world.grant()
    extra = {"sovereign_once": True, "timeout": 30} if combined == "sovereign_once" else {
        "native_action": _native_action(),
    }
    with pytest.raises(ValueError, match="on_behalf_of"):
        await world.inner_gate(**extra)
    assert world.queue.pending_count == 0
    assert await world.rows() == []


# --- Fences on either key (rv-4737-1 c3; rv-4737-2 objection 3, c16) -----------------------------------


@GLOBAL_MODES
@pytest.mark.parametrize("fenced", ["tool-key", "tool-key-alias", "inner-key"])
async def test_a_deny_on_either_key_denies_the_declared_gate(world, fenced, global_auto):
    world.store.set_global_auto_mode(global_auto)
    if fenced == "tool-key":
        await world.grant(PermissionLevel.DENY)
    else:
        await world.grant()
        feature, tool_name = (_alias(world.store, OWNER_KEY), TOOL) if fenced == "tool-key-alias" else INNER
        await world.store.set_permission(feature, tool_name, PermissionLevel.DENY)
    assert await world.inner_gate() == (False, "denied")


@GLOBAL_MODES
@pytest.mark.parametrize("fenced", ["tool-key", "tool-key-alias", "inner-key"])
async def test_an_always_ask_on_either_key_asks_and_skips_the_scoped_allowlist(store, fenced, global_auto):
    policy = RecordingAutoApprovePolicy()
    world = World(store, auto_approve_policy=policy)
    store.set_global_auto_mode(global_auto)
    if fenced == "tool-key":
        await world.grant(PermissionLevel.ALWAYS_ASK)
        await world.grant(PermissionLevel.AUTO, *INNER)
    else:
        await world.grant()
        feature, tool_name = (_alias(store, OWNER_KEY), TOOL) if fenced == "tool-key-alias" else INNER
        await store.set_permission(feature, tool_name, PermissionLevel.ALWAYS_ASK)
    assert await world.inner_gate() == (False, "no_approver")
    assert policy.asked == []


async def test_deny_beats_always_ask_across_the_two_keys(world):
    await world.grant(PermissionLevel.ALWAYS_ASK)
    await world.grant(PermissionLevel.DENY, *INNER)
    assert await world.inner_gate() == (False, "denied")


@GLOBAL_MODES
@FENCES
@BOTH_KEYS
async def test_a_session_allow_hides_no_stored_fence_under_any_spelling(world, key, fence, expected, global_auto):
    """rv-4737-2 c16: for each key and each spelling, and still once the session is reset."""
    world.store.set_global_auto_mode(global_auto)
    feature, tool_name = key
    for spelling in _spellings(world.store, feature):
        world.store.clear_session_overrides()
        if (spelling, tool_name) != TOOL_KEY:
            await world.grant()
        await world.store.set_permission(spelling, tool_name, fence)
        await world.store.set_permission(*key, PermissionLevel.ALLOW, scope="session")
        await world.store.set_permission(spelling, tool_name, PermissionLevel.ALLOW, scope="session")

        assert await world.inner_gate() == expected, spelling
        world.store.clear_session_overrides()
        assert await world.inner_gate() == expected, spelling
        await world.store.set_permission(spelling, tool_name, PermissionLevel.ASK, operator_edit=True)


@FENCES
@BOTH_KEYS
async def test_a_session_fence_under_any_spelling_holds_until_the_session_is_reset(world, key, fence, expected):
    await world.grant()
    feature, tool_name = key
    for spelling in _spellings(world.store, feature):
        await world.store.set_permission(spelling, tool_name, fence, scope="session")
        assert await world.inner_gate() == expected, spelling
        world.store.clear_session_overrides()
        assert await world.inner_gate() == (True, "tool_grant"), spelling


async def test_a_store_error_counts_as_always_ask(store, monkeypatch):
    """rv-4737-1 section 1: the existing fail-closed rule, which also skips the scoped allowlist."""
    policy = RecordingAutoApprovePolicy()
    world = World(store, auto_approve_policy=policy)
    await world.grant()

    async def unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "permission_settings", unreadable)
    assert await world.inner_gate() == (False, "no_approver")
    assert policy.asked == []


@GLOBAL_MODES
async def test_a_deny_on_the_inner_key_denies_even_when_the_declaration_cannot_be_read(world, monkeypatch, global_auto):
    """The inner key's own DENY is decided as on main, before anything about the declaration is read."""
    world.store.set_global_auto_mode(global_auto)
    await world.grant()
    await world.store.set_permission(*INNER, PermissionLevel.DENY)

    async def unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(world.store, "permission_settings", unreadable)
    assert await world.inner_gate() == (False, "denied")
    assert [row["decision"] for row in await world.rows()] == ["auto_denied"]


@BOTH_KEYS
async def test_an_unrecognised_stored_level_on_either_key_counts_as_always_ask(world, key):
    await world.grant()
    feature, tool_name = key
    async with aiosqlite.connect(world.store.db_path) as db:
        await db.execute(
            "INSERT INTO security_permissions (feature_name, tool_name, level) VALUES (?, ?, 'retired')",
            (_alias(world.store, feature) if key == TOOL_KEY else feature, tool_name),
        )
        await db.commit()
    assert await world.inner_gate() == (False, "no_approver")


# --- An approval given at the outer gate is not a grant (rv-4737-2 c15) --------------------------------


@pytest.mark.parametrize("scope", ["always", "session"])
async def test_an_outer_approval_does_not_open_the_inner_gate(world, scope):
    await world.queue._persist_decision(
        feature_name=OWNER_KEY, tool_name=TOOL, tool_args=ARGS, approved=True, scope=scope,
    )
    assert await world.inner_gate() == (False, "no_approver")


async def test_an_approval_prompt_written_over_an_operator_grant_ends_the_grant(world):
    await world.grant()
    assert await world.inner_gate() == (True, "tool_grant")
    await world.queue._persist_decision(
        feature_name=OWNER_KEY, tool_name=TOOL, tool_args=ARGS, approved=True, scope="always",
    )
    assert await world.inner_gate() == (False, "no_approver")


# --- A gate that declares nothing behaves exactly as on main (rv-4737-1 c4) ----------------------------

# Recorded from origin/main dccf7dd8c, by inner level and global mode:
# the result, and the (decision, user_choice) of every audit row written.
MAIN = {
    (False, None): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (False, "allow"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (False, "auto"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (False, "deny"): ((False, "denied"), [("auto_denied", None)]),
    (False, "always_ask"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (False, "ask"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (False, "session"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (True, None): ((True, "auto"), [("auto_mode_allowed", "constitutional_honesty_unflagged")]),
    (True, "allow"): ((True, "auto"), [("auto_allowed", None)]),
    (True, "auto"): ((True, "auto"), [("auto_mode_allowed", "constitutional_honesty_unflagged")]),
    (True, "deny"): ((False, "denied"), [("auto_denied", None)]),
    (True, "always_ask"): ((False, "no_approver"), [("no_approver", "no_approver")]),
    (True, "ask"): ((True, "auto"), [("auto_mode_allowed", "constitutional_honesty_unflagged")]),
    (True, "session"): ((True, "auto"), [("auto_mode_allowed", "constitutional_honesty_unflagged")]),
}


@pytest.mark.parametrize(("global_auto", "level"), sorted(MAIN, key=str), ids=str)
async def test_an_undeclared_gate_answers_and_audits_exactly_as_on_main(world, global_auto, level):
    """With a tool grant present too: a gate that declares nothing never reads it."""
    await world.grant()
    if level is not None:
        await world.grant(PermissionLevel(level), *INNER)
    world.store.set_global_auto_mode(global_auto)
    result, decisions = MAIN[global_auto, level]

    assert await world.undeclared_gate() == result
    rows = await world.rows()
    assert [(row["feature"], row["tool"], row["action"]) for row in rows] == [(*INNER, "tool_execution")]
    assert [(row["decision"], row["user_choice"]) for row in rows] == decisions
    assert [(row["grant_key"], row["grant_level"], row["grant_source"]) for row in rows] == [(None, None, None)]
