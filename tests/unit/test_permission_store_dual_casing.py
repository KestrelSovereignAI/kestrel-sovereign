"""``PermissionStore.get_permission`` resolves rows under both PascalCase and
snake_case forms, picking the more permissive of any duplicates.

The persisted DB has accumulated a mix of casings for the same logical tool
over time: PascalCase (``TaskFeature.respond_to_a2a_task``, written from the
subagent path + the operator's ``!security-set`` calls) and snake_case
(``task_feature.…``, written from the older direct-tool dispatch path
before #1427 normalized it). Honor whichever the operator actually granted.
"""

from __future__ import annotations

import pytest
import aiosqlite

from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
    _most_permissive,
    _snake_case,
)


def test_snake_case_matches_feature_tool_name():
    """Must use the exact same regex Feature.tool_name uses
    (kestrel_sovereign/features/base.py) — see test below for the canonical
    examples. Sequential uppercase produces ``m_c_p_agent`` (not
    ``mcp_agent``); ChannelFeature → channel_feature."""
    assert _snake_case("TaskFeature") == "task_feature"
    assert _snake_case("PeersFeature") == "peers_feature"
    assert _snake_case("MCPAgent") == "m_c_p_agent"
    assert _snake_case("ChannelFeature") == "channel_feature"
    assert _snake_case("AlreadySnake_thing") == "already_snake_thing"


def test_resolve_levels_picks_allow_over_ask():
    """ALLOW outranks ASK; SESSION outranks ASK; AUTO outranks ASK."""
    assert _most_permissive([PermissionLevel.ASK, PermissionLevel.ALLOW]) is PermissionLevel.ALLOW
    assert _most_permissive([PermissionLevel.AUTO, PermissionLevel.ASK]) is PermissionLevel.AUTO
    assert _most_permissive([PermissionLevel.ASK]) is PermissionLevel.ASK


def test_resolve_levels_deny_wins():
    """DENY is the operator's last word. A stale ALLOW under a legacy casing
    must NOT override a newer DENY under the canonical casing (codex review
    #1427 P1). Otherwise the normalization layer becomes a security
    regression for any operator who has explicitly blocked a tool."""
    assert _most_permissive([PermissionLevel.DENY, PermissionLevel.ALLOW]) is PermissionLevel.DENY
    assert _most_permissive([PermissionLevel.ALLOW, PermissionLevel.DENY]) is PermissionLevel.DENY
    assert _most_permissive([PermissionLevel.AUTO, PermissionLevel.DENY]) is PermissionLevel.DENY


def test_resolve_levels_always_ask_wins_over_allow():
    """ALWAYS_ASK is a safety rail, not a normal ASK fallback. A stale ALLOW
    under a legacy casing must not erase the operator's intent to force a
    prompt for destructive work."""
    assert (
        _most_permissive([PermissionLevel.ALWAYS_ASK, PermissionLevel.ALLOW])
        is PermissionLevel.ALWAYS_ASK
    )
    assert (
        _most_permissive([PermissionLevel.AUTO, PermissionLevel.ALWAYS_ASK])
        is PermissionLevel.ALWAYS_ASK
    )


@pytest.mark.asyncio
async def test_get_permission_finds_pascalcase_when_queried_pascal(tmp_path):
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission(
        "TaskFeature", "respond_to_a2a_task", PermissionLevel.ALLOW,
    )
    assert (
        await store.get_permission("TaskFeature", "respond_to_a2a_task")
        == PermissionLevel.ALLOW
    )


@pytest.mark.asyncio
async def test_isolated_permission_reconciliation_preserves_restrictions_and_source(tmp_path):
    store = PermissionStore(str(tmp_path / "perms.db"))
    await store.initialize()
    await store.register_tool("ProxyFeature", "record", PermissionLevel.AUTO)
    await store.register_tool("proxy_feature", "read", PermissionLevel.DENY)
    await store.set_permission("ProbeFeature", "read", PermissionLevel.ALLOW)
    await store.register_tool("ProxyFeature", "confirm", PermissionLevel.AUTO)
    await store.set_permission("ProbeFeature", "confirm", PermissionLevel.ASK)
    tools = {"record", "read", "confirm"}
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", tools)

    assert await store.get_permission("ProbeFeature", "record") is PermissionLevel.ASK
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.DENY
    assert await store.get_permission("ProbeFeature", "confirm") is PermissionLevel.ASK
    assert await store.get_permission("ProxyFeature", "record") is PermissionLevel.AUTO
    assert await store.get_permission("ProxyFeature", "read") is PermissionLevel.DENY

    # A new Console choice must not be overwritten by a replay of an old row.
    await store.set_permission("ProbeFeature", "read", PermissionLevel.ASK)
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", tools)
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.ASK


@pytest.mark.asyncio
async def test_relaxing_a_legacy_alias_does_not_replay_other_alias_restrictions(tmp_path):
    store = PermissionStore(str(tmp_path / "perms.db"))
    await store.initialize()
    await store.register_tool("ProxyFeature", "read", PermissionLevel.DENY)
    await store.register_tool("proxy_feature", "read", PermissionLevel.ALWAYS_ASK)
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "UPDATE security_permissions SET updated_at = NULL WHERE feature_name = ? AND tool_name = ?",
            ("proxy_feature", "read"),
        )
        await db.commit()
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", {"read"})
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.DENY
    await store.set_permission("ProbeFeature", "read", PermissionLevel.AUTO)

    # Simulate an older executable relaxing just one alias during a rollback.
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "UPDATE security_permissions SET level = ? WHERE feature_name = ? AND tool_name = ?",
            (PermissionLevel.ASK.value, "ProxyFeature", "read"),
        )
        await db.commit()
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", {"read"})
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.AUTO

    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "UPDATE security_permissions SET level = ? WHERE feature_name = ? AND tool_name = ?",
            (PermissionLevel.DENY.value, "proxy_feature", "read"),
        )
        await db.commit()
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", {"read"})
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.DENY


@pytest.mark.asyncio
async def test_isolated_permission_reconciliation_refuses_ambiguous_grant(tmp_path):
    store = PermissionStore(str(tmp_path / "perms.db"))
    await store.initialize()
    await store.register_tool("ProxyFeature", "record", PermissionLevel.AUTO)
    # The former owner need not be loaded this boot.
    await store.set_permission("EarlierFeature", "record", PermissionLevel.ASK)
    await store.register_tool("ProxyFeature", "read", PermissionLevel.DENY)
    await store.reconcile_isolated_proxy_permissions("ProbeFeature", {"record", "read"})
    await store.reconcile_isolated_proxy_permissions("OtherFeature", {"read"})

    assert await store.get_permission("ProbeFeature", "record") is PermissionLevel.ASK
    assert await store.get_permission("EarlierFeature", "record") is PermissionLevel.ASK
    assert await store.get_permission("ProxyFeature", "record") is PermissionLevel.AUTO
    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.DENY
    assert await store.get_permission("OtherFeature", "read") is PermissionLevel.DENY


@pytest.mark.asyncio
async def test_explicit_bulk_permission_clears_stale_session_and_alias_grants(tmp_path):
    store = PermissionStore(str(tmp_path / "perms.db"))
    await store.initialize()
    await store.set_permission("ProbeFeature", "read", PermissionLevel.AUTO)
    await store.set_permission("probe_feature", "read", PermissionLevel.ALLOW)
    await store.set_permission("ProbeFeature", "read", PermissionLevel.ALLOW, scope="session")

    await store.set_feature_permission("ProbeFeature", PermissionLevel.ASK)

    assert await store.get_permission("ProbeFeature", "read") is PermissionLevel.ASK
    assert await store.get_permission("probe_feature", "read") is PermissionLevel.ASK


@pytest.mark.asyncio
async def test_get_permission_finds_pascalcase_when_queried_snake(tmp_path):
    """Legacy snake-cased callers reading a PascalCase row still get ALLOW.

    Defensive — every NEW direct-tool dispatch already normalizes to
    PascalCase (#1427), but other code paths and tests may still pass the
    snake form. Treat both as the same logical row."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission(
        "TaskFeature", "respond_to_a2a_task", PermissionLevel.ALLOW,
    )
    assert (
        await store.get_permission("task_feature", "respond_to_a2a_task")
        == PermissionLevel.ALLOW
    )


@pytest.mark.asyncio
async def test_get_permission_finds_snakecase_when_queried_pascal(tmp_path):
    """Operators who previously approved a tool under the snake form (via the
    old direct-tool path) still see ALLOW after the lookup normalizes to
    PascalCase. Without this, the #1427 fix would have silently revoked
    grants that the operator already made."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission(
        "task_feature", "respond_to_a2a_task", PermissionLevel.ALLOW,
    )
    assert (
        await store.get_permission("TaskFeature", "respond_to_a2a_task")
        == PermissionLevel.ALLOW
    )


@pytest.mark.asyncio
async def test_get_permission_picks_more_permissive_of_two_rows(tmp_path):
    """Both forms present, one ALLOW one ASK → the operator's ALLOW wins.

    Uses ``TaskFeature``/``task_feature`` (clean snake↔Pascal mapping) so the
    variant generator finds both rows. Features with non-class-name aliases
    (``computer_use`` for ``ComputerUseFeature``, ``github`` for
    ``GitHubFeature``) require a separate startup migration — out of scope
    here; tracked as the snake-row re-approval follow-up."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission(
        "TaskFeature", "respond_to_a2a_task", PermissionLevel.ASK,
    )
    await store.set_permission(
        "task_feature", "respond_to_a2a_task", PermissionLevel.ALLOW,
    )
    assert (
        await store.get_permission("TaskFeature", "respond_to_a2a_task")
        == PermissionLevel.ALLOW
    )


@pytest.mark.asyncio
async def test_migrate_legacy_feature_aliases_consolidates_alias_rows(tmp_path):
    """Aliased features (``ComputerUseFeature.tool_name = "computer_use"``)
    have rows under both the class name AND the short alias. After
    migration, the canonical (class name) row holds the more permissive
    grant from either side."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()

    # Operator granted ALLOW under the short alias only; class-name row is ASK
    await store.set_permission("ComputerUseFeature", "fs_read", PermissionLevel.ASK)
    await store.set_permission("computer_use", "fs_read", PermissionLevel.ALLOW)
    # Tool only present under alias, no class row
    await store.set_permission("computer_use", "fs_list", PermissionLevel.ALLOW)
    # Unrelated row not affected
    await store.set_permission("MemoryFeature", "search_memory", PermissionLevel.ASK)

    aliases = {"computer_use": "ComputerUseFeature"}
    n = await store.migrate_legacy_feature_aliases(aliases)
    assert n == 2, f"expected 2 upserts (fs_read upgrade + fs_list insert), got {n}"

    # The class-name row is now ALLOW (alias was more permissive)
    assert await store.get_permission("ComputerUseFeature", "fs_read") == PermissionLevel.ALLOW
    # The class-name row for fs_list now exists at the granted level
    assert await store.get_permission("ComputerUseFeature", "fs_list") == PermissionLevel.ALLOW
    # Unrelated row untouched
    assert await store.get_permission("MemoryFeature", "search_memory") == PermissionLevel.ASK


@pytest.mark.asyncio
async def test_migrate_legacy_feature_aliases_idempotent(tmp_path):
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission("computer_use", "fs_read", PermissionLevel.ALLOW)
    aliases = {"computer_use": "ComputerUseFeature"}
    n1 = await store.migrate_legacy_feature_aliases(aliases)
    n2 = await store.migrate_legacy_feature_aliases(aliases)
    assert n1 == 1, f"first pass should upsert 1 row, got {n1}"
    assert n2 == 0, f"second pass should be a no-op, got {n2}"


@pytest.mark.asyncio
async def test_deny_under_canonical_wins_over_allow_under_alias(tmp_path):
    """Operator's explicit DENY under PascalCase must NOT be overridden by a
    stale ALLOW under the legacy snake casing. Codex review #1427 P1 — the
    normalization layer would otherwise be a quiet security regression."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission("task_feature", "respond_to_a2a_task", PermissionLevel.ALLOW)
    await store.set_permission("TaskFeature", "respond_to_a2a_task", PermissionLevel.DENY)
    # Lookup under canonical: DENY wins (operator's most-recent intent).
    assert await store.get_permission("TaskFeature", "respond_to_a2a_task") == PermissionLevel.DENY
    # And under the alias too — same logical row, DENY must apply.
    assert await store.get_permission("task_feature", "respond_to_a2a_task") == PermissionLevel.DENY


@pytest.mark.asyncio
async def test_migration_preserves_explicit_deny_at_canonical(tmp_path):
    """If the canonical row is already DENY, the alias ALLOW does not
    upgrade it. Migration must not be a foot-gun for operators who've
    explicitly blocked a tool."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.set_permission("TaskFeature", "respond_to_a2a_task", PermissionLevel.DENY)
    await store.set_permission("task_feature", "respond_to_a2a_task", PermissionLevel.ALLOW)
    n = await store.migrate_legacy_feature_aliases({"task_feature": "TaskFeature"})
    # The migration must NOT have changed the canonical row.
    assert await store.get_permission("TaskFeature", "respond_to_a2a_task") == PermissionLevel.DENY
    # And the upsert count must reflect that no canonical write happened
    # (alias row is left untouched as audit trail).
    assert n == 0, f"expected 0 upserts (canonical DENY held), got {n}"


@pytest.mark.asyncio
async def test_runtime_alias_map_lookup(tmp_path):
    """After ``migrate_legacy_feature_aliases`` registers the alias map,
    a runtime ``set_permission`` under the LEGACY alias still resolves on
    a canonical-name read. Codex review #1427 P2 — needed for any
    operator/integration that writes under ``computer_use`` after startup."""
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    await store.migrate_legacy_feature_aliases(
        {"computer_use": "ComputerUseFeature"}
    )
    # Operator (or external integration) writes under the legacy alias
    # AFTER startup; canonical-side lookup should still find it.
    await store.set_permission("computer_use", "fs_read", PermissionLevel.ALLOW)
    assert (
        await store.get_permission("ComputerUseFeature", "fs_read")
        == PermissionLevel.ALLOW
    )
    # Symmetrically: write canonical, read alias.
    await store.set_permission("ComputerUseFeature", "shell", PermissionLevel.ALLOW)
    assert (
        await store.get_permission("computer_use", "shell") == PermissionLevel.ALLOW
    )


@pytest.mark.asyncio
async def test_get_permission_returns_ask_default_when_neither_row_present(tmp_path):
    db_path = str(tmp_path / "perms.db")
    store = PermissionStore(db_path)
    await store.initialize()
    assert (
        await store.get_permission("TaskFeature", "respond_to_a2a_task")
        == PermissionLevel.ASK
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pascal_level", "snake_level"),
    [
        (PermissionLevel.ALLOW, PermissionLevel.ASK),
        (PermissionLevel.ASK, PermissionLevel.ALLOW),
    ],
)
async def test_global_auto_mode_keeps_mixed_casing_allow(
    tmp_path, pascal_level, snake_level
):
    """ALLOW under one casing and ASK under the other resolves to the
    operator's ALLOW, and global auto mode must not relabel it AUTO (#3503)."""
    store = PermissionStore(str(tmp_path / "perms.db"))
    await store.initialize()
    await store.set_permission("TaskFeature", "respond_to_a2a_task", pascal_level)
    await store.set_permission("task_feature", "respond_to_a2a_task", snake_level)
    store.set_global_auto_mode(True)

    for feature_name in ("TaskFeature", "task_feature"):
        assert (
            await store.get_permission(feature_name, "respond_to_a2a_task")
            is PermissionLevel.ALLOW
        )
