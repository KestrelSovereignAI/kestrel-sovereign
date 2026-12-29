"""Every write to a stored permission records who wrote it (#4737, rv-4737-2 objection 2).

``security_permissions.origin`` is what lets a declared inner gate tell the
Sovereign's own grant from a row anything else left behind. Each write sets
it, and none keeps the old value:

- ``set_permission(operator_edit=True)`` writes ``operator_edit``, the only origin that grants;
- an approval prompt's "always" (``_persist_decision``) writes ``approval_prompt``;
- ``register_tool`` writes ``registered_default``;
- anything else writes NULL.
"""

import aiosqlite
import pytest

from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.permissions import (
    SESSION_OVERRIDE,
    PermissionLevel,
    PermissionOrigin,
    PermissionSetting,
    PermissionStore,
)

FEATURE = "TalonCoordinatorFeature"
ALIAS = "talon_coordinator_feature"
TOOL = "talon_setup_workspace"


@pytest.fixture
async def store(tmp_path):
    permissions = PermissionStore(str(tmp_path / "permissions.db"))
    await permissions.initialize()
    return permissions


async def _origins(store, tool_name=TOOL):
    async with aiosqlite.connect(store.db_path) as db:
        cursor = await db.execute(
            "SELECT feature_name, level, origin FROM security_permissions WHERE tool_name = ? ORDER BY feature_name",
            (tool_name,),
        )
        return {name: (level, origin) for name, level, origin in await cursor.fetchall()}


async def test_an_operator_edit_records_its_origin_on_every_spelling_it_writes(store):
    await store.set_permission(ALIAS, TOOL, PermissionLevel.ASK)
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True)
    assert await _origins(store) == {FEATURE: ("auto", "operator_edit"), ALIAS: ("auto", "operator_edit")}


async def test_a_plain_write_over_an_operator_edit_clears_the_origin(store):
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True)
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO)
    assert await _origins(store) == {FEATURE: ("auto", None)}


async def test_an_approval_prompt_records_its_origin_over_an_operator_edit(store):
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True)
    await ApprovalQueue(permission_store=store)._persist_decision(
        feature_name=FEATURE, tool_name=TOOL, tool_args={}, approved=True, scope="always",
    )
    assert await _origins(store) == {FEATURE: ("allow", "approval_prompt")}


async def test_a_session_approval_writes_no_row(store):
    await ApprovalQueue(permission_store=store)._persist_decision(
        feature_name=FEATURE, tool_name=TOOL, tool_args={}, approved=True, scope="session",
    )
    assert await _origins(store) == {}


async def test_registration_records_its_origin_and_leaves_an_existing_row_alone(store):
    await store.register_tool(FEATURE, TOOL, default_level=PermissionLevel.ASK)
    await store.register_tool(FEATURE, "talon_status", default_level=PermissionLevel.ASK)
    await store.set_permission(FEATURE, "talon_status", PermissionLevel.AUTO, operator_edit=True)
    await store.register_tool(FEATURE, "talon_status", default_level=PermissionLevel.ASK)

    assert await _origins(store) == {FEATURE: ("ask", "registered_default")}
    assert await _origins(store, "talon_status") == {FEATURE: ("auto", "operator_edit")}


async def test_a_hardened_registration_records_its_origin_on_each_row_it_rewrites(store):
    await store.set_permission(ALIAS, TOOL, PermissionLevel.AUTO, operator_edit=True)
    await store.register_tool(FEATURE, TOOL, default_level=PermissionLevel.ALLOW, hardened=True)
    assert await _origins(store) == {
        FEATURE: ("allow", "registered_default"), ALIAS: ("allow", "registered_default"),
    }


async def test_the_legacy_alias_migration_records_no_origin(store):
    await store.set_permission(ALIAS, TOOL, PermissionLevel.ALLOW, operator_edit=True)
    await store.set_permission(FEATURE, "talon_status", PermissionLevel.ASK, operator_edit=True)
    await store.set_permission(ALIAS, "talon_status", PermissionLevel.AUTO)

    await store.migrate_legacy_feature_aliases({ALIAS: FEATURE})

    assert (await _origins(store))[FEATURE] == ("allow", None)
    assert (await _origins(store, "talon_status"))[FEATURE] == ("auto", None)


async def test_a_reconciled_proxy_restriction_records_no_origin(store):
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True)
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "INSERT INTO security_permissions (feature_name, tool_name, level) VALUES ('ProxyFeature', ?, 'deny')",
            (TOOL,),
        )
        await db.commit()

    await store.reconcile_isolated_proxy_permissions(FEATURE, {TOOL})

    assert (await _origins(store))[FEATURE] == ("deny", None)


async def test_a_reviewed_peer_permission_change_records_no_origin(store):
    await store.register_tool(FEATURE, TOOL, default_level=PermissionLevel.ASK)
    plan = await store.preview_permission_changes(FEATURE, {TOOL: "auto"})
    await store.apply_permission_changes(plan, {"peer": "did:test:peer"}, validate=lambda: None)
    assert await _origins(store) == {FEATURE: ("auto", None)}


async def test_a_write_cannot_claim_two_origins(store):
    with pytest.raises(ValueError, match="origin"):
        await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True, approval_prompt=True)
    assert await _origins(store) == {}


@pytest.mark.parametrize("origin", list(PermissionOrigin), ids=lambda origin: origin.value)
def test_a_session_override_records_no_origin_so_it_can_never_be_an_operator_grant(origin):
    """Only a stored row records who wrote it; the declared gate grants on the origin alone."""
    with pytest.raises(ValueError, match="session override records no origin"):
        PermissionSetting(FEATURE, TOOL, PermissionLevel.AUTO, SESSION_OVERRIDE, origin)


def test_a_setting_is_a_session_override_or_a_stored_row():
    with pytest.raises(ValueError, match="session override or a stored row"):
        PermissionSetting(FEATURE, TOOL, PermissionLevel.AUTO, "code_default", None)


async def test_a_session_override_is_read_back_with_no_origin(store):
    await store.set_permission(FEATURE, TOOL, PermissionLevel.AUTO, operator_edit=True)
    await store.set_permission(FEATURE, TOOL, PermissionLevel.ALLOW, scope="session")
    assert [
        (setting.source, setting.origin) for setting in await store.permission_settings(FEATURE, TOOL)
    ] == [(SESSION_OVERRIDE, None), ("stored_row", PermissionOrigin.OPERATOR_EDIT)]
