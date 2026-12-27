"""Real permission-store transactions for one reviewed set of named tools."""

import asyncio
import json

import aiosqlite
import pytest

from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
    PermissionChangeRefused,
)
from kestrel_sovereign.auth import CallerContext
from tests.shared.caller_turn import caller_turn

FEATURE = "EmailFeature"
TOOLS = ("email_feature", "email_read", "email_send")
PROPOSAL = dict.fromkeys(TOOLS, "auto")
CONTEXT = {
    "actor": "operator",
    "admin_did": "did:test:source",
    "agent_did": "did:test:target",
}


@pytest.fixture
async def store(tmp_path):
    db = PermissionStore(str(tmp_path / "target.db"))
    await db.initialize()
    for name in (*TOOLS, "email_status", "email_inbox"):
        await db.register_tool(FEATURE, name, PermissionLevel.ASK)
    return db


async def levels(store):
    return {
        t.tool_name: t.level.value
        for group in await store.get_permission_tree()
        if group.feature_name == FEATURE
        for t in group.tools
    }


@pytest.mark.asyncio
async def test_one_approved_batch_survives_reopen_and_preserves_other_rows(store):
    await store.set_permission("email_feature", "email_send", PermissionLevel.DENY)
    plan = await store.preview_permission_changes(FEATURE, PROPOSAL)
    assert plan.preview()[-1] == {
        "tool": "email_send",
        "current": "ask",
        "effective": "deny",
        "proposed": "auto",
        "effective_after": "auto",
    }
    assert await levels(store) == dict.fromkeys(
        (*TOOLS, "email_status", "email_inbox"), "ask"
    )
    await store.apply_permission_changes(plan, CONTEXT, validate=lambda: None)
    again = PermissionStore(store.db_path)
    await again.initialize()
    assert await levels(again) == {
        **PROPOSAL,
        "email_inbox": "ask",
        "email_status": "ask",
    }
    assert not again.get_global_auto_mode()
    assert await again.get_permission(FEATURE, "email_send") == PermissionLevel.AUTO
    (row,) = await again.get_audit_log()
    assert row["decision"] == "applied"
    assert json.loads(row["args_summary"]) == {**CONTEXT, "changes": plan.preview()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["canonical", "alias", "global", "override", "competing"]
)
async def test_revalidate_approved_policy_under_the_write_lock(store, case):
    plan = await store.preview_permission_changes(FEATURE, PROPOSAL)
    if case == "global":
        store.set_global_auto_mode(True)
    elif case == "override":
        await store.set_permission(
            FEATURE, "email_send", PermissionLevel.ALLOW, scope="session"
        )
    elif case == "competing":
        outcomes = await asyncio.gather(
            *(
                store.apply_permission_changes(plan, CONTEXT, validate=lambda: None)
                for _ in range(2)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(x, PermissionChangeRefused) for x in outcomes) == 1
        assert len(await store.get_audit_log()) == 1
        return
    else:
        await store.set_permission(
            FEATURE if case == "canonical" else "email_feature",
            "email_send",
            PermissionLevel.DENY,
        )
    before = await levels(store)
    with pytest.raises(PermissionChangeRefused):
        await store.apply_permission_changes(plan, CONTEXT, validate=lambda: None)
    assert await levels(store) == before
    assert not await store.get_audit_log()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"email_read": True},
        {"email_send": "always"},
        {"email_send": "session"},
        {str(i): "allow" for i in range(33)},
        {"": "auto"},
        {"absent": "auto"},
        {"*": "auto"},
        {"email_send": ["auto"]},
    ],
)
async def test_only_explicit_registered_edits(store, changes):
    with pytest.raises(PermissionChangeRefused):
        await store.preview_permission_changes(FEATURE, changes)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["last_edit", "audit", "readback", "retirement"])
async def test_transaction_rolls_back_all_edits_and_audit(store, failure):
    before = await levels(store)
    proposal = dict(PROPOSAL)
    plan = await store.preview_permission_changes(FEATURE, proposal)
    proposal["email_inbox"] = "allow"
    assert {item["tool"] for item in plan.preview()} == set(TOOLS)
    triggers = {
        "last_edit": """BEFORE UPDATE ON security_permissions WHEN NEW.tool_name='email_send'
            BEGIN SELECT RAISE(ABORT, 'last edit'); END""",
        "audit": """BEFORE INSERT ON security_audit_log BEGIN SELECT RAISE(ABORT, 'audit'); END""",
        "readback": """AFTER UPDATE ON security_permissions WHEN NEW.tool_name='email_send'
            BEGIN UPDATE security_permissions SET level='deny' WHERE id=NEW.id; END""",
    }
    if failure in triggers:
        async with aiosqlite.connect(store.db_path) as conn:
            await conn.execute("CREATE TRIGGER stop_change " + triggers[failure])

    validations = 0

    def validate():
        nonlocal validations
        validations += 1
        if failure == "retirement" and validations == 2:
            raise PermissionChangeRefused("target retired")

    with pytest.raises((aiosqlite.IntegrityError, PermissionChangeRefused)):
        await store.apply_permission_changes(plan, CONTEXT, validate=validate)
    assert await levels(store) == before
    assert not await store.get_audit_log()


@pytest.mark.asyncio
@pytest.mark.parametrize("level", [PermissionLevel.DENY, PermissionLevel.ALWAYS_ASK])
async def test_a_turn_its_caller_did_not_write_raises_no_sovereign_request(store, level):
    """rv-bridge-authority-2: refused before any policy read or audit write,
    whatever the tool's own level, with no pending row."""
    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
    from kestrel_sovereign.verified_senders.resolution import relayed_sender
    from kestrel_sovereign.verified_senders.standing import bind_turn_sender
    from kestrel_sovereign.auth import caller_context_scope

    await store.set_permission("KestrelAdminFeature", "kestrel_admin_set_permissions", level, operator_edit=True)
    queue = ApprovalQueue(permission_store=store)
    before = await store.get_audit_log()
    for turn in (
        lambda: caller_context_scope(None),
        lambda: bind_turn_sender(relayed_sender()),
    ):
        with turn():
            decision = await queue.request_approval(
                "KestrelAdminFeature", "kestrel_admin_set_permissions", {"feature": FEATURE},
                timeout=1, sovereign_once=True, audit_action="peer_permission_change",
            )
        assert decision == (False, "unverified_turn")
        assert queue.pending_requests == []
        assert await store.get_audit_log() == before


@pytest.mark.asyncio
async def test_no_approver_no_edit_and_complete_audit(store):
    from kestrel_sovereign.features.security.approval_queue import ApprovalQueue

    queue = ApprovalQueue(permission_store=store)
    before = await levels(store)
    plan = await store.preview_permission_changes(FEATURE, PROPOSAL)
    details = {
        **CONTEXT,
        "feature": FEATURE,
        "changes": plan.preview(),
        "agent_did": "did:web:" + "x" * 96,
    }
    assert len(json.dumps(details)) > 500
    with caller_turn(CallerContext.sovereign()):
        decision = await queue.request_approval(
            "KestrelAdminFeature",
            "kestrel_admin_set_permissions",
            details,
            timeout=1,
            sovereign_once=True,
            allow_blocking=False,
            audit_action="peer_permission_change",
        )
    assert decision == (False, "no_approver")
    assert before == await levels(store)
    (entry,) = await store.get_audit_log()
    assert entry["decision"] == "no_approver"
    assert json.loads(entry["args_summary"]) == details


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "level"),
    [
        ("inference_lease_status", "ask"),
        ("inference_lease_acquire", "auto"),
    ],
)
async def test_static_registration_would_reverse_the_proposal(store, tool, level):
    from kestrel_sovereign.features.security.feature import default_permission_for_tool

    group = "InferenceLeaseFeature"
    enforced = default_permission_for_tool(group, tool)
    await store.register_tool(group, tool, enforced, hardened=True)
    with pytest.raises(PermissionChangeRefused, match="registration"):
        await store.preview_permission_changes(group, {tool: level})
    plan = await store.preview_permission_changes(group, {tool: "deny"})
    await store.apply_permission_changes(plan, CONTEXT, validate=lambda: None)
    reopened = PermissionStore(store.db_path)
    await reopened.initialize()
    await reopened.register_tool(group, tool, enforced, hardened=True)
    assert await reopened.get_permission(group, tool) == PermissionLevel.DENY


@pytest.mark.asyncio
async def test_new_hardening_while_pending_is_observable_even_if_row_stays_the_same(
    store,
):
    await store.register_tool(
        FEATURE, "email_send", PermissionLevel.ALWAYS_ASK, hardened=True
    )
    plan = await store.preview_permission_changes(FEATURE, {"email_send": "deny"})
    await store.register_tool(FEATURE, "email_send", PermissionLevel.ASK)
    with pytest.raises(PermissionChangeRefused, match="changed"):
        await store.apply_permission_changes(plan, CONTEXT, validate=lambda: None)
    assert (
        await store.get_permission(FEATURE, "email_send") == PermissionLevel.ALWAYS_ASK
    )
    await store.preview_permission_changes(FEATURE, {"email_send": "auto"})


@pytest.mark.asyncio
async def test_bad_stored_level_or_retired_group_is_a_specific_refusal(store):
    with pytest.raises(PermissionChangeRefused, match="read-only"):
        await store.preview_permission_changes("ProxyFeature", PROPOSAL)
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "UPDATE security_permissions SET level='expired' WHERE tool_name='email_send'"
        )
        await db.commit()
    with pytest.raises(PermissionChangeRefused, match="stored permission"):
        await store.preview_permission_changes(FEATURE, PROPOSAL)
    assert not await store.get_audit_log()
