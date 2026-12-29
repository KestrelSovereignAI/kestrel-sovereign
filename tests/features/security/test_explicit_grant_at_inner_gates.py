"""An explicit per-tool grant is honoured at every gate on that tool's path, and nothing wider is granted (#4737).

A feature may gate part of a tool's work a second time, inside the tool, through
``ApprovalQueue.request_approval``. Talon's ``talon_setup_workspace`` does: the
tool's own permission is ``TalonCoordinatorFeature.talon_setup_workspace``, and
its inner gate asks under ``talon.setup_workspace``. With global auto mode off,
the outer gate (``SecurityHook``) honours an explicit ``auto``, but the inner
gate does not, so an unattended turn waits for a human the Sovereign already
said was not needed.

These tests run against a permission store in a temporary file. No agent, no
live approval and no host.
"""

import pytest
from kestrel_sdk.hooks.base import HookInput, PermissionDecision

from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.permissions import (
    PermissionLevel,
    PermissionStore,
)

OUTER = ("TalonCoordinatorFeature", "talon_setup_workspace")
INNER = ("talon", "setup_workspace")
ARGS = {"repo": "owner/repo", "workspace_path": "/workspaces/owner-repo", "fetch": True,
        "operation": "refresh existing clone"}


@pytest.fixture
async def store(tmp_path):
    permissions = PermissionStore(str(tmp_path / "permissions.db"))
    await permissions.initialize()
    assert permissions.get_global_auto_mode() is False
    return permissions


async def _inner_gate(store, **declared):
    """The inner gate as an unattended turn reaches it: nobody can answer the queue."""
    queue = ApprovalQueue(permission_store=store)
    return await queue.request_approval(*INNER, ARGS, allow_blocking=False, **declared)


async def _outer_gate(store):
    queue = ApprovalQueue(permission_store=store)
    output = await SecurityHook(store, queue).execute(HookInput(
        session_id="unattended", hook_event_name="PreToolUse", feature_name=OUTER[0], tool_name=OUTER[1],
        tool_input=ARGS,
    ))
    return output


# --- The defect (rv-4737-1): the declared tool's grant must reach its inner gate --------------------------


async def test_an_explicit_auto_on_the_tool_is_honoured_at_its_outer_gate_with_global_auto_off(store):
    """The half that works today: the hook honours the grant."""
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    output = await _outer_gate(store)
    assert output.permission_decision == PermissionDecision.ALLOW, output.to_dict()


@pytest.mark.parametrize("declared", [{}, {"on_behalf_of": OUTER}], ids=["undeclared", "declared"])
async def test_an_auto_on_the_inner_key_alone_still_asks_with_global_auto_off(store, declared):
    """rv-4737-1 condition 2: past "always" and "session" approvals wrote ALLOW on inner keys and were inert;
    honouring the inner key would make them live grants with no fresh authorization."""
    await store.set_permission(*INNER, PermissionLevel.AUTO)
    assert await _inner_gate(store, **declared) == (False, "no_approver")


async def test_an_explicit_auto_on_the_declared_tool_is_honoured_at_its_inner_gate_with_global_auto_off(store):
    """rv-4737-1 condition 1: the gate names the one tool whose grant may resolve it."""
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    assert await _inner_gate(store, on_behalf_of=OUTER) == (True, "tool_grant")


# --- What must not widen: these pass today and must keep passing -------------------------------------------


async def test_with_no_explicit_grant_and_global_auto_off_the_inner_gate_still_asks(store):
    assert await _inner_gate(store) == (False, "no_approver")


@pytest.mark.parametrize("key", [OUTER, INNER], ids=["on-the-tool", "on-the-inner-key"])
async def test_an_explicit_deny_on_the_inner_key_stops_the_inner_gate(store, key):
    await store.set_permission(*INNER, PermissionLevel.DENY)
    if key == OUTER:
        await store.set_permission(*OUTER, PermissionLevel.AUTO)
    assert await _inner_gate(store) == (False, "denied")


async def test_an_explicit_always_ask_on_the_inner_key_still_asks_at_the_inner_gate(store):
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    await store.set_permission(*INNER, PermissionLevel.ALWAYS_ASK)
    assert await _inner_gate(store) == (False, "no_approver")


# --- Nellie's audit of rv-4737-1, objection 1: the declared tool is bound to its own gate ------------------
#
# The binding mechanism (the active tool owner, checked against the live tool inventory) is pending the
# amended ruling. When it lands, these two tests and the honoured-grant test above must share one setup that
# makes OUTER the live, active tool, so each refusal here is about the property it names and not about a
# missing registration. Not yet covered: a subclass naming its base class's tool, which depends on that
# mechanism.


async def test_a_gate_in_another_feature_naming_the_tool_is_not_resolved_by_the_tool_s_grant(store):
    """Naming a granted tool is not enough: only the gate the ruling opted in may be resolved by it."""
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    queue = ApprovalQueue(permission_store=store)
    assert await queue.request_approval(
        "code", "edit", {"path": "README.md"}, allow_blocking=False, on_behalf_of=OUTER,
    ) == (False, "no_approver")


async def test_a_declared_key_with_a_stored_grant_but_no_live_tool_grants_nothing(store):
    """A persisted row for a key no loaded feature serves is not a tool's grant."""
    ghost = ("GhostFeature", "ghost_tool")
    await store.set_permission(*ghost, PermissionLevel.AUTO)
    assert await _inner_gate(store, on_behalf_of=ghost) == (False, "no_approver")


# --- Objection 3: a session ALLOW never hides a stored DENY or ALWAYS_ASK -----------------------------------


@pytest.mark.parametrize("global_auto", [False, True], ids=["global-auto-off", "global-auto-on"])
@pytest.mark.parametrize(("fence", "expected"), [
    (PermissionLevel.DENY, (False, "denied")),
    (PermissionLevel.ALWAYS_ASK, (False, "no_approver")),
], ids=["deny", "always-ask"])
@pytest.mark.parametrize("fenced", ["tool-key", "tool-key-alias", "inner-key"])
async def test_a_session_allow_does_not_hide_a_stored_fence_on_either_key(store, global_auto, fence, expected, fenced):
    """The Sovereign's stored DENY or ALWAYS_ASK holds at the inner gate even under a session ALLOW on the same
    key, and still holds once the session is reset."""
    store.set_global_auto_mode(global_auto)
    if fenced == "inner-key":
        await store.set_permission(*OUTER, PermissionLevel.AUTO)
        await store.set_permission(*INNER, fence)
        await store.set_permission(*INNER, PermissionLevel.ALLOW, scope="session")
    else:
        stored_under = OUTER[0]
        if fenced == "tool-key-alias":
            stored_under = next(name for name in sorted(store.feature_name_variants(OUTER[0])) if name != OUTER[0])
        await store.set_permission(stored_under, OUTER[1], fence)
        await store.set_permission(*OUTER, PermissionLevel.ALLOW, scope="session")

    assert await _inner_gate(store, on_behalf_of=OUTER) == expected
    store.clear_session_overrides()
    assert await _inner_gate(store, on_behalf_of=OUTER) == expected
