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


async def _inner_gate(store):
    """The inner gate as an unattended turn reaches it: nobody can answer the queue."""
    queue = ApprovalQueue(permission_store=store)
    return await queue.request_approval(*INNER, ARGS, allow_blocking=False)


async def _outer_gate(store):
    queue = ApprovalQueue(permission_store=store)
    output = await SecurityHook(store, queue).execute(HookInput(
        session_id="unattended", hook_event_name="PreToolUse", feature_name=OUTER[0], tool_name=OUTER[1],
        tool_input=ARGS,
    ))
    return output


# --- The defect, as reported: these fail today -------------------------------------------------------------


async def test_an_explicit_auto_on_the_tool_is_honoured_at_its_outer_gate_with_global_auto_off(store):
    """The half that works today: the hook honours the grant."""
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    output = await _outer_gate(store)
    assert output.permission_decision == PermissionDecision.ALLOW, output.to_dict()


async def test_an_explicit_auto_on_the_inner_key_is_honoured_at_the_inner_gate_with_global_auto_off(store):
    """Even a grant written under the inner gate's own key does not reach it today."""
    await store.set_permission(*INNER, PermissionLevel.AUTO)
    assert await _inner_gate(store) == (True, "auto")


async def test_an_explicit_auto_on_the_tool_is_honoured_at_its_inner_gate_with_global_auto_off(store):
    """The reported case: the grant is on the tool, and its inner gate asks under another key."""
    await store.set_permission(*OUTER, PermissionLevel.AUTO)
    assert await _inner_gate(store) == (True, "auto")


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
