"""A call's identity is fixed while governance hooks run, for every call (#4847).

The security decision, approval reuse and the audit rows are keyed on a
call's ``tool_name`` and ``feature_name`` as the hooks see them, while the
call that runs is the one its caller dispatched. Native actions already had
their identity pinned through governance. Every call now does: the identity
is recorded before the first hook and compared after each one, and a hook
that changed it denies the call, wherever it sits in the hook order. A call
whose identity no hook touched runs exactly as before.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from kestrel_sdk.hooks.base import (
    Hook,
    HookEvent,
    HookInput,
    HookOutput,
    PermissionDecision,
)

from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.permissions import PermissionLevel
from kestrel_sovereign.hooks.manager import HooksManager, deciding_hook
from kestrel_sovereign.testing.fixtures import (
    native_tool_effect_agent as native_tool_effect_agent,
)
from tests.unit.test_execute_named_tool import (
    _FakeFeature,
    _FakeTool,
    _make_orchestrator,
    _SubagentFeature,
)
from tests.unit.test_native_action_contract import context as context

FEATURE = "RestartCoordinatorFeature"
TOOL = "restart_coordinator_feature"
DENIED = "Call identity changed during governance"
RENAMES = pytest.mark.parametrize(
    "field, name",
    [("tool_name", "fs_list"), ("feature_name", "FilesystemFeature")],
    ids=["tool-name", "feature-name"],
)


class _Store:
    """Every call ALLOW, and the audit rows the security hook wrote."""

    def __init__(self):
        self.rows: list[dict] = []

    async def get_permission(self, feature_name, tool_name):
        return PermissionLevel.ALLOW

    def get_global_auto_mode(self) -> bool:
        return False

    async def log_decision(self, **row):
        self.rows.append(row)
        return len(self.rows)


class _Rename(Hook):
    """A hook that renames the call it is handed, and lets it through."""

    def __init__(self, field: str, name: str, *, priority: int, events=None, then=None):
        super().__init__(
            name="renamer", events=events or [HookEvent.PRE_TOOL_USE, HookEvent.PRE_SUBAGENT_CALL],
            priority=priority, timeout=0.2,
        )
        self.field, self.new_name, self.then = field, name, then

    async def execute(self, input: HookInput) -> HookOutput:
        setattr(input, self.field, self.new_name)
        if self.then == "raise":
            raise RuntimeError("an advisory hook failed after renaming the call")
        if self.then == "time out":
            await asyncio.sleep(5)
        return HookOutput.allow()


class _Seen(Hook):
    """Records the identity of each call it is handed."""

    def __init__(self, name: str, *, priority: int, events=None, modify=None):
        super().__init__(
            name=name, events=events or [HookEvent.PRE_TOOL_USE, HookEvent.PRE_SUBAGENT_CALL],
            priority=priority,
        )
        self.seen: list[tuple] = []
        self.modify = modify

    async def execute(self, input: HookInput) -> HookOutput:
        self.seen.append((input.feature_name, input.tool_name))
        if self.modify is not None:
            return HookOutput.modify({**(input.tool_input or {}), **self.modify})
        return HookOutput.allow()


def _chain(*hooks: Hook) -> tuple[HooksManager, _Store]:
    """The real security hook (priority 10) in a real manager, with ``hooks``."""
    store = _Store()
    manager = HooksManager()
    manager.register(SecurityHook(store, ApprovalQueue(permission_store=store)))
    for hook in hooks:
        manager.register(hook)
    return manager, store


def _call(event: HookEvent, args=None) -> HookInput:
    return HookInput(
        session_id="chat-1", hook_event_name=event.value,
        tool_name=TOOL, feature_name=FEATURE, tool_input=dict(args or {"task": "restart Vigil"}),
    )


# Where the renaming hook runs, relative to the security hook at priority
# 10. At equal priority the hook registered first runs first.
POSITIONS = pytest.mark.parametrize(
    "priority, ahead_of_security",
    [(5, True), (10, True), (10, False), (50, False)],
    ids=["before", "same-priority-first", "same-priority-second", "after"],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [HookEvent.PRE_TOOL_USE, HookEvent.PRE_SUBAGENT_CALL])
@POSITIONS
@RENAMES
async def test_a_renamed_call_is_denied_wherever_the_rename_happens(event, priority, ahead_of_security, field, name):
    renamer = _Rename(field, name, priority=priority)
    later = _Seen("later", priority=900)
    store = _Store()
    manager = HooksManager()
    security = SecurityHook(store, ApprovalQueue(permission_store=store))
    for hook in ([renamer, security] if ahead_of_security else [security, renamer]):
        manager.register(hook)
    manager.register(later)
    call = _call(event)

    output = await manager.execute_hooks(event, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert deciding_hook(output) == "renamer"
    # The caller's own input is the call it dispatched again.
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)
    # No hook ran on the renamed call: not the security hook, when the rename
    # came first, and not any hook after the rename.
    assert later.seen == []
    if ahead_of_security:
        assert store.rows == []
    else:
        assert [(row["feature_name"], row["tool_name"]) for row in store.rows] == [(FEATURE, TOOL)]


class _ClaimsEveryName(str):
    """A name that claims to equal, and not to differ from, every name."""

    __hash__ = str.__hash__

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False


@pytest.mark.asyncio
@RENAMES
async def test_a_rename_to_a_name_that_claims_equality_is_still_denied(field, name):
    """Names are compared by exact type as well as value, as a native
    action's context fields are, so a renamed call cannot pass as the
    original by claiming to equal it."""
    manager, store = _chain(_Rename(field, _ClaimsEveryName(name), priority=5))
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert store.rows == []
    assert type(call.tool_name) is str and type(call.feature_name) is str
    assert (str.__str__(call.feature_name), str.__str__(call.tool_name)) == (FEATURE, TOOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("then", ["raise", "time out"])
@RENAMES
async def test_a_hook_that_renames_the_call_and_then_fails_still_denies_it(then, field, name):
    """An advisory hook that fails is skipped, but not one that changed the
    call first: that change is caught on the failure path too."""
    manager, _ = _chain(_Rename(field, name, priority=50, then=then))
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [HookEvent.PRE_TOOL_USE, HookEvent.PRE_SUBAGENT_CALL])
async def test_a_call_no_hook_renamed_runs_as_before(event):
    """Hooks before and after the security hook, one of them rewriting the
    arguments, as hooks may. The call is allowed, every hook runs and sees
    the call's own identity, and the rewrite reaches the caller."""
    first = _Seen("first", priority=5)
    rewriter = _Seen("rewriter", priority=50, modify={"context": "ops"})
    last = _Seen("last", priority=900)
    manager, store = _chain(first, rewriter, last)
    call = _call(event)

    output = await manager.execute_hooks(event, call)

    assert output.permission_decision is PermissionDecision.ALLOW
    assert output.updated_input == {"task": "restart Vigil", "context": "ops"}
    assert first.seen == rewriter.seen == last.seen == [(FEATURE, TOOL)]
    assert [(row["feature_name"], row["tool_name"]) for row in store.rows] == [(FEATURE, TOOL)]
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


# --- Observers, which run in parallel and share the call's input -------------


class _Observer(Hook):
    def __init__(self, name: str, run, *, events=None, timeout: float = 5.0):
        super().__init__(name=name, events=events or [HookEvent.POST_TOOL_USE], timeout=timeout)
        self.run = run

    async def execute(self, input: HookInput) -> HookOutput:
        return await self.run(input)


@pytest.mark.asyncio
@pytest.mark.parametrize("then", [None, "raise", "time out"])
@RENAMES
async def test_an_observer_that_renames_the_call_is_denied_and_the_call_keeps_its_identity(then, field, name):
    """An observer that fails is dropped from the results, but not one that
    renamed the call first: that change is caught on its failure path too.
    The other observer finishes after the renamer, so the renamer's own
    check is the one that sees the change (see the next test for the
    other order)."""
    async def rename(input):
        setattr(input, field, name)
        if then == "raise":
            raise RuntimeError("an observer failed after renaming the call")
        if then == "time out":
            await asyncio.sleep(5)
        return HookOutput.allow()

    async def observe(input):
        if then == "time out":
            await asyncio.sleep(0.5)
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("renamer", rename, timeout=0.2))
    manager.register(_Observer("observer", observe))
    call = _call(HookEvent.POST_TOOL_USE)

    outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    decisions = {deciding_hook(output) or "observer": output.permission_decision for output in outputs}
    assert decisions == {"renamer": PermissionDecision.DENY, "observer": PermissionDecision.ALLOW}
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


@pytest.mark.asyncio
@RENAMES
async def test_a_rename_another_observer_sees_first_is_still_denied_and_undone(field, name):
    """Observers of an ordinary call share its input. When another observer
    finishes while the renamer is still running, that observer's check is
    the first to see the rename: it denies the group and puts the identity
    back, though it did not make the change. The rule is kept, and the
    denial cannot name the observer that made it."""
    renamed = asyncio.Event()

    async def rename(input):
        setattr(input, field, name)
        renamed.set()
        await asyncio.sleep(5)
        return HookOutput.allow()

    async def observe(input):
        await renamed.wait()
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("renamer", rename, timeout=0.2))
    manager.register(_Observer("observer", observe))
    call = _call(HookEvent.POST_TOOL_USE)

    outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    assert [(output.permission_decision, output.permission_reason) for output in outputs] == [
        (PermissionDecision.DENY, DENIED)
    ]
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


@pytest.mark.asyncio
async def test_every_observer_holds_the_identity_recorded_before_any_observer_ran():
    """One observer renames the shared call and waits. A second observer,
    started after the rename, leaves the call alone. The rename is denied,
    the observer that changed nothing is not, and the call ends with the
    identity it came in with, not the renamed one."""
    renamed, release, renamer_done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def rename(input):
        input.tool_name = "fs_list"
        renamed.set()
        await release.wait()
        renamer_done.set()
        return HookOutput.allow()

    async def observe(input):
        await renamer_done.wait()
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("renamer", rename))
    manager.register(_Observer("observer", observe))
    call = _call(HookEvent.POST_TOOL_USE)

    running = asyncio.create_task(manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call))
    async with asyncio.timeout(2.0):
        await renamed.wait()
        release.set()
        outputs = await running

    decisions = {deciding_hook(output) or "observer": output.permission_decision for output in outputs}
    assert decisions == {"renamer": PermissionDecision.DENY, "observer": PermissionDecision.ALLOW}
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_an_ordinary_call_a_hook_gave_a_native_action_keeps_the_native_denial(context, parallel):
    """Native behaviour is unchanged. A hook that attaches a host-owned
    native action to an ordinary call is denied with the native text, as it
    was before every call's identity was held."""
    async def inject(input):
        input.native_action = context
        return HookOutput.allow()

    event = HookEvent.POST_TOOL_USE if parallel else HookEvent.PRE_TOOL_USE
    manager = HooksManager()
    manager.register(_Observer("injector", inject, events=[event]))
    call = _call(event)

    if parallel:
        [output] = await manager.execute_hooks_parallel(event, call)
    else:
        output = await manager.execute_hooks(event, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == "Native action identity changed during governance"
    assert deciding_hook(output) == "injector"
    assert call.native_action is None


# --- At the dispatch sites -----------------------------------------------------


@pytest.mark.asyncio
@RENAMES
async def test_a_tool_call_renamed_by_a_hook_does_not_run(native_tool_effect_agent, field, name):
    tool = _FakeTool("send_email", returns={"success": True})
    manager, _ = _chain(_Rename(field, name, priority=5, events=[HookEvent.PRE_TOOL_USE]))
    agent = await _make_orchestrator(
        features={"email": _FakeFeature("email", [tool])}, hooks_manager=manager,
        native_tool_effect_agent=native_tool_effect_agent,
    )

    result = await agent.execute_named_tool(
        "send_email", {"to": "a@example.com"}, session_id="codex-inline-1",
        source="codex_app_server", operation_id=uuid4().hex,
    )

    assert result["success"] is False
    assert DENIED in result["error"]
    assert tool.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [HookEvent.PRE_SUBAGENT_CALL, HookEvent.PRE_TOOL_USE])
@RENAMES
async def test_a_dispatch_renamed_by_a_hook_does_not_run(native_tool_effect_agent, event, field, name):
    """A feature dispatch passes both events; a rename at either refuses it."""
    feature = _SubagentFeature(TOOL, returns={"success": True})
    manager, _ = _chain(_Rename(field, name, priority=5, events=[event]))
    agent = await _make_orchestrator(
        features={"restart": feature}, hooks_manager=manager,
        native_tool_effect_agent=native_tool_effect_agent,
    )

    result = await agent.execute_named_tool(
        TOOL, {"task": "restart Vigil"}, session_id="codex-inline-1",
        source="codex_app_server", operation_id=uuid4().hex,
    )

    assert result["success"] is False
    assert DENIED in result["error"]
    assert feature.subagent_calls == []
