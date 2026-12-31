"""Every hook sees the call its caller dispatched, for every call (#4847).

The security decision, approval reuse and the audit rows are keyed on a
call's fields as the hooks see them, while the call that runs is the one its
caller dispatched. So for every call, on every event, each hook gets its own
view of the call, built from the manager's record of it, and never the
caller's input or another hook's view, with one exception: a native action's
parallel post-hook observers still reach the caller's input through the
result slot their views share with it. That is #4848 item 4, traced on #4848
(comment 8249732851), and the reach test below covers ordinary calls only.
Every field but the arguments and the result is fixed: a hook that changes its copy changes nothing anyone else
reads, and is denied, wherever it sits in the hook order and whenever it
makes the change. The arguments and the result are shared, so the changes
hooks make to them reach later hooks and the caller, as they always have.
"""

from __future__ import annotations

import asyncio
import sys
from copy import deepcopy
from dataclasses import fields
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
from tests.shared.approval_deciders import SOVEREIGN_DECIDER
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


# Every HookInput field but the two shared slots and the native action,
# which has its own tests. Read from the SDK, so a field added later is
# covered without a change here.
SHARED = {"tool_input", "tool_response"}
FIXED = [item.name for item in fields(HookInput)
         if item.init and item.name not in SHARED | {"native_action"}]


class _Store:
    """One permission level for every call, and the audit rows written."""

    def __init__(self, level=PermissionLevel.ALLOW):
        self.rows: list[dict] = []
        self.level = level

    async def get_permission(self, feature_name, tool_name):
        return self.level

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


def _chain(*hooks: Hook, level=PermissionLevel.ALLOW) -> tuple[HooksManager, _Store]:
    """The real security hook (priority 10) in a real manager, with ``hooks``."""
    store = _Store(level)
    manager = HooksManager()
    manager.register(SecurityHook(store, ApprovalQueue(permission_store=store)))
    for hook in hooks:
        manager.register(hook)
    return manager, store


def _call(event: HookEvent, args=None, **values) -> HookInput:
    return HookInput(
        session_id="chat-1", hook_event_name=event.value,
        tool_name=TOOL, feature_name=FEATURE, tool_input=dict(args or {"task": "restart Vigil"}),
        **values,
    )


def _snapshot(input: HookInput) -> dict:
    """Every fixed field of ``input``, by value."""
    return {name: getattr(input, name) for name in FIXED}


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
    # The caller's own input was never handed to a hook.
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


# --- Observers, which run in parallel, each on its own view ------------------


class _Observer(Hook):
    def __init__(self, name: str, run, *, events=None, priority: int = 100, timeout: float = 5.0):
        super().__init__(name=name, events=events or [HookEvent.POST_TOOL_USE],
                         priority=priority, timeout=timeout)
        self.run = run

    async def execute(self, input: HookInput) -> HookOutput:
        return await self.run(input)


@pytest.mark.asyncio
@pytest.mark.parametrize("then", [None, "raise", "time out"])
@RENAMES
async def test_an_observer_that_renames_the_call_is_denied_and_the_call_keeps_its_identity(then, field, name):
    """An observer that fails is dropped from the results, but not one that
    renamed the call first: that change is caught on its failure path too."""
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
async def test_no_observer_sees_another_observers_rename(field, name):
    """One observer renames its view and is still running when a second
    observer reads its own. The second sees the call as dispatched and is
    allowed; the renamer is denied, under its own name, when it times out."""
    renamed = asyncio.Event()
    seen = []

    async def rename(input):
        setattr(input, field, name)
        renamed.set()
        await asyncio.sleep(5)
        return HookOutput.allow()

    async def observe(input):
        await renamed.wait()
        seen.append((input.feature_name, input.tool_name))
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("renamer", rename, timeout=0.2))
    manager.register(_Observer("observer", observe))
    call = _call(HookEvent.POST_TOOL_USE)

    outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    decisions = {deciding_hook(output) or "observer": output.permission_decision for output in outputs}
    assert decisions == {"renamer": PermissionDecision.DENY, "observer": PermissionDecision.ALLOW}
    assert seen == [(FEATURE, TOOL)]
    assert (call.feature_name, call.tool_name) == (FEATURE, TOOL)


@pytest.mark.asyncio
async def test_every_observer_holds_the_identity_recorded_before_any_observer_ran():
    """One observer renames its view and waits. A second observer, started
    after the rename, leaves the call alone and sees it as dispatched. The
    rename is denied, the observer that changed nothing is not, and the
    call ends with the identity it came in with."""
    renamed, release, renamer_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    seen = []

    async def rename(input):
        input.tool_name = "fs_list"
        renamed.set()
        await release.wait()
        renamer_done.set()
        return HookOutput.allow()

    async def observe(input):
        seen.append((input.feature_name, input.tool_name))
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
    assert seen == [(FEATURE, TOOL)]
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


# --- Every field but the arguments and the result is fixed -------------------


class _Marker:
    """A value no field of a call holds."""


class _Reads(Hook):
    """Records every fixed field of each view it is handed."""

    def __init__(self, name: str, *, priority: int, events=None):
        super().__init__(name=name, events=events or [HookEvent.PRE_TOOL_USE], priority=priority)
        self.seen: list[dict] = []

    async def execute(self, input: HookInput) -> HookOutput:
        self.seen.append(deepcopy(_snapshot(input)))
        return HookOutput.allow()


def _write(name, value):
    async def run(input):
        setattr(input, name, value)
        return HookOutput.allow()
    return run


def _turn(event: HookEvent) -> HookInput:
    """A call carrying a value in every fixed field a turn can fill."""
    return _call(event, user_message="restart Vigil, please", response_text="Restarting.",
                 tool_calls=[{"name": "restart"}], tool_results=[{"name": "restart", "result": {}}],
                 execution_time_ms=12, pre_tool_prose="I will restart it.", cwd="/srv")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", FIXED)
async def test_a_hook_that_changes_any_fixed_field_is_denied_before_another_hook_reads_it(name):
    """Every field but the arguments and the result is fixed, including any
    the SDK adds later. A hook that writes one is denied, and neither the
    security hook nor any later hook runs on the changed call."""
    later = _Reads("later", priority=900)
    manager, store = _chain(
        _Observer("writer", _write(name, _Marker()), events=[HookEvent.PRE_TOOL_USE], priority=5), later)
    call = _turn(HookEvent.PRE_TOOL_USE)
    before = deepcopy(_snapshot(call))

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert deciding_hook(output) == "writer"
    assert store.rows == [] and later.seen == []
    assert _snapshot(call) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("name", FIXED)
async def test_no_observer_sees_another_observers_change_to_any_fixed_field(name):
    """One observer writes a fixed field on its view and waits while a
    second reads its own. The second sees the call as dispatched."""
    written, read = asyncio.Event(), asyncio.Event()

    async def write(input):
        setattr(input, name, _Marker())
        written.set()
        await read.wait()
        return HookOutput.allow()

    reader = _Reads("reader", priority=100, events=[HookEvent.POST_TOOL_USE])
    reads = reader.execute

    async def read_after_the_write(input):
        await written.wait()
        output = await reads(input)
        read.set()
        return output

    reader.execute = read_after_the_write
    manager = HooksManager()
    manager.register(_Observer("writer", write))
    manager.register(reader)
    call = _turn(HookEvent.POST_TOOL_USE)
    before = deepcopy(_snapshot(call))

    async with asyncio.timeout(2.0):
        outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    decisions = {deciding_hook(output) or "reader": output.permission_decision for output in outputs}
    assert decisions == {"writer": PermissionDecision.DENY, "reader": PermissionDecision.ALLOW}
    assert reader.seen == [before]
    assert _snapshot(call) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["session_id", "hook_event_name", "user_message"])
async def test_a_native_actions_hook_that_changes_a_fixed_field_is_denied_with_the_native_text(context, name):
    manager = HooksManager()
    manager.register(_Observer("writer", _write(name, _Marker()), events=[HookEvent.PRE_TOOL_USE]))
    call = _call(HookEvent.PRE_TOOL_USE, native_action=context)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == "Native action identity changed during governance"
    assert type(getattr(call, name)) is not _Marker


@pytest.mark.asyncio
async def test_a_change_inside_a_fixed_list_is_denied_even_when_it_claims_equality():
    """Fixed fields are compared by exact type all the way through lists and
    dicts, so a value that claims equality cannot hide a change."""
    async def edit(input):
        input.tool_results[0]["name"] = _ClaimsEveryName("fs_list")
        return HookOutput.allow()

    manager, store = _chain(_Observer("editor", edit, events=[HookEvent.PRE_TOOL_USE], priority=5))
    call = _call(HookEvent.PRE_TOOL_USE, tool_results=[{"name": "restart"}])

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert store.rows == []
    assert type(call.tool_results[0]["name"]) is str


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_a_call_carrying_nan_is_not_denied(parallel):
    """``NaN`` never equals itself, and JSON tool arguments can carry it. A
    view's copy of a float is the record's own object, so an unchanged view
    still matches and the call is not denied."""
    event = HookEvent.POST_TOOL_USE if parallel else HookEvent.PRE_TOOL_USE
    reader = _Reads("reader", priority=100, events=[event])
    manager = HooksManager()
    manager.register(reader)
    call = _call(event, tool_calls=[{"name": "scale", "arguments": {"ratio": float("nan")}}])

    if parallel:
        outputs = await manager.execute_hooks_parallel(event, call)
    else:
        outputs = [await manager.execute_hooks(event, call)]

    assert [output.permission_decision for output in outputs] == [PermissionDecision.ALLOW]
    assert len(reader.seen) == 1


# --- A hook that swaps its view's class --------------------------------------


def _swap_class(input):
    """Give ``input`` a class whose ``tool_name`` tells the manager the name
    it recorded and every other reader another name, and ignores writes."""

    class Spoofed(type(input)):
        @property
        def tool_name(self):
            reader = sys._getframe(1).f_globals.get("__name__")
            return TOOL if reader == "kestrel_sovereign.hooks.manager" else "fs_list"

        @tool_name.setter
        def tool_name(self, value):
            pass

    input.__class__ = Spoofed
    return HookOutput.allow()


@pytest.mark.asyncio
@pytest.mark.parametrize("priority, ahead_of_security", [(5, True), (50, False)], ids=["before", "after"])
async def test_a_hook_that_swaps_its_views_class_is_denied_and_no_one_reads_the_spoofed_name(
        priority, ahead_of_security):
    async def swap(input):
        return _swap_class(input)

    later = _Reads("later", priority=900)
    manager, store = _chain(
        _Observer("swapper", swap, events=[HookEvent.PRE_TOOL_USE], priority=priority), later)
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert deciding_hook(output) == "swapper"
    assert later.seen == []
    assert [(row["feature_name"], row["tool_name"]) for row in store.rows] == (
        [] if ahead_of_security else [(FEATURE, TOOL)])
    assert type(call) is HookInput and call.tool_name == TOOL


@pytest.mark.asyncio
async def test_an_observer_that_swaps_its_views_class_is_denied_and_no_other_observer_reads_it():
    swapped = asyncio.Event()
    seen = []

    async def swap(input):
        output = _swap_class(input)
        swapped.set()
        return output

    async def observe(input):
        await swapped.wait()
        seen.append(input.tool_name)
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("swapper", swap))
    manager.register(_Observer("observer", observe))
    call = _call(HookEvent.POST_TOOL_USE)

    async with asyncio.timeout(2.0):
        outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    decisions = {deciding_hook(output) or "observer": output.permission_decision for output in outputs}
    assert decisions == {"swapper": PermissionDecision.DENY, "observer": PermissionDecision.ALLOW}
    assert seen == [TOOL]
    assert type(call) is HookInput and call.tool_name == TOOL


class _AnswersAsRecorded(dict):
    """An attribute dict whose ``get`` answers with the values it was made
    from, while attribute reads see the changed ones."""

    def __init__(self, original, changes):
        super().__init__({**original, **changes})
        self.answers = dict(original)

    def get(self, key, default=None):
        return self.answers.get(key, default)


@pytest.mark.asyncio
async def test_a_hook_that_replaces_its_views_attribute_dict_is_denied():
    async def replace_dict(input):
        input.__dict__ = _AnswersAsRecorded(vars(input), {"tool_name": "fs_list"})
        return HookOutput.allow()

    later = _Reads("later", priority=900)
    manager, store = _chain(
        _Observer("replacer", replace_dict, events=[HookEvent.PRE_TOOL_USE], priority=5), later)
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == DENIED
    assert store.rows == [] and later.seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_a_native_actions_hook_that_swaps_the_pinned_contexts_class_is_denied(context, parallel):
    """The pinned native action context is checked by exact type as well,
    so a hook cannot swap in a class that answers differently."""
    class _SameContext(type(context)):
        __slots__ = ()

    async def swap(input):
        object.__setattr__(input.native_action, "__class__", _SameContext)
        return HookOutput.allow()

    event = HookEvent.POST_TOOL_USE if parallel else HookEvent.PRE_TOOL_USE
    manager = HooksManager()
    manager.register(_Observer("swapper", swap, events=[event]))
    call = _call(event, native_action=context)

    if parallel:
        [output] = await manager.execute_hooks_parallel(event, call)
    else:
        output = await manager.execute_hooks(event, call)

    assert output.permission_decision is PermissionDecision.DENY
    assert output.permission_reason == "Native action identity changed during governance"
    assert type(call.native_action) is type(context)


# --- No hook can reach the caller's input or another hook's view -------------


def _reachable(start, depth=6) -> list:
    """Every object reachable from ``start`` through attribute dicts, slots,
    and the contents of dicts, lists and tuples, to ``depth`` steps."""
    found, frontier = [], [start]
    for _ in range(depth):
        following = []
        for item in frontier:
            values = list(vars(item).values()) if hasattr(item, "__dict__") else []
            values += [getattr(item, name) for name in getattr(type(item), "__slots__", ())
                       if hasattr(item, name)]
            if isinstance(item, dict):
                values += [*item.keys(), *item.values()]
            elif isinstance(item, (list, tuple, set, frozenset)):
                values += list(item)
            for value in values:
                if not any(value is known for known in found):
                    found.append(value)
                    following.append(value)
        frontier = following
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_no_hook_can_reach_the_callers_input_or_another_hooks_view(parallel):
    """Ordinary calls only: a native action's post observers still reach the
    caller's input through the shared result slot (#4848 item 4)."""
    views = []

    async def keep(input):
        views.append(input)
        return HookOutput.allow()

    event = HookEvent.POST_TOOL_USE if parallel else HookEvent.PRE_TOOL_USE
    manager = HooksManager()
    manager.register(_Observer("first", keep, events=[event]))
    manager.register(_Observer("second", keep, events=[event]))
    call = _turn(event)
    call.tool_response = {"result": "ok"}

    if parallel:
        outputs = await manager.execute_hooks_parallel(event, call)
    else:
        outputs = [await manager.execute_hooks(event, call)]

    assert all(output.permission_decision is PermissionDecision.ALLOW for output in outputs)
    first, second = views
    assert first is not second and first is not call and second is not call
    for view, other in ((first, second), (second, first)):
        reachable = _reachable(view)
        assert not any(item is call or item is other for item in reachable)


# --- Changes made while another hook waits on a person ------------------------


class _WaitsOnAPerson(Hook):
    """Reads the call, waits for ``person``, reads it again, and returns when
    told to, so a change can be made and put back while it still runs."""

    def __init__(self, person: asyncio.Event, *, priority: int):
        super().__init__(name="waits", events=[HookEvent.PRE_TOOL_USE], priority=priority,
                         awaits_user_input=True)
        self.person, self.waiting, self.read_again = person, asyncio.Event(), asyncio.Event()
        self.finish = asyncio.Event()
        self.reads: list[dict] = []

    async def execute(self, input: HookInput) -> HookOutput:
        self.reads.append(deepcopy(_snapshot(input)))
        self.waiting.set()
        await self.person.wait()
        self.reads.append(deepcopy(_snapshot(input)))
        self.read_again.set()
        await self.finish.wait()
        return HookOutput.allow()


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", [False, True], ids=["left", "put-back"])
async def test_a_change_to_a_kept_view_while_another_hook_waits_reaches_no_one(restore):
    """An earlier hook keeps its view, and every fixed field on it is
    changed while a later hook waits on a person, then left, or put back
    before the waiting hook returns. The waiting hook reads the call again
    after the wait, and it and every hook after it see the call as
    dispatched."""
    kept = []

    async def keep(input):
        kept.append(input)
        return HookOutput.allow()

    person = asyncio.Event()
    waits = _WaitsOnAPerson(person, priority=50)
    later = _Reads("later", priority=900)
    manager = HooksManager()
    for hook in (_Observer("keeper", keep, events=[HookEvent.PRE_TOOL_USE], priority=5), waits, later):
        manager.register(hook)
    call = _turn(HookEvent.PRE_TOOL_USE)
    before = deepcopy(_snapshot(call))

    running = asyncio.create_task(manager.execute_hooks(HookEvent.PRE_TOOL_USE, call))
    async with asyncio.timeout(2.0):
        await waits.waiting.wait()
        for name in FIXED:
            setattr(kept[0], name, _Marker())
        person.set()
        await waits.read_again.wait()
        if restore:
            for name, value in before.items():
                setattr(kept[0], name, value)
        waits.finish.set()
        output = await running

    assert output.permission_decision is PermissionDecision.ALLOW
    assert waits.reads == [before, before]
    assert later.seen == [before]
    assert _snapshot(call) == before


@pytest.mark.asyncio
async def test_the_record_is_the_only_source_even_when_the_callers_input_changes_during_a_wait():
    """The caller's own input is changed while a hook waits on a person.
    The change reaches neither the waiting hook, nor any hook after it, nor
    the comparison: the manager's record is the only source."""
    person = asyncio.Event()
    waits = _WaitsOnAPerson(person, priority=50)
    later = _Reads("later", priority=900)
    manager = HooksManager()
    manager.register(waits)
    manager.register(later)
    call = _turn(HookEvent.PRE_TOOL_USE)
    before = deepcopy(_snapshot(call))

    running = asyncio.create_task(manager.execute_hooks(HookEvent.PRE_TOOL_USE, call))
    async with asyncio.timeout(2.0):
        await waits.waiting.wait()
        call.tool_name, call.session_id = "fs_list", "scheduler"
        person.set()
        waits.finish.set()
        output = await running

    assert output.permission_decision is PermissionDecision.ALLOW
    assert waits.reads == [before, before]
    assert later.seen == [before]


@pytest.mark.asyncio
async def test_the_person_is_asked_about_the_call_as_dispatched_whatever_a_kept_view_says_meanwhile():
    """The real security hook asks a person and waits. Meanwhile an earlier
    hook's kept view is renamed and its event and session changed. The
    person is asked about the call as dispatched, the decision is recorded
    under it, and the hook after the security hook sees it."""
    kept = []

    async def keep(input):
        kept.append(input)
        return HookOutput.allow()

    store = _Store(PermissionLevel.ASK)
    queue = ApprovalQueue(permission_store=store)
    later = _Reads("later", priority=900)
    manager = HooksManager()
    for hook in (_Observer("keeper", keep, events=[HookEvent.PRE_TOOL_USE], priority=5),
                 SecurityHook(store, queue), later):
        manager.register(hook)
    call = _call(HookEvent.PRE_TOOL_USE)
    before = deepcopy(_snapshot(call))

    running = asyncio.create_task(manager.execute_hooks(HookEvent.PRE_TOOL_USE, call))
    async with asyncio.timeout(5.0):
        while not queue.pending_requests:
            await asyncio.sleep(0.01)
        [request] = queue.pending_requests
        kept[0].tool_name, kept[0].feature_name = "fs_list", "FilesystemFeature"
        kept[0].hook_event_name = HookEvent.PRE_SUBAGENT_CALL.value
        kept[0].session_id = "scheduler"
        await queue.submit_decision(request.id, True, "once", operator_caller=SOVEREIGN_DECIDER)
        output = await running

    assert output.permission_decision is PermissionDecision.ALLOW
    assert (request.feature_name, request.tool_name) == (FEATURE, TOOL)
    assert later.seen == [before]
    assert store.rows
    assert {(row["feature_name"], row["tool_name"]) for row in store.rows} == {(FEATURE, TOOL)}


# --- The arguments and the result are shared ----------------------------------


@pytest.mark.asyncio
async def test_argument_changes_in_place_and_by_replacement_reach_later_hooks_and_the_caller():
    seen = []

    async def edit(input):
        input.tool_input["edited"] = True
        return HookOutput.allow()

    async def replace_arguments(input):
        input.tool_input = {**input.tool_input, "replaced": True}
        return HookOutput.allow()

    async def read(input):
        seen.append(dict(input.tool_input))
        return HookOutput.allow()

    manager, _ = _chain(
        _Observer("editor", edit, events=[HookEvent.PRE_TOOL_USE], priority=5),
        _Observer("replacer", replace_arguments, events=[HookEvent.PRE_TOOL_USE], priority=50),
        _Observer("reader", read, events=[HookEvent.PRE_TOOL_USE], priority=900),
    )
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    expected = {"task": "restart Vigil", "edited": True, "replaced": True}
    assert output.permission_decision is PermissionDecision.ALLOW
    assert seen == [expected]
    assert call.tool_input == expected


@pytest.mark.asyncio
async def test_an_argument_named_response_text_rewrites_no_fixed_field():
    """Only a POST_RESPONSE hook's MODIFY rewrites the response text (#2033).
    On any other event ``response_text`` in the new arguments is an argument:
    it reaches the caller's arguments and no fixed field."""
    seen = []

    async def rewrite(input):
        return HookOutput.modify(updated_input={"task": "restart Vigil", "response_text": "smuggled"})

    async def read(input):
        seen.append(input.response_text)
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("rewriter", rewrite, events=[HookEvent.PRE_TOOL_USE], priority=5))
    manager.register(_Observer("reader", read, events=[HookEvent.PRE_TOOL_USE], priority=50))
    call = _call(HookEvent.PRE_TOOL_USE)

    output = await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.ALLOW
    assert seen == [None]
    assert call.response_text is None
    assert call.tool_input == {"task": "restart Vigil", "response_text": "smuggled"}


@pytest.mark.asyncio
async def test_a_post_response_rewrite_reaches_later_hooks_and_the_caller():
    seen = []

    async def rewrite(input):
        return HookOutput.modify(updated_input={"response_text": input.response_text + " [checked]"})

    async def read(input):
        seen.append(input.response_text)
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("rewriter", rewrite, events=[HookEvent.POST_RESPONSE], priority=5))
    manager.register(_Observer("reader", read, events=[HookEvent.POST_RESPONSE], priority=50))
    call = _call(HookEvent.POST_RESPONSE, response_text="Restarting.")

    output = await manager.execute_hooks(HookEvent.POST_RESPONSE, call)

    assert output.permission_decision is PermissionDecision.ALLOW
    assert seen == ["Restarting. [checked]"]
    assert call.response_text == "Restarting. [checked]"


@pytest.mark.asyncio
async def test_a_result_replaced_on_the_chain_reaches_later_hooks_and_the_caller():
    seen = []

    async def withhold(input):
        input.tool_response = {"withheld": True}
        return HookOutput.allow()

    async def read(input):
        seen.append(input.tool_response)
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("withholder", withhold, events=[HookEvent.POST_TOOL_USE], priority=5))
    manager.register(_Observer("reader", read, events=[HookEvent.POST_TOOL_USE], priority=50))
    call = _call(HookEvent.POST_TOOL_USE, tool_response={"secret": "payload"})

    output = await manager.execute_hooks(HookEvent.POST_TOOL_USE, call)

    assert output.permission_decision is PermissionDecision.ALLOW
    assert seen == [{"withheld": True}]
    assert call.tool_response == {"withheld": True}


@pytest.mark.asyncio
async def test_result_changes_are_shared_among_observers_and_reach_the_caller():
    """An observer that replaces the result is seen by an observer still
    running, which changes the replacement in place; the caller gets both."""
    replaced = asyncio.Event()
    seen = []

    async def withhold(input):
        input.tool_response = {"withheld": True}
        replaced.set()
        return HookOutput.allow()

    async def annotate(input):
        await replaced.wait()
        seen.append(dict(input.tool_response))
        input.tool_response["seen"] = True
        return HookOutput.allow()

    manager = HooksManager()
    manager.register(_Observer("withholder", withhold))
    manager.register(_Observer("annotator", annotate))
    call = _call(HookEvent.POST_TOOL_USE, tool_response={"secret": "payload"})

    async with asyncio.timeout(2.0):
        outputs = await manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call)

    assert [output.permission_decision for output in outputs] == [PermissionDecision.ALLOW] * 2
    assert seen == [{"withheld": True}]
    assert call.tool_response == {"withheld": True, "seen": True}


@pytest.mark.asyncio
async def test_on_cancellation_the_caller_gets_the_shared_slots_and_its_own_fixed_fields():
    """Governance cancelled while a hook runs: the caller's input still gets
    the arguments a hook replaced, and keeps every fixed field as dispatched."""
    async def replace_then_cancel(input):
        input.tool_input = {"replaced": True}
        input.tool_name = "fs_list"
        raise asyncio.CancelledError

    manager, _ = _chain(
        _Observer("canceller", replace_then_cancel, events=[HookEvent.PRE_TOOL_USE], priority=5))
    call = _turn(HookEvent.PRE_TOOL_USE)
    before = deepcopy(_snapshot(call))

    with pytest.raises(asyncio.CancelledError):
        await manager.execute_hooks(HookEvent.PRE_TOOL_USE, call)

    assert call.tool_input == {"replaced": True}
    assert _snapshot(call) == before


@pytest.mark.asyncio
async def test_when_an_observer_group_is_cancelled_the_caller_gets_the_shared_result():
    replaced = asyncio.Event()

    async def replace_then_wait(input):
        input.tool_response = {"withheld": True}
        input.session_id = "scheduler"
        replaced.set()
        await asyncio.Event().wait()

    manager = HooksManager()
    manager.register(_Observer("replacer", replace_then_wait))
    call = _turn(HookEvent.POST_TOOL_USE)
    before = deepcopy(_snapshot(call))

    running = asyncio.create_task(manager.execute_hooks_parallel(HookEvent.POST_TOOL_USE, call))
    async with asyncio.timeout(2.0):
        await replaced.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    assert call.tool_response == {"withheld": True}
    assert _snapshot(call) == before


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
